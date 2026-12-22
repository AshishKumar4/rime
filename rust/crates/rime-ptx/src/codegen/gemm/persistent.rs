//! Stage 4 Production Dense / Persistent / Planar-Snake / CLC / Hopper Ping-Pong / Block-Scaled
//! Direct PTX GEMM Emitters (`sm_80`..`sm_120a`).
//!
//! Every kernel derives its complete launch plan through the Aeneas-certified `derive_gemm_plan`,
//! legalizes through `legalize_nvidia_request`, passes `audit_kernel_ir`, binds `FormalKernelAbi`
//! v2 (including PTX BLAKE3 digest and exact TMA expectations), and shares `gemm::epilogue` +
//! `rows::primitives` with zero duplicated PTX conversion helpers.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, compute_ptx_blake3, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
    verify_ptx_header_matches_abi,
};
use crate::codegen::gemm::epilogue::{
    GemmEpilogueScales, TileRowSource, derive_gemm_plan_for_layout_and_split,
    emit_apply_epilogue_input_scales_f32, emit_apply_gated_input_scales_f32,
    emit_epilogue_elem_f32, emit_epilogue_store_f32, emit_load_epilogue_scales,
    emit_planar_snake_coords, emit_quadlane_block_quantize_store, emit_stage_kn_b_tile_to_smem,
    emit_stage_rowmajor_tile_to_smem, emit_tcgen05_unit_scale_panels,
    emit_thread_block_quantize_store, emit_tma_kn_b_atoms, format_hopper_wgmma_ss_inst_major,
    legalize_gemm_isa_request, tcgen05_sfb_panel_chunks,
};
use crate::codegen::gemm::hooks::emit_gelu_f32;
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmHardwareFacts, GemmKernelKind, GemmLaunchPlan, GemmOutputDType,
    GemmPlanError, GemmPlanRequest, GemmScaleMode, derive_gemm_tma_box_mn,
};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxModule, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, audit_kernel_ir, emit_tcgen05_local_row_map,
    encode_smem_matrix_desc, encode_tcgen05_idesc, encode_tcgen05_idesc_major,
    encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::NvidiaIsaFamily;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::emit_gate_act_f32;
use crate::codegen::tma::{
    BufferDType, tma_atom_bytes, tma_atom_subtile_offset, tma_physical_inner_elems,
};

/// Single source of truth for dense Split-K `red.global.add.f32` accumulation (which requires
/// output buffer 0 to be zero-initialized before every launch).
const fn uses_dense_split_k(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    exec_family: NvidiaIsaFamily,
) -> bool {
    matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && plan.splits > 1
        && matches!(req.output_dtype, GemmOutputDType::F32)
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && !req.accumulate
}

fn emit_gated_act_f32(
    body: &mut Vec<String>,
    epilogue: GemmEpilogue,
    src: &str,
    dst: &str,
    accurate: bool,
) {
    match epilogue {
        GemmEpilogue::GegluPacked => emit_gelu_f32(body, src, dst, None, accurate),
        _ => emit_gate_act_f32(body, src, dst, None, GateActivation::Silu, accurate),
    }
}

/// Complete Stage 4 dense/persistent GEMM lowering request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage4GemmSpec {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    /// When `true`, operand `B` is N-minor `[K, N]` (`C = A @ B`) instead of K-minor `[N, K]`.
    pub b_kn: bool,
    /// Optional traced device-buffer tensor/column epilogue scale operands.
    pub epilogue_scales: GemmEpilogueScales,
}

fn output_buffer_dtype_mask(out: GemmOutputDType) -> u16 {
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

/// Emits contiguous swizzle-atom 2D TMA loads for A `[rows_a, tile_k]` and B `[rows_b, tile_k]`.
///
/// `swiglu_b_segments`:
/// - `0`: standard single contiguous B load (`rows_b` rows at `n_reg`).
/// - `2`: Blackwell/Hopper `SwigluPacked` `[gate | up]` halves (`seg = rows_b / 2` rows at `n_reg`
///   and `seg` rows at `n_reg + ldo_reg` inside every swizzle atom).
/// - `4`: SM120 `2×2` warp-grid `SwigluPacked` (`q = rows_b / 4` rows per warp half:
///   `warp0 gate`, `warp0 up`, `warp1 gate`, `warp1 up` inside every swizzle atom).
#[allow(clippy::too_many_arguments)]
fn emit_tma_2d_atoms_stage4(
    body: &mut Vec<String>,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_k: u32,
    rows_a: u32,
    rows_b: u32,
    a_base_reg: &str,
    b_base_reg: &str,
    k_reg: &str,
    m_reg: &str,
    n_reg: &str,
    ldo_reg: &str,
    bar_reg: &str,
    a_bytes: u32,
    swiglu_b_segments: u32,
    b_kn_swz: Option<SwizzleMode>,
) {
    let k_row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, tile_k);
    let num_atoms = k_row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let tma_k_step = tma_physical_inner_elems(dtype, tile_k);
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
            "%rd_tmap_b",
            b_base_reg,
            n_reg,
            k_reg,
            None,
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
        let a_off = atom * a_atom_bytes;
        let b_off = atom * b_atom_bytes;
        let a_dst = if a_off == 0 {
            format!("[{a_base_reg}]")
        } else {
            format!("[{a_base_reg} + {a_off}]")
        };
        body.push(format!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {a_dst}, [%rd_tmap_a, {{{k_reg}, {m_reg}}}], [{bar_reg}];"
        ));
        if b_kn_swz.is_some() {
            continue;
        }
        if swiglu_b_segments == 2 {
            let seg_bytes = (rows_b / 2) * atom_bytes;
            let dst0 = if b_off == 0 {
                format!("[{b_base_reg}]")
            } else {
                format!("[{b_base_reg} + {b_off}]")
            };
            let dst1 = format!("[{b_base_reg} + {}]", b_off + seg_bytes);
            body.push(format!(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst0}, [%rd_tmap_b, {{{k_reg}, {n_reg}}}], [{bar_reg}];"
            ));
            body.push(format!(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst1}, [%rd_tmap_b, {{{k_reg}, %r_bcol_u}}], [{bar_reg}];"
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
                    "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst}, [%rd_tmap_b, {{{k_reg}, {row_r}}}], [{bar_reg}];"
                ));
            }
        } else {
            let b_dst = if b_off == 0 {
                format!("[{b_base_reg}]")
            } else {
                format!("[{b_base_reg} + {b_off}]")
            };
            body.push(format!(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {b_dst}, [%rd_tmap_b, {{{k_reg}, {n_reg}}}], [{bar_reg}];"
            ));
        }
    }
}

/// Builds the common `.param` list and `FormalKernelAbi` for Stage 4 dense/persistent GEMM.
fn build_stage4_gemm_abi_and_params(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    exec_family: NvidiaIsaFamily,
    uses_tma: bool,
    b_kn_swz: Option<SwizzleMode>,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), GemmPlanError> {
    let req = spec.req;
    let b_n_dim: u8 = if spec.b_kn { 1 } else { 0 };
    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = output_buffer_dtype_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E4M3Fn);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_n = DimConstraint::EqArgDim { arg: 1, dim: b_n_dim };
    let cta_div = if plan.uses_cta_group_2 { 2 } else { 1 };
    let (tma_box_m, tma_box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);

    let mut params = Vec::with_capacity(16);
    let mut param_roles = Vec::with_capacity(16);
    let mut scalar_rules = Vec::with_capacity(16);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    if uses_tma {
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        params.push(PtxParam { name: "tmap_b".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        param_roles.push(FormalParamRole::TmaInput(1));
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, tma_box_m, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?,
        );
        let tma_b_exp = if let Some(b_swz) = b_kn_swz {
            derive_expected_tma_spec(1, 2, plan.tile_k, tma_box_n, req.dtype, b_swz)
        } else {
            derive_expected_tma_spec(1, 2, tma_box_n, plan.tile_k, req.dtype, plan.swizzle)
        };
        tma_expectations.push(tma_b_exp.map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?);
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        param_roles.push(FormalParamRole::DeviceArg(1));
    }
    scalar_rules.push(ScalarParamRule::Any);
    scalar_rules.push(ScalarParamRule::Any);

    let tma_k_align: u32 = match req.dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => 16,
        MmaDType::NvFp4 | MmaDType::MxFp4 => 32,
    };
    let k_dim_rule = match req.scale_mode {
        GemmScaleMode::None => {
            if uses_tma {
                DimConstraint::LogicalMultipleOf(tma_k_align)
            } else if req.dtype.is_block_scaled_fp4() {
                DimConstraint::LogicalMultipleOf(2)
            } else {
                d_any
            }
        }
        GemmScaleMode::StepScales1x128 => DimConstraint::LogicalMultipleOf(128),
        GemmScaleMode::BlockScaledMxFp8 => DimConstraint::LogicalMultipleOf(32),
        GemmScaleMode::BlockScaledNvFp4 => DimConstraint::LogicalMultipleOf(64),
    };
    let b_dims = if spec.b_kn {
        let n_rule = if uses_tma {
            DimConstraint::LogicalMultipleOf(tma_k_align)
        } else {
            d_any
        };
        [DimConstraint::EqArgDim { arg: 0, dim: 1 }, n_rule, d_any, d_any]
    } else {
        [d_any, DimConstraint::EqArgDim { arg: 0, dim: 1 }, d_any, d_any]
    };
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: in_mask,
            rank: Some(2),
            dims: [d_any, k_dim_rule, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: in_mask,
            rank: Some(2),
            dims: b_dims,
            same_dtype_as_arg: Some(0),
        },
    ];

    // Optional input scale tensors (`StepScales1x128`, `BlockScaledMxFp8`, `BlockScaledNvFp4`).
    match req.scale_mode {
        GemmScaleMode::None => {}
        GemmScaleMode::StepScales1x128 => {
            let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: 128 };
            params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [k_blocks, eq_m, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [k_blocks, eq_n, d_any, d_any],
                same_dtype_as_arg: None,
            });
            scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
        }
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4 => {
            // Derive scale extent from logical K for both packed `U8 [M, K/2]` and native `F4E2M1Fn [M, K]`.
            let logical_div = if matches!(req.dtype, MmaDType::NvFp4) { 16u16 } else { 32u16 };
            let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
            params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(2),
                dims: [eq_m, k_blocks, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(2),
                dims: [eq_n, k_blocks, d_any, d_any],
                same_dtype_as_arg: None,
            });
            scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
        }
    }

    // Optional traced device-buffer epilogue scales (`a_tensor_scale`, `b_tensor_scale`,
    // `b_column_scales`, `out_tensor_scale_buf`).
    let scales = spec.epilogue_scales;
    if scales.has_a_tensor_scale {
        params.push(PtxParam { name: "p_a_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any],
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
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_column_scales {
        params.push(PtxParam { name: "p_b_col_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_n, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_out_tensor_scale_buf {
        params.push(PtxParam { name: "p_out_tscale_buf".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }

    // Optional epilogue side inputs (`bias[N]`, `residual[M, N_out]`, `acc_in[M, N_out]`).
    let is_swiglu = req.epilogue.is_gated_packed();
    let out_n_dim = if is_swiglu {
        DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 2 }
    } else {
        eq_n
    };
    if req.epilogue.has_bias() {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_n, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.epilogue.has_residual() {
        params.push(PtxParam { name: "p_residual".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: if req.output_dtype.is_block_quant() { f32_mask } else { out_mask },
            rank: Some(2),
            dims: [eq_m, out_n_dim, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }

    // Output buffer(s): `p_out` (+ `p_out_scales` for post-GEMM MXFP8 / NVFP4 quantizing epilogue).
    let out_code_cols = if matches!(req.output_dtype, GemmOutputDType::NvFp4) {
        let div = if is_swiglu { 4u16 } else { 2u16 };
        DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div }
    } else {
        out_n_dim
    };
    if req.accumulate {
        let acc_arg_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_m, out_code_cols, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule {
            arg_index: acc_arg_idx,
            ret_index: 0,
            required: false,
        });
    }
    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [eq_m, out_code_cols, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);

    if req.output_dtype.is_block_quant() {
        let blk = if matches!(req.output_dtype, GemmOutputDType::NvFp4) { 16u16 } else { 32u16 };
        let mul = if is_swiglu { 2u16 } else { 1u16 };
        let scale_spec = if req.tiled_scales {
            FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::DivArgDim { arg: 0, dim: 0, div: 128 },
                    DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: 4 * blk * mul },
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                ],
                same_dtype_as_arg: None,
            }
        } else {
            FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(2),
                dims: [eq_m, DimConstraint::DivArgDim { arg: 1, dim: b_n_dim, div: blk * mul }, d_any, d_any],
                same_dtype_as_arg: None,
            }
        };
        params.push(PtxParam { name: "p_out_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        ret_specs.push(scale_spec);
        scalar_rules.push(ScalarParamRule::Any);
    }

    // Problem dimensions `(M, N, K)` (+ optional NVFP4 output `tensor_scale`).
    params.push(PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: b_n_dim },
        if req.dtype.is_block_scaled_fp4() {
            ScalarParamRule::EqArgLogicalDiv { arg: 0, dim: 1, div: 1 }
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
        },
    ]);
    if matches!(req.output_dtype, GemmOutputDType::NvFp4) && !scales.has_out_tensor_scale_buf {
        params.push(PtxParam {
            name: "p_out_tscale".into(),
            kind: PtxParamKind::Scalar(PtxType::F32),
        });
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }

    // CLC dynamic work-stealing requires the full 2D tile grid so `try_cancel` steals pending tiles;
    // static persistent wave schedules launch `active_ctas` CTAs linearly.
    let grid_rules = if plan.persistent && !plan.uses_clc {
        [
            GridDimRule::Fixed(plan.active_ctas),
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ]
    } else {
        [
            GridDimRule::CeilDivArgDim {
                arg: 1,
                dim: b_n_dim,
                div: plan.tile_n,
                mul: cta_div,
            },
            GridDimRule::CeilDivArgDim {
                arg: 0,
                dim: 0,
                div: plan.tile_m,
                mul: 1,
            },
            GridDimRule::Fixed(plan.splits.max(1)),
        ]
    };

    let zeroed_ret_indices = if uses_dense_split_k(req, plan, exec_family) {
        vec![0]
    } else {
        Vec::new()
    };
    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases,
        zeroed_ret_indices,
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [plan.cluster_ctas, 1, 1],
        grid_rules,
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: req.dtype.is_block_scaled_fp4(),
        tma_expectations,
        ptx_blake3: [0u8; 32],
    };
    Ok((params, abi))
}

/// Encodes the 32-bit Blackwell `tcgen05.mma` block-scaled instruction descriptor (`idesc`) for
/// `kind::mxf8f6f4.block_scale.scale_vec::1X` (`ue8m0` scale format, `M / 128` at bits `[28:27]`,
/// `idA` at bits `[30:29]`, `idB` at bits `[5:4]`, per PTX ISA 9.0 Tables 52–53).
const fn encode_tcgen05_mxfp8_idesc(dtype: MmaDType, tile_m: u32, tile_n: u32) -> u32 {
    let ab_fmt: u32 = match dtype {
        MmaDType::F8E4M3 => 0,
        MmaDType::F8E5M2 => 1,
        _ => 0,
    };
    let a_bits: u32 = (ab_fmt & 0x7) << 7;
    let b_bits: u32 = (ab_fmt & 0x7) << 10;
    let n_bits: u32 = ((tile_n >> 3) & 0x3F) << 17;
    let scale_fmt: u32 = 1u32 << 23; // ue8m0
    let m_bits: u32 = ((tile_m >> 7) & 0x3) << 27;
    a_bits | b_bits | n_bits | scale_fmt | m_bits
}

/// Emits alignment-safe and bounds-safe loading of `n_bytes` (`1..=4`) scale bytes from
/// `ptr[row * kblks + kblk .. +n_bytes]` into `dst_b32`, substituting `unit_byte` for any
/// out-of-bounds row or K-block.
#[allow(clippy::too_many_arguments)]
fn emit_load_block_scale_word(
    body: &mut Vec<String>,
    ptr_reg: &str,
    row_reg: &str,
    row_ok_pred: &str,
    kblk_reg: &str,
    kblks_reg: &str,
    n_bytes: u32,
    fast_u32_aligned: bool,
    unit_byte: u8,
    dst_b32: &str,
    tag: &str,
) {
    let ub = unit_byte as u32;
    let unit_word = ub | (ub << 8) | (ub << 16) | (ub << 24);
    if fast_u32_aligned && n_bytes == 4 {
        body.push(format!("mov.b32 {dst_b32}, 0x{unit_word:08X};"));
        body.push(format!("setp.lt.u32 %p_kb_ok, {kblk_reg}, {kblks_reg};"));
        body.push(format!("and.pred %p_kb_ok, {row_ok_pred}, %p_kb_ok;"));
        body.push(format!("@!%p_kb_ok bra L_BS_{tag}_END;"));
        body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {kblks_reg};"));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {kblk_reg};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push(format!("add.u64 %rd_ep_ptr, {ptr_reg}, %rd_ep_off;"));
        body.push(format!("ld.global.u32 {dst_b32}, [%rd_ep_ptr];"));
        body.push(format!("L_BS_{tag}_END:"));
        return;
    }
    body.push(format!("mov.b32 {dst_b32}, 0x{unit_word:08X};"));
    body.push(format!("@!{row_ok_pred} bra L_BS_{tag}_END;"));
    body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {kblks_reg};"));
    body.push("mov.u32 %r_sb_acc, 0;".into());
    for j in 0..4u32 {
        if j < n_bytes {
            body.push(format!("add.u32 %r_sb_k, {kblk_reg}, {j};"));
            body.push(format!("setp.lt.u32 %p_kb_ok, %r_sb_k, {kblks_reg};"));
            body.push(format!("mov.u32 %r_sb_u, {ub};"));
            body.push(format!("@!%p_kb_ok bra L_BS_{tag}_{j};"));
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_sb_k;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_ep_off, %rd_ep_ptr;".into());
            body.push(format!("add.u64 %rd_ep_ptr, {ptr_reg}, %rd_ep_ptr;"));
            body.push("ld.global.u8 %r_sb_u, [%rd_ep_ptr];".into());
            body.push(format!("L_BS_{tag}_{j}:"));
            if j > 0 {
                body.push(format!("shl.b32 %r_sb_u, %r_sb_u, {};", j * 8));
            }
            body.push("or.b32 %r_sb_acc, %r_sb_acc, %r_sb_u;".into());
        } else {
            body.push(format!("or.b32 %r_sb_acc, %r_sb_acc, 0x{:08X};", ub << (j * 8)));
        }
    }
    body.push(format!("mov.b32 {dst_b32}, %r_sb_acc;"));
    body.push(format!("L_BS_{tag}_END:"));
}

/// Emits Blackwell Datacenter (`sm_100a`/`sm_103a`) Stage 4 persistent / CLC / double-buffered
/// TMEM `tcgen05.mma` GEMM with fused epilogues, block-scaled inputs, and arbitrary `(M, N, K)`.
fn build_stage4_blackwell_tcgen05(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    uses_tma: bool,
    b_kn_swz: Option<SwizzleMode>,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let cta_mod = if cta_group == 2 { "cta_group::2" } else { "cta_group::1" };
    let local_m = plan.tile_m / cta_group;
    let local_n = plan.tile_n / cta_group;
    let a_bytes = req.dtype.checked_tile_bytes(local_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(local_n * plan.tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let mma_bars_base = bars_base + stages * 8;
    let clc_bar_off = bars_base + stages * 16;
    let sub_mma_bar_off = clc_bar_off + 8;
    let taddr_off = clc_bar_off + 16;
    let clc_buf_off = taddr_off + 16; // 16-byte aligned CLC response slot

    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_block_scaled_tc = req.dtype.is_block_scaled_fp4() || is_mxfp8;
    let is_swiglu = req.epilogue.is_gated_packed();
    let idesc = if is_mxfp8 {
        encode_tcgen05_mxfp8_idesc(req.dtype, plan.tile_m, plan.tile_n)
    } else if b_kn_swz.is_some() {
        encode_tcgen05_idesc_major(req.dtype, plan.tile_m, plan.tile_n, false, true)
    } else {
        encode_tcgen05_idesc(req.dtype, plan.tile_m, plan.tile_n)
    };
    let (lbo, sbo) = if uses_tma {
        swizzle_lbo_sbo(plan.swizzle)
    } else {
        (128, 8 * row_bytes)
    };
    let desc_template = encode_tcgen05_smem_desc(
        0,
        lbo,
        sbo,
        0,
        if uses_tma { plan.swizzle } else { SwizzleMode::None },
    );
    let desc_b_template = if let Some(b_swz) = b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swz, plan.tile_k);
        encode_tcgen05_smem_desc(0, b_lbo, b_sbo, 0, b_swz)
    } else {
        desc_template
    };
    let k_unit = req.dtype.tcgen05_k();
    let k_subtiles = (plan.tile_k / k_unit).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_swiglu { local_n / 2 } else { local_n };
        tma_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let subtile_smem_off = |rows: u32, ks: u32| -> u32 {
        if uses_tma {
            tma_atom_subtile_offset(rows, atom_bytes, k_sub_stride_bytes, ks)
        } else {
            ks * (k_sub_stride_bytes / 16) * 128
        }
    };
    let b_subtile_smem_off = |ks: u32| -> u32 {
        if let Some(b_ab) = b_kn_atom_bytes {
            ks * k_unit * b_ab
        } else {
            subtile_smem_off(local_n, ks)
        }
    };
    let single_tmem_cols = plan.tmem_columns / plan.tmem_turns.max(1);
    let sfb_chunks = tcgen05_sfb_panel_chunks(plan.tile_n);
    let sub_sf_cols = 4 + sfb_chunks * 4;
    let per_subtile_scales = is_block_scaled_in && matches!(req.dtype, MmaDType::NvFp4) && k_subtiles > 1;
    let batched_nvfp4_scales = per_subtile_scales
        && k_subtiles * sub_sf_cols <= single_tmem_cols.saturating_sub(plan.tile_n);
    let splits = plan.splits.max(1);
    let dense_split_k = uses_dense_split_k(req, plan, NvidiaIsaFamily::BlackwellTcgen05Tmem);

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 Blackwell tcgen05 persistent/CLC/double-TMEM GEMM".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
        body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
        body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        body.push("ld.param.u64 %rd_b, [p_b];".into());
        body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if has_step_scales || is_block_scaled_in {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb, %rd_sfb;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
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
    if req.output_dtype.is_block_quant() {
        body.push("ld.param.u64 %rd_os, [p_out_scales];".into());
        body.push("cvta.to.global.u64 %rd_os, %rd_os;".into());
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    if matches!(req.output_dtype, GemmOutputDType::NvFp4)
        && !spec.epilogue_scales.has_out_tensor_scale_buf
    {
        body.push("ld.param.f32 %f_otscale, [p_out_tscale];".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, false);
    if is_swiglu {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
    if !uses_tma {
        let k_elem_shift = match req.dtype {
            MmaDType::Tf32 => 2u32,
            MmaDType::Bf16 | MmaDType::F16 => 1u32,
            MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 => 0u32,
        };
        if req.dtype.is_block_scaled_fp4() {
            body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
        } else if k_elem_shift > 0 {
            body.push(format!("shl.b32 %r_kbytes, %r_K, {k_elem_shift};"));
        } else {
            body.push("mov.u32 %r_kbytes, %r_K;".into());
        }
    }

    // Derive tile grid counts `(tiles_m, tiles_n, k_tiles, total_tiles)`.
    body.push(format!("add.u32 %r_tm, %r_M, {};", plan.tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {};", plan.tile_m));
    body.push(format!("add.u32 %r_tn, %r_N, {};", plan.tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {};", plan.tile_n));
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));
    body.push("mul.lo.u32 %r_total_tiles, %r_tm, %r_tn;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    if !uses_tma {
        body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    }
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_tma_bars, %r_smem, {bars_base};"));
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars_base};"));
    body.push(format!("add.u32 %r_clc_bar, %r_smem, {clc_bar_off};"));
    body.push(format!("add.u32 %r_sub_bar, %r_smem, {sub_mma_bar_off};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {taddr_off};"));
    body.push(format!("add.u32 %r_clc_buf, %r_smem, {clc_buf_off};"));

    if cta_group == 2 {
        body.push("mov.u32 %r_rank, %cluster_ctarank;".into());
        body.push("and.b32 %r_peer, %r_rank, 1;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
    } else {
        body.push("mov.u32 %r_rank, 0;".into());
        body.push("mov.u32 %r_peer, 0;".into());
        body.push("setp.eq.u32 %p_leader, %r_rank, 0;".into());
    }

    // Allocate TMEM once for the entire persistent CTA lifetime (`plan.tmem_turns * single_tmem_cols`).
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("@!%p_w0 bra L_AFTER_ALLOC;".into());
    body.push(format!(
        "tcgen05.alloc.{cta_mod}.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push(format!(
        "tcgen05.relinquish_alloc_permit.{cta_mod}.sync.aligned;"
    ));
    body.push("L_AFTER_ALLOC:".into());

    // Thread 0 initializes stage TMA/MMA mbarriers (+ optional CLC barrier).
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_AFTER_MBAR;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], 1;"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {off}], 1;"));
    }
    if plan.uses_clc {
        body.push("mbarrier.init.shared::cta.b64 [%r_clc_bar], 1;".into());
    }
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push("mbarrier.init.shared::cta.b64 [%r_sub_bar], 1;".into());
    }
    body.push("L_AFTER_MBAR:".into());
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

    // Persistent / CLC / single-tile loop initialization.
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_parity, 0;".into());
    body.push("mov.u32 %r_sub_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_clc_par, 0;".into());
    if dense_split_k {
        body.push(format!("add.u32 %r_kper, %r_kt, {};", splits - 1));
        body.push(format!("div.u32 %r_kper, %r_kper, {splits};"));
    }
    if plan.persistent && !plan.uses_clc {
        if dense_split_k {
            body.push(format!("mul.lo.u32 %r_total_work, %r_total_tiles, {splits};"));
            if cta_group == 2 {
                body.push("shr.u32 %r_work_idx, %r_cx, 1;".into());
            } else {
                body.push("mov.u32 %r_work_idx, %r_cx;".into());
            }
        } else if cta_group == 2 {
            body.push("shr.u32 %r_tile_idx, %r_cx, 1;".into());
        } else {
            body.push("mov.u32 %r_tile_idx, %r_cx;".into());
        }
    } else {
        if cta_group == 2 {
            body.push("shr.u32 %r_nt, %r_cx, 1;".into());
        } else {
            body.push("mov.u32 %r_nt, %r_cx;".into());
        }
        body.push("mov.u32 %r_mt, %r_cy;".into());
        body.push("mad.lo.u32 %r_tile_idx, %r_mt, %r_tn, %r_nt;".into());
        if dense_split_k {
            body.push("mov.u32 %r_sp, %ctaid.z;".into());
        }
    }

    body.push("L_TILE_LOOP:".into());
    if dense_split_k && plan.persistent && !plan.uses_clc {
        body.push("setp.ge.u32 %p_tdone, %r_work_idx, %r_total_work;".into());
        body.push("@%p_tdone bra L_PERSIST_DONE;".into());
        body.push(format!("div.u32 %r_tile_idx, %r_work_idx, {splits};"));
        body.push(format!("rem.u32 %r_sp, %r_work_idx, {splits};"));
    } else {
        body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
        body.push("@%p_tdone bra L_PERSIST_DONE;".into());
    }

    if dense_split_k {
        body.push("mul.lo.u32 %r_kstart, %r_sp, %r_kper;".into());
        body.push("add.u32 %r_kend, %r_kstart, %r_kper;".into());
        body.push("min.u32 %r_kstart, %r_kstart, %r_kt;".into());
        body.push("min.u32 %r_kend, %r_kend, %r_kt;".into());
        body.push("setp.ge.u32 %p_kempty, %r_kstart, %r_kend;".into());
        body.push("@%p_kempty bra L_TILE_NEXT;".into());
    }

    if plan.persistent && !plan.uses_clc {
        emit_planar_snake_coords(
            &mut body,
            "%r_tile_idx",
            "%r_tm",
            "%r_tn",
            plan.grid_block_n,
            "%r_mt",
            "%r_nt",
        );
    }

    // Active TMEM turn base (`%r_tmem_cur = %r_tmem_base + %r_turn * single_tmem_cols`).
    if plan.tmem_turns == 2 {
        body.push(format!(
            "mad.lo.u32 %r_tmem_cur, %r_turn, {single_tmem_cols}, %r_tmem_base;"
        ));
    } else {
        body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
    }

    // Compute per-CTA global A/B/D tile origins.
    // For `SwigluPacked`, `%r_dcol` is the output column origin (`nt * tile_n / 2`) and `%r_bcol`
    // is this CTA's gate-half B origin (`dcol + peer * (local_n / 2)`).
    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    let b_peer_stride = if is_swiglu { local_n / 2 } else { local_n };
    if cta_group == 2 {
        body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
        body.push(format!("mad.lo.u32 %r_arow, %r_peer, {local_m}, %r_arow;"));
        body.push(format!("mul.lo.u32 %r_dcol, %r_nt, {out_tile_n};"));
        body.push(format!("mad.lo.u32 %r_bcol, %r_peer, {b_peer_stride}, %r_dcol;"));
    } else {
        body.push(format!("mul.lo.u32 %r_arow, %r_mt, {local_m};"));
        body.push(format!("mul.lo.u32 %r_dcol, %r_nt, {out_tile_n};"));
        body.push("mov.u32 %r_bcol, %r_dcol;".into());
    }

    // Precompute epilogue thread local row map once per tile.
    emit_tcgen05_local_row_map(&mut body, local_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_M;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());

    // StepScales1x128 keeps running FP32 accumulators in registers across K=128 steps.
    let col_chunks_16 = plan.tile_n / 16;
    let has_tail_8 = plan.tile_n % 16 == 8;
    let total_ep_regs = plan.tile_n;
    if has_step_scales {
        for c in 0..total_ep_regs {
            body.push(format!("mov.f32 %f_acc{c}, 0f00000000;"));
        }
    }

    // K-tile mainloop.
    if dense_split_k {
        body.push("mov.u32 %r_kidx, %r_kstart;".into());
        body.push("L_K_LOOP:".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kend;".into());
    } else {
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push("L_K_LOOP:".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    }
    body.push("@%p_kdone bra L_K_DONE;".into());

    let (blk_shift, blk_size, scale_vec, unit_byte) = if matches!(req.dtype, MmaDType::NvFp4) {
        (4u32, 16u32, 4u32, 0x38u8)
    } else if matches!(req.dtype, MmaDType::MxFp4) {
        (5u32, 32u32, 2u32, 0x7Fu8)
    } else {
        (5u32, 32u32, 1u32, 0x7Fu8)
    };
    let fast_u32_scales = matches!(req.dtype, MmaDType::NvFp4);
    let tc_kind = if is_mxfp8 {
        "kind::mxf8f6f4.block_scale.scale_vec::1X"
    } else {
        req.dtype.tcgen05_kind()
    };
    let sfa_off = plan.tile_n;
    let sfb_off = plan.tile_n + 4;
    let emit_stage_tcgen05_scales_at =
        |body: &mut Vec<String>, kblk_off: u32, n_bytes: u32, sfa_col: u32, sfb_col: u32, sync: bool, tag: &str| {
            if !is_block_scaled_in {
                let ub = unit_byte as u32;
                let unit_sf = ub | (ub << 8) | (ub << 16) | (ub << 24);
                emit_tcgen05_unit_scale_panels(
                    body,
                    plan.tile_n,
                    unit_sf,
                    "%r_tmem_cur",
                    "%r_warp",
                    "%r_sfa0",
                    cta_group,
                );
                return;
            }
            body.push(format!("add.u32 %r_tmem_sfa, %r_tmem_cur, {sfa_col};"));
            body.push(format!("add.u32 %r_tmem_sfb, %r_tmem_cur, {sfb_col};"));
            body.push("shl.b32 %r_sf_row, %r_warp, 21;".into());
            body.push("add.u32 %r_sf_row, %r_sf_row, %r_tmem_cur;".into());
            body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
            body.push(format!("mul.lo.u32 %r_kblk, %r_kidx, {};", plan.tile_k / blk_size));
            if kblk_off > 0 {
                body.push(format!("add.u32 %r_kblk, %r_kblk, {kblk_off};"));
            }
            // A scale factors: lane `r` (`%r_tid`) holds row `r`'s 4-byte word in column `r / 32`.
            emit_load_block_scale_word(
                body,
                "%rd_sfa",
                "%r_grow",
                "%p_row_ok",
                "%r_kblk",
                "%r_kblks",
                n_bytes,
                fast_u32_scales,
                unit_byte,
                "%r_sfa0",
                &format!("tca_{tag}"),
            );
            body.push(format!("add.u32 %r_sf_col, %r_sf_row, {sfa_col};"));
            body.push(
                "tcgen05.st.sync.aligned.32x32b.x4.b32 [%r_sf_col], {%r_sfa0, %r_sfa0, %r_sfa0, %r_sfa0};"
                    .into(),
            );
            // B scale factors (PTX §9.7.18.10.7.3): every quarter `q` holds `n % 32 == lane` across
            // columns `c = n / 32` (`0..ceil(tile_n/32)`), emitted in 4-column `x4` chunks (`1..=2`).
            // Under `cta_group::2`, both CTAs load the full `tile_n` B-scale panels identically.
            body.push("and.b32 %r_lane, %r_tid, 31;".into());
            let b_seg = local_n / 2;
            for chunk in 0..sfb_chunks {
                for c in 0..4u32 {
                    let col_panel = chunk * 4 + c;
                    if is_swiglu {
                        body.push(format!("add.u32 %r_tmp, %r_lane, {};", col_panel * 32));
                        body.push(format!("rem.u32 %r_sf_col, %r_tmp, {b_seg};"));
                        body.push("add.u32 %r_sf_col, %r_dcol, %r_sf_col;".into());
                        body.push(format!("div.u32 %r_tmp, %r_tmp, {b_seg};"));
                        body.push("and.b32 %r_tmp, %r_tmp, 1;".into());
                        body.push("setp.ne.u32 %p_sfb_ok, %r_tmp, 0;".into());
                        body.push("add.u32 %r_tmp, %r_sf_col, %r_ldo;".into());
                        body.push("selp.u32 %r_sf_col, %r_tmp, %r_sf_col, %p_sfb_ok;".into());
                    } else {
                        body.push("add.u32 %r_sf_col, %r_dcol, %r_lane;".into());
                        if col_panel > 0 {
                            body.push(format!("add.u32 %r_sf_col, %r_sf_col, {};", col_panel * 32));
                        }
                    }
                    body.push("setp.lt.u32 %p_sfb_ok, %r_sf_col, %r_N;".into());
                    emit_load_block_scale_word(
                        body,
                        "%rd_sfb",
                        "%r_sf_col",
                        "%p_sfb_ok",
                        "%r_kblk",
                        "%r_kblks",
                        n_bytes,
                        fast_u32_scales,
                        unit_byte,
                        &format!("%r_sfb{c}"),
                        &format!("tcb_{tag}_{chunk}_{c}"),
                    );
                }
                body.push(format!("add.u32 %r_sf_col, %r_sf_row, {};", sfb_col + chunk * 4));
                body.push(
                    "tcgen05.st.sync.aligned.32x32b.x4.b32 [%r_sf_col], {%r_sfb0, %r_sfb1, %r_sfb2, %r_sfb3};"
                        .into(),
                );
            }
            if sync {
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
        };

    if is_block_scaled_tc && !per_subtile_scales {
        let n_bytes = (plan.tile_k / blk_size).min(4);
        emit_stage_tcgen05_scales_at(&mut body, 0, n_bytes, sfa_off, sfb_off, true, "kt");
    }

    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_tma_bar, %r_tma_bars, %r_boff;".into());
    body.push("add.u32 %r_mma_bar, %r_mma_bars, %r_boff;".into());

    if uses_tma {
        body.push("@!%p_t0 bra L_WAIT_TMA;".into());
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            plan.tile_k / 2
        } else {
            plan.tile_k
        };
        body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {tma_k_step};"));
        emit_tma_2d_atoms_stage4(
            &mut body,
            req.dtype,
            plan.swizzle,
            plan.tile_k,
            local_m,
            local_n,
            "%r_sbase",
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%r_ldo",
            "%r_tma_bar",
            a_bytes,
            if is_swiglu { 2 } else { 0 },
            b_kn_swz,
        );
        body.push("L_WAIT_TMA:".into());
        // Hide batched NVFP4 E4M3 scale loads into TMEM behind the in-flight TMA code transfer.
        if batched_nvfp4_scales {
            for ks in 0..k_subtiles {
                let sfa_ks = plan.tile_n + ks * sub_sf_cols;
                let sfb_ks = sfa_ks + 4;
                emit_stage_tcgen05_scales_at(
                    &mut body,
                    ks * 4,
                    4,
                    sfa_ks,
                    sfb_ks,
                    false,
                    &format!("bs{ks}"),
                );
            }
            body.push("tcgen05.wait::st.sync.aligned;".into());
        }
        body.push("L_SPIN_TMA:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_tma_bar], %r_parity;".into());
        body.push("@!%p_wait bra L_SPIN_TMA;".into());
        if batched_nvfp4_scales {
            body.push("tcgen05.fence::before_thread_sync;".into());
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
        body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));
        emit_stage_rowmajor_tile_to_smem(
            &mut body,
            req.dtype,
            local_m,
            plan.tile_k,
            plan.threads_per_block,
            "%r_sbase",
            0,
            "%rd_a",
            "%r_kbytes",
            "%r_koff",
            TileRowSource::Direct {
                base_row: "%r_arow",
                row_lim: "%r_M",
            },
            true,
            "TCA",
        );
        let b_row_src = if is_swiglu {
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
            plan.tile_k,
            plan.threads_per_block,
            "%r_sbase",
            a_bytes,
            "%rd_b",
            "%r_kbytes",
            "%r_koff",
            b_row_src,
            true,
            "TCB",
        );
        body.push("cp.async.commit_group;".into());
        body.push("cp.async.wait_group 0;".into());
        body.push("fence.proxy.async.shared::cta;".into());
        if batched_nvfp4_scales {
            for ks in 0..k_subtiles {
                let sfa_ks = plan.tile_n + ks * sub_sf_cols;
                let sfb_ks = sfa_ks + 4;
                emit_stage_tcgen05_scales_at(
                    &mut body,
                    ks * 4,
                    4,
                    sfa_ks,
                    sfb_ks,
                    false,
                    &format!("bs{ks}"),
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
        } else {
            body.push("bar.sync 0;".into());
        }
    }

    // Leader issues `tcgen05.mma` across all K subtiles of the stage.
    body.push("and.pred %p_issue, %p_t0, %p_leader;".into());
    if per_subtile_scales && !batched_nvfp4_scales {
        // Fallback when free TMEM scale slots < `k_subtiles * sub_sf_cols`.
        for ks in 0..k_subtiles {
            emit_stage_tcgen05_scales_at(
                &mut body,
                ks * 4,
                4,
                sfa_off,
                sfb_off,
                true,
                &format!("s{ks}"),
            );
            let a_sub_off = subtile_smem_off(local_m, ks);
            let b_sub_off = a_bytes + subtile_smem_off(local_n, ks);
            body.push(format!("@!%p_issue bra L_WAIT_SUB_{ks};"));
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            if a_sub_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_sub_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_sub_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_template};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_template};"));
            if ks == 0 {
                if dense_split_k {
                    body.push("setp.ne.u32 %p_acc, %r_kidx, %r_kstart;".into());
                } else {
                    body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
                }
            } else {
                body.push("setp.eq.u32 %p_acc, %r_rank, %r_rank;".into());
            }
            body.push(format!(
                "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
            ));
            if cta_group == 2 {
                body.push("mov.u32 %r_mask, 3;".into());
                body.push("shl.b32 %r_mask, %r_mask, %r_rank;".into());
                body.push("cvt.u16.u32 %rh0, %r_mask;".into());
                body.push(format!(
                    "tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_sub_bar], %rh0;"
                ));
            } else {
                body.push(format!(
                    "tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.b64 [%r_sub_bar];"
                ));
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
            let a_sub_off = subtile_smem_off(local_m, ks);
            let b_sub_off = a_bytes + b_subtile_smem_off(ks);
            if a_sub_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_sub_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_sub_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_template};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b_template};"));
            if ks == 0 {
                if has_step_scales {
                    // Fresh K=128 window accumulator for exact `scaled_partial` promotion.
                    body.push("setp.ne.u32 %p_acc, %r_rank, %r_rank;".into());
                } else if dense_split_k {
                    body.push("setp.ne.u32 %p_acc, %r_kidx, %r_kstart;".into());
                } else {
                    body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
                }
            } else {
                body.push("setp.eq.u32 %p_acc, %r_rank, %r_rank;".into());
            }
            if batched_nvfp4_scales {
                let sfa_ks = plan.tile_n + ks * sub_sf_cols;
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
            body.push(format!(
                "tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_mma_bar], %rh0;"
            ));
        } else {
            body.push(format!(
                "tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.b64 [%r_mma_bar];"
            ));
        }
        body.push("L_WAIT_MMA:".into());
        body.push("L_SPIN_MMA:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_mma_bar], %r_parity;".into());
        body.push("@!%p_wait bra L_SPIN_MMA;".into());
    }

    // DeepSeek-V3 `StepScales1x128`: drain window from TMEM, scale `(partial * row_s) * col_s`, add to `%f_acc`.
    if has_step_scales {
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
        body.push("add.u32 %r_wbase, %r_tmem_cur, %r_wbase;".into());
        // Row scale `sfa[k_idx, grow]`.
        body.push("mov.f32 %f_rs, 0f00000000;".into());
        body.push("@!%p_row_ok bra L_SS_RS_DONE;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_M;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_grow;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_rs, [%rd_ep_ptr];".into());
        body.push("L_SS_RS_DONE:".into());
        let b_seg = local_n / 2;
        for cc in 0..col_chunks_16 {
            let off = cc * 16;
            body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
            body.push(
                "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];"
                    .into(),
            );
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            for c in 0..16u32 {
                let col_off = off + c;
                if is_swiglu {
                    let in_seg = col_off % b_seg;
                    let is_up = (col_off / b_seg) % 2 == 1;
                    let pair_idx = col_off / local_n;
                    let out_c = pair_idx * b_seg + in_seg;
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {out_c};"));
                    if is_up {
                        body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                    }
                } else {
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {col_off};"));
                }
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push("mov.f32 %f_cs, 0f00000000;".into());
                body.push(format!("@!%p_col_ok bra L_SS_C_{cc}_{c};"));
                body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_N;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
                body.push(format!("L_SS_C_{cc}_{c}:"));
                body.push(format!("mul.f32 %f_ep_tmp, %f{c}, %f_rs;"));
                body.push(format!(
                    "fma.rn.f32 %f_acc{col_off}, %f_ep_tmp, %f_cs, %f_acc{col_off};"
                ));
            }
        }
        if has_tail_8 {
            let off = col_chunks_16 * 16;
            body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
            body.push(
                "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];"
                    .into(),
            );
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            for c in 0..8u32 {
                let col_off = off + c;
                if is_swiglu {
                    let in_seg = col_off % b_seg;
                    let is_up = (col_off / b_seg) % 2 == 1;
                    let pair_idx = col_off / local_n;
                    let out_c = pair_idx * b_seg + in_seg;
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {out_c};"));
                    if is_up {
                        body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                    }
                } else {
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {col_off};"));
                }
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push("mov.f32 %f_cs, 0f00000000;".into());
                body.push(format!("@!%p_col_ok bra L_SS_T_{c};"));
                body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_N;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
                body.push(format!("L_SS_T_{c}:"));
                body.push(format!("mul.f32 %f_ep_tmp, %f{c}, %f_rs;"));
                body.push(format!(
                    "fma.rn.f32 %f_acc{col_off}, %f_ep_tmp, %f_cs, %f_acc{col_off};"
                ));
            }
        }
    }

    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_parity, %r_parity, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("bra L_K_LOOP;".into());

    // Epilogue drain + fused activations / bias / residual / block-quantize + bounds predicates.
    body.push("L_K_DONE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem_cur, %r_wbase;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let out_tscale = matches!(req.output_dtype, GemmOutputDType::NvFp4).then_some("%f_otscale");

    // Emit chunked epilogue (32 cols/chunk for MXFP8 block quant, else 16 cols/chunk).
    if matches!(req.output_dtype, GemmOutputDType::MxFp8) && !is_swiglu {
        let chunks_32 = plan.tile_n / 32;
        for cc in 0..chunks_32 {
            let off = cc * 32;
            if has_step_scales {
                for c in 0..32u32 {
                    body.push(format!("mov.f32 %f{c}, %f_acc{};", off + c));
                }
            } else {
                body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
                body.push(
                    "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];"
                        .into(),
                );
                body.push(format!("add.u32 %r_tcol, %r_wbase, {};", off + 16));
                body.push(
                    "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f16,%f17,%f18,%f19,%f20,%f21,%f22,%f23,%f24,%f25,%f26,%f27,%f28,%f29,%f30,%f31}, [%r_tcol];"
                        .into(),
                );
                body.push("tcgen05.wait::ld.sync.aligned;".into());
            }
            body.push(format!("add.u32 %r_gcol, %r_dcol, {off};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra L_EPQ_{cc};"));
            for c in 0..32u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_c1", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    bias_ptr,
                    res_ptr,
                    None,
                    "%r_grow",
                    "%r_c1",
                    "%r_ldo",
                );
            }
            let regs: Vec<String> = (0..32u32).map(|c| format!("%f{c}")).collect();
            emit_thread_block_quantize_store(
                &mut body,
                &regs,
                GemmOutputDType::MxFp8,
                req.tiled_scales,
                "%rd_out",
                "%rd_os",
                None,
                "%r_grow",
                "%r_gcol",
                "%r_ldo",
            );
            body.push(format!("L_EPQ_{cc}:"));
        }
    } else if matches!(req.output_dtype, GemmOutputDType::NvFp4) && !is_swiglu {
        for cc in 0..col_chunks_16 {
            let off = cc * 16;
            if has_step_scales {
                for c in 0..16u32 {
                    body.push(format!("mov.f32 %f{c}, %f_acc{};", off + c));
                }
            } else {
                body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
                body.push(
                    "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];"
                        .into(),
                );
                body.push("tcgen05.wait::ld.sync.aligned;".into());
            }
            body.push(format!("add.u32 %r_gcol, %r_dcol, {off};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra L_EPQ_{cc};"));
            for c in 0..16u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_c1, %r_gcol, {c};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_c1", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    bias_ptr,
                    res_ptr,
                    None,
                    "%r_grow",
                    "%r_c1",
                    "%r_ldo",
                );
            }
            let regs: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
            emit_thread_block_quantize_store(
                &mut body,
                &regs,
                GemmOutputDType::NvFp4,
                req.tiled_scales,
                "%rd_out",
                "%rd_os",
                out_tscale,
                "%r_grow",
                "%r_gcol",
                "%r_ldo",
            );
            body.push(format!("L_EPQ_{cc}:"));
        }
    } else if is_swiglu && req.output_dtype.is_block_quant() {
        // Concatenated-halves SwiGLU (`[gate | up]` inside each CTA's `local_n = 2 * seg`):
        // load `blk` gate + `blk` up cols via `x8` chunks, compute `silu(gate) * up`, quantize!
        let is_fp4_out = matches!(req.output_dtype, GemmOutputDType::NvFp4);
        let blk_elems: u32 = if is_fp4_out { 16 } else { 32 };
        let seg = local_n / 2;
        let blks_per_seg = seg / blk_elems;
        let base_u: u32 = blk_elems;
        for p in 0..cta_group {
            let tmem_seg = p * local_n;
            let out_seg = p * seg;
            for b in 0..blks_per_seg {
                let seg_off = b * blk_elems;
                for q in 0..(blk_elems / 8) {
                    let q_off = seg_off + q * 8;
                    if has_step_scales {
                        for c in 0..8u32 {
                            body.push(format!("mov.f32 %f{}, %f_acc{};", q * 8 + c, tmem_seg + q_off + c));
                            body.push(format!("mov.f32 %f{}, %f_acc{};", base_u + c, tmem_seg + seg + q_off + c));
                        }
                    } else {
                        let g_regs: String = (0..8u32).map(|c| format!("%f{}", q * 8 + c)).collect::<Vec<_>>().join(",");
                        let u_regs: String = (0..8u32).map(|c| format!("%f{}", base_u + c)).collect::<Vec<_>>().join(",");
                        body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + q_off));
                        body.push(format!("tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{g_regs}}}, [%r_tcol];"));
                        body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg + q_off));
                        body.push(format!("tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{u_regs}}}, [%r_tcol];"));
                        body.push("tcgen05.wait::ld.sync.aligned;".into());
                    }
                    for c in 0..8u32 {
                        let g_reg = format!("%f{}", q * 8 + c);
                        let u_reg = format!("%f{}", base_u + c);
                        if spec.epilogue_scales.has_input_scales() {
                            body.push(format!("add.u32 %r_c1, %r_dcol, {};", out_seg + q_off + c));
                            body.push("setp.lt.u32 %p_col_ok, %r_c1, %r_ldo;".into());
                            body.push(format!("@!%p_col_ok bra L_BSWQSC_{p}_{b}_{q}_{c};"));
                            emit_apply_gated_input_scales_f32(
                                &mut body, &g_reg, &u_reg, "%r_c1", "%r_ldo",
                                spec.epilogue_scales, b_col_ptr,
                            );
                            body.push(format!("L_BSWQSC_{p}_{b}_{q}_{c}:"));
                        }
                        emit_gated_act_f32(&mut body, req.epilogue, &g_reg, "%f_ep_tmp", req.accurate);
                        body.push(format!("mul.f32 {g_reg}, %f_ep_tmp, {u_reg};"));
                    }
                }
                body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_EPSWQ_{p}_{b};"));
                let regs: Vec<String> = (0..blk_elems).map(|c| format!("%f{c}")).collect();
                emit_thread_block_quantize_store(
                    &mut body,
                    &regs,
                    req.output_dtype,
                    req.tiled_scales,
                    "%rd_out",
                    "%rd_os",
                    out_tscale,
                    "%r_grow",
                    "%r_gcol",
                    "%r_ldo",
                );
                body.push(format!("L_EPSWQ_{p}_{b}:"));
            }
        }
    } else if is_swiglu {
        // Concatenated-halves SwiGLU for standard outputs (`F32`, `Bf16`, `F16`, `F8E4M3`):
        // handles EVERY legal `tile_n` (including `tile_n = 24` -> `seg = 12 = 8 + 4` tail!).
        let seg = local_n / 2;
        let chunks_8 = seg / 8;
        let has_tail_4 = (seg % 8) == 4;
        for p in 0..cta_group {
            let tmem_seg = p * local_n;
            let out_seg = p * seg;
            for ch in 0..chunks_8 {
                let seg_off = ch * 8;
                if has_step_scales {
                    for c in 0..8u32 {
                        body.push(format!("mov.f32 %f{c}, %f_acc{};", tmem_seg + seg_off + c));
                        body.push(format!("mov.f32 %f{}, %f_acc{};", 8 + c, tmem_seg + seg + seg_off + c));
                    }
                } else {
                    body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg_off));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];".into());
                    body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg + seg_off));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                }
                for c in 0..8u32 {
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off + c));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_EPSW_{p}_{ch}_{c};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body, &format!("%f{c}"), &format!("%f{}", 8 + c),
                        "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                    );
                    emit_gated_act_f32(&mut body, req.epilogue, &format!("%f{c}"), "%f_ep_tmp", req.accurate);
                    body.push(format!("mul.f32 %f_ep_tmp, %f_ep_tmp, %f{};", 8 + c));
                    emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", "%r_grow", "%r_gcol", "%r_ldo");
                    body.push(format!("L_EPSW_{p}_{ch}_{c}:"));
                }
            }
            if has_tail_4 {
                let seg_off = chunks_8 * 8;
                if has_step_scales {
                    for c in 0..4u32 {
                        body.push(format!("mov.f32 %f{c}, %f_acc{};", tmem_seg + seg_off + c));
                        body.push(format!("mov.f32 %f{}, %f_acc{};", 8 + c, tmem_seg + seg + seg_off + c));
                    }
                } else {
                    body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg_off));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%f0,%f1,%f2,%f3}, [%r_tcol];".into());
                    body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg + seg_off));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%f8,%f9,%f10,%f11}, [%r_tcol];".into());
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                }
                for c in 0..4u32 {
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off + c));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_EPSWT_{p}_{c};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body, &format!("%f{c}"), &format!("%f{}", 8 + c),
                        "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                    );
                    emit_gated_act_f32(&mut body, req.epilogue, &format!("%f{c}"), "%f_ep_tmp", req.accurate);
                    body.push(format!("mul.f32 %f_ep_tmp, %f_ep_tmp, %f{};", 8 + c));
                    emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", "%r_grow", "%r_gcol", "%r_ldo");
                    body.push(format!("L_EPSWT_{p}_{c}:"));
                }
            }
        }
    } else {
        // Standard elementwise epilogue (`F32`, `Bf16`, `F16`, `F8E4M3`).
        for cc in 0..col_chunks_16 {
            let off = cc * 16;
            if has_step_scales {
                for c in 0..16u32 {
                    body.push(format!("mov.f32 %f{c}, %f_acc{};", off + c));
                }
            } else {
                body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
                body.push(
                    "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];"
                        .into(),
                );
                body.push("tcgen05.wait::ld.sync.aligned;".into());
            }
            for c in 0..16u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_gcol, %r_dcol, {};", off + c));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_EP_{cc}_{c};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    bias_ptr,
                    res_ptr,
                    acc_in_ptr,
                    "%r_grow",
                    "%r_gcol",
                    "%r_ldo",
                );
                if dense_split_k {
                    body.push("mul.wide.u32 %rd_ep_off, %r_grow, %r_ldo;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
                    body.push(format!("red.global.add.f32 [%rd_ep_ptr], {reg};"));
                } else {
                    emit_epilogue_store_f32(
                        &mut body,
                        &reg,
                        req.output_dtype,
                        "%rd_out",
                        "%r_grow",
                        "%r_gcol",
                        "%r_ldo",
                    );
                }
                body.push(format!("L_EP_{cc}_{c}:"));
            }
        }
        if has_tail_8 {
            let off = col_chunks_16 * 16;
            if has_step_scales {
                for c in 0..8u32 {
                    body.push(format!("mov.f32 %f{c}, %f_acc{};", off + c));
                }
            } else {
                body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
                body.push(
                    "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];"
                        .into(),
                );
                body.push("tcgen05.wait::ld.sync.aligned;".into());
            }
            for c in 0..8u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_gcol, %r_dcol, {};", off + c));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_EPT_{c};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    bias_ptr,
                    res_ptr,
                    acc_in_ptr,
                    "%r_grow",
                    "%r_gcol",
                    "%r_ldo",
                );
                if dense_split_k {
                    body.push("mul.wide.u32 %rd_ep_off, %r_grow, %r_ldo;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
                    body.push(format!("red.global.add.f32 [%rd_ep_ptr], {reg};"));
                } else {
                    emit_epilogue_store_f32(
                        &mut body,
                        &reg,
                        req.output_dtype,
                        "%rd_out",
                        "%r_grow",
                        "%r_gcol",
                        "%r_ldo",
                    );
                }
                body.push(format!("L_EPT_{c}:"));
            }
        }
    }

    // Advance persistent tile (CLC dynamic claiming vs planar-snake wave stride) and flip TMEM turn.
    if plan.tmem_turns == 2 {
        body.push("xor.b32 %r_turn, %r_turn, 1;".into());
    }
    if dense_split_k {
        body.push("L_TILE_NEXT:".into());
    }
    if plan.uses_clc {
        if cta_group == 2 {
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
            body.push("@!%p_t0 bra L_CLC_SYNC;".into());
            body.push("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_clc_bar], 16;".into());
            body.push("L_CLC_SYNC:".into());
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
            body.push("and.pred %p_issue, %p_t0, %p_leader;".into());
            body.push("@!%p_issue bra L_CLC_WAIT;".into());
            body.push("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r_clc_buf], [%r_clc_bar];".into());
            body.push("L_CLC_WAIT:".into());
        } else {
            body.push("bar.sync 0;".into());
            body.push("@!%p_t0 bra L_CLC_WAIT;".into());
            body.push("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_clc_bar], 16;".into());
            body.push("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r_clc_buf], [%r_clc_bar];".into());
            body.push("L_CLC_WAIT:".into());
        }
        body.push("L_CLC_SPIN:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_clc_bar], %r_clc_par;".into());
        body.push("@!%p_wait bra L_CLC_SPIN;".into());
        body.push("xor.b32 %r_clc_par, %r_clc_par, 1;".into());
        body.push("ld.shared.b128 %q_clc, [%r_clc_buf];".into());
        body.push("clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p_clc_ok, %q_clc;".into());
        body.push("@!%p_clc_ok bra L_PERSIST_DONE;".into());
        body.push("clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r_nt, %q_clc;".into());
        body.push("clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %r_mt, %q_clc;".into());
        if cta_group == 2 {
            body.push("shr.u32 %r_nt, %r_nt, 1;".into());
        }
        body.push("mad.lo.u32 %r_tile_idx, %r_mt, %r_tn, %r_nt;".into());
        body.push("bra L_TILE_LOOP;".into());
    } else if plan.persistent {
        let wave_step = (plan.active_ctas / cta_group).max(1);
        if dense_split_k {
            body.push(format!("add.u32 %r_work_idx, %r_work_idx, {wave_step};"));
        } else {
            body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {wave_step};"));
        }
        body.push("bra L_TILE_LOOP;".into());
    }

    // Symmetric TMEM deallocation once across the whole persistent lifetime.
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

    let ep_f_count = if matches!(req.output_dtype, GemmOutputDType::MxFp8) && is_swiglu {
        40
    } else if matches!(req.output_dtype, GemmOutputDType::MxFp8) {
        32
    } else if matches!(req.output_dtype, GemmOutputDType::NvFp4) && is_swiglu {
        24
    } else {
        16
    };
    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_leader", "%p_w0", "%p_t0", "%p_tdone", "%p_row_ok", "%p_m_ok", "%p_kdone",
                "%p_wait", "%p_issue", "%p_acc", "%p_wrap", "%p_col_ok", "%p_store", "%p_ps0",
                "%p_sig_zero", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos", "%p_clc_ok", "%p_sfb_ok",
                "%p_kb_ok", "%p_v", "%p_r_in", "%p_k_in", "%p_kempty",
            ],
        ),
        PtxRegDecl::bank(PtxType::U16, "%rh", 2),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_idesc", "%r_tmem_cur", "%r_tmem_sfa", "%r_tmem_sfb",
                "%r_sfa0", "%r_sfb0", "%r_sfb1", "%r_sfb2", "%r_sfb3",
                "%b_qf16x2", "%b_qpair",
            ],
        ),
        PtxRegDecl::named(PtxType::B128, &["%q_clc"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_N", "%r_K", "%r_ldo", "%r_tm", "%r_tn", "%r_kt", "%r_total_tiles",
                "%r_tid", "%r_warp", "%r_lane", "%r_cx", "%r_cy", "%r_smem", "%r_tma_bars",
                "%r_mma_bars", "%r_clc_bar", "%r_sub_bar", "%r_taddr", "%r_clc_buf", "%r_rank",
                "%r_peer", "%r_tmem_base", "%r_sf_row", "%r_sf_col", "%r_kblks", "%r_kblk",
                "%r_sb_acc", "%r_sb_k", "%r_sb_u",
                "%r_stage", "%r_parity", "%r_sub_par", "%r_turn", "%r_clc_par", "%r_tile_idx",
                "%r_mt", "%r_nt", "%r_arow", "%r_bcol", "%r_bcol_u", "%r_dcol", "%r_lrow", "%r_grow",
                "%r_gcol", "%r_c1", "%r_tmp", "%r_kidx", "%r_sbase", "%r_bbase", "%r_boff",
                "%r_tma_bar", "%r_mma_bar", "%r_kcoord", "%r_da", "%r_db", "%r_mask", "%r_wbase",
                "%r_tcol", "%r_cvt", "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
                "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qib", "%r_qblk",
                "%r_qnblks", "%r_st0", "%r_st1", "%r_st2", "%r_t16", "%r_kbytes", "%r_koff",
                "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_src_row",
                "%r_work_idx", "%r_total_work", "%r_sp", "%r_kper", "%r_kstart", "%r_kend",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_a", "%rd_b", "%rd_sfa", "%rd_sfb", "%rd_bias",
                "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_os", "%rd_smem",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", ep_f_count),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_otscale", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_rs", "%f_cs", "%f_qinv", "%f_qsc", "%f_qenc", "%f_qheld", "%f_qheld6",
                "%f_qdec", "%f_qden", "%f_qodd", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];
    if has_step_scales {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_acc", total_ep_regs));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body,
    }
}

/// Emits Hopper (`sm_90a`) persistent cooperative / ping-pong warp-specialized `wgmma.mma_async`
/// GEMM with planar-snake L2 swizzle, `StepScales1x128`, fused epilogues, and arbitrary `(M, N, K)`.
fn build_stage4_hopper_wgmma(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bars_base = stage_stride * stages;
    let empty_bars_base = bars_base + stages * 8;
    // Ping-pong uses an independent second full-barrier array (`full_bars_1`) so Producer wakes
    // consumer WG 0 on even tile iterations and WG 1 on odd tile iterations, overlapping WG 0's
    // epilogue 100% with WG 1's WGMMA with zero deadlock (`empty_bar` count = 128 per WG!).
    let full_bars_1_base = empty_bars_base + stages * 8;
    let is_swiglu = req.epilogue.is_gated_packed();
    let (lbo, sbo) = swizzle_lbo_sbo(plan.swizzle);
    let desc_template = encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle);
    let desc_b_template = if let Some(b_swz) = b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swz, plan.tile_k);
        encode_smem_matrix_desc(0, b_lbo, b_sbo, 0, b_swz)
    } else {
        desc_template
    };
    let wk = req.dtype.wgmma_k();
    let k_subtiles = (plan.tile_k / wk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let empty_bar_count = if plan.pingpong { 128 } else { consumer_threads };
    let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
        tma_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let cwg_a_stride_bytes = if plan.pingpong { 0 } else { 64 * atom_bytes };
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let wgmma_n = plan.tile_n;
    let n_acc_regs = wgmma_n / 2;
    let n_groups = wgmma_n / 8;
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);

    let mut body = Vec::with_capacity(416);
    body.push("// Stage 4 Hopper warp-specialized persistent/ping-pong WGMMA GEMM".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
    body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
    body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    if has_step_scales {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb, %rd_sfb;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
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
    if req.output_dtype.is_block_quant() {
        body.push("ld.param.u64 %rd_os, [p_out_scales];".into());
        body.push("cvta.to.global.u64 %rd_os, %rd_os;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, false);
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    if is_swiglu {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
    body.push(format!("add.u32 %r_tm, %r_M, {};", plan.tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {};", plan.tile_m));
    body.push(format!("add.u32 %r_tn, %r_N, {};", plan.tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {};", plan.tile_n));
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));
    body.push("mul.lo.u32 %r_total_tiles, %r_tm, %r_tn;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {bars_base};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_base};"));
    body.push(format!("add.u32 %r_full_bars1, %r_smem, {full_bars_1_base};"));

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], 1;"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {empty_bar_count};"
        ));
        if plan.pingpong {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars1 + {off}], 1;"));
        }
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());

    // Producer warpgroup: release excess registers collectively, then retire non-issuing lanes
    // immediately so only elected thread 0 polls recycled empty-barrier phases and issues TMA
    // (eliminating any multi-warp parity race across stage wraps).
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"));
    body.push("@!%p_t0 bra L_PROD_EXIT;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_epar, 0;".into());
    body.push("mov.u32 %r_total_k, 0;".into());
    body.push("mov.u32 %r_piter, 0;".into());
    if plan.persistent {
        body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    } else {
        body.push("mad.lo.u32 %r_tile_idx, %r_cy, %r_tn, %r_cx;".into());
    }
    body.push("L_PROD_TILE:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_PROD_EXIT;".into());
    if plan.persistent {
        emit_planar_snake_coords(
            &mut body,
            "%r_tile_idx",
            "%r_tm",
            "%r_tn",
            plan.grid_block_n,
            "%r_mt",
            "%r_nt",
        );
    } else {
        body.push("mov.u32 %r_mt, %r_cy;".into());
        body.push("mov.u32 %r_nt, %r_cx;".into());
    }
    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
    if plan.pingpong {
        body.push("and.b32 %r_owner, %r_piter, 1;".into());
        body.push("setp.eq.u32 %p_cwg1, %r_owner, 1;".into());
        body.push("selp.u32 %r_fb_sel, %r_full_bars1, %r_full_bars, %p_cwg1;".into());
    } else {
        body.push("mov.u32 %r_fb_sel, %r_full_bars;".into());
    }
    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_PROD_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_PROD_NEXT_TILE;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_fbar, %r_fb_sel, %r_boff;".into());
    body.push("add.u32 %r_ebar, %r_empty_bars, %r_boff;".into());
    body.push(format!("setp.lt.u32 %p_pre, %r_total_k, {stages};"));
    body.push("@%p_pre bra L_PROD_ISSUE;".into());
    body.push("L_SPIN_EMPTY:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_ebar], %r_epar;".into());
    body.push("@!%p_wait bra L_SPIN_EMPTY;".into());
    body.push("L_PROD_ISSUE:".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push(format!(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
    ));
    body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {};", plan.tile_k));
    emit_tma_2d_atoms_stage4(
        &mut body,
        req.dtype,
        plan.swizzle,
        plan.tile_k,
        plan.tile_m,
        plan.tile_n,
        "%r_sbase",
        "%r_bbase",
        "%r_kcoord",
        "%r_arow",
        "%r_bcol",
        "%r_ldo",
        "%r_fbar",
        a_bytes,
        if is_swiglu { 2 } else { 0 },
        b_kn_swz,
    );
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("setp.ge.u32 %p_not_pre, %r_total_k, {stages};"));
    body.push("and.pred %p_flip, %p_wrap, %p_not_pre;".into());
    body.push("@%p_flip xor.b32 %r_epar, %r_epar, 1;".into());
    body.push("add.u32 %r_total_k, %r_total_k, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_PROD_K;".into());
    body.push("L_PROD_NEXT_TILE:".into());
    if plan.persistent {
        body.push("add.u32 %r_piter, %r_piter, 1;".into());
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {};", plan.active_ctas));
        body.push("bra L_PROD_TILE;".into());
    }
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    // Consumer warpgroup(s): cooperative (both WGs share each tile) or ping-pong (WG 0 takes even
    // tile iterations, WG 1 takes odd tile iterations, reading disjoint `full_bars`/`full_bars1`
    // and releasing `empty_bars` after WGMMA so epilogue overlaps the peer WG's MMA!).
    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride_bytes};"));
    body.push("setp.eq.u32 %p_cwg1, %r_cwg, 1;".into());
    if plan.pingpong {
        body.push("selp.u32 %r_fb_sel, %r_full_bars1, %r_full_bars, %p_cwg1;".into());
        body.push("mov.u32 %r_fpar_mask, 0;".into());
        body.push("mov.u32 %r_citer, %r_cwg;".into());
        body.push(format!("mad.lo.u32 %r_tile_idx, %r_cwg, {}, %r_cx;", plan.active_ctas));
    } else {
        body.push("mov.u32 %r_fb_sel, %r_full_bars;".into());
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_fpar, 0;".into());
        if plan.persistent {
            body.push("mov.u32 %r_tile_idx, %r_cx;".into());
        } else {
            body.push("mad.lo.u32 %r_tile_idx, %r_cy, %r_tn, %r_cx;".into());
        }
    }
    body.push("L_CONS_TILE:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_CONS_DONE;".into());
    if plan.persistent {
        emit_planar_snake_coords(
            &mut body,
            "%r_tile_idx",
            "%r_tm",
            "%r_tn",
            plan.grid_block_n,
            "%r_mt",
            "%r_nt",
        );
    } else {
        body.push("mov.u32 %r_mt, %r_cy;".into());
        body.push("mov.u32 %r_nt, %r_cx;".into());
    }
    if plan.pingpong {
        body.push("mul.lo.u32 %r_stage, %r_citer, %r_kt;".into());
        body.push(format!("rem.u32 %r_stage, %r_stage, {stages};"));
    }
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f_s{fi}, 0f00000000;"));
        }
    }

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_CONS_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_CONS_EPILOGUE;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_fbar, %r_fb_sel, %r_boff;".into());
    body.push("add.u32 %r_ebar, %r_empty_bars, %r_boff;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    if plan.pingpong {
        body.push("shr.u32 %r_fpar, %r_fpar_mask, %r_stage;".into());
        body.push("and.b32 %r_fpar, %r_fpar, 1;".into());
    }
    body.push("L_SPIN_FULL:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_fpar;".into());
    body.push("@!%p_wait bra L_SPIN_FULL;".into());
    if plan.pingpong {
        body.push("mov.u32 %r_bit, 1;".into());
        body.push("shl.b32 %r_bit, %r_bit, %r_stage;".into());
        body.push("xor.b32 %r_fpar_mask, %r_fpar_mask, %r_bit;".into());
    }
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
        }
    }
    body.push("wgmma.fence.sync.aligned;".into());
    let acc_list: String = (0..n_acc_regs).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
    for ks in 0..k_subtiles {
        let a_sub_off = tma_atom_subtile_offset(plan.tile_m, atom_bytes, k_sub_stride_bytes, ks);
        let b_sub_off = a_bytes
            + if let Some(b_ab) = b_kn_atom_bytes {
                ks * wk * b_ab
            } else {
                tma_atom_subtile_offset(plan.tile_n, atom_bytes, k_sub_stride_bytes, ks)
            };
        body.push("add.u32 %r_da, %r_sbase, %r_cwg_a;".into());
        if a_sub_off != 0 {
            body.push(format!("add.u32 %r_da, %r_da, {a_sub_off};"));
        }
        body.push("shr.u32 %r_da, %r_da, 4;".into());
        body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
        body.push(format!("add.u32 %r_db, %r_sbase, {b_sub_off};"));
        body.push("shr.u32 %r_db, %r_db, 4;".into());
        body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_da, %r_da;".into());
        body.push(format!("or.b64 %rd_da, %rd_da, {desc_template};"));
        body.push("cvt.u64.u32 %rd_db, %r_db;".into());
        body.push(format!("or.b64 %rd_db, %rd_db, {desc_b_template};"));
        body.push(format_hopper_wgmma_ss_inst_major(
            req.dtype,
            wgmma_n,
            wk,
            &acc_list,
            "%rd_da",
            "%rd_db",
            b_kn_swz.is_some(),
        ));
    }
    body.push("wgmma.commit_group.sync.aligned;".into());
    body.push("wgmma.wait_group.sync.aligned 0;".into());
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_ebar];".into());

    if has_step_scales {
        // Compute thread's two rows (`r_gr0`, `r_gr1`) and base col (`r_gc0`) for step-scale promotion.
        body.push("and.b32 %r_twg, %r_tid, 127;".into());
        body.push("shr.u32 %r_w4, %r_twg, 5;".into());
        body.push("and.b32 %r_ln, %r_twg, 31;".into());
        body.push("shr.u32 %r_grp, %r_ln, 2;".into());
        body.push("and.b32 %r_pr, %r_ln, 3;".into());
        body.push("shl.b32 %r_pr, %r_pr, 1;".into());
        body.push("shl.b32 %r_w4, %r_w4, 4;".into());
        body.push("add.u32 %r_gr0, %r_w4, %r_grp;".into());
        if !plan.pingpong {
            body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_gr0;".into());
        }
        body.push(format!("mad.lo.u32 %r_gr0, %r_mt, {}, %r_gr0;", plan.tile_m));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push(format!("mad.lo.u32 %r_gc0, %r_nt, {out_tile_n}, %r_pr;"));
        // Load row0/row1 scales.
        for (rreg, sreg, lbl) in [("%r_gr0", "%f_rs0", "L_HR0"), ("%r_gr1", "%f_rs1", "L_HR1")] {
            body.push(format!("mov.f32 {sreg}, 0f00000000;"));
            body.push(format!("setp.lt.u32 %p_m_ok, {rreg}, %r_M;"));
            body.push(format!("@!%p_m_ok bra {lbl};"));
            body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_M;".into());
            body.push(format!("cvt.u64.u32 %rd_ep_ptr, {rreg};"));
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
            body.push(format!("ld.global.f32 {sreg}, [%rd_ep_ptr];"));
            body.push(format!("{lbl}:"));
        }
        let half_groups = n_groups / 2;
        for g in 0..n_groups {
            let br = g * 4;
            let (base_c, is_up_g) = if is_swiglu && g >= half_groups {
                ((g - half_groups) * 8, true)
            } else {
                (g * 8, false)
            };
            let c0 = base_c;
            let c1 = c0 + 1;
            for (coff, r_even, r_odd, lbl) in [(c0, br, br + 2, format!("L_HC_{g}_0")), (c1, br + 1, br + 3, format!("L_HC_{g}_1"))] {
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                if is_up_g {
                    body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                }
                body.push("mov.f32 %f_cs, 0f00000000;".into());
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push(format!("@!%p_col_ok bra {lbl};"));
                body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_N;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
                body.push(format!("{lbl}:"));
                body.push(format!("mul.f32 %f_ep_tmp, %f{r_even}, %f_rs0;"));
                body.push(format!("fma.rn.f32 %f_s{r_even}, %f_ep_tmp, %f_cs, %f_s{r_even};"));
                body.push(format!("mul.f32 %f_ep_tmp, %f{r_odd}, %f_rs1;"));
                body.push(format!("fma.rn.f32 %f_s{r_odd}, %f_ep_tmp, %f_cs, %f_s{r_odd};"));
            }
        }
    }

    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    if !plan.pingpong {
        body.push("@%p_wrap xor.b32 %r_fpar, %r_fpar, 1;".into());
    }
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_CONS_K;".into());

    body.push("L_CONS_EPILOGUE:".into());
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f{fi}, %f_s{fi};"));
        }
    }
    // WGMMA Table 139 coordinates + fused epilogue with arbitrary `(M, N)` bounds predicates.
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    body.push("shl.b32 %r_w4, %r_w4, 4;".into());
    body.push("add.u32 %r_gr0, %r_w4, %r_grp;".into());
    if !plan.pingpong {
        body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_gr0;".into());
    }
    body.push(format!("mad.lo.u32 %r_gr0, %r_mt, {}, %r_gr0;", plan.tile_m));
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push(format!("mul.lo.u32 %r_gc_tile, %r_nt, {out_tile_n};"));
    body.push("add.u32 %r_gc0, %r_gc_tile, %r_pr;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());

    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_groups = if is_swiglu { n_groups / 2 } else { n_groups };
    if is_swiglu {
        // Concatenated halves `[gate | up]`: group `g` holds gate and `eff_groups + g` holds up
        // in identical Table 139 lane registers -> compute `silu(gate) * up` in place!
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
                    body.push(format!("@!%p_col_ok bra L_HSWSC_{g}_{sub};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body, &gr, &ur, "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                    );
                    body.push(format!("L_HSWSC_{g}_{sub}:"));
                }
                emit_gated_act_f32(&mut body, req.epilogue, &gr, "%f_ep_tmp", req.accurate);
                body.push(format!("mul.f32 {gr}, %f_ep_tmp, {ur};"));
            }
        }
    }
    if matches!(req.output_dtype, GemmOutputDType::MxFp8) {
        let blocks_32 = eff_groups / 4;
        for blk in 0..blocks_32 {
            let col_off = blk * 32;
            body.push(format!("add.u32 %r_bcol_ep, %r_gc_tile, {col_off};"));
            let mut r0_regs = Vec::with_capacity(8);
            let mut r1_regs = Vec::with_capacity(8);
            for sg in 0..4u32 {
                let g = blk * 4 + sg;
                let br = g * 4;
                r0_regs.push(format!("%f{br}"));
                r0_regs.push(format!("%f{}", br + 1));
                r1_regs.push(format!("%f{}", br + 2));
                r1_regs.push(format!("%f{}", br + 3));
            }
            if !is_swiglu
                && (!matches!(req.epilogue, GemmEpilogue::Plain)
                    || spec.epilogue_scales.has_input_scales())
            {
                for (row_reg, rok, regs, rtag) in [
                    ("%r_gr0", "%p_r0_ok", &r0_regs, "r0"),
                    ("%r_gr1", "%p_r1_ok", &r1_regs, "r1"),
                ] {
                    for sg in 0..4usize {
                        for sub in 0..2usize {
                            let reg = &regs[sg * 2 + sub];
                            let coff = sg * 8 + sub;
                            body.push("add.u32 %r_gcol, %r_bcol_ep, %r_pr;".into());
                            if coff > 0 {
                                body.push(format!("add.u32 %r_gcol, %r_gcol, {coff};"));
                            }
                            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                            body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                            body.push(format!("@!%p_store bra L_HMQE_{blk}_{rtag}_{sg}_{sub};"));
                            emit_apply_epilogue_input_scales_f32(
                                &mut body, reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                            );
                            emit_epilogue_elem_f32(
                                &mut body,
                                reg,
                                req.epilogue,
                                req.output_dtype,
                                req.accurate,
                                bias_ptr,
                                res_ptr,
                                None,
                                row_reg,
                                "%r_gcol",
                                "%r_ldo",
                            );
                            body.push(format!("L_HMQE_{blk}_{rtag}_{sg}_{sub}:"));
                        }
                    }
                }
            }
            emit_quadlane_block_quantize_store(
                &mut body,
                &r0_regs,
                GemmOutputDType::MxFp8,
                req.tiled_scales,
                "%rd_out",
                "%rd_os",
                None,
                "%r_gr0",
                "%p_r0_ok",
                "%r_bcol_ep",
                "%r_pr",
                "%r_ldo",
                &format!("hmx0_{blk}"),
            );
            emit_quadlane_block_quantize_store(
                &mut body,
                &r1_regs,
                GemmOutputDType::MxFp8,
                req.tiled_scales,
                "%rd_out",
                "%rd_os",
                None,
                "%r_gr1",
                "%p_r1_ok",
                "%r_bcol_ep",
                "%r_pr",
                "%r_ldo",
                &format!("hmx1_{blk}"),
            );
        }
    } else {
        for g in 0..eff_groups {
            let br = g * 4;
            for (row_reg, rok, reg_i, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HE0_{g}")),
                ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HE1_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HE2_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HE3_{g}")),
            ] {
                let reg = format!("%f{reg_i}");
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                if !is_swiglu {
                    emit_apply_epilogue_input_scales_f32(
                        &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                    );
                    emit_epilogue_elem_f32(
                        &mut body,
                        &reg,
                        req.epilogue,
                        req.output_dtype,
                        req.accurate,
                        bias_ptr,
                        res_ptr,
                        acc_in_ptr,
                        row_reg,
                        "%r_gcol",
                        "%r_ldo",
                    );
                }
                emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", row_reg, "%r_gcol", "%r_ldo");
                body.push(format!("{tag}:"));
            }
        }
    }
    if plan.pingpong {
        body.push("add.u32 %r_citer, %r_citer, 2;".into());
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {};", plan.active_ctas * 2));
        body.push("bra L_CONS_TILE;".into());
    } else if plan.persistent {
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {};", plan.active_ctas));
        body.push("bra L_CONS_TILE;".into());
    }

    body.push("L_CONS_DONE:".into());
    if req.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_prod", "%p_tdone", "%p_kdone", "%p_pre", "%p_wait", "%p_wrap",
                "%p_not_pre", "%p_flip", "%p_cwg1", "%p_m_ok", "%p_r0_ok", "%p_r1_ok", "%p_col_ok",
                "%p_store", "%p_ps0", "%p_sig_zero", "%p_qfin", "%p_qgt8", "%p_qpos",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qsi", "%b_qso", "%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_N", "%r_K", "%r_ldo", "%r_tm", "%r_tn", "%r_kt", "%r_total_tiles",
                "%r_tid", "%r_wg", "%r_cwg", "%r_cwg_a", "%r_cx", "%r_cy", "%r_smem",
                "%r_full_bars", "%r_empty_bars", "%r_full_bars1", "%r_fb_sel", "%r_stage",
                "%r_epar", "%r_fpar", "%r_fpar_mask", "%r_bit", "%r_total_k", "%r_piter",
                "%r_citer", "%r_owner", "%r_tile_idx", "%r_mt", "%r_nt", "%r_arow", "%r_bcol",
                "%r_bcol_u", "%r_kidx", "%r_boff", "%r_fbar", "%r_ebar", "%r_sbase", "%r_bbase",
                "%r_kcoord", "%r_da", "%r_db", "%r_twg", "%r_w4", "%r_ln", "%r_grp", "%r_lquad",
                "%r_pr", "%r_gr0", "%r_gr1", "%r_gc_tile", "%r_gc0", "%r_gcol", "%r_bcol_ep",
                "%r_cvt", "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
                "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qib", "%r_qblk",
                "%r_qnblks", "%r_st0", "%r_st1", "%r_st2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_sfa", "%rd_sfb", "%rd_bias", "%rd_b_col_s",
                "%rd_res", "%rd_acc_in", "%rd_out", "%rd_os", "%rd_smem", "%rd_da", "%rd_db",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_rs0",
                "%f_rs1", "%f_cs", "%f_qinv", "%f_qsc", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1",
                "%f_hk_sig",
            ],
        ),
    ];
    if has_step_scales {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_s", n_acc_regs));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body,
    }
}

/// Emits Stage 4 `2×2` warp-grid `mma.sync` persistent GEMM for Ampere (`sm_80`/`sm_86`),
/// Ada (`sm_89`), and Blackwell Consumer (`sm_120a`) with arbitrary `(M, N, K)` boundary masking,
/// planar-snake L2 swizzle, `StepScales1x128`, and full fused epilogues.
fn build_stage4_mma_sync(
    spec: Stage4GemmSpec,
    plan: GemmLaunchPlan,
    uses_tma: bool,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let atom_bytes = if uses_tma {
        tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k)
    } else {
        row_bytes
    };
    let swiz_mask = if uses_tma { plan.swizzle.tma_xor_mask() } else { 0 };
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bar_off = stage_stride * stages;
    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (plan.tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let subtiles_per_atom = (atom_bytes / k_sub_stride_bytes.max(1)).max(1);
    let a_swz_atom_bytes = plan.tile_m * atom_bytes;
    let b_swz_atom_bytes = plan.tile_n * atom_bytes;
    let m_atoms = ((plan.tile_m / 2) / 16).max(1);
    let n_atoms = ((plan.tile_n / 2) / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m = (plan.tile_m / 2).max(16);
    let warp_n = (plan.tile_n / 2).max(8);
    let warp_m_bytes = warp_m * atom_bytes;
    let warp_n_bytes = warp_n * atom_bytes;
    let is_swiglu = req.epilogue.is_gated_packed();
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );

    let mut body = Vec::with_capacity(448);
    body.push("// Stage 4 Ampere/Ada/SM120 persistent planar-snake mma.sync GEMM".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
        body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
        body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        body.push("ld.param.u64 %rd_b, [p_b];".into());
        body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if has_step_scales || is_block_scaled_in {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb, %rd_sfb;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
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
    if req.output_dtype.is_block_quant() {
        body.push("ld.param.u64 %rd_os, [p_out_scales];".into());
        body.push("cvta.to.global.u64 %rd_os, %rd_os;".into());
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    if matches!(req.output_dtype, GemmOutputDType::NvFp4)
        && !spec.epilogue_scales.has_out_tensor_scale_buf
    {
        body.push("ld.param.f32 %f_otscale, [p_out_tscale];".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, false);
    if is_swiglu {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
    // Row byte stride of K for `cp.async.cg` bounds checks.
    let k_elem_shift = match req.dtype {
        MmaDType::Tf32 => 2u32,
        MmaDType::Bf16 | MmaDType::F16 => 1u32,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 => 0u32,
    };
    if req.dtype.is_block_scaled_fp4() {
        body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
    } else if k_elem_shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {k_elem_shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }

    body.push(format!("add.u32 %r_tm, %r_M, {};", plan.tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {};", plan.tile_m));
    body.push(format!("add.u32 %r_tn, %r_N, {};", plan.tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {};", plan.tile_n));
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));
    body.push("mul.lo.u32 %r_total_tiles, %r_tm, %r_tn;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push(format!("add.u32 %r_bars, %r_smem, {bar_off};"));
    if uses_tma {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            let off = s * 8;
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {off}], 1;"));
        }
        body.push("L_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.push(format!("mov.b32 %r_sfa, 0x{unit_sf:08X};"));
        body.push(format!("mov.b32 %r_sfb, 0x{unit_sf:08X};"));
    }

    // Precompute warp & lane `ldmatrix` offsets once.
    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    body.push("and.b32 %r_l0, %r_tid, 15;".into());
    body.push("and.b32 %r_l1, %r_tid, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {atom_bytes}, %r_l1;"));
    body.push("and.b32 %r_l0, %r_tid, 7;".into());
    body.push("and.b32 %r_l1, %r_tid, 8;".into());
    body.push("shl.b32 %r_l1, %r_l1, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r_l0, {atom_bytes}, %r_l1;"));
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    body.push("and.b32 %r_a_lane_hi, %r_lquad, 1;".into());
    body.push("shl.b32 %r_a_lane_hi, %r_a_lane_hi, 3;".into());

    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    if plan.persistent {
        body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    } else {
        body.push("mad.lo.u32 %r_tile_idx, %r_cy, %r_tn, %r_cx;".into());
    }

    body.push("L_TILE_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_EXIT;".into());
    if plan.persistent {
        emit_planar_snake_coords(
            &mut body,
            "%r_tile_idx",
            "%r_tm",
            "%r_tn",
            plan.grid_block_n,
            "%r_mt",
            "%r_nt",
        );
    } else {
        body.push("mov.u32 %r_mt, %r_cy;".into());
        body.push("mov.u32 %r_nt, %r_cx;".into());
    }
    let out_tile_n = if is_swiglu { plan.tile_n / 2 } else { plan.tile_n };
    let warp_out_n = if is_swiglu { warp_n / 2 } else { warp_n };
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase_tile, %r_wni, {warp_out_n}, %r_bcol;"));
    body.push("add.u32 %r_cbase, %r_cbase_tile, %r_pr;".into());
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_K_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_EPILOGUE;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));

    if uses_tma {
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push("add.u32 %r_fbar, %r_bars, %r_boff;".into());
        body.push("@!%p_t0 bra L_WAIT_TMA;".into());
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
        ));
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            plan.tile_k / 2
        } else {
            plan.tile_k
        };
        body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {tma_k_step};"));
        emit_tma_2d_atoms_stage4(
            &mut body,
            req.dtype,
            plan.swizzle,
            plan.tile_k,
            plan.tile_m,
            plan.tile_n,
            "%r_sbase",
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%r_ldo",
            "%r_fbar",
            a_bytes,
            if is_swiglu { 4 } else { 0 },
            None,
        );
        body.push("L_WAIT_TMA:".into());
        body.push("L_SPIN_TMA:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_par;".into());
        body.push("@!%p_wait bra L_SPIN_TMA;".into());
    } else {
        // Dual-path aligned 16B `cp.async.cg` / naturally aligned scalar fallback (arbitrary K!).
        body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));
        emit_stage_rowmajor_tile_to_smem(
            &mut body,
            req.dtype,
            plan.tile_m,
            plan.tile_k,
            plan.threads_per_block,
            "%r_sbase",
            0,
            "%rd_a",
            "%r_kbytes",
            "%r_koff",
            TileRowSource::Direct {
                base_row: "%r_arow",
                row_lim: "%r_M",
            },
            false,
            "MA",
        );
        let b_row_src = if is_swiglu {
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
            body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {};", plan.tile_k));
            emit_stage_kn_b_tile_to_smem(
                &mut body,
                req.dtype,
                plan.tile_n,
                plan.tile_k,
                plan.threads_per_block,
                "%r_sbase",
                a_bytes,
                "%rd_b",
                "%r_N",
                "%r_K",
                "%r_kcoord",
                b_row_src,
                false,
                "MB",
            );
        } else {
            emit_stage_rowmajor_tile_to_smem(
                &mut body,
                req.dtype,
                plan.tile_n,
                plan.tile_k,
                plan.threads_per_block,
                "%r_sbase",
                a_bytes,
                "%rd_b",
                "%r_kbytes",
                "%r_koff",
                b_row_src,
                false,
                "MB",
            );
        }
        body.push("cp.async.commit_group;".into());
        body.push("cp.async.wait_group 0;".into());
        body.push("bar.sync 0;".into());
    }

    // 2×2 warp-grid `ldmatrix` + `mma.sync.aligned.m16n8` (with optional `StepScales1x128` 4-reg
    // partial promotion or SM120 block-scaled `mxf4nvf4` / `mxf4` / `mxf8f6f4` scale loads).
    if has_step_scales {
        for mi in 0..m_atoms {
            body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
            body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
            for (rreg, sreg, lbl) in [
                ("%r_gr0", "%f_rs0", format!("L_MR0_{mi}")),
                ("%r_gr1", "%f_rs1", format!("L_MR1_{mi}")),
            ] {
                body.push(format!("mov.f32 {sreg}, 0f00000000;"));
                body.push(format!("setp.lt.u32 %p_r0_ok, {rreg}, %r_M;"));
                body.push(format!("@!%p_r0_ok bra {lbl};"));
                body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_M;".into());
                body.push(format!("cvt.u64.u32 %rd_ep_ptr, {rreg};"));
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
                body.push(format!("ld.global.f32 {sreg}, [%rd_ep_ptr];"));
                body.push(format!("{lbl}:"));
            }
            for ni in 0..n_atoms {
                body.push("mov.f32 %f_p0, 0f00000000;".into());
                body.push("mov.f32 %f_p1, 0f00000000;".into());
                body.push("mov.f32 %f_p2, 0f00000000;".into());
                body.push("mov.f32 %f_p3, 0f00000000;".into());
                for ks in 0..k_subtiles {
                    let atom = ks / subtiles_per_atom;
                    let inner = ks % subtiles_per_atom;
                    let sub_off = inner * k_sub_stride_bytes;
                    let a_blk_off = atom * a_swz_atom_bytes;
                    let b_blk_off = atom * b_swz_atom_bytes;
                    let a_in_atom = mi * 16 * atom_bytes + sub_off;
                    body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
                    if a_in_atom > 0 {
                        body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in_atom};"));
                    }
                    if swiz_mask != 0 {
                        body.push("shr.u32 %r_swz, %r_aaddr, 3;".into());
                        body.push(format!("and.b32 %r_swz, %r_swz, {swiz_mask};"));
                        body.push("xor.b32 %r_aaddr, %r_aaddr, %r_swz;".into());
                    }
                    if a_blk_off > 0 {
                        body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_blk_off};"));
                    }
                    body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
                    body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
                    let b_in_atom = ni * 8 * atom_bytes + sub_off;
                    body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                    if b_in_atom > 0 {
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {b_in_atom};"));
                    }
                    if swiz_mask != 0 {
                        body.push("shr.u32 %r_swz, %r_baddr, 3;".into());
                        body.push(format!("and.b32 %r_swz, %r_swz, {swiz_mask};"));
                        body.push("xor.b32 %r_baddr, %r_baddr, %r_swz;".into());
                    }
                    let b_base_off = a_bytes + b_blk_off;
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_base_off};"));
                    body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                    body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                    body.push(req.dtype.mma_sync_instruction(
                        "{%f_p0,%f_p1,%f_p2,%f_p3}",
                        "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                        "{%r_fb0,%r_fb1}",
                        "{%f_p0,%f_p1,%f_p2,%f_p3}",
                        "%r_sfa",
                        "%r_sfb",
                    ));
                }
                let fbase = (mi * n_atoms + ni) * 4;
                let half_atoms = n_atoms / 2;
                let (ni_eff, is_up_a) = if is_swiglu && ni >= half_atoms {
                    (ni - half_atoms, true)
                } else {
                    (ni, false)
                };
                for (coff, sreg, lbl) in [
                    (ni_eff * 8, "%f_cs0", format!("L_MC0_{mi}_{ni}")),
                    (ni_eff * 8 + 1, "%f_cs1", format!("L_MC1_{mi}_{ni}")),
                ] {
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    if is_up_a {
                        body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                    }
                    body.push(format!("mov.f32 {sreg}, 0f00000000;"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                    body.push(format!("@!%p_col_ok bra {lbl};"));
                    body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_N;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                    body.push(format!("ld.global.f32 {sreg}, [%rd_ep_ptr];"));
                    body.push(format!("{lbl}:"));
                }
                // Exact `scaled_partial` order: `(partial * row_scale) * col_scale`.
                body.push("mul.f32 %f_ep_tmp, %f_p0, %f_rs0;".into());
                body.push(format!("fma.rn.f32 %f{fbase}, %f_ep_tmp, %f_cs0, %f{fbase};"));
                body.push("mul.f32 %f_ep_tmp, %f_p1, %f_rs0;".into());
                body.push(format!("fma.rn.f32 %f{}, %f_ep_tmp, %f_cs1, %f{};", fbase + 1, fbase + 1));
                body.push("mul.f32 %f_ep_tmp, %f_p2, %f_rs1;".into());
                body.push(format!("fma.rn.f32 %f{}, %f_ep_tmp, %f_cs0, %f{};", fbase + 2, fbase + 2));
                body.push("mul.f32 %f_ep_tmp, %f_p3, %f_rs1;".into());
                body.push(format!("fma.rn.f32 %f{}, %f_ep_tmp, %f_cs1, %f{};", fbase + 3, fbase + 3));
            }
        }
    } else {
        let (blk_shift, blk_size, scale_vec, unit_byte) = if matches!(req.dtype, MmaDType::NvFp4) {
            (4u32, 16u32, 4u32, 0x38u8)
        } else if matches!(req.dtype, MmaDType::MxFp4) {
            (5u32, 32u32, 2u32, 0x7Fu8)
        } else {
            (5u32, 32u32, 1u32, 0x7Fu8)
        };
        let fast_u32_scales = matches!(req.dtype, MmaDType::NvFp4);
        if is_block_scaled_in {
            body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
        }
        for ks in 0..k_subtiles {
            let atom = ks / subtiles_per_atom;
            let inner = ks % subtiles_per_atom;
            let sub_off = inner * k_sub_stride_bytes;
            let a_blk_off = atom * a_swz_atom_bytes;
            let b_blk_off = atom * b_swz_atom_bytes;
            if is_block_scaled_in {
                body.push(format!("mul.lo.u32 %r_kblk, %r_kidx, {};", plan.tile_k / blk_size));
                if ks > 0 {
                    body.push(format!("add.u32 %r_kblk, %r_kblk, {};", ks * scale_vec));
                }
            }
            for mi in 0..m_atoms {
                if is_block_scaled_in {
                    // PTX §9.7.16.3 Figure 46 (`threadA = 0`): quad `r % 8`, pos `r / 8` (`0` -> rows 0..7, `1` -> rows 8..15).
                    body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
                    body.push("add.u32 %r_gr0, %r_gr0, %r_a_lane_hi;".into());
                    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
                    emit_load_block_scale_word(
                        &mut body,
                        "%rd_sfa",
                        "%r_gr0",
                        "%p_r0_ok",
                        "%r_kblk",
                        "%r_kblks",
                        scale_vec,
                        fast_u32_scales,
                        unit_byte,
                        "%r_sfa",
                        &format!("sa_{ks}_{mi}"),
                    );
                }
                let a_in_atom = mi * 16 * atom_bytes + sub_off;
                body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
                if a_in_atom > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in_atom};"));
                }
                if swiz_mask != 0 {
                    body.push("shr.u32 %r_swz, %r_aaddr, 3;".into());
                    body.push(format!("and.b32 %r_swz, %r_swz, {swiz_mask};"));
                    body.push("xor.b32 %r_aaddr, %r_aaddr, %r_swz;".into());
                }
                if a_blk_off > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_blk_off};"));
                }
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
                body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
                for ni in 0..n_atoms {
                    if is_block_scaled_in {
                        // PTX §9.7.16.3 Figure 47 (`threadB = 0`): lane `4 * n` (quad `n`).
                        let half_atoms = n_atoms / 2;
                        let (ni_eff, is_up_a) = if is_swiglu && ni >= half_atoms {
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
                            &mut body,
                            "%rd_sfb",
                            "%r_gcol",
                            "%p_col_ok",
                            "%r_kblk",
                            "%r_kblks",
                            scale_vec,
                            fast_u32_scales,
                            unit_byte,
                            "%r_sfb",
                            &format!("sb_{ks}_{mi}_{ni}"),
                        );
                    }
                    let b_in_atom = ni * 8 * atom_bytes + sub_off;
                    body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                    if b_in_atom > 0 {
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {b_in_atom};"));
                    }
                    if swiz_mask != 0 {
                        body.push("shr.u32 %r_swz, %r_baddr, 3;".into());
                        body.push(format!("and.b32 %r_swz, %r_swz, {swiz_mask};"));
                        body.push("xor.b32 %r_baddr, %r_baddr, %r_swz;".into());
                    }
                    let b_base_off = a_bytes + b_blk_off;
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_base_off};"));
                    body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                    body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                    let fbase = (mi * n_atoms + ni) * 4;
                    let d_reg = format!("{{%f{fbase},%f{},%f{},%f{}}}", fbase + 1, fbase + 2, fbase + 3);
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
    }
    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_K_LOOP;".into());

    // Bounds-checked fused epilogue for `mma.sync.m16n8`.
    body.push("L_EPILOGUE:".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let out_tscale = matches!(req.output_dtype, GemmOutputDType::NvFp4).then_some("%f_otscale");
    let eff_atoms = if is_swiglu { n_atoms / 2 } else { n_atoms };
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
        if is_swiglu {
            // Concatenated halves `[gate | up]`: atom `ni` holds gate and `ni + eff_atoms` holds up
            // in identical lane registers -> compute `silu(gate) * up` in place!
            for ni in 0..eff_atoms {
                let gb = (mi * n_atoms + ni) * 4;
                let ub = (mi * n_atoms + ni + eff_atoms) * 4;
                for sub in 0..4u32 {
                    let gr = format!("%f{}", gb + sub);
                    let ur = format!("%f{}", ub + sub);
                    if spec.epilogue_scales.has_input_scales() {
                        let coff = ni * 8 + (sub & 1);
                        body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                        body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                        body.push(format!("@!%p_col_ok bra L_MSWSC_{mi}_{ni}_{sub};"));
                        emit_apply_gated_input_scales_f32(
                            &mut body, &gr, &ur, "%r_gcol", "%r_ldo",
                            spec.epilogue_scales, b_col_ptr,
                        );
                        body.push(format!("L_MSWSC_{mi}_{ni}_{sub}:"));
                    }
                    emit_gated_act_f32(&mut body, req.epilogue, &gr, "%f_ep_tmp", req.accurate);
                    body.push(format!("mul.f32 {gr}, %f_ep_tmp, {ur};"));
                }
            }
        }
        if req.output_dtype.is_block_quant() {
            let group_span = if matches!(req.output_dtype, GemmOutputDType::NvFp4) { 2u32 } else { 4u32 };
            let col_span = group_span * 8;
            let n_blks = eff_atoms / group_span;
            for blk in 0..n_blks {
                body.push(format!("add.u32 %r_bcol_ep, %r_cbase_tile, {};", blk * col_span));
                let mut r0_regs = Vec::with_capacity((group_span * 2) as usize);
                let mut r1_regs = Vec::with_capacity((group_span * 2) as usize);
                for sg in 0..group_span {
                    let ni = blk * group_span + sg;
                    let fb = (mi * n_atoms + ni) * 4;
                    r0_regs.push(format!("%f{fb}"));
                    r0_regs.push(format!("%f{}", fb + 1));
                    r1_regs.push(format!("%f{}", fb + 2));
                    r1_regs.push(format!("%f{}", fb + 3));
                }
                if !is_swiglu
                    && (!matches!(req.epilogue, GemmEpilogue::Plain)
                        || spec.epilogue_scales.has_input_scales())
                {
                    for (row_reg, rok, regs, rtag) in [
                        ("%r_gr0", "%p_r0_ok", &r0_regs, "r0"),
                        ("%r_gr1", "%p_r1_ok", &r1_regs, "r1"),
                    ] {
                        for sg in 0..(group_span as usize) {
                            for sub in 0..2usize {
                                let reg = &regs[sg * 2 + sub];
                                let coff = sg * 8 + sub;
                                body.push("add.u32 %r_gcol, %r_bcol_ep, %r_pr;".into());
                                if coff > 0 {
                                    body.push(format!("add.u32 %r_gcol, %r_gcol, {coff};"));
                                }
                                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                                body.push(format!("@!%p_store bra L_MMQE_{mi}_{blk}_{rtag}_{sg}_{sub};"));
                                emit_apply_epilogue_input_scales_f32(
                                    &mut body, reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                                );
                                emit_epilogue_elem_f32(
                                    &mut body,
                                    reg,
                                    req.epilogue,
                                    req.output_dtype,
                                    req.accurate,
                                    bias_ptr,
                                    res_ptr,
                                    None,
                                    row_reg,
                                    "%r_gcol",
                                    "%r_ldo",
                                );
                                body.push(format!("L_MMQE_{mi}_{blk}_{rtag}_{sg}_{sub}:"));
                            }
                        }
                    }
                }
                emit_quadlane_block_quantize_store(
                    &mut body,
                    &r0_regs,
                    req.output_dtype,
                    req.tiled_scales,
                    "%rd_out",
                    "%rd_os",
                    out_tscale,
                    "%r_gr0",
                    "%p_r0_ok",
                    "%r_bcol_ep",
                    "%r_pr",
                    "%r_ldo",
                    &format!("mq0_{mi}_{blk}"),
                );
                emit_quadlane_block_quantize_store(
                    &mut body,
                    &r1_regs,
                    req.output_dtype,
                    req.tiled_scales,
                    "%rd_out",
                    "%rd_os",
                    out_tscale,
                    "%r_gr1",
                    "%p_r1_ok",
                    "%r_bcol_ep",
                    "%r_pr",
                    "%r_ldo",
                    &format!("mq1_{mi}_{blk}"),
                );
            }
            continue;
        }
        for ni in 0..eff_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            for (rreg, rok, ri, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_ME0_{mi}_{ni}")),
                ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_ME1_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_ME2_{mi}_{ni}")),
                ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_ME3_{mi}_{ni}")),
            ] {
                let reg = format!("%f{ri}");
                body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                if !is_swiglu {
                    emit_apply_epilogue_input_scales_f32(
                        &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                    );
                    emit_epilogue_elem_f32(
                        &mut body,
                        &reg,
                        req.epilogue,
                        req.output_dtype,
                        req.accurate,
                        bias_ptr,
                        res_ptr,
                        acc_in_ptr,
                        rreg,
                        "%r_gcol",
                        "%r_ldo",
                    );
                }
                emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
                body.push(format!("{tag}:"));
            }
        }
    }
    if plan.persistent {
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {};", plan.active_ctas));
        body.push("bra L_TILE_LOOP;".into());
    }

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
                "%p_t0", "%p_tdone", "%p_kdone", "%p_wait", "%p_wrap", "%p_v", "%p_r_in",
                "%p_k_in", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store", "%p_ps0",
                "%p_sig_zero", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos", "%p_kb_ok",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb",
                "%b_qsi", "%b_qso", "%b_qf16x2", "%b_qpair",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_N", "%r_K", "%r_ldo", "%r_kbytes", "%r_tm", "%r_tn", "%r_kt",
                "%r_total_tiles", "%r_tid", "%r_cx", "%r_cy", "%r_smem", "%r_t16", "%r_bars",
                "%r_w", "%r_wmi", "%r_wni", "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb",
                "%r_stage", "%r_par", "%r_tile_idx", "%r_mt", "%r_nt", "%r_arow", "%r_bcol",
                "%r_bcol_u", "%r_bcol_g1", "%r_bcol_u1", "%r_src_row",
                "%r_kidx", "%r_sbase", "%r_bbase", "%r_boff", "%r_fbar", "%r_kcoord", "%r_koff",
                "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr", "%r_swz",
                "%r_ln", "%r_grp", "%r_lquad", "%r_pr", "%r_a_lane_hi", "%r_rbase", "%r_cbase_tile",
                "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol", "%r_bcol_ep", "%r_cvt",
                "%r_kblks", "%r_kblk", "%r_sb_acc", "%r_sb_k", "%r_sb_u",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
                "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qib", "%r_qblk",
                "%r_qnblks", "%r_st0", "%r_st1", "%r_st2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_a", "%rd_b", "%rd_sfa", "%rd_sfb", "%rd_bias",
                "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_os", "%rd_smem",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_p0", "%f_p1", "%f_p2", "%f_p3", "%f_rs0", "%f_rs1", "%f_cs0", "%f_cs1",
                "%f_ab_ts", "%f_otscale", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_qinv", "%f_qsc", "%f_qenc", "%f_qheld", "%f_qheld6", "%f_qdec", "%f_qden",
                "%f_qodd", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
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
            reqnctapercluster: (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body,
    }
}

/// Emits a complete, hardware-certified Stage 4 dense/persistent GEMM kernel across `sm_80`..`sm_120a`.
pub fn emit_stage4_gemm_ptx(spec: Stage4GemmSpec) -> Result<GeneratedKernel, GemmPlanError> {
    let facts = GemmHardwareFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_stage4_gemm_ptx_with_facts(spec, facts)
}

/// Emits a Stage 4 dense GEMM kernel forced onto the direct-overwrite (`splits = 1`) schedule so
/// raw FFI / non-pre-zeroing backends never require pre-zeroed reduction outputs.
pub fn emit_stage4_gemm_ptx_overwrite(
    spec: Stage4GemmSpec,
) -> Result<GeneratedKernel, GemmPlanError> {
    let facts = GemmHardwareFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_stage4_gemm_ptx_inner(spec, facts, false)
}

/// Emits a Stage 4 dense/persistent GEMM kernel under explicit target [`GemmHardwareFacts`]
/// (e.g., tighter device `max_smem_bytes` or exact `multiprocessors` reported by XLA).
pub fn emit_stage4_gemm_ptx_with_facts(
    spec: Stage4GemmSpec,
    facts: GemmHardwareFacts,
) -> Result<GeneratedKernel, GemmPlanError> {
    emit_stage4_gemm_ptx_inner(spec, facts, true)
}

fn emit_stage4_gemm_ptx_inner(
    spec: Stage4GemmSpec,
    facts: GemmHardwareFacts,
    allow_dense_split_k: bool,
) -> Result<GeneratedKernel, GemmPlanError> {
    if !matches!(spec.req.kind, GemmKernelKind::Dense) || facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if spec.epilogue_scales.has_out_tensor_scale_buf
        && !matches!(spec.req.output_dtype, GemmOutputDType::NvFp4)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let (plan, b_kn_swz) =
        derive_gemm_plan_for_layout_and_split(spec.req, facts, spec.b_kn, allow_dense_split_k)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let uses_tma = if spec.b_kn {
        b_kn_swz.is_some()
    } else {
        plan.uses_tma
    };
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let kernel_name = format!(
        "rime_gemm_s4_{}_{}_{}_{}_{}{}{}{}_{}",
        spec.req.dtype.ptx_elem(),
        spec.req.output_dtype.tag(),
        spec.req.epilogue.tag(),
        spec.req.scale_mode.tag(),
        if plan.uses_clc {
            "clc"
        } else if plan.pingpong {
            "pp"
        } else if plan.persistent {
            "persist"
        } else {
            "grid"
        },
        if spec.b_kn { "_kn" } else { "" },
        sc_tag,
        if spec.req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let uses_tcgen05 = matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && (uses_tma || spec.req.dtype.is_block_scaled_fp4());
    let exec_family = if uses_tcgen05 {
        NvidiaIsaFamily::BlackwellTcgen05Tmem
    } else if matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma) && uses_tma {
        NvidiaIsaFamily::HopperWgmmaTma
    } else if matches!(plan.family, NvidiaIsaFamily::BlackwellConsumerMmaTma) {
        NvidiaIsaFamily::BlackwellConsumerMmaTma
    } else {
        NvidiaIsaFamily::AmpereAdaMmaSync
    };
    let isa_plan =
        legalize_gemm_isa_request(spec.target_sm, spec.req, plan, exec_family, uses_tma)?;
    let (params, mut formal_abi) =
        build_stage4_gemm_abi_and_params(spec, plan, exec_family, uses_tma, b_kn_swz)?;

    let kernel = if uses_tcgen05 {
        build_stage4_blackwell_tcgen05(spec, plan, uses_tma, b_kn_swz, kernel_name, params)
    } else if !uses_tma {
        if spec.req.dtype.is_block_scaled_fp4()
            && !matches!(plan.family, NvidiaIsaFamily::BlackwellConsumerMmaTma)
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        build_stage4_mma_sync(spec, plan, false, kernel_name, params)
    } else {
        match plan.family {
            NvidiaIsaFamily::BlackwellTcgen05Tmem => {
                build_stage4_blackwell_tcgen05(spec, plan, true, b_kn_swz, kernel_name, params)
            }
            NvidiaIsaFamily::HopperWgmmaTma => {
                build_stage4_hopper_wgmma(spec, plan, b_kn_swz, kernel_name, params)
            }
            NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
                build_stage4_mma_sync(spec, plan, true, kernel_name, params)
            }
        }
    };

    audit_kernel_ir(&kernel).map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module
        .emit_text()
        .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;

    Ok(GeneratedKernel {
        plan: isa_plan,
        smem_bytes: plan.smem_bytes,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        uses_tma,
        formal_abi,
        module,
        ptx_text,
    })
}
