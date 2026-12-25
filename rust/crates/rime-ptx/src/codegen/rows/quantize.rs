//! Stage 4 Warp-Native Block-Scaled Quantization (`MxFp8` & `NvFp4`), MoE `TopKRouter`,
//! and Zero-Atomic Routed Gather (`GatherSum` & `GatherDot`) PTX emitters.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    BLOCK_QUANT_DUAL_SMEM_BYTES, BlockQuantFormat, BlockQuantizeSpec, GateActivation,
    GatherRowKind, GatherRowSpec, RowLaunchPlan, RowSpecError, RouterSpec,
    validate_block_quant_spec, validate_gather_row_spec, validate_router_spec,
};
use crate::codegen::rows::primitives::{
    PlannedRowKernel, RESULTS, ReduceOp, emit_block_reduce_f32, emit_block_reduce_f32_disjoint,
    emit_f32_order_key_u32, emit_gate_act_f32, emit_mxfp8_scale_from_peak,
    emit_nvfp4_scale_from_peak, emit_results_store, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, emit_scale_tile_byte_offset,
    emit_subwarp_max_u32, emit_warp_argmax_key_idx_val, emit_warp_reduce_f32,
    finalize_planned_row_kernel, io_to_buffer_dtype, plan_row_kernel, results_per_store,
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

fn plan_block_quantize_single_inner(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
    threads: u32,
) -> Result<PlannedRowKernel, RowSpecError> {
    let is_fp4 = matches!(spec.format, BlockQuantFormat::NvFp4);
    let block_sz: u32 = if is_fp4 { 16 } else { 32 };
    let pack: u32 = if is_fp4 { 2 } else { 1 };
    let elems_per_cta = threads;

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let u8_mask = dtype_bit(BufferDType::U8);
    let f8_mask = dtype_bit(BufferDType::F8E4M3Fn);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let row_dim: u8 = if spec.batched { 1 } else { 0 };
    let col_dim: u8 = if spec.batched { 2 } else { 1 };
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: row_dim };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: col_dim };

    let (x_dim0, x_dim1) = if spec.transpose {
        let m0 = if spec.tiled_scales {
            DimConstraint::MultipleOf(4 * block_sz)
        } else {
            DimConstraint::MultipleOf(block_sz)
        };
        let m1 = if spec.tiled_scales { DimConstraint::MultipleOf(128) } else { d_any };
        (m0, m1)
    } else if spec.fused_gated_swiglu {
        let m0 = if spec.tiled_scales { DimConstraint::MultipleOf(128) } else { d_any };
        let m1 = if spec.tiled_scales {
            DimConstraint::MultipleOf(2 * 4 * block_sz)
        } else {
            DimConstraint::MultipleOf(2 * block_sz)
        };
        (m0, m1)
    } else {
        let m0 = if spec.tiled_scales { DimConstraint::MultipleOf(128) } else { d_any };
        let m1 = if spec.tiled_scales {
            DimConstraint::MultipleOf(4 * block_sz)
        } else {
            DimConstraint::MultipleOf(block_sz)
        };
        (m0, m1)
    };

    let (code_across, code_along) = if spec.transpose {
        (eq_c, DimConstraint::DivArgDim { arg: 0, dim: row_dim, div: pack as u16 })
    } else if spec.fused_gated_swiglu {
        (eq_r, DimConstraint::DivArgDim { arg: 0, dim: col_dim, div: 2 })
    } else {
        (eq_r, DimConstraint::DivArgDim { arg: 0, dim: col_dim, div: pack as u16 })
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

    let scale_mask = if is_fp4 { f8_mask | u8_mask } else { u8_mask };
    let scale_spec = if spec.tiled_scales {
        let (sa_dim, sb_dim, sdiv) = if spec.transpose {
            (col_dim, row_dim, (4 * block_sz) as u16)
        } else if spec.fused_gated_swiglu {
            (row_dim, col_dim, (2 * 4 * block_sz) as u16)
        } else {
            (row_dim, col_dim, (4 * block_sz) as u16)
        };
        if spec.batched {
            FormalBufferSpec { dtype_mask: scale_mask, rank: Some(4), dims: [eq_b, DimConstraint::DivArgDim { arg: 0, dim: sa_dim, div: 128 }, DimConstraint::DivArgDim { arg: 0, dim: sb_dim, div: sdiv }, DimConstraint::Fixed(512), DimConstraint::AnyPos], same_dtype_as_arg: None }
        } else {
            FormalBufferSpec { dtype_mask: scale_mask, rank: Some(4), dims: [DimConstraint::DivArgDim { arg: 0, dim: sa_dim, div: 128 }, DimConstraint::DivArgDim { arg: 0, dim: sb_dim, div: sdiv }, DimConstraint::Fixed(32), DimConstraint::Fixed(16), DimConstraint::AnyPos], same_dtype_as_arg: None }
        }
    } else {
        let (sa, sb_dim, sdiv) = if spec.transpose {
            (eq_c, row_dim, block_sz as u16)
        } else if spec.fused_gated_swiglu {
            (eq_r, col_dim, (2 * block_sz) as u16)
        } else {
            (eq_r, col_dim, block_sz as u16)
        };
        FormalBufferSpec {
            dtype_mask: scale_mask,
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched {
                [eq_b, sa, DimConstraint::DivArgDim { arg: 0, dim: sb_dim, div: sdiv }, d_any, d_any]
            } else {
                [sa, DimConstraint::DivArgDim { arg: 0, dim: sb_dim, div: sdiv }, d_any, d_any, d_any]
            },
            same_dtype_as_arg: None,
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

    params.push(PtxParam { name: "p_codes".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
    scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    let mut ret_specs = vec![code_spec, scale_spec];

    if spec.keep_activation {
        params.push(PtxParam { name: "p_kept".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(2));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched {
                [eq_b, eq_r, DimConstraint::DivArgDim { arg: 0, dim: col_dim, div: 2 }, d_any, d_any]
            } else {
                [eq_r, DimConstraint::DivArgDim { arg: 0, dim: col_dim, div: 2 }, d_any, d_any, d_any]
            },
            same_dtype_as_arg: Some(0),
        });
    }
    if spec.batched {
        params.push(PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: row_dim },
        if spec.fused_gated_swiglu {
            ScalarParamRule::EqArgDiv { arg: 0, dim: col_dim, div: 2 }
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: col_dim }
        },
    ]);
    if is_fp4 && !spec.dynamic_tensor_scale {
        params.push(PtxParam { name: "p_tensor_scale".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }

    let (grid0, grid1) = if spec.transpose {
        (
            GridDimRule::EqArgDim { arg: 0, dim: col_dim },
            GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: elems_per_cta, mul: 1 },
        )
    } else if spec.fused_gated_swiglu {
        (
            GridDimRule::EqArgDim { arg: 0, dim: row_dim },
            GridDimRule::CeilDivArgDim { arg: 0, dim: col_dim, div: 2 * elems_per_cta, mul: 1 },
        )
    } else {
        (
            GridDimRule::EqArgDim { arg: 0, dim: row_dim },
            GridDimRule::CeilDivArgDim { arg: 0, dim: col_dim, div: elems_per_cta, mul: 1 },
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
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [grid0, grid1, grid2],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let min_cta = if threads <= 512 && threads * 2 <= facts.resident_threads { 2 } else { 1 };
    plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        threads,
        min_cta,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )
}

fn plan_block_quantize_dual_inner(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
    threads: u32,
) -> Result<PlannedRowKernel, RowSpecError> {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let u8_mask = dtype_bit(BufferDType::U8);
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
                FormalBufferSpec { dtype_mask: u8_mask, rank: Some(4), dims: [eq_b, DimConstraint::DivArgDim { arg: 0, dim: across_dim, div: 128 }, DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 128 }, DimConstraint::Fixed(512), DimConstraint::AnyPos], same_dtype_as_arg: None }
            } else {
                FormalBufferSpec { dtype_mask: u8_mask, rank: Some(4), dims: [DimConstraint::DivArgDim { arg: 0, dim: across_dim, div: 128 }, DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 128 }, DimConstraint::Fixed(32), DimConstraint::Fixed(16), DimConstraint::AnyPos], same_dtype_as_arg: None }
            }
        } else {
            FormalBufferSpec {
                dtype_mask: u8_mask,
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

    if spec.batched {
        params.push(PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: row_dim },
        ScalarParamRule::EqArgDim { arg: 0, dim: col_dim },
    ]);

    let grid2 = if spec.batched {
        GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 1, mul: 1, max: 65_535 }
    } else {
        GridDimRule::Fixed(1)
    };
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: 32, mul: 1 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: col_dim, div: 32, mul: 1, max: 65_535 },
            grid2,
        ],
        smem_bytes: BLOCK_QUANT_DUAL_SMEM_BYTES,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let fits_two = BLOCK_QUANT_DUAL_SMEM_BYTES <= facts.max_smem_bytes / 2
        && threads <= 512
        && threads * 2 <= facts.resident_threads;
    plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        threads,
        if fits_two { 2 } else { 1 },
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )
}

/// Plans a Stage 4 block-scaled quantization kernel without emitting PTX or auditing.
pub fn plan_block_quantize_with_facts(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let threads = validate_block_quant_spec(spec, facts)?;
    if spec.dual_orientation {
        plan_block_quantize_dual_inner(spec, facts, threads)
    } else {
        plan_block_quantize_single_inner(spec, facts, threads)
    }
}

/// Like [`emit_block_quantize_ptx`], using caller-supplied target [`NvidiaTargetFacts`].
pub fn emit_block_quantize_ptx_with_facts(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let threads = validate_block_quant_spec(spec, facts)?;
    if spec.dual_orientation {
        let planned = plan_block_quantize_dual_inner(spec, facts, threads)?;
        return emit_block_quantize_dual_ptx(spec, facts, planned);
    }
    let planned = plan_block_quantize_single_inner(spec, facts, threads)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let elem_bytes = spec.io_dtype.element_bytes();
    let is_fp4 = matches!(spec.format, BlockQuantFormat::NvFp4);
    let block_sz: u32 = if is_fp4 { 16 } else { 32 };
    let elems_per_cta = threads;
    let round_tag = match spec.rounded_to {
        Some(rt) => format!("_r{}", rt.tag()),
        None => String::new(),
    };

    let kernel_name = format!(
        "rime_rows_bquant_{}_{}_{}{}{}{}{}{}{}{}{}_{}",
        if is_fp4 { "nvfp4" } else { "mxfp8" },
        spec.io_dtype.tag(),
        if spec.transpose { "t" } else { "n" },
        if spec.batched { "_b3" } else { "" },
        if spec.has_live { "_live" } else { "" },
        round_tag,
        if spec.dynamic_tensor_scale { "_dts" } else { "" },
        if spec.tiled_scales { "_tiled" } else { "" },
        if spec.fused_gated_swiglu { "_gated" } else { "" },
        if spec.keep_activation { "_kept" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let blk_shift = if is_fp4 { 4 } else { 5 };
    let blk_mask = block_sz - 1;

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 4 warp-native block-scaled quantization (0 SMEM, 0 barriers)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x0, [p_x]; cvta.to.global.u64 %rd_x0, %rd_x0;".into());
    if spec.has_live {
        body.push("ld.param.u64 %rd_live, [p_live]; cvta.to.global.u64 %rd_live, %rd_live;".into());
        body.push("ld.global.s32 %r_live, [%rd_live]; max.s32 %r_live, %r_live, 0;".into());
    }
    if spec.dynamic_tensor_scale {
        body.push("ld.param.u64 %rd_tsb, [p_tscale_buf]; cvta.to.global.u64 %rd_tsb, %rd_tsb;".into());
        body.push("ld.global.f32 %f_tscale, [%rd_tsb];".into());
    }
    body.push("ld.param.u64 %rd_codes0, [p_codes]; cvta.to.global.u64 %rd_codes0, %rd_codes0;".into());
    body.push("ld.param.u64 %rd_scales0, [p_scales]; cvta.to.global.u64 %rd_scales0, %rd_scales0;".into());
    if spec.keep_activation {
        body.push("ld.param.u64 %rd_kept0, [p_kept]; cvta.to.global.u64 %rd_kept0, %rd_kept0;".into());
    }
    if spec.batched {
        body.push("ld.param.u32 %r_batch, [p_batch];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if is_fp4 && !spec.dynamic_tensor_scale {
        body.push("ld.param.f32 %f_tscale, [p_tensor_scale];".into());
    }

    // Coordinates: `across_id` = output row (`%ctaid.x`), `along_idx` = `%ctaid.y * elems_per_cta + %tid.x`.
    body.push("mov.u32 %r_across, %ctaid.x; mov.u32 %r_ctay, %ctaid.y; mov.u32 %r_tid, %tid.x;".into());
    body.push(format!("mad.lo.u32 %r_along, %r_ctay, {elems_per_cta}, %r_tid;"));
    if spec.transpose {
        body.push("setp.ge.u32 %p_oob, %r_across, %r_cols; @%p_oob bra L_exit;".into());
        body.push("mov.u32 %r_along_len, %r_rows; mov.u32 %r_across_len, %r_cols;".into());
    } else {
        body.push("setp.ge.u32 %p_oob, %r_across, %r_rows; @%p_oob bra L_exit;".into());
        body.push("mov.u32 %r_along_len, %r_cols; mov.u32 %r_across_len, %r_rows;".into());
    }
    body.push("setp.lt.u32 %p_in, %r_along, %r_along_len;".into());
    body.push(format!("shr.u32 %r_blk, %r_along, {blk_shift};"));
    body.push(format!("and.b32 %r_blane, %r_tid, {blk_mask};"));
    body.push(format!("shr.u32 %r_nblks, %r_along_len, {blk_shift};"));

    if spec.batched {
        body.push("mov.u32 %r_b, %ctaid.z; mov.u32 %r_gz, %nctaid.z;".into());
        body.push("mul.wide.u32 %rd_plane_x, %r_rows, %r_cols;".into());
        if spec.fused_gated_swiglu {
            body.push("shl.b64 %rd_plane_x, %rd_plane_x, 1;".into());
        }
        body.push(format!("mul.lo.u64 %rd_plane_x, %rd_plane_x, {elem_bytes};"));
        if is_fp4 {
            body.push("shr.u32 %r_hlen, %r_along_len, 1; mul.wide.u32 %rd_plane_c, %r_across_len, %r_hlen;".into());
        } else {
            body.push("mul.wide.u32 %rd_plane_c, %r_across_len, %r_along_len;".into());
        }
        body.push("mul.wide.u32 %rd_plane_s, %r_across_len, %r_nblks;".into());
        if spec.keep_activation {
            body.push(format!("mul.wide.u32 %rd_plane_k, %r_rows, %r_cols; mul.lo.u64 %rd_plane_k, %rd_plane_k, {elem_bytes};"));
        }
        body.push("L_B_LOOP:".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_batch; @%p_bdone bra L_exit;".into());
        body.push("cvt.u64.u32 %rd_b, %r_b;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_x; add.u64 %rd_x, %rd_x0, %rd_tmp;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_codes, %rd_codes0, %rd_tmp;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_scales, %rd_scales0, %rd_tmp;".into());
        if spec.keep_activation {
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_k; add.u64 %rd_kept, %rd_kept0, %rd_tmp;".into());
        }
    } else {
        body.push("mov.u64 %rd_x, %rd_x0; mov.u64 %rd_codes, %rd_codes0; mov.u64 %rd_scales, %rd_scales0;".into());
        if spec.keep_activation {
            body.push("mov.u64 %rd_kept, %rd_kept0;".into());
        }
    }

    body.push("mov.f32 %f_val, 0f00000000;".into());
    if spec.has_live {
        let row_coord = if spec.transpose { "%r_along" } else { "%r_across" };
        body.push(format!("setp.lt.u32 %p_live, {row_coord}, %r_live;"));
        body.push("and.pred %p_ld, %p_in, %p_live; @!%p_ld bra L_after_load;".into());
    } else {
        body.push("@!%p_in bra L_after_load;".into());
    }

    if spec.transpose {
        body.push("mul.wide.u32 %rd_el, %r_along, %r_cols;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_across; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, "%f_val", rt);
        }
    } else if spec.fused_gated_swiglu {
        body.push("shl.b32 %r_stride2, %r_cols, 1;".into());
        body.push("mul.wide.u32 %rd_el, %r_across, %r_stride2;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_g", "%rd_ptr", spec.io_dtype);
        body.push(format!("mul.wide.u32 %rd_tmp, %r_cols, {elem_bytes}; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;"));
        emit_scalar_load_to_f32(&mut body, "%f_u", "%rd_ptr", spec.io_dtype);
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, "%f_g", rt);
            emit_round_to_io_f32(&mut body, "%f_u", rt);
        }
        emit_gate_act_f32(&mut body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
        emit_round_to_io_f32(&mut body, "%f_act", spec.io_dtype);
        body.push("mul.f32 %f_val, %f_act, %f_u;".into());
        emit_round_to_io_f32(&mut body, "%f_val", spec.io_dtype);
    } else {
        body.push("mul.wide.u32 %rd_el, %r_across, %r_cols;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, "%f_val", rt);
        }
    }
    body.push("L_after_load:".into());

    if spec.keep_activation {
        body.push("@!%p_in bra L_after_kept;".into());
        body.push("mul.wide.u32 %rd_ke, %r_across, %r_cols; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_ke, %rd_ke, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {elem_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.io_dtype);
        body.push("L_after_kept:".into());
    }

    let next_lbl = if spec.batched { "L_B_NEXT" } else { "L_exit" };

    // Unsigned bit-magnitude max across 32 lanes (MXFP8) or 16 lanes (NVFP4).
    body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff;".into());
    emit_subwarp_max_u32(&mut body, "%r_abs", "%r_peak", is_fp4);

    if !is_fp4 {
        emit_mxfp8_scale_from_peak(
            &mut body,
            "%r_peak",
            "%r_biased",
            "%r_tmp",
            "%r_inv_b",
            "%r_stored",
            "%f_inv",
            "%p_fin",
            "%p_gt8",
        );
        body.push("mul.f32 %f_sc, %f_val, %f_inv;".into());
        body.push(format!("@!%p_in bra {next_lbl};"));
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc;".into());
        body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
        body.push("mul.wide.u32 %rd_co, %r_across, %r_along_len; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
    } else {
        emit_nvfp4_scale_from_peak(
            &mut body,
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
        );
        body.push("mul.f32 %f_sc, %f_val, %f_inv; selp.f32 %f_sc, %f_sc, 0f00000000, %p_pos;".into());
        body.push("mov.b32 %b_shfl_in, %f_sc;".into());
        body.push("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, 1, 31, 0xffffffff;".into());
        body.push("mov.b32 %f_odd, %b_shfl_out;".into());
        body.push(format!("@!%p_in bra {next_lbl};"));
        body.push("and.b32 %r_tmp, %r_blane, 1; setp.eq.u32 %p_even, %r_tmp, 0; @!%p_even bra L_after_code;".into());
        body.push("cvt.rn.satfinite.e2m1x2.f32 %b8_p, %f_odd, %f_sc;".into());
        body.push("mov.b32 %b_pair, {%b8_p, %b8_p, %b8_p, %b8_p}; mov.b32 %r_cvt, %b_pair;".into());
        body.push("shr.u32 %r_hlen, %r_along_len, 1; shr.u32 %r_hidx, %r_along, 1;".into());
        body.push("mul.wide.u32 %rd_co, %r_across, %r_hlen; cvt.u64.u32 %rd_tmp, %r_hidx; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
        body.push("L_after_code:".into());
    }

    // Subwarp lane 0 stores block scale byte (linear or Blackwell 128×4 tiled).
    body.push(format!("setp.eq.u32 %p_l0, %r_blane, 0; @!%p_l0 bra {next_lbl};"));
    if spec.tiled_scales {
        emit_scale_tile_byte_offset(&mut body, "%rd_soff", "%r_across", "%r_blk", "%r_nblks");
    } else {
        body.push("mul.wide.u32 %rd_soff, %r_across, %r_nblks; cvt.u64.u32 %rd_tmp, %r_blk; add.u64 %rd_soff, %rd_soff, %rd_tmp;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_scales, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;".into());

    if spec.batched {
        body.push("L_B_NEXT:".into());
        body.push("add.u32 %r_b, %r_b, %r_gz; bra L_B_LOOP;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_val", "%f_g", "%f_u", "%f_act", "%f_sig_tmp", "%f_one_m_sig", "%f_tscale", "%f_enc", "%f_held", "%f_held6", "%f_peak", "%f_ratio", "%f_dec", "%f_den", "%f_inv", "%f_sc", "%f_odd"]),
        PtxRegDecl::named(PtxType::U32, &["%r_batch", "%r_b", "%r_gz", "%r_live", "%r_rows", "%r_cols", "%r_across", "%r_across_len", "%r_ctay", "%r_tid", "%r_along", "%r_along_len", "%r_stride2", "%r_blk", "%r_blane", "%r_nblks", "%r_abs", "%r_peak", "%r_biased", "%r_tmp", "%r_stored", "%r_inv_b", "%r_st_bits", "%r_hlen", "%r_hidx", "%r_shfl_u", "%r_cvt", "%r_st0", "%r_st1", "%r_st2"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_x0", "%rd_x", "%rd_live", "%rd_tsb", "%rd_codes0", "%rd_codes", "%rd_scales0", "%rd_scales", "%rd_kept0", "%rd_kept", "%rd_b", "%rd_plane_x", "%rd_plane_c", "%rd_plane_s", "%rd_plane_k", "%rd_el", "%rd_ke", "%rd_off", "%rd_co", "%rd_soff", "%rd_tmp", "%rd_st_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_f16x2", "%b_pair"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_p"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_bdone", "%p_in", "%p_live", "%p_ld", "%p_sig_zero", "%p_fin", "%p_gt8", "%p_i0", "%p_i1", "%p_inv", "%p_pos", "%p_even", "%p_l0"]),
    ];

    finalize_planned_row_kernel(
        Emitter::BlockQuantize,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}

/// Single-read dual-orientation MXFP8 quantization (`[32×32]` padded SMEM, 0 bank conflicts, 1 barrier):
/// reads each `[32×32]` tile of `x` ONCE and writes both rows-orientation `(codes_r, scales_r)` and
/// columns-orientation `(codes_c, scales_c)` with coalesced 32-lane stores and independent tiling flags.
fn emit_block_quantize_dual_ptx(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
    planned: PlannedRowKernel,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let elem_bytes = spec.io_dtype.element_bytes();
    let round_tag = match spec.rounded_to {
        Some(rt) => format!("_r{}", rt.tag()),
        None => String::new(),
    };
    let kernel_name = format!(
        "rime_rows_bquant_mxfp8_{}_dual{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.batched { "_b3" } else { "" },
        if spec.has_live { "_live" } else { "" },
        round_tag,
        if spec.tiled_scales { "_tr" } else { "" },
        if spec.tiled_scales_col { "_tc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 single-read dual-orientation [32x32] MXFP8 quantization (padded SMEM, 0 bank conflicts)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x0, [p_x]; cvta.to.global.u64 %rd_x0, %rd_x0;".into());
    if spec.has_live {
        body.push("ld.param.u64 %rd_live, [p_live]; cvta.to.global.u64 %rd_live, %rd_live;".into());
        body.push("ld.global.s32 %r_live, [%rd_live]; max.s32 %r_live, %r_live, 0;".into());
    }
    body.push("ld.param.u64 %rd_cr0, [p_codes_r]; cvta.to.global.u64 %rd_cr0, %rd_cr0;".into());
    body.push("ld.param.u64 %rd_sr0, [p_scales_r]; cvta.to.global.u64 %rd_sr0, %rd_sr0;".into());
    body.push("ld.param.u64 %rd_cc0, [p_codes_c]; cvta.to.global.u64 %rd_cc0, %rd_cc0;".into());
    body.push("ld.param.u64 %rd_sc0, [p_scales_c]; cvta.to.global.u64 %rd_sc0, %rd_sc0;".into());
    if spec.batched {
        body.push("ld.param.u32 %r_batch, [p_batch];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("shr.u32 %r_ntr, %r_rows, 5; shr.u32 %r_ntc, %r_cols, 5;".into());
    body.push("mov.u32 %r_tr, %ctaid.x; setp.ge.u32 %p_oob, %r_tr, %r_ntr; @%p_oob bra L_exit;".into());
    body.push("shl.b32 %r_r0, %r_tr, 5;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("shl.b32 %r_w8, %r_warp, 3; setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("mov.u32 %r_gy, %nctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem;".into());

    if spec.batched {
        body.push("mov.u32 %r_b, %ctaid.z; mov.u32 %r_gz, %nctaid.z;".into());
        body.push("mul.wide.u32 %rd_plane_c, %r_rows, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_plane_x, %rd_plane_c, {elem_bytes};"));
        body.push("shr.u64 %rd_plane_s, %rd_plane_c, 5;".into());
        body.push("L_B_LOOP:".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_batch; @%p_bdone bra L_exit;".into());
        body.push("cvt.u64.u32 %rd_b, %r_b;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_x; add.u64 %rd_x, %rd_x0, %rd_tmp;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_cr, %rd_cr0, %rd_tmp; add.u64 %rd_cc, %rd_cc0, %rd_tmp;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_sr, %rd_sr0, %rd_tmp; add.u64 %rd_sc, %rd_sc0, %rd_tmp;".into());
    } else {
        body.push("mov.u64 %rd_x, %rd_x0; mov.u64 %rd_cr, %rd_cr0; mov.u64 %rd_sr, %rd_sr0; mov.u64 %rd_cc, %rd_cc0; mov.u64 %rd_sc, %rd_sc0;".into());
    }

    body.push("mov.u32 %r_tc, %ctaid.y;".into());
    body.push("L_TC_LOOP:".into());
    body.push("setp.ge.u32 %p_tcdone, %r_tc, %r_ntc; @%p_tcdone bra L_TC_DONE;".into());
    body.push("shl.b32 %r_c0, %r_tc, 5; add.u32 %r_c, %r_c0, %r_lane;".into());

    // Phase 1: coalesced row loads -> padded SMEM[lr * 33 + lane] + immediate row-orientation MXFP8.
    for i in 0..8u32 {
        body.push(format!("add.u32 %r_lr, %r_w8, {i}; add.u32 %r_r, %r_r0, %r_lr;"));
        body.push("mov.f32 %f_val, 0f00000000;".into());
        if spec.has_live {
            body.push(format!("setp.lt.u32 %p_live, %r_r, %r_live; @!%p_live bra L_D1L_{i};"));
        }
        body.push("mul.wide.u32 %rd_el, %r_r, %r_cols; cvt.u64.u32 %rd_tmp, %r_c; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, "%f_val", rt);
        }
        if spec.has_live {
            body.push(format!("L_D1L_{i}:"));
        }
        body.push("mad.lo.u32 %r_soff, %r_lr, 33, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_val;".into());

        body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff;".into());
        emit_subwarp_max_u32(&mut body, "%r_abs", "%r_peak", false);
        emit_mxfp8_scale_from_peak(
            &mut body,
            "%r_peak",
            "%r_biased",
            "%r_tmp",
            "%r_inv_b",
            "%r_stored",
            "%f_inv",
            "%p_fin",
            "%p_gt8",
        );
        body.push("mul.f32 %f_sc, %f_val, %f_inv;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc; mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
        body.push("mul.wide.u32 %rd_co, %r_r, %r_cols; cvt.u64.u32 %rd_tmp, %r_c; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_cr, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
        body.push(format!("@!%p_l0 bra L_D1S_{i};"));
        if spec.tiled_scales {
            emit_scale_tile_byte_offset(&mut body, "%rd_soff", "%r_r", "%r_tc", "%r_ntc");
        } else {
            body.push("mul.wide.u32 %rd_soff, %r_r, %r_ntc; cvt.u64.u32 %rd_tmp, %r_tc; add.u64 %rd_soff, %rd_soff, %rd_tmp;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_sr, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;".into());
        body.push(format!("L_D1S_{i}:"));
    }

    body.push("bar.sync 0;".into());

    // Phase 2: bank-conflict-free SMEM column reads -> coalesced transposed column-orientation MXFP8.
    body.push("add.u32 %r_r, %r_r0, %r_lane;".into());
    for i in 0..8u32 {
        body.push(format!("add.u32 %r_lc, %r_w8, {i}; add.u32 %r_c, %r_c0, %r_lc;"));
        body.push("mad.lo.u32 %r_soff, %r_lane, 33, %r_lc; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_val, [%r_saddr];".into());
        body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff;".into());
        emit_subwarp_max_u32(&mut body, "%r_abs", "%r_peak", false);
        emit_mxfp8_scale_from_peak(
            &mut body,
            "%r_peak",
            "%r_biased",
            "%r_tmp",
            "%r_inv_b",
            "%r_stored",
            "%f_inv",
            "%p_fin",
            "%p_gt8",
        );
        body.push("mul.f32 %f_sc, %f_val, %f_inv;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc; mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
        body.push("mul.wide.u32 %rd_co, %r_c, %r_rows; cvt.u64.u32 %rd_tmp, %r_r; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_cc, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
        body.push(format!("@!%p_l0 bra L_D2S_{i};"));
        if spec.tiled_scales_col {
            emit_scale_tile_byte_offset(&mut body, "%rd_soff", "%r_c", "%r_tr", "%r_ntr");
        } else {
            body.push("mul.wide.u32 %rd_soff, %r_c, %r_ntr; cvt.u64.u32 %rd_tmp, %r_tr; add.u64 %rd_soff, %rd_soff, %rd_tmp;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_sc, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;".into());
        body.push(format!("L_D2S_{i}:"));
    }

    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_tc, %r_tc, %r_gy; bra L_TC_LOOP;".into());
    body.push("L_TC_DONE:".into());
    if spec.batched {
        body.push("add.u32 %r_b, %r_b, %r_gz; bra L_B_LOOP;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_val", "%f_inv", "%f_sc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_batch", "%r_b", "%r_gz", "%r_gy", "%r_live", "%r_rows", "%r_cols", "%r_ntr", "%r_ntc", "%r_tr", "%r_tc", "%r_r0", "%r_c0", "%r_tid", "%r_lane", "%r_warp", "%r_w8", "%r_smem_base", "%r_lr", "%r_lc", "%r_r", "%r_c", "%r_soff", "%r_saddr", "%r_abs", "%r_peak", "%r_biased", "%r_tmp", "%r_stored", "%r_inv_b", "%r_shfl_u", "%r_cvt", "%r_st0", "%r_st1", "%r_st2"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_x0", "%rd_x", "%rd_live", "%rd_cr0", "%rd_cr", "%rd_sr0", "%rd_sr", "%rd_cc0", "%rd_cc", "%rd_sc0", "%rd_sc", "%rd_smem", "%rd_b", "%rd_plane_x", "%rd_plane_c", "%rd_plane_s", "%rd_el", "%rd_off", "%rd_co", "%rd_soff", "%rd_tmp", "%rd_st_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_bdone", "%p_tcdone", "%p_live", "%p_fin", "%p_gt8", "%p_l0"]),
    ];

    finalize_planned_row_kernel(
        Emitter::BlockQuantize,
        facts,
        planned,
        kernel_name,
        Some("smem_bq".into()),
        reg_decls,
        body,
    )
}

/// Emits fused MoE Softmax + Top-K router kernel (replaces 13 XLA launches per MoE layer):
/// arbitrary expert count `E` (zero static cap), NaN-safe lowest-index tie breaking, optional
/// renormalized softmax weights over chosen experts, and optional single-row expert counts.
pub fn emit_router_ptx(spec: RouterSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_router_ptx_with_facts(spec, facts)
}

fn plan_router_inner(
    spec: RouterSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_router_spec(spec, facts)?;
    let top_k = spec.top_k;
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_e = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![
        PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_weights".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_indices".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_scores".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let arg_specs = vec![FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: [if spec.emit_counts { DimConstraint::Fixed(1) } else { d_any }, DimConstraint::AtLeast(top_k), d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(top_k.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(top_k.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, eq_e, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::DeviceRet(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 4];

    if spec.emit_counts {
        params.push(PtxParam { name: "p_counts".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(3));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_e, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_experts".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        ReductionIoDType::F32,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 MoE router kernel without emitting PTX or auditing.
pub fn plan_router_with_facts(
    spec: RouterSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_router_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_router_ptx_with_facts(
    spec: RouterSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_router_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let stride = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let use_warp0_regs = top_k <= 32;
    let cval_bytes = if use_warp0_regs { 0 } else { top_k * 4 };
    let cval_off = plan.total_smem_bytes - cval_bytes;
    let bank_bytes = warps * 12;
    // Two ping-pong banks (`bank0` past Pass 1/2 scratch, `bank1` reusing `[0..bank_bytes)`
    // after iteration 0's barrier) cut each top-k iteration from 2 barriers to 1 without
    // growing the planned SMEM footprint.
    let ping_pong = warps > 1
        && plan.reduce_scratch_bytes >= bank_bytes
        && plan.reduce_scratch_bytes + bank_bytes <= cval_off;
    let bank0_off = if ping_pong { plan.reduce_scratch_bytes } else { 0 };
    let bank1_off = 0u32;

    let kernel_name = format!(
        "rime_rows_router_k{}_rn{}_cnt{}_{}{}_{}",
        top_k,
        u8::from(spec.renormalize),
        u8::from(spec.emit_counts),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 fused MoE Softmax + Top-K router".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_log, [p_logits]; cvta.to.global.u64 %rd_log, %rd_log;".into());
    body.push("ld.param.u64 %rd_w, [p_weights]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_idx, [p_indices]; cvta.to.global.u64 %rd_idx, %rd_idx;".into());
    body.push("ld.param.u64 %rd_sc, [p_scores]; cvta.to.global.u64 %rd_sc, %rd_sc;".into());
    if spec.emit_counts {
        body.push("ld.param.u64 %rd_cnt, [p_counts]; cvta.to.global.u64 %rd_cnt, %rd_cnt;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_E, [p_experts];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push(format!("setp.lt.u32 %p_oob, %r_E, {top_k}; @%p_oob bra L_exit;"));
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_rt; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_bank0, %r_smem_base, {bank0_off};"));
    body.push(format!("add.u32 %r_bank1, %r_smem_base, {bank1_off};"));
    if !use_warp0_regs {
        body.push(format!("add.u32 %r_cv_base, %r_smem_base, {cval_off};"));
    }

    body.push("mul.wide.u32 %rd_row_off, %r_row, %r_E; shl.b64 %rd_row_off, %rd_row_off, 2;".into());
    body.push("add.u64 %rd_log_row, %rd_log, %rd_row_off; add.u64 %rd_sc_row, %rd_sc, %rd_row_off;".into());
    body.push(format!("mul.wide.u32 %rd_k_off, %r_row, {};", top_k * 4));
    body.push("add.u64 %rd_w_row, %rd_w, %rd_k_off; add.u64 %rd_idx_row, %rd_idx, %rd_k_off;".into());

    // Register-resident fast path when `E <= 8 * stride` (up to 1024 experts at 128 threads):
    // reads `logits` from global ONCE, exits early past the active slots, holds the winner
    // payload (`logit` when renormalizing, `score` otherwise) in `%f_c0..7` alongside
    // order-preserving keys in `%r_ck0..7`, and zeros picked slots in place (every valid IEEE
    // f32 order key is >= 0x007fffff > 0).
    const REG_CACHE: u32 = 8;
    body.push(format!("setp.le.u32 %p_cached, %r_E, {};", REG_CACHE * stride));

    // Pass 1: row max logit (plus register cache fill when `%p_cached`).
    body.push("mov.f32 %f_acc, 0fff800000;".into());
    body.push("@!%p_cached bra L_rmax_g;".into());
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.push(format!("add.u32 %r_e, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_rmaxe;".into());
        body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off;".into());
        body.push(format!("ld.global.f32 %f_c{i}, [%rd_ptr];"));
        body.push(format!("max.f32 %f_acc, %f_acc, %f_c{i};"));
        if spec.emit_counts {
            body.push("mov.u32 %r_oi, 0; add.u64 %rd_ptr, %rd_cnt, %rd_off; st.global.u32 [%rd_ptr], %r_oi;".into());
        }
    }
    body.push("bra L_rmaxe;".into());
    body.push("L_rmax_g: mov.u32 %r_e, %r_tid;".into());
    body.push("L_rmax: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rmaxe;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push("max.f32 %f_acc, %f_acc, %f_v;".into());
    if spec.emit_counts {
        body.push("mov.u32 %r_oi, 0; add.u64 %rd_ptr, %rd_cnt, %rd_off; st.global.u32 [%rd_ptr], %r_oi;".into());
    }
    body.push(format!("sub.u32 %r_p, %r_E, %r_e; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_rmaxe; add.u32 %r_e, %r_e, {stride}; bra L_rmax; L_rmaxe:"));
    emit_block_reduce_f32_disjoint(&mut body, "%f_acc", "%f_rmax", ReduceOp::Max, warps, 0, "rt_max");

    // Pass 2: exp sum (keeps raw logits intact in `%f_c{i}` when renormalizing).
    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("@!%p_cached bra L_rsum_g;".into());
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.push(format!("add.u32 %r_e, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_rsume;".into());
        body.push(format!("sub.f32 %f_v, %f_c{i}, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_e{i}, %f_v;"));
        body.push(format!("add.f32 %f_acc, %f_acc, %f_e{i};"));
    }
    body.push("bra L_rsume;".into());
    body.push("L_rsum_g: mov.u32 %r_e, %r_tid;".into());
    body.push("L_rsum: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rsume;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push(format!("sub.f32 %f_v, %f_v, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"));
    body.push("add.f32 %f_acc, %f_acc, %f_v;".into());
    body.push(format!("sub.u32 %r_p, %r_E, %r_e; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_rsume; add.u32 %r_e, %r_e, {stride}; bra L_rsum; L_rsume:"));
    emit_block_reduce_f32_disjoint(&mut body, "%f_acc", "%f_rsum", ReduceOp::Sum, warps, warps * 4, "rt_sum");
    if !spec.accurate {
        body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum;".into());
    }

    // Pass 3: write normalized scores[t, e] and cache order keys `%r_ck0..7` (and `score` in
    // `%f_c0..7` when not renormalizing so `%f_c{i}` always carries the exact output payload).
    body.push("@!%p_cached bra L_rsc_g;".into());
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.push(format!("add.u32 %r_e, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_rsce;".into());
        if spec.accurate {
            body.push(format!("div.rn.f32 %f_v, %f_e{i}, %f_rsum;"));
        } else {
            body.push(format!("mul.f32 %f_v, %f_e{i}, %f_inv;"));
        }
        body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_sc_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
        if !spec.renormalize {
            body.push(format!("mov.f32 %f_c{i}, %f_v;"));
        }
        emit_f32_order_key_u32(&mut body, &format!("%r_ck{i}"), "%f_v");
    }
    body.push("bra L_rsce;".into());
    body.push("L_rsc_g: mov.u32 %r_e, %r_tid;".into());
    body.push("L_rsc: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rsce;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push(format!("sub.f32 %f_v, %f_v, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"));
    if spec.accurate {
        body.push("div.rn.f32 %f_v, %f_v, %f_rsum;".into());
    } else {
        body.push("mul.f32 %f_v, %f_v, %f_inv;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_sc_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
    body.push(format!("sub.u32 %r_p, %r_E, %r_e; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_rsce; add.u32 %r_e, %r_e, {stride}; bra L_rsc; L_rsce:"));
    if !ping_pong && warps > 1 {
        // Without ping-pong, bank 0 reuses Pass 1/2 scratch at offset 0.
        body.push("bar.sync 0;".into());
    }

    // Pass 4: O(E*K) deterministic top-K selection carrying `(key, idx, payload)` across
    // all warps in parallel with single-barrier ping-pong reduction.
    if use_warp0_regs {
        body.push(format!(
            "mov.u32 %r_my_idx, 0; mov.f32 %f_my_val, {};",
            if spec.renormalize { "0fff800000" } else { "0f00000000" }
        ));
    }
    body.push("mov.u32 %r_prev_key, 0xffffffff; mov.u32 %r_prev_idx, 0xffffffff;".into());
    body.push("mov.u32 %r_k, 0;".into());
    body.push(format!("L_tk: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_tke;"));
    body.push("mov.u32 %r_bk, 0; mov.u32 %r_bi, 0xffffffff; mov.f32 %f_bv, 0f00000000;".into());
    body.push("@!%p_cached bra L_scan_g;".into());
    for i in 0..REG_CACHE {
        let base = i * stride;
        if i == 0 {
            body.push("setp.lt.u32 %p_d, %r_tid, %r_E; @!%p_d bra L_scane;".into());
            body.push("mov.u32 %r_bk, %r_ck0; mov.u32 %r_bi, %r_tid; mov.f32 %f_bv, %f_c0;".into());
        } else {
            body.push(format!("add.u32 %r_e, %r_tid, {base};"));
            body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_scane;".into());
            body.push(format!(
                "setp.gt.u32 %p_gt, %r_ck{i}, %r_bk; setp.eq.u32 %p_eq, %r_ck{i}, %r_bk; setp.lt.u32 %p_lti, %r_e, %r_bi;"
            ));
            body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_gt, %p_gt, %p_eq;".into());
            body.push(format!(
                "selp.u32 %r_bk, %r_ck{i}, %r_bk, %p_gt; selp.u32 %r_bi, %r_e, %r_bi, %p_gt; selp.f32 %f_bv, %f_c{i}, %f_bv, %p_gt;"
            ));
        }
    }
    body.push("bra L_scane;".into());
    body.push("L_scan_g: setp.gt.u32 %p_has_prev, %r_k, 0; mov.u32 %r_e, %r_tid;".into());
    body.push("L_scan: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_scane;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_sc_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    body.push("@!%p_has_prev bra L_elig_ok;".into());
    body.push("setp.lt.u32 %p_elig, %r_key, %r_prev_key; setp.eq.u32 %p_eq, %r_key, %r_prev_key; setp.gt.u32 %p_lti, %r_e, %r_prev_idx;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_elig, %p_elig, %p_eq; @!%p_elig bra L_scann;".into());
    body.push("L_elig_ok:".into());
    body.push("setp.gt.u32 %p_gt, %r_key, %r_bk; setp.eq.u32 %p_eq, %r_key, %r_bk; setp.lt.u32 %p_lti, %r_e, %r_bi;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push("selp.u32 %r_bk, %r_key, %r_bk, %p_gt; selp.u32 %r_bi, %r_e, %r_bi, %p_gt; selp.f32 %f_bv, %f_v, %f_bv, %p_gt;".into());
    body.push(format!("L_scann: sub.u32 %r_p, %r_E, %r_e; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_scane; add.u32 %r_e, %r_e, {stride}; bra L_scan; L_scane:"));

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
            body.push("and.b32 %r_p, %r_k, 1; setp.eq.u32 %p_eq, %r_p, 0; selp.u32 %r_bank, %r_bank0, %r_bank1, %p_eq;".into());
        } else {
            body.push("mov.u32 %r_bank, %r_bank0;".into());
        }
        body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_w0r;".into());
        body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_bank, %r_soff;".into());
        body.push("st.shared.u32 [%r_saddr], %r_bk;".into());
        body.push(format!("st.shared.u32 [%r_saddr + {}], %r_bi;", warps * 4));
        body.push(format!("st.shared.f32 [%r_saddr + {}], %f_bv;", warps * 8));
        body.push("L_w0r: bar.sync 0;".into());

        // All warps reduce the `warps` entries in parallel -> every thread gets `(r_bk, r_bi, f_bv)`.
        body.push(format!("setp.lt.u32 %p_inw, %r_lane, {warps};"));
        body.push("mov.u32 %r_bk, 0; mov.u32 %r_bi, 0xffffffff; mov.f32 %f_bv, 0f00000000;".into());
        body.push("@!%p_inw bra L_wld;".into());
        body.push("shl.b32 %r_soff, %r_lane, 2; add.u32 %r_saddr, %r_bank, %r_soff;".into());
        body.push("ld.shared.u32 %r_bk, [%r_saddr];".into());
        body.push(format!("ld.shared.u32 %r_bi, [%r_saddr + {}];", warps * 4));
        body.push(format!("ld.shared.f32 %f_bv, [%r_saddr + {}];", warps * 8));
        body.push("L_wld:".into());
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

    // On the uncached global path (`E > 8 * stride`) with `renormalize`, reload the raw logit for
    // the single winning expert on the thread recording slot `k` (zero work on cached path).
    if spec.renormalize {
        body.push("@%p_cached bra L_have_val;".into());
        if use_warp0_regs {
            body.push("setp.eq.u32 %p_eq, %r_tid, %r_k; @!%p_eq bra L_have_val;".into());
        } else {
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_have_val;".into());
        }
        body.push("setp.lt.u32 %p_lti, %r_bi, %r_E; @!%p_lti bra L_have_val;".into());
        body.push("mul.wide.u32 %rd_off, %r_bi, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_bv, [%rd_ptr];".into());
        body.push("L_have_val:".into());
    }

    // Record chosen slot (Warp-0 registers when `top_k <= 32`, else Thread-0 SMEM + index store).
    if use_warp0_regs {
        body.push("setp.eq.u32 %p_eq, %r_tid, %r_k;".into());
        body.push("selp.u32 %r_my_idx, %r_bi, %r_my_idx, %p_eq;".into());
        body.push("selp.f32 %f_my_val, %f_bv, %f_my_val, %p_eq;".into());
    } else {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_rec_done;".into());
        body.push("mul.wide.u32 %rd_off, %r_k, 4; add.u64 %rd_ptr, %rd_idx_row, %rd_off; st.global.u32 [%rd_ptr], %r_bi;".into());
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff; st.shared.f32 [%r_saddr], %f_bv;".into());
        body.push("L_rec_done:".into());
    }
    if spec.emit_counts {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cnt_done;".into());
        body.push("setp.lt.u32 %p_lti, %r_bi, %r_E; @!%p_lti bra L_cnt_done;".into());
        body.push("mul.wide.u32 %rd_off, %r_bi, 4; add.u64 %rd_ptr, %rd_cnt, %rd_off; ld.global.u32 %r_oi, [%rd_ptr]; add.u32 %r_oi, %r_oi, 1; st.global.u32 [%rd_ptr], %r_oi;".into());
        body.push("L_cnt_done:".into());
    }

    // Mark winner closed (cached: branchless zero of matching slot's key; uncached: advance frontier).
    body.push("@!%p_cached bra L_mark_g;".into());
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.push(format!("add.u32 %r_e, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_mark_done;".into());
        body.push(format!("setp.eq.u32 %p_eq, %r_e, %r_bi; selp.u32 %r_ck{i}, 0, %r_ck{i}, %p_eq;"));
    }
    body.push("bra L_mark_done;".into());
    body.push("L_mark_g: mov.u32 %r_prev_key, %r_bk; mov.u32 %r_prev_idx, %r_bi;".into());
    body.push("L_mark_done:".into());
    if !ping_pong && warps > 1 {
        body.push("bar.sync 0;".into());
    }
    body.push("add.u32 %r_k, %r_k, 1; bra L_tk; L_tke:".into());

    // Pass 5: write chosen indices & weights (Warp-0 parallel softmax + coalesced stores for `top_k <= 32`).
    if use_warp0_regs {
        body.push("setp.ge.u32 %p_oob, %r_tid, 32; @%p_oob bra L_exit;".into());
        body.push(format!("setp.lt.u32 %p_inw, %r_tid, {top_k};"));
        body.push("mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_ptr, %rd_idx_row, %rd_off;".into());
        body.push("@%p_inw st.global.u32 [%rd_ptr], %r_my_idx;".into());
        if spec.renormalize {
            let k_pow2 = top_k.checked_next_power_of_two().unwrap_or(32).min(32);
            body.push("selp.f32 %f_rmax, %f_my_val, 0fff800000, %p_inw;".into());
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < k_pow2 {
                    body.push("mov.b32 %b_shfl_in, %f_rmax;".into());
                    body.push(format!(
                        "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
                    ));
                    body.push("mov.b32 %f_shfl, %b_shfl_out; max.f32 %f_rmax, %f_rmax, %f_shfl;".into());
                }
            }
            body.push(format!(
                "sub.f32 %f_v, %f_my_val, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"
            ));
            body.push("selp.f32 %f_rsum, %f_v, 0f00000000, %p_inw;".into());
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < k_pow2 {
                    body.push("mov.b32 %b_shfl_in, %f_rsum;".into());
                    body.push(format!(
                        "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
                    ));
                    body.push("mov.b32 %f_shfl, %b_shfl_out; add.f32 %f_rsum, %f_rsum, %f_shfl;".into());
                }
            }
            if spec.accurate {
                body.push("div.rn.f32 %f_w0, %f_v, %f_rsum;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum; mul.f32 %f_w0, %f_v, %f_inv;".into());
            }
        } else {
            body.push("mov.f32 %f_w0, %f_my_val;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_w_row, %rd_off; @%p_inw st.global.f32 [%rd_ptr], %f_w0;".into());
    } else {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_exit;".into());
        if spec.renormalize {
            body.push("mov.f32 %f_rmax, 0fff800000; mov.u32 %r_k, 0;".into());
            body.push(format!("L_km: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_kme;"));
            body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff; ld.shared.f32 %f_v, [%r_saddr];".into());
            body.push("max.f32 %f_rmax, %f_rmax, %f_v; add.u32 %r_k, %r_k, 1; bra L_km; L_kme:".into());
            body.push("mov.f32 %f_rsum, 0f00000000; mov.u32 %r_k, 0;".into());
            body.push(format!("L_ke: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_kee;"));
            body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff; ld.shared.f32 %f_v, [%r_saddr];".into());
            body.push(format!("sub.f32 %f_v, %f_v, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"));
            body.push("st.shared.f32 [%r_saddr], %f_v; add.f32 %f_rsum, %f_rsum, %f_v; add.u32 %r_k, %r_k, 1; bra L_ke; L_kee:".into());
            if !spec.accurate {
                body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum;".into());
            }
        }
        let lanes = results_per_store(top_k, ReductionIoDType::F32);
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_kw: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_exit;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff;".into());
        for i in 0..lanes {
            body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", 4 * i));
            if spec.renormalize && spec.accurate {
                body.push(format!("div.rn.f32 %f_w{i}, %f_w{i}, %f_rsum;"));
            } else if spec.renormalize {
                body.push(format!("mul.f32 %f_w{i}, %f_w{i}, %f_inv;"));
            }
        }
        body.push("mul.wide.u32 %rd_off, %r_k, 4; add.u64 %rd_ptr, %rd_w_row, %rd_off;".into());
        emit_results_store(&mut body, "%rd_ptr", lanes, ReductionIoDType::F32);
        body.push(format!("add.u32 %r_k, %r_k, {lanes}; bra L_kw;"));
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_acc", "%f_v", "%f_ok_c", "%f_rmax", "%f_rsum", "%f_inv", "%f_shfl", "%f_wacc", "%f_bv", "%f_ov", "%f_my_val"]),
        PtxRegDecl::bank(PtxType::F32, "%f_c", REG_CACHE),
        PtxRegDecl::bank(PtxType::F32, "%f_e", REG_CACHE),
        PtxRegDecl::named(PtxType::F32, &RESULTS[..4]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_E", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_bank0", "%r_bank1", "%r_bank", "%r_cv_base", "%r_e", "%r_k", "%r_p", "%r_prev_key", "%r_prev_idx", "%r_key", "%r_bk", "%r_bi", "%r_ok", "%r_oi", "%r_ok_pos", "%r_ok_neg", "%r_soff", "%r_saddr", "%r_my_idx"]),
        PtxRegDecl::bank(PtxType::U32, "%r_ck", REG_CACHE),
        PtxRegDecl::named(PtxType::U64, &["%rd_log", "%rd_w", "%rd_idx", "%rd_sc", "%rd_cnt", "%rd_smem_tmp", "%rd_row_off", "%rd_k_off", "%rd_log_row", "%rd_sc_row", "%rd_w_row", "%rd_idx_row", "%rd_off", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_d", "%p_pd", "%p_has_prev", "%p_elig", "%p_ok_nan", "%p_ok_sign", "%p_gt", "%p_eq", "%p_lti", "%p_lane0", "%p_inw", "%p_t0", "%p_cached"]),
    ];

    finalize_planned_row_kernel(
        Emitter::Router,
        facts,
        planned,
        kernel_name,
        Some("smem_rt".into()),
        reg_decls,
        body,
    )
}

/// Emits zero-atomic routed gather kernels (`GatherSum` combine & `GatherDot` route-weight cotangent).
pub fn emit_gather_row_ptx(spec: GatherRowSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_gather_row_ptx_with_facts(spec, facts)
}

fn plan_gather_row_inner(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    if matches!(spec.kind, GatherRowKind::GatherDot) && spec.out_dtype != ReductionIoDType::F32 {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let plan = validate_gather_row_spec(spec, facts)?;
    let is_dot = matches!(spec.kind, GatherRowKind::GatherDot);
    let routes = spec.routes;
    let smem_bytes = plan.total_smem_bytes;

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

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 1, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let legalize_dtype = if matches!(spec.io_dtype, ReductionIoDType::Bf16)
        || matches!(spec.out_dtype, ReductionIoDType::Bf16)
    {
        ReductionIoDType::Bf16
    } else {
        spec.io_dtype
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        legalize_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 routed gather kernel without emitting PTX or auditing.
pub fn plan_gather_row_with_facts(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_gather_row_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_gather_row_ptx_with_facts(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_gather_row_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let out_elem_bytes = spec.out_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let is_dot = matches!(spec.kind, GatherRowKind::GatherDot);
    let routes = spec.routes;
    let tbl_off = plan.reduce_scratch_bytes;
    let wgt_off = tbl_off + align_up(routes * 4, 16);

    let out_tag = if !is_dot && spec.out_dtype != spec.io_dtype {
        format!("_to_{}", spec.out_dtype.tag())
    } else {
        String::new()
    };
    let kernel_name = format!(
        "rime_rows_{}_{}{}_k{}_w{}_i{}{}_{}",
        if is_dot { "gather_dot" } else { "gather_sum" },
        spec.io_dtype.tag(),
        out_tag,
        routes,
        u8::from(spec.has_weights),
        u8::from(spec.has_initial),
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(224);
    body.push("// Stage 4 zero-atomic routed gather kernel".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_src, [p_rows]; cvta.to.global.u64 %rd_src, %rd_src;".into());
    body.push("ld.param.u64 %rd_tbl, [p_table]; cvta.to.global.u64 %rd_tbl, %rd_tbl;".into());
    if is_dot {
        body.push("ld.param.u64 %rd_ag, [p_against]; cvta.to.global.u64 %rd_ag, %rd_ag;".into());
    } else {
        if spec.has_weights {
            body.push("ld.param.u64 %rd_w, [p_weights]; cvta.to.global.u64 %rd_w, %rd_w;".into());
        }
        if spec.has_initial {
            body.push("ld.param.u64 %rd_init, [p_init]; cvta.to.global.u64 %rd_init, %rd_init;".into());
        }
    }
    body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_src_rows, [p_src_rows]; ld.param.u32 %r_T, [p_tokens]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_t, %ctaid.x; setp.ge.u32 %p_oob, %r_t, %r_T; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_g; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_tbl_base, %r_smem_base, {tbl_off};"));
    body.push(format!("add.u32 %r_wgt_base, %r_smem_base, {wgt_off};"));

    // Strided staging of all `routes` indices (+ optional weights) into SMEM for any thread count.
    body.push(format!("mul.wide.u32 %rd_row_off, %r_t, {};", routes * 4));
    body.push("mov.u32 %r_k, %r_tid;".into());
    body.push(format!("L_tc_loop: setp.ge.u32 %p_inw, %r_k, {routes}; @%p_inw bra L_tc;"));
    body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_row_off, %rd_ptr;".into());
    body.push("add.u64 %rd_tmp, %rd_tbl, %rd_ptr; ld.global.u32 %r_idx, [%rd_tmp];".into());
    body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; st.shared.u32 [%r_saddr], %r_idx;".into());
    if !is_dot && spec.has_weights {
        body.push("add.u64 %rd_tmp, %rd_w, %rd_ptr; ld.global.f32 %f_w, [%rd_tmp];".into());
        body.push("add.u32 %r_saddr, %r_wgt_base, %r_soff; st.shared.f32 [%r_saddr], %f_w;".into());
    }
    body.push(format!("add.u32 %r_k, %r_k, {stride}; bra L_tc_loop;"));
    body.push("L_tc: bar.sync 0;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_row_off, %r_t, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_off, {elem_bytes};"));

    let fused_dot = is_dot
        && routes <= 8
        && plan.warps_per_block.saturating_mul(routes).saturating_mul(4)
            <= plan.reduce_scratch_bytes;

    if !is_dot {
        body.push("mul.wide.u32 %rd_out_row_off, %r_t, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_out_row_off, %rd_out_row_off, {out_elem_bytes};"));
        body.push("add.u64 %rd_out_row, %rd_out, %rd_out_row_off;".into());
        if spec.has_initial {
            body.push("add.u64 %rd_init_row, %rd_init, %rd_out_row_off;".into());
        }
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_gc: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push(format!("mul.wide.u32 %rd_out_coff, %r_col, {out_elem_bytes};"));
        if spec.has_initial {
            body.push("add.u64 %rd_ptr, %rd_init_row, %rd_out_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_acc", "%rd_ptr", spec.out_dtype);
        } else {
            body.push("mov.f32 %f_acc, 0f00000000;".into());
        }
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_gk: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_gke;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; ld.shared.u32 %r_idx, [%r_saddr];".into());
        // Reject negative S32 padding (bit 31 set) and out-of-bounds indices before address formation.
        body.push("setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv, %p_neg, %p_hi;".into());
        body.push("@%p_inv bra L_gkn;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_idx; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_src, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        if spec.has_weights {
            body.push("add.u32 %r_saddr, %r_wgt_base, %r_soff; ld.shared.f32 %f_w, [%r_saddr];".into());
            body.push("fma.rn.f32 %f_acc, %f_v, %f_w, %f_acc;".into());
        } else {
            body.push("add.f32 %f_acc, %f_acc, %f_v;".into());
        }
        body.push("L_gkn: add.u32 %r_k, %r_k, 1; bra L_gk; L_gke:".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_out_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.out_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_gc;"));
    } else if fused_dot {
        // Single-pass fused multi-route dot product (`routes <= 8`): reads `ag[t, col]` ONCE
        // across all routes and reduces all `routes` warp partials behind ONE `bar.sync 0`.
        body.push("add.u64 %rd_ag_row, %rd_ag, %rd_row_off;".into());
        for k in 0..routes {
            let k_off = k * 4;
            body.push(format!("ld.shared.u32 %r_idx, [%r_tbl_base + {k_off}];"));
            body.push(format!(
                "setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv{k}, %p_neg, %p_hi;"
            ));
            body.push(format!("selp.u32 %r_idx, 0, %r_idx, %p_inv{k};"));
            body.push("cvt.u64.u32 %rd_tmp, %r_idx; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
            body.push(format!("add.u64 %rd_src{k}, %rd_src, %rd_tmp;"));
            body.push(format!("mov.f32 %f_acc{k}, 0f00000000;"));
        }
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_dc: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_dce;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_ag_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
        for k in 0..routes {
            body.push(format!("@%p_inv{k} bra L_dc_sk_{k};"));
            body.push(format!("add.u64 %rd_ptr, %rd_src{k}, %rd_coff;"));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.push(format!("fma.rn.f32 %f_acc{k}, %f_v, %f_w, %f_acc{k};"));
            body.push(format!("L_dc_sk_{k}:"));
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_dc; L_dce:"));

        let warps = plan.warps_per_block;
        body.push("setp.eq.u32 %p_lane0, %r_lane, 0;".into());
        for k in 0..routes {
            emit_warp_reduce_f32(&mut body, &format!("%f_acc{k}"), &format!("%f_acc{k}"), ReduceOp::Sum);
            body.push(format!("@!%p_lane0 bra L_wred_{k};"));
            body.push(format!("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff; st.shared.f32 [%r_saddr + {}], %f_acc{k};", k * warps * 4));
            body.push(format!("L_wred_{k}:"));
        }
        body.push("bar.sync 0;".into());
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_exit;".into());
        for k in 0..routes {
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            for w in 0..warps {
                body.push(format!("ld.shared.f32 %f_v, [%r_smem_base + {}];", (k * warps + w) * 4));
                body.push("add.f32 %f_sum, %f_sum, %f_v;".into());
            }
            body.push(format!("st.shared.f32 [%r_tbl_base + {}], %f_sum;", k * 4));
        }

        let lanes = results_per_store(routes, ReductionIoDType::F32);
        body.push(format!("mul.wide.u32 %rd_tmp, %r_t, {}; add.u64 %rd_tmp, %rd_out, %rd_tmp; mov.u32 %r_k, 0;", routes * 4));
        body.push(format!("L_dw: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_exit;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff;".into());
        for i in 0..lanes {
            body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", 4 * i));
        }
        body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
        emit_results_store(&mut body, "%rd_ptr", lanes, ReductionIoDType::F32);
        body.push(format!("add.u32 %r_k, %r_k, {lanes}; bra L_dw;"));
    } else {
        body.push("add.u64 %rd_ag_row, %rd_ag, %rd_row_off;".into());
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_dk: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_dke;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; ld.shared.u32 %r_idx, [%r_saddr];".into());
        // CTA-uniform bounds check before forming source row pointer.
        body.push("setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv, %p_neg, %p_hi;".into());
        // All threads have read the route before its slot changes: a reduction over several warps synchronizes them.
        body.push("mov.f32 %f_sum, 0f00000000; @!%p_inv bra L_dk_sum; bar.sync 0; bra L_dk_store; L_dk_sum:".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_idx; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes; add.u64 %rd_src_row, %rd_src, %rd_tmp;".into());
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_col, %r_tid;".into());
        body.push("L_dc: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_dce;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_src_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_ag_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_v, %f_w, %f_acc;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_dc; L_dce:"));
        emit_block_reduce_f32(&mut body, "%f_acc", "%f_sum", ReduceOp::Sum, plan.warps_per_block, 0, "gd_sum");
        if plan.warps_per_block == 1 {
            body.push("bar.sync 0;".into());
        }
        // The route is used up, so its sum takes its place until all of the row are known.
        body.push("L_dk_store: setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_dkn;".into());
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; st.shared.f32 [%r_saddr], %f_sum;".into());
        body.push("L_dkn: add.u32 %r_k, %r_k, 1; bra L_dk;".into());

        let lanes = results_per_store(routes, ReductionIoDType::F32);
        body.push("L_dke: setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_tmp, %r_t, {}; add.u64 %rd_tmp, %rd_out, %rd_tmp; mov.u32 %r_k, 0;", routes * 4));
        body.push(format!("L_dw: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_exit;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff;".into());
        for i in 0..lanes {
            body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", 4 * i));
        }
        body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
        emit_results_store(&mut body, "%rd_ptr", lanes, ReductionIoDType::F32);
        body.push(format!("add.u32 %r_k, %r_k, {lanes}; bra L_dw;"));
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_acc", "%f_v", "%f_w", "%f_sum", "%f_shfl", "%f_wacc"]),
        PtxRegDecl::named(PtxType::F32, &RESULTS[..4]),
        PtxRegDecl::named(PtxType::U32, &["%r_src_rows", "%r_T", "%r_cols", "%r_t", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_tbl_base", "%r_wgt_base", "%r_off", "%r_soff", "%r_saddr", "%r_idx", "%r_col", "%r_k", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_src", "%rd_tbl", "%rd_ag", "%rd_w", "%rd_init", "%rd_out", "%rd_smem_tmp", "%rd_d_bytes", "%rd_row_off", "%rd_out_row_off", "%rd_out_row", "%rd_init_row", "%rd_ag_row", "%rd_src_row", "%rd_coff", "%rd_out_coff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_kd", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_neg", "%p_hi", "%p_inv"]),
    ];
    if fused_dot {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_acc", routes));
        reg_decls.push(PtxRegDecl::bank(PtxType::U64, "%rd_src", routes));
        reg_decls.push(PtxRegDecl::bank(PtxType::Pred, "%p_inv", routes));
    }

    finalize_planned_row_kernel(
        Emitter::GatherRow,
        facts,
        planned,
        kernel_name,
        Some("smem_g".into()),
        reg_decls,
        body,
    )
}
