//! Stage 4 Warp-Native Block-Scaled Quantization (`MxFp8` & `NvFp4`), MoE `TopKRouter`,
//! and Zero-Atomic Routed Gather (`GatherSum` & `GatherDot`) PTX emitters.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    BlockQuantFormat, BlockQuantizeSpec, GateActivation, GatherRowKind, GatherRowSpec,
    RowHardwareFacts, RowSpecError, RouterSpec, validate_block_quant_spec,
    validate_gather_row_spec, validate_router_spec,
};
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_gate_act_f32, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, emit_scale_tile_byte_offset,
    emit_subwarp_max_u32, finalize_row_kernel, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Emits warp-native block-scaled quantization kernel (`MxFp8` block=32 via 1 warp/block;
/// `NvFp4` block=16 via 1 half-warp/block with Blackwell `cvt.rn.satfinite.e2m1x2.f32`).
/// Supports row-major, transposed, Blackwell 128×4 tiled scales, and fused gated SwiGLU+MXFP8.
pub fn emit_block_quantize_ptx(spec: BlockQuantizeSpec) -> Result<GeneratedKernel, RowSpecError> {
    let facts = RowHardwareFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_block_quantize_ptx_with_facts(spec, facts)
}

/// Like [`emit_block_quantize_ptx`], using caller-supplied target [`RowHardwareFacts`].
pub fn emit_block_quantize_ptx_with_facts(
    spec: BlockQuantizeSpec,
    facts: RowHardwareFacts,
) -> Result<GeneratedKernel, RowSpecError> {
    let threads = validate_block_quant_spec(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let elem_bytes = spec.io_dtype.element_bytes();
    let is_fp4 = matches!(spec.format, BlockQuantFormat::NvFp4);
    let block_sz: u32 = if is_fp4 { 16 } else { 32 };
    let pack: u32 = if is_fp4 { 2 } else { 1 };
    let blocks_per_cta = threads / block_sz;
    let elems_per_cta = threads;

    let kernel_name = format!(
        "rime_rows_bquant_{}_{}_{}{}{}{}{}_{}",
        if is_fp4 { "nvfp4" } else { "mxfp8" },
        spec.io_dtype.tag(),
        if spec.transpose { "t" } else { "n" },
        if spec.tiled_scales { "_tiled" } else { "" },
        if spec.fused_gated_swiglu { "_gated" } else { "" },
        if spec.keep_activation { "_kept" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let u8_mask = dtype_bit(BufferDType::U8);
    let f8_mask = dtype_bit(BufferDType::F8E4M3Fn);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };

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

    let code_spec = if spec.transpose {
        FormalBufferSpec {
            dtype_mask: if is_fp4 { u8_mask } else { f8_mask },
            rank: Some(2),
            dims: [eq_c, DimConstraint::DivArgDim { arg: 0, dim: 0, div: pack as u16 }, d_any, d_any],
            same_dtype_as_arg: None,
        }
    } else if spec.fused_gated_swiglu {
        FormalBufferSpec {
            dtype_mask: f8_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::DivArgDim { arg: 0, dim: 1, div: 2 }, d_any, d_any],
            same_dtype_as_arg: None,
        }
    } else {
        FormalBufferSpec {
            dtype_mask: if is_fp4 { u8_mask } else { f8_mask },
            rank: Some(2),
            dims: [eq_r, DimConstraint::DivArgDim { arg: 0, dim: 1, div: pack as u16 }, d_any, d_any],
            same_dtype_as_arg: None,
        }
    };

    let scale_mask = if is_fp4 { f8_mask | u8_mask } else { u8_mask };
    let scale_spec = if spec.tiled_scales {
        if spec.transpose {
            FormalBufferSpec {
                dtype_mask: scale_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::DivArgDim { arg: 0, dim: 1, div: 128 },
                    DimConstraint::DivArgDim { arg: 0, dim: 0, div: (4 * block_sz) as u16 },
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                ],
                same_dtype_as_arg: None,
            }
        } else {
            let sdiv = if spec.fused_gated_swiglu { 2 * 4 * block_sz } else { 4 * block_sz };
            FormalBufferSpec {
                dtype_mask: scale_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::DivArgDim { arg: 0, dim: 0, div: 128 },
                    DimConstraint::DivArgDim { arg: 0, dim: 1, div: sdiv as u16 },
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                ],
                same_dtype_as_arg: None,
            }
        }
    } else if spec.transpose {
        FormalBufferSpec {
            dtype_mask: scale_mask,
            rank: Some(2),
            dims: [eq_c, DimConstraint::DivArgDim { arg: 0, dim: 0, div: block_sz as u16 }, d_any, d_any],
            same_dtype_as_arg: None,
        }
    } else {
        let sdiv = if spec.fused_gated_swiglu { 2 * block_sz } else { block_sz };
        FormalBufferSpec {
            dtype_mask: scale_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::DivArgDim { arg: 0, dim: 1, div: sdiv as u16 }, d_any, d_any],
            same_dtype_as_arg: None,
        }
    };

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_codes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [x_dim0, x_dim1, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut ret_specs = vec![code_spec, scale_spec];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if spec.keep_activation {
        params.push(PtxParam { name: "p_kept".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(2));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::DivArgDim { arg: 0, dim: 1, div: 2 }, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        if spec.fused_gated_swiglu {
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: 2 }
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
        },
    ]);
    if is_fp4 {
        params.push(PtxParam { name: "p_tensor_scale".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }

    let (grid0, grid1) = if spec.transpose {
        (
            GridDimRule::EqArgDim { arg: 0, dim: 1 },
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: elems_per_cta, mul: 1 },
        )
    } else if spec.fused_gated_swiglu {
        (
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: 2 * elems_per_cta, mul: 1 },
        )
    } else {
        (
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: elems_per_cta, mul: 1 },
        )
    };
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [grid0, grid1, GridDimRule::Fixed(1)],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 warp-native block-scaled quantization (0 SMEM, 0 barriers)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_codes, [p_codes]; cvta.to.global.u64 %rd_codes, %rd_codes;".into());
    body.push("ld.param.u64 %rd_scales, [p_scales]; cvta.to.global.u64 %rd_scales, %rd_scales;".into());
    if spec.keep_activation {
        body.push("ld.param.u64 %rd_kept, [p_kept]; cvta.to.global.u64 %rd_kept, %rd_kept;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if is_fp4 {
        body.push("ld.param.f32 %f_tscale, [p_tensor_scale];".into());
    }

    // Coordinates: `across_id` = output row (`%ctaid.x`), `along_idx` = `%ctaid.y * elems_per_cta + %tid.x`.
    // Only CTA-uniform `across` bounds branch early; per-lane `along` OOB threads participate in
    // subwarp shuffles with `%f_val = 0.0` (preventing half-warp deadlock on odd-multiple-of-16 NVFP4
    // widths) and skip all global loads/stores via `%p_in`.
    body.push("mov.u32 %r_across, %ctaid.x; mov.u32 %r_ctay, %ctaid.y; mov.u32 %r_tid, %tid.x;".into());
    body.push(format!("mad.lo.u32 %r_along, %r_ctay, {elems_per_cta}, %r_tid;"));
    body.push("mov.f32 %f_val, 0f00000000;".into());
    if spec.transpose {
        body.push("setp.ge.u32 %p_oob, %r_across, %r_cols; @%p_oob bra L_exit;".into());
        body.push("mov.u32 %r_along_len, %r_rows;".into());
        body.push("setp.lt.u32 %p_in, %r_along, %r_along_len; @!%p_in bra L_after_load;".into());
        // Source element x[along, across].
        body.push("mul.wide.u32 %rd_el, %r_along, %r_cols;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_across; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
    } else if spec.fused_gated_swiglu {
        body.push("setp.ge.u32 %p_oob, %r_across, %r_rows; @%p_oob bra L_exit;".into());
        body.push("mov.u32 %r_along_len, %r_cols;".into());
        body.push("setp.lt.u32 %p_in, %r_along, %r_along_len; @!%p_in bra L_after_load;".into());
        // Source gate_up[across, 0..cols] and [across, cols..2*cols].
        body.push("shl.b32 %r_stride2, %r_cols, 1;".into());
        body.push("mul.wide.u32 %rd_el, %r_across, %r_stride2;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_g", "%rd_ptr", spec.io_dtype);
        body.push(format!("mul.wide.u32 %rd_tmp, %r_cols, {elem_bytes}; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;"));
        emit_scalar_load_to_f32(&mut body, "%f_u", "%rd_ptr", spec.io_dtype);
        emit_gate_act_f32(&mut body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
        emit_round_to_io_f32(&mut body, "%f_act", spec.io_dtype);
        body.push("mul.f32 %f_val, %f_act, %f_u;".into());
        emit_round_to_io_f32(&mut body, "%f_val", spec.io_dtype);
        if spec.keep_activation {
            body.push("mul.wide.u32 %rd_ke, %r_across, %r_cols; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_ke, %rd_ke, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {elem_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.io_dtype);
        }
    } else {
        body.push("setp.ge.u32 %p_oob, %r_across, %r_rows; @%p_oob bra L_exit;".into());
        body.push("mov.u32 %r_along_len, %r_cols;".into());
        body.push("setp.lt.u32 %p_in, %r_along, %r_along_len; @!%p_in bra L_after_load;".into());
        body.push("mul.wide.u32 %rd_el, %r_across, %r_cols;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
    }
    body.push("L_after_load:".into());

    // Block index & subwarp lane index.
    let blk_shift = if is_fp4 { 4 } else { 5 };
    let blk_mask = block_sz - 1;
    body.push(format!("shr.u32 %r_blk, %r_along, {blk_shift};"));
    body.push(format!("and.b32 %r_blane, %r_tid, {blk_mask};"));
    body.push(format!("shr.u32 %r_nblks, %r_along_len, {blk_shift};"));
    let _ = blocks_per_cta;

    // Unsigned bit-magnitude max across 32 lanes (MXFP8) or 16 lanes (NVFP4).
    body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff;".into());
    emit_subwarp_max_u32(&mut body, "%r_abs", "%r_peak", is_fp4);

    if !is_fp4 {
        // OCP MXFP8 exact E8M0 scale extraction.
        body.push("shr.u32 %r_biased, %r_peak, 23;".into());
        body.push("setp.ne.u32 %p_fin, %r_biased, 255;".into());
        body.push("setp.gt.u32 %p_gt8, %r_biased, 8;".into());
        body.push("sub.u32 %r_tmp, %r_biased, 8;".into());
        body.push("selp.u32 %r_stored, %r_tmp, 0, %p_gt8;".into());
        body.push("min.u32 %r_stored, %r_stored, 254;".into());
        body.push("sub.u32 %r_inv_b, 254, %r_stored;".into());
        body.push("shl.b32 %r_inv_b, %r_inv_b, 23; mov.b32 %f_inv, %r_inv_b;".into());
        body.push("selp.u32 %r_stored, %r_stored, 255, %p_fin;".into());
        body.push("selp.f32 %f_inv, %f_inv, 0f3f800000, %p_fin;".into());
        body.push("mul.f32 %f_sc, %f_val, %f_inv;".into());
        body.push("@!%p_in bra L_exit;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc;".into());
        body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
        body.push("mul.wide.u32 %rd_co, %r_across, %r_along_len; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
    } else {
        // Blackwell NVFP4 exact TE/Dew `nvfp4_fast_block` + native `cvt.rn.satfinite.e2m1x2.f32`.
        body.push("div.rn.f32 %f_enc, 0f3f800000, %f_tscale;".into());
        body.push("mov.b32 %r_st_bits, %f_enc;".into());
        body.push("setp.gt.u32 %p_i0, %r_st_bits, 0x7f800000;".into());
        body.push("setp.gt.u32 %p_i1, %r_peak, 0x7f800000; or.pred %p_inv, %p_i0, %p_i1;".into());
        body.push("setp.eq.u32 %p_i0, %r_peak, 0; setp.eq.u32 %p_i1, %r_st_bits, 0x7f800000;".into());
        body.push("and.pred %p_i0, %p_i0, %p_i1; or.pred %p_inv, %p_inv, %p_i0;".into());
        body.push("min.f32 %f_held, %f_enc, 0f7f7fffff;".into());
        body.push("mul.rn.f32 %f_held6, %f_held, 0f3e2aaaab;".into()); // held * fp32(1/6)
        body.push("mov.b32 %f_peak, %r_peak; mul.f32 %f_ratio, %f_peak, %f_held6;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_ratio, %f_ratio;".into());
        body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_stored, %uh0; and.b32 %r_stored, %r_stored, 255;".into());
        body.push("selp.u32 %r_stored, 127, %r_stored, %p_inv;".into());
        body.push("cvt.u16.u32 %uh0, %r_stored; mov.b16 %h0, %uh0;".into());
        body.push("cvt.rn.f16x2.e4m3x2 %b_f16x2, %h0; mov.b32 {%h0, %h1}, %b_f16x2; cvt.f32.f16 %f_dec, %h0;".into());
        body.push("setp.gt.f32 %p_pos, %f_dec, 0f00000000;".into());
        body.push("selp.f32 %f_den, %f_dec, 0f3f800000, %p_pos;".into());
        body.push("div.rn.f32 %f_inv, %f_held, %f_den;".into());
        body.push("mul.f32 %f_sc, %f_val, %f_inv; selp.f32 %f_sc, %f_sc, 0f00000000, %p_pos;".into());
        // Pack even+odd lanes into one byte via xor-1 shuffle and Blackwell e2m1x2.
        body.push("mov.b32 %b_shfl_in, %f_sc;".into());
        body.push("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, 1, 31, 0xffffffff;".into());
        body.push("mov.b32 %f_odd, %b_shfl_out;".into());
        body.push("@!%p_in bra L_exit;".into());
        body.push("and.b32 %r_tmp, %r_blane, 1; setp.eq.u32 %p_even, %r_tmp, 0; @!%p_even bra L_after_code;".into());
        body.push("cvt.rn.satfinite.e2m1x2.f32 %b8_p, %f_odd, %f_sc;".into());
        body.push("mov.b32 %b_pair, {%b8_p, %b8_p, %b8_p, %b8_p}; mov.b32 %r_cvt, %b_pair;".into());
        body.push("shr.u32 %r_hlen, %r_along_len, 1; shr.u32 %r_hidx, %r_along, 1;".into());
        body.push("mul.wide.u32 %rd_co, %r_across, %r_hlen; cvt.u64.u32 %rd_tmp, %r_hidx; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
        body.push("L_after_code:".into());
    }

    // Subwarp lane 0 stores block scale byte (linear or Blackwell 128×4 tiled).
    body.push("setp.eq.u32 %p_l0, %r_blane, 0; @!%p_l0 bra L_exit;".into());
    if spec.tiled_scales {
        emit_scale_tile_byte_offset(&mut body, "%rd_soff", "%r_across", "%r_blk", "%r_nblks");
    } else {
        body.push("mul.wide.u32 %rd_soff, %r_across, %r_nblks; cvt.u64.u32 %rd_tmp, %r_blk; add.u64 %rd_soff, %rd_soff, %rd_tmp;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_scales, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;".into());

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_val", "%f_g", "%f_u", "%f_act", "%f_sig_tmp", "%f_one_m_sig", "%f_tscale", "%f_enc", "%f_held", "%f_held6", "%f_peak", "%f_ratio", "%f_dec", "%f_den", "%f_inv", "%f_sc", "%f_odd"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_across", "%r_ctay", "%r_tid", "%r_along", "%r_along_len", "%r_stride2", "%r_blk", "%r_blane", "%r_nblks", "%r_abs", "%r_peak", "%r_biased", "%r_tmp", "%r_stored", "%r_inv_b", "%r_st_bits", "%r_hlen", "%r_hidx", "%r_shfl_u", "%r_cvt", "%r_st0", "%r_st1", "%r_st2"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_x", "%rd_codes", "%rd_scales", "%rd_kept", "%rd_el", "%rd_ke", "%rd_off", "%rd_co", "%rd_soff", "%rd_tmp", "%rd_st_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_f16x2", "%b_pair"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_p"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_in", "%p_sig_zero", "%p_fin", "%p_gt8", "%p_i0", "%p_i1", "%p_inv", "%p_pos", "%p_even", "%p_l0"]),
    ];

    let min_cta = if threads <= 512 && threads * 2 <= facts.resident_threads { 2 } else { 1 };
    finalize_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        0,
        threads,
        min_cta,
        spec.uses_pdl,
        kernel_name,
        params,
        None,
        reg_decls,
        body,
        formal_abi,
    )
}

/// Emits fused MoE Softmax + Top-K router kernel (replaces 13 XLA launches per MoE layer):
/// arbitrary expert count `E` (zero static cap), NaN-safe lowest-index tie breaking, optional
/// renormalized softmax weights over chosen experts, and optional single-row expert counts.
pub fn emit_router_ptx(spec: RouterSpec) -> Result<GeneratedKernel, RowSpecError> {
    let facts = RowHardwareFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_router_ptx_with_facts(spec, facts)
}

pub fn emit_router_ptx_with_facts(
    spec: RouterSpec,
    facts: RowHardwareFacts,
) -> Result<GeneratedKernel, RowSpecError> {
    let plan = validate_router_spec(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let stride = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let wval_off = plan.reduce_scratch_bytes;
    let widx_off = wval_off + warps * 4;
    let cidx_off = widx_off + warps * 4;
    let cval_off = cidx_off + top_k * 4;

    let kernel_name = format!(
        "rime_rows_router_k{}_rn{}_cnt{}_{}{}_{}",
        top_k,
        u8::from(spec.renormalize),
        u8::from(spec.emit_counts),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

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
        dims: [if spec.emit_counts { DimConstraint::Fixed(1) } else { d_any }, DimConstraint::AtLeast(top_k), d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(top_k), d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(top_k), d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, eq_e, d_any, d_any], same_dtype_as_arg: None },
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
        ret_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [eq_e, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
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
        allowed_aliases: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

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
    body.push(format!("add.u32 %r_wv_base, %r_smem_base, {wval_off};"));
    body.push(format!("add.u32 %r_wi_base, %r_smem_base, {widx_off};"));
    body.push(format!("add.u32 %r_ci_base, %r_smem_base, {cidx_off};"));
    body.push(format!("add.u32 %r_cv_base, %r_smem_base, {cval_off};"));

    body.push("mul.wide.u32 %rd_row_off, %r_row, %r_E; shl.b64 %rd_row_off, %rd_row_off, 2;".into());
    body.push("add.u64 %rd_log_row, %rd_log, %rd_row_off; add.u64 %rd_sc_row, %rd_sc, %rd_row_off;".into());
    body.push(format!("mul.wide.u32 %rd_k_off, %r_row, {};", top_k * 4));
    body.push("add.u64 %rd_w_row, %rd_w, %rd_k_off; add.u64 %rd_idx_row, %rd_idx, %rd_k_off;".into());

    // Pass 1: row max logit.
    body.push("mov.f32 %f_acc, 0fff800000; mov.u32 %r_e, %r_tid;".into());
    body.push("L_rmax: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rmaxe;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push("max.f32 %f_acc, %f_acc, %f_v;".into());
    if spec.emit_counts {
        body.push("mov.u32 %r_oi, 0; add.u64 %rd_ptr, %rd_cnt, %rd_off; st.global.u32 [%rd_ptr], %r_oi;".into());
    }
    body.push(format!("add.u32 %r_e, %r_e, {stride}; bra L_rmax; L_rmaxe:"));
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_rmax", ReduceOp::Max, warps, 0, "rt_max");

    // Pass 2: exp sum.
    body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_e, %r_tid;".into());
    body.push("L_rsum: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rsume;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push(format!("sub.f32 %f_v, %f_v, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"));
    body.push("add.f32 %f_acc, %f_acc, %f_v;".into());
    body.push(format!("add.u32 %r_e, %r_e, {stride}; bra L_rsum; L_rsume:"));
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_rsum", ReduceOp::Sum, warps, warps * 4, "rt_sum");
    if !spec.accurate {
        body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum;".into());
    }

    // Pass 3: write normalized scores[t, e].
    body.push("mov.u32 %r_e, %r_tid;".into());
    body.push("L_rsc: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rsce;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push(format!("sub.f32 %f_v, %f_v, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"));
    if spec.accurate {
        body.push("div.rn.f32 %f_v, %f_v, %f_rsum;".into());
    } else {
        body.push("mul.f32 %f_v, %f_v, %f_inv;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_sc_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
    body.push(format!("add.u32 %r_e, %r_e, {stride}; bra L_rsc; L_rsce: bar.sync 0;"));

    // Iterative top-k selection (NaN-safe, lowest-index tie break).
    body.push("mov.u32 %r_k, 0;".into());
    body.push(format!("L_tk: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_tke;"));
    body.push("mov.f32 %f_bv, 0fff800000; mov.u32 %r_bi, %r_E; mov.u32 %r_e, %r_tid;".into());
    body.push("L_scan: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_scane;".into());
    // Skip experts already chosen in smem_cidx[0..k].
    body.push("mov.u32 %r_p, 0;".into());
    body.push("L_chk: setp.ge.u32 %p_pd, %r_p, %r_k; @%p_pd bra L_chke;".into());
    body.push("shl.b32 %r_soff, %r_p, 2; add.u32 %r_saddr, %r_ci_base, %r_soff; ld.shared.u32 %r_prev, [%r_saddr];".into());
    body.push("setp.eq.u32 %p_hit, %r_prev, %r_e; @%p_hit bra L_scann;".into());
    body.push("add.u32 %r_p, %r_p, 1; bra L_chk; L_chke:".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_sc_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    // NaN ranks above every number (`lax.top_k` order).
    body.push("setp.nan.f32 %p_nan, %f_v, %f_v; selp.f32 %f_rv, 0f7f800000, %f_v, %p_nan;".into());
    body.push("setp.gt.f32 %p_gt, %f_rv, %f_bv; setp.eq.f32 %p_eq, %f_rv, %f_bv; setp.lt.u32 %p_lt, %r_e, %r_bi;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lt; or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push("selp.f32 %f_bv, %f_rv, %f_bv, %p_gt; selp.u32 %r_bi, %r_e, %r_bi, %p_gt;".into());
    body.push(format!("L_scann: add.u32 %r_e, %r_e, {stride}; bra L_scan; L_scane:"));

    // Warp-butterfly argmax `(f_bv, r_bi)`.
    for delta in [16u32, 8, 4, 2, 1] {
        body.push(format!("mov.b32 %b_shfl_in, %f_bv; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %f_ov, %b_shfl_out;"));
        body.push(format!("mov.b32 %b_shfl_in, %r_bi; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_oi, %b_shfl_out;"));
        body.push("setp.gt.f32 %p_gt, %f_ov, %f_bv; setp.eq.f32 %p_eq, %f_ov, %f_bv; setp.lt.u32 %p_lt, %r_oi, %r_bi;".into());
        body.push("and.pred %p_eq, %p_eq, %p_lt; or.pred %p_gt, %p_gt, %p_eq;".into());
        body.push("selp.f32 %f_bv, %f_ov, %f_bv, %p_gt; selp.u32 %r_bi, %r_oi, %r_bi, %p_gt;".into());
    }
    body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_w0r;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_wv_base, %r_soff; st.shared.f32 [%r_saddr], %f_bv;".into());
    body.push("add.u32 %r_saddr, %r_wi_base, %r_soff; st.shared.u32 [%r_saddr], %r_bi;".into());
    body.push("L_w0r: bar.sync 0; setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_tkn;".into());
    body.push("mov.f32 %f_bv, 0fff800000; mov.u32 %r_bi, %r_E; mov.u32 %r_p, 0;".into());
    body.push(format!("L_wr: setp.ge.u32 %p_pd, %r_p, {warps}; @%p_pd bra L_wre;"));
    body.push("shl.b32 %r_soff, %r_p, 2; add.u32 %r_saddr, %r_wv_base, %r_soff; ld.shared.f32 %f_ov, [%r_saddr];".into());
    body.push("add.u32 %r_saddr, %r_wi_base, %r_soff; ld.shared.u32 %r_oi, [%r_saddr];".into());
    body.push("setp.gt.f32 %p_gt, %f_ov, %f_bv; setp.eq.f32 %p_eq, %f_ov, %f_bv; setp.lt.u32 %p_lt, %r_oi, %r_bi;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lt; or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push("selp.f32 %f_bv, %f_ov, %f_bv, %p_gt; selp.u32 %r_bi, %r_oi, %r_bi, %p_gt;".into());
    body.push("add.u32 %r_p, %r_p, 1; bra L_wr; L_wre:".into());

    // Record chosen expert index & value (logit if renormalizing, else score) in SMEM + global indices.
    // Guard `%r_bi < %r_E` so degenerate `E < top_k` calls never read/write out of bounds.
    body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_ci_base, %r_soff; st.shared.u32 [%r_saddr], %r_bi;".into());
    body.push("mul.wide.u32 %rd_off, %r_k, 4; add.u64 %rd_ptr, %rd_idx_row, %rd_off; st.global.u32 [%rd_ptr], %r_bi;".into());
    body.push("mov.f32 %f_v, 0f00000000; setp.lt.u32 %p_lt, %r_bi, %r_E; @!%p_lt bra L_tkn_store;".into());
    body.push("mul.wide.u32 %rd_off, %r_bi, 4;".into());
    if spec.renormalize {
        body.push("add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    } else {
        body.push("add.u64 %rd_ptr, %rd_sc_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    }
    if spec.emit_counts {
        body.push("add.u64 %rd_ptr, %rd_cnt, %rd_off; ld.global.u32 %r_oi, [%rd_ptr]; add.u32 %r_oi, %r_oi, 1; st.global.u32 [%rd_ptr], %r_oi;".into());
    }
    body.push("L_tkn_store: add.u32 %r_saddr, %r_cv_base, %r_soff; st.shared.f32 [%r_saddr], %f_v;".into());
    body.push("L_tkn: bar.sync 0; add.u32 %r_k, %r_k, 1; bra L_tk; L_tke:".into());

    // Thread 0 writes chosen weights (renormalizing softmax over chosen logits when requested).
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
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_kw: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_exit;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff; ld.shared.f32 %f_v, [%r_saddr];".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_v, %f_v, %f_rsum;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum; mul.f32 %f_v, %f_v, %f_inv;".into());
        }
        body.push("mul.wide.u32 %rd_off, %r_k, 4; add.u64 %rd_ptr, %rd_w_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
        body.push("add.u32 %r_k, %r_k, 1; bra L_kw;".into());
    } else {
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_kw: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_exit;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("mul.wide.u32 %rd_off, %r_k, 4; add.u64 %rd_ptr, %rd_w_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
        body.push("add.u32 %r_k, %r_k, 1; bra L_kw;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_acc", "%f_v", "%f_rv", "%f_rmax", "%f_rsum", "%f_inv", "%f_bv", "%f_ov", "%f_shfl", "%f_wacc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_E", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_wv_base", "%r_wi_base", "%r_ci_base", "%r_cv_base", "%r_e", "%r_k", "%r_p", "%r_bi", "%r_oi", "%r_prev", "%r_soff", "%r_saddr"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_log", "%rd_w", "%rd_idx", "%rd_sc", "%rd_cnt", "%rd_smem_tmp", "%rd_row_off", "%rd_k_off", "%rd_log_row", "%rd_sc_row", "%rd_w_row", "%rd_idx_row", "%rd_off", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_d", "%p_pd", "%p_hit", "%p_nan", "%p_gt", "%p_eq", "%p_lt", "%p_lane0", "%p_w0", "%p_inw", "%p_t0"]),
    ];

    finalize_row_kernel(
        spec.target_sm,
        ReductionIoDType::F32,
        plan.total_smem_bytes,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        kernel_name,
        params,
        Some("smem_rt".into()),
        reg_decls,
        body,
        formal_abi,
    )
}

/// Emits zero-atomic routed gather kernels (`GatherSum` combine & `GatherDot` route-weight cotangent).
pub fn emit_gather_row_ptx(spec: GatherRowSpec) -> Result<GeneratedKernel, RowSpecError> {
    let facts = RowHardwareFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_gather_row_ptx_with_facts(spec, facts)
}

pub fn emit_gather_row_ptx_with_facts(
    spec: GatherRowSpec,
    facts: RowHardwareFacts,
) -> Result<GeneratedKernel, RowSpecError> {
    let plan = validate_gather_row_spec(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let is_dot = matches!(spec.kind, GatherRowKind::GatherDot);
    let routes = spec.routes;
    let tbl_off = plan.reduce_scratch_bytes;
    let wgt_off = tbl_off + align_up(routes * 4, 16);
    let smem_bytes = plan.total_smem_bytes;

    let kernel_name = format!(
        "rime_rows_{}_{}_k{}_w{}_i{}{}_{}",
        if is_dot { "gather_dot" } else { "gather_sum" },
        spec.io_dtype.tag(),
        routes,
        u8::from(spec.has_weights),
        u8::from(spec.has_initial),
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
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
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [d_any, DimConstraint::Fixed(routes), d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];

    let ret_specs = if is_dot {
        params.push(PtxParam { name: "p_against".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(2));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_t, eq_d, d_any, d_any], same_dtype_as_arg: Some(0) });
        vec![FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(routes), d_any, d_any], same_dtype_as_arg: None }]
    } else {
        if spec.has_weights {
            params.push(PtxParam { name: "p_weights".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(routes), d_any, d_any], same_dtype_as_arg: None });
        }
        if spec.has_initial {
            params.push(PtxParam { name: "p_init".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_t, eq_d, d_any, d_any], same_dtype_as_arg: Some(0) });
        }
        vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_t, eq_d, d_any, d_any], same_dtype_as_arg: Some(0) }]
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
        allowed_aliases: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 1, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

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
    body.push("mov.u32 %r_k, %r_tid;".into());
    body.push(format!("L_tc_loop: setp.ge.u32 %p_inw, %r_k, {routes}; @%p_inw bra L_tc;"));
    body.push(format!("mad.lo.u32 %r_off, %r_t, {routes}, %r_k; mul.wide.u32 %rd_ptr, %r_off, 4;"));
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

    if !is_dot {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
        if spec.has_initial {
            body.push("add.u64 %rd_init_row, %rd_init, %rd_row_off;".into());
        }
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_gc: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        if spec.has_initial {
            body.push("add.u64 %rd_ptr, %rd_init_row, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_acc", "%rd_ptr", spec.io_dtype);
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
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_gc;"));
    } else {
        body.push("add.u64 %rd_ag_row, %rd_ag, %rd_row_off;".into());
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_dk: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_exit;"));
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; ld.shared.u32 %r_idx, [%r_saddr];".into());
        // CTA-uniform bounds check before forming source row pointer.
        body.push("setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv, %p_neg, %p_hi;".into());
        body.push("mov.f32 %f_sum, 0f00000000; @%p_inv bra L_dk_store;".into());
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
        body.push("L_dk_store: setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_dkn;".into());
        body.push(format!("mad.lo.u32 %r_off, %r_t, {routes}, %r_k; mul.wide.u32 %rd_ptr, %r_off, 4;"));
        body.push("add.u64 %rd_ptr, %rd_out, %rd_ptr; st.global.f32 [%rd_ptr], %f_sum;".into());
        body.push("L_dkn: add.u32 %r_k, %r_k, 1; bra L_dk;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_acc", "%f_v", "%f_w", "%f_sum", "%f_shfl", "%f_wacc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_src_rows", "%r_T", "%r_cols", "%r_t", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_tbl_base", "%r_wgt_base", "%r_off", "%r_soff", "%r_saddr", "%r_idx", "%r_col", "%r_k", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_src", "%rd_tbl", "%rd_ag", "%rd_w", "%rd_init", "%rd_out", "%rd_smem_tmp", "%rd_d_bytes", "%rd_row_off", "%rd_out_row", "%rd_init_row", "%rd_ag_row", "%rd_src_row", "%rd_coff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_kd", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_neg", "%p_hi", "%p_inv"]),
    ];

    finalize_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        smem_bytes,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        kernel_name,
        params,
        Some("smem_g".into()),
        reg_decls,
        body,
        formal_abi,
    )
}
