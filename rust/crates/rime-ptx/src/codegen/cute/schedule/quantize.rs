//! `TiledProgram` + `rime-cute` lowerer for single-read 2D `128×128` block FP8 quantization
//! (`TileOpAttachment::BlockQuant2d128`, `#![forbid(unsafe_code)]`).
//!
//! Verified via `rime_schedule::verify::verify_schedule`, `validate_tiled_program_with_access_plan`,
//! and `rime_cute::SmemStorage` (128B-aligned padded `128×129` f32 SMEM tile + 8-warp max arena),
//! lowering through `codegen::cute::sync` and `rows::primitives` with zero legacy PTX bloat in
//! `rows/quantize.rs`.

use rime_cute::SmemStorage;
use rime_facts::TargetSm;
use rime_schedule::ir::{ScalarDType, TargetCapabilities};
use rime_schedule::tile_graph::{
    BlockQuant2d128Config, GridRemap, TileOpAttachment, TiledProgram,
    build_tiled_block_quant_2d_128, validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::VerifiedReport;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::sync::emit_bar_sync;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{BlockQuantizeSpec, RowSpecError};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_round_to_io_f32, emit_row_exit, emit_scalar_load_to_f32,
    emit_subwarp_max_u32, finalize_planned_row_kernel, io_to_buffer_dtype, plain_row_abi,
    plan_row_kernel,
};
use crate::codegen::tma::BufferDType;

use super::{LoweredSchedule, ScheduleLowerError};

pub(crate) const BLOCK_QUANT_2D_128_THREADS: u32 = 256;
pub(crate) const BLOCK_QUANT_2D_128_TILE_BYTES: u32 = 128 * 129 * 4;
pub(crate) const BLOCK_QUANT_2D_128_SMEM_BYTES: u32 = BLOCK_QUANT_2D_128_TILE_BYTES + 32;

const fn io_to_scalar(dt: ReductionIoDType) -> ScalarDType {
    match dt {
        ReductionIoDType::Bf16 => ScalarDType::Bf16,
        ReductionIoDType::F16 => ScalarDType::F16,
        ReductionIoDType::F32 => ScalarDType::F32,
    }
}

const fn scalar_to_io(dt: ScalarDType) -> Result<ReductionIoDType, RowSpecError> {
    match dt {
        ScalarDType::Bf16 => Ok(ReductionIoDType::Bf16),
        ScalarDType::F16 => Ok(ReductionIoDType::F16),
        ScalarDType::F32 => Ok(ReductionIoDType::F32),
        _ => Err(RowSpecError::InvalidBlockQuantConfig),
    }
}

/// Builds the verified [`TiledProgram`] for a `BlockQuantizeSpec` with `block_2d_128 = true`.
pub(crate) fn build_block_quant_2d_128_tiled_program(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let round_tag = spec.rounded_to.map_or(String::new(), |rt| format!("_r{}", rt.tag()));
    let mode_tag = if spec.dual_orientation {
        "dual"
    } else if spec.transpose {
        "t"
    } else {
        "n"
    };
    let spec_key = format!(
        "rime_rows_bquant_2d128_{}_{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        mode_tag,
        if spec.batched { "_b3" } else { "" },
        round_tag,
        if spec.tiled_scales { "_tr" } else { "" },
        if spec.tiled_scales_col { "_tc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_bquant_2d128_{}_{}", spec.io_dtype.tag(), mode_tag),
        &spec_key,
    );
    let min_cta = (facts.max_smem_bytes / BLOCK_QUANT_2D_128_SMEM_BYTES)
        .min(facts.resident_threads / BLOCK_QUANT_2D_128_THREADS)
        .clamp(1, 2);
    build_tiled_block_quant_2d_128(BlockQuant2d128Config {
        name,
        io_dtype: io_to_scalar(spec.io_dtype),
        rounded_to: spec.rounded_to.map(io_to_scalar),
        transpose: spec.transpose,
        dual_orientation: spec.dual_orientation,
        batched: spec.batched,
        tiled_scales: spec.tiled_scales,
        tiled_scales_col: spec.tiled_scales_col,
        uses_pdl: spec.uses_pdl,
        min_cta_per_sm: min_cta,
    })
    .map_err(|_| RowSpecError::InvalidBlockQuantConfig)
}

#[derive(Clone, Copy)]
struct Decoded2d128 {
    io_dtype: ReductionIoDType,
    rounded_to: Option<ReductionIoDType>,
    transpose: bool,
    dual_orientation: bool,
    batched: bool,
    tiled_scales: bool,
    tiled_scales_col: bool,
    uses_pdl: bool,
    min_cta_per_sm: u32,
}

fn decode_2d_128(prog: &TiledProgram, facts: NvidiaTargetFacts) -> Result<Decoded2d128, RowSpecError> {
    if prog.schedule.ops.len() != 1
        || prog.grid_remap != GridRemap::Identity
        || prog.schedule.block != [BLOCK_QUANT_2D_128_THREADS, 1, 1]
    {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let Some(TileOpAttachment::BlockQuant2d128 {
        io_dtype,
        rounded_to,
        transpose,
        dual_orientation,
        batched,
        tiled_scales,
        tiled_scales_col,
        uses_pdl,
        min_cta_per_sm,
        ..
    }) = prog.op_attachments.get(&0)
    else {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    };
    if *uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    if BLOCK_QUANT_2D_128_SMEM_BYTES > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    Ok(Decoded2d128 {
        io_dtype: scalar_to_io(*io_dtype)?,
        rounded_to: rounded_to.map(scalar_to_io).transpose()?,
        transpose: *transpose,
        dual_orientation: *dual_orientation,
        batched: *batched,
        tiled_scales: *tiled_scales,
        tiled_scales_col: *tiled_scales_col,
        uses_pdl: *uses_pdl,
        min_cta_per_sm: *min_cta_per_sm,
    })
}

fn plan_decoded_2d_128(
    dec: Decoded2d128,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRowKernel, u32), RowSpecError> {
    let mut arena = SmemStorage::new(16).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let _tile_off = arena.tile(128, 129, 4).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let warp_off = arena.tile(1, 8, 4).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let smem_bytes = arena.bytes();
    if smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }

    let io_mask = dtype_bit(io_to_buffer_dtype(dec.io_dtype));
    let e8m0_u8_mask = dtype_bit(BufferDType::F8E8M0Fnu) | dtype_bit(BufferDType::U8);
    let f8_mask = dtype_bit(BufferDType::F8E4M3Fn);
    let d_any = DimConstraint::AnyPos;
    let row_dim: u8 = if dec.batched { 1 } else { 0 };
    let col_dim: u8 = if dec.batched { 2 } else { 1 };
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let mult_128 = DimConstraint::MultipleOf(128);

    let mk_codes = |across: u8, along: u8| FormalBufferSpec {
        dtype_mask: f8_mask,
        rank: Some(if dec.batched { 3 } else { 2 }),
        dims: if dec.batched {
            [eq_b, DimConstraint::EqArgDim { arg: 0, dim: across }, DimConstraint::EqArgDim { arg: 0, dim: along }, d_any, d_any]
        } else {
            [DimConstraint::EqArgDim { arg: 0, dim: across }, DimConstraint::EqArgDim { arg: 0, dim: along }, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    };
    let mk_scales = |across: u8, along: u8, tiled: bool| {
        if tiled {
            if dec.batched {
                FormalBufferSpec {
                    dtype_mask: e8m0_u8_mask,
                    rank: Some(4),
                    dims: [
                        eq_b,
                        DimConstraint::DivArgDim { arg: 0, dim: across, div: 128 },
                        DimConstraint::DivArgDim { arg: 0, dim: along, div: 128 },
                        DimConstraint::Fixed(512),
                        d_any,
                    ],
                    same_dtype_as_arg: None,
                }
            } else {
                FormalBufferSpec {
                    dtype_mask: e8m0_u8_mask,
                    rank: Some(4),
                    dims: [
                        DimConstraint::DivArgDim { arg: 0, dim: across, div: 128 },
                        DimConstraint::DivArgDim { arg: 0, dim: along, div: 128 },
                        DimConstraint::Fixed(32),
                        DimConstraint::Fixed(16),
                        d_any,
                    ],
                    same_dtype_as_arg: None,
                }
            }
        } else {
            FormalBufferSpec {
                dtype_mask: e8m0_u8_mask,
                rank: Some(if dec.batched { 3 } else { 2 }),
                dims: if dec.batched {
                    [eq_b, DimConstraint::EqArgDim { arg: 0, dim: across }, DimConstraint::DivArgDim { arg: 0, dim: along, div: 32 }, d_any, d_any]
                } else {
                    [DimConstraint::EqArgDim { arg: 0, dim: across }, DimConstraint::DivArgDim { arg: 0, dim: along, div: 32 }, d_any, d_any, d_any]
                },
                same_dtype_as_arg: None,
            }
        }
    };

    let mut params = vec![PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(if dec.batched { 3 } else { 2 }),
        dims: if dec.batched {
            [d_any, mult_128, mult_128, d_any, d_any]
        } else {
            [mult_128, mult_128, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    let ret_specs = if dec.dual_orientation {
        for (idx, name) in ["p_codes_r", "p_scales_r", "p_codes_c", "p_scales_c"].iter().enumerate() {
            params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(idx as u8));
            scalar_rules.push(ScalarParamRule::Any);
        }
        vec![
            mk_codes(row_dim, col_dim),
            mk_scales(row_dim, col_dim, dec.tiled_scales),
            mk_codes(col_dim, row_dim),
            mk_scales(col_dim, row_dim, dec.tiled_scales_col),
        ]
    } else {
        for (idx, name) in ["p_codes", "p_scales"].iter().enumerate() {
            params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(idx as u8));
            scalar_rules.push(ScalarParamRule::Any);
        }
        let (across, along) = if dec.transpose { (col_dim, row_dim) } else { (row_dim, col_dim) };
        vec![mk_codes(across, along), mk_scales(across, along, dec.tiled_scales)]
    };

    if dec.batched {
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

    let grid2 = if dec.batched {
        GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 1, mul: 1, max: 65_535 }
    } else {
        GridDimRule::Fixed(1)
    };
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        threads_per_block: BLOCK_QUANT_2D_128_THREADS,
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: 128, mul: 1 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: col_dim, div: 128, mul: 1, max: 65_535 },
            grid2,
        ],
        smem_bytes,
    });
    let planned = plan_row_kernel(
        facts.target_sm,
        dec.io_dtype,
        BLOCK_QUANT_2D_128_THREADS,
        dec.min_cta_per_sm,
        dec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((planned, warp_off))
}

fn emit_decoded_2d_128(
    kernel_name: String,
    dec: Decoded2d128,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (planned, warp_off) = plan_decoded_2d_128(dec, facts)?;
    let elem_bytes = dec.io_dtype.element_bytes();
    let emit_row = dec.dual_orientation || !dec.transpose;
    let emit_col = dec.dual_orientation || dec.transpose;
    let tiled_row = dec.tiled_scales;
    let tiled_col = if dec.dual_orientation {
        dec.tiled_scales_col
    } else {
        dec.tiled_scales
    };

    let mut body = Vec::with_capacity(280);
    body.push("// TiledProgram + rime-cute 2D 128x128 block FP8 quantization".into());
    if dec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x0, [p_x]; cvta.to.global.u64 %rd_x0, %rd_x0;".into());
    if dec.dual_orientation {
        body.push("ld.param.u64 %rd_cr0, [p_codes_r]; cvta.to.global.u64 %rd_cr0, %rd_cr0;".into());
        body.push("ld.param.u64 %rd_sr0, [p_scales_r]; cvta.to.global.u64 %rd_sr0, %rd_sr0;".into());
        body.push("ld.param.u64 %rd_cc0, [p_codes_c]; cvta.to.global.u64 %rd_cc0, %rd_cc0;".into());
        body.push("ld.param.u64 %rd_sc0, [p_scales_c]; cvta.to.global.u64 %rd_sc0, %rd_sc0;".into());
    } else if emit_row {
        body.push("ld.param.u64 %rd_cr0, [p_codes]; cvta.to.global.u64 %rd_cr0, %rd_cr0;".into());
        body.push("ld.param.u64 %rd_sr0, [p_scales]; cvta.to.global.u64 %rd_sr0, %rd_sr0;".into());
    } else {
        body.push("ld.param.u64 %rd_cc0, [p_codes]; cvta.to.global.u64 %rd_cc0, %rd_cc0;".into());
        body.push("ld.param.u64 %rd_sc0, [p_scales]; cvta.to.global.u64 %rd_sc0, %rd_sc0;".into());
    }
    if dec.batched {
        body.push("ld.param.u32 %r_batch, [p_batch];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("shr.u32 %r_nbr, %r_rows, 7; shr.u32 %r_nbc, %r_cols, 7;".into());
    body.push("mov.u32 %r_br, %ctaid.x; setp.ge.u32 %p_oob, %r_br, %r_nbr; @%p_oob bra L_exit;".into());
    body.push("shl.b32 %r_r0, %r_br, 7;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0; mov.u32 %r_gy, %nctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_s_warp_base, %r_smem_base, {warp_off};"));
    body.push("shl.b32 %r_tmp, %r_warp, 2; add.u32 %r_s_warp, %r_s_warp_base, %r_tmp;".into());

    if dec.batched {
        body.push("mov.u32 %r_b, %ctaid.z; mov.u32 %r_gz, %nctaid.z;".into());
        body.push("cvt.u64.u32 %rd_b, %r_b; cvt.u64.u32 %rd_batch, %r_batch; cvt.u64.u32 %rd_gz, %r_gz;".into());
        body.push("mul.wide.u32 %rd_plane_c, %r_rows, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_plane_x, %rd_plane_c, {elem_bytes};"));
        body.push("shr.u64 %rd_plane_s, %rd_plane_c, 5;".into());
        body.push("L_B_LOOP:".into());
        body.push("setp.ge.u64 %p_bdone, %rd_b, %rd_batch; @%p_bdone bra L_exit;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_x; add.u64 %rd_x, %rd_x0, %rd_tmp;".into());
        if emit_row {
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_cr, %rd_cr0, %rd_tmp;".into());
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_sr, %rd_sr0, %rd_tmp;".into());
        }
        if emit_col {
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_cc, %rd_cc0, %rd_tmp;".into());
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_sc, %rd_sc0, %rd_tmp;".into());
        }
    } else {
        body.push("mov.u64 %rd_x, %rd_x0;".into());
        if emit_row {
            body.push("mov.u64 %rd_cr, %rd_cr0; mov.u64 %rd_sr, %rd_sr0;".into());
        }
        if emit_col {
            body.push("mov.u64 %rd_cc, %rd_cc0; mov.u64 %rd_sc, %rd_sc0;".into());
        }
    }

    body.push("mov.u32 %r_bc, %ctaid.y;".into());
    body.push("L_BC_LOOP:".into());
    body.push("setp.ge.u32 %p_bcdone, %r_bc, %r_nbc; @%p_bcdone bra L_BC_DONE;".into());
    body.push("shl.b32 %r_c0, %r_bc, 7;".into());

    // Pass 1: single-read coalesced load -> padded SMEM + block amax.
    body.push("mov.u32 %r_peak, 0; mov.u32 %r_s, 0;".into());
    body.push("L_P1: setp.ge.u32 %p_ld, %r_s, 16; @%p_ld bra L_P1_DONE;".into());
    body.push("shl.b32 %r_tmp, %r_s, 3; add.u32 %r_rloc, %r_warp, %r_tmp; add.u32 %r_rg, %r_r0, %r_rloc;".into());
    body.push("mad.lo.u32 %r_soff, %r_rloc, 129, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_sa, %r_smem_base, %r_soff;".into());
    body.push("add.u32 %r_cg, %r_c0, %r_lane;".into());
    body.push("mul.wide.u32 %rd_el, %r_rg, %r_cols; cvt.u64.u32 %rd_tmp, %r_cg; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
    for k in 0..4u32 {
        if k > 0 {
            body.push(format!("add.u64 %rd_ptr, %rd_ptr, {};", 32 * elem_bytes));
        }
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", dec.io_dtype);
        if let Some(rt) = dec.rounded_to {
            emit_round_to_io_f32(&mut body, "%f_val", rt);
        }
        body.push(format!("st.shared.f32 [%r_sa + {}], %f_val;", k * 128));
        body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 %r_peak, %r_peak, %r_abs;".into());
    }
    body.push("add.u32 %r_s, %r_s, 1; bra L_P1; L_P1_DONE:".into());

    emit_subwarp_max_u32(&mut body, "%r_peak", "%r_peak", false);
    body.push("@%p_l0 st.shared.u32 [%r_s_warp], %r_peak;".into());
    emit_bar_sync(&mut body, 0);
    body.push("ld.shared.u32 %r_peak, [%r_s_warp_base];".into());
    for off in [4u32, 8, 12, 16, 20, 24, 28] {
        body.push(format!("ld.shared.u32 %r_tmp, [%r_s_warp_base + {off}]; max.u32 %r_peak, %r_peak, %r_tmp;"));
    }
    // `ceil_pow2(max(amax, 1e-4) / 448)` matching DeepGEMM `fp8_block_scale`.
    body.push("setp.lt.u32 %p_fin, %r_peak, 0x7f800000; mov.b32 %f_peak, %r_peak;".into());
    body.push("max.f32 %f_peak, %f_peak, 0f38d1b717; mul.f32 %f_ratio, %f_peak, 0f3b124925;".into());
    body.push("mov.b32 %r_biased, %f_ratio; add.u32 %r_tmp, %r_biased, 0x007fffff; and.b32 %r_tmp, %r_tmp, 0xff800000;".into());
    body.push("shr.u32 %r_stored, %r_tmp, 23; min.u32 %r_stored, %r_stored, 254;".into());
    body.push("sub.u32 %r_inv_b, 254, %r_stored; shl.b32 %r_inv_b, %r_inv_b, 23; mov.b32 %f_inv, %r_inv_b;".into());
    body.push("selp.u32 %r_stored, %r_stored, 255, %p_fin; selp.f32 %f_inv, %f_inv, 0f3f800000, %p_fin;".into());

    let emit_orient = |body: &mut Vec<String>, transposed: bool, tiled: bool| {
        let (lbl, c_base, s_base) = if transposed {
            ("P2C", "%rd_cc", "%rd_sc")
        } else {
            ("P2R", "%rd_cr", "%rd_sr")
        };
        body.push(format!("mov.u32 %r_s, 0; L_{lbl}: setp.ge.u32 %p_ld, %r_s, 16; @%p_ld bra L_{lbl}_DONE;"));
        if transposed {
            body.push("shl.b32 %r_tmp, %r_s, 3; add.u32 %r_cloc, %r_warp, %r_tmp; add.u32 %r_cg, %r_c0, %r_cloc;".into());
            body.push("mad.lo.u32 %r_soff, %r_lane, 129, %r_cloc; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_sa, %r_smem_base, %r_soff;".into());
            body.push("add.u32 %r_rg, %r_r0, %r_lane;".into());
            body.push(format!("mul.wide.u32 %rd_el, %r_cg, %r_rows; cvt.u64.u32 %rd_tmp, %r_rg; add.u64 %rd_el, %rd_el, %rd_tmp; add.u64 %rd_ptr, {c_base}, %rd_el;"));
        } else {
            body.push("shl.b32 %r_tmp, %r_s, 3; add.u32 %r_rloc, %r_warp, %r_tmp; add.u32 %r_rg, %r_r0, %r_rloc;".into());
            body.push("mad.lo.u32 %r_soff, %r_rloc, 129, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_sa, %r_smem_base, %r_soff;".into());
            body.push("add.u32 %r_cg, %r_c0, %r_lane;".into());
            body.push(format!("mul.wide.u32 %rd_el, %r_rg, %r_cols; cvt.u64.u32 %rd_tmp, %r_cg; add.u64 %rd_el, %rd_el, %rd_tmp; add.u64 %rd_ptr, {c_base}, %rd_el;"));
        }
        let smem_step = if transposed { 32 * 129 * 4 } else { 32 * 4 };
        for k in 0..4u32 {
            if k > 0 {
                body.push("add.u64 %rd_ptr, %rd_ptr, 32;".into());
            }
            body.push(format!("ld.shared.f32 %f_val, [%r_sa + {}];", k * smem_step));
            body.push("mul.f32 %f_sc, %f_val, %f_inv; cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc;".into());
            body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0; st.global.u8 [%rd_ptr], %r_cvt;".into());
        }
        body.push(format!("add.u32 %r_s, %r_s, 1; bra L_{lbl}; L_{lbl}_DONE:"));
        if tiled {
            let (b_out, b_in, n_in) = if transposed {
                ("%r_bc", "%r_br", "%r_nbr")
            } else {
                ("%r_br", "%r_bc", "%r_nbc")
            };
            body.push(format!("mul.wide.u32 %rd_soff, {b_out}, {n_in}; cvt.u64.u32 %rd_tmp, {b_in}; add.u64 %rd_soff, %rd_soff, %rd_tmp; shl.b64 %rd_soff, %rd_soff, 9;"));
            body.push(format!("shl.b32 %r_tmp, %r_tid, 1; cvt.u64.u32 %rd_tmp, %r_tmp; add.u64 %rd_ptr, {s_base}, %rd_soff; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;"));
        } else {
            let (a0, b_in, along_len) = if transposed {
                ("%r_c0", "%r_br", "%r_rows")
            } else {
                ("%r_r0", "%r_bc", "%r_cols")
            };
            body.push("shr.u32 %r_rloc, %r_tid, 1; and.b32 %r_tmp, %r_tid, 1; shl.b32 %r_tmp, %r_tmp, 1;".into());
            body.push(format!("add.u32 %r_rg, {a0}, %r_rloc; shl.b32 %r_cg, {b_in}, 2; add.u32 %r_cg, %r_cg, %r_tmp;"));
            body.push(format!("shr.u32 %r_nblks, {along_len}, 5; mul.wide.u32 %rd_soff, %r_rg, %r_nblks; cvt.u64.u32 %rd_tmp, %r_cg; add.u64 %rd_ptr, {s_base}, %rd_soff; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;"));
        }
        body.push("st.global.u8 [%rd_ptr], %r_stored; st.global.u8 [%rd_ptr + 1], %r_stored;".into());
    };
    if emit_row {
        emit_orient(&mut body, false, tiled_row);
    }
    if emit_col {
        emit_orient(&mut body, true, tiled_col);
    }

    emit_bar_sync(&mut body, 0);
    body.push("add.u32 %r_bc, %r_bc, %r_gy; bra L_BC_LOOP; L_BC_DONE:".into());
    if dec.batched {
        body.push("add.u64 %rd_b, %rd_b, %rd_gz; bra L_B_LOOP;".into());
    }
    emit_row_exit(&mut body, dec.uses_pdl);

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_val", "%f_peak", "%f_ratio", "%f_inv", "%f_sc"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_batch", "%r_b", "%r_gz", "%r_gy", "%r_rows", "%r_cols", "%r_nbr", "%r_nbc",
                "%r_br", "%r_bc", "%r_r0", "%r_c0", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base",
                "%r_s_warp_base", "%r_s_warp", "%r_s", "%r_rloc", "%r_cloc", "%r_rg", "%r_cg",
                "%r_soff", "%r_sa", "%r_nblks", "%r_abs", "%r_peak", "%r_biased", "%r_tmp",
                "%r_stored", "%r_inv_b", "%r_shfl_u", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x0", "%rd_x", "%rd_cr0", "%rd_cr", "%rd_sr0", "%rd_sr", "%rd_cc0", "%rd_cc",
                "%rd_sc0", "%rd_sc", "%rd_smem", "%rd_b", "%rd_batch", "%rd_gz", "%rd_plane_x",
                "%rd_plane_c", "%rd_plane_s", "%rd_el", "%rd_off", "%rd_soff", "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_bdone", "%p_bcdone", "%p_ld", "%p_fin", "%p_l0"],
        ),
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

/// Plans a `TileOpAttachment::BlockQuant2d128` program without emitting PTX.
pub(crate) fn plan_tiled_block_quant_2d_128(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let dec = decode_2d_128(prog, facts)?;
    plan_decoded_2d_128(dec, facts).map(|(p, _)| p)
}

/// Verifies `prog` (`BlockQuant2d128`) against `rime-schedule` contracts and emits ONE certified
/// `GeneratedKernel`.
pub(crate) fn emit_tiled_block_quant_2d_128(
    prog: &TiledProgram,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let spec = rime_facts::catalog::target_for_sm(facts.target_sm)
        .map_err(|_| RowSpecError::InvalidBlockQuantConfig)?;
    let caps = TargetCapabilities::from_target_spec(&spec);
    let mut owned = std::borrow::Cow::Borrowed(prog);
    let (_, access_plan) = TiledProgram::prepare_access(
        &mut owned,
        caps,
        |_| RowSpecError::InvalidBlockQuantConfig,
        |_| RowSpecError::InvalidBlockQuantConfig,
    )?;
    let active = owned.as_ref();
    validate_tiled_program_with_access_plan(active, Some(&access_plan))
        .map_err(|_| RowSpecError::InvalidBlockQuantConfig)?;
    let dec = decode_2d_128(active, facts)?;
    emit_decoded_2d_128(active.schedule.name.clone(), dec, facts)
}

/// Lowers an already-verified `TileOpAttachment::BlockQuant2d128` inside `NvidiaPtxLowerer`.
pub(super) fn lower_tiled_block_quant_2d_128(
    prog: &TiledProgram,
    target: TargetSm,
    report: VerifiedReport,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    let facts = NvidiaTargetFacts::for_sm(target)
        .map_err(|e| ScheduleLowerError::TargetLookup(format!("{e:?}")))?;
    let dec = decode_2d_128(prog, facts)
        .map_err(|e| ScheduleLowerError::Emit(format!("BlockQuant2d128 decode failed: {e:?}")))?;
    let emitted = emit_decoded_2d_128(prog.schedule.name.clone(), dec, facts)
        .map_err(|e| ScheduleLowerError::Emit(format!("BlockQuant2d128 emission failed: {e:?}")))?;
    let kernel = emitted
        .module
        .kernels
        .first()
        .cloned()
        .ok_or_else(|| ScheduleLowerError::Emit("BlockQuant2d128 emitted empty module".into()))?;
    Ok(LoweredSchedule {
        kernel,
        module: emitted.module,
        ptx_text: emitted.ptx_text,
        abi: emitted.formal_abi,
        smem_bytes: emitted.smem_bytes,
        peak_tmem_columns: 0,
        report,
    })
}
