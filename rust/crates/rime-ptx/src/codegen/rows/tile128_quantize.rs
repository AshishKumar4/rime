//! Vectorized `[128×128]` 16-bit (`Bf16`/`F16`) MXFP8 quantizer (`#![forbid(unsafe_code)]`).
//!
//! Shared across row-only (`512` B tiled scale panel), transposed (`33,792` B swizzled SMEM,
//! including gathered row indexing `has_gather=true` and fused SwiGLU/prologue + kept output),
//! and single-read dual-orientation MXFP8 launches:
//! - Bijective zero-bank-conflict SMEM layout (`Swizzle(4, 4, 7)` XOR + `Swizzle(1, 3, 11)`
//!   half-swap on rows `64..128`), reading 2 adjacent columns per `ld.shared.b32` in Phase 2.
//! - Interleaved even/odd 4-lane peak butterfly reductions in Phase 2 to hide SHFL latency.
//! - Alignment guard (`%p_vec`) hoisted once outside tile/batch loops so aligned tensors execute
//!   100% branchless `ld.global.v4.b32` / `st.global.v2.b32` / `st.global.v4.b32` transfers.

use crate::codegen::block_scales::{emit_in_tile_place, emit_tile_base};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::Program;
use crate::codegen::ir::{GeneratedKernel, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{RowHookRole, RowHookSite, hooks_symbol_tag};
use crate::codegen::rows::plan::{BlockQuantFormat, BlockQuantizeSpec, GateActivation, RowSpecError};
use crate::codegen::rows::primitives::{
    PlannedRowKernel, emit_gate_act_f32, emit_round_to_io_f32, emit_row_exit,
    emit_scalar_store_from_f32,
};
use crate::codegen::rows::quantize::{
    BlockQuantizeOptions, emit_bq_entry_x_and_live, emit_bq_eval_prologue_lane,
    emit_bq_store_kept_vec, emit_bq_unpack_v4_to_f32, emit_mxfp8_scale_only, finalize_bq_kernel,
};

/// SMEM bytes for vectorized `[128×128]` 16-bit MXFP8 transpose/dual quantization
/// (`32,768` B swizzled tile + `512` B row scale panel + `512` B col scale panel).
pub const BLOCK_QUANT_TILE128_SMEM_BYTES: u32 = 33_792;
/// SMEM bytes for `[128×128]` untransposed 16-bit MXFP8 row quantization (`512` B scale panel).
pub(crate) const BLOCK_QUANT_TILE128_ROW_SMEM_BYTES: u32 = 512;

/// Shared layout decision: whether `BlockQuantize` executes the vectorized `[128×128]` 16-bit
/// MXFP8 fast path (shared across ABI planning, PTX emission, and `cost.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) const fn block_quantize_uses_tile128_params(
    spec: BlockQuantizeSpec,
    group_blocks: u32,
    input_parts: u32,
    has_prologue: bool,
    has_prologue_sides: bool,
    prologue_matches_io: bool,
    has_decoded: bool,
    has_kept: bool,
    threads: u32,
    max_smem_bytes: u32,
) -> bool {
    let is_16bit = matches!(spec.io_dtype, ReductionIoDType::Bf16 | ReductionIoDType::F16);
    let round_noop = match spec.rounded_to {
        None => true,
        Some(rt) => matches!(
            (spec.io_dtype, rt),
            (ReductionIoDType::Bf16, ReductionIoDType::Bf16)
                | (ReductionIoDType::F16, ReductionIoDType::F16)
        ),
    };
    let is_row_only = !spec.transpose && !spec.dual_orientation;
    let shape_128 = if spec.dual_orientation {
        spec.tiled_scales || spec.tiled_scales_col
    } else {
        spec.tiled_scales
    };
    let threads_ok = if spec.dual_orientation {
        threads == 128
    } else {
        threads == 128 || threads == 256
    };
    let parts_ok = if spec.dual_orientation {
        !has_prologue && !spec.fused_gated_swiglu && !has_kept && input_parts <= 1
    } else {
        !has_prologue_sides
            && input_parts <= 2
            && (!has_prologue || is_row_only || prologue_matches_io)
    };
    let smem_need = if is_row_only {
        BLOCK_QUANT_TILE128_ROW_SMEM_BYTES
    } else {
        BLOCK_QUANT_TILE128_SMEM_BYTES
    };
    matches!(spec.format, BlockQuantFormat::MxFp8)
        && is_16bit
        && round_noop
        && shape_128
        && group_blocks <= 1
        && parts_ok
        && !has_decoded
        && threads_ok
        && smem_need <= max_smem_bytes
}

fn block_quantize_prologue_matches_io(spec: BlockQuantizeSpec, prog: Option<&Program>) -> bool {
    let Some(prog) = prog else {
        return true;
    };
    let Some(out) = prog.outputs().first() else {
        return false;
    };
    matches!(
        (spec.io_dtype, out.dtype),
        (ReductionIoDType::Bf16, crate::codegen::hooks::Dtype::Bf16)
            | (ReductionIoDType::F16, crate::codegen::hooks::Dtype::F16)
    )
}

pub(crate) fn block_quantize_uses_tile128(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    threads: u32,
    facts: NvidiaTargetFacts,
) -> bool {
    !opts.per_row_46_mae
        && !opts.has_slices()
        && block_quantize_uses_tile128_params(
            spec,
            opts.effective_scale_group_blocks(),
            opts.effective_parts(spec),
            opts.prologue.is_some(),
            opts.prologue.is_some_and(|p| !p.sides().is_empty()),
            block_quantize_prologue_matches_io(spec, opts.prologue),
            opts.decoded_dtype.is_some(),
            opts.keeps_activation(spec),
            threads,
            facts.max_smem_bytes,
        )
}

fn emit_local_abs_max8(body: &mut Vec<String>, f_pfx: &str, dst: &str) {
    body.push(format!("mov.b32 {dst}, {f_pfx}0; and.b32 {dst}, {dst}, 0x7fffffff;"));
    for i in 1..8usize {
        body.push(format!(
            "mov.b32 %r_abs, {f_pfx}{i}; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 {dst}, {dst}, %r_abs;"
        ));
    }
}

fn emit_subwarp_max4_pair(body: &mut Vec<String>, a: &str, b: Option<&str>) {
    for delta in [2u32, 1] {
        body.push(format!("mov.b32 %b_shfl_in, {a};"));
        body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
        if let Some(b_reg) = b {
            body.push(format!("mov.b32 %b_shfl_in2, {b_reg};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out2, %b_shfl_in2, {delta}, 31, 0xffffffff;"
            ));
        }
        body.push(format!("mov.b32 %r_shfl_u, %b_shfl_out; max.u32 {a}, {a}, %r_shfl_u;"));
        if let Some(b_reg) = b {
            body.push(format!("mov.b32 %r_shfl_u2, %b_shfl_out2; max.u32 {b_reg}, {b_reg}, %r_shfl_u2;"));
        }
    }
}

pub(crate) fn emit_block_quantize_tile128_ptx(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
    threads: u32,
    planned: PlannedRowKernel,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let warps = threads / 32;
    let is_dual = spec.dual_orientation;
    let is_row_only = !is_dual && !spec.transpose;
    let ceil_pow2_scale = opts.ceil_pow2_scale;
    let has_gather = !is_dual && opts.has_gather;
    let parts = if is_dual { 1 } else { opts.effective_parts(spec) };
    let keep_act = !is_dual && opts.keeps_activation(spec);
    let kept_dt = opts.effective_kept_dtype(spec);
    let kept_bytes = kept_dt.element_bytes();
    let has_transform = !is_dual && (opts.prologue.is_some() || spec.fused_gated_swiglu);
    let row_tiled = spec.tiled_scales;
    let col_tiled = if is_dual { spec.tiled_scales_col } else { spec.tiled_scales };
    let cvt_16 = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
        "cvt.f32.bf16"
    } else {
        "cvt.f32.f16"
    };
    let pack_16 = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
        "cvt.rn.bf16x2.f32"
    } else {
        "cvt.rn.f16x2.f32"
    };
    let mul_op = if ceil_pow2_scale { "mul.rn.f32" } else { "mul.f32" };
    let round_tag = match spec.rounded_to {
        Some(rt) => format!("_r{}", rt.tag()),
        None => String::new(),
    };
    let mut opt_tag = String::new();
    if keep_act && kept_dt != spec.io_dtype {
        opt_tag.push_str("_kd_");
        opt_tag.push_str(kept_dt.tag());
    }
    if parts > 1 && !spec.fused_gated_swiglu {
        opt_tag.push_str(&format!("_p{parts}"));
    }
    if let Some(prog) = opts.prologue {
        opt_tag.push_str(&hooks_symbol_tag(Some(prog), None, &[]));
    }
    let spec_key = if is_dual {
        format!(
            "rime_rows_bquant_mxfp8_{}_dual_t128_w{}{}{}{}{}{}{}{}_{}",
            spec.io_dtype.tag(),
            warps,
            if spec.batched { "_b3" } else { "" },
            if spec.has_live { "_live" } else { "" },
            round_tag,
            if spec.tiled_scales { "_tr" } else { "" },
            if spec.tiled_scales_col { "_tc" } else { "" },
            if ceil_pow2_scale { "_cp2" } else { "" },
            if spec.uses_pdl { "_pdl" } else { "" },
            arch,
        )
    } else {
        format!(
            "rime_rows_bquant_mxfp8_{}_{}_t128_w{}{}{}{}{}{}{}{}{}{}{}{}_{}",
            spec.io_dtype.tag(),
            if is_row_only { "n" } else { "t" },
            warps,
            if spec.batched { "_b3" } else { "" },
            if spec.has_live { "_live" } else { "" },
            if has_gather { "_gath" } else { "" },
            round_tag,
            if spec.tiled_scales { "_tiled" } else { "" },
            if spec.fused_gated_swiglu { "_gated" } else { "" },
            if keep_act { "_kept" } else { "" },
            if ceil_pow2_scale { "_cp2" } else { "" },
            if spec.accurate { "_acc" } else { "" },
            if spec.uses_pdl { "_pdl" } else { "" },
            opt_tag,
            arch,
        )
    };
    let prefix = if is_dual {
        format!("rime_rows_bquant_mxfp8_dual_{}", spec.io_dtype.tag())
    } else {
        format!("rime_rows_bquant_mxfp8_{}", spec.io_dtype.tag())
    };
    let kernel_name = crate::codegen::ir::kernel_symbol(&prefix, &spec_key);

    let mut body = Vec::with_capacity(512);
    emit_bq_entry_x_and_live(
        &mut body,
        "// Stage 4 vectorized [128x128] 16-bit MXFP8 quantization (swizzled SMEM, hoisted alignment)",
        spec,
    );
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather]; cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    if is_dual {
        body.push("ld.param.u64 %rd_cr0, [p_codes_r]; cvta.to.global.u64 %rd_cr0, %rd_cr0;".into());
        body.push("ld.param.u64 %rd_sr0, [p_scales_r]; cvta.to.global.u64 %rd_sr0, %rd_sr0;".into());
        body.push("ld.param.u64 %rd_cc0, [p_codes_c]; cvta.to.global.u64 %rd_cc0, %rd_cc0;".into());
        body.push("ld.param.u64 %rd_sc0, [p_scales_c]; cvta.to.global.u64 %rd_sc0, %rd_sc0;".into());
    } else {
        body.push("ld.param.u64 %rd_cc0, [p_codes]; cvta.to.global.u64 %rd_cc0, %rd_cc0;".into());
        body.push("ld.param.u64 %rd_sc0, [p_scales]; cvta.to.global.u64 %rd_sc0, %rd_sc0;".into());
        if keep_act {
            body.push("ld.param.u64 %rd_kept0, [p_kept]; cvta.to.global.u64 %rd_kept0, %rd_kept0;".into());
        }
    }
    if spec.batched {
        body.push("ld.param.u32 %r_batch, [p_batch];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if has_gather {
        body.push("ld.param.u32 %r_m_src, [p_m_src];".into());
    }
    body.push("shr.u32 %r_ntr, %r_rows, 7; shr.u32 %r_ntc, %r_cols, 7;".into());
    if is_dual && !row_tiled {
        body.push("shr.u32 %r_nblks_r, %r_cols, 5;".into());
    }
    if !col_tiled {
        body.push("shr.u32 %r_nblks_c, %r_rows, 5;".into());
    }
    if is_dual {
        body.push("mov.u32 %r_tr, %ctaid.x; setp.ge.u32 %p_oob, %r_tr, %r_ntr; @%p_oob bra L_exit;".into());
        body.push("shl.b32 %r_r0, %r_tr, 7;".into());
    } else {
        body.push("mov.u32 %r_tc, %ctaid.x; setp.ge.u32 %p_oob, %r_tc, %r_ntc; @%p_oob bra L_exit;".into());
        body.push("shl.b32 %r_c0, %r_tc, 7;".into());
    }

    // Hoisted CTA-uniform alignment check (`p_x` 16B, `p_codes_*` 8B, `p_scales_*` 16B/4B, `p_kept` 16B).
    body.push("cvt.u32.u64 %r_tmp, %rd_x0; and.b32 %r_tmp, %r_tmp, 15; setp.eq.u32 %p_vec, %r_tmp, 0;".into());
    body.push("cvt.u32.u64 %r_tmp, %rd_cc0; and.b32 %r_tmp, %r_tmp, 7; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;".into());
    body.push(format!(
        "cvt.u32.u64 %r_tmp, %rd_sc0; and.b32 %r_tmp, %r_tmp, {}; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;",
        if col_tiled { 15 } else { 3 }
    ));
    if keep_act {
        body.push("cvt.u32.u64 %r_tmp, %rd_kept0; and.b32 %r_tmp, %r_tmp, 15; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;".into());
    }
    if is_dual {
        body.push("cvt.u32.u64 %r_tmp, %rd_cr0; and.b32 %r_tmp, %r_tmp, 7; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;".into());
        body.push(format!(
            "cvt.u32.u64 %r_tmp, %rd_sr0; and.b32 %r_tmp, %r_tmp, {}; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;",
            if row_tiled { 15 } else { 3 }
        ));
    }

    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("shr.u32 %r_lhalf, %r_lane, 4; and.b32 %r_ch, %r_lane, 15;".into());
    body.push("and.b32 %r_blane, %r_ch, 3; shr.u32 %r_lb, %r_ch, 2;".into());
    body.push("setp.eq.u32 %p_l0, %r_blane, 0;".into());
    body.push("shl.b32 %r_w2, %r_warp, 1; add.u32 %r_w2, %r_w2, %r_lhalf;".into());
    body.push("mov.u32 %r_gy, %nctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push("shl.b32 %r_ch8, %r_ch, 3;".into());
    if parts > 1 {
        body.push("mul.wide.u32 %rd_pstep, %r_cols, 2;".into());
    }
    if spec.batched {
        body.push("mov.u32 %r_b, %ctaid.z; mov.u32 %r_gz, %nctaid.z;".into());
        body.push("cvt.u64.u32 %rd_batch, %r_batch; cvt.u64.u32 %rd_gz, %r_gz;".into());
        body.push("mul.wide.u32 %rd_plane_c, %r_rows, %r_cols;".into());
        body.push(format!("shl.b64 %rd_plane_x, %rd_plane_c, {};", 1 + u32::from(parts > 1)));
        body.push("shr.u64 %rd_plane_s, %rd_plane_c, 5;".into());
        if keep_act {
            body.push(format!("mul.lo.u64 %rd_plane_k, %rd_plane_c, {kept_bytes};"));
        }
    }

    let p1_step = warps * 2;
    let emit_quant_from_peak = |body: &mut Vec<String>,
                                f_pfx: &str,
                                codes_base: &str,
                                across: &str,
                                along_len: &str,
                                along_off: &str,
                                smem_scale_base_off: u32,
                                local_across: &str,
                                tiled: bool,
                                aligned: bool,
                                tag: &str| {
        emit_mxfp8_scale_only(body, ceil_pow2_scale);
        for w in 0..2usize {
            let b = w * 4;
            body.push(format!(
                "{mul_op} %f_sc, {f_pfx}{b}, %f_inv; {mul_op} %f_odd, {f_pfx}{}, %f_inv;",
                b + 1
            ));
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_odd, %f_sc;".into());
            body.push(format!(
                "{mul_op} %f_sc, {f_pfx}{}, %f_inv; {mul_op} %f_odd, {f_pfx}{}, %f_inv;",
                b + 2,
                b + 3
            ));
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h1, %f_odd, %f_sc;".into());
            body.push(format!("mov.b32 %b_v{w}, {{%h0, %h1}};"));
        }
        body.push(format!(
            "mul.wide.u32 %rd_co, {across}, {along_len}; cvt.u64.u32 %rd_tmp, {along_off}; add.u64 %rd_co, %rd_co, %rd_tmp;"
        ));
        body.push(format!("add.u64 %rd_ptr, {codes_base}, %rd_co;"));
        if aligned {
            body.push("st.global.v2.b32 [%rd_ptr], {%b_v0, %b_v1};".into());
        } else {
            for idx in 0..8usize {
                let reg = if idx < 4 { "%b_v0" } else { "%b_v1" };
                let sh = (idx % 4) * 8;
                body.push(format!("mov.b32 %r_tmp, {reg};"));
                if sh > 0 {
                    body.push(format!("shr.u32 %r_tmp, %r_tmp, {sh};"));
                }
                if idx == 0 {
                    body.push("st.global.u8 [%rd_ptr], %r_tmp;".into());
                } else {
                    body.push(format!("st.global.u8 [%rd_ptr + {idx}], %r_tmp;"));
                }
            }
        }
        body.push(format!("@!%p_l0 bra L_{tag}_SCD;"));
        if tiled {
            emit_in_tile_place(body, "%r_st0", (local_across, "%r_lb"), "%r_st1");
        } else {
            body.push(format!("shl.b32 %r_st0, {local_across}, 2; or.b32 %r_st0, %r_st0, %r_lb;"));
        }
        body.push(format!("add.u32 %r_st0, %r_st0, {smem_scale_base_off}; add.u32 %r_st0, %r_smem_base, %r_st0;"));
        body.push("st.shared.u8 [%r_st0], %r_stored;".into());
        body.push(format!("L_{tag}_SCD:"));
    };

    let emit_scale_flush = |body: &mut Vec<String>,
                            smem_off: u32,
                            scales_base: &str,
                            tiled: bool,
                            owner_warp: u32,
                            tile_a: &str,
                            tile_b: &str,
                            ntiles_b: &str,
                            row0: &str,
                            nblks_b: &str,
                            aligned: bool,
                            tag: &str| {
        if tiled {
            body.push(format!("setp.eq.u32 %p_in, %r_warp, {owner_warp}; @!%p_in bra L_{tag}_DONE;"));
            body.push("shl.b32 %r_tmp, %r_lane, 4;".into());
            body.push(format!("add.u32 %r_sa, %r_smem_base, {smem_off}; add.u32 %r_sa, %r_sa, %r_tmp;"));
            body.push("ld.shared.v4.b32 {%b_v0, %b_v1, %b_v2, %b_v3}, [%r_sa];".into());
            emit_tile_base(body, "%rd_soff", (tile_a, tile_b, ntiles_b), "%rd_tmp");
            body.push("cvt.u64.u32 %rd_tmp, %r_tmp; add.u64 %rd_soff, %rd_soff, %rd_tmp;".into());
            body.push(format!("add.u64 %rd_ptr, {scales_base}, %rd_soff;"));
            if aligned {
                body.push("st.global.v4.b32 [%rd_ptr], {%b_v0, %b_v1, %b_v2, %b_v3};".into());
            } else {
                for idx in 0..16usize {
                    let reg = format!("%b_v{}", idx / 4);
                    let sh = (idx % 4) * 8;
                    body.push(format!("mov.b32 %r_tmp, {reg};"));
                    if sh > 0 {
                        body.push(format!("shr.u32 %r_tmp, %r_tmp, {sh};"));
                    }
                    if idx == 0 {
                        body.push("st.global.u8 [%rd_ptr], %r_tmp;".into());
                    } else {
                        body.push(format!("st.global.u8 [%rd_ptr + {idx}], %r_tmp;"));
                    }
                }
            }
            body.push(format!("L_{tag}_DONE:"));
        } else {
            body.push(format!("setp.lt.u32 %p_in, %r_tid, 128; @!%p_in bra L_{tag}_DONE;"));
            body.push("shl.b32 %r_tmp, %r_tid, 2;".into());
            body.push(format!("add.u32 %r_sa, %r_smem_base, {smem_off}; add.u32 %r_sa, %r_sa, %r_tmp;"));
            body.push("ld.shared.u32 %r_cvt, [%r_sa];".into());
            body.push(format!("add.u32 %r_st0, {row0}, %r_tid; shl.b32 %r_st1, {tile_b}, 2;"));
            body.push(format!(
                "mul.wide.u32 %rd_soff, %r_st0, {nblks_b}; cvt.u64.u32 %rd_tmp, %r_st1; add.u64 %rd_soff, %rd_soff, %rd_tmp;"
            ));
            body.push(format!("add.u64 %rd_ptr, {scales_base}, %rd_soff;"));
            if aligned {
                body.push("st.global.u32 [%rd_ptr], %r_cvt;".into());
            } else {
                for idx in 0..4usize {
                    if idx == 0 {
                        body.push("st.global.u8 [%rd_ptr], %r_cvt;".into());
                    } else {
                        body.push(format!("shr.u32 %r_tmp, %r_cvt, {}; st.global.u8 [%rd_ptr + {idx}], %r_tmp;", idx * 8));
                    }
                }
            }
            body.push(format!("L_{tag}_DONE:"));
        }
    };

    let emit_tile_walk = |body: &mut Vec<String>, aligned: bool, pfx: &str| {
        if spec.batched {
            body.push("cvt.u64.u32 %rd_b, %r_b;".into());
            body.push(format!("L_{pfx}_B_LOOP:"));
            body.push(format!("setp.ge.u64 %p_bdone, %rd_b, %rd_batch; @%p_bdone bra L_exit;"));
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_x; add.u64 %rd_x, %rd_x0, %rd_tmp;".into());
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_cc, %rd_cc0, %rd_tmp;".into());
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_sc, %rd_sc0, %rd_tmp;".into());
            if keep_act {
                body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_k; add.u64 %rd_kept, %rd_kept0, %rd_tmp;".into());
            }
            if is_dual {
                body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_cr, %rd_cr0, %rd_tmp;".into());
                body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_sr, %rd_sr0, %rd_tmp;".into());
            }
        } else {
            body.push("mov.u64 %rd_x, %rd_x0; mov.u64 %rd_cc, %rd_cc0; mov.u64 %rd_sc, %rd_sc0;".into());
            if keep_act {
                body.push("mov.u64 %rd_kept, %rd_kept0;".into());
            }
            if is_dual {
                body.push("mov.u64 %rd_cr, %rd_cr0; mov.u64 %rd_sr, %rd_sr0;".into());
            }
        }
        if is_dual {
            body.push("mov.u32 %r_tc, %ctaid.y;".into());
            body.push(format!("L_{pfx}_TILE_LOOP:"));
            body.push(format!("setp.ge.u32 %p_tdone, %r_tc, %r_ntc; @%p_tdone bra L_{pfx}_TILE_DONE;"));
            body.push("shl.b32 %r_c0, %r_tc, 7;".into());
        } else {
            body.push("mov.u32 %r_tr, %ctaid.y;".into());
            body.push(format!("L_{pfx}_TILE_LOOP:"));
            body.push(format!("setp.ge.u32 %p_tdone, %r_tr, %r_ntr; @%p_tdone bra L_{pfx}_TILE_DONE;"));
            body.push("shl.b32 %r_r0, %r_tr, 7;".into());
        }

        let emit_load_v4_part = |body: &mut Vec<String>, dst_pfx: &str| {
            if aligned {
                body.push(format!("ld.global.v4.b32 {{{dst_pfx}0, {dst_pfx}1, {dst_pfx}2, {dst_pfx}3}}, [%rd_ptr];"));
            } else {
                for w in 0..4usize {
                    body.push(format!(
                        "ld.global.u16 %uh0, [%rd_ptr + {}]; ld.global.u16 %uh1, [%rd_ptr + {}]; mov.b16 %h0, %uh0; mov.b16 %h1, %uh1; mov.b32 {dst_pfx}{w}, {{%h0, %h1}};",
                        w * 4,
                        w * 4 + 2
                    ));
                }
            }
        };
        let emit_store_kept = |body: &mut Vec<String>| {
            body.push("mul.wide.u32 %rd_ke, %r_r, %r_cols; cvt.u64.u32 %rd_tmp, %r_c_ld; add.u64 %rd_ke, %rd_ke, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {kept_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
            if aligned {
                emit_bq_store_kept_vec(body, kept_dt, "%f_e", 8);
            } else {
                for i in 0..8usize {
                    if i > 0 {
                        body.push(format!("add.u64 %rd_ptr, %rd_ptr, {kept_bytes};"));
                    }
                    emit_scalar_store_from_f32(body, "%rd_ptr", &format!("%f_e{i}"), kept_dt);
                }
            }
        };

        // Phase 1: coalesced 16B row loads -> direct row quant (`is_row_only`) or swizzled SMEM.
        body.push("add.u32 %r_c_ld, %r_c0, %r_ch8;".into());
        body.push("mov.u32 %r_lr, %r_w2;".into());
        body.push(format!("L_{pfx}_P1_LOOP:"));
        body.push(format!("setp.ge.u32 %p_p1d, %r_lr, 128; @%p_p1d bra L_{pfx}_P1_DONE;"));
        body.push("add.u32 %r_r, %r_r0, %r_lr;".into());
        if has_transform {
            for p in 0..parts as usize {
                body.push(format!("mov.b32 %b_p{p}_0, 0; mov.b32 %b_p{p}_1, 0; mov.b32 %b_p{p}_2, 0; mov.b32 %b_p{p}_3, 0;"));
            }
            if spec.has_live {
                body.push(format!("setp.lt.u32 %p_live, %r_r, %r_live; @!%p_live bra L_{pfx}_P1_LDD;"));
            }
            body.push("mul.wide.u32 %rd_el, %r_r, %r_cols;".into());
            if parts > 1 {
                body.push("shl.b64 %rd_el, %rd_el, 1;".into());
            }
            body.push("cvt.u64.u32 %rd_tmp, %r_c_ld; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
            body.push("shl.b64 %rd_off, %rd_el, 1; add.u64 %rd_ptr, %rd_x, %rd_off;".into());
            for p in 0..parts as usize {
                if p > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_pstep;".into());
                }
                emit_load_v4_part(body, &format!("%b_p{p}_"));
            }
            body.push(format!("L_{pfx}_P1_LDD:"));
            if let Some(prog) = opts.prologue {
                let lane_regs = ["%f_pl0", "%f_pl1"];
                let pro_site = RowHookSite {
                    role: RowHookRole::Formed,
                    row: "%r_r",
                    col: "%r_fcol",
                    rows: "%r_rows",
                    cols: "%r_cols",
                    accurate: spec.accurate,
                };
                for i in 0..8usize {
                    if i == 0 {
                        body.push("mov.u32 %r_fcol, %r_c_ld;".into());
                    } else {
                        body.push(format!("add.u32 %r_fcol, %r_c_ld, {i};"));
                    }
                    emit_bq_eval_prologue_lane(
                        body,
                        spec,
                        prog,
                        pro_site,
                        &lane_regs[..parts as usize],
                        &[],
                        (i, &format!("{pfx}P"), &format!("%f_e{i}")),
                    );
                }
            } else {
                for i in 0..8usize {
                    let w = i / 2;
                    let hreg = if i.is_multiple_of(2) { "%h0" } else { "%h1" };
                    body.push(format!("mov.b32 {{%h0, %h1}}, %b_p0_{w}; {cvt_16} %f_g, {hreg};"));
                    body.push(format!("mov.b32 {{%h0, %h1}}, %b_p1_{w}; {cvt_16} %f_u, {hreg};"));
                    emit_gate_act_f32(body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
                    emit_round_to_io_f32(body, "%f_act", spec.io_dtype);
                    body.push(format!("mul.f32 %f_e{i}, %f_act, %f_u;"));
                    emit_round_to_io_f32(body, &format!("%f_e{i}"), spec.io_dtype);
                }
            }
            if keep_act {
                emit_store_kept(body);
            }
            if !is_row_only {
                for w in 0..4usize {
                    body.push(format!("{pack_16} %b_v{w}, %f_e{}, %f_e{};", w * 2 + 1, w * 2));
                }
            }
        } else {
            if has_gather {
                body.push("mov.b32 %b_v0, 0; mov.b32 %b_v1, 0; mov.b32 %b_v2, 0; mov.b32 %b_v3, 0;".into());
                body.push("mul.wide.u32 %rd_off, %r_r, 4; add.u64 %rd_ptr, %rd_gath, %rd_off;".into());
                body.push("ld.global.u32 %r_src_r, [%rd_ptr];".into());
                body.push(format!("setp.lt.u32 %p_live, %r_src_r, %r_m_src; @!%p_live bra L_{pfx}_P1_LDD;"));
                body.push("mul.wide.u32 %rd_el, %r_src_r, %r_cols; cvt.u64.u32 %rd_tmp, %r_c_ld; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
            } else {
                if spec.has_live {
                    body.push("mov.b32 %b_v0, 0; mov.b32 %b_v1, 0; mov.b32 %b_v2, 0; mov.b32 %b_v3, 0;".into());
                    body.push(format!("setp.lt.u32 %p_live, %r_r, %r_live; @!%p_live bra L_{pfx}_P1_LDD;"));
                }
                body.push("mul.wide.u32 %rd_el, %r_r, %r_cols; cvt.u64.u32 %rd_tmp, %r_c_ld; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
            }
            body.push("shl.b64 %rd_off, %rd_el, 1; add.u64 %rd_ptr, %rd_x, %rd_off;".into());
            emit_load_v4_part(body, "%b_v");
            if has_gather || spec.has_live {
                body.push(format!("L_{pfx}_P1_LDD:"));
            }
            if keep_act {
                emit_bq_unpack_v4_to_f32(body, spec.io_dtype, 0, "%b_v", "%f_e");
                emit_store_kept(body);
            }
        }

        if is_row_only {
            if !has_transform && !keep_act {
                emit_bq_unpack_v4_to_f32(body, spec.io_dtype, 0, "%b_v", "%f_e");
            }
            emit_local_abs_max8(body, "%f_e", "%r_peak");
            emit_subwarp_max4_pair(body, "%r_peak", None);
            emit_quant_from_peak(
                body, "%f_e", "%rd_cc", "%r_r", "%r_cols", "%r_c_ld", 0, "%r_lr", row_tiled, aligned,
                &format!("{pfx}_P1"),
            );
        } else {
            // Bijective SMEM swizzle (`Swizzle(4, 4, 7)` XOR + `Swizzle(1, 3, 11)` half-swap on rows 64..128).
            body.push("shr.u32 %r_tmp, %r_lr, 3; xor.b32 %r_tmp, %r_ch, %r_tmp; shl.b32 %r_tmp, %r_tmp, 4;".into());
            body.push("shl.b32 %r_sa, %r_lr, 8; add.u32 %r_sa, %r_sa, %r_tmp; add.u32 %r_sa, %r_smem_base, %r_sa;".into());
            body.push("setp.ge.u32 %p_hi_r, %r_lr, 64;".into());
            body.push("@!%p_hi_r st.shared.v4.b32 [%r_sa], {%b_v0, %b_v1, %b_v2, %b_v3};".into());
            body.push("@%p_hi_r st.shared.v4.b32 [%r_sa], {%b_v2, %b_v3, %b_v0, %b_v1};".into());
            if is_dual {
                emit_bq_unpack_v4_to_f32(body, spec.io_dtype, 0, "%b_v", "%f_e");
                emit_local_abs_max8(body, "%f_e", "%r_peak");
                emit_subwarp_max4_pair(body, "%r_peak", None);
                emit_quant_from_peak(
                    body, "%f_e", "%rd_cr", "%r_r", "%r_cols", "%r_c_ld", 32_768, "%r_lr",
                    row_tiled, aligned, &format!("{pfx}_P1"),
                );
            }
        }
        body.push(format!("add.u32 %r_lr, %r_lr, {p1_step}; bra L_{pfx}_P1_LOOP;"));
        body.push(format!("L_{pfx}_P1_DONE:"));
        body.push("bar.sync 0;".into());

        if !is_row_only {
            // Phase 2: 32-bit `ld.shared.b32` column-pair reads + interleaved even/odd peak shuffles.
            body.push("add.u32 %r_r_st, %r_r0, %r_ch8;".into());
            body.push("shl.b32 %r_rseg_b, %r_ch, 11;".into());
            body.push("mov.u32 %r_p, %r_w2;".into());
            body.push(format!("L_{pfx}_P2_LOOP:"));
            body.push(format!("setp.ge.u32 %p_p2d, %r_p, 64; @%p_p2d bra L_{pfx}_P2_DONE;"));
            body.push("shr.u32 %r_tmp, %r_p, 2; xor.b32 %r_tmp, %r_tmp, %r_ch; shl.b32 %r_tmp, %r_tmp, 4;".into());
            body.push("and.b32 %r_st0, %r_p, 3; shr.u32 %r_st1, %r_ch, 3; shl.b32 %r_st1, %r_st1, 1; xor.b32 %r_st0, %r_st0, %r_st1; shl.b32 %r_st0, %r_st0, 2; add.u32 %r_tmp, %r_tmp, %r_st0;".into());
            body.push("add.u32 %r_sa, %r_rseg_b, %r_tmp; add.u32 %r_sa, %r_smem_base, %r_sa;".into());
            for i in 0..8usize {
                let off = i * 256;
                let ld = if off == 0 {
                    "ld.shared.b32 %b_v0, [%r_sa];".to_string()
                } else {
                    format!("ld.shared.b32 %b_v0, [%r_sa + {off}];")
                };
                body.push(format!(
                    "{ld} mov.b32 {{%h0, %h1}}, %b_v0; {cvt_16} %f_e{i}, %h0; {cvt_16} %f_o{i}, %h1;"
                ));
            }
            emit_local_abs_max8(body, "%f_e", "%r_peak");
            emit_local_abs_max8(body, "%f_o", "%r_peak_o");
            emit_subwarp_max4_pair(body, "%r_peak", Some("%r_peak_o"));
            body.push("shl.b32 %r_lc, %r_p, 1; add.u32 %r_c, %r_c0, %r_lc;".into());
            emit_quant_from_peak(
                body, "%f_e", "%rd_cc", "%r_c", "%r_rows", "%r_r_st", 33_280, "%r_lc", col_tiled,
                aligned, &format!("{pfx}_P2E"),
            );
            body.push("mov.u32 %r_peak, %r_peak_o; add.u32 %r_lc, %r_lc, 1; add.u32 %r_c, %r_c, 1;".into());
            emit_quant_from_peak(
                body, "%f_o", "%rd_cc", "%r_c", "%r_rows", "%r_r_st", 33_280, "%r_lc", col_tiled,
                aligned, &format!("{pfx}_P2O"),
            );
            body.push(format!("add.u32 %r_p, %r_p, {p1_step}; bra L_{pfx}_P2_LOOP;"));
            body.push(format!("L_{pfx}_P2_DONE:"));
            body.push("bar.sync 0;".into());
        }

        if is_row_only {
            emit_scale_flush(
                body, 0, "%rd_sc", row_tiled, 0, "%r_tr", "%r_tc", "%r_ntc", "%r_r0", "%r_nblks_r",
                aligned, &format!("{pfx}_FLR"),
            );
        } else {
            if is_dual {
                emit_scale_flush(
                    body, 32_768, "%rd_sr", row_tiled, 0, "%r_tr", "%r_tc", "%r_ntc", "%r_r0",
                    "%r_nblks_r", aligned, &format!("{pfx}_FLR"),
                );
            }
            let col_owner_warp = if is_dual && row_tiled && col_tiled { 1 } else { 0 };
            emit_scale_flush(
                body, 33_280, "%rd_sc", col_tiled, col_owner_warp, "%r_tc", "%r_tr", "%r_ntr",
                "%r_c0", "%r_nblks_c", aligned, &format!("{pfx}_FLC"),
            );
        }

        body.push("bar.sync 0;".into());
        if is_dual {
            body.push(format!("add.u32 %r_tc, %r_tc, %r_gy; bra L_{pfx}_TILE_LOOP;"));
        } else {
            body.push(format!("add.u32 %r_tr, %r_tr, %r_gy; bra L_{pfx}_TILE_LOOP;"));
        }
        body.push(format!("L_{pfx}_TILE_DONE:"));
        if spec.batched {
            body.push(format!("add.u64 %rd_b, %rd_b, %rd_gz; bra L_{pfx}_B_LOOP;"));
        }
    };

    body.push("@!%p_vec bra L_UNALIGNED;".into());
    emit_tile_walk(&mut body, true, "A");
    body.push("bra L_exit;".into());
    body.push("L_UNALIGNED:".into());
    emit_tile_walk(&mut body, false, "U");
    emit_row_exit(&mut body, spec.uses_pdl);

    let mut f32_regs = vec!["%f_peak", "%f_ratio", "%f_inv", "%f_sc", "%f_odd"];
    if has_transform {
        f32_regs.extend(["%f_pl0", "%f_pl1", "%f_g", "%f_u", "%f_act", "%f_sig_tmp", "%f_one_m_sig"]);
    }
    let mut u32_regs = vec![
        "%r_batch", "%r_b", "%r_gz", "%r_gy", "%r_live", "%r_rows", "%r_cols", "%r_m_src",
        "%r_src_r", "%r_ntr", "%r_ntc", "%r_nblks_r", "%r_nblks_c", "%r_tr", "%r_tc",
        "%r_r0", "%r_c0", "%r_tid", "%r_lane", "%r_warp", "%r_lhalf", "%r_ch", "%r_ch8",
        "%r_blane", "%r_lb", "%r_w2", "%r_smem_base", "%r_c_ld", "%r_r_st", "%r_rseg_b",
        "%r_lr", "%r_r", "%r_p", "%r_lc", "%r_c", "%r_sa", "%r_abs", "%r_peak", "%r_peak_o",
        "%r_biased", "%r_tmp", "%r_stored", "%r_inv_b", "%r_shfl_u", "%r_shfl_u2", "%r_cvt",
        "%r_st0", "%r_st1",
    ];
    if has_transform {
        u32_regs.push("%r_fcol");
    }
    let u64_regs = [
        "%rd_x0", "%rd_x", "%rd_live", "%rd_gath", "%rd_cr0", "%rd_cr", "%rd_sr0", "%rd_sr",
        "%rd_cc0", "%rd_cc", "%rd_sc0", "%rd_sc", "%rd_kept0", "%rd_kept", "%rd_smem", "%rd_b",
        "%rd_batch", "%rd_gz", "%rd_plane_x", "%rd_plane_c", "%rd_plane_s", "%rd_plane_k",
        "%rd_el", "%rd_off", "%rd_co", "%rd_soff", "%rd_ptr", "%rd_tmp", "%rd_pstep", "%rd_ke",
    ];
    let mut pred_regs = vec![
        "%p_oob", "%p_vec", "%p_in", "%p_l0", "%p_bdone", "%p_tdone", "%p_p1d", "%p_p2d",
        "%p_hi_r", "%p_live", "%p_fin", "%p_gt8",
    ];
    if has_transform {
        pred_regs.push("%p_act_zero");
    }
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &f32_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_e", 8),
        PtxRegDecl::bank(PtxType::F32, "%f_o", 8),
        PtxRegDecl::named(PtxType::U32, &u32_regs),
        PtxRegDecl::named(PtxType::U64, &u64_regs),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_shfl_in", "%b_shfl_out", "%b_shfl_in2", "%b_shfl_out2", "%b_v0", "%b_v1",
                "%b_v2", "%b_v3",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0", "%uh1"]),
        PtxRegDecl::named(PtxType::Pred, &pred_regs),
    ];
    if has_transform {
        for p in 0..parts as usize {
            reg_decls.push(PtxRegDecl::bank(PtxType::B32, format!("%b_p{p}_"), 4));
        }
    }

    finalize_bq_kernel(facts, planned, kernel_name, true, reg_decls, body)
}
