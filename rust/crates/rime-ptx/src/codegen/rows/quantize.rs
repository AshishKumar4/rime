//! Stage 4 Warp-Native Block-Scaled Quantization (`MxFp8` & `NvFp4`), MoE `TopKRouter`,
//! and Zero-Atomic Routed Gather (`GatherSum` & `GatherDot`) PTX emitters.

use crate::codegen::block_scales::emit_place;
use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::emit::col_vector_sides;
use crate::codegen::hooks::{Extent, Kind, Program};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up, checked_align_up,
};
use crate::codegen::legalize::NvidiaTargetFacts;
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
    emit_softplus_f32,
    emit_subwarp_max_u32, emit_vec_global_load_matching, emit_vec_global_store_matching,
    emit_warp_argmax_key_idx_val, emit_warp_reduce_f32, finalize_planned_row_kernel,
    finalize_planned_row_kernel_turning, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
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
    /// Blockwise FP8 2D `128×128` block quantization (`blocks_quantized(W)`): single-read CTA per
    /// `128×128` tile computing `ceil_pow2(max(amax, 1e-4) / 448)` across the full 2D block and
    /// replicating that E8M0 scale across all `128×4` MX blocks (linear or Blackwell 512B tiled).
    /// Supports `!transpose`, `transpose`, and single-read `dual_orientation` (`codes_r` + `codes_c`),
    /// `batched`, and `rounded_to`.
    pub block_2d_128: bool,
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
            && !self.block_2d_128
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
fn emit_bq_entry_x_and_live(body: &mut Vec<String>, banner: &str, spec: BlockQuantizeSpec) {
    body.push(banner.into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x0, [p_x]; cvta.to.global.u64 %rd_x0, %rd_x0;".into());
    if spec.has_live {
        body.push("ld.param.u64 %rd_live, [p_live]; cvta.to.global.u64 %rd_live, %rd_live;".into());
        body.push("ld.global.s32 %r_live, [%rd_live]; max.s32 %r_live, %r_live, 0;".into());
    }
}

/// Shared `BlockQuantize` multi-part prologue lane loader from `x_base[row, p*cols + col]`.
fn emit_load_bq_prologue_lanes(
    body: &mut Vec<String>,
    x_base: &str,
    row_reg: &str,
    col_reg: &str,
    parts: u32,
    spec: BlockQuantizeSpec,
    lane_regs: &[&str],
) {
    let elem_bytes = spec.io_dtype.element_bytes();
    body.push(format!("mul.wide.u32 %rd_el, {row_reg}, %r_cols;"));
    if parts > 1 {
        body.push(format!("mul.lo.u64 %rd_el, %rd_el, {parts};"));
    }
    body.push(format!("cvt.u64.u32 %rd_tmp, {col_reg}; add.u64 %rd_el, %rd_el, %rd_tmp;"));
    body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, {x_base}, %rd_off;"));
    if parts > 1 {
        body.push(format!("mul.wide.u32 %rd_pstep, %r_cols, {elem_bytes};"));
    }
    for (p, &lreg) in lane_regs.iter().take(parts as usize).enumerate() {
        if p > 0 {
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_pstep;".into());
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
    body: Vec<String>,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    finalize_planned_row_kernel(
        Emitter::BlockQuantize,
        facts,
        planned,
        kernel_name,
        has_smem.then(|| "smem_bq".into()),
        reg_decls,
        body,
    )
}

/// Emits MXFP8 block scale computation from `%r_peak` into `(%r_stored, %f_inv)`.
///
/// When `ceil_pow2_scale == false`, uses the OCP floor exponent (`biased - 8`).
/// When `ceil_pow2_scale == true`, computes `ceil_pow2(amax * fp32(1/448))` without an `amax`
/// floor: `e = 0` for `raw <= 2^-127` (`inverse = 2^127`), `e = 1..=254` (`inverse = 2^(127 - e)`,
/// using subnormal `2^-127` at `e = 254` so `+/-inf` saturates to `+/-448`), and `e = 255` on NaN
/// (`inverse = 0`, keeping NaN and zeroing finite lanes).
fn emit_mxfp8_scale_only(body: &mut Vec<String>, ceil_pow2_scale: bool) {
    if ceil_pow2_scale {
        body.push("setp.le.u32 %p_fin, %r_peak, 0x7f800000;".into());
        body.push("mov.b32 %f_peak, %r_peak;".into());
        // `0f3b124925` = (1.0_f32 / 448.0_f32); `.rn` preserves subnormals in `(2^-127, 2^-126)`.
        body.push("mul.rn.f32 %f_ratio, %f_peak, 0f3b124925;".into());
        body.push("mov.b32 %r_biased, %f_ratio;".into());
        body.push("setp.gt.u32 %p_gt8, %r_biased, 0x00400000;".into());
        body.push("add.u32 %r_tmp, %r_biased, 0x007fffff; and.b32 %r_tmp, %r_tmp, 0x7f800000;".into());
        body.push("shr.u32 %r_stored, %r_tmp, 23; selp.u32 %r_stored, %r_stored, 0, %p_gt8;".into());
        body.push("min.u32 %r_stored, %r_stored, 254;".into());
        body.push("sub.u32 %r_inv_b, 254, %r_stored; shl.b32 %r_inv_b, %r_inv_b, 23;".into());
        body.push("setp.eq.u32 %p_gt8, %r_stored, 254; selp.u32 %r_inv_b, 0x00400000, %r_inv_b, %p_gt8;".into());
        body.push("mov.b32 %f_inv, %r_inv_b;".into());
        body.push("selp.u32 %r_stored, %r_stored, 255, %p_fin;".into());
        body.push("selp.f32 %f_inv, %f_inv, 0f00000000, %p_fin;".into());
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
fn emit_mxfp8_scale_and_mul(body: &mut Vec<String>, val_reg: &str, ceil_pow2_scale: bool) {
    emit_mxfp8_scale_only(body, ceil_pow2_scale);
    let mul = if ceil_pow2_scale { "mul.rn.f32" } else { "mul.f32" };
    body.push(format!("{mul} %f_sc, {val_reg}, %f_inv;"));
}

/// Shared block scale byte store (linear or Blackwell 128×4 tiled) from `%r_stored`.
fn emit_bq_scale_store(
    body: &mut Vec<String>,
    across: &str,
    blk: &str,
    nblks: &str,
    tiled_scales: bool,
) {
    if tiled_scales {
        emit_place(body, "%rd_soff", (across, blk, nblks), ["%r_st0", "%r_st1"], "%rd_st_tmp");
    } else {
        body.push(format!(
            "mul.wide.u32 %rd_soff, {across}, {nblks}; cvt.u64.u32 %rd_tmp, {blk}; add.u64 %rd_soff, %rd_soff, %rd_tmp;"
        ));
    }
    body.push("add.u64 %rd_ptr, %rd_scales, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;".into());
}

/// Unpacks 4 packed `.b32` BF16/F16 words (`{b_pfx}0..3`) into 8 `.f32` registers (`{f_pfx}{base..base+8}`).
fn emit_bq_unpack_v4_to_f32(
    body: &mut Vec<String>,
    dt: ReductionIoDType,
    base: usize,
    b_pfx: &str,
    f_pfx: &str,
) {
    let cvt = if matches!(dt, ReductionIoDType::Bf16) { "cvt.f32.bf16" } else { "cvt.f32.f16" };
    for w in 0..4usize {
        let lo = base + w * 2;
        let hi = lo + 1;
        body.push(format!(
            "mov.b32 {{%h0, %h1}}, {b_pfx}{w}; {cvt} {f_pfx}{lo}, %h0; {cvt} {f_pfx}{hi}, %h1;"
        ));
    }
}

/// Unpacks `parts` packed `.b32` part lanes (`%b_p{p}_{w}`) at element `i` into FP32 `lane_regs`
/// with optional `rounded_to` quantization (shared by vectorized untransposed and `per_row_46_mae`).
/// Unpacks packed `input_parts` vectors, evaluates a `BlockQuantize` prologue at lane `i`,
/// and rounds its output into `dst` (zeroing if the prologue has no output).
fn emit_bq_eval_prologue_lane(
    body: &mut Vec<String>,
    spec: BlockQuantizeSpec,
    prog: &Program,
    site: RowHookSite<'_>,
    lanes: &[&str],
    preloaded: &[(u8, u32)],
    (i, tag, dst): (usize, &str, &str),
) {
    for (p, &lreg) in lanes.iter().enumerate() {
        match spec.io_dtype {
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                let cvt = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                    "cvt.f32.bf16"
                } else {
                    "cvt.f32.f16"
                };
                let w = i / 2;
                body.push(format!("mov.b32 {{%h0, %h1}}, %b_p{p}_{w};"));
                let hreg = if i.is_multiple_of(2) { "%h0" } else { "%h1" };
                body.push(format!("{cvt} {lreg}, {hreg};"));
            }
            ReductionIoDType::F32 => {
                body.push(format!("mov.b32 {lreg}, %b_p{p}_{i};"));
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
        body.push(format!("mov.f32 {dst}, 0f00000000;"));
    }
}

/// Emits the shared NVFP4 E4M3 scale-from-peak sequence using the standard `BlockQuantize` registers.
fn emit_nvfp4_default_scale(body: &mut Vec<String>) {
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
    body: &mut Vec<String>,
    kept_dt: ReductionIoDType,
    f_pfx: &str,
    count: usize,
) {
    match kept_dt {
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            let pack = if matches!(kept_dt, ReductionIoDType::Bf16) {
                "cvt.rn.bf16x2.f32"
            } else {
                "cvt.rn.f16x2.f32"
            };
            if count == 4 {
                for w in 0..2usize {
                    let lo = w * 2;
                    let hi = lo + 1;
                    body.push(format!("{pack} %b_v{w}, {f_pfx}{hi}, {f_pfx}{lo};"));
                }
                body.push("st.global.v2.b32 [%rd_ptr], {%b_v0, %b_v1};".into());
            } else {
                for half in 0..(count / 8) {
                    let base = half * 8;
                    for w in 0..4usize {
                        let lo = base + w * 2;
                        let hi = lo + 1;
                        body.push(format!("{pack} %b_v{w}, {f_pfx}{hi}, {f_pfx}{lo};"));
                    }
                    let off = if half == 0 { String::new() } else { format!(" + {}", half * 16) };
                    body.push(format!(
                        "st.global.v4.b32 [%rd_ptr{off}], {{%b_v0, %b_v1, %b_v2, %b_v3}};"
                    ));
                }
            }
        }
        ReductionIoDType::F32 => {
            for g in 0..(count / 4) {
                let b = g * 4;
                let off = if g == 0 { String::new() } else { format!(" + {}", g * 16) };
                body.push(format!(
                    "st.global.v4.f32 [%rd_ptr{off}], {{{f_pfx}{b}, {f_pfx}{}, {f_pfx}{}, {f_pfx}{}}};",
                    b + 1, b + 2, b + 3
                ));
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

const BLOCK_QUANT_2D_128_SMEM_BYTES: u32 = 128 * 129 * 4 + 32;

fn validate_block_quant_with_options(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32), RowSpecError> {
    let parts = opts.effective_parts(spec);
    let group_blocks = opts.effective_scale_group_blocks();
    let is_mx = matches!(spec.format, BlockQuantFormat::MxFp8);
    if opts.block_2d_128 {
        if !is_mx
            || spec.has_live
            || spec.dynamic_tensor_scale
            || spec.fused_gated_swiglu
            || spec.keep_activation
            || opts.prologue.is_some()
            || parts != 1
            || group_blocks != 1
            || opts.decoded_dtype.is_some()
            || opts.kept_dtype.is_some()
            || opts.has_slices()
            || opts.slice_planes
            || opts.per_row_46_mae
            || opts.ceil_pow2_scale
        {
            return Err(RowSpecError::InvalidBlockQuantConfig);
        }
        // Reuse hardware/config checks while allowing 256 threads for both single and dual 2D tiles.
        let _ = validate_block_quant_spec(
            BlockQuantizeSpec { threads_per_block: 0, ..spec },
            facts,
        )?;
        let threads = if spec.threads_per_block == 0 {
            256
        } else {
            spec.threads_per_block
        };
        if threads != 256 {
            return Err(RowSpecError::InvalidThreadsPerBlock);
        }
        if threads > facts.max_threads_per_block {
            return Err(RowSpecError::ThreadsExceedHardwareLimit);
        }
        if BLOCK_QUANT_2D_128_SMEM_BYTES > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        return Ok((threads, BLOCK_QUANT_2D_128_SMEM_BYTES));
    }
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
        if parts > 1 {
            ScalarParamRule::EqArgDiv { arg: 0, dim: col_dim, div: parts }
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: col_dim }
        },
    ]);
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
        spec.target_sm,
        legalize_dt,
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
    if opts.block_2d_128 {
        plan_block_quantize_2d_128_inner(spec, facts, threads)
    } else if spec.dual_orientation {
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
    if opts.block_2d_128 {
        let planned = plan_block_quantize_2d_128_inner(spec, facts, threads)?;
        return emit_block_quantize_2d_128_ptx(spec, facts, planned);
    }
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

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 warp-native block-scaled quantization".into());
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
    if let Some(prog) = opts.prologue
        && !prog.sides().is_empty()
    {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Formed);
    }
    if opts.decoded_dtype.is_some() {
        body.push("ld.param.u64 %rd_codes0, [p_out]; cvta.to.global.u64 %rd_codes0, %rd_codes0;".into());
    } else {
        body.push("ld.param.u64 %rd_codes0, [p_codes]; cvta.to.global.u64 %rd_codes0, %rd_codes0;".into());
        body.push("ld.param.u64 %rd_scales0, [p_scales]; cvta.to.global.u64 %rd_scales0, %rd_scales0;".into());
        if keep_act {
            body.push("ld.param.u64 %rd_kept0, [p_kept]; cvta.to.global.u64 %rd_kept0, %rd_kept0;".into());
        }
    }
    if spec.batched {
        body.push("ld.param.u32 %r_batch, [p_batch];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if is_fp4 && !spec.dynamic_tensor_scale {
        body.push("ld.param.f32 %f_tscale, [p_tensor_scale];".into());
    }
    if multi_slice {
        // Dekker split of `tensor_scale` (`bits.nvfp4_slices`: `(word >> 12) << 12`) so each
        // decoded 6-bit value multiplies `high` and `tensor - high` exactly without rounding.
        body.push("mov.b32 %r_tmp, %f_tscale; and.b32 %r_tmp, %r_tmp, 0xfffff000; mov.b32 %f_ts_hi, %r_tmp; sub.f32 %f_ts_lo, %f_tscale, %f_ts_hi;".into());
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
        body.push("mov.u32 %r_tmp, %ctaid.x; shl.b32 %r_c0, %r_tmp, 5;".into());
        body.push("setp.ge.u32 %p_oob, %r_c0, %r_cols; @%p_oob bra L_exit;".into());
        body.push("mov.u32 %r_along_len, %r_rows; mov.u32 %r_across_len, %r_cols;".into());
        body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
        body.push("add.u32 %r_c_ld, %r_c0, %r_lane; setp.lt.u32 %p_c_ld, %r_c_ld, %r_cols;".into());
        body.push("add.u32 %r_ntr, %r_rows, 31; shr.u32 %r_ntr, %r_ntr, 5;".into());
        body.push(format!("shr.u32 %r_nblks, %r_rows, {blk_shift};"));
        body.push(format!("and.b32 %r_blane, %r_lane, {blk_mask};"));
        body.push("mov.u32 %r_gy, %nctaid.y;".into());
        body.push("mov.u64 %rd_smem_tmp, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        body.push("mad.lo.u32 %r_soff, %r_warp, 33, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr_r, %r_smem_base, %r_soff;".into());
        body.push("mad.lo.u32 %r_soff, %r_lane, 33, %r_warp; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr_c, %r_smem_base, %r_soff;".into());
        if unrolled_p1 && steps > 1 {
            body.push(format!("mul.wide.u32 %rd_xstep, %r_cols, {};", warps * elem_bytes));
        }
    } else {
        // Coordinates: `across_id` = `%ctaid.x`, `along_idx` = `%ctaid.y * elems_per_cta + %tid.x`.
        body.push("mov.u32 %r_across, %ctaid.x; mov.u32 %r_ctay, %ctaid.y; mov.u32 %r_tid, %tid.x;".into());
        if spec.transpose {
            body.push("setp.ge.u32 %p_oob, %r_across, %r_cols; @%p_oob bra L_exit;".into());
            body.push("mov.u32 %r_along_len, %r_rows; mov.u32 %r_across_len, %r_cols;".into());
        } else {
            body.push("setp.ge.u32 %p_oob, %r_across, %r_rows; @%p_oob bra L_exit;".into());
            body.push("mov.u32 %r_along_len, %r_cols; mov.u32 %r_across_len, %r_rows;".into());
        }
        body.push(format!("shr.u32 %r_nblks, %r_along_len, {blk_shift};"));
        if vec_elems > 1 {
            let code_store_bytes = if is_fp4 { vec_elems / 2 } else { vec_elems };
            let kept_align = if keep_act { (vec_elems * kept_bytes).min(16) } else { 1 };
            body.push(format!("and.b32 %r_tmp, %r_cols, {blk_mask}; setp.eq.u32 %p_vec, %r_tmp, 0;"));
            body.push("cvt.u32.u64 %r_tmp, %rd_x0; and.b32 %r_tmp, %r_tmp, 15; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;".into());
            body.push(format!(
                "cvt.u32.u64 %r_tmp, %rd_codes0; and.b32 %r_tmp, %r_tmp, {}; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;",
                code_store_bytes - 1
            ));
            if keep_act {
                body.push(format!(
                    "cvt.u32.u64 %r_tmp, %rd_kept0; and.b32 %r_tmp, %r_tmp, {}; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_vec, %p_vec, %p_in;",
                    kept_align - 1
                ));
            }
        } else {
            body.push(format!("mad.lo.u32 %r_along, %r_ctay, {elems_per_cta}, %r_tid;"));
            body.push("setp.lt.u32 %p_in, %r_along, %r_along_len;".into());
            body.push(format!("shr.u32 %r_blk, %r_along, {blk_shift};"));
            body.push(format!("and.b32 %r_blane, %r_tid, {blk_mask};"));
        }
        if group_blocks > 1 {
            body.push("shr.u32 %r_warp, %r_tid, 5;".into());
            body.push("mov.u64 %rd_smem_tmp, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        }
    }

    if spec.batched {
        body.push("mov.u32 %r_b, %ctaid.z; mov.u32 %r_gz, %nctaid.z;".into());
        body.push("cvt.u64.u32 %rd_b, %r_b; cvt.u64.u32 %rd_batch, %r_batch; cvt.u64.u32 %rd_gz, %r_gz;".into());
        body.push("mul.wide.u32 %rd_plane_x, %r_rows, %r_cols;".into());
        if parts > 1 {
            body.push(format!("mul.lo.u64 %rd_plane_x, %rd_plane_x, {parts};"));
        }
        body.push(format!("mul.lo.u64 %rd_plane_x, %rd_plane_x, {elem_bytes};"));
        if let Some(dec_dt) = opts.decoded_dtype {
            body.push(format!("mul.wide.u32 %rd_plane_c, %r_rows, %r_cols; mul.lo.u64 %rd_plane_c, %rd_plane_c, {};", dec_dt.element_bytes()));
        } else {
            if is_fp4 {
                body.push("shr.u32 %r_hlen, %r_along_len, 1; mul.wide.u32 %rd_plane_c, %r_across_len, %r_hlen;".into());
                if copies > 1 {
                    body.push(format!("mul.lo.u64 %rd_plane_c, %rd_plane_c, {copies};"));
                }
            } else {
                body.push("mul.wide.u32 %rd_plane_c, %r_across_len, %r_along_len;".into());
            }
            body.push("mul.wide.u32 %rd_plane_s, %r_across_len, %r_nblks;".into());
            if copies > 1 {
                body.push(format!("mul.lo.u64 %rd_plane_s, %rd_plane_s, {copies};"));
            }
            if keep_act {
                body.push(format!("mul.wide.u32 %rd_plane_k, %r_rows, %r_cols; mul.lo.u64 %rd_plane_k, %rd_plane_k, {kept_bytes};"));
            }
        }
        body.push("L_B_LOOP:".into());
        body.push("setp.ge.u64 %p_bdone, %rd_b, %rd_batch; @%p_bdone bra L_exit;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_x; add.u64 %rd_x, %rd_x0, %rd_tmp;".into());
        body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_c; add.u64 %rd_codes, %rd_codes0, %rd_tmp;".into());
        if opts.decoded_dtype.is_none() {
            body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_s; add.u64 %rd_scales, %rd_scales0, %rd_tmp;".into());
            if keep_act {
                body.push("mul.lo.u64 %rd_tmp, %rd_b, %rd_plane_k; add.u64 %rd_kept, %rd_kept0, %rd_tmp;".into());
            }
        }
    } else {
        body.push("mov.u64 %rd_x, %rd_x0; mov.u64 %rd_codes, %rd_codes0;".into());
        if opts.decoded_dtype.is_none() {
            body.push("mov.u64 %rd_scales, %rd_scales0;".into());
            if keep_act {
                body.push("mov.u64 %rd_kept, %rd_kept0;".into());
            }
        }
    }

    let emit_load_and_keep =
        |body: &mut Vec<String>, row_coord: &str, col_coord: &str, lbl_pfx: &str| {
            body.push("mov.f32 %f_val, 0f00000000;".into());
            if let Some(prog) = opts.prologue {
                // Past-`live` rows zero the source inputs before running the prologue (matching Dew
                // `composites/rows.py:831-850`), so `prologue(0)` still produces codes and `kept`.
                body.push(format!("@!%p_in bra L_{lbl_pfx}_after_load;"));
                let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
                for &lreg in lane_regs.iter().take(parts as usize) {
                    body.push(format!("mov.f32 {lreg}, 0f00000000;"));
                }
                if spec.has_live {
                    body.push(format!("setp.lt.u32 %p_live, {row_coord}, %r_live;"));
                    body.push(format!("@!%p_live bra L_{lbl_pfx}_after_pro_load;"));
                }
                emit_load_bq_prologue_lanes(body, "%rd_x", row_coord, col_coord, parts, spec, &lane_regs);
                if spec.has_live {
                    body.push(format!("L_{lbl_pfx}_after_pro_load:"));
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
                    body.push(format!("setp.lt.u32 %p_live, {row_coord}, %r_live;"));
                    body.push(format!("and.pred %p_ld, %p_in, %p_live; @!%p_ld bra L_{lbl_pfx}_after_load;"));
                } else {
                    body.push(format!("@!%p_in bra L_{lbl_pfx}_after_load;"));
                }
                if spec.fused_gated_swiglu {
                    body.push("shl.b32 %r_stride2, %r_cols, 1;".into());
                    body.push(format!("mul.wide.u32 %rd_el, {row_coord}, %r_stride2;"));
                    body.push(format!("cvt.u64.u32 %rd_tmp, {col_coord}; add.u64 %rd_el, %rd_el, %rd_tmp;"));
                    body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
                    emit_scalar_load_to_f32(body, "%f_g", "%rd_ptr", spec.io_dtype);
                    body.push(format!("mul.wide.u32 %rd_tmp, %r_cols, {elem_bytes}; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;"));
                    emit_scalar_load_to_f32(body, "%f_u", "%rd_ptr", spec.io_dtype);
                    if let Some(rt) = spec.rounded_to {
                        emit_round_to_io_f32(body, "%f_g", rt);
                        emit_round_to_io_f32(body, "%f_u", rt);
                    }
                    emit_gate_act_f32(body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
                    emit_round_to_io_f32(body, "%f_act", spec.io_dtype);
                    body.push("mul.f32 %f_val, %f_act, %f_u;".into());
                    emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
                } else {
                    body.push(format!("mul.wide.u32 %rd_el, {row_coord}, %r_cols;"));
                    body.push(format!("cvt.u64.u32 %rd_tmp, {col_coord}; add.u64 %rd_el, %rd_el, %rd_tmp;"));
                    body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
                    emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
                    if let Some(rt) = spec.rounded_to {
                        emit_round_to_io_f32(body, "%f_val", rt);
                    }
                }
            }
            body.push(format!("L_{lbl_pfx}_after_load:"));

            if keep_act {
                body.push(format!("@!%p_in bra L_{lbl_pfx}_after_kept;"));
                body.push(format!("mul.wide.u32 %rd_ke, {row_coord}, %r_cols; cvt.u64.u32 %rd_tmp, {col_coord}; add.u64 %rd_ke, %rd_ke, %rd_tmp;"));
                body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {kept_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_val", kept_dt);
                body.push(format!("L_{lbl_pfx}_after_kept:"));
            }
        };

    let emit_nvfp4_term = |body: &mut Vec<String>, val_reg: &str| {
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
            body.push(format!("mov.b32 %r_abs, {val_reg}; and.b32 %r_abs, %r_abs, 0x7fffffff;"));
            emit_subwarp_max_u32(body, "%r_abs", "%r_peak", true);
            emit_nvfp4_default_scale(body);
            body.push(format!("mul.f32 %f_sc, {val_reg}, %f_inv; selp.f32 %f_sc, %f_sc, 0f00000000, %p_pos;"));
        }
        body.push("mov.b32 %b_shfl_in, %f_sc;".into());
        body.push("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, 1, 31, 0xffffffff;".into());
        body.push("mov.b32 %f_odd, %b_shfl_out;".into());
    };

    let emit_quant_store = |body: &mut Vec<String>,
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
                body.push(format!("shr.u32 %r_hlen, {along_len}, 1;"));
                body.push(format!("shr.u32 %r_hidx, {along}, 1;"));
            } else {
                body.push(format!("shr.u32 %r_hlen, {along_len}, 1; mul.lo.u32 %r_hlen, %r_hlen, {copies};"));
                body.push(format!("mul.lo.u32 %r_nblks_out, %r_nblks, {copies};"));
                body.push("shr.u32 %r_hidx, %r_blane, 1;".into());
            }
            body.push("and.b32 %r_tmp, %r_blane, 1; setp.eq.u32 %p_even, %r_tmp, 0;".into());
            body.push("and.pred %p_even, %p_even, %p_in;".into());
            for term in 0..=max_term {
                emit_nvfp4_term(body, val_reg);
                let mut wrote_any = false;
                for (copy, &slice_term) in slices.iter().enumerate() {
                    if slice_term != term {
                        continue;
                    }
                    if !wrote_any {
                        body.push("cvt.rn.satfinite.e2m1x2.f32 %b8_p, %f_odd, %f_sc;".into());
                        body.push("mov.b32 %b_pair, {%b8_p, %b8_p, %b8_p, %b8_p}; mov.b32 %r_cvt, %b_pair;".into());
                        wrote_any = true;
                    }
                    // Distribute slice scale writes across the 16 lanes of the NVFP4 half-warp
                    // (all 16 lanes hold the same `%r_stored` and uniform `%p_in`), keeping
                    // stores coalesced and preventing 16-byte single-lane runs for any copy count.
                    let scale_lane = copy % 16;
                    body.push(format!("setp.eq.u32 %p_l0, %r_blane, {scale_lane}; and.pred %p_l0, %p_l0, %p_in;"));
                    let (row_reg, col_byte, blk_reg, nblks_reg) = if opts.slice_planes {
                        body.push(format!("mad.lo.u32 %r_st2, {copy}, {across_len}, {across};"));
                        ("%r_st2", "%r_hidx", "%r_blk", "%r_nblks")
                    } else {
                        body.push(format!("mad.lo.u32 %r_st2, %r_blk, {copies}, {copy};"));
                        (across, "%r_tmp", "%r_st2", "%r_nblks_out")
                    };
                    body.push(format!("@!%p_even bra L_{lbl_pfx}_sl_c_{term}_{copy};"));
                    if !opts.slice_planes {
                        body.push("shl.b32 %r_tmp, %r_st2, 3; add.u32 %r_tmp, %r_tmp, %r_hidx;".into());
                    }
                    body.push(format!("mul.wide.u32 %rd_co, {row_reg}, %r_hlen; cvt.u64.u32 %rd_tmp, {col_byte}; add.u64 %rd_co, %rd_co, %rd_tmp;"));
                    body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
                    body.push(format!("L_{lbl_pfx}_sl_c_{term}_{copy}:"));
                    body.push(format!("@!%p_l0 bra L_{lbl_pfx}_sl_s_{term}_{copy};"));
                    if spec.tiled_scales {
                        emit_place(body, "%rd_soff", (row_reg, blk_reg, nblks_reg), ["%r_st0", "%r_st1"], "%rd_st_tmp");
                    } else {
                        body.push(format!("mul.wide.u32 %rd_soff, {row_reg}, {nblks_reg}; cvt.u64.u32 %rd_tmp, {blk_reg}; add.u64 %rd_soff, %rd_soff, %rd_tmp;"));
                    }
                    body.push("add.u64 %rd_ptr, %rd_scales, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;".into());
                    body.push(format!("L_{lbl_pfx}_sl_s_{term}_{copy}:"));
                }
                if term < max_term {
                    body.push("cvt.rn.satfinite.e2m1x2.f32 %b8_p, %f_sc, %f_sc;".into());
                    body.push("cvt.rn.f16x2.e2m1x2 %b_f16x2, %b8_p;".into());
                    body.push("mov.b32 {%h0, %h1}, %b_f16x2; cvt.f32.f16 %f_q, %h0;".into());
                    body.push("mul.f32 %f_q, %f_q, %f_dec;".into());
                    body.push(format!("mul.f32 %f_d0, %f_q, %f_ts_hi; sub.f32 {val_reg}, {val_reg}, %f_d0;"));
                    body.push(format!("mul.f32 %f_d1, %f_q, %f_ts_lo; sub.f32 {val_reg}, {val_reg}, %f_d1;"));
                }
            }
            return;
        }
        if !is_fp4 {
            // Unsigned bit-magnitude max across 32 lanes for MXFP8.
            body.push(format!("mov.b32 %r_abs, {val_reg}; and.b32 %r_abs, %r_abs, 0x7fffffff;"));
            emit_subwarp_max_u32(body, "%r_abs", "%r_peak", false);
        }

        if group_blocks == 4 {
            // Reduce 4 adjacent warps (128 values) in SMEM, then compute DeepGEMM `fp8_block_scale`:
            // `ceil_pow2(max(amax, 1e-4) * (1/448))` replicated across all 4 MXFP8 blocks.
            body.push(format!("setp.eq.u32 %p_l0, %r_blane, 0; @!%p_l0 bra L_{lbl_pfx}_sg_sync;"));
            body.push("shl.b32 %r_st0, %r_warp, 2; add.u32 %r_st0, %r_smem_base, %r_st0;".into());
            body.push("st.shared.u32 [%r_st0], %r_peak;".into());
            body.push(format!("L_{lbl_pfx}_sg_sync: bar.sync 0;"));
            body.push("and.b32 %r_st0, %r_warp, 0xfffffffc; shl.b32 %r_st0, %r_st0, 2; add.u32 %r_st0, %r_smem_base, %r_st0;".into());
            body.push("ld.shared.u32 %r_peak, [%r_st0];".into());
            for off in [4u32, 8, 12] {
                body.push(format!("ld.shared.u32 %r_st1, [%r_st0 + {off}]; max.u32 %r_peak, %r_peak, %r_st1;"));
            }
            // Check finiteness before `max.f32` (PTX `max.f32` returns the non-NaN operand).
            body.push("setp.lt.u32 %p_fin, %r_peak, 0x7f800000;".into());
            body.push("mov.b32 %f_peak, %r_peak;".into());
            // `0f38d1b717` = 1e-4_f32 (`AMAX_FLOOR`), `0f3b124925` = (1.0 / 448.0)_f32 (`1 / E4M3_MAX`).
            body.push("max.f32 %f_peak, %f_peak, 0f38d1b717;".into());
            body.push("mul.f32 %f_ratio, %f_peak, 0f3b124925;".into());
            body.push("mov.b32 %r_biased, %f_ratio;".into());
            body.push("add.u32 %r_tmp, %r_biased, 0x007fffff; and.b32 %r_tmp, %r_tmp, 0xff800000;".into());
            body.push("shr.u32 %r_stored, %r_tmp, 23; min.u32 %r_stored, %r_stored, 254;".into());
            body.push("sub.u32 %r_inv_b, 254, %r_stored; shl.b32 %r_inv_b, %r_inv_b, 23; mov.b32 %f_inv, %r_inv_b;".into());
            body.push("selp.u32 %r_stored, %r_stored, 255, %p_fin;".into());
            body.push("selp.f32 %f_inv, %f_inv, 0f3f800000, %p_fin;".into());
            body.push(format!("mul.f32 %f_sc, {val_reg}, %f_inv;"));
            body.push(format!("@!%p_in bra {skip_lbl};"));
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc;".into());
            body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
            body.push(format!("mul.wide.u32 %rd_co, {across}, {along_len}; cvt.u64.u32 %rd_tmp, {along}; add.u64 %rd_co, %rd_co, %rd_tmp;"));
            body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
        } else if !is_fp4 {
            emit_mxfp8_scale_and_mul(body, val_reg, opts.ceil_pow2_scale);
            body.push(format!("@!%p_in bra {skip_lbl};"));
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc;".into());
            if let Some(dec_dt) = opts.decoded_dtype {
                // Exact `_mxfp8_decoded`: decode E4M3 code to F32, scale by `2^(stored - 127)` without
                // subnormal flush at `stored == 0` (`(code * 0.5) * 2^-126`), preserve NaN code sign,
                // and emit unsigned qNaN when `stored == 255` (`!p_fin`).
                body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0; and.b32 %r_cvt, %r_cvt, 0xff;".into());
                body.push("cvt.rn.f16x2.e4m3x2 %b_f16x2, %h0;".into());
                body.push("mov.b32 {%h0, %h1}, %b_f16x2;".into());
                body.push("cvt.f32.f16 %f_dec, %h0;".into());
                body.push("setp.eq.u32 %p_i0, %r_stored, 0;".into());
                body.push("mul.f32 %f_ratio, %f_dec, 0f3f000000; selp.f32 %f_dec, %f_ratio, %f_dec, %p_i0;".into());
                body.push("max.u32 %r_tmp, %r_stored, 1; shl.b32 %r_tmp, %r_tmp, 23; mov.b32 %f_den, %r_tmp;".into());
                body.push("mul.f32 %f_dec, %f_dec, %f_den;".into());
                // Check E4M3 NaN (`(code & 0x7f) == 0x7f`) and invalid scale (`!p_fin`).
                body.push("and.b32 %r_st0, %r_cvt, 0x7f; setp.eq.u32 %p_i1, %r_st0, 0x7f;".into());
                body.push("setp.eq.u32 %p_inv, %r_cvt, 0xff; and.pred %p_inv, %p_inv, %p_fin;".into());
                body.push("selp.f32 %f_ratio, 0fffc00000, 0f7fc00000, %p_inv;".into());
                body.push("not.pred %p_pos, %p_fin; or.pred %p_i1, %p_i1, %p_pos;".into());
                body.push("selp.f32 %f_dec, %f_ratio, %f_dec, %p_i1;".into());
                body.push(format!("mul.wide.u32 %rd_co, {row_coord}, %r_cols; cvt.u64.u32 %rd_tmp, {col_coord}; add.u64 %rd_co, %rd_co, %rd_tmp;"));
                body.push(format!("mul.lo.u64 %rd_co, %rd_co, {}; add.u64 %rd_ptr, %rd_codes, %rd_co;", dec_dt.element_bytes()));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dec", dec_dt);
            } else {
                body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
                body.push(format!("mul.wide.u32 %rd_co, {across}, {along_len}; cvt.u64.u32 %rd_tmp, {along}; add.u64 %rd_co, %rd_co, %rd_tmp;"));
                body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
            }
        } else {
            emit_nvfp4_term(body, val_reg);
            body.push(format!("@!%p_in bra {skip_lbl};"));
            body.push(format!("and.b32 %r_tmp, %r_blane, 1; setp.eq.u32 %p_even, %r_tmp, 0; @!%p_even bra L_{lbl_pfx}_after_code;"));
            body.push("cvt.rn.satfinite.e2m1x2.f32 %b8_p, %f_odd, %f_sc;".into());
            body.push("mov.b32 %b_pair, {%b8_p, %b8_p, %b8_p, %b8_p}; mov.b32 %r_cvt, %b_pair;".into());
            body.push(format!("shr.u32 %r_hlen, {along_len}, 1; shr.u32 %r_hidx, {along}, 1;"));
            body.push(format!("mul.wide.u32 %rd_co, {across}, %r_hlen; cvt.u64.u32 %rd_tmp, %r_hidx; add.u64 %rd_co, %rd_co, %rd_tmp;"));
            body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
            body.push(format!("L_{lbl_pfx}_after_code:"));
        }

        if opts.decoded_dtype.is_none() {
            // Subwarp lane 0 stores block scale byte (linear or Blackwell 128×4 tiled).
            body.push(format!("setp.eq.u32 %p_l0, %r_blane, 0; @!%p_l0 bra {skip_lbl};"));
            emit_bq_scale_store(body, across, "%r_blk", "%r_nblks", spec.tiled_scales);
        }
    };

    if tiled_tr {
        body.push("mov.u32 %r_tr, %ctaid.y;".into());
        body.push("L_TR_LOOP:".into());
        body.push("setp.ge.u32 %p_trdone, %r_tr, %r_ntr; @%p_trdone bra L_TR_DONE;".into());
        body.push("shl.b32 %r_r0, %r_tr, 5;".into());

        // Phase 1: coalesced row-major loads (+ optional prologue & `kept` store) -> padded SMEM.
        if unrolled_p1 {
            body.push("add.u32 %r_r_base, %r_r0, %r_warp;".into());
            body.push("mul.wide.u32 %rd_el, %r_r_base, %r_cols; cvt.u64.u32 %rd_tmp, %r_c_ld; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_xp, %rd_x, %rd_off;"));
            for s in 0..steps {
                match spec.io_dtype {
                    ReductionIoDType::F32 => body.push(format!("mov.f32 %f_v{s}, 0f00000000;")),
                    ReductionIoDType::Bf16 => body.push(format!("mov.u16 %uh_p{s}, 0;")),
                    ReductionIoDType::F16 => body.push(format!("mov.b16 %h_p{s}, 0;")),
                }
                let pred = if is_fp4 || spec.has_live {
                    if s == 0 {
                        body.push("mov.u32 %r_r, %r_r_base;".into());
                    } else {
                        body.push(format!("add.u32 %r_r, %r_r_base, {};", s * warps));
                    }
                    match (is_fp4, spec.has_live) {
                        (true, true) => {
                            body.push("setp.lt.u32 %p_rin, %r_r, %r_rows; setp.lt.u32 %p_live, %r_r, %r_live; and.pred %p_ld, %p_rin, %p_live; and.pred %p_ld, %p_ld, %p_c_ld;".into());
                        }
                        (true, false) => {
                            body.push("setp.lt.u32 %p_rin, %r_r, %r_rows; and.pred %p_ld, %p_c_ld, %p_rin;".into());
                        }
                        (false, true) => {
                            body.push("setp.lt.u32 %p_live, %r_r, %r_live; and.pred %p_ld, %p_c_ld, %p_live;".into());
                        }
                        (false, false) => unreachable!(),
                    }
                    "%p_ld"
                } else {
                    "%p_c_ld"
                };
                match spec.io_dtype {
                    ReductionIoDType::F32 => body.push(format!("@{pred} ld.global.f32 %f_v{s}, [%rd_xp];")),
                    ReductionIoDType::Bf16 => body.push(format!("@{pred} ld.global.u16 %uh_p{s}, [%rd_xp];")),
                    ReductionIoDType::F16 => body.push(format!("@{pred} ld.global.b16 %h_p{s}, [%rd_xp];")),
                }
                if s + 1 < steps {
                    body.push("add.u64 %rd_xp, %rd_xp, %rd_xstep;".into());
                }
            }
            for s in 0..steps {
                let val_reg = match spec.io_dtype {
                    ReductionIoDType::F32 => format!("%f_v{s}"),
                    ReductionIoDType::Bf16 => {
                        body.push(format!("cvt.u32.u16 %r_cvt, %uh_p{s}; shl.b32 %r_cvt, %r_cvt, 16; mov.b32 %f_val, %r_cvt;"));
                        "%f_val".to_owned()
                    }
                    ReductionIoDType::F16 => {
                        body.push(format!("cvt.f32.f16 %f_val, %h_p{s};"));
                        "%f_val".to_owned()
                    }
                };
                if let Some(rt) = spec.rounded_to {
                    emit_round_to_io_f32(&mut body, &val_reg, rt);
                }
                body.push(format!("st.shared.f32 [%r_saddr_r + {}], {val_reg};", s * warps * 132));
            }
        } else {
            body.push("mov.u32 %r_loc, %r_warp; mov.u32 %r_sa, %r_saddr_r;".into());
            body.push("L_P1_LOOP:".into());
            body.push("setp.ge.u32 %p_p1d, %r_loc, 32; @%p_p1d bra L_P1_DONE;".into());
            body.push("add.u32 %r_r, %r_r0, %r_loc; setp.lt.u32 %p_rin, %r_r, %r_rows; and.pred %p_in, %p_c_ld, %p_rin;".into());
            emit_load_and_keep(&mut body, "%r_r", "%r_c_ld", "p1");
            body.push("st.shared.f32 [%r_sa], %f_val;".into());
            body.push(format!("add.u32 %r_loc, %r_loc, {warps}; add.u32 %r_sa, %r_sa, {}; bra L_P1_LOOP;", warps * 132));
            body.push("L_P1_DONE:".into());
        }

        body.push("bar.sync 0;".into());

        // Phase 2: bank-conflict-free SMEM column reads -> warp/half-warp quantize -> coalesced stores.
        body.push("add.u32 %r_r, %r_r0, %r_lane; setp.lt.u32 %p_rin, %r_r, %r_rows;".into());
        body.push(format!("shr.u32 %r_blk, %r_r, {blk_shift};"));
        if unrolled_p2 {
            for s in 0..steps {
                body.push(format!("ld.shared.f32 %f_v{s}, [%r_saddr_c + {}];", s * warps * 4));
            }
            body.push("add.u32 %r_c_base, %r_c0, %r_warp;".into());
            for s in 0..steps {
                if s == 0 {
                    body.push("mov.u32 %r_c, %r_c_base;".into());
                } else {
                    body.push(format!("add.u32 %r_c, %r_c_base, {};", s * warps));
                }
                body.push("setp.lt.u32 %p_cin, %r_c, %r_cols; and.pred %p_in, %p_cin, %p_rin;".into());
                let step_done = format!("L_p2d_{s}");
                emit_quant_store(
                    &mut body,
                    &format!("%f_v{s}"),
                    ("%r_r", "%r_c"),
                    ("%r_c", "%r_cols", "%r_r", "%r_rows"),
                    &step_done,
                    &format!("p2_{s}"),
                );
                body.push(format!("{step_done}:"));
            }
        } else {
            body.push("mov.u32 %r_loc, %r_warp; mov.u32 %r_sa, %r_saddr_c;".into());
            body.push("L_P2_LOOP:".into());
            body.push("setp.ge.u32 %p_p2d, %r_loc, 32; @%p_p2d bra L_P2_DONE;".into());
            body.push("ld.shared.f32 %f_val, [%r_sa];".into());
            body.push("add.u32 %r_c, %r_c0, %r_loc; setp.lt.u32 %p_cin, %r_c, %r_cols; and.pred %p_in, %p_cin, %p_rin;".into());
            emit_quant_store(
                &mut body,
                "%f_val",
                ("%r_r", "%r_c"),
                ("%r_c", "%r_cols", "%r_r", "%r_rows"),
                "L_p2_step_done",
                "p2",
            );
            if !multi_slice {
                body.push("L_p2_step_done:".into());
            }
            body.push(format!("add.u32 %r_loc, %r_loc, {warps}; add.u32 %r_sa, %r_sa, {}; bra L_P2_LOOP;", warps * 4));
            body.push("L_P2_DONE:".into());
        }

        body.push("bar.sync 0;".into());
        body.push("add.u32 %r_tr, %r_tr, %r_gy; bra L_TR_LOOP;".into());
        body.push("L_TR_DONE:".into());
    } else if vec_elems > 1 {
        let next_lbl = if spec.batched { "L_B_NEXT" } else { "L_exit" };
        let vec_shift = vec_elems.trailing_zeros();
        let lanes_per_blk = block_sz / vec_elems;
        // Unified vectorized untransposed path: 1 thread always owns `vec_elems` (`8` BF16/F16,
        // `4` F32) contiguous elements (`block_sz % vec_elems == 0`, ABI `MultipleOf(block_sz)`),
        // keeping all `shfl.sync` subwarp reductions unconditionally executed on every launch
        // while branching per-access on CTA-uniform `%p_vec` for misaligned pointers.
        body.push(format!(
            "mad.lo.u32 %r_along, %r_ctay, {threads}, %r_tid; shl.b32 %r_along, %r_along, {vec_shift};"
        ));
        body.push("setp.lt.u32 %p_in, %r_along, %r_along_len;".into());
        body.push(format!("shr.u32 %r_blk, %r_along, {blk_shift};"));
        body.push(format!("and.b32 %r_blane, %r_tid, {};", lanes_per_blk - 1));
        for i in 0..vec_elems as usize {
            body.push(format!("mov.f32 %f_v{i}, 0f00000000;"));
        }
        body.push("@!%p_in bra L_vec_after_kept;".into());
        body.push("@%p_vec bra L_vec_ld_fast;".into());
        for i in 0..vec_elems as usize {
            if i == 0 {
                body.push("mov.u32 %r_fcol, %r_along;".into());
            } else {
                body.push(format!("add.u32 %r_fcol, %r_along, {i};"));
            }
            emit_load_and_keep(&mut body, "%r_across", "%r_fcol", &format!("vs{i}"));
            body.push(format!("mov.f32 %f_v{i}, %f_val;"));
        }
        body.push("bra L_vec_after_kept;".into());
        body.push("L_vec_ld_fast:".into());
        if let Some(prog) = opts.prologue {
            let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
            for p in 0..parts as usize {
                for w in 0..4usize {
                    body.push(format!("mov.b32 %b_p{p}_{w}, 0;"));
                }
            }
            if spec.has_live {
                body.push("setp.lt.u32 %p_live, %r_across, %r_live; @!%p_live bra L_vp_ev;".into());
            }
            body.push("mul.wide.u32 %rd_el, %r_across, %r_cols;".into());
            if parts > 1 {
                body.push(format!("mul.lo.u64 %rd_el, %rd_el, {parts};"));
            }
            body.push("cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
            if parts > 1 {
                body.push(format!("mul.wide.u32 %rd_pstep, %r_cols, {elem_bytes};"));
            }
            for p in 0..parts as usize {
                if p > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_pstep;".into());
                }
                body.push(format!(
                    "ld.global.v4.b32 {{%b_p{p}_0, %b_p{p}_1, %b_p{p}_2, %b_p{p}_3}}, [%rd_ptr];"
                ));
            }
            if spec.has_live {
                body.push("L_vp_ev:".into());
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
                    body.push("mov.u32 %r_fcol, %r_along;".into());
                } else {
                    body.push(format!("add.u32 %r_fcol, %r_along, {i};"));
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
                body.push("setp.lt.u32 %p_live, %r_across, %r_live; @!%p_live bra L_vec_after_load;".into());
            }
            if spec.fused_gated_swiglu {
                body.push("shl.b32 %r_stride2, %r_cols, 1;".into());
                body.push("mul.wide.u32 %rd_el, %r_across, %r_stride2; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
                body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
                body.push(format!("mul.wide.u32 %rd_pstep, %r_cols, {elem_bytes};"));
                body.push("ld.global.v4.b32 {%b_p0_0, %b_p0_1, %b_p0_2, %b_p0_3}, [%rd_ptr];".into());
                body.push("add.u64 %rd_ptr, %rd_ptr, %rd_pstep;".into());
                body.push("ld.global.v4.b32 {%b_p1_0, %b_p1_1, %b_p1_2, %b_p1_3}, [%rd_ptr];".into());
                for i in 0..vec_elems as usize {
                    match spec.io_dtype {
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            let cvt = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                                "cvt.f32.bf16"
                            } else {
                                "cvt.f32.f16"
                            };
                            let w = i / 2;
                            let hreg = if i.is_multiple_of(2) { "%h0" } else { "%h1" };
                            body.push(format!("mov.b32 {{%h0, %h1}}, %b_p0_{w}; {cvt} %f_g, {hreg};"));
                            body.push(format!("mov.b32 {{%h0, %h1}}, %b_p1_{w}; {cvt} %f_u, {hreg};"));
                        }
                        ReductionIoDType::F32 => {
                            body.push(format!("mov.b32 %f_g, %b_p0_{i}; mov.b32 %f_u, %b_p1_{i};"));
                        }
                    }
                    if let Some(rt) = spec.rounded_to {
                        emit_round_to_io_f32(&mut body, "%f_g", rt);
                        emit_round_to_io_f32(&mut body, "%f_u", rt);
                    }
                    emit_gate_act_f32(&mut body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
                    emit_round_to_io_f32(&mut body, "%f_act", spec.io_dtype);
                    body.push(format!("mul.f32 %f_v{i}, %f_act, %f_u;"));
                    emit_round_to_io_f32(&mut body, &format!("%f_v{i}"), spec.io_dtype);
                }
            } else {
                body.push("mul.wide.u32 %rd_el, %r_across, %r_cols; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
                body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
                match spec.io_dtype {
                    ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                        body.push("ld.global.v4.b32 {%b_v0, %b_v1, %b_v2, %b_v3}, [%rd_ptr];".into());
                        emit_bq_unpack_v4_to_f32(&mut body, spec.io_dtype, 0, "%b_v", "%f_v");
                    }
                    ReductionIoDType::F32 => {
                        body.push("ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];".into());
                    }
                }
                if let Some(rt) = spec.rounded_to {
                    for i in 0..vec_elems as usize {
                        emit_round_to_io_f32(&mut body, &format!("%f_v{i}"), rt);
                    }
                }
            }
        }
        body.push("L_vec_after_load:".into());

        if keep_act {
            body.push("mul.wide.u32 %rd_ke, %r_across, %r_cols; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_ke, %rd_ke, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {kept_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
            emit_bq_store_kept_vec(&mut body, kept_dt, "%f_v", vec_elems as usize);
        }
        body.push("L_vec_after_kept:".into());

        let emit_st_bytes = |body: &mut Vec<String>, regs: &[&str], count: usize| {
            for idx in 0..count {
                let r = regs[idx / 4];
                let sh = (idx % 4) * 8;
                body.push(format!("mov.b32 %r_tmp, {r};"));
                if sh != 0 {
                    body.push(format!("shr.u32 %r_tmp, %r_tmp, {sh};"));
                }
                if idx == 0 {
                    body.push("st.global.u8 [%rd_ptr], %r_tmp;".into());
                } else {
                    body.push(format!("st.global.u8 [%rd_ptr + {idx}], %r_tmp;"));
                }
            }
        };

        let emit_subwarp_max_lanes = |body: &mut Vec<String>, lanes: u32| {
            for delta in [4u32, 2, 1] {
                if delta < lanes {
                    body.push("mov.b32 %b_shfl_in, %r_peak;".into());
                    body.push(format!(
                        "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
                    ));
                    body.push("mov.b32 %r_shfl_u, %b_shfl_out; max.u32 %r_peak, %r_peak, %r_shfl_u;".into());
                }
            }
        };

        if !is_fp4 {
            body.push("mov.b32 %r_peak, %f_v0; and.b32 %r_peak, %r_peak, 0x7fffffff;".into());
            for i in 1..vec_elems as usize {
                body.push(format!(
                    "mov.b32 %r_abs, %f_v{i}; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 %r_peak, %r_peak, %r_abs;"
                ));
            }
            emit_subwarp_max_lanes(&mut body, lanes_per_blk);
            emit_mxfp8_scale_only(&mut body, opts.ceil_pow2_scale);
            body.push(format!("@!%p_in bra {next_lbl};"));
            let mul_op = if opts.ceil_pow2_scale { "mul.rn.f32" } else { "mul.f32" };
            for w in 0..(vec_elems as usize / 4) {
                let b = w * 4;
                body.push(format!("{mul_op} %f_sc, %f_v{b}, %f_inv; {mul_op} %f_odd, %f_v{}, %f_inv;", b + 1));
                body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_odd, %f_sc;".into());
                body.push(format!("{mul_op} %f_sc, %f_v{}, %f_inv; {mul_op} %f_odd, %f_v{}, %f_inv;", b + 2, b + 3));
                body.push("cvt.rn.satfinite.e4m3x2.f32 %h1, %f_odd, %f_sc;".into());
                body.push(format!("mov.b32 %b_v{w}, {{%h0, %h1}};"));
            }
            body.push("mul.wide.u32 %rd_co, %r_across, %r_along_len; cvt.u64.u32 %rd_tmp, %r_along; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
            body.push("add.u64 %rd_ptr, %rd_codes, %rd_co;".into());
            body.push("@%p_vec bra L_vec_st_fast;".into());
            emit_st_bytes(&mut body, &["%b_v0", "%b_v1"], vec_elems as usize);
            body.push("bra L_vec_st_done; L_vec_st_fast:".into());
            if vec_elems == 8 {
                body.push("st.global.v2.b32 [%rd_ptr], {%b_v0, %b_v1};".into());
            } else {
                body.push("st.global.b32 [%rd_ptr], %b_v0;".into());
            }
            body.push("L_vec_st_done:".into());
        } else {
            if spec.accurate {
                body.push("mov.u32 %r_peak, 0;".into());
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
                    body.push("max.u32 %r_peak, %r_peak, %r_biased;".into());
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
                body.push(format!("@!%p_in bra {next_lbl};"));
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
                    body.push(format!("cvt.rn.satfinite.e2m1x2.f32 %b8_v{p}, %f_odd, %f_sc;"));
                }
            } else {
                body.push("mov.b32 %r_peak, %f_v0; and.b32 %r_peak, %r_peak, 0x7fffffff;".into());
                for i in 1..vec_elems as usize {
                    body.push(format!(
                        "mov.b32 %r_abs, %f_v{i}; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 %r_peak, %r_peak, %r_abs;"
                    ));
                }
                emit_subwarp_max_lanes(&mut body, lanes_per_blk);
                emit_nvfp4_default_scale(&mut body);
                body.push(format!("@!%p_in bra {next_lbl};"));
                for p in 0..(vec_elems as usize / 2) {
                    body.push(format!(
                        "mul.f32 %f_sc, %f_v{}, %f_inv; selp.f32 %f_sc, %f_sc, 0f00000000, %p_pos;",
                        p * 2
                    ));
                    body.push(format!(
                        "mul.f32 %f_odd, %f_v{}, %f_inv; selp.f32 %f_odd, %f_odd, 0f00000000, %p_pos;",
                        p * 2 + 1
                    ));
                    body.push(format!("cvt.rn.satfinite.e2m1x2.f32 %b8_v{p}, %f_odd, %f_sc;"));
                }
            }
            body.push("shr.u32 %r_hlen, %r_along_len, 1; shr.u32 %r_hidx, %r_along, 1;".into());
            body.push("mul.wide.u32 %rd_co, %r_across, %r_hlen; cvt.u64.u32 %rd_tmp, %r_hidx; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
            body.push("add.u64 %rd_ptr, %rd_codes, %rd_co;".into());
            if vec_elems == 8 {
                body.push("mov.b32 %b_pair, {%b8_v0, %b8_v1, %b8_v2, %b8_v3};".into());
            } else {
                body.push("mov.b32 %b_pair, {%b8_v0, %b8_v1, %b8_v0, %b8_v1};".into());
            }
            body.push("@%p_vec bra L_vec_st_fast;".into());
            emit_st_bytes(&mut body, &["%b_pair"], (vec_elems / 2) as usize);
            body.push("bra L_vec_st_done; L_vec_st_fast:".into());
            if vec_elems == 8 {
                body.push("st.global.b32 [%rd_ptr], %b_pair;".into());
            } else {
                body.push("mov.b32 {%h0, %h1}, %b_pair; mov.b16 %uh0, %h0; st.global.u16 [%rd_ptr], %uh0;".into());
            }
            body.push("L_vec_st_done:".into());
        }
        body.push(format!("setp.eq.u32 %p_l0, %r_blane, 0; @!%p_l0 bra {next_lbl};"));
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
        body.push("L_B_NEXT:".into());
        if group_blocks > 1 {
            body.push("bar.sync 0;".into());
        }
        body.push("add.u64 %rd_b, %rd_b, %rd_gz; bra L_B_LOOP;".into());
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

    let mut body = Vec::with_capacity(384);
    emit_bq_entry_x_and_live(&mut body, "// Stage 4 per-row 4/6 MAE NVFP4 block quantization", spec);
    if let Some(prog) = opts.prologue
        && !prog.sides().is_empty()
    {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Formed);
    }
    body.push("ld.param.u64 %rd_codes, [p_codes]; cvta.to.global.u64 %rd_codes, %rd_codes;".into());
    body.push("ld.param.u64 %rd_scales, [p_scales]; cvta.to.global.u64 %rd_scales, %rd_scales;".into());
    body.push("ld.param.u64 %rd_rscales, [p_row_scales]; cvta.to.global.u64 %rd_rscales, %rd_rscales;".into());
    if keep_act {
        body.push("ld.param.u64 %rd_kept, [p_kept]; cvta.to.global.u64 %rd_kept, %rd_kept;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols]; cvt.u64.u32 %rd_cols, %r_cols;".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; cvt.u64.u32 %rd_tid, %r_tid;".into());
    body.push("and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("and.b32 %r_blane, %r_tid, 15; shr.u32 %r_nblks, %r_cols, 4; shr.u32 %r_hlen, %r_cols, 1;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    if cache_cols > 0 {
        body.push(format!("setp.le.u32 %p_cached, %r_cols, {cache_cols};"));
        body.push(format!("add.u32 %r_cache_base, %r_smem_base, {warp_smem};"));
    }

    // Fast register-resident path: 1 thread owns one entire 16-element NVFP4 block (`ld.global.v4`,
    // zero SMEM cache, zero Pass-2 shuffles, 16× fewer `div.rn.f32`, coalesced `st.global.v2.u32`).
    let fast_max_cols = threads.saturating_mul(16);
    body.push(format!("setp.le.u32 %p_fast, %r_cols, {fast_max_cols};"));
    body.push("and.b32 %r_tmp, %r_cols, 15; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_fast, %p_fast, %p_in;".into());
    body.push("mov.u64 %rd_tmp, %rd_x0;".into());
    if keep_act {
        body.push("or.b64 %rd_tmp, %rd_tmp, %rd_kept;".into());
    }
    body.push("cvt.u32.u64 %r_tmp, %rd_tmp; and.b32 %r_tmp, %r_tmp, 15; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_fast, %p_fast, %p_in;".into());
    body.push("cvt.u32.u64 %r_tmp, %rd_codes; and.b32 %r_tmp, %r_tmp, 7; setp.eq.u32 %p_in, %r_tmp, 0; and.pred %p_fast, %p_fast, %p_in;".into());
    body.push("@%p_fast bra L_FAST;".into());

    let inv_1536_bits = (1.0_f32 / 1536.0_f32).to_bits();
    let inv_6_bits = (1.0_f32 / 6.0_f32).to_bits();
    let emit_row_reduce_and_outer = |body: &mut Vec<String>, tag: &str| {
        emit_subwarp_max_u32(body, "%r_rmax", "%r_rmax", false);
        if warps > 1 {
            body.push(format!("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_{tag}_WST;"));
            body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
            body.push("st.shared.u32 [%r_saddr], %r_rmax;".into());
            body.push(format!("L_{tag}_WST: bar.sync 0;"));
            body.push(format!("setp.eq.u32 %p_inw, %r_warp, 0; @!%p_inw bra L_{tag}_WLD;"));
            body.push(format!("setp.lt.u32 %p_ld, %r_lane, {warps}; mov.u32 %r_rmax, 0;"));
            body.push(format!("@!%p_ld bra L_{tag}_WRD;"));
            body.push("shl.b32 %r_soff, %r_lane, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
            body.push("ld.shared.u32 %r_rmax, [%r_saddr];".into());
            body.push(format!("L_{tag}_WRD:"));
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < warps.next_power_of_two() {
                    body.push("mov.b32 %b_shfl_in, %r_rmax;".into());
                    body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                    body.push("mov.b32 %r_shfl_u, %b_shfl_out; max.u32 %r_rmax, %r_rmax, %r_shfl_u;".into());
                }
            }
            body.push("@%p_lane0 st.shared.u32 [%r_smem_base], %r_rmax;".into());
            body.push(format!("L_{tag}_WLD: bar.sync 0;"));
            body.push("ld.shared.u32 %r_rmax, [%r_smem_base];".into());
        }
        body.push("mov.b32 %f_rmax, %r_rmax;".into());
        body.push(format!("mul.rn.f32 %f_outer, %f_rmax, 0f{inv_1536_bits:08x};"));
        body.push(format!("setp.eq.u32 %p_l0, %r_tid, 0; @!%p_l0 bra L_{tag}_RS_DONE;"));
        body.push("mul.wide.u32 %rd_off, %r_row, 4; add.u64 %rd_ptr, %rd_rscales, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_outer;".into());
        body.push(format!("L_{tag}_RS_DONE:"));
    };
    let emit_row_enc_dec = |body: &mut Vec<String>| {
        body.push("setp.gt.f32 %p_rpos, %f_rmax, 0f00000000;".into());
        body.push("selp.f32 %f_den, %f_rmax, 0f3f800000, %p_rpos;".into());
        body.push("div.rn.f32 %f_enc, 0f44c00000, %f_den; min.f32 %f_enc, %f_enc, 0f7f7fffff;".into());
        body.push("selp.f32 %f_enc, %f_enc, 0f00000000, %p_rpos;".into());
        body.push("selp.f32 %f_den, %f_enc, 0f3f800000, %p_rpos;".into());
        body.push("div.rn.f32 %f_dec, 0f3f800000, %f_den; selp.f32 %f_dec, %f_dec, 0f3f800000, %p_rpos;".into());
        body.push(format!("mul.rn.f32 %f_enc6, %f_enc, 0f{inv_6_bits:08x};"));
        body.push("mul.rn.f32 %f_enc4, %f_enc, 0f3e800000;".into());
    };
    let emit_cand_scale = |body: &mut Vec<String>, enc_reg: &str, s_reg: &str| {
        body.push(format!("mul.rn.f32 %f_cand, %f_bmax, {enc_reg};"));
        body.push("setp.gt.f32 %p_pos, %f_cand, 0f43e00000; selp.f32 %f_cand, 0f43e00000, %f_cand, %p_pos;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_cand, %f_cand;".into());
        body.push(format!("mov.b16 %uh0, %h0; cvt.u32.u16 {s_reg}, %uh0; and.b32 {s_reg}, {s_reg}, 0xff;"));
        body.push("cvt.rn.f16x2.e4m3x2 %b_f16x2, %h0; mov.b32 {%h0, %h1}, %b_f16x2; cvt.f32.f16 %f_cand, %h0;".into());
        body.push("mul.rn.f32 %f_den, %f_cand, %f_dec;".into());
        body.push("setp.gt.f32 %p_pos, %f_den, 0f00000000;".into());
        body.push("selp.f32 %f_den, %f_den, 0f3f800000, %p_pos;".into());
        body.push("div.rn.f32 %f_inv, 0f3f800000, %f_den; min.f32 %f_inv, %f_inv, 0f7f7fffff;".into());
        body.push("selp.f32 %f_inv, %f_inv, 0f00000000, %p_pos;".into());
    };
    let emit_scale_store = |body: &mut Vec<String>| {
        emit_bq_scale_store(body, "%r_row", "%r_blk", "%r_nblks", spec.tiled_scales);
    };

    let emit_load_elem = |body: &mut Vec<String>, tag: &str| {
        body.push("mov.f32 %f_val, 0f00000000;".into());
        if let Some(prog) = opts.prologue {
            let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
            for &lreg in lane_regs.iter().take(parts as usize) {
                body.push(format!("mov.f32 {lreg}, 0f00000000;"));
            }
            if spec.has_live {
                body.push("setp.lt.u32 %p_live, %r_row, %r_live;".into());
                body.push(format!("@!%p_live bra L_pro_ld_{tag};"));
            }
            emit_load_bq_prologue_lanes(body, "%rd_x0", "%r_row", "%r_col", parts, spec, &lane_regs);
            if spec.has_live {
                body.push(format!("L_pro_ld_{tag}:"));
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
                body.push("setp.lt.u32 %p_live, %r_row, %r_live;".into());
                body.push(format!("@!%p_live bra L_ld_end_{tag};"));
            }
            body.push("mul.wide.u32 %rd_el, %r_row, %r_cols;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_col; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x0, %rd_off;"));
            emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
            if let Some(rt) = spec.rounded_to {
                emit_round_to_io_f32(body, "%f_val", rt);
            }
            if spec.has_live {
                body.push(format!("L_ld_end_{tag}:"));
            }
        }
    };

    // Pass 1: single-pass row amax via unsigned bit-max (propagates NaN identically to Pass 2
    // `emit_subwarp_max_u32` and host `max(|x|)`), plus optional SMEM cache and kept write.
    body.push("mov.u32 %r_rmax, 0; mov.u64 %rd_col, %rd_tid;".into());
    body.push("L_P1:".into());
    body.push("setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra L_P1_DONE;".into());
    body.push("cvt.u32.u64 %r_col, %rd_col;".into());
    emit_load_elem(&mut body, "p1");
    if keep_act {
        body.push("mul.wide.u32 %rd_ke, %r_row, %r_cols; add.u64 %rd_ke, %rd_ke, %rd_col;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {kept_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", kept_dt);
    }
    if cache_cols > 0 {
        body.push("@!%p_cached bra L_P1_NC;".into());
        body.push("shl.b32 %r_tmp, %r_col, 2; add.u32 %r_tmp, %r_cache_base, %r_tmp;".into());
        body.push("st.shared.f32 [%r_tmp], %f_val;".into());
        body.push("L_P1_NC:".into());
    }
    body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 %r_rmax, %r_rmax, %r_abs;".into());
    body.push(format!("add.u64 %rd_col, %rd_col, {threads}; bra L_P1;"));
    body.push("L_P1_DONE:".into());

    emit_row_reduce_and_outer(&mut body, "PR46");
    emit_row_enc_dec(&mut body);

    // Pass 2: subwarp-16 dual-candidate (6 vs 4) minimum-MAE quantization and coalesced stores.
    body.push("mov.u64 %rd_base, 0;".into());
    body.push("L_P2:".into());
    body.push("setp.ge.u64 %p_done, %rd_base, %rd_cols; @%p_done bra L_exit;".into());
    body.push("add.u64 %rd_col, %rd_base, %rd_tid;".into());
    body.push("setp.lt.u64 %p_in, %rd_col, %rd_cols;".into());
    body.push("cvt.u32.u64 %r_col, %rd_col;".into());
    body.push("mov.f32 %f_val, 0f00000000;".into());
    if cache_cols > 0 {
        body.push("and.pred %p_ld, %p_in, %p_cached; @!%p_ld bra L_P2_GLOB;".into());
        body.push("shl.b32 %r_tmp, %r_col, 2; add.u32 %r_tmp, %r_cache_base, %r_tmp;".into());
        body.push("ld.shared.f32 %f_val, [%r_tmp]; bra L_P2_VAL;".into());
        body.push("L_P2_GLOB:".into());
        body.push("@!%p_in bra L_P2_VAL;".into());
        emit_load_elem(&mut body, "p2");
        body.push("L_P2_VAL:".into());
    } else {
        body.push("@!%p_in bra L_P2_VAL;".into());
        emit_load_elem(&mut body, "p2");
        body.push("L_P2_VAL:".into());
    }

    body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff;".into());
    emit_subwarp_max_u32(&mut body, "%r_abs", "%r_peak", true);
    body.push("mov.b32 %f_bmax, %r_peak;".into());

    let emit_cand = |body: &mut Vec<String>, enc_reg: &str, s_reg: &str, p_reg: &str, err_reg: &str| {
        emit_cand_scale(body, enc_reg, s_reg);
        body.push("mul.rn.f32 %f_sc, %f_val, %f_inv; selp.f32 %f_sc, %f_sc, 0f00000000, %p_pos;".into());
        body.push("mov.b32 %b_shfl_in, %f_sc;".into());
        body.push("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, 1, 31, 0xffffffff;".into());
        body.push("mov.b32 %f_odd, %b_shfl_out;".into());
        body.push(format!("cvt.rn.satfinite.e2m1x2.f32 {p_reg}, %f_odd, %f_sc;"));
        body.push(format!("cvt.rn.f16x2.e2m1x2 %b_f16x2, {p_reg};"));
        body.push("mov.b32 {%h0, %h1}, %b_f16x2; cvt.f32.f16 %f_q, %h0;".into());
        body.push("mul.rn.f32 %f_q, %f_q, %f_cand; mul.rn.f32 %f_q, %f_q, %f_outer;".into());
        body.push(format!("sub.f32 {err_reg}, %f_q, %f_val; abs.f32 {err_reg}, {err_reg};"));
    };
    emit_cand(&mut body, "%f_enc6", "%r_s6", "%b8_p6", "%f_err6");
    emit_cand(&mut body, "%f_enc4", "%r_s4", "%b8_p4", "%f_err4");

    // Pairwise 16-lane MAE sum tree (`delta = 1, 2, 4, 8`).
    for delta in [1u32, 2, 4, 8] {
        body.push("mov.b32 %b_shfl_in, %f_err6;".into());
        body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
        body.push("mov.b32 %f_shfl, %b_shfl_out; add.f32 %f_err6, %f_err6, %f_shfl;".into());
        body.push("mov.b32 %b_shfl_in, %f_err4;".into());
        body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
        body.push("mov.b32 %f_shfl, %b_shfl_out; add.f32 %f_err4, %f_err4, %f_shfl;".into());
    }
    body.push("setp.lt.f32 %p_c4, %f_err4, %f_err6;".into());
    body.push("mov.b32 %b_pair, {%b8_p6, %b8_p6, %b8_p6, %b8_p6}; mov.b32 %r_p6, %b_pair;".into());
    body.push("mov.b32 %b_pair, {%b8_p4, %b8_p4, %b8_p4, %b8_p4}; mov.b32 %r_p4, %b_pair;".into());
    body.push("selp.u32 %r_cvt, %r_p4, %r_p6, %p_c4;".into());
    body.push("selp.u32 %r_stored, %r_s4, %r_s6, %p_c4;".into());

    body.push("and.b32 %r_tmp, %r_blane, 1; setp.eq.u32 %p_even, %r_tmp, 0; and.pred %p_even, %p_even, %p_in;".into());
    body.push("@!%p_even bra L_P2_SC;".into());
    body.push("shr.u32 %r_hidx, %r_col, 1;".into());
    body.push("mul.wide.u32 %rd_co, %r_row, %r_hlen; cvt.u64.u32 %rd_tmp, %r_hidx; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
    body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.u8 [%rd_ptr], %r_cvt;".into());
    body.push("L_P2_SC:".into());

    body.push("setp.eq.u32 %p_l0, %r_blane, 0; and.pred %p_l0, %p_l0, %p_in;".into());
    body.push("@!%p_l0 bra L_P2_NEXT;".into());
    body.push("shr.u32 %r_blk, %r_col, 4;".into());
    emit_scale_store(&mut body);
    body.push("L_P2_NEXT:".into());
    body.push(format!("add.u64 %rd_base, %rd_base, {threads}; bra L_P2;"));

    // Fast register-resident path: 1 thread per 16-element NVFP4 block (`cols <= threads * 16`).
    body.push("L_FAST:".into());
    body.push("setp.lt.u32 %p_in, %r_tid, %r_nblks;".into());
    body.push("mov.u32 %r_rmax, 0; mov.u32 %r_bmax, 0; shl.b32 %r_col, %r_tid, 4;".into());
    body.push("@!%p_in bra L_FAST_RM;".into());

    if let Some(prog) = opts.prologue {
        let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
        if spec.has_live {
            body.push("setp.lt.u32 %p_live, %r_row, %r_live;".into());
        }
        body.push("mul.wide.u32 %rd_el, %r_row, %r_cols;".into());
        if parts > 1 {
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {parts};"));
        }
        body.push("cvt.u64.u32 %rd_tmp, %r_col; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_el, %rd_x0, %rd_off;"));
        if parts > 1 {
            body.push(format!("mul.wide.u32 %rd_pstep, %r_cols, {elem_bytes};"));
        }
        let pro_vec_sides = col_vector_sides(prog, 8);
        let pro_site = RowHookSite::standard(RowHookRole::Formed, "%r_fcol", spec.accurate);
        for half in 0..2usize {
            let base = half * 8;
            let half_off = half * 8 * (elem_bytes as usize);
            let words_per_part = if matches!(spec.io_dtype, ReductionIoDType::F32) { 8usize } else { 4usize };
            for p in 0..parts as usize {
                for w in 0..words_per_part {
                    body.push(format!("mov.b32 %b_p{p}_{w}, 0;"));
                }
            }
            if spec.has_live {
                body.push(format!("@!%p_live bra L_FP_EV_{half};"));
            }
            if half_off == 0 {
                body.push("mov.u64 %rd_ptr, %rd_el;".into());
            } else {
                body.push(format!("add.u64 %rd_ptr, %rd_el, {half_off};"));
            }
            for p in 0..parts as usize {
                if p > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_pstep;".into());
                }
                let bp = format!("%b_p{p}_");
                body.push(format!("ld.global.v4.b32 {{{bp}0, {bp}1, {bp}2, {bp}3}}, [%rd_ptr];"));
                if matches!(spec.io_dtype, ReductionIoDType::F32) {
                    body.push(format!("ld.global.v4.b32 {{{bp}4, {bp}5, {bp}6, {bp}7}}, [%rd_ptr + 16];"));
                }
            }
            if spec.has_live {
                body.push(format!("L_FP_EV_{half}:"));
            }
            for i in 0..8usize {
                let idx = base + i;
                if idx == 0 {
                    body.push("mov.u32 %r_fcol, %r_col;".into());
                } else {
                    body.push(format!("add.u32 %r_fcol, %r_col, {idx};"));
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
            body.push(format!("mov.f32 %f_q{i}, 0f00000000;"));
        }
        if spec.has_live {
            body.push("setp.lt.u32 %p_live, %r_row, %r_live; @!%p_live bra L_FAST_LD_END;".into());
        }
        body.push("mul.wide.u32 %rd_el, %r_row, %r_cols; cvt.u64.u32 %rd_tmp, %r_col; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x0, %rd_off;"));
        match spec.io_dtype {
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                body.push("ld.global.v4.b32 {%b_v0, %b_v1, %b_v2, %b_v3}, [%rd_ptr];".into());
                emit_bq_unpack_v4_to_f32(&mut body, spec.io_dtype, 0, "%b_v", "%f_q");
                body.push("ld.global.v4.b32 {%b_v0, %b_v1, %b_v2, %b_v3}, [%rd_ptr + 16];".into());
                emit_bq_unpack_v4_to_f32(&mut body, spec.io_dtype, 8, "%b_v", "%f_q");
            }
            ReductionIoDType::F32 => {
                for g in 0..4usize {
                    let b = g * 4;
                    let off = if g == 0 { String::new() } else { format!(" + {}", g * 16) };
                    body.push(format!(
                        "ld.global.v4.f32 {{%f_q{b}, %f_q{}, %f_q{}, %f_q{}}}, [%rd_ptr{off}];",
                        b + 1, b + 2, b + 3
                    ));
                }
            }
        }
        if let Some(rt) = spec.rounded_to {
            for i in 0..16usize {
                emit_round_to_io_f32(&mut body, &format!("%f_q{i}"), rt);
            }
        }
        if spec.has_live {
            body.push("L_FAST_LD_END:".into());
        }
    }

    if keep_act {
        body.push("mul.wide.u32 %rd_ke, %r_row, %r_cols; cvt.u64.u32 %rd_tmp, %r_col; add.u64 %rd_ke, %rd_ke, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_ke, {kept_bytes}; add.u64 %rd_ptr, %rd_kept, %rd_off;"));
        emit_bq_store_kept_vec(&mut body, kept_dt, "%f_q", 16);
    }

    // In-register 16-element block amax (0 shuffles).
    for i in 0..16usize {
        body.push(format!(
            "mov.b32 %r_abs, %f_q{i}; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 %r_bmax, %r_bmax, %r_abs;"
        ));
    }
    body.push("mov.u32 %r_rmax, %r_bmax;".into());
    body.push("L_FAST_RM:".into());
    emit_row_reduce_and_outer(&mut body, "FPR");
    body.push("@!%p_in bra L_exit;".into());
    emit_row_enc_dec(&mut body);
    body.push("mov.b32 %f_bmax, %r_bmax;".into());

    // In-register dual-candidate (6 vs 4) MAE quantization: exact binary-tree reduction matching
    // `shfl.sync.bfly (1, 2, 4, 8)` bit-for-bit with zero shuffles and 1 `div.rn.f32` per 16 elems.
    let emit_fast_cand = |body: &mut Vec<String>,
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
            body.push(format!("mul.rn.f32 %f_sc, %f_q{lo}, %f_inv; selp.f32 %f_sc, %f_sc, 0f00000000, %p_pos;"));
            body.push(format!("mul.rn.f32 %f_odd, %f_q{hi}, %f_inv; selp.f32 %f_odd, %f_odd, 0f00000000, %p_pos;"));
            body.push(format!("cvt.rn.satfinite.e2m1x2.f32 {b8}, %f_odd, %f_sc;"));
            body.push(format!("cvt.rn.f16x2.e2m1x2 %b_f16x2, {b8};"));
            body.push("mov.b32 {%h0, %h1}, %b_f16x2; cvt.f32.f16 %f_q, %h0; cvt.f32.f16 %f_qe, %h1;".into());
            body.push(format!("mul.rn.f32 %f_q, %f_q, %f_cand; mul.rn.f32 %f_q, %f_q, %f_outer; sub.f32 %f_q, %f_q, %f_q{lo}; abs.f32 %f_q, %f_q;"));
            body.push(format!("mul.rn.f32 %f_qe, %f_qe, %f_cand; mul.rn.f32 %f_qe, %f_qe, %f_outer; sub.f32 %f_qe, %f_qe, %f_q{hi}; abs.f32 %f_qe, %f_qe;"));
            body.push(format!("add.f32 %f_pe{pair}, %f_q, %f_qe;"));
            if pair == 3 {
                body.push(format!("mov.b32 %b_pair, {{%b8_f0, %b8_f1, %b8_f2, %b8_f3}}; mov.b32 {p0_reg}, %b_pair;"));
            } else if pair == 7 {
                body.push(format!("mov.b32 %b_pair, {{%b8_f0, %b8_f1, %b8_f2, %b8_f3}}; mov.b32 {p1_reg}, %b_pair;"));
            }
        }
        body.push("add.f32 %f_pe0, %f_pe0, %f_pe1; add.f32 %f_pe2, %f_pe2, %f_pe3; add.f32 %f_pe4, %f_pe4, %f_pe5; add.f32 %f_pe6, %f_pe6, %f_pe7;".into());
        body.push("add.f32 %f_pe0, %f_pe0, %f_pe2; add.f32 %f_pe4, %f_pe4, %f_pe6;".into());
        body.push(format!("add.f32 {err_reg}, %f_pe0, %f_pe4;"));
    };
    emit_fast_cand(&mut body, "%f_enc6", "%r_s6", "%r_p6", "%r_p6_hi", "%f_err6");
    emit_fast_cand(&mut body, "%f_enc4", "%r_s4", "%r_p4", "%r_p4_hi", "%f_err4");

    body.push("setp.lt.f32 %p_c4, %f_err4, %f_err6;".into());
    body.push("selp.u32 %r_cvt, %r_p4, %r_p6, %p_c4; selp.u32 %r_cvt_hi, %r_p4_hi, %r_p6_hi, %p_c4;".into());
    body.push("selp.u32 %r_stored, %r_s4, %r_s6, %p_c4;".into());
    body.push("shl.b32 %r_hidx, %r_tid, 3;".into());
    body.push("mul.wide.u32 %rd_co, %r_row, %r_hlen; cvt.u64.u32 %rd_tmp, %r_hidx; add.u64 %rd_co, %rd_co, %rd_tmp;".into());
    body.push("add.u64 %rd_ptr, %rd_codes, %rd_co; st.global.v2.u32 [%rd_ptr], {%r_cvt, %r_cvt_hi};".into());
    body.push("mov.u32 %r_blk, %r_tid;".into());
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

    let mut body = Vec::with_capacity(384);
    emit_bq_entry_x_and_live(
        &mut body,
        "// Stage 4 single-read dual-orientation [32x32] MXFP8 quantization (padded SMEM, 0 bank conflicts)",
        spec,
    );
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
    // Hoist loop-invariant row/column strides and padded SMEM bases once outside `L_B_LOOP`/`L_TC_LOOP`.
    body.push("add.u32 %r_r_base, %r_r0, %r_w8;".into());
    body.push("cvt.u64.u32 %rd_cols64, %r_cols; cvt.u64.u32 %rd_rows64, %r_rows;".into());
    body.push(format!("mul.wide.u32 %rd_col_bytes, %r_cols, {elem_bytes};"));
    if !spec.tiled_scales {
        body.push("cvt.u64.u32 %rd_ntc64, %r_ntc;".into());
    }
    if !spec.tiled_scales_col {
        body.push("cvt.u64.u32 %rd_ntr64, %r_ntr;".into());
    }
    body.push("mad.lo.u32 %r_soff, %r_w8, 33, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr_r, %r_smem_base, %r_soff;".into());
    body.push("mad.lo.u32 %r_soff, %r_lane, 33, %r_w8; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr_c, %r_smem_base, %r_soff;".into());

    if spec.batched {
        body.push("mov.u32 %r_b, %ctaid.z; mov.u32 %r_gz, %nctaid.z;".into());
        body.push("cvt.u64.u32 %rd_b, %r_b; cvt.u64.u32 %rd_batch, %r_batch; cvt.u64.u32 %rd_gz, %r_gz;".into());
        body.push("mul.wide.u32 %rd_plane_c, %r_rows, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_plane_x, %rd_plane_c, {elem_bytes};"));
        body.push("shr.u64 %rd_plane_s, %rd_plane_c, 5;".into());
        body.push("L_B_LOOP:".into());
        body.push("setp.ge.u64 %p_bdone, %rd_b, %rd_batch; @%p_bdone bra L_exit;".into());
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
        |body: &mut Vec<String>, val_reg: &str, dst: &DualMxfp8Store<'_>, skip_lbl: &str, advance: bool| {
            body.push(format!("mov.b32 %r_abs, {val_reg}; and.b32 %r_abs, %r_abs, 0x7fffffff;"));
            emit_subwarp_max_u32(body, "%r_abs", "%r_peak", false);
            emit_mxfp8_scale_and_mul(body, val_reg, ceil_pow2_scale);
            body.push(
                "cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc; mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;"
                    .into(),
            );
            body.push(format!("st.global.u8 [{}], %r_cvt;", dst.codes_ptr));
            if advance {
                body.push(format!("add.u64 {}, {}, {};", dst.codes_ptr, dst.codes_ptr, dst.codes_stride));
            }
            body.push(format!("@!%p_l0 bra {skip_lbl};"));
            if dst.tiled {
                emit_place(
                    body,
                    "%rd_soff",
                    (dst.across, dst.blk, dst.nblks),
                    ["%r_st0", "%r_st1"],
                    "%rd_st_tmp",
                );
                body.push(format!(
                    "add.u64 %rd_ptr, {}, %rd_soff; st.global.u8 [%rd_ptr], %r_stored;",
                    dst.scales_base
                ));
            } else {
                body.push(format!("st.global.u8 [{}], %r_stored;", dst.scales_ptr));
                if advance {
                    body.push(format!("add.u64 {}, {}, {};", dst.scales_ptr, dst.scales_ptr, dst.scales_stride));
                }
            }
            body.push(format!("{skip_lbl}:"));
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
    body.push("mul.wide.u32 %rd_el, %r_r_base, %r_cols; cvt.u64.u32 %rd_tmp, %r_c; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_xp, %rd_x, %rd_off;"));
    for i in 0..8u32 {
        if spec.has_live {
            match spec.io_dtype {
                ReductionIoDType::F32 => body.push(format!("mov.f32 %f_v{i}, 0f00000000;")),
                ReductionIoDType::Bf16 => body.push(format!("mov.u16 %uh_p{i}, 0;")),
                ReductionIoDType::F16 => body.push(format!("mov.b16 %h_p{i}, 0;")),
            }
            body.push(format!("add.u32 %r_r, %r_r_base, {i}; setp.lt.u32 %p_live, %r_r, %r_live; @!%p_live bra L_D1L_{i};"));
        }
        match spec.io_dtype {
            ReductionIoDType::F32 => body.push(format!("ld.global.f32 %f_v{i}, [%rd_xp];")),
            ReductionIoDType::Bf16 => body.push(format!("ld.global.u16 %uh_p{i}, [%rd_xp];")),
            ReductionIoDType::F16 => body.push(format!("ld.global.b16 %h_p{i}, [%rd_xp];")),
        }
        if spec.has_live {
            body.push(format!("L_D1L_{i}:"));
        }
        if i < 7 {
            body.push("add.u64 %rd_xp, %rd_xp, %rd_col_bytes;".into());
        }
    }
    body.push("add.u64 %rd_crp, %rd_cr, %rd_el;".into());
    if !spec.tiled_scales {
        body.push("mul.wide.u32 %rd_srp, %r_r_base, %r_ntc; cvt.u64.u32 %rd_tmp, %r_tc; add.u64 %rd_srp, %rd_srp, %rd_tmp; add.u64 %rd_srp, %rd_sr, %rd_srp;".into());
    }
    for i in 0..8u32 {
        let val_reg = match spec.io_dtype {
            ReductionIoDType::F32 => format!("%f_v{i}"),
            ReductionIoDType::Bf16 => {
                body.push(format!("cvt.u32.u16 %r_cvt, %uh_p{i}; shl.b32 %r_cvt, %r_cvt, 16; mov.b32 %f_val, %r_cvt;"));
                "%f_val".to_owned()
            }
            ReductionIoDType::F16 => {
                body.push(format!("cvt.f32.f16 %f_val, %h_p{i};"));
                "%f_val".to_owned()
            }
        };
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, &val_reg, rt);
        }
        body.push(format!("st.shared.f32 [%r_saddr_r + {}], {val_reg};", i * 132));
        if spec.tiled_scales {
            body.push(format!("add.u32 %r_r, %r_r_base, {i};"));
        }
        emit_dual_mxfp8_quant_store(&mut body, &val_reg, &row_dst, &format!("L_D1S_{i}"), i < 7);
    }

    body.push("bar.sync 0;".into());

    // Phase 2: prefetch all 8 bank-conflict-free SMEM column floats back-to-back, then emit
    // coalesced transposed column MXFP8 with stepped pointers.
    for i in 0..8u32 {
        body.push(format!("ld.shared.f32 %f_v{i}, [%r_saddr_c + {}];", i * 4));
    }
    body.push("add.u32 %r_r, %r_r0, %r_lane; add.u32 %r_c_base, %r_c0, %r_w8;".into());
    body.push("mul.wide.u32 %rd_ccp, %r_c_base, %r_rows; cvt.u64.u32 %rd_tmp, %r_r; add.u64 %rd_ccp, %rd_ccp, %rd_tmp; add.u64 %rd_ccp, %rd_cc, %rd_ccp;".into());
    if !spec.tiled_scales_col {
        body.push("mul.wide.u32 %rd_scp, %r_c_base, %r_ntr; cvt.u64.u32 %rd_tmp, %r_tr; add.u64 %rd_scp, %rd_scp, %rd_tmp; add.u64 %rd_scp, %rd_sc, %rd_scp;".into());
    }
    for i in 0..8u32 {
        if spec.tiled_scales_col {
            body.push(format!("add.u32 %r_c, %r_c_base, {i};"));
        }
        emit_dual_mxfp8_quant_store(&mut body, &format!("%f_v{i}"), &col_dst, &format!("L_D2S_{i}"), i < 7);
    }

    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_tc, %r_tc, %r_gy; bra L_TC_LOOP;".into());
    body.push("L_TC_DONE:".into());
    if spec.batched {
        body.push("add.u64 %rd_b, %rd_b, %rd_gz; bra L_B_LOOP;".into());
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

fn plan_block_quantize_2d_128_inner(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
    threads: u32,
) -> Result<PlannedRowKernel, RowSpecError> {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let e8m0_u8_mask = dtype_bit(BufferDType::F8E8M0Fnu) | dtype_bit(BufferDType::U8);
    let f8_mask = dtype_bit(BufferDType::F8E4M3Fn);
    let d_any = DimConstraint::AnyPos;
    let row_dim: u8 = if spec.batched { 1 } else { 0 };
    let col_dim: u8 = if spec.batched { 2 } else { 1 };
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: row_dim };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: col_dim };
    let mult_128 = DimConstraint::MultipleOf(128);

    let mk_codes_spec = |across_dim: u8, along_dim: u8| -> FormalBufferSpec {
        let eq_a = DimConstraint::EqArgDim { arg: 0, dim: across_dim };
        let eq_l = DimConstraint::EqArgDim { arg: 0, dim: along_dim };
        FormalBufferSpec {
            dtype_mask: f8_mask,
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched {
                [eq_b, eq_a, eq_l, d_any, d_any]
            } else {
                [eq_a, eq_l, d_any, d_any, d_any]
            },
            same_dtype_as_arg: None,
        }
    };
    let mk_scale_spec = |across_dim: u8, along_dim: u8, tiled: bool| -> FormalBufferSpec {
        let eq_a = DimConstraint::EqArgDim { arg: 0, dim: across_dim };
        if tiled {
            if spec.batched {
                FormalBufferSpec {
                    dtype_mask: e8m0_u8_mask,
                    rank: Some(4),
                    dims: [
                        eq_b,
                        DimConstraint::DivArgDim { arg: 0, dim: across_dim, div: 128 },
                        DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 128 },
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
                        DimConstraint::DivArgDim { arg: 0, dim: across_dim, div: 128 },
                        DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 128 },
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
    let arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(if spec.batched { 3 } else { 2 }),
        dims: if spec.batched {
            [d_any, mult_128, mult_128, d_any, d_any]
        } else {
            [mult_128, mult_128, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    let ret_specs = if spec.dual_orientation {
        for (idx, name) in ["p_codes_r", "p_scales_r", "p_codes_c", "p_scales_c"].iter().enumerate() {
            params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(idx as u8));
            scalar_rules.push(ScalarParamRule::Any);
        }
        vec![
            mk_codes_spec(row_dim, col_dim),
            mk_scale_spec(row_dim, col_dim, spec.tiled_scales),
            mk_codes_spec(col_dim, row_dim),
            mk_scale_spec(col_dim, row_dim, spec.tiled_scales_col),
        ]
    } else {
        for (idx, name) in ["p_codes", "p_scales"].iter().enumerate() {
            params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(idx as u8));
            scalar_rules.push(ScalarParamRule::Any);
        }
        let (across_dim, along_dim) = if spec.transpose {
            (col_dim, row_dim)
        } else {
            (row_dim, col_dim)
        };
        let _ = (eq_r, eq_c);
        vec![
            mk_codes_spec(across_dim, along_dim),
            mk_scale_spec(across_dim, along_dim, spec.tiled_scales),
        ]
    };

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
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        threads_per_block: threads,
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: 128, mul: 1 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: col_dim, div: 128, mul: 1, max: 65_535 },
            grid2,
        ],
        smem_bytes: BLOCK_QUANT_2D_128_SMEM_BYTES,
    });
    let max_res = (facts.max_smem_bytes / BLOCK_QUANT_2D_128_SMEM_BYTES)
        .min(facts.resident_threads / threads)
        .max(1);
    plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        threads,
        max_res.min(2),
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )
}

/// Emits single-read 2D `128×128` block FP8 quantization (`blocks_quantized(W)` + MX E8M0 scale
/// replication): one 256-thread CTA caches the `128×128` tile in padded SMEM (`128×129` f32,
/// zero bank conflicts), reduces the 2D block amax to `ceil_pow2(max(amax, 1e-4) / 448)`, and
/// writes row-major and/or transposed K-major E4M3 codes plus replicated linear or Blackwell 512B
/// tiled E8M0 scales without re-reading global memory.
fn emit_block_quantize_2d_128_ptx(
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
    let mode_tag = if spec.dual_orientation {
        "dual"
    } else if spec.transpose {
        "t"
    } else {
        "n"
    };
    let spec_key = format!(
        "rime_rows_bquant_2d128_{}_{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        mode_tag,
        if spec.batched { "_b3" } else { "" },
        round_tag,
        if spec.tiled_scales { "_tr" } else { "" },
        if spec.tiled_scales_col { "_tc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        "",
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_bquant_2d128_{}_{}", spec.io_dtype.tag(), mode_tag),
        &spec_key,
    );

    let emit_row = spec.dual_orientation || !spec.transpose;
    let emit_col = spec.dual_orientation || spec.transpose;
    let tiled_row = spec.tiled_scales;
    let tiled_col = if spec.dual_orientation {
        spec.tiled_scales_col
    } else {
        spec.tiled_scales
    };

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 single-read 2D 128x128 block FP8 quantization (padded SMEM, 0 bank conflicts)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x0, [p_x]; cvta.to.global.u64 %rd_x0, %rd_x0;".into());
    if spec.dual_orientation {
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
    if spec.batched {
        body.push("ld.param.u32 %r_batch, [p_batch];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("shr.u32 %r_nbr, %r_rows, 7; shr.u32 %r_nbc, %r_cols, 7;".into());
    body.push("mov.u32 %r_br, %ctaid.x; setp.ge.u32 %p_oob, %r_br, %r_nbr; @%p_oob bra L_exit;".into());
    body.push("shl.b32 %r_r0, %r_br, 7;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0; mov.u32 %r_gy, %nctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_bq; cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push("add.u32 %r_s_warp_base, %r_smem_base, 66048;".into());
    body.push("shl.b32 %r_tmp, %r_warp, 2; add.u32 %r_s_warp, %r_s_warp_base, %r_tmp;".into());

    if spec.batched {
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

    // Pass 1: coalesced row-major load of the 128x128 tile into padded SMEM + block amax.
    body.push("mov.u32 %r_peak, 0; mov.u32 %r_s, 0;".into());
    body.push("L_P1:".into());
    body.push("setp.ge.u32 %p_ld, %r_s, 16; @%p_ld bra L_P1_DONE;".into());
    body.push("shl.b32 %r_tmp, %r_s, 3; add.u32 %r_rloc, %r_warp, %r_tmp; add.u32 %r_rg, %r_r0, %r_rloc;".into());
    body.push("mad.lo.u32 %r_soff, %r_rloc, 129, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_sa, %r_smem_base, %r_soff;".into());
    body.push("add.u32 %r_cg, %r_c0, %r_lane;".into());
    body.push("mul.wide.u32 %rd_el, %r_rg, %r_cols; cvt.u64.u32 %rd_tmp, %r_cg; add.u64 %rd_el, %rd_el, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_el, {elem_bytes}; add.u64 %rd_ptr, %rd_x, %rd_off;"));
    for k in 0..4u32 {
        if k > 0 {
            body.push(format!("add.u64 %rd_ptr, %rd_ptr, {};", 32 * elem_bytes));
        }
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, "%f_val", rt);
        }
        body.push(format!("st.shared.f32 [%r_sa + {}], %f_val;", k * 128));
        body.push("mov.b32 %r_abs, %f_val; and.b32 %r_abs, %r_abs, 0x7fffffff; max.u32 %r_peak, %r_peak, %r_abs;".into());
    }
    body.push("add.u32 %r_s, %r_s, 1; bra L_P1;".into());
    body.push("L_P1_DONE:".into());

    // Block reduction across 8 warps -> DeepGEMM `fp8_block_scale`: `ceil_pow2(max(amax, 1e-4) / 448)`.
    emit_subwarp_max_u32(&mut body, "%r_peak", "%r_peak", false);
    body.push("@%p_l0 st.shared.u32 [%r_s_warp], %r_peak;".into());
    body.push("bar.sync 0;".into());
    body.push("ld.shared.u32 %r_peak, [%r_s_warp_base];".into());
    for off in [4u32, 8, 12, 16, 20, 24, 28] {
        body.push(format!("ld.shared.u32 %r_tmp, [%r_s_warp_base + {off}]; max.u32 %r_peak, %r_peak, %r_tmp;"));
    }
    body.push("setp.lt.u32 %p_fin, %r_peak, 0x7f800000;".into());
    body.push("mov.b32 %f_peak, %r_peak;".into());
    body.push("max.f32 %f_peak, %f_peak, 0f38d1b717;".into());
    body.push("mul.f32 %f_ratio, %f_peak, 0f3b124925;".into());
    body.push("mov.b32 %r_biased, %f_ratio;".into());
    body.push("add.u32 %r_tmp, %r_biased, 0x007fffff; and.b32 %r_tmp, %r_tmp, 0xff800000;".into());
    body.push("shr.u32 %r_stored, %r_tmp, 23; min.u32 %r_stored, %r_stored, 254;".into());
    body.push("sub.u32 %r_inv_b, 254, %r_stored; shl.b32 %r_inv_b, %r_inv_b, 23; mov.b32 %f_inv, %r_inv_b;".into());
    body.push("selp.u32 %r_stored, %r_stored, 255, %p_fin;".into());
    body.push("selp.f32 %f_inv, %f_inv, 0f3f800000, %p_fin;".into());

    // Pass 2A: row-major E4M3 codes + replicated 128x4 scales.
    if emit_row {
        body.push("mov.u32 %r_s, 0;".into());
        body.push("L_P2R:".into());
        body.push("setp.ge.u32 %p_ld, %r_s, 16; @%p_ld bra L_P2R_DONE;".into());
        body.push("shl.b32 %r_tmp, %r_s, 3; add.u32 %r_rloc, %r_warp, %r_tmp; add.u32 %r_rg, %r_r0, %r_rloc;".into());
        body.push("mad.lo.u32 %r_soff, %r_rloc, 129, %r_lane; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_sa, %r_smem_base, %r_soff;".into());
        body.push("add.u32 %r_cg, %r_c0, %r_lane;".into());
        body.push("mul.wide.u32 %rd_el, %r_rg, %r_cols; cvt.u64.u32 %rd_tmp, %r_cg; add.u64 %rd_el, %rd_el, %rd_tmp; add.u64 %rd_ptr, %rd_cr, %rd_el;".into());
        for k in 0..4u32 {
            if k > 0 {
                body.push("add.u64 %rd_ptr, %rd_ptr, 32;".into());
            }
            body.push(format!("ld.shared.f32 %f_val, [%r_sa + {}];", k * 128));
            body.push("mul.f32 %f_sc, %f_val, %f_inv;".into());
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc; mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
            body.push("st.global.u8 [%rd_ptr], %r_cvt;".into());
        }
        body.push("add.u32 %r_s, %r_s, 1; bra L_P2R;".into());
        body.push("L_P2R_DONE:".into());
        if tiled_row {
            // Every byte of this 128x128 tile's 512B MX block equals `%r_stored`.
            body.push("mul.wide.u32 %rd_soff, %r_br, %r_nbc; cvt.u64.u32 %rd_tmp, %r_bc; add.u64 %rd_soff, %rd_soff, %rd_tmp; shl.b64 %rd_soff, %rd_soff, 9;".into());
            body.push("shl.b32 %r_tmp, %r_tid, 1; cvt.u64.u32 %rd_tmp, %r_tmp; add.u64 %rd_ptr, %rd_sr, %rd_soff; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
            body.push("st.global.u8 [%rd_ptr], %r_stored; st.global.u8 [%rd_ptr + 1], %r_stored;".into());
        } else {
            body.push("shr.u32 %r_rloc, %r_tid, 1; and.b32 %r_tmp, %r_tid, 1; shl.b32 %r_tmp, %r_tmp, 1;".into());
            body.push("add.u32 %r_rg, %r_r0, %r_rloc; shl.b32 %r_cg, %r_bc, 2; add.u32 %r_cg, %r_cg, %r_tmp;".into());
            body.push("shr.u32 %r_nblks, %r_cols, 5; mul.wide.u32 %rd_soff, %r_rg, %r_nblks; cvt.u64.u32 %rd_tmp, %r_cg; add.u64 %rd_ptr, %rd_sr, %rd_soff; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
            body.push("st.global.u8 [%rd_ptr], %r_stored; st.global.u8 [%rd_ptr + 1], %r_stored;".into());
        }
    }

    // Pass 2B: bank-conflict-free transposed K-major E4M3 codes + replicated 128x4 scales.
    if emit_col {
        body.push("mov.u32 %r_s, 0;".into());
        body.push("L_P2C:".into());
        body.push("setp.ge.u32 %p_ld, %r_s, 16; @%p_ld bra L_P2C_DONE;".into());
        body.push("shl.b32 %r_tmp, %r_s, 3; add.u32 %r_cloc, %r_warp, %r_tmp; add.u32 %r_cg, %r_c0, %r_cloc;".into());
        body.push("mad.lo.u32 %r_soff, %r_lane, 129, %r_cloc; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_sa, %r_smem_base, %r_soff;".into());
        body.push("add.u32 %r_rg, %r_r0, %r_lane;".into());
        body.push("mul.wide.u32 %rd_el, %r_cg, %r_rows; cvt.u64.u32 %rd_tmp, %r_rg; add.u64 %rd_el, %rd_el, %rd_tmp; add.u64 %rd_ptr, %rd_cc, %rd_el;".into());
        for k in 0..4u32 {
            if k > 0 {
                body.push("add.u64 %rd_ptr, %rd_ptr, 32;".into());
            }
            // Stepping `r_loc` by 32 advances SMEM offset by `32 * 129 * 4 = 16512` bytes.
            body.push(format!("ld.shared.f32 %f_val, [%r_sa + {}];", k * 16512));
            body.push("mul.f32 %f_sc, %f_val, %f_inv;".into());
            body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_sc, %f_sc; mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
            body.push("st.global.u8 [%rd_ptr], %r_cvt;".into());
        }
        body.push("add.u32 %r_s, %r_s, 1; bra L_P2C;".into());
        body.push("L_P2C_DONE:".into());
        if tiled_col {
            body.push("mul.wide.u32 %rd_soff, %r_bc, %r_nbr; cvt.u64.u32 %rd_tmp, %r_br; add.u64 %rd_soff, %rd_soff, %rd_tmp; shl.b64 %rd_soff, %rd_soff, 9;".into());
            body.push("shl.b32 %r_tmp, %r_tid, 1; cvt.u64.u32 %rd_tmp, %r_tmp; add.u64 %rd_ptr, %rd_sc, %rd_soff; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
            body.push("st.global.u8 [%rd_ptr], %r_stored; st.global.u8 [%rd_ptr + 1], %r_stored;".into());
        } else {
            body.push("shr.u32 %r_cloc, %r_tid, 1; and.b32 %r_tmp, %r_tid, 1; shl.b32 %r_tmp, %r_tmp, 1;".into());
            body.push("add.u32 %r_cg, %r_c0, %r_cloc; shl.b32 %r_rg, %r_br, 2; add.u32 %r_rg, %r_rg, %r_tmp;".into());
            body.push("shr.u32 %r_nblks, %r_rows, 5; mul.wide.u32 %rd_soff, %r_cg, %r_nblks; cvt.u64.u32 %rd_tmp, %r_rg; add.u64 %rd_ptr, %rd_sc, %rd_soff; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
            body.push("st.global.u8 [%rd_ptr], %r_stored; st.global.u8 [%rd_ptr + 1], %r_stored;".into());
        }
    }

    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_bc, %r_bc, %r_gy; bra L_BC_LOOP;".into());
    body.push("L_BC_DONE:".into());
    if spec.batched {
        body.push("add.u64 %rd_b, %rd_b, %rd_gz; bra L_B_LOOP;".into());
    }
    emit_row_exit(&mut body, spec.uses_pdl);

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
    body: &mut Vec<String>,
    dst_f32: &str,
    src_f32: &str,
    score_fn: RouterScore,
    accurate: bool,
    ex2: &str,
) {
    match score_fn {
        RouterScore::Softmax => unreachable!("softmax uses Passes 1-2"),
        RouterScore::Sigmoid => {
            body.push(format!(
                "neg.f32 {dst_f32}, {src_f32}; mul.f32 {dst_f32}, {dst_f32}, 0f3fb8aa3b; {ex2} {dst_f32}, {dst_f32}; add.f32 {dst_f32}, {dst_f32}, 0f3f800000;"
            ));
            if accurate {
                body.push(format!("div.rn.f32 {dst_f32}, 0f3f800000, {dst_f32};"));
            } else {
                body.push(format!("rcp.approx.ftz.f32 {dst_f32}, {dst_f32};"));
            }
        }
        RouterScore::SqrtSoftplus => {
            // Matches Dew's `moe.sqrt_softplus`: `exp(x / 2)` below `ln(f32::EPSILON)` (avoiding
            // `exp(x)` underflow while keeping exact 24-bit continuity), else cancellation-safe
            // `sqrt(max(x, 0) + log1p(exp(-|x|)))` via shared `emit_softplus_f32`.
            let tail_bits = (-23.0f32 * std::f32::consts::LN_2).to_bits();
            let half_log2e_bits = (0.5f32 * std::f32::consts::LOG2_E).to_bits();
            let sqrt_op = if accurate { "sqrt.rn.f32" } else { "sqrt.approx.f32" };
            body.push(format!("setp.lt.f32 %p_sp_lo, {src_f32}, 0f{tail_bits:08x};"));
            body.push(format!(
                "mul.f32 %f_sp_t, {src_f32}, 0f{half_log2e_bits:08x}; {ex2} %f_sp_t, %f_sp_t;"
            ));
            body.push(format!("selp.f32 %f_sp_c, 0f{tail_bits:08x}, {src_f32}, %p_sp_lo;"));
            emit_softplus_f32(
                body,
                "%f_sp_c",
                "%f_sp_a",
                ["%f_sp_m", "%f_sp_lu", "%f_sp_du"],
                ex2,
                false,
            );
            body.push(format!(
                "{sqrt_op} %f_sp_a, %f_sp_a; selp.f32 {dst_f32}, %f_sp_t, %f_sp_a, %p_sp_lo;"
            ));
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
        spec.target_sm,
        ReductionIoDType::F32,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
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

    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let mut body = Vec::with_capacity(380);
    body.push("// Stage 4 fused MoE Top-K router".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_log, [p_logits]; cvta.to.global.u64 %rd_log, %rd_log;".into());
    if opts.has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    body.push("ld.param.u64 %rd_w, [p_weights]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_idx, [p_indices]; cvta.to.global.u64 %rd_idx, %rd_idx;".into());
    body.push("ld.param.u64 %rd_sc, [p_scores]; cvta.to.global.u64 %rd_sc, %rd_sc;".into());
    if spec.emit_counts {
        body.push("ld.param.u64 %rd_cnt, [p_counts]; cvta.to.global.u64 %rd_cnt, %rd_cnt;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_E, [p_experts];".into());
    if multi_row {
        body.push(format!(
            "mov.u32 %r_row_base, %ctaid.x; mul.wide.u32 %rd_off, %r_row_base, {warps}; cvt.u64.u32 %rd_ptr, %r_rows;"
        ));
        body.push("setp.ge.u64 %p_oob, %rd_off, %rd_ptr; @%p_oob bra L_exit; cvt.u32.u64 %r_row_base, %rd_off;".into());
    } else {
        body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    }
    body.push(format!("setp.lt.u32 %p_oob, %r_E, {top_k}; @%p_oob bra L_exit;"));
    if has_groups {
        body.push(format!("rem.u32 %r_oi, %r_E, {}; setp.ne.u32 %p_oob, %r_oi, 0; @%p_oob bra L_exit;", opts.expert_groups));
        body.push(format!("div.u32 %r_P, %r_E, {};", opts.expert_groups));
        let min_per_group = if matches!(opts.group_score, RouterGroupScore::Top2) { 2 } else { 1 };
        body.push(format!("setp.lt.u32 %p_oob, %r_P, {min_per_group}; @%p_oob bra L_exit;"));
    }
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    if spec.emit_counts && !opts.atomic_counts {
        // Single-token (`rows == 1`) path zeroes `p_counts` in place so raw FFI needs no pre-zeroing.
        body.push("mov.u32 %r_e, %r_tid;".into());
        body.push("L_cnt_z: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_cnt_ze;".into());
        body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_cnt, %rd_off; st.global.u32 [%rd_ptr], 0;".into());
        body.push(format!("add.u32 %r_e, %r_e, {stride}; bra L_cnt_z; L_cnt_ze:"));
        body.push(if warps > 1 { "bar.sync 0;".into() } else { "bar.warp.sync 0xffffffff;".into() });
    }
    body.push("mov.u64 %rd_smem_tmp, smem_rt; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_bank0, %r_smem_base, {bank0_off};"));
    body.push(format!("add.u32 %r_bank1, %r_smem_base, {bank1_off};"));
    if !use_warp0_regs {
        body.push(format!("add.u32 %r_cv_base, %r_smem_base, {cval_off};"));
    }
    if has_groups {
        body.push(format!("add.u32 %r_gs_base, %r_smem_base, {gs_off};"));
        body.push(format!("add.u32 %r_gk_base, %r_smem_base, {gk_off};"));
    }

    let emit_row_ptrs = |body: &mut Vec<String>| {
        body.push("mul.wide.u32 %rd_row_off, %r_row, %r_E; shl.b64 %rd_row_off, %rd_row_off, 2;".into());
        body.push("add.u64 %rd_log_row, %rd_log, %rd_row_off; add.u64 %rd_sc_row, %rd_sc, %rd_row_off;".into());
        body.push(format!("mul.wide.u32 %rd_k_off, %r_row, {};", top_k * 4));
        body.push("add.u64 %rd_w_row, %rd_w, %rd_k_off; add.u64 %rd_idx_row, %rd_idx, %rd_k_off;".into());
    };
    let emit_warp_pass5 = |body: &mut Vec<String>, lane_reg: &str, use_hist: bool| {
        body.push(format!("setp.lt.u32 %p_inw, {lane_reg}, {top_k};"));
        body.push(format!("mul.wide.u32 %rd_off, {lane_reg}, 4; add.u64 %rd_ptr, %rd_idx_row, %rd_off;"));
        body.push("@%p_inw st.global.u32 [%rd_ptr], %r_my_idx;".into());
        if spec.emit_counts {
            body.push("setp.lt.u32 %p_lti, %r_my_idx, %r_E; and.pred %p_eq, %p_inw, %p_lti;".into());
            if use_hist {
                body.push("sub.u32 %r_soff, %r_he, 1; min.u32 %r_soff, %r_my_idx, %r_soff; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
                body.push("@%p_eq atom.shared.add.u32 %r_oi, [%r_saddr], 1;".into());
            } else {
                body.push("mul.wide.u32 %rd_ptr, %r_my_idx, 4; add.u64 %rd_ptr, %rd_cnt, %rd_ptr;".into());
                body.push("@%p_eq red.global.add.u32 [%rd_ptr], 1;".into());
            }
        }
        let k_pow2 = top_k.checked_next_power_of_two().unwrap_or(32).min(32);
        if renormalize_from_logits {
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
        } else if renormalize_linear {
            body.push("selp.f32 %f_rsum, %f_my_val, 0f00000000, %p_inw;".into());
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < k_pow2 {
                    body.push("mov.b32 %b_shfl_in, %f_rsum;".into());
                    body.push(format!(
                        "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
                    ));
                    body.push("mov.b32 %f_shfl, %b_shfl_out; add.f32 %f_rsum, %f_rsum, %f_shfl;".into());
                }
            }
            if weps != 0.0 {
                body.push(format!("add.f32 %f_rsum, %f_rsum, 0f{:08x};", opts.weight_sum_epsilon_bits));
            }
            if wmin != 0.0 {
                body.push(format!("max.f32 %f_rsum, %f_rsum, 0f{:08x};", opts.weight_sum_min_bits));
            }
            if spec.accurate {
                body.push("div.rn.f32 %f_w0, %f_my_val, %f_rsum;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum; mul.f32 %f_w0, %f_my_val, %f_inv;".into());
            }
        } else {
            body.push("mov.f32 %f_w0, %f_my_val;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_w_row, %rd_off; @%p_inw st.global.f32 [%rd_ptr], %f_w0;".into());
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
        body.push("setp.le.u32 %p_wgrp, %r_P, 32; @!%p_wgrp bra L_general;".into());
        if use_cta_hist {
            body.push(format!("min.u32 %r_he, %r_E, {max_fast_e};"));
            body.push("mov.u32 %r_e, %r_tid;".into());
            body.push("L_hz: setp.ge.u32 %p_d, %r_e, %r_he; @%p_d bra L_hze;".into());
            body.push("shl.b32 %r_soff, %r_e, 2; add.u32 %r_saddr, %r_smem_base, %r_soff; st.shared.u32 [%r_saddr], 0;".into());
            body.push(format!("add.u32 %r_e, %r_e, {stride}; bra L_hz; L_hze: bar.sync 0;"));
        }
        if multi_row {
            body.push("sub.u32 %r_oi, %r_rows, %r_row_base; setp.lt.u32 %p_row_in, %r_warp, %r_oi;".into());
            body.push(format!(
                "@!%p_row_in bra {};",
                if use_cta_hist { "L_wg_hist_sync" } else { "L_exit" }
            ));
            body.push("add.u32 %r_row, %r_row_base, %r_warp;".into());
            emit_row_ptrs(&mut body);
        }
        body.push("setp.lt.u32 %p_inw, %r_lane, %r_P;".into());
        body.push("mov.u32 %r_e, %r_lane;".into());
        if is_softmax {
            body.push("mov.f32 %f_rmax, 0fff800000;".into());
        }
        for g in 0..g_cnt {
            if g > 0 {
                body.push("add.u32 %r_e, %r_e, %r_P;".into());
            }
            body.push(format!("mov.f32 %f_c{g}, {};", if is_softmax { "0fff800000" } else { "0f00000000" }));
            body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off;".into());
            body.push(format!("@%p_inw ld.global.f32 %f_c{g}, [%rd_ptr];"));
            if is_softmax {
                body.push(format!("max.f32 %f_rmax, %f_rmax, %f_c{g};"));
            }
        }
        if is_softmax {
            for delta in [16u32, 8, 4, 2, 1] {
                body.push("mov.b32 %b_shfl_in, %f_rmax;".into());
                body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                body.push("mov.b32 %f_shfl, %b_shfl_out; max.f32 %f_rmax, %f_rmax, %f_shfl;".into());
            }
            body.push("mov.f32 %f_rsum, 0f00000000;".into());
            for g in 0..g_cnt {
                body.push(format!(
                    "sub.f32 %f_v, %f_c{g}, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_e{g}, %f_v;"
                ));
                body.push(format!("selp.f32 %f_e{g}, %f_e{g}, 0f00000000, %p_inw;"));
                body.push(format!("add.f32 %f_rsum, %f_rsum, %f_e{g};"));
            }
            for delta in [16u32, 8, 4, 2, 1] {
                body.push("mov.b32 %b_shfl_in, %f_rsum;".into());
                body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                body.push("mov.b32 %f_shfl, %b_shfl_out; add.f32 %f_rsum, %f_rsum, %f_shfl;".into());
            }
            if !spec.accurate {
                body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum;".into());
            }
        }
        body.push("mov.u32 %r_e, %r_lane;".into());
        for g in 0..g_cnt {
            if g > 0 {
                body.push("add.u32 %r_e, %r_e, %r_P;".into());
            }
            body.push("mul.wide.u32 %rd_off, %r_e, 4;".into());
            if is_softmax {
                if spec.accurate {
                    body.push(format!("div.rn.f32 %f_v, %f_e{g}, %f_rsum;"));
                } else {
                    body.push(format!("mul.f32 %f_v, %f_e{g}, %f_inv;"));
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
            body.push("add.u64 %rd_ptr, %rd_sc_row, %rd_off; @%p_inw st.global.f32 [%rd_ptr], %f_v;".into());
            if opts.has_bias {
                body.push("mov.f32 %f_b, 0f00000000; add.u64 %rd_ptr, %rd_bias, %rd_off; @%p_inw ld.global.f32 %f_b, [%rd_ptr];".into());
                body.push("add.f32 %f_sel, %f_v, %f_b;".into());
            } else {
                body.push("mov.f32 %f_sel, %f_v;".into());
            }
            if !renormalize_from_logits {
                let pay_reg = if opts.bias_in_weights { "%f_sel" } else { "%f_v" };
                body.push(format!("mov.f32 %f_c{g}, {pay_reg};"));
            }
            emit_f32_order_key_u32(&mut body, &format!("%r_ck{g}"), "%f_sel");
            body.push(format!("selp.u32 %r_ck{g}, %r_ck{g}, 0, %p_inw;"));
            match opts.group_score {
                RouterGroupScore::Max => {
                    body.push(format!("mov.u32 %r_bk, %r_ck{g};"));
                    for delta in [16u32, 8, 4, 2, 1] {
                        body.push(format!("shfl.sync.bfly.b32 %r_ok, %r_bk, {delta}, 31, 0xffffffff;"));
                        body.push("max.u32 %r_bk, %r_bk, %r_ok;".into());
                    }
                    body.push(format!("mov.u32 %r_gs{g}, %r_bk;"));
                }
                RouterGroupScore::Top2 => {
                    body.push(format!("mov.u32 %r_bk, %r_ck{g}; mov.u32 %r_bi, %r_lane; mov.f32 %f_bv, %f_sel;"));
                    emit_warp_argmax_key_idx_val(
                        &mut body,
                        ("%r_bk", "%r_bi", "%f_bv"),
                        ("%r_ok", "%r_oi", "%f_ov"),
                        &[16, 8, 4, 2, 1],
                        false,
                    );
                    body.push("mov.f32 %f_wacc, %f_bv;".into());
                    body.push(format!(
                        "setp.ne.u32 %p_eq, %r_lane, %r_bi; selp.u32 %r_bk, %r_ck{g}, 0, %p_eq; mov.u32 %r_bi, %r_lane; mov.f32 %f_bv, %f_sel;"
                    ));
                    emit_warp_argmax_key_idx_val(
                        &mut body,
                        ("%r_bk", "%r_bi", "%f_bv"),
                        ("%r_ok", "%r_oi", "%f_ov"),
                        &[16, 8, 4, 2, 1],
                        false,
                    );
                    body.push("add.f32 %f_v, %f_wacc, %f_bv;".into());
                    emit_f32_order_key_u32(&mut body, &format!("%r_gs{g}"), "%f_v");
                }
            }
        }
        // Select top `groups_per_token` groups out of `G <= 8` in registers (lowest index wins ties).
        body.push("mov.u32 %r_gmask, 0;".into());
        for _ in 0..opts.groups_per_token {
            body.push("mov.u32 %r_bk, 0; mov.u32 %r_bi, 0xffffffff;".into());
            for g in 0..g_cnt {
                let bit = 1u32 << g;
                body.push(format!(
                    "and.b32 %r_oi, %r_gmask, {bit}; setp.eq.u32 %p_eq, %r_oi, 0; selp.u32 %r_key, %r_gs{g}, 0, %p_eq;"
                ));
                body.push(format!(
                    "setp.gt.u32 %p_gt, %r_key, %r_bk; selp.u32 %r_bk, %r_key, %r_bk, %p_gt; selp.u32 %r_bi, {g}, %r_bi, %p_gt;"
                ));
            }
            body.push("mov.u32 %r_oi, 1; shl.b32 %r_oi, %r_oi, %r_bi; or.b32 %r_gmask, %r_gmask, %r_oi;".into());
        }
        for g in 0..g_cnt {
            let bit = 1u32 << g;
            body.push(format!("and.b32 %r_oi, %r_gmask, {bit}; setp.ne.u32 %p_eq, %r_oi, 0;"));
            body.push(format!("selp.u32 %r_ck{g}, %r_ck{g}, 0x{fill_key:08x}, %p_eq;"));
            body.push(format!("selp.u32 %r_ck{g}, %r_ck{g}, 0, %p_inw;"));
        }
        // Warp-only register Top-K loop over the `G` cached slots.
        body.push(format!(
            "mov.u32 %r_my_idx, 0; mov.f32 %f_my_val, {}; mov.u32 %r_k, 0;",
            if renormalize_from_logits { "0fff800000" } else { "0f00000000" }
        ));
        body.push(format!("L_wg_tk: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_wg_pass5;"));
        body.push("mov.u32 %r_e, %r_lane; mov.u32 %r_bk, %r_ck0; mov.u32 %r_bi, %r_lane; mov.f32 %f_bv, %f_c0;".into());
        for g in 1..g_cnt {
            body.push("add.u32 %r_e, %r_e, %r_P;".into());
            body.push(format!(
                "setp.gt.u32 %p_gt, %r_ck{g}, %r_bk; setp.eq.u32 %p_eq, %r_ck{g}, %r_bk; setp.lt.u32 %p_lti, %r_e, %r_bi;"
            ));
            body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_gt, %p_gt, %p_eq;".into());
            body.push(format!(
                "selp.u32 %r_bk, %r_ck{g}, %r_bk, %p_gt; selp.u32 %r_bi, %r_e, %r_bi, %p_gt; selp.f32 %f_bv, %f_c{g}, %f_bv, %p_gt;"
            ));
        }
        emit_warp_argmax_key_idx_val(
            &mut body,
            ("%r_bk", "%r_bi", "%f_bv"),
            ("%r_ok", "%r_oi", "%f_ov"),
            &[16, 8, 4, 2, 1],
            false,
        );
        body.push("setp.eq.u32 %p_eq, %r_lane, %r_k; selp.u32 %r_my_idx, %r_bi, %r_my_idx, %p_eq; selp.f32 %f_my_val, %f_bv, %f_my_val, %p_eq;".into());
        body.push("mov.u32 %r_e, %r_lane;".into());
        for g in 0..g_cnt {
            if g > 0 {
                body.push("add.u32 %r_e, %r_e, %r_P;".into());
            }
            body.push(format!("setp.eq.u32 %p_eq, %r_e, %r_bi; selp.u32 %r_ck{g}, 0, %r_ck{g}, %p_eq;"));
        }
        body.push("add.u32 %r_k, %r_k, 1; bra L_wg_tk;".into());
        body.push("L_wg_pass5:".into());
        emit_warp_pass5(&mut body, "%r_lane", use_cta_hist);
        if use_cta_hist {
            body.push("L_wg_hist_sync: bar.sync 0;".into());
            body.push("mov.u32 %r_e, %r_tid;".into());
            body.push("L_hf: setp.ge.u32 %p_d, %r_e, %r_he; @%p_d bra L_exit;".into());
            body.push("shl.b32 %r_soff, %r_e, 2; add.u32 %r_saddr, %r_smem_base, %r_soff; ld.shared.u32 %r_oi, [%r_saddr];".into());
            body.push("setp.ne.u32 %p_eq, %r_oi, 0; @!%p_eq bra L_hfn;".into());
            body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_cnt, %rd_off; red.global.add.u32 [%rd_ptr], %r_oi;".into());
            body.push(format!("L_hfn: add.u32 %r_e, %r_e, {stride}; bra L_hf;"));
        } else {
            body.push("bra L_exit;".into());
        }
        body.push("L_general:".into());
        if multi_row {
            body.push("mov.u32 %r_rslot, 0;".into());
            body.push("L_row_loop:".into());
            body.push("sub.u32 %r_oi, %r_rows, %r_row_base; setp.ge.u32 %p_oob, %r_rslot, %r_oi; @%p_oob bra L_exit;".into());
            body.push("add.u32 %r_row, %r_row_base, %r_rslot;".into());
            emit_row_ptrs(&mut body);
        }
    }
    body.push(format!("setp.le.u32 %p_cached, %r_E, {};", REG_CACHE * stride));

    if is_softmax {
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
        }
        body.push("bra L_rmaxe;".into());
        body.push("L_rmax_g: mov.u32 %r_e, %r_tid;".into());
        body.push("L_rmax: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rmaxe;".into());
        body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
        body.push("max.f32 %f_acc, %f_acc, %f_v;".into());
        body.push(format!("sub.u32 %r_p, %r_E, %r_e; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_rmaxe; add.u32 %r_e, %r_e, {stride}; bra L_rmax; L_rmaxe:"));
        emit_block_reduce_f32_disjoint(&mut body, "%f_acc", "%f_rmax", ReduceOp::Max, warps, 0, "rt_max");

        // Pass 2: exp sum (keeps raw logits intact in `%f_c{i}` when softmax-renormalizing).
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
    }

    // Pass 3: write scores[t, e] and cache order keys `%r_ck0..7` (and payload in `%f_c0..7`:
    // raw logit if `renormalize_from_logits`, `score + bias` if `bias_in_weights`, else `score`).
    body.push("@!%p_cached bra L_rsc_g;".into());
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.push(format!("add.u32 %r_e, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_rsce;".into());
        body.push("mul.wide.u32 %rd_off, %r_e, 4;".into());
        if is_softmax {
            if spec.accurate {
                body.push(format!("div.rn.f32 %f_v, %f_e{i}, %f_rsum;"));
            } else {
                body.push(format!("mul.f32 %f_v, %f_e{i}, %f_inv;"));
            }
        } else {
            body.push(format!("add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_c{i}, [%rd_ptr];"));
            emit_router_non_softmax_score(
                &mut body,
                "%f_v",
                &format!("%f_c{i}"),
                opts.score_function,
                spec.accurate,
                ex2,
            );
        }
        body.push("add.u64 %rd_ptr, %rd_sc_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
        let sel_reg = if opts.has_bias {
            body.push("add.u64 %rd_ptr, %rd_bias, %rd_off; ld.global.f32 %f_b, [%rd_ptr]; add.f32 %f_sel, %f_v, %f_b;".into());
            "%f_sel"
        } else {
            "%f_v"
        };
        if !renormalize_from_logits {
            let pay_reg = if opts.bias_in_weights { "%f_sel" } else { "%f_v" };
            body.push(format!("mov.f32 %f_c{i}, {pay_reg};"));
        }
        emit_f32_order_key_u32(&mut body, &format!("%r_ck{i}"), sel_reg);
    }
    body.push("bra L_rsce;".into());
    body.push("L_rsc_g: mov.u32 %r_e, %r_tid;".into());
    body.push("L_rsc: setp.ge.u32 %p_d, %r_e, %r_E; @%p_d bra L_rsce;".into());
    body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_log_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
    if is_softmax {
        body.push(format!("sub.f32 %f_v, %f_v, %f_rmax; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2} %f_v, %f_v;"));
        if spec.accurate {
            body.push("div.rn.f32 %f_v, %f_v, %f_rsum;".into());
        } else {
            body.push("mul.f32 %f_v, %f_v, %f_inv;".into());
        }
    } else {
        emit_router_non_softmax_score(&mut body, "%f_v", "%f_v", opts.score_function, spec.accurate, ex2);
    }
    body.push("add.u64 %rd_ptr, %rd_sc_row, %rd_off; st.global.f32 [%rd_ptr], %f_v;".into());
    body.push(format!("sub.u32 %r_p, %r_E, %r_e; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_rsce; add.u32 %r_e, %r_e, {stride}; bra L_rsc; L_rsce:"));

    if has_groups {
        // Ensure all `scores[t, 0..E]` written in Pass 3 are visible across the CTA.
        body.push("bar.sync 0;".into());
        // Step G1: compute each group's order key (`max` or `top2` sum of selection scores).
        body.push("mov.u32 %r_g, %r_tid;".into());
        body.push(format!("L_gs: setp.ge.u32 %p_d, %r_g, {}; @%p_d bra L_gse;", opts.expert_groups));
        body.push("mul.lo.u32 %r_e, %r_g, %r_P; add.u32 %r_gend, %r_e, %r_P;".into());
        match opts.group_score {
            RouterGroupScore::Max => {
                body.push("mov.u32 %r_bk, 0;".into());
                body.push("L_gm: setp.ge.u32 %p_d, %r_e, %r_gend; @%p_d bra L_gme;".into());
                body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_sc_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
                if opts.has_bias {
                    body.push("add.u64 %rd_ptr, %rd_bias, %rd_off; ld.global.f32 %f_b, [%rd_ptr]; add.f32 %f_v, %f_v, %f_b;".into());
                }
                emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
                body.push("max.u32 %r_bk, %r_bk, %r_key; add.u32 %r_e, %r_e, 1; bra L_gm; L_gme:".into());
            }
            RouterGroupScore::Top2 => {
                body.push("mov.u32 %r_bk, 0; mov.f32 %f_bv, 0f00000000; mov.u32 %r_ok, 0; mov.f32 %f_ov, 0f00000000;".into());
                body.push("L_gm: setp.ge.u32 %p_d, %r_e, %r_gend; @%p_d bra L_gme;".into());
                body.push("mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_sc_row, %rd_off; ld.global.f32 %f_v, [%rd_ptr];".into());
                if opts.has_bias {
                    body.push("add.u64 %rd_ptr, %rd_bias, %rd_off; ld.global.f32 %f_b, [%rd_ptr]; add.f32 %f_v, %f_v, %f_b;".into());
                }
                emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
                body.push("setp.gt.u32 %p_gt, %r_key, %r_bk; setp.gt.u32 %p_lti, %r_key, %r_ok;".into());
                body.push("selp.u32 %r_oi, %r_bk, %r_key, %p_gt; selp.f32 %f_shfl, %f_bv, %f_v, %p_gt;".into());
                body.push("or.pred %p_eq, %p_gt, %p_lti; selp.u32 %r_ok, %r_oi, %r_ok, %p_eq; selp.f32 %f_ov, %f_shfl, %f_ov, %p_eq;".into());
                body.push("selp.u32 %r_bk, %r_key, %r_bk, %p_gt; selp.f32 %f_bv, %f_v, %f_bv, %p_gt;".into());
                body.push("add.u32 %r_e, %r_e, 1; bra L_gm; L_gme:".into());
                body.push("add.f32 %f_v, %f_bv, %f_ov;".into());
                emit_f32_order_key_u32(&mut body, "%r_bk", "%f_v");
            }
        }
        body.push("shl.b32 %r_soff, %r_g, 2; add.u32 %r_saddr, %r_gs_base, %r_soff; st.shared.u32 [%r_saddr], %r_bk;".into());
        body.push("mov.u32 %r_oi, 0; add.u32 %r_saddr, %r_gk_base, %r_soff; st.shared.u32 [%r_saddr], %r_oi;".into());
        body.push(format!(
            "sub.u32 %r_p, {}, %r_g; setp.le.u32 %p_d, %r_p, {stride}; @%p_d bra L_gse; add.u32 %r_g, %r_g, {stride}; bra L_gs; L_gse:",
            opts.expert_groups
        ));
        body.push("bar.sync 0;".into());

        // Step G2: thread 0 selects top `groups_per_token` groups (lowest group index on ties)
        // using strictly data-independent shared-memory addresses and branchless updates.
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_gt_done;".into());
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_gt: setp.ge.u32 %p_d, %r_k, {}; @%p_d bra L_gt_done;", opts.groups_per_token));
        body.push("mov.u32 %r_bk, 0; mov.u32 %r_bi, 0xffffffff; mov.u32 %r_g, 0;".into());
        body.push(format!("L_gti: setp.ge.u32 %p_d, %r_g, {}; @%p_d bra L_gtie;", opts.expert_groups));
        body.push("shl.b32 %r_soff, %r_g, 2; add.u32 %r_saddr, %r_gk_base, %r_soff; ld.shared.u32 %r_oi, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_gs_base, %r_soff; ld.shared.u32 %r_key, [%r_saddr];".into());
        body.push("setp.eq.u32 %p_eq, %r_oi, 0; selp.u32 %r_key, %r_key, 0, %p_eq;".into());
        body.push("setp.gt.u32 %p_gt, %r_key, %r_bk; setp.eq.u32 %p_eq, %r_key, %r_bk; setp.lt.u32 %p_lti, %r_g, %r_bi;".into());
        body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_gt, %p_gt, %p_eq;".into());
        body.push("selp.u32 %r_bk, %r_key, %r_bk, %p_gt; selp.u32 %r_bi, %r_g, %r_bi, %p_gt;".into());
        body.push("add.u32 %r_g, %r_g, 1; bra L_gti; L_gtie:".into());
        body.push("mov.u32 %r_g, 0;".into());
        body.push(format!("L_gtw: setp.ge.u32 %p_d, %r_g, {}; @%p_d bra L_gtn;", opts.expert_groups));
        body.push("shl.b32 %r_soff, %r_g, 2; add.u32 %r_saddr, %r_gk_base, %r_soff; ld.shared.u32 %r_oi, [%r_saddr];".into());
        body.push("setp.eq.u32 %p_eq, %r_g, %r_bi; selp.u32 %r_oi, 1, %r_oi, %p_eq; st.shared.u32 [%r_saddr], %r_oi;".into());
        body.push("add.u32 %r_g, %r_g, 1; bra L_gtw;".into());
        body.push("L_gtn: add.u32 %r_k, %r_k, 1; bra L_gt; L_gt_done: bar.sync 0;".into());

        // Step G3: mask excluded experts in cached `%r_ck0..7` to `fill_key`.
        body.push("@!%p_cached bra L_gmask_done;".into());
        for i in 0..REG_CACHE {
            let base = i * stride;
            body.push(format!("add.u32 %r_e, %r_tid, {base};"));
            body.push("setp.lt.u32 %p_d, %r_e, %r_E; @!%p_d bra L_gmask_done;".into());
            body.push(format!(
                "div.u32 %r_g, %r_e, %r_P; min.u32 %r_g, %r_g, {}; shl.b32 %r_soff, %r_g, 2; add.u32 %r_saddr, %r_gk_base, %r_soff; ld.shared.u32 %r_oi, [%r_saddr];",
                opts.expert_groups - 1
            ));
            body.push(format!("setp.ne.u32 %p_eq, %r_oi, 0; selp.u32 %r_ck{i}, %r_ck{i}, 0x{fill_key:08x}, %p_eq;"));
        }
        body.push("L_gmask_done:".into());
    } else if !ping_pong && warps > 1 && is_softmax {
        // Without ping-pong, bank 0 reuses Pass 1/2 scratch at offset 0.
        body.push("bar.sync 0;".into());
    }

    // Pass 4: O(E*K) deterministic top-K selection carrying `(key, idx, payload)` across
    // all warps in parallel with single-barrier ping-pong reduction.
    if use_warp0_regs {
        body.push(format!(
            "mov.u32 %r_my_idx, 0; mov.f32 %f_my_val, {};",
            if renormalize_from_logits { "0fff800000" } else { "0f00000000" }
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
    let (scan_sel_reg, scan_pay_reg) = if opts.has_bias {
        body.push("add.u64 %rd_ptr, %rd_bias, %rd_off; ld.global.f32 %f_b, [%rd_ptr]; add.f32 %f_sel, %f_v, %f_b;".into());
        ("%f_sel", if opts.bias_in_weights { "%f_sel" } else { "%f_v" })
    } else {
        ("%f_v", "%f_v")
    };
    emit_f32_order_key_u32(&mut body, "%r_key", scan_sel_reg);
    if has_groups {
        body.push(format!(
            "div.u32 %r_g, %r_e, %r_P; min.u32 %r_g, %r_g, {}; shl.b32 %r_soff, %r_g, 2; add.u32 %r_saddr, %r_gk_base, %r_soff; ld.shared.u32 %r_oi, [%r_saddr];",
            opts.expert_groups - 1
        ));
        body.push(format!("setp.ne.u32 %p_eq, %r_oi, 0; selp.u32 %r_key, %r_key, 0x{fill_key:08x}, %p_eq;"));
    }
    body.push("@!%p_has_prev bra L_elig_ok;".into());
    body.push("setp.lt.u32 %p_elig, %r_key, %r_prev_key; setp.eq.u32 %p_eq, %r_key, %r_prev_key; setp.gt.u32 %p_lti, %r_e, %r_prev_idx;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_elig, %p_elig, %p_eq; @!%p_elig bra L_scann;".into());
    body.push("L_elig_ok:".into());
    body.push("setp.gt.u32 %p_gt, %r_key, %r_bk; setp.eq.u32 %p_eq, %r_key, %r_bk; setp.lt.u32 %p_lti, %r_e, %r_bi;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti; or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push(format!("selp.u32 %r_bk, %r_key, %r_bk, %p_gt; selp.u32 %r_bi, %r_e, %r_bi, %p_gt; selp.f32 %f_bv, {scan_pay_reg}, %f_bv, %p_gt;"));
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

    // On the uncached global path (`E > 8 * stride`) with softmax renormalization, reload the raw
    // logit for the single winning expert on the thread recording slot `k` (zero work when cached).
    if renormalize_from_logits {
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
    if spec.emit_counts && !use_warp0_regs {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cnt_done;".into());
        body.push("setp.lt.u32 %p_lti, %r_bi, %r_E; @!%p_lti bra L_cnt_done;".into());
        body.push("mul.wide.u32 %rd_off, %r_bi, 4; add.u64 %rd_ptr, %rd_cnt, %rd_off; red.global.add.u32 [%rd_ptr], 1;".into());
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

    // Pass 5: write chosen indices & weights (Warp-0 parallel renorm + coalesced stores + parallel
    // atomic expert counts for `top_k <= 32`).
    let pass5_exit = if multi_row { "L_row_next" } else { "L_exit" };
    body.push("L_pass5:".into());
    if use_warp0_regs {
        body.push(format!("setp.ge.u32 %p_oob, %r_tid, 32; @%p_oob bra {pass5_exit};"));
        emit_warp_pass5(&mut body, "%r_tid", false);
    } else {
        body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra {pass5_exit};"));
        if renormalize_from_logits {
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
        } else if renormalize_linear {
            body.push("mov.f32 %f_rsum, 0f00000000; mov.u32 %r_k, 0;".into());
            body.push(format!("L_ke: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra L_kee;"));
            body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_cv_base, %r_soff; ld.shared.f32 %f_v, [%r_saddr];".into());
            body.push("add.f32 %f_rsum, %f_rsum, %f_v; add.u32 %r_k, %r_k, 1; bra L_ke; L_kee:".into());
            if weps != 0.0 {
                body.push(format!("add.f32 %f_rsum, %f_rsum, 0f{:08x};", opts.weight_sum_epsilon_bits));
            }
            if wmin != 0.0 {
                body.push(format!("max.f32 %f_rsum, %f_rsum, 0f{:08x};", opts.weight_sum_min_bits));
            }
            if !spec.accurate {
                body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum;".into());
            }
        }
        let lanes = results_per_store(top_k, ReductionIoDType::F32);
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_kw: setp.ge.u32 %p_d, %r_k, {top_k}; @%p_d bra {pass5_exit};"));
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
    if multi_row {
        body.push("L_row_next: bar.sync 0;".into());
        body.push(format!("add.u32 %r_rslot, %r_rslot, 1; setp.lt.u32 %p_d, %r_rslot, {warps}; @%p_d bra L_row_loop;"));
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
    let target_threads = (facts.resident_threads / 2).min(1024);
    let by_threads = (target_threads / plan.threads_per_block).max(1);

    // Derive register-hoisted & direct-global-table eligibility from hardware register budgets:
    // CTA-uniform table/weight loads keep route pointers in uniform registers on Hopper/Blackwell,
    // and in-place word-by-word unpacking avoids keeping a full `v_vec[8]` live beside `acc_vec`.
    let eff_resident = plan
        .threads_per_block
        .saturating_mul(by_threads.min(8))
        .max(facts.resident_threads / 4)
        .max(1);
    let hoist_reg_budget = (facts.block_registers / eff_resident)
        .min(facts.thread_registers)
        & !7;
    let hoist_base_regs = 24 + vlen + 2 * u32::from(!is_dot && spec.has_initial);
    let hoist_per_route_regs = 2 + u32::from(is_dot || spec.has_weights);
    let hoist_fits = routes <= 16
        && hoist_base_regs.saturating_add(routes.saturating_mul(hoist_per_route_regs))
            <= hoist_reg_budget.max(64);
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
        routes.saturating_mul(hoist_per_route_regs)
    } else {
        0
    };
    let live_regs = (32
        + vlen
        + 2 * u32::from(!is_dot && spec.has_initial)
        + route_regs
        + (batch_routes as u32) * 4)
        .min(facts.thread_registers);
    let reg_stride = row_alloc_regs_per_thread(live_regs).max(8);
    let by_regs = (facts.block_registers
        / plan.threads_per_block.saturating_mul(reg_stride).max(1))
        .max(1);
    let by_smem = facts
        .max_smem_bytes
        .checked_div(smem_bytes)
        .map_or(by_threads, |v| v.max(1));
    let min_cta_per_sm = by_threads.min(by_smem).min(by_regs).clamp(1, 8);
    let max_grid = facts
        .multiprocessors
        .saturating_mul(min_cta_per_sm)
        .saturating_mul(4)
        .clamp(256, 65_535);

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
        spec.target_sm,
        legalize_dtype,
        plan.threads_per_block,
        cfg.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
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

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 4 zero-atomic persistent batched routed gather kernel".into());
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
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    if smem_bytes > 0 {
        body.push("mov.u64 %rd_smem_tmp, smem_g; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        if !direct_routes {
            body.push(format!("add.u32 %r_tbl_base, %r_smem_base, {tbl_off};"));
            body.push(format!("add.u32 %r_wgt_base, %r_smem_base, {wgt_off};"));
        }
    }
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    if !is_dot {
        body.push(format!("mul.wide.u32 %rd_out_d_bytes, %r_cols, {out_elem_bytes};"));
    }

    // Hoist CTA-uniform 16B vector alignment check ONCE outside the persistent row loop:
    // if base pointers and row byte strides are aligned, every row `t` is aligned.
    body.push("or.b64 %rd_or_ptrs, %rd_src, %rd_d_bytes;".into());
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
    body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
    body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());

    // Persistent grid-stride token loop: eliminates hundreds of thousands of tiny 1-row CTAs.
    body.push("mov.u32 %r_t, %ctaid.x; mov.u32 %r_gstride, %nctaid.x;".into());
    body.push("L_row_loop: setp.ge.u32 %p_oob, %r_t, %r_T; @%p_oob bra L_exit;".into());
    body.push(format!("mul.wide.u32 %rd_row_off, %r_t, {};", routes * 4));

    if direct_routes {
        // Direct CTA-uniform global loads of `table[t, 0..routes]` (+ optional `weights[t, 0..routes]`):
        // zero SMEM staging and zero pre-loop `bar.sync 0`.
        body.push("add.u64 %rd_tbl_row, %rd_tbl, %rd_row_off;".into());
        if unrolled_sum && spec.has_weights {
            body.push("add.u64 %rd_w_row, %rd_w, %rd_row_off;".into());
        }
        for k in 0..routes {
            let k_off = k * 4;
            body.push(format!("ld.global.u32 %r_idx, [%rd_tbl_row + {k_off}];"));
            body.push(format!(
                "setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv{k}, %p_neg, %p_hi;"
            ));
            body.push(format!("selp.u32 %r_idx, 0, %r_idx, %p_inv{k};"));
            body.push("cvt.u64.u32 %rd_tmp, %r_idx; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
            body.push(format!("add.u64 %rd_src{k}, %rd_src, %rd_tmp;"));
            if unrolled_sum && spec.has_weights {
                body.push(format!("ld.global.f32 %f_rw{k}, [%rd_w_row + {k_off}];"));
            }
        }
    } else {
        // High-route SMEM staging (`routes > 16` or tight scratch).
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
    }

    let emit_load_checked_route_row = |body: &mut Vec<String>, skip_lbl: &str| {
        body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; ld.shared.u32 %r_idx, [%r_saddr];".into());
        body.push("setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv, %p_neg, %p_hi;".into());
        body.push(format!("@%p_inv bra {skip_lbl};"));
        body.push("cvt.u64.u32 %rd_tmp, %r_idx; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes; add.u64 %rd_src_row, %rd_src, %rd_tmp;".into());
    };

    // Emits a single predicated 128-bit load for route `k` into bank `slot` (`%b_g{slot}_0..3` or `%f_g{slot}_0..3`).
    let emit_batched_v4_load = |body: &mut Vec<String>, slot: usize, k: u32| {
        body.push(format!("add.u64 %rd_ptr2, %rd_src{k}, %rd_coff;"));
        match spec.io_dtype {
            ReductionIoDType::F32 => {
                body.push(format!(
                    "@!%p_inv{k} ld.global.v4.f32 {{%f_g{slot}_0, %f_g{slot}_1, %f_g{slot}_2, %f_g{slot}_3}}, [%rd_ptr2];"
                ));
            }
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                body.push(format!(
                    "@!%p_inv{k} ld.global.v4.b32 {{%b_g{slot}_0, %b_g{slot}_1, %b_g{slot}_2, %b_g{slot}_3}}, [%rd_ptr2];"
                ));
            }
        }
    };

    let cvt_16 = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
        "cvt.f32.bf16"
    } else {
        "cvt.f32.f16"
    };

    if !is_dot {
        body.push("cvt.u64.u32 %rd_out_row_off, %r_t; mul.lo.u64 %rd_out_row_off, %rd_out_row_off, %rd_out_d_bytes;".into());
        body.push("add.u64 %rd_out_row, %rd_out, %rd_out_row_off;".into());
        if spec.has_initial {
            body.push("add.u64 %rd_init_row, %rd_init, %rd_out_row_off;".into());
        }

        // Coalesced 128-bit `v4` full-row loop (`8` BF16/F16 or `4` F32 columns per iteration) in
        // exact `0..routes` order + post-sum `initial` add (bit-exact with scalar fallback).
        body.push("@!%p_vec bra L_gc_init;".into());
        body.push("mul.wide.u32 %rd_coff, %r_tid, 16;".into());
        body.push("L_gc_vec: setp.ge.u64 %p_done, %rd_coff, %rd_d_bytes; @%p_done bra L_row_next;".into());
        for &ar in &acc_vec[..vlen] {
            body.push(format!("mov.f32 {ar}, 0f00000000;"));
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
                    body.push(format!("@%p_inv{k} bra L_gcv_sk_{k};"));
                    match spec.io_dtype {
                        ReductionIoDType::F32 => {
                            for (w, &ar) in acc_vec.iter().take(4).enumerate() {
                                if spec.has_weights {
                                    body.push(format!("fma.rn.f32 {ar}, %f_g{slot}_{w}, %f_rw{k}, {ar};"));
                                } else {
                                    body.push(format!("add.f32 {ar}, {ar}, %f_g{slot}_{w};"));
                                }
                            }
                        }
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            for (w, &[a0, a1]) in acc_vec.as_chunks::<2>().0.iter().enumerate() {
                                body.push(format!(
                                    "mov.b32 {{%h0, %h1}}, %b_g{slot}_{w}; {cvt_16} %f_v0, %h0; {cvt_16} %f_v1, %h1;"
                                ));
                                if spec.has_weights {
                                    body.push(format!(
                                        "fma.rn.f32 {a0}, %f_v0, %f_rw{k}, {a0}; fma.rn.f32 {a1}, %f_v1, %f_rw{k}, {a1};"
                                    ));
                                } else {
                                    body.push(format!(
                                        "add.f32 {a0}, {a0}, %f_v0; add.f32 {a1}, {a1}, %f_v1;"
                                    ));
                                }
                            }
                        }
                    }
                    body.push(format!("L_gcv_sk_{k}:"));
                }
                k0 += b as u32;
            }
        } else {
            body.push("mov.u32 %r_k, 0;".into());
            body.push(format!("L_gkv: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_gkve;"));
            emit_load_checked_route_row(&mut body, "L_gkvn");
            if spec.has_weights {
                body.push("add.u32 %r_saddr, %r_wgt_base, %r_soff; ld.shared.f32 %f_w, [%r_saddr];".into());
            }
            emit_vec_global_load_matching(
                &mut body, &v_vec[..vlen], "%rd_src_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, spec.io_dtype,
            );
            for (&ar, &vr) in acc_vec[..vlen].iter().zip(&v_vec[..vlen]) {
                if spec.has_weights {
                    body.push(format!("fma.rn.f32 {ar}, {vr}, %f_w, {ar};"));
                } else {
                    body.push(format!("add.f32 {ar}, {ar}, {vr};"));
                }
            }
            body.push("L_gkvn: add.u32 %r_k, %r_k, 1; bra L_gkv; L_gkve:".into());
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
                body.push(format!("add.f32 {ar}, {ar}, {vr};"));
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
        body.push(format!("add.u64 %rd_coff, %rd_coff, {vstride_bytes}; bra L_gc_vec;"));

        // Scalar fallback for unaligned pointers or non-multiple-of-16B row strides.
        let stride_in_bytes = u64::from(stride) * u64::from(elem_bytes);
        let stride_out_bytes = u64::from(stride) * u64::from(out_elem_bytes);
        body.push(format!("L_gc_init: mul.wide.u32 %rd_coff, %r_tid, {elem_bytes};"));
        body.push(format!("mul.wide.u32 %rd_out_coff, %r_tid, {out_elem_bytes};"));
        body.push("L_gc: setp.ge.u64 %p_done, %rd_coff, %rd_d_bytes; @%p_done bra L_row_next;".into());
        body.push("mov.f32 %f_acc, 0f00000000;".into());
        if unrolled_sum {
            for k in 0..routes {
                body.push(format!("@%p_inv{k} bra L_gcs_sk_{k};"));
                body.push(format!("add.u64 %rd_ptr, %rd_src{k}, %rd_coff;"));
                emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
                if spec.has_weights {
                    body.push(format!("fma.rn.f32 %f_acc, %f_v, %f_rw{k}, %f_acc;"));
                } else {
                    body.push("add.f32 %f_acc, %f_acc, %f_v;".into());
                }
                body.push(format!("L_gcs_sk_{k}:"));
            }
        } else {
            body.push("mov.u32 %r_k, 0;".into());
            body.push(format!("L_gk: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_gke;"));
            emit_load_checked_route_row(&mut body, "L_gkn");
            body.push("add.u64 %rd_ptr, %rd_src_row, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            if spec.has_weights {
                body.push("add.u32 %r_saddr, %r_wgt_base, %r_soff; ld.shared.f32 %f_w, [%r_saddr];".into());
                body.push("fma.rn.f32 %f_acc, %f_v, %f_w, %f_acc;".into());
            } else {
                body.push("add.f32 %f_acc, %f_acc, %f_v;".into());
            }
            body.push("L_gkn: add.u32 %r_k, %r_k, 1; bra L_gk; L_gke:".into());
        }
        if spec.has_initial {
            body.push("add.u64 %rd_ptr, %rd_init_row, %rd_out_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.out_dtype);
            body.push("add.f32 %f_acc, %f_acc, %f_v;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_out_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.out_dtype);
        body.push(format!(
            "add.u64 %rd_coff, %rd_coff, {stride_in_bytes}; add.u64 %rd_out_coff, %rd_out_coff, {stride_out_bytes}; bra L_gc;"
        ));
    } else {
        body.push("cvt.u64.u32 %rd_ag_row, %r_t; mul.lo.u64 %rd_ag_row, %rd_ag_row, %rd_d_bytes; add.u64 %rd_ag_row, %rd_ag, %rd_ag_row;".into());
        let emit_dot_scalar_chunks =
            |body: &mut Vec<String>, emit_elem: &mut dyn FnMut(&mut Vec<String>)| {
                body.push("L_dc: setp.ge.u64 %p_done, %rd_coff, %rd_d_bytes; @%p_done bra L_dce;".into());
                body.push("add.u64 %rd_chunk_end, %rd_coff, 16; mov.u64 %rd_eoff, %rd_coff;".into());
                body.push("L_dc_e: setp.ge.u64 %p_done, %rd_eoff, %rd_d_bytes; @%p_done bra L_dce;".into());
                body.push("setp.ge.u64 %p_done, %rd_eoff, %rd_chunk_end; @%p_done bra L_dc_next;".into());
                body.push("add.u64 %rd_ptr, %rd_ag_row, %rd_eoff;".into());
                emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr", spec.io_dtype);
                emit_elem(body);
                body.push(format!("add.u64 %rd_eoff, %rd_eoff, {elem_bytes}; bra L_dc_e;"));
                body.push(format!("L_dc_next: add.u64 %rd_coff, %rd_coff, {vstride_bytes}; bra L_dc; L_dce:"));
            };
        let load_dot_vec = |body: &mut Vec<String>, dsts: &[&str], base: &str| {
            emit_vec_global_load_matching(body, dsts, base, "%rd_coff", "%rd_ptr2", spec.io_dtype, spec.io_dtype);
        };
        if fused_dot {
            for k in 0..routes {
                body.push(format!("mov.f32 %f_acc{k}, 0f00000000;"));
            }
            body.push("mul.wide.u32 %rd_coff, %r_tid, 16;".into());
            body.push("@!%p_vec bra L_dc;".into());
            body.push("L_dc_vec: setp.ge.u64 %p_done, %rd_coff, %rd_d_bytes; @%p_done bra L_dce;".into());
            load_dot_vec(&mut body, &acc_vec[..vlen], "%rd_ag_row");
            let mut k0 = 0u32;
            while k0 < routes {
                let b = (routes - k0).min(batch_routes as u32) as usize;
                for slot in 0..b {
                    emit_batched_v4_load(&mut body, slot, k0 + slot as u32);
                }
                for slot in 0..b {
                    let k = k0 + slot as u32;
                    body.push(format!("@%p_inv{k} bra L_dcv_sk_{k};"));
                    match spec.io_dtype {
                        ReductionIoDType::F32 => {
                            for (w, &av) in acc_vec.iter().take(4).enumerate() {
                                body.push(format!("fma.rn.f32 %f_acc{k}, %f_g{slot}_{w}, {av}, %f_acc{k};"));
                            }
                        }
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            for (w, &[a0, a1]) in acc_vec.as_chunks::<2>().0.iter().enumerate() {
                                body.push(format!(
                                    "mov.b32 {{%h0, %h1}}, %b_g{slot}_{w}; {cvt_16} %f_v0, %h0; {cvt_16} %f_v1, %h1; fma.rn.f32 %f_acc{k}, %f_v0, {a0}, %f_acc{k}; fma.rn.f32 %f_acc{k}, %f_v1, {a1}, %f_acc{k};"
                                ));
                            }
                        }
                    }
                    body.push(format!("L_dcv_sk_{k}:"));
                }
                k0 += b as u32;
            }
            body.push(format!("add.u64 %rd_coff, %rd_coff, {vstride_bytes}; bra L_dc_vec;"));

            emit_dot_scalar_chunks(&mut body, &mut |body: &mut Vec<String>| {
                for k in 0..routes {
                    body.push(format!("@%p_inv{k} bra L_dc_sk_{k};"));
                    body.push(format!("add.u64 %rd_ptr, %rd_src{k}, %rd_eoff;"));
                    emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
                    body.push(format!("fma.rn.f32 %f_acc{k}, %f_v, %f_w, %f_acc{k};"));
                    body.push(format!("L_dc_sk_{k}:"));
                }
            });

            let warps = plan.warps_per_block;
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0;".into());
            for k in 0..routes {
                emit_warp_reduce_f32(&mut body, &format!("%f_acc{k}"), &format!("%f_acc{k}"), ReduceOp::Sum);
                if warps > 1 {
                    body.push(format!("@!%p_lane0 bra L_wred_{k};"));
                    body.push(format!("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff; st.shared.f32 [%r_saddr + {}], %f_acc{k};", k * warps * 4));
                    body.push(format!("L_wred_{k}:"));
                }
            }
            if warps > 1 {
                body.push("bar.sync 0;".into());
            }
            body.push(format!("setp.lt.u32 %p_t0, %r_tid, {routes}; @!%p_t0 bra L_row_next;"));
            body.push(format!("mul.wide.u32 %rd_tmp, %r_t, {}; add.u64 %rd_tmp, %rd_out, %rd_tmp;", routes * 4));
            body.push("mul.wide.u32 %rd_eoff, %r_tid, 4; add.u64 %rd_tmp, %rd_tmp, %rd_eoff;".into());
            if warps > 1 {
                body.push(format!("mul.lo.u32 %r_soff, %r_tid, {}; add.u32 %r_saddr, %r_smem_base, %r_soff;", warps * 4));
                body.push("mov.f32 %f_sum, 0f00000000;".into());
                for w in 0..warps {
                    body.push(format!("ld.shared.f32 %f_v, [%r_saddr + {}];", w * 4));
                    body.push("add.f32 %f_sum, %f_sum, %f_v;".into());
                }
            } else {
                body.push("mov.f32 %f_sum, %f_acc0;".into());
                for k in 1..routes {
                    body.push(format!("setp.eq.u32 %p_lane0, %r_tid, {k}; selp.f32 %f_sum, %f_acc{k}, %f_sum, %p_lane0;"));
                }
            }
            body.push("st.global.f32 [%rd_tmp], %f_sum;".into());
        } else {
            body.push("mov.u32 %r_k, 0;".into());
            body.push(format!("L_dk: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_dke;"));
            body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; ld.shared.u32 %r_idx, [%r_saddr];".into());
            body.push("setp.ge.u32 %p_neg, %r_idx, 0x80000000; setp.ge.u32 %p_hi, %r_idx, %r_src_rows; or.pred %p_inv, %p_neg, %p_hi;".into());
            body.push("mov.f32 %f_sum, 0f00000000; @!%p_inv bra L_dk_sum; bar.sync 0; bra L_dk_store; L_dk_sum:".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_idx; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes; add.u64 %rd_src_row, %rd_src, %rd_tmp;".into());
            body.push("mov.f32 %f_acc, 0f00000000; mul.wide.u32 %rd_coff, %r_tid, 16;".into());
            body.push("@!%p_vec bra L_dc;".into());
            body.push("L_dc_vec: setp.ge.u64 %p_done, %rd_coff, %rd_d_bytes; @%p_done bra L_dce;".into());
            load_dot_vec(&mut body, &v_vec[..vlen], "%rd_src_row");
            load_dot_vec(&mut body, &acc_vec[..vlen], "%rd_ag_row");
            for (&vr, &ag_r) in v_vec[..vlen].iter().zip(&acc_vec[..vlen]) {
                body.push(format!("fma.rn.f32 %f_acc, {vr}, {ag_r}, %f_acc;"));
            }
            body.push(format!("add.u64 %rd_coff, %rd_coff, {vstride_bytes}; bra L_dc_vec;"));
            emit_dot_scalar_chunks(&mut body, &mut |body: &mut Vec<String>| {
                body.push("add.u64 %rd_ptr, %rd_src_row, %rd_eoff;".into());
                emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
                body.push("fma.rn.f32 %f_acc, %f_v, %f_w, %f_acc;".into());
            });
            emit_block_reduce_f32(&mut body, "%f_acc", "%f_sum", ReduceOp::Sum, plan.warps_per_block, 0, "gd_sum");
            if plan.warps_per_block == 1 {
                body.push("bar.sync 0;".into());
            }
            body.push("L_dk_store: setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_dkn;".into());
            body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff; st.shared.f32 [%r_saddr], %f_sum;".into());
            body.push("L_dkn: add.u32 %r_k, %r_k, 1; bra L_dk;".into());
            body.push("L_dke: setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_row_next;".into());

            let lanes = results_per_store(routes, ReductionIoDType::F32);
            body.push(format!("mul.wide.u32 %rd_tmp, %r_t, {}; add.u64 %rd_tmp, %rd_out, %rd_tmp; mov.u32 %r_k, 0;", routes * 4));
            body.push(format!("L_dw: setp.ge.u32 %p_kd, %r_k, {routes}; @%p_kd bra L_row_next;"));
            body.push("shl.b32 %r_soff, %r_k, 2; add.u32 %r_saddr, %r_tbl_base, %r_soff;".into());
            for i in 0..lanes {
                body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", 4 * i));
            }
            body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
            emit_results_store(&mut body, "%rd_ptr", lanes, ReductionIoDType::F32);
            body.push(format!("add.u32 %r_k, %r_k, {lanes}; bra L_dw;"));
        }
    }

    body.push("L_row_next:".into());
    if smem_bytes > 0 {
        body.push("bar.sync 0;".into());
    }
    // Check `remaining <= gstride` before advancing so `%r_t` can never wrap past `u32::MAX`.
    body.push("sub.u32 %r_idx, %r_T, %r_t; setp.le.u32 %p_oob, %r_idx, %r_gstride; @%p_oob bra L_exit;".into());
    body.push("add.u32 %r_t, %r_t, %r_gstride; bra L_row_loop;".into());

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

    finalize_planned_row_kernel(
        Emitter::GatherRow,
        facts,
        planned,
        kernel_name,
        (smem_bytes > 0).then(|| "smem_g".into()),
        reg_decls,
        body,
    )
}
