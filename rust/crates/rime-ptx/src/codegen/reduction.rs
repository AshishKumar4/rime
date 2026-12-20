//! Shared All-NVIDIA row/block reduction kernel emitter (`sm_80` through `sm_120a`).
//!
//! Unifies standalone whole-row reductions that cannot sit inside a contraction tile
//! (RMSNorm, LayerNorm, QK-norm, Gated-norm, Row-Softmax, Router logit normalization,
//! and fused post-norm FP8 quantization) into ONE certified PTX template across every
//! NVIDIA SM generation (`sm_80`/`sm_86`/`sm_89`, `sm_90a`, `sm_100a`/`sm_103a`, `sm_120a`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), Aeneas-clean parameter verification, and
//! strict `FastDefault` vs `Accurate` instruction isolation.

use rime_facts::TargetSm;

use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxModule, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, align_up, audit_kernel_ir,
};
use crate::codegen::legalize::{IsaLegalityError, IsaRequest, legalize_nvidia_request};

/// Reduction algorithm family handled by the shared row/block reduction emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReductionKind {
    /// `y = x * rsqrt(mean(x^2) + eps) * w` (RMSNorm / QK-norm / pre-norm).
    RmsNorm,
    /// `y = (x - mean(x)) * rsqrt(var(x) + eps) * w + b` (LayerNorm).
    LayerNorm,
    /// `y = exp(scale * (x - max(x))) / sum(exp(scale * (x - max(x))))` (Row Softmax / Router).
    RowSoftmax,
    /// Plain row sum reduction `y[row] = sum_c x[row, c]`.
    RowSum,
    /// Plain row max reduction `y[row] = max_c x[row, c]`.
    RowMax,
}

impl ReductionKind {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::RmsNorm => "rmsnorm",
            Self::LayerNorm => "layernorm",
            Self::RowSoftmax => "softmax",
            Self::RowSum => "rowsum",
            Self::RowMax => "rowmax",
        }
    }
}

/// Element I/O storage dtype for the reduction kernel (internal accumulation is always `f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReductionIoDType {
    F32,
    Bf16,
    F16,
}

impl ReductionIoDType {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
        }
    }

    pub const fn element_bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }

    pub const fn to_mma_dtype(self) -> MmaDType {
        match self {
            Self::F32 => MmaDType::Tf32,
            Self::Bf16 => MmaDType::Bf16,
            Self::F16 => MmaDType::F16,
        }
    }
}

/// Optional fused epilogue on normalized rows (retires standalone gated-norm and quantize kernels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReductionEpilogue {
    /// Write normalized/reduced output directly in `io_dtype`.
    Plain,
    /// Multiply output by SiLU-gated auxiliary tensor `y * silu(g)` (gated-norm / SwiGLU norm).
    SiluGate,
    /// Emit per-row absmax scale and quantized `f8e4m3` output alongside/instead of `io_dtype`.
    RowQuantizeFp8E4M3,
}

/// Complete specification for one shared row/block reduction kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReductionSpec {
    pub target_sm: TargetSm,
    pub kind: ReductionKind,
    pub io_dtype: ReductionIoDType,
    pub epilogue: ReductionEpilogue,
    pub has_weight: bool,
    pub has_bias: bool,
    pub has_residual: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

/// Pure stack-only validation error for reduction kernel configs (Kani & Aeneas clean).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionSpecError {
    InvalidThreadsPerBlock,
    ThreadsNotWarpMultiple,
    ThreadsExceedMax,
    WeightRequiresNorm,
    BiasRequiresLayerNorm,
    EpilogueUnsupportedForScalarReduction,
    Fp8QuantizeRequiresSm89OrNewer,
    Legalize(IsaLegalityError),
    AuditFailed,
}

/// Validated reduction launch layout derived deterministically from `ReductionSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReductionLayout {
    pub threads_per_block: u32,
    pub warps_per_block: u32,
    /// Shared memory bytes for cross-warp reduction scratch (`2 * warps * 4`, 128B-aligned).
    pub smem_bytes: u32,
}

const fn supports_fp8_cvt(sm: TargetSm) -> bool {
    crate::codegen::legalize::dtype_supported_on(sm, MmaDType::F8E4M3)
}

/// Certifies `spec` and derives exact warp/SMEM layout (pure safe sequential Rust, zero heap).
pub const fn validate_reduction_spec(
    spec: ReductionSpec,
) -> Result<ReductionLayout, ReductionSpecError> {
    if spec.threads_per_block == 0 {
        Err(ReductionSpecError::InvalidThreadsPerBlock)
    } else if !spec.threads_per_block.is_multiple_of(32) {
        Err(ReductionSpecError::ThreadsNotWarpMultiple)
    } else if spec.threads_per_block > 1024 {
        Err(ReductionSpecError::ThreadsExceedMax)
    } else if spec.has_weight
        && !matches!(spec.kind, ReductionKind::RmsNorm | ReductionKind::LayerNorm)
    {
        Err(ReductionSpecError::WeightRequiresNorm)
    } else if spec.has_bias && !matches!(spec.kind, ReductionKind::LayerNorm) {
        Err(ReductionSpecError::BiasRequiresLayerNorm)
    } else if matches!(spec.kind, ReductionKind::RowSum | ReductionKind::RowMax)
        && !matches!(spec.epilogue, ReductionEpilogue::Plain)
    {
        Err(ReductionSpecError::EpilogueUnsupportedForScalarReduction)
    } else if matches!(spec.epilogue, ReductionEpilogue::RowQuantizeFp8E4M3)
        && !supports_fp8_cvt(spec.target_sm)
    {
        Err(ReductionSpecError::Fp8QuantizeRequiresSm89OrNewer)
    } else {
        let warps = spec.threads_per_block / 32;
        // Two f32 reduction slots per warp (e.g. mean+var or max+sum) plus 128B alignment.
        let smem_bytes = align_up(warps * 2 * 4, 128);
        Ok(ReductionLayout {
            threads_per_block: spec.threads_per_block,
            warps_per_block: warps,
            smem_bytes,
        })
    }
}

fn emit_load_to_f32(body: &mut Vec<String>, dst_f32: &str, ptr_u64: &str, io_dtype: ReductionIoDType) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!("ld.global.f32 {dst_f32}, [{ptr_u64}];"));
        }
        ReductionIoDType::Bf16 => {
            body.push(format!("ld.global.u16 %uh0, [{ptr_u64}];"));
            body.push("cvt.u32.u16 %r_cvt, %uh0;".into());
            body.push("shl.b32 %r_cvt, %r_cvt, 16;".into());
            body.push(format!("mov.b32 {dst_f32}, %r_cvt;"));
        }
        ReductionIoDType::F16 => {
            body.push(format!("ld.global.b16 %h0, [{ptr_u64}];"));
            body.push(format!("cvt.f32.f16 {dst_f32}, %h0;"));
        }
    }
}

fn emit_store_from_f32(
    body: &mut Vec<String>,
    ptr_u64: &str,
    src_f32: &str,
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!("st.global.f32 [{ptr_u64}], {src_f32};"));
        }
        ReductionIoDType::Bf16 => {
            body.push(format!("cvt.rn.bf16.f32 %h0, {src_f32};"));
            body.push(format!("st.global.b16 [{ptr_u64}], %h0;"));
        }
        ReductionIoDType::F16 => {
            body.push(format!("cvt.rn.f16.f32 %h0, {src_f32};"));
            body.push(format!("st.global.b16 [{ptr_u64}], %h0;"));
        }
    }
}

/// Reduction operator + neutral identity for block-wide f32 warp-butterfly + SMEM reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockReduceOp {
    Sum,
    Max,
    MaxNonNeg,
}

impl BlockReduceOp {
    const fn inst(self) -> &'static str {
        match self {
            Self::Sum => "add.f32",
            Self::Max | Self::MaxNonNeg => "max.f32",
        }
    }

    const fn identity_hex(self) -> &'static str {
        match self {
            Self::Sum | Self::MaxNonNeg => "0f00000000",
            Self::Max => "0fff800000",
        }
    }
}

/// Emits warp-butterfly (`shfl.sync.bfly.b32`) + shared-memory cross-warp reduction of `val_reg`
/// into `out_reg` (broadcast to every thread in the CTA via SMEM slot `slot_offset`).
fn emit_block_reduce_f32(
    body: &mut Vec<String>,
    val_reg: &str,
    out_reg: &str,
    op: BlockReduceOp,
    warps: u32,
    slot_offset: u32,
    tag: &str,
) {
    let op_inst = op.inst();
    let identity_hex = op.identity_hex();
    body.push(format!("mov.f32 {out_reg}, {val_reg};"));
    for delta in [16u32, 8, 4, 2, 1] {
        body.push(format!("mov.b32 %b_shfl_in, {out_reg};"));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
        ));
        body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
        body.push(format!("{op_inst} {out_reg}, {out_reg}, %f_shfl;"));
    }
    if warps > 1 {
        body.push("setp.eq.u32 %p_lane0, %r_lane, 0;".into());
        body.push(format!("@!%p_lane0 bra L_{tag}_skip_smem_store;"));
        body.push(format!("mad.lo.u32 %r_soff, %r_warp, 4, {slot_offset};"));
        body.push("add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
        body.push(format!("st.shared.f32 [%r_saddr], {out_reg};"));
        body.push(format!("L_{tag}_skip_smem_store:"));
        body.push("bar.sync 0;".into());

        // Warp 0 reduces all `warps` partial values and writes final scalar to slot 0.
        body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
        body.push(format!("@!%p_w0 bra L_{tag}_after_w0;"));
        body.push(format!("setp.lt.u32 %p_inw, %r_lane, {warps};"));
        body.push(format!("mov.f32 %f_wacc, {identity_hex};"));
        body.push(format!("@!%p_inw bra L_{tag}_skip_wload;"));
        body.push(format!("mad.lo.u32 %r_soff, %r_lane, 4, {slot_offset};"));
        body.push("add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_wacc, [%r_saddr];".into());
        body.push(format!("L_{tag}_skip_wload:"));
        let warp_pow2 = warps.checked_next_power_of_two().unwrap_or(32);
        for delta in [16u32, 8, 4, 2, 1] {
            if delta < warp_pow2 {
                body.push("mov.b32 %b_shfl_in, %f_wacc;".into());
                body.push(format!(
                    "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
                ));
                body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
                body.push(format!("{op_inst} %f_wacc, %f_wacc, %f_shfl;"));
            }
        }
        body.push(format!("@!%p_lane0 bra L_{tag}_after_w0;"));
        body.push(format!("add.u32 %r_saddr, %r_smem_base, {slot_offset};"));
        body.push("st.shared.f32 [%r_saddr], %f_wacc;".into());
        body.push(format!("L_{tag}_after_w0:"));
        body.push("bar.sync 0;".into());
        body.push(format!("add.u32 %r_saddr, %r_smem_base, {slot_offset};"));
        body.push(format!("ld.shared.f32 {out_reg}, [%r_saddr];"));
        // Prevent WAR hazards when a subsequent block reduction (e.g. dynamic FP8 absmax)
        // reuses the same SMEM scratch slot before slower warps finish reading `out_reg`.
        body.push("bar.sync 0;".into());
    }
}

/// Emits one complete certified PTX row/block reduction kernel across ALL NVIDIA SMs.
pub fn emit_reduction_kernel(spec: ReductionSpec) -> Result<GeneratedKernel, ReductionSpecError> {
    let layout = validate_reduction_spec(spec)?;
    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: layout.smem_bytes,
        tmem_columns: 0,
        threads_per_block: layout.threads_per_block,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: spec.uses_pdl,
    };
    let plan = legalize_nvidia_request(legalize_req).map_err(ReductionSpecError::Legalize)?;

    let arch_tag = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let prec_tag = if spec.accurate { "acc" } else { "fast" };
    let epi_tag = match spec.epilogue {
        ReductionEpilogue::Plain => "plain",
        ReductionEpilogue::SiluGate => "silugate",
        ReductionEpilogue::RowQuantizeFp8E4M3 => "fp8q",
    };
    let kernel_name = format!(
        "rime_{}_{}_{}_{}_w{}_b{}_r{}{}_{}",
        spec.kind.tag(),
        spec.io_dtype.tag(),
        epi_tag,
        prec_tag,
        u8::from(spec.has_weight),
        u8::from(spec.has_bias),
        u8::from(spec.has_residual),
        if spec.uses_pdl { "_pdl" } else { "" },
        arch_tag,
    );

    let mut params = vec![
        PtxParam {
            name: "p_x".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        },
        PtxParam {
            name: "p_out".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        },
    ];
    if spec.has_weight {
        params.push(PtxParam {
            name: "p_w".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
    }
    if spec.has_bias {
        params.push(PtxParam {
            name: "p_b".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
    }
    if spec.has_residual {
        params.push(PtxParam {
            name: "p_res".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
    }
    if matches!(spec.epilogue, ReductionEpilogue::SiluGate) {
        params.push(PtxParam {
            name: "p_gate".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
    }
    if matches!(spec.epilogue, ReductionEpilogue::RowQuantizeFp8E4M3) {
        params.push(PtxParam {
            name: "p_scale_out".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
    }
    params.push(PtxParam {
        name: "p_rows".into(),
        kind: PtxParamKind::Scalar(PtxType::U32),
    });
    params.push(PtxParam {
        name: "p_cols".into(),
        kind: PtxParamKind::Scalar(PtxType::U32),
    });
    params.push(PtxParam {
        name: "p_eps_or_scale".into(),
        kind: PtxParamKind::Scalar(PtxType::F32),
    });

    let elem_bytes = spec.io_dtype.element_bytes();
    let has_fp8_quant = matches!(spec.epilogue, ReductionEpilogue::RowQuantizeFp8E4M3);
    // Helper closure for loading x[row, col] (+ optional residual).
    let emit_load_x = |body: &mut Vec<String>, dst: &str| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_load_to_f32(body, dst, "%rd_ptr", spec.io_dtype);
        if spec.has_residual {
            body.push("add.u64 %rd_rptr, %rd_res_row, %rd_coff;".into());
            emit_load_to_f32(body, "%f_res", "%rd_rptr", spec.io_dtype);
            body.push(format!("add.f32 {dst}, {dst}, %f_res;"));
        }
    };
    let mut body: Vec<String> = Vec::with_capacity(256);
    body.push("// Shared All-NVIDIA Rime row/block reduction kernel".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x];".into());
    body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w];".into());
        body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if spec.has_bias {
        body.push("ld.param.u64 %rd_b, [p_b];".into());
        body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if spec.has_residual {
        body.push("ld.param.u64 %rd_res, [p_res];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if matches!(spec.epilogue, ReductionEpilogue::SiluGate) {
        body.push("ld.param.u64 %rd_gate, [p_gate];".into());
        body.push("cvta.to.global.u64 %rd_gate, %rd_gate;".into());
    }
    if matches!(spec.epilogue, ReductionEpilogue::RowQuantizeFp8E4M3) {
        body.push("ld.param.u64 %rd_scale_out, [p_scale_out];".into());
        body.push("cvta.to.global.u64 %rd_scale_out, %rd_scale_out;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("ld.param.f32 %f_param, [p_eps_or_scale];".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows;".into());
    body.push("@%p_oob bra L_exit;".into());
    if !matches!(spec.kind, ReductionKind::RowSum | ReductionKind::RowMax) {
        body.push("setp.eq.u32 %p_oob, %r_cols, 0;".into());
        body.push("@%p_oob bra L_exit;".into());
    }
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_reduce;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());

    // Compute row byte offset: row * cols * elem_bytes
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push("add.u64 %rd_x_row, %rd_x, %rd_row_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
    if spec.has_residual {
        body.push("add.u64 %rd_res_row, %rd_res, %rd_row_off;".into());
    }
    if matches!(spec.epilogue, ReductionEpilogue::SiluGate) {
        body.push("add.u64 %rd_gate_row, %rd_gate, %rd_row_off;".into());
    }
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());

    let stride = layout.threads_per_block;
    let slot_b = layout.warps_per_block * 4;

    // For `RowQuantizeFp8E4M3`, compute dynamic per-row absmax scale `max(|y|) / 448.0` and write
    // `scale_out[row]` before quantizing, rather than reading an uninitialized output buffer.
    let emit_fp8_dynamic_scale =
        |body: &mut Vec<String>,
         tag: &str,
         emit_normalized_val: &dyn Fn(&mut Vec<String>)| {
            body.push("mov.f32 %f_absmax, 0f00000000;".into());
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push(format!("L_{tag}_fp8_absmax:"));
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push(format!("@%p_done bra L_{tag}_fp8_absmax_end;"));
            emit_normalized_val(body);
            body.push("abs.f32 %f_aval, %f_val;".into());
            body.push("max.f32 %f_absmax, %f_absmax, %f_aval;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push(format!("bra L_{tag}_fp8_absmax;"));
            body.push(format!("L_{tag}_fp8_absmax_end:"));
            emit_block_reduce_f32(
                body,
                "%f_absmax",
                "%f_row_absmax",
                BlockReduceOp::MaxNonNeg,
                layout.warps_per_block,
                0,
                &format!("{tag}_fp8"),
            );
            // FP8 E4M3 max finite value is 448.0 (0f43e00000); guard empty/zero rows with 1e-12 (0f2b8cbccc).
            body.push("max.f32 %f_row_absmax, %f_row_absmax, 0f2b8cbccc;".into());
            if spec.accurate {
                body.push("div.rn.f32 %f_scale_val, %f_row_absmax, 0f43e00000;".into());
                body.push("div.rn.f32 %f_qscale, 0f43e00000, %f_row_absmax;".into());
            } else {
                // 1 / 448.0 = 0.002232142857... = 0f3b124925
                body.push("mul.f32 %f_scale_val, %f_row_absmax, 0f3b124925;".into());
                body.push("rcp.approx.ftz.f32 %f_qscale, %f_scale_val;".into());
            }
            body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
            body.push(format!("@!%p_t0 bra L_{tag}_fp8_after_scale_store;"));
            body.push("mul.wide.u32 %rd_row_out_off, %r_row, 4;".into());
            body.push("add.u64 %rd_optr, %rd_scale_out, %rd_row_out_off;".into());
            body.push("st.global.f32 [%rd_optr], %f_scale_val;".into());
            body.push(format!("L_{tag}_fp8_after_scale_store:"));
        };

    match spec.kind {
        ReductionKind::RmsNorm => {
            body.push("mov.f32 %f_acc0, 0f00000000;".into());
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_pass1:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_pass1_end;".into());
            emit_load_x(&mut body, "%f_val");
            body.push("fma.rn.f32 %f_acc0, %f_val, %f_val, %f_acc0;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_pass1;".into());
            body.push("L_pass1_end:".into());

            emit_block_reduce_f32(
                &mut body,
                "%f_acc0",
                "%f_sumsq",
                BlockReduceOp::Sum,
                layout.warps_per_block,
                0,
                "rms",
            );
            if spec.accurate {
                body.push("div.rn.f32 %f_mean, %f_sumsq, %f_cols;".into());
                body.push("add.f32 %f_mean, %f_mean, %f_param;".into());
                body.push("sqrt.rn.f32 %f_std, %f_mean;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
                body.push("fma.rn.f32 %f_mean, %f_sumsq, %f_inv_cols, %f_param;".into());
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_mean;".into());
            }

            let emit_rms_norm_val = |body: &mut Vec<String>| {
                emit_load_x(body, "%f_val");
                body.push("mul.f32 %f_val, %f_val, %f_inv;".into());
                if spec.has_weight {
                    body.push("add.u64 %rd_wptr, %rd_w, %rd_coff;".into());
                    emit_load_to_f32(body, "%f_w", "%rd_wptr", spec.io_dtype);
                    body.push("mul.f32 %f_val, %f_val, %f_w;".into());
                }
            };
            if has_fp8_quant {
                emit_fp8_dynamic_scale(&mut body, "rms", &emit_rms_norm_val);
            }

            // Final pass: normalize (+ optional weight / SiLU gate / dynamic FP8 quantize) and store.
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_pass2:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_exit;".into());
            emit_rms_norm_val(&mut body);
            emit_epilogue_and_store(&mut body, spec, "%f_val", "%rd_out_row", "%rd_coff");
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_pass2;".into());
        }
        ReductionKind::LayerNorm => {
            if spec.accurate {
                // Accurate two-pass centered variance `E[(x - mean)^2]` avoids catastrophic
                // cancellation in `E[x^2] - E[x]^2` when `|mean| >> std`.
                body.push("mov.f32 %f_acc0, 0f00000000;".into());
                body.push("mov.u32 %r_col, %r_tid;".into());
                body.push("L_ln_mean:".into());
                body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
                body.push("@%p_done bra L_ln_mean_end;".into());
                emit_load_x(&mut body, "%f_val");
                body.push("add.f32 %f_acc0, %f_acc0, %f_val;".into());
                body.push(format!("add.u32 %r_col, %r_col, {stride};"));
                body.push("bra L_ln_mean;".into());
                body.push("L_ln_mean_end:".into());

                emit_block_reduce_f32(
                    &mut body,
                    "%f_acc0",
                    "%f_sum",
                    BlockReduceOp::Sum,
                    layout.warps_per_block,
                    0,
                    "ln_sum",
                );
                body.push("div.rn.f32 %f_mean, %f_sum, %f_cols;".into());

                body.push("mov.f32 %f_acc1, 0f00000000;".into());
                body.push("mov.u32 %r_col, %r_tid;".into());
                body.push("L_ln_var:".into());
                body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
                body.push("@%p_done bra L_ln_var_end;".into());
                emit_load_x(&mut body, "%f_val");
                body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
                body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
                body.push(format!("add.u32 %r_col, %r_col, {stride};"));
                body.push("bra L_ln_var;".into());
                body.push("L_ln_var_end:".into());

                emit_block_reduce_f32(
                    &mut body,
                    "%f_acc1",
                    "%f_sumsq",
                    BlockReduceOp::Sum,
                    layout.warps_per_block,
                    slot_b,
                    "ln_sq",
                );
                body.push("div.rn.f32 %f_var, %f_sumsq, %f_cols;".into());
                body.push("add.f32 %f_var, %f_var, %f_param;".into());
                body.push("sqrt.rn.f32 %f_std, %f_var;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
            } else {
                body.push("mov.f32 %f_acc0, 0f00000000;".into());
                body.push("mov.f32 %f_acc1, 0f00000000;".into());
                body.push("mov.u32 %r_col, %r_tid;".into());
                body.push("L_ln_p1:".into());
                body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
                body.push("@%p_done bra L_ln_p1_end;".into());
                emit_load_x(&mut body, "%f_val");
                body.push("add.f32 %f_acc0, %f_acc0, %f_val;".into());
                body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
                body.push(format!("add.u32 %r_col, %r_col, {stride};"));
                body.push("bra L_ln_p1;".into());
                body.push("L_ln_p1_end:".into());

                emit_block_reduce_f32(
                    &mut body,
                    "%f_acc0",
                    "%f_sum",
                    BlockReduceOp::Sum,
                    layout.warps_per_block,
                    0,
                    "ln_sum",
                );
                emit_block_reduce_f32(
                    &mut body,
                    "%f_acc1",
                    "%f_sumsq",
                    BlockReduceOp::Sum,
                    layout.warps_per_block,
                    slot_b,
                    "ln_sq",
                );
                body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
                body.push("mul.f32 %f_mean, %f_sum, %f_inv_cols;".into());
                body.push("mul.f32 %f_ex2, %f_sumsq, %f_inv_cols;".into());
                body.push("neg.f32 %f_neg_m, %f_mean;".into());
                body.push("fma.rn.f32 %f_var, %f_neg_m, %f_mean, %f_ex2;".into());
                body.push("max.f32 %f_var, %f_var, 0f00000000;".into());
                body.push("add.f32 %f_var, %f_var, %f_param;".into());
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_var;".into());
            }

            let emit_ln_norm_val = |body: &mut Vec<String>| {
                emit_load_x(body, "%f_val");
                body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
                body.push("mul.f32 %f_val, %f_val, %f_inv;".into());
                if spec.has_weight {
                    body.push("add.u64 %rd_wptr, %rd_w, %rd_coff;".into());
                    emit_load_to_f32(body, "%f_w", "%rd_wptr", spec.io_dtype);
                    body.push("mul.f32 %f_val, %f_val, %f_w;".into());
                }
                if spec.has_bias {
                    body.push("add.u64 %rd_bptr, %rd_b, %rd_coff;".into());
                    emit_load_to_f32(body, "%f_b", "%rd_bptr", spec.io_dtype);
                    body.push("add.f32 %f_val, %f_val, %f_b;".into());
                }
            };
            if has_fp8_quant {
                emit_fp8_dynamic_scale(&mut body, "ln", &emit_ln_norm_val);
            }

            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_ln_p2:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_exit;".into());
            emit_ln_norm_val(&mut body);
            emit_epilogue_and_store(&mut body, spec, "%f_val", "%rd_out_row", "%rd_coff");
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_ln_p2;".into());
        }
        ReductionKind::RowSoftmax => {
            // Pass 1: row max.
            body.push("mov.f32 %f_acc0, 0fff800000;".into()); // -inf
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_sm_max:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_sm_max_end;".into());
            emit_load_x(&mut body, "%f_val");
            body.push("mul.f32 %f_val, %f_val, %f_param;".into());
            body.push("max.f32 %f_acc0, %f_acc0, %f_val;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_sm_max;".into());
            body.push("L_sm_max_end:".into());

            emit_block_reduce_f32(
                &mut body,
                "%f_acc0",
                "%f_rmax",
                BlockReduceOp::Max,
                layout.warps_per_block,
                0,
                "sm_max",
            );
            // Guard fully-masked rows (`rmax == -inf`) so `(-inf) - (-inf)` never yields NaN.
            body.push("setp.eq.f32 %p_all_masked, %f_rmax, 0fff800000;".into());

            // Pass 2: sum(exp2((val - rmax) * log2(e))).
            body.push("mov.f32 %f_acc1, 0f00000000;".into());
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_sm_sum:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_sm_sum_end;".into());
            emit_load_x(&mut body, "%f_val");
            body.push("mul.f32 %f_val, %f_val, %f_param;".into());
            body.push("sub.f32 %f_val, %f_val, %f_rmax;".into());
            body.push("selp.f32 %f_val, 0fff800000, %f_val, %p_all_masked;".into());
            body.push("mul.f32 %f_val, %f_val, 0f3fb8aa3b;".into()); // log2(e)
            if spec.accurate {
                body.push("ex2.approx.f32 %f_e, %f_val;".into());
            } else {
                body.push("ex2.approx.ftz.f32 %f_e, %f_val;".into());
            }
            body.push("add.f32 %f_acc1, %f_acc1, %f_e;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_sm_sum;".into());
            body.push("L_sm_sum_end:".into());

            emit_block_reduce_f32(
                &mut body,
                "%f_acc1",
                "%f_rsum",
                BlockReduceOp::Sum,
                layout.warps_per_block,
                slot_b,
                "sm_sum",
            );
            body.push("setp.eq.f32 %p_zero_sum, %f_rsum, 0f00000000;".into());
            body.push("selp.f32 %f_rsum_safe, 0f3f800000, %f_rsum, %p_zero_sum;".into());
            if !spec.accurate {
                body.push("rcp.approx.ftz.f32 %f_inv, %f_rsum_safe;".into());
            }

            let emit_sm_norm_val = |body: &mut Vec<String>| {
                emit_load_x(body, "%f_val");
                body.push("mul.f32 %f_val, %f_val, %f_param;".into());
                body.push("sub.f32 %f_val, %f_val, %f_rmax;".into());
                body.push("selp.f32 %f_val, 0fff800000, %f_val, %p_all_masked;".into());
                body.push("mul.f32 %f_val, %f_val, 0f3fb8aa3b;".into());
                if spec.accurate {
                    body.push("ex2.approx.f32 %f_e, %f_val;".into());
                    body.push("div.rn.f32 %f_val, %f_e, %f_rsum_safe;".into());
                } else {
                    body.push("ex2.approx.ftz.f32 %f_e, %f_val;".into());
                    body.push("mul.f32 %f_val, %f_e, %f_inv;".into());
                }
            };
            if has_fp8_quant {
                emit_fp8_dynamic_scale(&mut body, "sm", &emit_sm_norm_val);
            }

            // Pass 3: normalize and write.
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_sm_out:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_exit;".into());
            emit_sm_norm_val(&mut body);
            emit_epilogue_and_store(&mut body, spec, "%f_val", "%rd_out_row", "%rd_coff");
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_sm_out;".into());
        }
        ReductionKind::RowSum | ReductionKind::RowMax => {
            let is_max = matches!(spec.kind, ReductionKind::RowMax);
            let reduce_op = if is_max {
                BlockReduceOp::Max
            } else {
                BlockReduceOp::Sum
            };
            body.push(format!("mov.f32 %f_acc0, {};", reduce_op.identity_hex()));
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_red_p1:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols;".into());
            body.push("@%p_done bra L_red_p1_end;".into());
            emit_load_x(&mut body, "%f_val");
            body.push(format!("{} %f_acc0, %f_acc0, %f_val;", reduce_op.inst()));
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_red_p1;".into());
            body.push("L_red_p1_end:".into());

            emit_block_reduce_f32(
                &mut body,
                "%f_acc0",
                "%f_res_out",
                reduce_op,
                layout.warps_per_block,
                0,
                "red",
            );
            body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
            body.push("@!%p_t0 bra L_exit;".into());
            body.push(format!("mul.wide.u32 %rd_row_out_off, %r_row, {elem_bytes};"));
            body.push("add.u64 %rd_optr, %rd_out, %rd_row_out_off;".into());
            emit_store_from_f32(&mut body, "%rd_optr", "%f_res_out", spec.io_dtype);
        }
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_param", "%f_cols", "%f_inv_cols", "%f_acc0", "%f_acc1", "%f_val", "%f_res",
                "%f_shfl", "%f_wacc", "%f_sumsq", "%f_sum", "%f_mean", "%f_ex2", "%f_neg_m",
                "%f_var", "%f_std", "%f_inv", "%f_w", "%f_b", "%f_rmax", "%f_rsum", "%f_rsum_safe",
                "%f_e", "%f_res_out", "%f_gate", "%f_sig", "%f_absmax", "%f_aval", "%f_row_absmax",
                "%f_scale_val", "%f_qscale",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base",
                "%r_soff", "%r_saddr", "%r_col", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_out", "%rd_w", "%rd_b", "%rd_res", "%rd_gate", "%rd_scale_out",
                "%rd_smem_tmp", "%rd_row_el", "%rd_row_off", "%rd_x_row", "%rd_out_row",
                "%rd_res_row", "%rd_gate_row", "%rd_coff", "%rd_ptr", "%rd_rptr", "%rd_wptr",
                "%rd_bptr", "%rd_gptr", "%rd_optr", "%rd_row_out_off",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob",
                "%p_done",
                "%p_lane0",
                "%p_w0",
                "%p_inw",
                "%p_t0",
                "%p_all_masked",
                "%p_zero_sum",
                "%p_sig_zero",
            ],
        ),
    ];

    // Request 2 resident CTAs/SM only when 2 CTAs leave >= 64 regs/thread (`2 * threads <= 1024`)
    // so `ptxas` is never forced to spill registers just to satisfy `.minnctapersm 2`.
    let min_cta_per_sm = if layout.threads_per_block <= 512
        && layout.threads_per_block.saturating_mul(2) <= plan.resident_threads
    {
        2
    } else {
        1
    };
    let kernel = PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([layout.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(min_cta_per_sm),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_reduce".into()),
        reg_decls,
        body,
    };

    audit_kernel_ir(&kernel).map_err(|_| ReductionSpecError::AuditFailed)?;
    let module = PtxModule {
        ptx_version: plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module
        .emit_text()
        .map_err(|_| ReductionSpecError::Legalize(IsaLegalityError::NotCudaTarget))?;
    let ptx_blake3 = crate::codegen::abi::compute_ptx_blake3(&ptx_text);
    let formal_abi = build_reduction_formal_abi(spec, layout, ptx_blake3);
    crate::codegen::abi::verify_ptx_header_matches_abi(
        &ptx_text,
        &module.kernels[0].name,
        &formal_abi,
    )
    .map_err(|_| ReductionSpecError::AuditFailed)?;
    Ok(GeneratedKernel {
        plan,
        smem_bytes: layout.smem_bytes,
        tmem_columns: 0,
        threads_per_block: layout.threads_per_block,
        uses_tma: false,
        formal_abi,
        module,
        ptx_text,
    })
}

fn build_reduction_formal_abi(
    spec: ReductionSpec,
    layout: ReductionLayout,
    ptx_blake3: [u8; 32],
) -> crate::codegen::abi::FormalKernelAbi {
    use crate::codegen::abi::{
        DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
        ScalarParamRule, dtype_bit,
    };
    use crate::codegen::tma::BufferDType;

    let io_dt = match spec.io_dtype {
        ReductionIoDType::F32 => BufferDType::F32,
        ReductionIoDType::Bf16 => BufferDType::Bf16,
        ReductionIoDType::F16 => BufferDType::F16,
    };
    let io_mask = dtype_bit(io_dt);
    let d_any = DimConstraint::AnyPos;
    let eq_rows = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_cols = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];

    if spec.has_weight {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(1),
            dims: [eq_cols, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
    }
    if spec.has_bias {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(1),
            dims: [eq_cols, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
    }
    if spec.has_residual {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_rows, eq_cols, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
    }
    if matches!(spec.epilogue, ReductionEpilogue::SiluGate) {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_rows, eq_cols, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
    }
    let ret_specs = if matches!(spec.epilogue, ReductionEpilogue::RowQuantizeFp8E4M3) {
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
        vec![
            FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::F8E4M3Fn),
                rank: Some(2),
                dims: [eq_rows, eq_cols, d_any, d_any],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::F32),
                rank: Some(1),
                dims: [eq_rows, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            },
        ]
    } else if matches!(spec.kind, ReductionKind::RowSum | ReductionKind::RowMax) {
        vec![FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(1),
            dims: [eq_rows, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        }]
    } else {
        vec![FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_rows, eq_cols, d_any, d_any],
            same_dtype_as_arg: Some(0),
        }]
    };

    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::Any,
    ]);

    FormalKernelAbi {
        param_roles,
        scalar_rules,
        tma_expectations: Vec::new(),
        arg_specs,
        ret_specs,
        allowed_aliases: Vec::new(),
        required_block: [layout.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: layout.smem_bytes,
        subbyte_fp4: false,
        ptx_blake3,
    }
}

fn emit_epilogue_and_store(
    body: &mut Vec<String>,
    spec: ReductionSpec,
    val_reg: &str,
    out_row_reg: &str,
    coff_reg: &str,
) {
    match spec.epilogue {
        ReductionEpilogue::Plain => {
            body.push(format!("add.u64 %rd_optr, {out_row_reg}, {coff_reg};"));
            emit_store_from_f32(body, "%rd_optr", val_reg, spec.io_dtype);
        }
        ReductionEpilogue::SiluGate => {
            body.push(format!("add.u64 %rd_gptr, %rd_gate_row, {coff_reg};"));
            emit_load_to_f32(body, "%f_gate", "%rd_gptr", spec.io_dtype);
            // silu(g) = g / (1 + exp(-g)); guard g <= -88.0 (0fc2b00000) so g = -inf yields 0.0 not NaN.
            body.push("setp.le.f32 %p_sig_zero, %f_gate, 0fc2b00000;".into());
            body.push("neg.f32 %f_sig, %f_gate;".into());
            body.push("mul.f32 %f_sig, %f_sig, 0f3fb8aa3b;".into());
            if spec.accurate {
                body.push("ex2.approx.f32 %f_sig, %f_sig;".into());
                body.push("add.f32 %f_sig, %f_sig, 0f3f800000;".into());
                body.push("div.rn.f32 %f_sig, %f_gate, %f_sig;".into());
            } else {
                body.push("ex2.approx.ftz.f32 %f_sig, %f_sig;".into());
                body.push("add.f32 %f_sig, %f_sig, 0f3f800000;".into());
                body.push("rcp.approx.ftz.f32 %f_sig, %f_sig;".into());
                body.push("mul.f32 %f_sig, %f_gate, %f_sig;".into());
            }
            body.push("selp.f32 %f_sig, 0f00000000, %f_sig, %p_sig_zero;".into());
            body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_sig;"));
            body.push(format!("add.u64 %rd_optr, {out_row_reg}, {coff_reg};"));
            emit_store_from_f32(body, "%rd_optr", val_reg, spec.io_dtype);
        }
        ReductionEpilogue::RowQuantizeFp8E4M3 => {
            // `%f_qscale = 448.0 / max(row_absmax, 1e-12)` was computed & stored to `scale_out[row]`
            // by `emit_fp8_dynamic_scale`; quantize each element cleanly into clamped FP8 E4M3.
            body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_qscale;"));
            body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h0, {val_reg}, {val_reg};"));
            body.push("mov.b16 %uh0, %h0;".into());
            body.push("cvt.u32.u16 %r_cvt, %uh0;".into());
            // Byte offset: row * cols + col
            body.push("add.u64 %rd_optr, %rd_out, %rd_row_el;".into());
            body.push("cvt.u64.u32 %rd_gptr, %r_col;".into());
            body.push("add.u64 %rd_optr, %rd_optr, %rd_gptr;".into());
            body.push("st.global.u8 [%rd_optr], %r_cvt;".into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_shared_reduction_across_all_nvidia_sms_with_precision_isolation() {
        for sm in [
            TargetSm::Sm80,
            TargetSm::Sm86,
            TargetSm::Sm89,
            TargetSm::Sm90a,
            TargetSm::Sm100a,
            TargetSm::Sm103a,
            TargetSm::Sm120a,
        ] {
            let fast = emit_reduction_kernel(ReductionSpec {
                target_sm: sm,
                kind: ReductionKind::RmsNorm,
                io_dtype: ReductionIoDType::Bf16,
                epilogue: ReductionEpilogue::SiluGate,
                has_weight: true,
                has_bias: false,
                has_residual: true,
                accurate: false,
                uses_pdl: matches!(
                    sm,
                    TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
                ),
                threads_per_block: 256,
                row_width_hint: 4096,
            })
            .expect("fast rmsnorm emits cleanly");
            for k in &fast.module.kernels {
                crate::codegen::ir::audit_kernel_ir(k).unwrap();
            }
            assert!(fast.ptx_text.contains("rsqrt.approx.ftz.f32"));
            assert!(fast.ptx_text.contains("shfl.sync.bfly.b32"));
            assert!(!fast.ptx_text.contains("div.rn.f32"));
            if matches!(
                sm,
                TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
            ) {
                assert!(fast.ptx_text.contains("griddepcontrol.wait;"));
                assert!(fast.ptx_text.contains("griddepcontrol.launch_dependents;"));
            }

            let acc = emit_reduction_kernel(ReductionSpec {
                target_sm: sm,
                kind: ReductionKind::RowSoftmax,
                io_dtype: ReductionIoDType::F32,
                epilogue: ReductionEpilogue::Plain,
                has_weight: false,
                has_bias: false,
                has_residual: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 128,
                row_width_hint: 1024,
            })
            .expect("accurate softmax emits cleanly");
            assert!(acc.ptx_text.contains("div.rn.f32"));
            assert!(acc.ptx_text.contains("ex2.approx.f32"));
            assert!(!acc.ptx_text.contains("ex2.approx.ftz.f32"));
        }

        // FP8 quantize epilogue accepted on sm_89+ and rejected on sm_80/sm_86.
        let fp8_sm80 = emit_reduction_kernel(ReductionSpec {
            target_sm: TargetSm::Sm80,
            kind: ReductionKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            epilogue: ReductionEpilogue::RowQuantizeFp8E4M3,
            has_weight: true,
            has_bias: false,
            has_residual: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 256,
            row_width_hint: 2048,
        });
        assert_eq!(fp8_sm80.unwrap_err(), ReductionSpecError::Fp8QuantizeRequiresSm89OrNewer);

        let fp8_sm100 = emit_reduction_kernel(ReductionSpec {
            target_sm: TargetSm::Sm100a,
            kind: ReductionKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            epilogue: ReductionEpilogue::RowQuantizeFp8E4M3,
            has_weight: true,
            has_bias: false,
            has_residual: false,
            accurate: false,
            uses_pdl: true,
            threads_per_block: 256,
            row_width_hint: 2048,
        })
        .expect("sm_100a FP8 norm quantize emits cleanly");
        for k in &fp8_sm100.module.kernels {
            crate::codegen::ir::audit_kernel_ir(k).unwrap();
        }
        assert!(fp8_sm100.ptx_text.contains("cvt.rn.satfinite.e4m3x2.f32"));
        assert!(fp8_sm100.ptx_text.contains("st.global.f32 [%rd_optr], %f_scale_val;"));

        let ln_acc = emit_reduction_kernel(ReductionSpec {
            target_sm: TargetSm::Sm90a,
            kind: ReductionKind::LayerNorm,
            io_dtype: ReductionIoDType::Bf16,
            epilogue: ReductionEpilogue::Plain,
            has_weight: true,
            has_bias: true,
            has_residual: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 256,
            row_width_hint: 4096,
        })
        .expect("sm_90a accurate layernorm emits cleanly");
        for k in &ln_acc.module.kernels {
            crate::codegen::ir::audit_kernel_ir(k).unwrap();
        }
        assert!(ln_acc.ptx_text.contains("L_ln_var:"));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::codegen::legalize::{
        kani_any_nvidia_target_and_facts, legalize_nvidia_request_with_facts,
    };

    #[kani::proof]
    fn verify_reduction_spec_validator_enforces_warp_smem_and_fp8_invariants() {
        let (target_sm, _, _, facts) = kani_any_nvidia_target_and_facts();
        let kind = match kani::any::<u8>() % 5 {
            0 => ReductionKind::RmsNorm,
            1 => ReductionKind::LayerNorm,
            2 => ReductionKind::RowSoftmax,
            3 => ReductionKind::RowSum,
            _ => ReductionKind::RowMax,
        };
        let io_dtype = match kani::any::<u8>() % 3 {
            0 => ReductionIoDType::F32,
            1 => ReductionIoDType::Bf16,
            _ => ReductionIoDType::F16,
        };
        let epilogue = match kani::any::<u8>() % 3 {
            0 => ReductionEpilogue::Plain,
            1 => ReductionEpilogue::SiluGate,
            _ => ReductionEpilogue::RowQuantizeFp8E4M3,
        };
        let spec = ReductionSpec {
            target_sm,
            kind,
            io_dtype,
            epilogue,
            has_weight: kani::any(),
            has_bias: kani::any(),
            has_residual: kani::any(),
            accurate: kani::any(),
            uses_pdl: kani::any(),
            threads_per_block: kani::any(),
            row_width_hint: kani::any(),
        };
        let legalized = validate_reduction_spec(spec).and_then(|layout| {
            let req = IsaRequest {
                target_sm: spec.target_sm,
                mma_dtype: spec.io_dtype.to_mma_dtype(),
                tile_m: 16,
                tile_n: 8,
                tile_k: 16,
                stages: 1,
                smem_bytes: layout.smem_bytes,
                tmem_columns: 0,
                threads_per_block: layout.threads_per_block,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_tma: false,
                uses_mma: false,
                uses_cta_group_2: false,
                uses_clc: false,
                uses_pdl: spec.uses_pdl,
            };
            legalize_nvidia_request_with_facts(req, facts)
                .map_err(ReductionSpecError::Legalize)
                .map(|plan| (layout, plan))
        });
        if let Ok((layout, plan)) = legalized {
            assert!(layout.threads_per_block >= 32 && layout.threads_per_block <= 1024);
            assert_eq!(layout.threads_per_block % 32, 0);
            assert_eq!(layout.warps_per_block * 32, layout.threads_per_block);
            assert_eq!(layout.smem_bytes % 128, 0);
            assert!(layout.smem_bytes >= layout.warps_per_block * 8);
            assert!(layout.smem_bytes <= plan.max_smem_bytes);
            if spec.has_weight {
                assert!(matches!(
                    spec.kind,
                    ReductionKind::RmsNorm | ReductionKind::LayerNorm
                ));
            }
            if spec.has_bias {
                assert!(matches!(spec.kind, ReductionKind::LayerNorm));
            }
            if matches!(spec.epilogue, ReductionEpilogue::RowQuantizeFp8E4M3) {
                assert!(supports_fp8_cvt(spec.target_sm));
            }
        } else if target_sm == TargetSm::Sm100a
            && kind == ReductionKind::RmsNorm
            && io_dtype == ReductionIoDType::Bf16
            && epilogue == ReductionEpilogue::RowQuantizeFp8E4M3
            && spec.has_weight
            && !spec.has_bias
            && spec.uses_pdl
            && spec.threads_per_block == 256
        {
            panic!("valid Blackwell RMSNorm+FP8 reduction spec must legalize (non-vacuity witness)");
        }
    }
}
