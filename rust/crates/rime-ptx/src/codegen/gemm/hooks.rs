//! Composable Stage 4 GEMM Prologue / Epilogue DAG Hooks & Derived Symbolic Epilogue VJPs
//! (`#![forbid(unsafe_code)]`).
//!
//! Moves beyond fixed enum epilogues: any sequence of elementwise, broadcast, cast-rounding, and
//! gated (`SwiGLU`/`GeGLU`) operations can be composed in a typed DAG, analyzed for exact backward
//! storage requirements (`read_rounded_alone` / `passes_cotangent_narrow`), symbolically
//! differentiated via `derive_epilogue_vjp`, and lowered directly into PTX alongside dense,
//! grouped, or Split-K GEMV accumulators.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{PlannedGemmKernel, legalize_gemm_aux_request};
use crate::codegen::gemm::plan::{GemmOutputDType, GemmPlanError};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl,
    PtxType,
};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    emit_gate_act_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Gate activation supported inside composable [`GemmHookOp::GatedMul`] pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmGateActivation {
    Silu,
    Gelu,
    Sigmoid,
}

/// One composable forward GEMM epilogue operation applied to the active FP32 accumulator value(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmHookOp {
    /// Multiply active value by a compile-time FP32 constant (`f32::to_bits`).
    ScaleConst { scale_bits: u32 },
    /// Add broadcast column bias `side[side_idx][col]` (FP32).
    BiasCol { side_idx: u8 },
    /// Add 2D residual tensor `side[side_idx][row, col]` (`io_dtype`).
    ResidualAdd { side_idx: u8, io_dtype: ReductionIoDType },
    /// Multiply by broadcast row scale `side[side_idx][row]` (FP32).
    RowScale { side_idx: u8 },
    /// Multiply by broadcast column scale `side[side_idx][col]` (FP32).
    ColScale { side_idx: u8 },
    /// Explicit compute-dtype rounding boundary (e.g. round FP32 accumulator to BF16/F16 and
    /// widen back to FP32 before nonlinear activation, preserving exact reference rounding points).
    RoundTo { io_dtype: ReductionIoDType },
    /// Fused `x * sigmoid(x)`.
    Silu,
    /// Fused tanh-approximation GELU.
    Gelu,
    /// Fused logistic sigmoid.
    Sigmoid,
    /// Fused `max(x, 0)^2`.
    ReluSq,
    /// Consumes two paired accumulators `(gate, up)` and produces `act(round(gate)) * round(up)`
    /// (covering both SwiGLU and GeGLU with optional compute-dtype pre-rounding).
    GatedMul {
        gate_act: GemmGateActivation,
        pre_round: Option<ReductionIoDType>,
    },
}

/// One composable GEMM prologue operation applied to a loaded FP32 element before contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmPrologueOp {
    ScaleConst { scale_bits: u32 },
    RowScale { side_idx: u8 },
    ColScale { side_idx: u8 },
    BiasAdd { side_idx: u8 },
    RoundTo { io_dtype: ReductionIoDType },
    Silu,
    Gelu,
}

/// One reverse-mode VJP operation derived automatically from a [`GemmHookOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmVjpOp {
    ScaleConst { scale_bits: u32 },
    EmitBiasColGrad { side_idx: u8 },
    EmitResidualGrad { side_idx: u8, io_dtype: ReductionIoDType },
    RowScaleBackward { side_idx: u8, fwd_step: u16 },
    ColScaleBackward { side_idx: u8, fwd_step: u16 },
    RoundCotangent { io_dtype: ReductionIoDType },
    SiluBackward { fwd_step: u16 },
    GeluBackward { fwd_step: u16 },
    SigmoidBackward { fwd_step: u16 },
    ReluSqBackward { fwd_step: u16 },
    GatedMulBackward {
        gate_act: GemmGateActivation,
        pre_round: Option<ReductionIoDType>,
    },
}

/// Complete symbolically derived epilogue VJP plan and precision/storage analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedEpilogueVjp {
    /// True iff the forward chain reads the primary accumulator(s) only through a leading cast
    /// to `out_dtype`, so a stored narrowed output can stand in for the FP32 accumulator.
    pub read_rounded_alone: bool,
    /// True iff the derived accumulator cotangent stays lossless in `cotangent_dtype` (no wide
    /// FP32 promotion required before downstream matmul).
    pub passes_cotangent_narrow: bool,
    /// Number of accumulator inputs (`1` standard, `2` for `GatedMul`).
    pub accumulators: u8,
    /// Ordered reverse-mode operations derived from the forward chain.
    pub reverse_ops: Vec<GemmVjpOp>,
}

/// Returns whether every value representable in `src` is losslessly representable in `dst`.
pub const fn io_dtype_lossless_in(src: ReductionIoDType, dst: ReductionIoDType) -> bool {
    matches!(
        (src, dst),
        (ReductionIoDType::Bf16, ReductionIoDType::Bf16 | ReductionIoDType::F32)
            | (ReductionIoDType::F16, ReductionIoDType::F16 | ReductionIoDType::F32)
            | (ReductionIoDType::F32, ReductionIoDType::F32)
    )
}

/// Validates a composable epilogue chain and derives its exact symbolic reverse-mode VJP plus
/// `read_rounded_alone` / `passes_cotangent_narrow` storage properties.
pub fn derive_epilogue_vjp(
    ops: &[GemmHookOp],
    out_dtype: ReductionIoDType,
    cotangent_dtype: ReductionIoDType,
) -> Result<DerivedEpilogueVjp, GemmPlanError> {
    if ops.len() > usize::from(u16::MAX) {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let mut gated_count = 0usize;
    let mut gated_pos = None;
    for (idx, op) in ops.iter().enumerate() {
        if matches!(op, GemmHookOp::GatedMul { .. }) {
            gated_count += 1;
            gated_pos = Some(idx);
        }
    }
    if gated_count > 1 {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if let Some(pos) = gated_pos {
        // `GatedMul` consumes the two raw accumulators `(gate, up)` first, then subsequent unary /
        // broadcast ops transform the single combined output.
        if pos != 0 {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
    }
    let accumulators: u8 = if gated_count == 1 { 2 } else { 1 };

    let read_rounded_alone = match ops.first() {
        Some(GemmHookOp::RoundTo { io_dtype }) => *io_dtype == out_dtype,
        Some(GemmHookOp::GatedMul { pre_round: Some(io), .. }) => *io == out_dtype,
        _ => false,
    };

    // Mirrors `epilogue_vjp.passes_cotangent`: if the cotangent enters at `cotangent_dtype` and
    // passes only through identity/residual/bias/widening ops (or ends with a `RoundTo` whose
    // transpose rounds into a dtype lossless in `cotangent_dtype`), the accumulator cotangent stays
    // lossless in `cotangent_dtype`.
    let mut passes_narrow = true;
    for op in ops.iter().rev() {
        match *op {
            GemmHookOp::BiasCol { .. } | GemmHookOp::ResidualAdd { .. } => {}
            GemmHookOp::RoundTo { io_dtype } => {
                passes_narrow = io_dtype_lossless_in(io_dtype, cotangent_dtype);
            }
            GemmHookOp::GatedMul { pre_round: Some(io), .. } => {
                passes_narrow = io_dtype_lossless_in(io, cotangent_dtype);
            }
            GemmHookOp::ScaleConst { scale_bits } => {
                if scale_bits != 1.0f32.to_bits() {
                    passes_narrow = false;
                }
            }
            GemmHookOp::RowScale { .. }
            | GemmHookOp::ColScale { .. }
            | GemmHookOp::Silu
            | GemmHookOp::Gelu
            | GemmHookOp::Sigmoid
            | GemmHookOp::ReluSq
            | GemmHookOp::GatedMul { pre_round: None, .. } => {
                passes_narrow = false;
            }
        }
    }

    let mut reverse_ops = Vec::with_capacity(ops.len());
    for (idx, op) in ops.iter().enumerate().rev() {
        let step = idx as u16;
        match *op {
            GemmHookOp::ScaleConst { scale_bits } => {
                reverse_ops.push(GemmVjpOp::ScaleConst { scale_bits });
            }
            GemmHookOp::BiasCol { side_idx } => {
                reverse_ops.push(GemmVjpOp::EmitBiasColGrad { side_idx });
            }
            GemmHookOp::ResidualAdd { side_idx, io_dtype } => {
                reverse_ops.push(GemmVjpOp::EmitResidualGrad { side_idx, io_dtype });
            }
            GemmHookOp::RowScale { side_idx } => {
                reverse_ops.push(GemmVjpOp::RowScaleBackward {
                    side_idx,
                    fwd_step: step,
                });
            }
            GemmHookOp::ColScale { side_idx } => {
                reverse_ops.push(GemmVjpOp::ColScaleBackward {
                    side_idx,
                    fwd_step: step,
                });
            }
            GemmHookOp::RoundTo { io_dtype } => {
                reverse_ops.push(GemmVjpOp::RoundCotangent { io_dtype });
            }
            GemmHookOp::Silu => reverse_ops.push(GemmVjpOp::SiluBackward { fwd_step: step }),
            GemmHookOp::Gelu => reverse_ops.push(GemmVjpOp::GeluBackward { fwd_step: step }),
            GemmHookOp::Sigmoid => {
                reverse_ops.push(GemmVjpOp::SigmoidBackward { fwd_step: step })
            }
            GemmHookOp::ReluSq => reverse_ops.push(GemmVjpOp::ReluSqBackward { fwd_step: step }),
            GemmHookOp::GatedMul { gate_act, pre_round } => {
                reverse_ops.push(GemmVjpOp::GatedMulBackward { gate_act, pre_round });
            }
        }
    }

    Ok(DerivedEpilogueVjp {
        read_rounded_alone,
        passes_cotangent_narrow: passes_narrow,
        accumulators,
        reverse_ops,
    })
}

/// Emits exact FP32 -> `io_dtype` -> FP32 rounding in place on register `reg` (`%h0`, `%uh0`, `%r_cvt`).
pub fn emit_round_to_io_f32(body: &mut Vec<String>, reg: &str, io_dtype: ReductionIoDType) {
    crate::codegen::rows::primitives::emit_round_to_io_f32(body, reg, io_dtype);
}

/// Exact tanh-GELU cubic coefficient (`0.044715`); forward and derivative derive from this single
/// constant (`3 * 0.044715 = 0.134145_f32`, bits `0x3e095a9c`).
const GELU_TANH_COEFF: f32 = 0.044715_f32;
const GELU_TANH_COEFF_3X: f32 = 3.0_f32 * GELU_TANH_COEFF;
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
const GELU_TWO_SQRT_2_OVER_PI: f32 = 2.0_f32 * GELU_SQRT_2_OVER_PI;

/// Emits forward tanh-GELU and optional exact derivative `d/dx gelu(x)` into `dst` (and `slope_dst`).
///
/// Uses the exact identity `gelu(x) = x * sigmoid(2 * u)` where `u = sqrt(2/pi) * (x + 0.044715 * x^3)`,
/// so `gelu'(x) = s + 2 * x * s * (1 - s) * sqrt(2/pi) * (1 + 3 * 0.044715 * x^2)`.
pub fn emit_gelu_f32(
    body: &mut Vec<String>,
    src: &str,
    dst: &str,
    slope_dst: Option<&str>,
    accurate: bool,
) {
    let c1 = GELU_TANH_COEFF.to_bits();
    let c3 = GELU_TANH_COEFF_3X.to_bits();
    let s2p = GELU_SQRT_2_OVER_PI.to_bits();
    let two_s2p = GELU_TWO_SQRT_2_OVER_PI.to_bits();
    body.push(format!("mul.f32 %f_hk_x2, {src}, {src};"));
    body.push(format!("mul.f32 %f_hk_t0, %f_hk_x2, {src};"));
    body.push(format!("fma.rn.f32 %f_hk_t0, %f_hk_t0, 0f{c1:08x}, {src};"));
    body.push(format!("mul.f32 %f_hk_t0, %f_hk_t0, 0f{s2p:08x};"));
    body.push("mul.f32 %f_hk_t0, %f_hk_t0, 0f40000000;".into()); // 2 * u
    emit_gate_act_f32(
        body,
        "%f_hk_t0",
        "%f_hk_sig",
        None,
        GateActivation::Sigmoid,
        accurate,
    );
    if let Some(sd) = slope_dst {
        body.push("sub.f32 %f_hk_t1, 0f3f800000, %f_hk_sig;".into());
        body.push("mul.f32 %f_hk_t1, %f_hk_sig, %f_hk_t1;".into()); // s * (1 - s)
        body.push(format!("fma.rn.f32 %f_hk_t0, %f_hk_x2, 0f{c3:08x}, 0f3f800000;"));
        body.push(format!("mul.f32 %f_hk_t0, %f_hk_t0, 0f{two_s2p:08x};"));
        body.push(format!("mul.f32 %f_hk_t0, %f_hk_t0, {src};"));
        body.push(format!("fma.rn.f32 {sd}, %f_hk_t0, %f_hk_t1, %f_hk_sig;"));
    }
    body.push(format!("mul.f32 {dst}, {src}, %f_hk_sig;"));
}

/// Emits a composable forward epilogue chain over `val_reg` (and optional paired `up_reg` when the
/// chain begins with `GemmHookOp::GatedMul`). Optionally snapshots intermediate pre-op FP32 values
/// into `%f_fwd{step}` so a derived VJP can differentiate the exact forward chain without extra loads.
#[allow(clippy::too_many_arguments)]
pub fn emit_epilogue_hook_chain_f32(
    body: &mut Vec<String>,
    ops: &[GemmHookOp],
    val_reg: &str,
    up_reg: Option<&str>,
    side_ptrs: &[&str],
    row_reg: &str,
    col_reg: &str,
    ld_out_reg: &str,
    accurate: bool,
    save_intermediates: bool,
) {
    for (step, op) in ops.iter().enumerate() {
        if save_intermediates {
            body.push(format!("mov.f32 %f_fwd{step}, {val_reg};"));
        }
        match *op {
            GemmHookOp::ScaleConst { scale_bits } => {
                body.push(format!("mul.f32 {val_reg}, {val_reg}, 0f{scale_bits:08x};"));
            }
            GemmHookOp::BiasCol { side_idx } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                body.push(format!("add.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmHookOp::ResidualAdd { side_idx, io_dtype } => {
                let ptr = side_ptrs[side_idx as usize];
                let eb = io_dtype.element_bytes();
                body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ld_out_reg};"));
                body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                if eb > 1 {
                    body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {eb};"));
                }
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                emit_scalar_load_to_f32(body, "%f_ep_tmp", "%rd_ep_ptr", io_dtype);
                body.push(format!("add.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmHookOp::RowScale { side_idx } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmHookOp::ColScale { side_idx } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmHookOp::RoundTo { io_dtype } => {
                emit_round_to_io_f32(body, val_reg, io_dtype);
            }
            GemmHookOp::Silu => {
                emit_gate_act_f32(body, val_reg, val_reg, None, GateActivation::Silu, accurate);
            }
            GemmHookOp::Gelu => {
                emit_gelu_f32(body, val_reg, val_reg, None, accurate);
            }
            GemmHookOp::Sigmoid => {
                emit_gate_act_f32(body, val_reg, val_reg, None, GateActivation::Sigmoid, accurate);
            }
            GemmHookOp::ReluSq => {
                body.push(format!("max.f32 {val_reg}, {val_reg}, 0f00000000;"));
                body.push(format!("mul.f32 {val_reg}, {val_reg}, {val_reg};"));
            }
            GemmHookOp::GatedMul { gate_act, pre_round } => {
                let ureg = up_reg.unwrap_or("%f_up_zero");
                body.push(format!("mov.f32 %f_hk_g, {val_reg};"));
                body.push(format!("mov.f32 %f_hk_u, {ureg};"));
                if let Some(io) = pre_round {
                    emit_round_to_io_f32(body, "%f_hk_g", io);
                    emit_round_to_io_f32(body, "%f_hk_u", io);
                }
                match gate_act {
                    GemmGateActivation::Silu => {
                        emit_gate_act_f32(body, "%f_hk_g", "%f_ep_tmp", None, GateActivation::Silu, accurate);
                    }
                    GemmGateActivation::Sigmoid => {
                        emit_gate_act_f32(body, "%f_hk_g", "%f_ep_tmp", None, GateActivation::Sigmoid, accurate);
                    }
                    GemmGateActivation::Gelu => {
                        emit_gelu_f32(body, "%f_hk_g", "%f_ep_tmp", None, accurate);
                    }
                }
                body.push(format!("mul.f32 {val_reg}, %f_ep_tmp, %f_hk_u;"));
            }
        }
    }
}

/// Emits a composable GEMM prologue chain over `val_reg` (loaded operand element before contraction).
#[allow(clippy::too_many_arguments)]
pub fn emit_prologue_hook_chain_f32(
    body: &mut Vec<String>,
    ops: &[GemmPrologueOp],
    val_reg: &str,
    side_ptrs: &[&str],
    row_reg: &str,
    col_reg: &str,
    accurate: bool,
) {
    for op in ops {
        match *op {
            GemmPrologueOp::ScaleConst { scale_bits } => {
                body.push(format!("mul.f32 {val_reg}, {val_reg}, 0f{scale_bits:08x};"));
            }
            GemmPrologueOp::RowScale { side_idx } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmPrologueOp::ColScale { side_idx } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmPrologueOp::BiasAdd { side_idx } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                body.push(format!("add.f32 {val_reg}, {val_reg}, %f_ep_tmp;"));
            }
            GemmPrologueOp::RoundTo { io_dtype } => {
                emit_round_to_io_f32(body, val_reg, io_dtype);
            }
            GemmPrologueOp::Silu => {
                emit_gate_act_f32(body, val_reg, val_reg, None, GateActivation::Silu, accurate);
            }
            GemmPrologueOp::Gelu => {
                emit_gelu_f32(body, val_reg, val_reg, None, accurate);
            }
        }
    }
}

/// Returns the `%f_dres{side_idx}` FP32 accumulator register names required by
/// [`emit_epilogue_vjp_chain_f32`] for repeated referenced residual side gradients.
pub fn epilogue_vjp_repeated_residual_regs(
    vjp: &DerivedEpilogueVjp,
    side_grad_ptrs: &[Option<&str>],
) -> Vec<String> {
    let mut uses = vec![0usize; side_grad_ptrs.len()];
    for op in &vjp.reverse_ops {
        if let GemmVjpOp::EmitResidualGrad { side_idx, .. } = *op {
            let idx = usize::from(side_idx);
            if side_grad_ptrs.get(idx).copied().flatten().is_some() {
                uses[idx] += 1;
            }
        }
    }
    uses.iter()
        .enumerate()
        .filter(|&(_, &count)| count > 1)
        .map(|(idx, _)| format!("%f_dres{idx}"))
        .collect()
}

/// Emits the symbolically derived reverse-mode VJP chain over incoming cotangent `d_reg`
/// (transforming `d_reg` into `d_acc0`, and writing `d_acc1` into `d_up_reg` when `GatedMul` is
/// present). Expects `%f_fwd{step}` snapshots produced by `emit_epilogue_hook_chain_f32` and
/// `%f_hk_g`/`%f_hk_u` for `GatedMul`.
#[allow(clippy::too_many_arguments)]
pub fn emit_epilogue_vjp_chain_f32(
    body: &mut Vec<String>,
    vjp: &DerivedEpilogueVjp,
    d_reg: &str,
    d_up_reg: Option<&str>,
    side_ptrs: &[&str],
    side_grad_ptrs: &[Option<&str>],
    row_reg: &str,
    col_reg: &str,
    ld_out_reg: &str,
    accurate: bool,
) {
    let n_sides = side_grad_ptrs.len();
    let mut res_uses = vec![0u32; n_sides];
    let mut res_dtypes: Vec<Option<ReductionIoDType>> = vec![None; n_sides];
    for op in &vjp.reverse_ops {
        if let GemmVjpOp::EmitResidualGrad { side_idx, io_dtype } = *op {
            let idx = usize::from(side_idx);
            if side_grad_ptrs.get(idx).copied().flatten().is_some() {
                res_uses[idx] += 1;
                res_dtypes[idx] = Some(io_dtype);
            }
        }
    }
    let mut res_seen = vec![0u32; n_sides];
    for op in &vjp.reverse_ops {
        match *op {
            GemmVjpOp::ScaleConst { scale_bits } => {
                body.push(format!("mul.f32 {d_reg}, {d_reg}, 0f{scale_bits:08x};"));
            }
            GemmVjpOp::EmitBiasColGrad { side_idx } => {
                if let Some(gptr) = side_grad_ptrs.get(side_idx as usize).copied().flatten() {
                    body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
                    body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
                    body.push(format!("red.global.add.f32 [%rd_ep_ptr], {d_reg};"));
                }
            }
            GemmVjpOp::EmitResidualGrad { side_idx, io_dtype } => {
                let idx = usize::from(side_idx);
                if let Some(gptr) = side_grad_ptrs.get(idx).copied().flatten() {
                    if res_uses[idx] > 1 {
                        if res_seen[idx] == 0 {
                            body.push(format!("mov.f32 %f_dres{side_idx}, {d_reg};"));
                        } else {
                            body.push(format!(
                                "add.f32 %f_dres{side_idx}, %f_dres{side_idx}, {d_reg};"
                            ));
                        }
                        res_seen[idx] += 1;
                    } else {
                        let eb = io_dtype.element_bytes();
                        body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ld_out_reg};"));
                        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
                        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                        if eb > 1 {
                            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {eb};"));
                        }
                        body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
                        emit_scalar_store_from_f32(body, "%rd_ep_ptr", d_reg, io_dtype);
                    }
                }
            }
            GemmVjpOp::RowScaleBackward { side_idx, fwd_step } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                if let Some(gptr) = side_grad_ptrs.get(side_idx as usize).copied().flatten() {
                    body.push(format!("mul.f32 %f_ep_tmp2, {d_reg}, %f_fwd{fwd_step};"));
                    body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
                    body.push("red.global.add.f32 [%rd_ep_ptr], %f_ep_tmp2;".into());
                }
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp;"));
            }
            GemmVjpOp::ColScaleBackward { side_idx, fwd_step } => {
                let ptr = side_ptrs[side_idx as usize];
                body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
                body.push(format!("add.u64 %rd_ep_ptr, {ptr}, %rd_ep_off;"));
                body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
                if let Some(gptr) = side_grad_ptrs.get(side_idx as usize).copied().flatten() {
                    body.push(format!("mul.f32 %f_ep_tmp2, {d_reg}, %f_fwd{fwd_step};"));
                    body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
                    body.push("red.global.add.f32 [%rd_ep_ptr], %f_ep_tmp2;".into());
                }
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp;"));
            }
            GemmVjpOp::RoundCotangent { io_dtype } => {
                emit_round_to_io_f32(body, d_reg, io_dtype);
            }
            GemmVjpOp::SiluBackward { fwd_step } => {
                emit_gate_act_f32(
                    body,
                    &format!("%f_fwd{fwd_step}"),
                    "%f_ep_tmp",
                    Some("%f_ep_tmp2"),
                    GateActivation::Silu,
                    accurate,
                );
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp2;"));
            }
            GemmVjpOp::GeluBackward { fwd_step } => {
                emit_gelu_f32(
                    body,
                    &format!("%f_fwd{fwd_step}"),
                    "%f_ep_tmp",
                    Some("%f_ep_tmp2"),
                    accurate,
                );
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp2;"));
            }
            GemmVjpOp::SigmoidBackward { fwd_step } => {
                emit_gate_act_f32(
                    body,
                    &format!("%f_fwd{fwd_step}"),
                    "%f_ep_tmp",
                    Some("%f_ep_tmp2"),
                    GateActivation::Sigmoid,
                    accurate,
                );
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp2;"));
            }
            GemmVjpOp::ReluSqBackward { fwd_step } => {
                body.push(format!("max.f32 %f_ep_tmp, %f_fwd{fwd_step}, 0f00000000;"));
                body.push("mul.f32 %f_ep_tmp, %f_ep_tmp, 0f40000000;".into());
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp;"));
            }
            GemmVjpOp::GatedMulBackward { gate_act, pre_round } => {
                match gate_act {
                    GemmGateActivation::Silu => {
                        emit_gate_act_f32(
                            body,
                            "%f_hk_g",
                            "%f_ep_tmp",
                            Some("%f_ep_tmp2"),
                            GateActivation::Silu,
                            accurate,
                        );
                    }
                    GemmGateActivation::Sigmoid => {
                        emit_gate_act_f32(
                            body,
                            "%f_hk_g",
                            "%f_ep_tmp",
                            Some("%f_ep_tmp2"),
                            GateActivation::Sigmoid,
                            accurate,
                        );
                    }
                    GemmGateActivation::Gelu => {
                        emit_gelu_f32(body, "%f_hk_g", "%f_ep_tmp", Some("%f_ep_tmp2"), accurate);
                    }
                }
                // `d_up = d_out * act(g)`, `d_gate = d_out * u * act'(g)` (with optional cast pullback).
                let dup = d_up_reg.unwrap_or("%f_dup_sink");
                body.push(format!("mul.f32 {dup}, {d_reg}, %f_ep_tmp;"));
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_hk_u;"));
                body.push(format!("mul.f32 {d_reg}, {d_reg}, %f_ep_tmp2;"));
                if let Some(io) = pre_round {
                    emit_round_to_io_f32(body, d_reg, io);
                    emit_round_to_io_f32(body, dup, io);
                }
            }
        }
    }
    for (idx, (&uses, dt_opt)) in res_uses.iter().zip(res_dtypes.iter()).enumerate() {
        if uses <= 1 {
            continue;
        }
        if let (Some(gptr), Some(io_dtype)) =
            (side_grad_ptrs.get(idx).copied().flatten(), *dt_opt)
        {
            let eb = io_dtype.element_bytes();
            body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, {ld_out_reg};"));
            body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            if eb > 1 {
                body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {eb};"));
            }
            body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
            emit_scalar_store_from_f32(body, "%rd_ep_ptr", &format!("%f_dres{idx}"), io_dtype);
        }
    }
}

/// Specification for emitting a standalone composable epilogue forward or derived-VJP kernel
/// (`emit_gemm_hook_epilogue_ptx` / `emit_gemm_hook_epilogue_vjp_ptx`) used both for unfused
/// epilogue pullbacks and exact behavioral verification of any [`GemmHookOp`] chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemmHookKernelSpec {
    pub target_sm: TargetSm,
    pub ops: Vec<GemmHookOp>,
    pub out_dtype: ReductionIoDType,
    pub cotangent_dtype: ReductionIoDType,
    pub num_sides: u8,
    pub accurate: bool,
    pub uses_pdl: bool,
}

/// Validates every side index referenced by `ops` and derives the exact typed [`FormalBufferSpec`]
/// for each side buffer `0..num_sides` (rejecting out-of-range, unused, or shape/dtype-conflicting
/// side indices so no side buffer can ever be mis-typed or read out-of-bounds).
fn derive_hook_side_specs(
    ops: &[GemmHookOp],
    num_sides: u8,
) -> Result<Vec<FormalBufferSpec>, GemmPlanError> {
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_n = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let mut specs: Vec<Option<FormalBufferSpec>> = vec![None; usize::from(num_sides)];
    for op in ops {
        let entry = match *op {
            GemmHookOp::BiasCol { side_idx } | GemmHookOp::ColScale { side_idx } => Some((
                side_idx,
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_n, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None },
            )),
            GemmHookOp::RowScale { side_idx } => Some((
                side_idx,
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_m, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None },
            )),
            GemmHookOp::ResidualAdd { side_idx, io_dtype } => Some((
                side_idx,
                FormalBufferSpec { dtype_mask: dtype_bit(io_to_buffer_dtype(io_dtype)), rank: Some(2), dims: [eq_m, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None },
            )),
            _ => None,
        };
        if let Some((idx, spec)) = entry {
            let slot = specs
                .get_mut(usize::from(idx))
                .ok_or(GemmPlanError::InvalidDimensions)?;
            match *slot {
                None => *slot = Some(spec),
                Some(prev) if prev == spec => {}
                Some(_) => return Err(GemmPlanError::InvalidDimensions),
            }
        }
    }
    let mut resolved = Vec::with_capacity(specs.len());
    for slot in specs {
        let spec = slot.ok_or(GemmPlanError::InvalidDimensions)?;
        resolved.push(spec);
    }
    Ok(resolved)
}

/// Deterministic collision-free fingerprint for a composable `GemmHookOp` sequence.
fn hook_chain_tag(ops: &[GemmHookOp]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    };
    mix(&mut h, ops.len() as u64);
    for op in ops {
        match *op {
            GemmHookOp::ScaleConst { scale_bits } => {
                mix(&mut h, 1);
                mix(&mut h, u64::from(scale_bits));
            }
            GemmHookOp::BiasCol { side_idx } => {
                mix(&mut h, 2);
                mix(&mut h, u64::from(side_idx));
            }
            GemmHookOp::ResidualAdd { side_idx, io_dtype } => {
                mix(&mut h, 3);
                mix(&mut h, u64::from(side_idx));
                mix(&mut h, io_dtype as u64);
            }
            GemmHookOp::RowScale { side_idx } => {
                mix(&mut h, 4);
                mix(&mut h, u64::from(side_idx));
            }
            GemmHookOp::ColScale { side_idx } => {
                mix(&mut h, 5);
                mix(&mut h, u64::from(side_idx));
            }
            GemmHookOp::RoundTo { io_dtype } => {
                mix(&mut h, 6);
                mix(&mut h, io_dtype as u64);
            }
            GemmHookOp::Silu => mix(&mut h, 7),
            GemmHookOp::Gelu => mix(&mut h, 8),
            GemmHookOp::Sigmoid => mix(&mut h, 9),
            GemmHookOp::ReluSq => mix(&mut h, 10),
            GemmHookOp::GatedMul { gate_act, pre_round } => {
                mix(&mut h, 11);
                mix(&mut h, gate_act as u64);
                mix(&mut h, pre_round.map_or(255, |io| io as u64));
            }
        }
    }
    format!("{h:016x}")
}

/// Plans a composable [`GemmHookOp`] forward kernel under explicit [`NvidiaTargetFacts`] without
/// emitting PTX or running `audit_protocol`.
pub fn plan_gemm_hook_epilogue_with_facts(
    spec: &GemmHookKernelSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedGemmKernel, DerivedEpilogueVjp), GemmPlanError> {
    let side_specs = derive_hook_side_specs(&spec.ops, spec.num_sides)?;
    let vjp = derive_epilogue_vjp(&spec.ops, spec.out_dtype, spec.cotangent_dtype)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads: u32 = 128;
    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.out_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: spec.uses_pdl,
    };
    let isa_plan = legalize_gemm_aux_request(
        legalize_req,
        facts,
        spec.out_dtype.to_mma_dtype(),
        GemmOutputDType::F32,
    )?;

    let f32_mask = dtype_bit(BufferDType::F32);
    let out_mask = dtype_bit(io_to_buffer_dtype(spec.out_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_n = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![PtxParam { name: "p_acc0".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: [d_any, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    if vjp.accumulators == 2 {
        params.push(PtxParam { name: "p_acc1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_m, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    for (s, side_spec) in side_specs.into_iter().enumerate() {
        params.push(PtxParam { name: format!("p_side{s}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(side_spec);
        scalar_rules.push(ScalarParamRule::Any);
    }
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [eq_m, eq_n, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.extend([
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: threads, mul: 1 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };
    formal_abi
        .validate_wire_counts()
        .map_err(|_| GemmPlanError::InvalidDimensions)?;

    let chain_tag = hook_chain_tag(&spec.ops);
    let kernel_name = format!(
        "rime_gemm_hook_fwd_{}_{}_s{}{}{}_{}",
        spec.out_dtype.tag(),
        chain_tag,
        spec.num_sides,
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let planned = PlannedGemmKernel {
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
    Ok((planned, vjp))
}

/// Emits a direct PTX kernel evaluating a composable [`GemmHookOp`] forward chain over
/// `acc0[M, N]` (and optional `acc1[M, N]` for `GatedMul`) + `num_sides` side buffers -> `out[M, N]`.
pub fn emit_gemm_hook_epilogue_ptx(
    spec: &GemmHookKernelSpec,
) -> Result<(GeneratedKernel, DerivedEpilogueVjp), EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_gemm_hook_epilogue_ptx_with_facts(spec, facts)
}

/// Emits a composable [`GemmHookOp`] forward kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_gemm_hook_epilogue_ptx_with_facts(
    spec: &GemmHookKernelSpec,
    facts: NvidiaTargetFacts,
) -> Result<(GeneratedKernel, DerivedEpilogueVjp), EmitError<GemmPlanError>> {
    let (planned, vjp) = plan_gemm_hook_epilogue_with_facts(spec, facts)?;
    let threads = planned.threads_per_block;
    let side_ptr_names: Vec<String> = (0..usize::from(spec.num_sides))
        .map(|s| format!("%rd_side{s}"))
        .collect();

    let mut body = Vec::with_capacity(128);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_a0, [p_acc0];".into());
    body.push("cvta.to.global.u64 %rd_a0, %rd_a0;".into());
    if vjp.accumulators == 2 {
        body.push("ld.param.u64 %rd_a1, [p_acc1];".into());
        body.push("cvta.to.global.u64 %rd_a1, %rd_a1;".into());
    }
    for s in 0..spec.num_sides {
        body.push(format!("ld.param.u64 %rd_side{s}, [p_side{s}];"));
        body.push(format!("cvta.to.global.u64 %rd_side{s}, %rd_side{s};"));
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push(format!("mad.lo.u32 %r_col, %r_cy, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_row, %r_M;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_col, %r_N;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("mul.wide.u32 %rd_el, %r_row, %r_N;".into());
    body.push("cvt.u64.u32 %rd_ep_ptr, %r_col;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_ep_ptr;".into());
    body.push("shl.b64 %rd_ep_off, %rd_el, 2;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_a0, %rd_ep_off;".into());
    body.push("ld.global.f32 %f_v, [%rd_ep_ptr];".into());
    if vjp.accumulators == 2 {
        body.push("add.u64 %rd_ep_ptr, %rd_a1, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_u, [%rd_ep_ptr];".into());
    }

    let side_refs: Vec<&str> = side_ptr_names.iter().map(String::as_str).collect();
    emit_epilogue_hook_chain_f32(
        &mut body,
        &spec.ops,
        "%f_v",
        (vjp.accumulators == 2).then_some("%f_u"),
        &side_refs,
        "%r_row",
        "%r_col",
        "%r_N",
        spec.accurate,
        false,
    );

    let out_eb = spec.out_dtype.element_bytes();
    if out_eb == 4 {
        body.push("shl.b64 %rd_ep_off, %rd_el, 2;".into());
    } else if out_eb == 2 {
        body.push("shl.b64 %rd_ep_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_ep_off, %rd_el;".into());
    }
    body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ep_ptr", "%f_v", spec.out_dtype);

    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_names: Vec<String> = vec![
        "%rd_a0".into(),
        "%rd_a1".into(),
        "%rd_out".into(),
        "%rd_el".into(),
        "%rd_ep_off".into(),
        "%rd_ep_ptr".into(),
    ];
    u64_names.extend(side_ptr_names);
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_sig_zero"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_M", "%r_N", "%r_tid", "%r_cy", "%r_row", "%r_col", "%r_cvt"],
        ),
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_v", "%f_u", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig", "%f_hk_g", "%f_hk_u",
            ],
        ),
    ];

    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    let generated = certify_kernel::<GemmPlanError>(
        Emitter::HookEpilogue,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )?;
    Ok((generated, vjp))
}

/// Plans the symbolically derived reverse-mode VJP kernel for any [`GemmHookKernelSpec`] under
/// explicit [`NvidiaTargetFacts`] without emitting PTX or running `audit_protocol`.
pub fn plan_gemm_hook_epilogue_vjp_with_facts(
    spec: &GemmHookKernelSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedGemmKernel, DerivedEpilogueVjp), GemmPlanError> {
    let side_specs = derive_hook_side_specs(&spec.ops, spec.num_sides)?;
    let vjp = derive_epilogue_vjp(&spec.ops, spec.out_dtype, spec.cotangent_dtype)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads: u32 = 128;
    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.cotangent_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: spec.uses_pdl,
    };
    let isa_plan = legalize_gemm_aux_request(
        legalize_req,
        facts,
        spec.cotangent_dtype.to_mma_dtype(),
        GemmOutputDType::F32,
    )?;

    let f32_mask = dtype_bit(BufferDType::F32);
    let cot_mask = dtype_bit(io_to_buffer_dtype(spec.cotangent_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_n = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![PtxParam { name: "p_acc0".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: [d_any, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    if vjp.accumulators == 2 {
        params.push(PtxParam { name: "p_acc1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_m, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_dout".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    arg_specs.push(FormalBufferSpec { dtype_mask: cot_mask, rank: Some(2), dims: [eq_m, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    scalar_rules.push(ScalarParamRule::Any);

    for (s, side_spec) in side_specs.into_iter().enumerate() {
        params.push(PtxParam { name: format!("p_side{s}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(side_spec);
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: [eq_m, eq_n, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_dacc0".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);
    if vjp.accumulators == 2 {
        params.push(PtxParam { name: "p_dacc1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_m, eq_n, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.extend([
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: threads, mul: 1 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };
    formal_abi
        .validate_wire_counts()
        .map_err(|_| GemmPlanError::InvalidDimensions)?;

    let chain_tag = hook_chain_tag(&spec.ops);
    let kernel_name = format!(
        "rime_gemm_hook_vjp_{}_{}_s{}{}{}_{}",
        spec.cotangent_dtype.tag(),
        chain_tag,
        spec.num_sides,
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let planned = PlannedGemmKernel {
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
    Ok((planned, vjp))
}

/// Emits the symbolically derived reverse-mode VJP kernel for any [`GemmHookKernelSpec`], taking
/// `acc0[M, N]` (optional `acc1[M, N]`), `d_out[M, N]`, and `num_sides` side inputs and producing
/// `d_acc0[M, N]` (and `d_acc1[M, N]` for `GatedMul`).
pub fn emit_gemm_hook_epilogue_vjp_ptx(
    spec: &GemmHookKernelSpec,
) -> Result<(GeneratedKernel, DerivedEpilogueVjp), EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_gemm_hook_epilogue_vjp_ptx_with_facts(spec, facts)
}

/// Emits the symbolically derived reverse-mode VJP kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_gemm_hook_epilogue_vjp_ptx_with_facts(
    spec: &GemmHookKernelSpec,
    facts: NvidiaTargetFacts,
) -> Result<(GeneratedKernel, DerivedEpilogueVjp), EmitError<GemmPlanError>> {
    let (planned, vjp) = plan_gemm_hook_epilogue_vjp_with_facts(spec, facts)?;
    let threads = planned.threads_per_block;
    let side_ptr_names: Vec<String> = (0..usize::from(spec.num_sides))
        .map(|s| format!("%rd_side{s}"))
        .collect();

    let mut body = Vec::with_capacity(192);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_a0, [p_acc0];".into());
    body.push("cvta.to.global.u64 %rd_a0, %rd_a0;".into());
    if vjp.accumulators == 2 {
        body.push("ld.param.u64 %rd_a1, [p_acc1];".into());
        body.push("cvta.to.global.u64 %rd_a1, %rd_a1;".into());
        body.push("ld.param.u64 %rd_da1, [p_dacc1];".into());
        body.push("cvta.to.global.u64 %rd_da1, %rd_da1;".into());
    }
    body.push("ld.param.u64 %rd_dout, [p_dout];".into());
    body.push("cvta.to.global.u64 %rd_dout, %rd_dout;".into());
    for s in 0..spec.num_sides {
        body.push(format!("ld.param.u64 %rd_side{s}, [p_side{s}];"));
        body.push(format!("cvta.to.global.u64 %rd_side{s}, %rd_side{s};"));
    }
    body.push("ld.param.u64 %rd_da0, [p_dacc0];".into());
    body.push("cvta.to.global.u64 %rd_da0, %rd_da0;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push(format!("mad.lo.u32 %r_col, %r_cy, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_row, %r_M;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_col, %r_N;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("mul.wide.u32 %rd_el, %r_row, %r_N;".into());
    body.push("cvt.u64.u32 %rd_ep_ptr, %r_col;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_ep_ptr;".into());
    body.push("shl.b64 %rd_ep_off, %rd_el, 2;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_a0, %rd_ep_off;".into());
    body.push("ld.global.f32 %f_v, [%rd_ep_ptr];".into());
    if vjp.accumulators == 2 {
        body.push("add.u64 %rd_ep_ptr, %rd_a1, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_u, [%rd_ep_ptr];".into());
    }
    let cot_eb = spec.cotangent_dtype.element_bytes();
    if cot_eb == 4 {
        body.push("shl.b64 %rd_ep_off, %rd_el, 2;".into());
    } else if cot_eb == 2 {
        body.push("shl.b64 %rd_ep_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_ep_off, %rd_el;".into());
    }
    body.push("add.u64 %rd_ep_ptr, %rd_dout, %rd_ep_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_d0", "%rd_ep_ptr", spec.cotangent_dtype);

    let side_refs: Vec<&str> = side_ptr_names.iter().map(String::as_str).collect();
    let no_side_grads: Vec<Option<&str>> = vec![None; spec.num_sides as usize];
    emit_epilogue_hook_chain_f32(
        &mut body,
        &spec.ops,
        "%f_v",
        (vjp.accumulators == 2).then_some("%f_u"),
        &side_refs,
        "%r_row",
        "%r_col",
        "%r_N",
        spec.accurate,
        true,
    );
    emit_epilogue_vjp_chain_f32(
        &mut body,
        &vjp,
        "%f_d0",
        (vjp.accumulators == 2).then_some("%f_d1"),
        &side_refs,
        &no_side_grads,
        "%r_row",
        "%r_col",
        "%r_N",
        spec.accurate,
    );

    body.push("shl.b64 %rd_ep_off, %rd_el, 2;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_da0, %rd_ep_off;".into());
    body.push("st.global.f32 [%rd_ep_ptr], %f_d0;".into());
    if vjp.accumulators == 2 {
        body.push("add.u64 %rd_ep_ptr, %rd_da1, %rd_ep_off;".into());
        body.push("st.global.f32 [%rd_ep_ptr], %f_d1;".into());
    }
    body.push("L_EXIT:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_names: Vec<String> = vec![
        "%rd_a0".into(),
        "%rd_a1".into(),
        "%rd_dout".into(),
        "%rd_da0".into(),
        "%rd_da1".into(),
        "%rd_el".into(),
        "%rd_ep_off".into(),
        "%rd_ep_ptr".into(),
    ];
    u64_names.extend(side_ptr_names);
    let mut f32_names: Vec<String> = vec![
        "%f_v".into(),
        "%f_u".into(),
        "%f_d0".into(),
        "%f_d1".into(),
        "%f_ep_tmp".into(),
        "%f_ep_tmp2".into(),
        "%f_sig_tmp".into(),
        "%f_one_m_sig".into(),
        "%f_hk_x2".into(),
        "%f_hk_t0".into(),
        "%f_hk_t1".into(),
        "%f_hk_sig".into(),
        "%f_hk_g".into(),
        "%f_hk_u".into(),
    ];
    f32_names.extend(epilogue_vjp_repeated_residual_regs(&vjp, &no_side_grads));
    for step in 0..spec.ops.len() {
        f32_names.push(format!("%f_fwd{step}"));
    }
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_sig_zero"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_M", "%r_N", "%r_tid", "%r_cy", "%r_row", "%r_col", "%r_cvt"],
        ),
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];

    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    let generated = certify_kernel::<GemmPlanError>(
        Emitter::HookEpilogueVjp,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )?;
    Ok((generated, vjp))
}
