//! Generic composable fused pointwise + row-reduction chain direct PTX emitter (`sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).
//!
//! Driven directly by an ordered IR slice of `RowChainOp` (pre-reduction prologue + optional
//! reduction/normalization + post-reduction epilogue), absorbing arbitrary pad/cast/add/scale/act/
//! residual/norm/softmax chains into ONE zero-spill `LDG.E.128` PTX kernel with SMEM single-load
//! staging (and automatic streaming fallback for arbitrarily wide rows, zero static width cap).

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    GateActivation, RowCacheTier, RowChainReduce, RowChainSpec, RowLaunchPlan, RowSpecError,
    validate_row_chain_spec,
};
use crate::codegen::rows::primitives::{
    PlannedRowKernel, ReduceOp, emit_block_reduce_f32, emit_gate_act_f32, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, finalize_planned_row_kernel,
    io_to_buffer_dtype, plan_row_kernel,
};

/// One pure elementwise instruction inside a composable `RowChainSpec` prologue or epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowChainOp {
    /// Add side input tensor `p_side{idx}[row, col]` (cast from `io_dtype` to FP32).
    AddSide(u8),
    /// Subtract side input tensor `p_side{idx}[row, col]`.
    SubSide(u8),
    /// Multiply by side input tensor `p_side{idx}[row, col]`.
    MulSide(u8),
    /// Multiply by FP32 immediate constant (`f32::to_bits`).
    ScaleConst(u32),
    /// Add FP32 immediate constant (`f32::to_bits`).
    BiasConst(u32),
    /// SiLU activation `x * sigmoid(x)`.
    Silu,
    /// Sigmoid activation `1 / (1 + exp(-x))`.
    Sigmoid,
    /// Tanh-approximate GeLU activation.
    Gelu,
    /// Hyperbolic tangent `tanh(x)`.
    Tanh,
    /// Squared ReLU `max(x, 0)^2`.
    ReluSq,
    /// Negation `-x`.
    Neg,
    /// Absolute value `|x|`.
    Abs,
    /// Base-2 exponential `2^x`.
    Exp2,
    /// Clamp to `[f32::from_bits(lo_bits), f32::from_bits(hi_bits)]`.
    Clamp { lo_bits: u32, hi_bits: u32 },
    /// Explicit mixed-precision rounding point to `io_dtype` (preserves exact cast semantics).
    CastRoundIo,
    /// Post-reduction explicit centering: `pre_val - reduced_stat` (requires `reduce != None`, post-ops only).
    PreSubRed,
    /// Post-reduction explicit normalization by reduced stat: `pre_val / reduced_stat` (requires `reduce != None`, post-ops only).
    PreDivRed,
    /// Tee current FP32 register (rounded to `io_dtype`) to auxiliary output `p_aux{idx}[row, col]`.
    TeeAuxOut(u8),
}

impl RowChainOp {
    /// Canonical attribute name for this operation (`parse_row_chain_ops` grammar).
    pub const fn name(self) -> &'static str {
        match self {
            Self::AddSide(_) => "add_side",
            Self::SubSide(_) => "sub_side",
            Self::MulSide(_) => "mul_side",
            Self::ScaleConst(_) => "scale_const",
            Self::BiasConst(_) => "bias_const",
            Self::Silu => "silu",
            Self::Sigmoid => "sigmoid",
            Self::Gelu => "gelu",
            Self::Tanh => "tanh",
            Self::ReluSq => "relu_sq",
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Exp2 => "exp2",
            Self::Clamp { .. } => "clamp",
            Self::CastRoundIo => "cast_round_io",
            Self::PreSubRed => "pre_sub_red",
            Self::PreDivRed => "pre_div_red",
            Self::TeeAuxOut(_) => "tee_aux_out",
        }
    }

    fn tag(self) -> String {
        match self {
            Self::AddSide(i) => format!("as{i}"),
            Self::SubSide(i) => format!("ss{i}"),
            Self::MulSide(i) => format!("ms{i}"),
            Self::ScaleConst(b) => format!("sc{b:08x}"),
            Self::BiasConst(b) => format!("bc{b:08x}"),
            Self::Silu => "silu".into(),
            Self::Sigmoid => "sig".into(),
            Self::Gelu => "gelu".into(),
            Self::Tanh => "tanh".into(),
            Self::ReluSq => "relusq".into(),
            Self::Neg => "neg".into(),
            Self::Abs => "abs".into(),
            Self::Exp2 => "ex2".into(),
            Self::Clamp { lo_bits, hi_bits } => format!("cl{lo_bits:08x}_{hi_bits:08x}"),
            Self::CastRoundIo => "rnd".into(),
            Self::PreSubRed => "psr".into(),
            Self::PreDivRed => "pdr".into(),
            Self::TeeAuxOut(i) => format!("tee{i}"),
        }
    }
}

fn parse_finite_f32(s: &str, label: &str) -> Result<f32, String> {
    let val: f32 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid {label} float {s:?}"))?;
    if !val.is_finite() {
        return Err(format!("{label} must be finite f32, got {s:?}"));
    }
    Ok(val)
}

fn parse_non_nan_f32(s: &str, label: &str) -> Result<f32, String> {
    let val: f32 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid {label} float {s:?}"))?;
    if val.is_nan() {
        return Err(format!("{label} must be non-NaN f32, got {s:?}"));
    }
    Ok(val)
}

/// Parses the canonical semicolon-separated `rime.row_chain` `pre_ops`/`post_ops` attribute string
/// into typed [`RowChainOp`]s (single parser shared by `rime-xla` and `rime-py`).
pub fn parse_row_chain_ops(raw: &str) -> Result<Vec<RowChainOp>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut ops = Vec::new();
    for token in trimmed.split(';') {
        let item = token.trim();
        if item.is_empty() {
            continue;
        }
        let op = if let Some((name, arg)) = item.split_once(':') {
            let arg = arg.trim();
            match name.trim() {
                "add_side" => RowChainOp::AddSide(
                    arg.parse::<u8>()
                        .map_err(|_| format!("invalid add_side index {arg:?}"))?,
                ),
                "sub_side" => RowChainOp::SubSide(
                    arg.parse::<u8>()
                        .map_err(|_| format!("invalid sub_side index {arg:?}"))?,
                ),
                "mul_side" => RowChainOp::MulSide(
                    arg.parse::<u8>()
                        .map_err(|_| format!("invalid mul_side index {arg:?}"))?,
                ),
                "tee_aux_out" => RowChainOp::TeeAuxOut(
                    arg.parse::<u8>()
                        .map_err(|_| format!("invalid tee_aux_out index {arg:?}"))?,
                ),
                "scale_const" => {
                    RowChainOp::ScaleConst(parse_finite_f32(arg, "scale_const")?.to_bits())
                }
                "bias_const" => {
                    RowChainOp::BiasConst(parse_finite_f32(arg, "bias_const")?.to_bits())
                }
                "clamp" => {
                    let Some((lo_s, hi_s)) = arg.split_once(',') else {
                        return Err(format!("clamp requires 'clamp:lo,hi', got {item:?}"));
                    };
                    let lo = parse_non_nan_f32(lo_s, "clamp lo")?;
                    let hi = parse_non_nan_f32(hi_s, "clamp hi")?;
                    if lo > hi {
                        return Err(format!("clamp requires lo <= hi, got {lo} > {hi}"));
                    }
                    RowChainOp::Clamp {
                        lo_bits: lo.to_bits(),
                        hi_bits: hi.to_bits(),
                    }
                }
                other => return Err(format!("unknown RowChainOp {other:?}")),
            }
        } else {
            match item {
                "silu" => RowChainOp::Silu,
                "sigmoid" => RowChainOp::Sigmoid,
                "gelu" => RowChainOp::Gelu,
                "tanh" => RowChainOp::Tanh,
                "relu_sq" => RowChainOp::ReluSq,
                "neg" => RowChainOp::Neg,
                "abs" => RowChainOp::Abs,
                "exp2" => RowChainOp::Exp2,
                "cast_round_io" => RowChainOp::CastRoundIo,
                "pre_sub_red" => RowChainOp::PreSubRed,
                "pre_div_red" => RowChainOp::PreDivRed,
                other => return Err(format!("unknown RowChainOp {other:?}")),
            }
        };
        ops.push(op);
    }
    if u16::try_from(ops.len()).is_err() {
        return Err(format!("row_chain op count {} exceeds u16::MAX", ops.len()));
    }
    Ok(ops)
}

/// Validates elementwise `RowChainOp` prologue/epilogue list invariants against `spec`.
/// Launch/ABI-param constraints (`ROW_CHAIN_MAX_ABI_PARAMS`, `weight_offset`, PDL, SMEM) are owned
/// by `validate_row_chain_spec`; both PTX emission and `rime-xla` wire encode/decode reuse both.
pub fn validate_row_chain_ops(
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    spec: RowChainSpec,
) -> Result<(), RowSpecError> {
    if spec.num_aux_outs > u32::from(u8::MAX) + 1 {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut aux_written = vec![false; spec.num_aux_outs as usize];
    for &op in pre_ops {
        if matches!(op, RowChainOp::PreSubRed | RowChainOp::PreDivRed) {
            return Err(RowSpecError::InvalidChainConfig);
        }
    }
    for &op in pre_ops.iter().chain(post_ops.iter()) {
        match op {
            RowChainOp::AddSide(i) | RowChainOp::SubSide(i) | RowChainOp::MulSide(i) => {
                if u32::from(i) >= spec.num_sides {
                    return Err(RowSpecError::InvalidChainConfig);
                }
            }
            RowChainOp::ScaleConst(b) | RowChainOp::BiasConst(b) => {
                if !f32::from_bits(b).is_finite() {
                    return Err(RowSpecError::InvalidChainConfig);
                }
            }
            RowChainOp::Clamp { lo_bits, hi_bits } => {
                let lo = f32::from_bits(lo_bits);
                let hi = f32::from_bits(hi_bits);
                if lo.is_nan() || hi.is_nan() || lo > hi {
                    return Err(RowSpecError::InvalidChainConfig);
                }
            }
            RowChainOp::PreSubRed | RowChainOp::PreDivRed => {
                if matches!(spec.reduce, RowChainReduce::None) {
                    return Err(RowSpecError::InvalidChainConfig);
                }
            }
            RowChainOp::TeeAuxOut(i) => {
                let idx = usize::from(i);
                if u32::from(i) >= spec.num_aux_outs || idx >= aux_written.len() {
                    return Err(RowSpecError::InvalidChainConfig);
                }
                aux_written[idx] = true;
            }
            _ => {}
        }
    }
    if aux_written.iter().any(|&written| !written) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    Ok(())
}

/// Emits one elementwise `RowChainOp` in-place on `%f_val` at element offset `%rd_el_off`.
fn emit_chain_op_f32(
    body: &mut Vec<String>,
    op: RowChainOp,
    io_dtype: ReductionIoDType,
    accurate: bool,
    allow_tee: bool,
) {
    let ex2 = if accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    match op {
        RowChainOp::AddSide(i) => {
            body.push(format!("add.u64 %rd_ptr, %rd_side{i}_row, %rd_el_off;"));
            emit_scalar_load_to_f32(body, "%f_side", "%rd_ptr", io_dtype);
            body.push("add.f32 %f_val, %f_val, %f_side;".into());
        }
        RowChainOp::SubSide(i) => {
            body.push(format!("add.u64 %rd_ptr, %rd_side{i}_row, %rd_el_off;"));
            emit_scalar_load_to_f32(body, "%f_side", "%rd_ptr", io_dtype);
            body.push("sub.f32 %f_val, %f_val, %f_side;".into());
        }
        RowChainOp::MulSide(i) => {
            body.push(format!("add.u64 %rd_ptr, %rd_side{i}_row, %rd_el_off;"));
            emit_scalar_load_to_f32(body, "%f_side", "%rd_ptr", io_dtype);
            body.push("mul.f32 %f_val, %f_val, %f_side;".into());
        }
        RowChainOp::ScaleConst(bits) => {
            body.push(format!("mul.f32 %f_val, %f_val, 0f{bits:08x};"));
        }
        RowChainOp::BiasConst(bits) => {
            body.push(format!("add.f32 %f_val, %f_val, 0f{bits:08x};"));
        }
        RowChainOp::Silu => {
            emit_gate_act_f32(body, "%f_val", "%f_act", None, GateActivation::Silu, accurate);
            body.push("mov.f32 %f_val, %f_act;".into());
        }
        RowChainOp::Sigmoid => {
            emit_gate_act_f32(body, "%f_val", "%f_act", None, GateActivation::Sigmoid, accurate);
            body.push("mov.f32 %f_val, %f_act;".into());
        }
        RowChainOp::Gelu => {
            // `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
            body.push("mul.f32 %f_t0, %f_val, %f_val;".into());
            body.push("mul.f32 %f_t0, %f_t0, %f_val;".into());
            body.push("fma.rn.f32 %f_t0, 0f3d372713, %f_t0, %f_val;".into());
            body.push("mul.f32 %f_t0, %f_t0, 0f3f4c422a;".into()); // sqrt(2/pi)
            body.push("mul.f32 %f_t0, %f_t0, 0f4038aa3b;".into()); // 2 * log2(e)
            body.push("min.f32 %f_t0, %f_t0, 0f42b00000;".into());
            body.push("max.f32 %f_t0, %f_t0, 0fc2b00000;".into());
            body.push(format!("{ex2} %f_t1, %f_t0;"));
            body.push("add.f32 %f_t2, %f_t1, 0f3f800000;".into());
            if accurate {
                body.push("div.rn.f32 %f_t0, %f_t1, %f_t2;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_t0, %f_t2;".into());
                body.push("mul.f32 %f_t0, %f_t1, %f_t0;".into());
            }
            body.push("mul.f32 %f_val, %f_val, %f_t0;".into());
        }
        RowChainOp::Tanh => {
            body.push("mul.f32 %f_t0, %f_val, 0f4038aa3b;".into()); // 2 * log2(e)
            body.push("min.f32 %f_t0, %f_t0, 0f42b00000;".into());
            body.push("max.f32 %f_t0, %f_t0, 0fc2b00000;".into());
            body.push(format!("{ex2} %f_t1, %f_t0;"));
            body.push("sub.f32 %f_t0, %f_t1, 0f3f800000;".into());
            body.push("add.f32 %f_t2, %f_t1, 0f3f800000;".into());
            if accurate {
                body.push("div.rn.f32 %f_val, %f_t0, %f_t2;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_t2, %f_t2;".into());
                body.push("mul.f32 %f_val, %f_t0, %f_t2;".into());
            }
        }
        RowChainOp::ReluSq => {
            body.push("max.f32 %f_val, %f_val, 0f00000000;".into());
            body.push("mul.f32 %f_val, %f_val, %f_val;".into());
        }
        RowChainOp::Neg => {
            body.push("neg.f32 %f_val, %f_val;".into());
        }
        RowChainOp::Abs => {
            body.push("abs.f32 %f_val, %f_val;".into());
        }
        RowChainOp::Exp2 => {
            body.push(format!("{ex2} %f_val, %f_val;"));
        }
        RowChainOp::Clamp { lo_bits, hi_bits } => {
            body.push(format!("max.f32 %f_val, %f_val, 0f{lo_bits:08x};"));
            body.push(format!("min.f32 %f_val, %f_val, 0f{hi_bits:08x};"));
        }
        RowChainOp::CastRoundIo => {
            emit_round_to_io_f32(body, "%f_val", io_dtype);
        }
        RowChainOp::PreSubRed => {
            body.push("sub.f32 %f_val, %f_pre, %f_red0;".into());
        }
        RowChainOp::PreDivRed => {
            if accurate {
                body.push("div.rn.f32 %f_val, %f_pre, %f_red0;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_t0, %f_red0;".into());
                body.push("mul.f32 %f_val, %f_pre, %f_t0;".into());
            }
        }
        RowChainOp::TeeAuxOut(i) => {
            if allow_tee {
                body.push(format!("add.u64 %rd_ptr, %rd_aux{i}_row, %rd_el_off;"));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_val", io_dtype);
            }
        }
    }
}

/// Emits a composable fused pointwise + optional row-reduction chain direct PTX kernel.
pub fn emit_row_chain_ptx(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_chain_ptx_with_facts(spec, pre_ops, post_ops, facts)
}

fn plan_row_chain_inner(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_row_chain_spec(spec, facts)?;
    validate_row_chain_ops(pre_ops, post_ops, spec)?;
    let threads = plan.threads_per_block;

    let has_weight = matches!(
        spec.reduce,
        RowChainReduce::RmsNorm { has_weight: true, .. }
            | RowChainReduce::LayerNorm { has_weight: true, .. }
    );
    let has_bias = matches!(spec.reduce, RowChainReduce::LayerNorm { has_bias: true, .. });

    let in_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(spec.out_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(2),
        dims: [d_any, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    for i in 0..spec.num_sides {
        params.push(PtxParam { name: format!("p_side{i}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_weight {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: in_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_bias {
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: in_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [eq_r, eq_c, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);

    for i in 0..spec.num_aux_outs {
        params.push(PtxParam { name: format!("p_aux{i}"), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 1 });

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
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: plan.total_smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        threads,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 composable row-chain kernel without emitting PTX or auditing.
pub fn plan_row_chain_with_facts(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_chain_inner(spec, pre_ops, post_ops, facts).map(|(_, planned)| planned)
}

/// Emits a composable fused pointwise + optional row-reduction chain kernel using caller facts.
pub fn emit_row_chain_ptx_with_facts(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_row_chain_inner(spec, pre_ops, post_ops, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let in_eb = spec.io_dtype.element_bytes();
    let out_eb = spec.out_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let has_weight = matches!(
        spec.reduce,
        RowChainReduce::RmsNorm { has_weight: true, .. }
            | RowChainReduce::LayerNorm { has_weight: true, .. }
    );
    let has_bias = matches!(spec.reduce, RowChainReduce::LayerNorm { has_bias: true, .. });
    let weight_offset = matches!(
        spec.reduce,
        RowChainReduce::RmsNorm { weight_offset: true, .. }
    );

    let pre_tag: String = pre_ops.iter().map(|o| o.tag()).collect::<Vec<_>>().join("_");
    let post_tag: String = post_ops.iter().map(|o| o.tag()).collect::<Vec<_>>().join("_");
    let spec_key = format!(
        "rime_rows_chain_{}_{}_to_{}_s{}_a{}_{}_{}{}{}_{}",
        spec.reduce.tag(),
        spec.io_dtype.tag(),
        spec.out_dtype.tag(),
        spec.num_sides,
        spec.num_aux_outs,
        if pre_tag.is_empty() { "id" } else { &pre_tag },
        if post_tag.is_empty() { "id" } else { &post_tag },
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_chain_{}_{}", spec.reduce.tag(), spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 4 composable fused pointwise + row-reduction chain kernel".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x];".into());
    body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    for i in 0..spec.num_sides {
        body.push(format!("ld.param.u64 %rd_side{i}, [p_side{i}];"));
        body.push(format!("cvta.to.global.u64 %rd_side{i}, %rd_side{i};"));
    }
    if has_weight {
        body.push("ld.param.u64 %rd_w, [p_w];".into());
        body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if has_bias {
        body.push("ld.param.u64 %rd_b, [p_b];".into());
        body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    for i in 0..spec.num_aux_outs {
        body.push(format!("ld.param.u64 %rd_aux{i}, [p_aux{i}];"));
        body.push(format!("cvta.to.global.u64 %rd_aux{i}, %rd_aux{i};"));
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows;".into());
    body.push("@%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0;".into());
    body.push("@%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_in_row, %rd_row_el, {in_eb};"));
    body.push(format!("mul.lo.u64 %rd_out_row, %rd_row_el, {out_eb};"));
    body.push("add.u64 %rd_x_row, %rd_x, %rd_in_row;".into());
    body.push("add.u64 %rd_o_row, %rd_out, %rd_out_row;".into());
    for i in 0..spec.num_sides {
        body.push(format!("add.u64 %rd_side{i}_row, %rd_side{i}, %rd_in_row;"));
    }
    for i in 0..spec.num_aux_outs {
        body.push(format!("add.u64 %rd_aux{i}_row, %rd_aux{i}, %rd_in_row;"));
    }

    if plan.total_smem_bytes > 0 {
        body.push("mov.u64 %rd_smem, smem_row;".into());
        body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    }
    let stage_off = plan.reduce_scratch_bytes;
    let stage_cap_elems = match plan.cache_tier {
        RowCacheTier::SmemStaged { stage_bytes } => stage_bytes / 4,
        RowCacheTier::Streaming => 0,
    };

    if matches!(spec.reduce, RowChainReduce::None) {
        // Pure single-pass pointwise chain over `[R, D]` (pre_ops then post_ops).
        body.push("mov.u32 %r_c, %r_tid;".into());
        body.push("L_PW:".into());
        body.push("setp.ge.u32 %p_done, %r_c, %r_cols;".into());
        body.push("@%p_done bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_el_off, %r_c, {in_eb};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_el_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        for &op in pre_ops {
            emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, true);
        }
        for &op in post_ops {
            emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, true);
        }
        body.push(format!("mul.wide.u32 %rd_o_off, %r_c, {out_eb};"));
        body.push("add.u64 %rd_ptr, %rd_o_row, %rd_o_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.out_dtype);
        body.push(format!("add.u32 %r_c, %r_c, {threads};"));
        body.push("bra L_PW;".into());
    } else {
        // Determine at runtime whether row fits in SMEM single-load cache (`%p_staged`).
        body.push(format!("setp.le.u32 %p_staged, %r_cols, {stage_cap_elems};"));
        body.push(format!("add.u32 %r_st_base, %r_smem_base, {stage_off};"));

        // Pass 1: load X + run `pre_ops` (+ tees once!) + optionally stage FP32 into SMEM + reduce.
        let init_acc = match spec.reduce {
            RowChainReduce::Max | RowChainReduce::Softmax => "0fff800000",
            _ => "0f00000000",
        };
        body.push(format!("mov.f32 %f_acc, {init_acc};"));
        body.push("mov.u32 %r_c, %r_tid;".into());
        body.push("L_P1:".into());
        body.push("setp.ge.u32 %p_done, %r_c, %r_cols;".into());
        body.push("@%p_done bra L_P1_END;".into());
        body.push(format!("mul.wide.u32 %rd_el_off, %r_c, {in_eb};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_el_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        for &op in pre_ops {
            emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, true);
        }
        body.push("@!%p_staged bra L_P1_NOST;".into());
        body.push("shl.b32 %r_soff, %r_c, 2;".into());
        body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_val;".into());
        body.push("L_P1_NOST:".into());
        match spec.reduce {
            RowChainReduce::Sum | RowChainReduce::Mean | RowChainReduce::LayerNorm { .. } => {
                body.push("add.f32 %f_acc, %f_acc, %f_val;".into());
            }
            RowChainReduce::Max | RowChainReduce::Softmax => {
                body.push("max.f32 %f_acc, %f_acc, %f_val;".into());
            }
            RowChainReduce::RmsNorm { .. } => {
                body.push("fma.rn.f32 %f_acc, %f_val, %f_val, %f_acc;".into());
            }
            RowChainReduce::None => {}
        }
        body.push(format!("add.u32 %r_c, %r_c, {threads};"));
        body.push("bra L_P1;".into());
        body.push("L_P1_END:".into());

        let red_op = match spec.reduce {
            RowChainReduce::Max | RowChainReduce::Softmax => ReduceOp::Max,
            _ => ReduceOp::Sum,
        };
        emit_block_reduce_f32(&mut body, "%f_acc", "%f_red0", red_op, warps, 0, "ch_r0");

        // Compute secondary reduction stats (LayerNorm variance, Softmax exp-sum, or RMS inv).
        body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_inv_cols, 0f3f800000, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
        }

        match spec.reduce {
            RowChainReduce::Mean => {
                body.push("mul.f32 %f_red0, %f_red0, %f_inv_cols;".into());
            }
            RowChainReduce::RmsNorm { .. } => {
                body.push("mul.f32 %f_t0, %f_red0, %f_inv_cols;".into());
                body.push(format!("add.f32 %f_t0, %f_t0, 0f{:08x};", spec.eps_bits));
                if spec.accurate {
                    body.push("sqrt.rn.f32 %f_t0, %f_t0;".into());
                    body.push("div.rn.f32 %f_inv_std, 0f3f800000, %f_t0;".into());
                } else {
                    body.push("rsqrt.approx.ftz.f32 %f_inv_std, %f_t0;".into());
                }
            }
            RowChainReduce::LayerNorm { .. } => {
                body.push("mul.f32 %f_mean, %f_red0, %f_inv_cols;".into());
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                body.push("mov.u32 %r_c, %r_tid;".into());
                body.push("L_P1B:".into());
                body.push("setp.ge.u32 %p_done, %r_c, %r_cols;".into());
                body.push("@%p_done bra L_P1B_END;".into());
                body.push("@!%p_staged bra L_P1B_RELOAD;".into());
                body.push("shl.b32 %r_soff, %r_c, 2;".into());
                body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_val, [%r_saddr];".into());
                body.push("bra L_P1B_USE;".into());
                body.push("L_P1B_RELOAD:".into());
                body.push(format!("mul.wide.u32 %rd_el_off, %r_c, {in_eb};"));
                body.push("add.u64 %rd_ptr, %rd_x_row, %rd_el_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
                for &op in pre_ops {
                    emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, false);
                }
                body.push("L_P1B_USE:".into());
                body.push("sub.f32 %f_t0, %f_val, %f_mean;".into());
                body.push("fma.rn.f32 %f_acc, %f_t0, %f_t0, %f_acc;".into());
                body.push(format!("add.u32 %r_c, %r_c, {threads};"));
                body.push("bra L_P1B;".into());
                body.push("L_P1B_END:".into());
                emit_block_reduce_f32(&mut body, "%f_acc", "%f_var", ReduceOp::Sum, warps, 0, "ch_v");
                body.push("mul.f32 %f_t0, %f_var, %f_inv_cols;".into());
                body.push(format!("add.f32 %f_t0, %f_t0, 0f{:08x};", spec.eps_bits));
                if spec.accurate {
                    body.push("sqrt.rn.f32 %f_t0, %f_t0;".into());
                    body.push("div.rn.f32 %f_inv_std, 0f3f800000, %f_t0;".into());
                } else {
                    body.push("rsqrt.approx.ftz.f32 %f_inv_std, %f_t0;".into());
                }
            }
            RowChainReduce::Softmax => {
                body.push("mov.f32 %f_acc, 0f00000000;".into());
                body.push("mov.u32 %r_c, %r_tid;".into());
                body.push("L_P1B:".into());
                body.push("setp.ge.u32 %p_done, %r_c, %r_cols;".into());
                body.push("@%p_done bra L_P1B_END;".into());
                body.push("@!%p_staged bra L_P1B_RELOAD;".into());
                body.push("shl.b32 %r_soff, %r_c, 2;".into());
                body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_val, [%r_saddr];".into());
                body.push("bra L_P1B_USE;".into());
                body.push("L_P1B_RELOAD:".into());
                body.push(format!("mul.wide.u32 %rd_el_off, %r_c, {in_eb};"));
                body.push("add.u64 %rd_ptr, %rd_x_row, %rd_el_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
                for &op in pre_ops {
                    emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, false);
                }
                body.push("L_P1B_USE:".into());
                body.push("sub.f32 %f_t0, %f_val, %f_red0;".into());
                body.push("mul.f32 %f_t0, %f_t0, 0f3fb8aa3b;".into());
                body.push(format!("{ex2} %f_t0, %f_t0;"));
                body.push("add.f32 %f_acc, %f_acc, %f_t0;".into());
                body.push(format!("add.u32 %r_c, %r_c, {threads};"));
                body.push("bra L_P1B;".into());
                body.push("L_P1B_END:".into());
                emit_block_reduce_f32(&mut body, "%f_acc", "%f_sum", ReduceOp::Sum, warps, 0, "ch_s");
                if spec.accurate {
                    body.push("div.rn.f32 %f_inv_std, 0f3f800000, %f_sum;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_inv_std, %f_sum;".into());
                }
            }
            RowChainReduce::Sum | RowChainReduce::Max | RowChainReduce::None => {}
        }

        // Pass 2: apply normalization / reduction transform + `post_ops` + store `p_out`.
        body.push("mov.u32 %r_c, %r_tid;".into());
        body.push("L_P2:".into());
        body.push("setp.ge.u32 %p_done, %r_c, %r_cols;".into());
        body.push("@%p_done bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_el_off, %r_c, {in_eb};"));
        body.push("@!%p_staged bra L_P2_RELOAD;".into());
        body.push("shl.b32 %r_soff, %r_c, 2;".into());
        body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_val, [%r_saddr];".into());
        body.push("bra L_P2_USE;".into());
        body.push("L_P2_RELOAD:".into());
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_el_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        for &op in pre_ops {
            emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, false);
        }
        body.push("L_P2_USE:".into());
        body.push("mov.f32 %f_pre, %f_val;".into());
        match spec.reduce {
            RowChainReduce::Sum | RowChainReduce::Max | RowChainReduce::Mean => {
                // Expose the broadcast reduced statistic directly; explicit centering/normalization
                // is requested via post-ops (`PreSubRed`, `PreDivRed`).
                body.push("mov.f32 %f_val, %f_red0;".into());
            }
            RowChainReduce::RmsNorm { .. } => {
                body.push("mul.f32 %f_val, %f_val, %f_inv_std;".into());
                if has_weight {
                    body.push("add.u64 %rd_ptr, %rd_w, %rd_el_off;".into());
                    emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
                    if weight_offset {
                        body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                    }
                    body.push("mul.f32 %f_val, %f_val, %f_w;".into());
                }
            }
            RowChainReduce::LayerNorm { .. } => {
                body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
                body.push("mul.f32 %f_val, %f_val, %f_inv_std;".into());
                if has_weight {
                    body.push("add.u64 %rd_ptr, %rd_w, %rd_el_off;".into());
                    emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
                    body.push("mul.f32 %f_val, %f_val, %f_w;".into());
                }
                if has_bias {
                    body.push("add.u64 %rd_ptr, %rd_b, %rd_el_off;".into());
                    emit_scalar_load_to_f32(&mut body, "%f_b", "%rd_ptr", spec.io_dtype);
                    body.push("add.f32 %f_val, %f_val, %f_b;".into());
                }
            }
            RowChainReduce::Softmax => {
                body.push("sub.f32 %f_t0, %f_val, %f_red0;".into());
                body.push("mul.f32 %f_t0, %f_t0, 0f3fb8aa3b;".into());
                body.push(format!("{ex2} %f_t0, %f_t0;"));
                body.push("mul.f32 %f_val, %f_t0, %f_inv_std;".into());
            }
            RowChainReduce::None => {}
        }
        for &op in post_ops {
            emit_chain_op_f32(&mut body, op, spec.io_dtype, spec.accurate, true);
        }
        body.push(format!("mul.wide.u32 %rd_o_off, %r_c, {out_eb};"));
        body.push("add.u64 %rd_ptr, %rd_o_row, %rd_o_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.out_dtype);
        body.push(format!("add.u32 %r_c, %r_c, {threads};"));
        body.push("bra L_P2;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_regs: Vec<String> = vec![
        "%rd_x", "%rd_w", "%rd_b", "%rd_out", "%rd_smem", "%rd_row_el", "%rd_in_row",
        "%rd_out_row", "%rd_x_row", "%rd_o_row", "%rd_el_off", "%rd_o_off", "%rd_ptr",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for i in 0..spec.num_sides {
        u64_regs.push(format!("%rd_side{i}"));
        u64_regs.push(format!("%rd_side{i}_row"));
    }
    for i in 0..spec.num_aux_outs {
        u64_regs.push(format!("%rd_aux{i}"));
        u64_regs.push(format!("%rd_aux{i}_row"));
    }
    let u64_refs: Vec<&str> = u64_regs.iter().map(String::as_str).collect();

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_done", "%p_staged", "%p_lane0", "%p_w0", "%p_inw", "%p_sig_zero"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_c",
                "%r_smem_base", "%r_st_base", "%r_soff", "%r_saddr", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_val", "%f_pre", "%f_side", "%f_act", "%f_t0", "%f_t1", "%f_t2", "%f_acc",
                "%f_red0", "%f_mean", "%f_var", "%f_sum", "%f_cols", "%f_inv_cols", "%f_inv_std",
                "%f_w", "%f_b", "%f_shfl", "%f_wacc", "%f_sig", "%f_exp", "%f_sig_tmp",
                "%f_one_m_sig",
            ],
        ),
    ];

    finalize_planned_row_kernel(
        Emitter::RowChain,
        facts,
        planned,
        kernel_name,
        (plan.total_smem_bytes > 0).then(|| "smem_row".into()),
        reg_decls,
        body,
    )
}
