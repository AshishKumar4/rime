//! Generic composable fused pointwise + row-reduction chain direct PTX emitter (`sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).
//!
//! Driven directly by an ordered IR slice of `RowChainOp` (pre-reduction prologue + optional
//! reduction/normalization + post-reduction epilogue), absorbing arbitrary pad/cast/add/scale/act/
//! residual/norm/softmax chains into ONE zero-spill `LDG.E.128` PTX kernel with SMEM single-load
//! staging (and automatic streaming fallback for arbitrarily wide rows, zero static width cap).

use rime_schedule::ir::LaunchVariant;
use rime_schedule::tile_graph::{RowOutputKind, TiledProgram, build_tiled_row_program};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    emit_tiled_row_program_kernel, hook_dtype_to_scalar, io_to_hook_dtype, plan_tiled_row_program,
};
use crate::codegen::hooks::{Binary, Builder, Dtype, HookError, Index, Program, Unary, Value};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    GateActivation, RowCacheTier, RowChainReduce, RowChainSpec, RowLaunchPlan, RowSpecError,
    validate_row_chain_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, ReduceOp, emit_block_reduce_f32, emit_gate_act_f32,
    emit_or_aligned_ptr, emit_round_to_io_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_v4_global_load_to_f32, emit_v4_global_store_from_f32, emit_vec_global_store_matching,
    finalize_planned_row_kernel, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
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

const V_REGS: [&str; 8] = ["%f_v0", "%f_v1", "%f_v2", "%f_v3", "%f_v4", "%f_v5", "%f_v6", "%f_v7"];
const S_REGS: [&str; 8] = ["%f_s0", "%f_s1", "%f_s2", "%f_s3", "%f_s4", "%f_s5", "%f_s6", "%f_s7"];
const P_REGS: [&str; 8] = ["%f_p0", "%f_p1", "%f_p2", "%f_p3", "%f_p4", "%f_p5", "%f_p6", "%f_p7"];

/// Emits one elementwise `RowChainOp` across `lanes` (`1` scalar or `vec_elems` 128-bit vector)
/// in `V_REGS[..lanes]` at byte offset `%rd_el_off` (in `io_dtype` units).
fn emit_chain_op_f32(
    body: &mut Vec<String>,
    op: RowChainOp,
    lanes: usize,
    io_dtype: ReductionIoDType,
    accurate: bool,
    allow_tee: bool,
) {
    let ex2 = if accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let v = &V_REGS[..lanes];
    let s = &S_REGS[..lanes];
    let p = &P_REGS[..lanes];
    let load_side = |body: &mut Vec<String>, i: u8| {
        body.push(format!("add.u64 %rd_ptr, %rd_side{i}, %rd_el_off;"));
        if lanes == 1 {
            emit_scalar_load_to_f32(body, s[0], "%rd_ptr", io_dtype);
        } else {
            emit_v4_global_load_to_f32(body, s, "%rd_ptr", io_dtype);
        }
    };
    match op {
        RowChainOp::AddSide(i) => {
            load_side(body, i);
            for k in 0..lanes {
                body.push(format!("add.f32 {}, {}, {};", v[k], v[k], s[k]));
            }
        }
        RowChainOp::SubSide(i) => {
            load_side(body, i);
            for k in 0..lanes {
                body.push(format!("sub.f32 {}, {}, {};", v[k], v[k], s[k]));
            }
        }
        RowChainOp::MulSide(i) => {
            load_side(body, i);
            for k in 0..lanes {
                body.push(format!("mul.f32 {}, {}, {};", v[k], v[k], s[k]));
            }
        }
        RowChainOp::ScaleConst(bits) => {
            for &vk in v {
                body.push(format!("mul.f32 {vk}, {vk}, 0f{bits:08x};"));
            }
        }
        RowChainOp::BiasConst(bits) => {
            for &vk in v {
                body.push(format!("add.f32 {vk}, {vk}, 0f{bits:08x};"));
            }
        }
        RowChainOp::Silu => {
            for &vk in v {
                emit_gate_act_f32(body, vk, "%f_act", None, GateActivation::Silu, accurate);
                body.push(format!("mov.f32 {vk}, %f_act;"));
            }
        }
        RowChainOp::Sigmoid => {
            for &vk in v {
                emit_gate_act_f32(body, vk, "%f_act", None, GateActivation::Sigmoid, accurate);
                body.push(format!("mov.f32 {vk}, %f_act;"));
            }
        }
        RowChainOp::Gelu => {
            // `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
            for &vk in v {
                body.push(format!("mul.f32 %f_t0, {vk}, {vk};"));
                body.push(format!("mul.f32 %f_t0, %f_t0, {vk};"));
                body.push(format!("fma.rn.f32 %f_t0, 0f3d372713, %f_t0, {vk};"));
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
                body.push(format!("mul.f32 {vk}, {vk}, %f_t0;"));
            }
        }
        RowChainOp::Tanh => {
            for &vk in v {
                body.push(format!("mul.f32 %f_t0, {vk}, 0f4038aa3b;")); // 2 * log2(e)
                body.push("min.f32 %f_t0, %f_t0, 0f42b00000;".into());
                body.push("max.f32 %f_t0, %f_t0, 0fc2b00000;".into());
                body.push(format!("{ex2} %f_t1, %f_t0;"));
                body.push("sub.f32 %f_t0, %f_t1, 0f3f800000;".into());
                body.push("add.f32 %f_t2, %f_t1, 0f3f800000;".into());
                if accurate {
                    body.push(format!("div.rn.f32 {vk}, %f_t0, %f_t2;"));
                } else {
                    body.push("rcp.approx.ftz.f32 %f_t2, %f_t2;".into());
                    body.push(format!("mul.f32 {vk}, %f_t0, %f_t2;"));
                }
            }
        }
        RowChainOp::ReluSq => {
            for &vk in v {
                body.push(format!("max.f32 {vk}, {vk}, 0f00000000;"));
                body.push(format!("mul.f32 {vk}, {vk}, {vk};"));
            }
        }
        RowChainOp::Neg => {
            for &vk in v {
                body.push(format!("neg.f32 {vk}, {vk};"));
            }
        }
        RowChainOp::Abs => {
            for &vk in v {
                body.push(format!("abs.f32 {vk}, {vk};"));
            }
        }
        RowChainOp::Exp2 => {
            for &vk in v {
                body.push(format!("{ex2} {vk}, {vk};"));
            }
        }
        RowChainOp::Clamp { lo_bits, hi_bits } => {
            for &vk in v {
                body.push(format!("max.f32 {vk}, {vk}, 0f{lo_bits:08x};"));
                body.push(format!("min.f32 {vk}, {vk}, 0f{hi_bits:08x};"));
            }
        }
        RowChainOp::CastRoundIo => {
            for &vk in v {
                emit_round_to_io_f32(body, vk, io_dtype);
            }
        }
        RowChainOp::PreSubRed => {
            for k in 0..lanes {
                body.push(format!("sub.f32 {}, {}, %f_red0;", v[k], p[k]));
            }
        }
        RowChainOp::PreDivRed => {
            if accurate {
                for k in 0..lanes {
                    body.push(format!("div.rn.f32 {}, {}, %f_red0;", v[k], p[k]));
                }
            } else {
                body.push("rcp.approx.ftz.f32 %f_t0, %f_red0;".into());
                for k in 0..lanes {
                    body.push(format!("mul.f32 {}, {}, %f_t0;", v[k], p[k]));
                }
            }
        }
        RowChainOp::TeeAuxOut(i) => {
            if allow_tee {
                body.push(format!("add.u64 %rd_ptr, %rd_aux{i}, %rd_el_off;"));
                if lanes == 1 {
                    emit_scalar_store_from_f32(body, "%rd_ptr", v[0], io_dtype);
                } else {
                    emit_v4_global_store_from_f32(body, "%rd_ptr", v, io_dtype);
                }
            }
        }
    }
}

/// Walks `[0, cols)` in `vec_elems`-wide 128-bit chunks (`%rd_c < %rd_vlim`), then finishes
/// `[%rd_vlim, cols)` in scalar mode: `chunked_scalar = true` keeps exact per-thread chunked
/// reduction order across alignment (reduction passes `P1`/`P1B`), while `chunked_scalar = false`
/// uses warp-coalesced `stride = threads` steps (output passes `PW`/`P2`, `coalesced-stores` clean).
fn emit_chain_chunks(
    body: &mut Vec<String>,
    tag: &str,
    threads: u32,
    vec_elems: u32,
    in_eb: u32,
    chunked_scalar: bool,
    mut emit_body: impl FnMut(&mut Vec<String>, usize),
) {
    let chunk_step = u64::from(threads) * u64::from(vec_elems);
    body.push(format!("mul.wide.u32 %rd_c, %r_tid, {vec_elems};"));
    body.push(format!("L_{tag}_V:"));
    body.push("setp.ge.u64 %p_done, %rd_c, %rd_vlim;".into());
    body.push(format!("@%p_done bra L_{tag}_S;"));
    body.push(format!("mul.lo.u64 %rd_el_off, %rd_c, {in_eb};"));
    emit_body(body, vec_elems as usize);
    body.push(format!("add.u64 %rd_c, %rd_c, {chunk_step};"));
    body.push(format!("bra L_{tag}_V;"));
    body.push(format!("L_{tag}_S:"));
    if chunked_scalar {
        body.push("setp.ge.u64 %p_done, %rd_c, %rd_cols;".into());
        body.push(format!("@%p_done bra L_{tag}_END;"));
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}_SK:"));
        body.push(format!("setp.ge.u32 %p_done, %r_k, {vec_elems};"));
        body.push(format!("@%p_done bra L_{tag}_SNEXT;"));
        body.push("cvt.u64.u32 %rd_k, %r_k;".into());
        body.push("add.u64 %rd_col, %rd_c, %rd_k;".into());
        body.push("setp.ge.u64 %p_done, %rd_col, %rd_cols;".into());
        body.push(format!("@%p_done bra L_{tag}_SNEXT;"));
        body.push(format!("mul.lo.u64 %rd_el_off, %rd_col, {in_eb};"));
        emit_body(body, 1);
        body.push("add.u32 %r_k, %r_k, 1;".into());
        body.push(format!("bra L_{tag}_SK;"));
        body.push(format!("L_{tag}_SNEXT:"));
        body.push(format!("add.u64 %rd_c, %rd_c, {chunk_step};"));
        body.push(format!("bra L_{tag}_S;"));
    } else {
        body.push("cvt.u64.u32 %rd_k, %r_tid;".into());
        body.push("add.u64 %rd_col, %rd_vlim, %rd_k;".into());
        body.push(format!("L_{tag}_SK:"));
        body.push("setp.ge.u64 %p_done, %rd_col, %rd_cols;".into());
        body.push(format!("@%p_done bra L_{tag}_END;"));
        body.push(format!("mul.lo.u64 %rd_el_off, %rd_col, {in_eb};"));
        emit_body(body, 1);
        body.push(format!("add.u64 %rd_col, %rd_col, {threads};"));
        body.push(format!("bra L_{tag}_SK;"));
    }
    body.push(format!("L_{tag}_END:"));
}

fn emit_smem_stage_io(body: &mut Vec<String>, lanes: usize, store: bool) {
    let col_reg = if lanes == 1 { "%rd_col" } else { "%rd_c" };
    body.push(format!("cvt.u32.u64 %r_soff, {col_reg};"));
    body.push("shl.b32 %r_soff, %r_soff, 2;".into());
    body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
    let emit_transfer = |body: &mut Vec<String>, ty: &str, regs: &str| {
        if store {
            body.push(format!("st.shared.{ty} [%r_saddr], {regs};"));
        } else {
            body.push(format!("ld.shared.{ty} {regs}, [%r_saddr];"));
        }
    };
    if lanes == 1 {
        emit_transfer(body, "f32", "%f_v0");
    } else {
        emit_transfer(body, "v4.f32", "{%f_v0, %f_v1, %f_v2, %f_v3}");
        if lanes == 8 {
            body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
            emit_transfer(body, "v4.f32", "{%f_v4, %f_v5, %f_v6, %f_v7}");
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

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
    });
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

fn build_row_chain_pointwise_program(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
) -> Result<Program, HookError> {
    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let out_dt = io_to_hook_dtype(spec.out_dtype);
    let mut b = Builder::new(0);
    let mut cur = b.side(io_dt, Index::ELEMENT)?;
    let mut side_vals: Vec<Value> = Vec::with_capacity(spec.num_sides as usize);
    for _ in 0..spec.num_sides {
        side_vals.push(b.side(io_dt, Index::ELEMENT)?);
    }
    let mut aux_vals: Vec<Option<Value>> = vec![None; spec.num_aux_outs as usize];
    for &op in pre_ops.iter().chain(post_ops.iter()) {
        cur = match op {
            RowChainOp::AddSide(i) => b.binary(Binary::Add, cur, side_vals[usize::from(i)])?,
            RowChainOp::SubSide(i) => b.binary(Binary::Sub, cur, side_vals[usize::from(i)])?,
            RowChainOp::MulSide(i) => b.binary(Binary::Mul, cur, side_vals[usize::from(i)])?,
            RowChainOp::ScaleConst(bits) => {
                let c = b.constant_bits(bits)?;
                b.binary(Binary::Mul, cur, c)?
            }
            RowChainOp::BiasConst(bits) => {
                let c = b.constant_bits(bits)?;
                b.binary(Binary::Add, cur, c)?
            }
            RowChainOp::Silu => b.unary(Unary::Silu, cur)?,
            RowChainOp::Sigmoid => b.unary(Unary::Sigmoid, cur)?,
            RowChainOp::Gelu => b.unary(Unary::GeluTanh, cur)?,
            RowChainOp::Tanh => b.unary(Unary::Tanh, cur)?,
            RowChainOp::ReluSq => {
                let z = b.constant(0.0)?;
                let m = b.binary(Binary::Max, cur, z)?;
                b.binary(Binary::Mul, m, m)?
            }
            RowChainOp::Neg => b.unary(Unary::Neg, cur)?,
            RowChainOp::Abs => b.unary(Unary::Abs, cur)?,
            RowChainOp::Exp2 => b.unary(Unary::Exp2, cur)?,
            RowChainOp::Clamp { lo_bits, hi_bits } => {
                let lo = b.constant_bits(lo_bits)?;
                let hi = b.constant_bits(hi_bits)?;
                let m = b.binary(Binary::Max, cur, lo)?;
                b.binary(Binary::Min, m, hi)?
            }
            RowChainOp::CastRoundIo => {
                if io_dt == Dtype::F32 {
                    cur
                } else {
                    b.round(io_dt, cur)?
                }
            }
            RowChainOp::TeeAuxOut(i) => {
                aux_vals[usize::from(i)] = Some(cur);
                cur
            }
            RowChainOp::PreSubRed | RowChainOp::PreDivRed => return Err(HookError::Unreadable),
        };
    }
    b.output(cur, out_dt)?;
    for aux in aux_vals {
        let v = aux.ok_or(HookError::NoOutput)?;
        b.output(v, io_dt)?;
    }
    b.finish()
}

fn build_row_chain_pointwise_tiled_program(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    validate_row_chain_ops(pre_ops, post_ops, spec)?;
    let plan = validate_row_chain_spec(spec, facts)?;
    let program = build_row_chain_pointwise_program(spec, pre_ops, post_ops)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let pre_tag: String = pre_ops.iter().map(|o| o.tag()).collect::<Vec<_>>().join("_");
    let post_tag: String = post_ops.iter().map(|o| o.tag()).collect::<Vec<_>>().join("_");
    let spec_key = format!(
        "rime_rows_chain_none_{}_to_{}_s{}_a{}_t{threads}_st0|pre{}:{}|post{}:{}{}{}_{}",
        spec.io_dtype.tag(),
        spec.out_dtype.tag(),
        spec.num_sides,
        spec.num_aux_outs,
        pre_ops.len(),
        if pre_tag.is_empty() { "id" } else { &pre_tag },
        post_ops.len(),
        if post_tag.is_empty() { "id" } else { &post_tag },
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_chain_none_{}", spec.io_dtype.tag()),
        &spec_key,
    );
    let input_dtypes: Vec<_> = program
        .sides()
        .iter()
        .map(|s| hook_dtype_to_scalar(s.dtype))
        .collect();
    let outputs: Vec<_> = program
        .outputs()
        .iter()
        .map(|o| (hook_dtype_to_scalar(o.dtype), RowOutputKind::Row))
        .collect();
    build_tiled_row_program(
        kernel_name,
        LaunchVariant::Main,
        threads,
        plan.min_cta_per_sm,
        spec.row_width_hint,
        spec.accurate,
        spec.uses_pdl,
        program.canonical(),
        &input_dtypes,
        &outputs,
        0,
    )
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

/// Plans a Stage 4 composable row-chain kernel without emitting PTX or auditing.
pub fn plan_row_chain_with_facts(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    if matches!(spec.reduce, RowChainReduce::None) {
        let tiled = build_row_chain_pointwise_tiled_program(spec, pre_ops, post_ops, facts)?;
        return plan_tiled_row_program(&tiled, facts);
    }
    plan_row_chain_inner(spec, pre_ops, post_ops, facts).map(|(_, planned)| planned)
}

/// Emits a composable fused pointwise + optional row-reduction chain kernel using caller facts.
pub fn emit_row_chain_ptx_with_facts(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    if matches!(spec.reduce, RowChainReduce::None) {
        let tiled = build_row_chain_pointwise_tiled_program(spec, pre_ops, post_ops, facts)?;
        return emit_tiled_row_program_kernel(&tiled, Emitter::RowChain, facts);
    }
    let (plan, planned) = plan_row_chain_inner(spec, pre_ops, post_ops, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let in_eb = spec.io_dtype.element_bytes();
    let out_eb = spec.out_dtype.element_bytes();
    let vec_elems = plan.vec_elems;
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let stage_off = plan.reduce_scratch_bytes;
    let stage_cap_elems = match plan.cache_tier {
        RowCacheTier::SmemStaged { stage_bytes } => stage_bytes / 4,
        RowCacheTier::Streaming => 0,
    };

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
    let uses_pre = post_ops
        .iter()
        .any(|op| matches!(op, RowChainOp::PreSubRed | RowChainOp::PreDivRed));

    let pre_tag: String = pre_ops.iter().map(|o| o.tag()).collect::<Vec<_>>().join("_");
    let post_tag: String = post_ops.iter().map(|o| o.tag()).collect::<Vec<_>>().join("_");
    let reduce_key = match spec.reduce {
        RowChainReduce::RmsNorm { has_weight, weight_offset } => format!(
            "rmsnorm_w{}_wo{}_eps{:08x}",
            u8::from(has_weight),
            u8::from(weight_offset),
            spec.eps_bits
        ),
        RowChainReduce::LayerNorm { has_weight, has_bias } => format!(
            "layernorm_w{}_b{}_eps{:08x}",
            u8::from(has_weight),
            u8::from(has_bias),
            spec.eps_bits
        ),
        other => other.tag().to_string(),
    };
    let spec_key = format!(
        "rime_rows_chain_{reduce_key}_{}_to_{}_s{}_a{}_t{threads}_st{stage_cap_elems}|pre{}:{}|post{}:{}{}{}_{}",
        spec.io_dtype.tag(),
        spec.out_dtype.tag(),
        spec.num_sides,
        spec.num_aux_outs,
        pre_ops.len(),
        if pre_tag.is_empty() { "id" } else { &pre_tag },
        post_ops.len(),
        if post_tag.is_empty() { "id" } else { &post_tag },
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_chain_{}_{}", spec.reduce.tag(), spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 composable fused pointwise + row-reduction chain kernel (128-bit vectorized)".into());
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

    body.push("cvt.u64.u32 %rd_cols, %r_cols;".into());
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_in_row, %rd_row_el, {in_eb};"));
    body.push(format!("mul.lo.u64 %rd_out_row, %rd_row_el, {out_eb};"));
    body.push("add.u64 %rd_x, %rd_x, %rd_in_row;".into());
    body.push("add.u64 %rd_out, %rd_out, %rd_out_row;".into());
    for i in 0..spec.num_sides {
        body.push(format!("add.u64 %rd_side{i}, %rd_side{i}, %rd_in_row;"));
    }
    for i in 0..spec.num_aux_outs {
        body.push(format!("add.u64 %rd_aux{i}, %rd_aux{i}, %rd_in_row;"));
    }

    // Per-pointer runtime vector alignment (`16 B` for input/side/aux/weight/bias, `(vec_elems * out_eb).min(16)`
    // for `p_out`, so `F32 -> BF16` vectorizes on 8B-aligned rows too). Misaligned rows fall through to the
    // exact same `vec_elems`-chunked scalar order (`%rd_vlim = 0`).
    body.push("mov.u64 %rd_al, 0;".into());
    emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_x", 16);
    for i in 0..spec.num_sides {
        emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_side{i}"), 16);
    }
    for i in 0..spec.num_aux_outs {
        emit_or_aligned_ptr(&mut body, "%rd_al", &format!("%rd_aux{i}"), 16);
    }
    if has_weight {
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_w", 16);
    }
    if has_bias {
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_b", 16);
    }
    emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_out", (vec_elems * out_eb).min(16));
    body.push("and.b64 %rd_al, %rd_al, 15;".into());
    body.push("setp.eq.u64 %p_vec, %rd_al, 0;".into());
    let vec_shift = vec_elems.trailing_zeros();
    body.push(format!("shr.u64 %rd_vlim, %rd_cols, {vec_shift};"));
    body.push(format!("shl.b64 %rd_vlim, %rd_vlim, {vec_shift};"));
    body.push("@!%p_vec mov.u64 %rd_vlim, 0;".into());

    if plan.total_smem_bytes > 0 {
        body.push("mov.u64 %rd_smem, smem_row;".into());
        body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    }

    let load_x_and_pre = |body: &mut Vec<String>, lanes: usize, allow_tee: bool| {
        body.push("add.u64 %rd_ptr, %rd_x, %rd_el_off;".into());
        if lanes == 1 {
            emit_scalar_load_to_f32(body, "%f_v0", "%rd_ptr", spec.io_dtype);
        } else {
            emit_v4_global_load_to_f32(body, &V_REGS[..lanes], "%rd_ptr", spec.io_dtype);
        }
        for &op in pre_ops {
            emit_chain_op_f32(body, op, lanes, spec.io_dtype, spec.accurate, allow_tee);
        }
    };
    let store_out = |body: &mut Vec<String>, lanes: usize| {
        if lanes == 1 {
            body.push(format!("mul.lo.u64 %rd_o_off, %rd_col, {out_eb};"));
            body.push("add.u64 %rd_ptr, %rd_out, %rd_o_off;".into());
            emit_scalar_store_from_f32(body, "%rd_ptr", "%f_v0", spec.out_dtype);
        } else {
            emit_vec_global_store_matching(
                body, "%rd_out", "%rd_el_off", "%rd_ptr", &V_REGS[..lanes], spec.io_dtype, spec.out_dtype,
            );
        }
    };

    // Reduction chain (`RowChainReduce::None` already lowered above via `TiledProgram` -> `cute::schedule::rows`).
    {
        // Determine at runtime whether row fits in SMEM single-load cache (`%p_staged`) when staging is provisioned.
        if stage_cap_elems > 0 {
            body.push(format!("setp.le.u32 %p_staged, %r_cols, {stage_cap_elems};"));
            body.push(format!("add.u32 %r_st_base, %r_smem_base, {stage_off};"));
        }

        // Pass 1: load X + run `pre_ops` (+ tees once!) + optionally stage FP32 into SMEM + reduce.
        let init_acc = match spec.reduce {
            RowChainReduce::Max | RowChainReduce::Softmax => "0fff800000",
            _ => "0f00000000",
        };
        body.push(format!("mov.f32 %f_acc, {init_acc};"));
        emit_chain_chunks(&mut body, "P1", threads, vec_elems, in_eb, true, |body, lanes| {
            let ltag = if lanes == 1 { "S" } else { "V" };
            load_x_and_pre(body, lanes, true);
            if stage_cap_elems > 0 {
                body.push(format!("@!%p_staged bra L_P1_NOST_{ltag};"));
                emit_smem_stage_io(body, lanes, true);
                body.push(format!("L_P1_NOST_{ltag}:"));
            }
            for &vk in &V_REGS[..lanes] {
                match spec.reduce {
                    RowChainReduce::Sum | RowChainReduce::Mean | RowChainReduce::LayerNorm { .. } => {
                        body.push(format!("add.f32 %f_acc, %f_acc, {vk};"));
                    }
                    RowChainReduce::Max | RowChainReduce::Softmax => {
                        body.push(format!("max.f32 %f_acc, %f_acc, {vk};"));
                    }
                    RowChainReduce::RmsNorm { .. } => {
                        body.push(format!("fma.rn.f32 %f_acc, {vk}, {vk}, %f_acc;"));
                    }
                    RowChainReduce::None => {}
                }
            }
        });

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

        let load_staged_or_reload = |body: &mut Vec<String>, pass_tag: &str, lanes: usize| {
            if stage_cap_elems == 0 {
                load_x_and_pre(body, lanes, false);
                return;
            }
            let ltag = if lanes == 1 { "S" } else { "V" };
            body.push(format!("@!%p_staged bra L_{pass_tag}_RELOAD_{ltag};"));
            emit_smem_stage_io(body, lanes, false);
            body.push(format!("bra L_{pass_tag}_USE_{ltag};"));
            body.push(format!("L_{pass_tag}_RELOAD_{ltag}:"));
            load_x_and_pre(body, lanes, false);
            body.push(format!("L_{pass_tag}_USE_{ltag}:"));
        };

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
                emit_chain_chunks(&mut body, "P1B", threads, vec_elems, in_eb, true, |body, lanes| {
                    load_staged_or_reload(body, "P1B", lanes);
                    for &vk in &V_REGS[..lanes] {
                        body.push(format!("sub.f32 %f_t0, {vk}, %f_mean;"));
                        body.push("fma.rn.f32 %f_acc, %f_t0, %f_t0, %f_acc;".into());
                    }
                });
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
                emit_chain_chunks(&mut body, "P1B", threads, vec_elems, in_eb, true, |body, lanes| {
                    load_staged_or_reload(body, "P1B", lanes);
                    for &vk in &V_REGS[..lanes] {
                        body.push(format!("sub.f32 %f_t0, {vk}, %f_red0;"));
                        body.push("mul.f32 %f_t0, %f_t0, 0f3fb8aa3b;".into());
                        body.push(format!("{ex2} %f_t0, %f_t0;"));
                        body.push("add.f32 %f_acc, %f_acc, %f_t0;".into());
                    }
                });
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
        let load_param_vec = |body: &mut Vec<String>, base_reg: &str, lanes: usize| {
            body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_el_off;"));
            if lanes == 1 {
                emit_scalar_load_to_f32(body, "%f_s0", "%rd_ptr", spec.io_dtype);
            } else {
                emit_v4_global_load_to_f32(body, &S_REGS[..lanes], "%rd_ptr", spec.io_dtype);
            }
        };
        emit_chain_chunks(&mut body, "P2", threads, vec_elems, in_eb, false, |body, lanes| {
            load_staged_or_reload(body, "P2", lanes);
            if uses_pre {
                for k in 0..lanes {
                    body.push(format!("mov.f32 {}, {};", P_REGS[k], V_REGS[k]));
                }
            }
            match spec.reduce {
                RowChainReduce::Sum | RowChainReduce::Max | RowChainReduce::Mean => {
                    for &vk in &V_REGS[..lanes] {
                        body.push(format!("mov.f32 {vk}, %f_red0;"));
                    }
                }
                RowChainReduce::RmsNorm { .. } => {
                    for &vk in &V_REGS[..lanes] {
                        body.push(format!("mul.f32 {vk}, {vk}, %f_inv_std;"));
                    }
                    if has_weight {
                        load_param_vec(body, "%rd_w", lanes);
                        for k in 0..lanes {
                            if weight_offset {
                                body.push(format!("add.f32 {}, {}, 0f3f800000;", S_REGS[k], S_REGS[k]));
                            }
                            body.push(format!("mul.f32 {}, {}, {};", V_REGS[k], V_REGS[k], S_REGS[k]));
                        }
                    }
                }
                RowChainReduce::LayerNorm { .. } => {
                    for &vk in &V_REGS[..lanes] {
                        body.push(format!("sub.f32 {vk}, {vk}, %f_mean;"));
                        body.push(format!("mul.f32 {vk}, {vk}, %f_inv_std;"));
                    }
                    if has_weight {
                        load_param_vec(body, "%rd_w", lanes);
                        for k in 0..lanes {
                            body.push(format!("mul.f32 {}, {}, {};", V_REGS[k], V_REGS[k], S_REGS[k]));
                        }
                    }
                    if has_bias {
                        load_param_vec(body, "%rd_b", lanes);
                        for k in 0..lanes {
                            body.push(format!("add.f32 {}, {}, {};", V_REGS[k], V_REGS[k], S_REGS[k]));
                        }
                    }
                }
                RowChainReduce::Softmax => {
                    for &vk in &V_REGS[..lanes] {
                        body.push(format!("sub.f32 %f_t0, {vk}, %f_red0;"));
                        body.push("mul.f32 %f_t0, %f_t0, 0f3fb8aa3b;".into());
                        body.push(format!("{ex2} %f_t0, %f_t0;"));
                        body.push(format!("mul.f32 {vk}, %f_t0, %f_inv_std;"));
                    }
                }
                RowChainReduce::None => {}
            }
            for &op in post_ops {
                emit_chain_op_f32(body, op, lanes, spec.io_dtype, spec.accurate, true);
            }
            store_out(body, lanes);
        });
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut u64_regs: Vec<String> = vec![
        "%rd_x", "%rd_w", "%rd_b", "%rd_out", "%rd_smem", "%rd_row_el", "%rd_in_row",
        "%rd_out_row", "%rd_cols", "%rd_vlim", "%rd_al", "%rd_c", "%rd_k", "%rd_col",
        "%rd_el_off", "%rd_o_off", "%rd_ptr",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for i in 0..spec.num_sides {
        u64_regs.push(format!("%rd_side{i}"));
    }
    for i in 0..spec.num_aux_outs {
        u64_regs.push(format!("%rd_aux{i}"));
    }
    let u64_refs: Vec<&str> = u64_regs.iter().map(String::as_str).collect();

    let mut f32_regs: Vec<&str> = vec![
        "%f_act", "%f_t0", "%f_t1", "%f_t2", "%f_acc", "%f_red0", "%f_mean", "%f_var", "%f_sum",
        "%f_cols", "%f_inv_cols", "%f_inv_std", "%f_shfl", "%f_wacc", "%f_sig", "%f_exp",
        "%f_sig_tmp", "%f_one_m_sig",
    ];
    let vec_n = vec_elems as usize;
    f32_regs.extend_from_slice(&V_REGS[..vec_n]);
    f32_regs.extend_from_slice(&S_REGS[..vec_n]);
    if uses_pre {
        f32_regs.extend_from_slice(&P_REGS[..vec_n]);
    }

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_done", "%p_staged", "%p_vec", "%p_lane0", "%p_w0", "%p_inw", "%p_sig_zero"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%b_shfl_in", "%b_shfl_out", "%b_cvt", "%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_k",
                "%r_smem_base", "%r_st_base", "%r_soff", "%r_saddr", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &u64_refs),
        PtxRegDecl::named(PtxType::F32, &f32_regs),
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
