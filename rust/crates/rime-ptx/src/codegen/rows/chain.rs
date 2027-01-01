//! Generic composable fused pointwise + row-reduction chain lowered onto unified `TiledProgram`
//! (`TileOpAttachment::RowProgram` / `TileOpAttachment::RowReduceProgram` -> `cute/schedule/rows.rs`,
//! `#![forbid(unsafe_code)]`).
//!
//! Driven directly by an ordered IR slice of `RowChainOp` (pre-reduction prologue + optional
//! reduction/normalization + post-reduction epilogue), absorbing arbitrary pad/cast/add/scale/act/
//! residual/norm/softmax chains into ONE certified zero-spill `LDG.E.128` PTX kernel with SMEM
//! single-load staging and automatic streaming fallback for arbitrarily wide rows.

use std::collections::HashMap;

use rime_schedule::ir::LaunchVariant;
use rime_schedule::tile_graph::{
    RowInputAxis, RowOutputKind, RowReduceMode, RowReduceProgramConfig, RowReduceStats,
    TiledProgram, build_tiled_row_program, build_tiled_row_reduce_program,
};

use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::{
    check_row_facts, emit_tiled_row_program_kernel, emit_tiled_row_reduce_program_kernel,
    hook_dtype_to_scalar, io_to_hook_dtype, plan_tiled_row_program, plan_tiled_row_reduce_program,
};
use crate::codegen::hooks::{Binary, Builder, Dtype, HookError, Index, Program, Unary, Value};
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::rows::plan::{
    RowCacheTier, RowChainReduce, RowChainSpec, RowSpecError, validate_row_chain_spec,
};
use crate::codegen::rows::primitives::PlannedRowKernel;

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

/// Lowers one pure [`RowChainOp`] onto `b`, lazily resolving side inputs via `get_side` and
/// optionally referencing `(lane_pre, lane_red0)` for post-reduction `PreSubRed`/`PreDivRed`.
fn emit_chain_op_to_builder(
    b: &mut Builder,
    op: RowChainOp,
    cur: Value,
    io_dt: Dtype,
    red_lanes: Option<(Value, Value)>,
    get_side: &mut dyn FnMut(&mut Builder, u8) -> Result<Value, HookError>,
    aux_vals: &mut [Option<Value>],
) -> Result<Value, HookError> {
    match op {
        RowChainOp::AddSide(i) => {
            let s = get_side(b, i)?;
            b.binary(Binary::Add, cur, s)
        }
        RowChainOp::SubSide(i) => {
            let s = get_side(b, i)?;
            b.binary(Binary::Sub, cur, s)
        }
        RowChainOp::MulSide(i) => {
            let s = get_side(b, i)?;
            b.binary(Binary::Mul, cur, s)
        }
        RowChainOp::ScaleConst(bits) => {
            let c = b.constant_bits(bits)?;
            b.binary(Binary::Mul, cur, c)
        }
        RowChainOp::BiasConst(bits) => {
            let c = b.constant_bits(bits)?;
            b.binary(Binary::Add, cur, c)
        }
        RowChainOp::Silu => b.unary(Unary::Silu, cur),
        RowChainOp::Sigmoid => b.unary(Unary::Sigmoid, cur),
        RowChainOp::Gelu => b.unary(Unary::GeluTanh, cur),
        RowChainOp::Tanh => b.unary(Unary::Tanh, cur),
        RowChainOp::ReluSq => {
            let z = b.constant(0.0)?;
            let m = b.binary(Binary::Max, cur, z)?;
            b.binary(Binary::Mul, m, m)
        }
        RowChainOp::Neg => b.unary(Unary::Neg, cur),
        RowChainOp::Abs => b.unary(Unary::Abs, cur),
        RowChainOp::Exp2 => b.unary(Unary::Exp2, cur),
        RowChainOp::Clamp { lo_bits, hi_bits } => {
            let lo = b.constant_bits(lo_bits)?;
            let hi = b.constant_bits(hi_bits)?;
            let m = b.binary(Binary::Max, cur, lo)?;
            b.binary(Binary::Min, m, hi)
        }
        RowChainOp::CastRoundIo => {
            if io_dt == Dtype::F32 {
                Ok(cur)
            } else {
                b.round(io_dt, cur)
            }
        }
        RowChainOp::PreSubRed => {
            let (pre, red0) = red_lanes.ok_or(HookError::Unreadable)?;
            b.binary(Binary::Sub, pre, red0)
        }
        RowChainOp::PreDivRed => {
            let (pre, red0) = red_lanes.ok_or(HookError::Unreadable)?;
            b.binary(Binary::Div, pre, red0)
        }
        RowChainOp::TeeAuxOut(i) => {
            aux_vals[usize::from(i)] = Some(cur);
            Ok(cur)
        }
    }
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
        cur = emit_chain_op_to_builder(
            &mut b,
            op,
            cur,
            io_dt,
            None,
            &mut |_, i| Ok(side_vals[usize::from(i)]),
            &mut aux_vals,
        )?;
    }
    b.output(cur, out_dt)?;
    for aux in aux_vals {
        let v = aux.ok_or(HookError::NoOutput)?;
        b.output(v, io_dt)?;
    }
    b.finish()
}

fn row_chain_kernel_name(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    threads: u32,
    stage_cap_elems: u32,
) -> String {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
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
    crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_chain_{}_{}", spec.reduce.tag(), spec.io_dtype.tag()),
        &spec_key,
    )
}

fn validate_row_chain_checked(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<crate::codegen::rows::plan::RowLaunchPlan, RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    validate_row_chain_ops(pre_ops, post_ops, spec)?;
    validate_row_chain_spec(spec, facts)
}

fn build_row_chain_pointwise_tiled_program(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    let plan = validate_row_chain_checked(spec, pre_ops, post_ops, facts)?;
    let program = build_row_chain_pointwise_program(spec, pre_ops, post_ops)
        .map_err(|_| RowSpecError::InvalidChainConfig)?;
    let kernel_name = row_chain_kernel_name(spec, pre_ops, post_ops, plan.threads_per_block, 0);
    let input_dtypes: Vec<_> = program.sides().iter().map(|s| hook_dtype_to_scalar(s.dtype)).collect();
    let outputs: Vec<_> = program.outputs().iter().map(|o| (hook_dtype_to_scalar(o.dtype), RowOutputKind::Row)).collect();
    build_tiled_row_program(
        kernel_name, LaunchVariant::Main, plan.threads_per_block, plan.min_cta_per_sm,
        spec.row_width_hint, spec.accurate, spec.uses_pdl, program.canonical(),
        &input_dtypes, &outputs, 0,
    )
    .map_err(|_| RowSpecError::InvalidChainConfig)
}

fn lazy_elem_side(
    b: &mut Builder,
    s: u8,
    io_dt: Dtype,
    side_indices: &mut Vec<usize>,
    side_map: &mut HashMap<u8, Value>,
) -> Result<Value, HookError> {
    if let Some(&v) = side_map.get(&s) {
        return Ok(v);
    }
    let v = b.side(io_dt, Index::ELEMENT)?;
    side_indices.push(1 + usize::from(s));
    side_map.insert(s, v);
    Ok(v)
}

fn build_row_chain_reduce_tiled_program(
    spec: RowChainSpec,
    pre_ops: &[RowChainOp],
    post_ops: &[RowChainOp],
    facts: NvidiaTargetFacts,
) -> Result<TiledProgram, RowSpecError> {
    let plan = validate_row_chain_checked(spec, pre_ops, post_ops, facts)?;
    let stage_cap_elems = match plan.cache_tier {
        RowCacheTier::SmemStaged { stage_bytes } => stage_bytes / 4,
        RowCacheTier::Streaming => 0,
    };
    let reduce = match spec.reduce {
        RowChainReduce::Sum => RowReduceMode::Sum,
        RowChainReduce::Max => RowReduceMode::Max,
        RowChainReduce::Mean => RowReduceMode::Mean,
        RowChainReduce::RmsNorm { .. } => RowReduceMode::RmsNorm { eps_bits: spec.eps_bits },
        RowChainReduce::LayerNorm { .. } => RowReduceMode::LayerNorm { eps_bits: spec.eps_bits },
        RowChainReduce::Softmax => RowReduceMode::Softmax,
        RowChainReduce::None => return Err(RowSpecError::InvalidChainConfig),
    };
    let has_weight = matches!(
        spec.reduce,
        RowChainReduce::RmsNorm { has_weight: true, .. }
            | RowChainReduce::LayerNorm { has_weight: true, .. }
    );
    let weight_offset = matches!(spec.reduce, RowChainReduce::RmsNorm { weight_offset: true, .. });
    let has_bias = matches!(spec.reduce, RowChainReduce::LayerNorm { has_bias: true, .. });

    let io_dt = io_to_hook_dtype(spec.io_dtype);
    let out_dt = io_to_hook_dtype(spec.out_dtype);
    let io_scalar = hook_dtype_to_scalar(io_dt);
    let out_scalar = hook_dtype_to_scalar(out_dt);

    // Kernel GMEM inputs in exact ABI order: `[p_x, p_side0..S-1, (p_w?), (p_b?)]`.
    let mut inputs: Vec<(rime_schedule::ir::ScalarDType, RowInputAxis)> =
        Vec::with_capacity(1 + spec.num_sides as usize + usize::from(has_weight) + usize::from(has_bias));
    inputs.push((io_scalar, RowInputAxis::Elem2D));
    for _ in 0..spec.num_sides {
        inputs.push((io_scalar, RowInputAxis::Elem2D));
    }
    let w_arg = has_weight.then(|| {
        let idx = inputs.len();
        inputs.push((io_scalar, RowInputAxis::Col1D));
        idx
    });
    let b_arg = has_bias.then(|| {
        let idx = inputs.len();
        inputs.push((io_scalar, RowInputAxis::Col1D));
        idx
    });

    // Determine final writer (`post_ops` overrides `pre_ops`) for every auxiliary output.
    let num_aux = spec.num_aux_outs as usize;
    let mut last_post_tee: Vec<Option<usize>> = vec![None; num_aux];
    for (idx, &op) in post_ops.iter().enumerate() {
        if let RowChainOp::TeeAuxOut(a) = op {
            last_post_tee[usize::from(a)] = Some(idx);
        }
    }

    // Build `pre_program` (`lanes == 0`): reads `p_x` + only `pre_ops`-referenced `p_side*`.
    let (pre_prog, pre_side_indices, mut aux_sources) = (|| -> Result<_, HookError> {
        let mut b = Builder::new(0);
        let mut cur = b.side(io_dt, Index::ELEMENT)?;
        let mut side_indices = vec![0usize];
        let mut side_map: HashMap<u8, Value> = HashMap::new();
        let mut pre_aux: Vec<Option<Value>> = vec![None; num_aux];
        for &op in pre_ops {
            cur = emit_chain_op_to_builder(
                &mut b,
                op,
                cur,
                io_dt,
                None,
                &mut |b, s| lazy_elem_side(b, s, io_dt, &mut side_indices, &mut side_map),
                &mut pre_aux,
            )?;
        }
        b.output(cur, Dtype::F32)?;
        let mut sources = vec![(false, 0u16); num_aux];
        let mut next_out = 1u16;
        for (i, aux) in pre_aux.into_iter().enumerate() {
            if last_post_tee[i].is_none() {
                b.output(aux.ok_or(HookError::NoOutput)?, io_dt)?;
                sources[i] = (false, next_out);
                next_out += 1;
            }
        }
        Ok((b.finish()?, side_indices, sources))
    })()
    .map_err(|_| RowSpecError::InvalidChainConfig)?;

    // Backward liveness on `post_ops` so dead `w`/`b`/sides overwritten by `PreSubRed`/`PreDivRed`
    // are never declared as unread `hooks::Program` sides.
    let mut op_live = vec![false; post_ops.len()];
    let mut cur_live = true;
    for (idx, &op) in post_ops.iter().enumerate().rev() {
        match op {
            RowChainOp::TeeAuxOut(a) => {
                if last_post_tee[usize::from(a)] == Some(idx) {
                    op_live[idx] = true;
                    cur_live = true;
                }
            }
            RowChainOp::PreSubRed | RowChainOp::PreDivRed => {
                op_live[idx] = cur_live;
                cur_live = false;
            }
            _ => {
                op_live[idx] = cur_live;
            }
        }
    }
    let norm_affine_live = cur_live;

    // Build `post_program` (`lanes == 3`: `lane 0 = normed`, `lane 1 = pre`, `lane 2 = red0`).
    let (post_prog, post_side_indices) = (|| -> Result<_, HookError> {
        let mut b = Builder::new(3);
        let lane_nrm = b.lane(0)?;
        let lane_pre = b.lane(1)?;
        let lane_red0 = b.lane(2)?;
        let mut cur = lane_nrm;
        let mut side_indices: Vec<usize> = Vec::new();
        if norm_affine_live {
            if let Some(w_idx) = w_arg {
                let mut w = b.side(io_dt, Index::COL)?;
                side_indices.push(w_idx);
                if weight_offset {
                    let one = b.constant(1.0)?;
                    w = b.binary(Binary::Add, w, one)?;
                }
                cur = b.binary(Binary::Mul, cur, w)?;
            }
            if let Some(b_idx) = b_arg {
                let bias = b.side(io_dt, Index::COL)?;
                side_indices.push(b_idx);
                cur = b.binary(Binary::Add, cur, bias)?;
            }
        }
        let mut side_map: HashMap<u8, Value> = HashMap::new();
        let mut post_aux: Vec<Option<Value>> = vec![None; num_aux];
        for (idx, &op) in post_ops.iter().enumerate() {
            if !op_live[idx] {
                continue;
            }
            cur = emit_chain_op_to_builder(
                &mut b,
                op,
                cur,
                io_dt,
                Some((lane_pre, lane_red0)),
                &mut |b, s| lazy_elem_side(b, s, io_dt, &mut side_indices, &mut side_map),
                &mut post_aux,
            )?;
        }
        b.output(cur, out_dt)?;
        let mut next_out = 1u16;
        for (i, aux) in post_aux.into_iter().enumerate() {
            if last_post_tee[i].is_some() {
                b.output(aux.ok_or(HookError::NoOutput)?, io_dt)?;
                aux_sources[i] = (true, next_out);
                next_out += 1;
            }
        }
        Ok((b.finish()?, side_indices))
    })()
    .map_err(|_| RowSpecError::InvalidChainConfig)?;

    let mut output_dtypes = vec![out_scalar];
    output_dtypes.extend(std::iter::repeat_n(io_scalar, num_aux));
    let kernel_name = row_chain_kernel_name(spec, pre_ops, post_ops, plan.threads_per_block, stage_cap_elems);
    build_tiled_row_reduce_program(RowReduceProgramConfig {
        name: kernel_name,
        variant: LaunchVariant::Main,
        block_threads: plan.threads_per_block,
        min_cta_per_sm: plan.min_cta_per_sm,
        row_width_hint: spec.row_width_hint,
        accurate: spec.accurate,
        uses_pdl: spec.uses_pdl,
        reduce,
        pre_program: pre_prog.canonical(),
        pre_side_indices,
        post_program: post_prog.canonical(),
        post_side_indices,
        inputs,
        output_dtypes,
        aux_sources,
        stage_cap_elems,
        smem_bytes: plan.total_smem_bytes,
        runtime_eps: false,
        stat_outputs: RowReduceStats::None,
        warp_per_row: false,
        precomputed_sum_index: None,
        fp8_scale_output: false,
    })
    .map_err(|_| RowSpecError::InvalidChainConfig)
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
    let tiled = build_row_chain_reduce_tiled_program(spec, pre_ops, post_ops, facts)?;
    plan_tiled_row_reduce_program(&tiled, facts)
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
    let tiled = build_row_chain_reduce_tiled_program(spec, pre_ops, post_ops, facts)?;
    emit_tiled_row_reduce_program_kernel(&tiled, Emitter::RowChain, facts)
}
