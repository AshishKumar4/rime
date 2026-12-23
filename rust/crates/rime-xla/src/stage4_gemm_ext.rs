//! Stage 5.4 in-process XLA:GPU bridge for specialized GEMM composites:
//! - `rime.gemm_hook_epilogue` & `rime.gemm_hook_epilogue_vjp` (composable `gemm::hooks` DAG + derived symbolic VJP)
//! - `rime.syrk` (symmetric `C = A @ A^T` with upper-triangle skipping & single-TMA reuse)
//! - `rime.chained_gemm` (single-TMA shared-`X` 2/3-output QKV / Gate+Up GEMM)
//! - `rime.batched_gemm` (3D batched `Y[B, M, N] = A[B, M, K] @ B[B, N, K]^T` with 3D TMA)
//!
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::gemm::{
    BatchedGemmSpec, ChainedGemmSpec, GemmEpilogue, GemmGateActivation,
    GemmHookKernelSpec, GemmHookOp, GemmOutputDType, PlannedGemmKernel, SyrkSpec,
    emit_batched_gemm_ptx_with_facts, emit_chained_gemm_ptx_with_facts,
    emit_gemm_hook_epilogue_ptx_with_facts, emit_gemm_hook_epilogue_vjp_ptx_with_facts,
    emit_syrk_ptx_with_facts, plan_batched_gemm_with_facts, plan_chained_gemm_with_facts,
    plan_gemm_hook_epilogue_vjp_with_facts, plan_gemm_hook_epilogue_with_facts,
    plan_syrk_with_facts,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;

use crate::plan::PlanOutcome;
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, check_compile_target, check_plan_target,
    device_facts, emission_failure, emit_reason, finalize_stage4_compile, finalize_stage4_plan_abi,
    io_dtype_from_u8, io_dtype_to_u8, mma_dtype_from_u8, mma_dtype_to_u8,
    positive_u32_dim, wire_dtype_to_io_dtype, wire_dtype_to_mma_dtype,
};
use crate::stage4_gemm::{
    epilogue_from_u8, epilogue_to_u8, output_dtype_from_u8, output_dtype_to_u8,
};
use crate::wire::{CompileKernelRequest, Dtype, OutputAlias, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Binary magic header for Stage 5.4 specialized GEMM plans (`"RXE4"`).
pub const MAGIC_STAGE4_GEMM_EXT_PLAN: &[u8; 4] = b"RXE4";

pub const COMPOSITE_GEMM_HOOK_EPILOGUE: &str = "rime.gemm_hook_epilogue";
pub const COMPOSITE_GEMM_HOOK_EPILOGUE_VJP: &str = "rime.gemm_hook_epilogue_vjp";
pub const COMPOSITE_SYRK: &str = "rime.syrk";
pub const COMPOSITE_CHAINED_GEMM: &str = "rime.chained_gemm";
pub const COMPOSITE_BATCHED_GEMM: &str = "rime.batched_gemm";

pub fn is_stage4_gemm_ext_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_GEMM_HOOK_EPILOGUE
            | COMPOSITE_GEMM_HOOK_EPILOGUE_VJP
            | COMPOSITE_SYRK
            | COMPOSITE_CHAINED_GEMM
            | COMPOSITE_BATCHED_GEMM
    )
}

fn parse_io_dtype(s: &str) -> Result<ReductionIoDType, String> {
    match s {
        "f32" | "float32" => Ok(ReductionIoDType::F32),
        "bf16" | "bfloat16" => Ok(ReductionIoDType::Bf16),
        "f16" | "float16" => Ok(ReductionIoDType::F16),
        other => Err(format!("unsupported ReductionIoDType {other:?}")),
    }
}

fn parse_gate_act(s: &str) -> Result<GemmGateActivation, String> {
    match s {
        "silu" => Ok(GemmGateActivation::Silu),
        "gelu" => Ok(GemmGateActivation::Gelu),
        "sigmoid" => Ok(GemmGateActivation::Sigmoid),
        other => Err(format!("unsupported GemmGateActivation {other:?}")),
    }
}

/// Parses comma-separated `GemmHookOp` specs, e.g.
/// `"gated_mul:silu:bf16,bias_col:0,residual_add:1:bf16,scale_const:0.5"`.
pub fn parse_hook_ops(raw: &str) -> Result<Vec<GemmHookOp>, String> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut ops = Vec::new();
    for token in raw.split(',') {
        let tok = token.trim();
        let parts: Vec<&str> = tok.split(':').collect();
        let op = match parts.as_slice() {
            ["scale_const", v] => {
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid scale_const float {v:?}"))?;
                if !f.is_finite() {
                    return Err(format!("scale_const must be finite, got {v:?}"));
                }
                GemmHookOp::ScaleConst {
                    scale_bits: f.to_bits(),
                }
            }
            ["bias_col", idx] => GemmHookOp::BiasCol {
                side_idx: idx
                    .parse()
                    .map_err(|_| format!("invalid bias_col side_idx {idx:?}"))?,
            },
            ["residual_add", idx, dt] => GemmHookOp::ResidualAdd {
                side_idx: idx
                    .parse()
                    .map_err(|_| format!("invalid residual_add side_idx {idx:?}"))?,
                io_dtype: parse_io_dtype(dt)?,
            },
            ["row_scale", idx] => GemmHookOp::RowScale {
                side_idx: idx
                    .parse()
                    .map_err(|_| format!("invalid row_scale side_idx {idx:?}"))?,
            },
            ["col_scale", idx] => GemmHookOp::ColScale {
                side_idx: idx
                    .parse()
                    .map_err(|_| format!("invalid col_scale side_idx {idx:?}"))?,
            },
            ["round_to", dt] => GemmHookOp::RoundTo {
                io_dtype: parse_io_dtype(dt)?,
            },
            ["silu"] => GemmHookOp::Silu,
            ["gelu"] => GemmHookOp::Gelu,
            ["sigmoid"] => GemmHookOp::Sigmoid,
            ["relu_sq"] | ["relusq"] => GemmHookOp::ReluSq,
            ["gated_mul", act] => GemmHookOp::GatedMul {
                gate_act: parse_gate_act(act)?,
                pre_round: None,
            },
            ["gated_mul", act, dt] => GemmHookOp::GatedMul {
                gate_act: parse_gate_act(act)?,
                pre_round: Some(parse_io_dtype(dt)?),
            },
            _ => return Err(format!("unrecognized GemmHookOp {tok:?}")),
        };
        ops.push(op);
    }
    Ok(ops)
}

fn validate_hook_ops(ops: &[GemmHookOp]) -> Result<(), String> {
    for op in ops {
        if let GemmHookOp::ScaleConst { scale_bits } = *op
            && !f32::from_bits(scale_bits).is_finite()
        {
            return Err("non-finite GemmHookOp::ScaleConst".into());
        }
    }
    Ok(())
}

fn encode_hook_ops(out: &mut Vec<u8>, ops: &[GemmHookOp]) -> Result<(), XlaError> {
    validate_hook_ops(ops).map_err(XlaError::Wire)?;
    let count = u16::try_from(ops.len()).map_err(|_| {
        XlaError::Wire(format!(
            "GemmHookOp count {} exceeds u16 wire limit",
            ops.len()
        ))
    })?;
    out.extend_from_slice(&count.to_le_bytes());
    for op in ops {
        match *op {
            GemmHookOp::ScaleConst { scale_bits } => {
                out.push(0);
                out.extend_from_slice(&scale_bits.to_le_bytes());
            }
            GemmHookOp::BiasCol { side_idx } => {
                out.push(1);
                out.push(side_idx);
            }
            GemmHookOp::ResidualAdd { side_idx, io_dtype } => {
                out.push(2);
                out.push(side_idx);
                out.push(io_dtype_to_u8(io_dtype));
            }
            GemmHookOp::RowScale { side_idx } => {
                out.push(3);
                out.push(side_idx);
            }
            GemmHookOp::ColScale { side_idx } => {
                out.push(4);
                out.push(side_idx);
            }
            GemmHookOp::RoundTo { io_dtype } => {
                out.push(5);
                out.push(io_dtype_to_u8(io_dtype));
            }
            GemmHookOp::Silu => out.push(6),
            GemmHookOp::Gelu => out.push(7),
            GemmHookOp::Sigmoid => out.push(8),
            GemmHookOp::ReluSq => out.push(9),
            GemmHookOp::GatedMul { gate_act, pre_round } => {
                out.push(10);
                out.push(match gate_act {
                    GemmGateActivation::Silu => 0,
                    GemmGateActivation::Gelu => 1,
                    GemmGateActivation::Sigmoid => 2,
                });
                match pre_round {
                    None => out.push(0),
                    Some(dt) => {
                        out.push(1);
                        out.push(io_dtype_to_u8(dt));
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_hook_ops(cur: &mut PlanCursor<'_>) -> Result<Vec<GemmHookOp>, XlaError> {
    let count = usize::from(cur.read_u16()?);
    let mut ops = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let op = match cur.read_u8()? {
            0 => {
                let scale_bits = cur.read_u32()?;
                if !f32::from_bits(scale_bits).is_finite() {
                    return Err(XlaError::Wire("non-finite GemmHookOp::ScaleConst".into()));
                }
                GemmHookOp::ScaleConst { scale_bits }
            }
            1 => GemmHookOp::BiasCol { side_idx: cur.read_u8()? },
            2 => GemmHookOp::ResidualAdd {
                side_idx: cur.read_u8()?,
                io_dtype: io_dtype_from_u8(cur.read_u8()?)?,
            },
            3 => GemmHookOp::RowScale { side_idx: cur.read_u8()? },
            4 => GemmHookOp::ColScale { side_idx: cur.read_u8()? },
            5 => GemmHookOp::RoundTo {
                io_dtype: io_dtype_from_u8(cur.read_u8()?)?,
            },
            6 => GemmHookOp::Silu,
            7 => GemmHookOp::Gelu,
            8 => GemmHookOp::Sigmoid,
            9 => GemmHookOp::ReluSq,
            10 => {
                let gate_act = match cur.read_u8()? {
                    0 => GemmGateActivation::Silu,
                    1 => GemmGateActivation::Gelu,
                    2 => GemmGateActivation::Sigmoid,
                    other => {
                        return Err(XlaError::Wire(format!(
                            "unknown GemmGateActivation tag {other}"
                        )));
                    }
                };
                let pre_round = if cur.read_bool()? {
                    Some(io_dtype_from_u8(cur.read_u8()?)?)
                } else {
                    None
                };
                GemmHookOp::GatedMul { gate_act, pre_round }
            }
            other => {
                return Err(XlaError::Wire(format!("unknown GemmHookOp tag {other}")));
            }
        };
        ops.push(op);
    }
    Ok(ops)
}

fn wire_dtype_to_output_dtype(dt: Dtype) -> Option<GemmOutputDType> {
    match dt {
        Dtype::F32 => Some(GemmOutputDType::F32),
        Dtype::Bf16 => Some(GemmOutputDType::Bf16),
        Dtype::F16 => Some(GemmOutputDType::F16),
        Dtype::F8E4M3Fn => Some(GemmOutputDType::F8E4M3),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage4GemmExtKind {
    HookEpilogue {
        ops: Vec<GemmHookOp>,
        out_dtype: ReductionIoDType,
        cotangent_dtype: ReductionIoDType,
        num_sides: u8,
        accurate: bool,
    },
    HookEpilogueVjp {
        ops: Vec<GemmHookOp>,
        out_dtype: ReductionIoDType,
        cotangent_dtype: ReductionIoDType,
        num_sides: u8,
        accurate: bool,
    },
    Syrk {
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        m: u32,
        k: u32,
        accumulate: bool,
        requested_tile: u32,
    },
    ChainedGemm {
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        num_outputs: u8,
        m: u32,
        k: u32,
        n_dims: [u32; 3],
        has_bias: bool,
    },
    BatchedGemm {
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        epilogue: GemmEpilogue,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        accumulate: bool,
        accurate: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4GemmExtPlan {
    pub target_sm: TargetSm,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
    pub uses_pdl: bool,
    pub kind: Stage4GemmExtKind,
}

impl Stage4GemmExtPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.kind {
            Stage4GemmExtKind::HookEpilogue { .. } => COMPOSITE_GEMM_HOOK_EPILOGUE,
            Stage4GemmExtKind::HookEpilogueVjp { .. } => COMPOSITE_GEMM_HOOK_EPILOGUE_VJP,
            Stage4GemmExtKind::Syrk { .. } => COMPOSITE_SYRK,
            Stage4GemmExtKind::ChainedGemm { .. } => COMPOSITE_CHAINED_GEMM,
            Stage4GemmExtKind::BatchedGemm { .. } => COMPOSITE_BATCHED_GEMM,
        }
    }

    fn to_spec_and_facts(
        &self,
    ) -> Result<(Stage4GemmExtSpec, NvidiaTargetFacts), EmitError<String>> {
        let facts = device_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let spec = match &self.kind {
            Stage4GemmExtKind::HookEpilogue {
                ops,
                out_dtype,
                cotangent_dtype,
                num_sides,
                accurate,
            } => Stage4GemmExtSpec::HookEpilogue(GemmHookKernelSpec {
                target_sm: self.target_sm,
                ops: ops.clone(),
                out_dtype: *out_dtype,
                cotangent_dtype: *cotangent_dtype,
                num_sides: *num_sides,
                accurate: *accurate,
                uses_pdl: self.uses_pdl,
            }),
            Stage4GemmExtKind::HookEpilogueVjp {
                ops,
                out_dtype,
                cotangent_dtype,
                num_sides,
                accurate,
            } => Stage4GemmExtSpec::HookEpilogueVjp(GemmHookKernelSpec {
                target_sm: self.target_sm,
                ops: ops.clone(),
                out_dtype: *out_dtype,
                cotangent_dtype: *cotangent_dtype,
                num_sides: *num_sides,
                accurate: *accurate,
                uses_pdl: self.uses_pdl,
            }),
            Stage4GemmExtKind::Syrk {
                dtype,
                output_dtype,
                m,
                k,
                accumulate,
                requested_tile,
            } => Stage4GemmExtSpec::Syrk(SyrkSpec {
                target_sm: self.target_sm,
                dtype: *dtype,
                output_dtype: *output_dtype,
                m: *m,
                k: *k,
                accumulate: *accumulate,
                uses_pdl: self.uses_pdl,
                requested_tile: *requested_tile,
            }),
            Stage4GemmExtKind::ChainedGemm {
                dtype,
                output_dtype,
                num_outputs,
                m,
                k,
                n_dims,
                has_bias,
            } => Stage4GemmExtSpec::ChainedGemm(ChainedGemmSpec {
                target_sm: self.target_sm,
                dtype: *dtype,
                output_dtype: *output_dtype,
                num_outputs: *num_outputs,
                m: *m,
                k: *k,
                n_dims: *n_dims,
                has_bias: *has_bias,
                uses_pdl: self.uses_pdl,
            }),
            Stage4GemmExtKind::BatchedGemm {
                dtype,
                output_dtype,
                epilogue,
                batch,
                m,
                n,
                k,
                accumulate,
                accurate,
            } => Stage4GemmExtSpec::BatchedGemm(BatchedGemmSpec {
                target_sm: self.target_sm,
                dtype: *dtype,
                output_dtype: *output_dtype,
                epilogue: *epilogue,
                batch: *batch,
                m: *m,
                n: *n,
                k: *k,
                accumulate: *accumulate,
                uses_pdl: self.uses_pdl,
                accurate: *accurate,
            }),
        };
        Ok((spec, facts))
    }

    fn plan_kernel(&self) -> Result<PlannedGemmKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match &spec {
            Stage4GemmExtSpec::HookEpilogue(s) => plan_gemm_hook_epilogue_with_facts(s, facts)
                .map(|(p, _)| p)
                .map_err(EmitError::Plan),
            Stage4GemmExtSpec::HookEpilogueVjp(s) => {
                plan_gemm_hook_epilogue_vjp_with_facts(s, facts)
                    .map(|(p, _)| p)
                    .map_err(EmitError::Plan)
            }
            Stage4GemmExtSpec::Syrk(s) => plan_syrk_with_facts(*s, facts),
            Stage4GemmExtSpec::ChainedGemm(s) => plan_chained_gemm_with_facts(*s, facts),
            Stage4GemmExtSpec::BatchedGemm(s) => plan_batched_gemm_with_facts(*s, facts),
        };
        res.map_err(emit_reason)
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let generated = match &spec {
            Stage4GemmExtSpec::HookEpilogue(s) => emit_gemm_hook_epilogue_ptx_with_facts(s, facts)
                .map(|(k, _)| k)
                .map_err(emit_reason)?,
            Stage4GemmExtSpec::HookEpilogueVjp(s) => {
                emit_gemm_hook_epilogue_vjp_ptx_with_facts(s, facts)
                    .map(|(k, _)| k)
                    .map_err(emit_reason)?
            }
            Stage4GemmExtSpec::Syrk(s) => {
                emit_syrk_ptx_with_facts(*s, facts).map_err(emit_reason)?
            }
            Stage4GemmExtSpec::ChainedGemm(s) => {
                emit_chained_gemm_ptx_with_facts(*s, facts).map_err(emit_reason)?
            }
            Stage4GemmExtSpec::BatchedGemm(s) => {
                emit_batched_gemm_ptx_with_facts(*s, facts).map_err(emit_reason)?
            }
        };
        Ok(generated)
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate().map_err(XlaError::Wire)?;
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(MAGIC_STAGE4_GEMM_EXT_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm.as_u16().to_le_bytes());
        out.extend_from_slice(&self.max_smem_bytes.to_le_bytes());
        out.extend_from_slice(&self.sm_count.to_le_bytes());
        out.push(u8::from(self.uses_pdl));
        match &self.kind {
            Stage4GemmExtKind::HookEpilogue {
                ops,
                out_dtype,
                cotangent_dtype,
                num_sides,
                accurate,
            } => {
                out.push(0);
                out.push(io_dtype_to_u8(*out_dtype));
                out.push(io_dtype_to_u8(*cotangent_dtype));
                out.push(*num_sides);
                out.push(u8::from(*accurate));
                encode_hook_ops(&mut out, ops)?;
            }
            Stage4GemmExtKind::HookEpilogueVjp {
                ops,
                out_dtype,
                cotangent_dtype,
                num_sides,
                accurate,
            } => {
                out.push(1);
                out.push(io_dtype_to_u8(*out_dtype));
                out.push(io_dtype_to_u8(*cotangent_dtype));
                out.push(*num_sides);
                out.push(u8::from(*accurate));
                encode_hook_ops(&mut out, ops)?;
            }
            Stage4GemmExtKind::Syrk {
                dtype,
                output_dtype,
                m,
                k,
                accumulate,
                requested_tile,
            } => {
                out.push(2);
                out.push(mma_dtype_to_u8(*dtype));
                out.push(output_dtype_to_u8(*output_dtype));
                out.extend_from_slice(&m.to_le_bytes());
                out.extend_from_slice(&k.to_le_bytes());
                out.push(u8::from(*accumulate));
                out.extend_from_slice(&requested_tile.to_le_bytes());
            }
            Stage4GemmExtKind::ChainedGemm {
                dtype,
                output_dtype,
                num_outputs,
                m,
                k,
                n_dims,
                has_bias,
            } => {
                out.push(3);
                out.push(mma_dtype_to_u8(*dtype));
                out.push(output_dtype_to_u8(*output_dtype));
                out.push(*num_outputs);
                out.extend_from_slice(&m.to_le_bytes());
                out.extend_from_slice(&k.to_le_bytes());
                for &d in n_dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.push(u8::from(*has_bias));
            }
            Stage4GemmExtKind::BatchedGemm {
                dtype,
                output_dtype,
                epilogue,
                batch,
                m,
                n,
                k,
                accumulate,
                accurate,
            } => {
                out.push(4);
                out.push(mma_dtype_to_u8(*dtype));
                out.push(output_dtype_to_u8(*output_dtype));
                out.push(epilogue_to_u8(*epilogue));
                out.extend_from_slice(&batch.to_le_bytes());
                out.extend_from_slice(&m.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
                out.extend_from_slice(&k.to_le_bytes());
                out.push(u8::from(*accumulate));
                out.push(u8::from(*accurate));
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_GEMM_EXT_PLAN, "Stage4GemmExtPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        let uses_pdl = cur.read_bool()?;
        let kind = match cur.read_u8()? {
            0 => Stage4GemmExtKind::HookEpilogue {
                out_dtype: io_dtype_from_u8(cur.read_u8()?)?,
                cotangent_dtype: io_dtype_from_u8(cur.read_u8()?)?,
                num_sides: cur.read_u8()?,
                accurate: cur.read_bool()?,
                ops: decode_hook_ops(&mut cur)?,
            },
            1 => Stage4GemmExtKind::HookEpilogueVjp {
                out_dtype: io_dtype_from_u8(cur.read_u8()?)?,
                cotangent_dtype: io_dtype_from_u8(cur.read_u8()?)?,
                num_sides: cur.read_u8()?,
                accurate: cur.read_bool()?,
                ops: decode_hook_ops(&mut cur)?,
            },
            2 => Stage4GemmExtKind::Syrk {
                dtype: mma_dtype_from_u8(cur.read_u8()?)?,
                output_dtype: output_dtype_from_u8(cur.read_u8()?)?,
                m: cur.read_u32()?,
                k: cur.read_u32()?,
                accumulate: cur.read_bool()?,
                requested_tile: cur.read_u32()?,
            },
            3 => {
                let dtype = mma_dtype_from_u8(cur.read_u8()?)?;
                let output_dtype = output_dtype_from_u8(cur.read_u8()?)?;
                let num_outputs = cur.read_u8()?;
                let m = cur.read_u32()?;
                let k = cur.read_u32()?;
                let n_dims = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
                let has_bias = cur.read_bool()?;
                if !(2..=3).contains(&num_outputs) {
                    return Err(XlaError::Wire(format!(
                        "ChainedGemm num_outputs {num_outputs} must be 2 or 3"
                    )));
                }
                if num_outputs == 2 && n_dims[2] != 0 {
                    return Err(XlaError::Wire(
                        "ChainedGemm unused n_dims[2] must be 0 when num_outputs == 2".into(),
                    ));
                }
                Stage4GemmExtKind::ChainedGemm {
                    dtype,
                    output_dtype,
                    num_outputs,
                    m,
                    k,
                    n_dims,
                    has_bias,
                }
            }
            4 => Stage4GemmExtKind::BatchedGemm {
                dtype: mma_dtype_from_u8(cur.read_u8()?)?,
                output_dtype: output_dtype_from_u8(cur.read_u8()?)?,
                epilogue: epilogue_from_u8(cur.read_u8()?)?,
                batch: cur.read_u32()?,
                m: cur.read_u32()?,
                n: cur.read_u32()?,
                k: cur.read_u32()?,
                accumulate: cur.read_bool()?,
                accurate: cur.read_bool()?,
            },
            other => {
                return Err(XlaError::Wire(format!(
                    "unknown Stage4GemmExtKind tag {other}"
                )));
            }
        };
        cur.finish()?;
        let plan = Self {
            target_sm,
            max_smem_bytes,
            sm_count,
            uses_pdl,
            kind,
        };
        plan.validate().map_err(XlaError::Wire)?;
        Ok(plan)
    }

    fn validate(&self) -> Result<(), String> {
        match &self.kind {
            Stage4GemmExtKind::HookEpilogue { ops, .. }
            | Stage4GemmExtKind::HookEpilogueVjp { ops, .. } => validate_hook_ops(ops),
            Stage4GemmExtKind::Syrk {
                dtype,
                output_dtype,
                m,
                k,
                ..
            } => {
                if dtype.is_block_scaled_fp4() {
                    return Err("Syrk does not support FP4 inputs".into());
                }
                if !matches!(
                    output_dtype,
                    GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
                ) {
                    return Err("Syrk output_dtype must be f32, bf16, or f16".into());
                }
                if *m == 0 || *k == 0 {
                    return Err("Syrk m and k must be positive".into());
                }
                Ok(())
            }
            Stage4GemmExtKind::ChainedGemm {
                dtype,
                output_dtype,
                num_outputs,
                m,
                k,
                n_dims,
                ..
            } => {
                if dtype.is_block_scaled_fp4() {
                    return Err("ChainedGemm does not support FP4 inputs".into());
                }
                if !matches!(
                    output_dtype,
                    GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
                ) {
                    return Err("ChainedGemm output_dtype must be f32, bf16, or f16".into());
                }
                if !(2..=3).contains(num_outputs) || *m == 0 || *k == 0 || n_dims[0] == 0 {
                    return Err("ChainedGemm dimensions or num_outputs invalid".into());
                }
                if *num_outputs == 2 && n_dims[2] != 0 {
                    return Err("ChainedGemm unused n_dims[2] must be 0 when num_outputs == 2".into());
                }
                for &np in &n_dims[..usize::from(*num_outputs)] {
                    if np == 0 || np > n_dims[0] {
                        return Err("ChainedGemm requires 0 < n_dims[p] <= n_dims[0]".into());
                    }
                }
                Ok(())
            }
            Stage4GemmExtKind::BatchedGemm {
                dtype,
                output_dtype,
                epilogue,
                batch,
                m,
                n,
                k,
                ..
            } => {
                if dtype.is_block_scaled_fp4()
                    || output_dtype.is_block_quant()
                    || epilogue.is_gated_packed()
                {
                    return Err("BatchedGemm carries unsupported dtype/epilogue".into());
                }
                if *batch == 0 || *m == 0 || *n == 0 || *k == 0 {
                    return Err("BatchedGemm dimensions must be positive".into());
                }
                Ok(())
            }
        }
    }
}

fn build_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<Stage4GemmExtPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let kind = match req.composite_name.as_str() {
        COMPOSITE_GEMM_HOOK_EPILOGUE | COMPOSITE_GEMM_HOOK_EPILOGUE_VJP => {
            let is_vjp = req.composite_name == COMPOSITE_GEMM_HOOK_EPILOGUE_VJP;
            let raw_ops = attrs.take_str("ops")?.unwrap_or("");
            let ops = match parse_hook_ops(raw_ops) {
                Ok(v) => v,
                Err(reason) => return Ok(Err(reason)),
            };
            let accurate = attrs.take_bool("accurate", false)?;
            let has_gated = ops.iter().any(|op| matches!(op, GemmHookOp::GatedMul { .. }));
            let acc_count: usize = if has_gated { 2 } else { 1 };
            let fixed_args = if is_vjp { acc_count + 1 } else { acc_count };
            if req.operands.len() < fixed_args || req.results.is_empty() {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "expected at least {fixed_args} operands and 1 result, got ({}, {})",
                        req.operands.len(),
                        req.results.len()
                    ),
                });
            }
            let inferred_sides = req.operands.len() - fixed_args;
            let num_sides = attrs.take_u32("num_sides", inferred_sides as u32)?;
            if num_sides as usize != inferred_sides || num_sides > u32::from(u8::MAX) {
                return Ok(Err(format!(
                    "num_sides={num_sides} disagrees with operand count (expected {inferred_sides})"
                )));
            }
            let out_dtype = match attrs.take_str("out_dtype")? {
                Some(s) => match parse_io_dtype(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None if !is_vjp => match wire_dtype_to_io_dtype(req.results[0].dtype) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "unsupported hook epilogue result dtype {:?}",
                            req.results[0].dtype
                        )));
                    }
                },
                None => ReductionIoDType::Bf16,
            };
            let cotangent_dtype = match attrs.take_str("cotangent_dtype")? {
                Some(s) => match parse_io_dtype(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None if is_vjp => match wire_dtype_to_io_dtype(req.operands[acc_count].dtype) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "unsupported hook VJP cotangent dtype {:?}",
                            req.operands[acc_count].dtype
                        )));
                    }
                },
                None => out_dtype,
            };
            if is_vjp {
                Stage4GemmExtKind::HookEpilogueVjp {
                    ops,
                    out_dtype,
                    cotangent_dtype,
                    num_sides: num_sides as u8,
                    accurate,
                }
            } else {
                Stage4GemmExtKind::HookEpilogue {
                    ops,
                    out_dtype,
                    cotangent_dtype,
                    num_sides: num_sides as u8,
                    accurate,
                }
            }
        }
        COMPOSITE_SYRK => {
            if req.operands.is_empty() || req.results.len() != 1 || req.operands[0].dims.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.syrk requires rank-2 A[M, K] and 1 result C[M, M]".into(),
                });
            }
            let Some(dtype) = wire_dtype_to_mma_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported rime.syrk operand dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let output_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match GemmOutputDType::from_str_name(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => match wire_dtype_to_output_dtype(req.results[0].dtype) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "unsupported rime.syrk result dtype {:?}",
                            req.results[0].dtype
                        )));
                    }
                },
            };
            let accumulate = attrs.take_bool("accumulate", req.has_inplace_accumulator)?;
            if req.has_inplace_accumulator && !accumulate {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "has_inplace_accumulator=true requires accumulate=true".into(),
                });
            }
            let requested_tile = attrs.take_u32("requested_tile", 0)?;
            let (Ok(m), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(req.operands[0].dims[1], "K"),
            ) else {
                return Ok(Err("rime.syrk dimensions exceed u32 or are zero".into()));
            };
            Stage4GemmExtKind::Syrk {
                dtype,
                output_dtype,
                m,
                k,
                accumulate,
                requested_tile,
            }
        }
        COMPOSITE_CHAINED_GEMM => {
            let p_cnt = req.results.len();
            if !(2..=3).contains(&p_cnt) || req.operands.len() < 1 + p_cnt {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "rime.chained_gemm requires 2..=3 outputs and >= 1+P operands, got ({}, {})",
                        req.operands.len(),
                        p_cnt
                    ),
                });
            }
            if req.operands[0].dims.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.chained_gemm operand 0 must be rank-2 X[M, K]".into(),
                });
            }
            let Some(dtype) = wire_dtype_to_mma_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported rime.chained_gemm operand dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let output_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match GemmOutputDType::from_str_name(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => match wire_dtype_to_output_dtype(req.results[0].dtype) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "unsupported rime.chained_gemm result dtype {:?}",
                            req.results[0].dtype
                        )));
                    }
                },
            };
            let has_bias = attrs.take_bool("has_bias", req.operands.len() == 1 + 2 * p_cnt)?;
            let (Ok(m), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(req.operands[0].dims[1], "K"),
            ) else {
                return Ok(Err("rime.chained_gemm M/K dimensions exceed u32 or are zero".into()));
            };
            let mut n_dims = [0u32; 3];
            for p in 0..p_cnt {
                if req.operands[1 + p].dims.len() != 2 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: format!("rime.chained_gemm weight {p} must be rank 2"),
                    });
                }
                match positive_u32_dim(req.operands[1 + p].dims[0], "N_p") {
                    Ok(np) => n_dims[p] = np,
                    Err(reason) => return Ok(Err(reason)),
                }
            }
            Stage4GemmExtKind::ChainedGemm {
                dtype,
                output_dtype,
                num_outputs: p_cnt as u8,
                m,
                k,
                n_dims,
                has_bias,
            }
        }
        COMPOSITE_BATCHED_GEMM => {
            if req.operands.len() < 2
                || req.results.len() != 1
                || req.operands[0].dims.len() != 3
                || req.operands[1].dims.len() != 3
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.batched_gemm requires rank-3 A[B, M, K], B[B, N, K] and 1 result"
                        .into(),
                });
            }
            let Some(dtype) = wire_dtype_to_mma_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported rime.batched_gemm operand dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let output_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match GemmOutputDType::from_str_name(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => match wire_dtype_to_output_dtype(req.results[0].dtype) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(format!(
                            "unsupported rime.batched_gemm result dtype {:?}",
                            req.results[0].dtype
                        )));
                    }
                },
            };
            let epilogue = match attrs.take_str("epilogue")? {
                Some(s) => match GemmEpilogue::from_str_name(s) {
                    Ok(ep) => ep,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmEpilogue::Plain,
            };
            let accumulate = attrs.take_bool("accumulate", req.has_inplace_accumulator)?;
            if req.has_inplace_accumulator && !accumulate {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "has_inplace_accumulator=true requires accumulate=true".into(),
                });
            }
            let accurate = attrs.take_bool("accurate", false)?;
            let (Ok(batch), Ok(m), Ok(n), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[0], "B"),
                positive_u32_dim(req.operands[0].dims[1], "M"),
                positive_u32_dim(req.operands[1].dims[1], "N"),
                positive_u32_dim(req.operands[0].dims[2], "K"),
            ) else {
                return Ok(Err(
                    "rime.batched_gemm dimensions exceed u32 or are zero".into(),
                ));
            };
            Stage4GemmExtKind::BatchedGemm {
                dtype,
                output_dtype,
                epilogue,
                batch,
                m,
                n,
                k,
                accumulate,
                accurate,
            }
        }
        other => return Ok(Err(format!("unsupported specialized GEMM composite {other:?}"))),
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok(Stage4GemmExtPlan {
        target_sm,
        max_smem_bytes: req.target.smem_per_block_optin,
        sm_count: req.target.sm_count,
        uses_pdl,
        kind,
    }))
}

enum Stage4GemmExtSpec {
    HookEpilogue(GemmHookKernelSpec),
    HookEpilogueVjp(GemmHookKernelSpec),
    Syrk(SyrkSpec),
    ChainedGemm(ChainedGemmSpec),
    BatchedGemm(BatchedGemmSpec),
}

pub fn plan_stage4_gemm_ext_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let plan = match build_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let planned = match plan.plan_kernel() {
        Ok(p) => p,
        Err(EmitError::Plan(reason)) => {
            return Ok(PlanOutcome::Declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    };
    let output_aliases = if req.has_inplace_accumulator {
        let Some(rule) = planned
            .formal_abi
            .allowed_aliases
            .iter()
            .find(|a| a.ret_index == 0)
        else {
            return Ok(PlanOutcome::Declined(format!(
                "in-place accumulator aliasing unsupported for {}",
                plan.composite_name()
            )));
        };
        vec![OutputAlias {
            result_index: 0,
            operand_index: u32::from(rule.arg_index),
        }]
    } else {
        Vec::new()
    };
    let backend_config = plan.encode()?;
    finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        output_aliases,
        &[],
        backend_config,
        b"rime.xla.plan.stage4_gemm_ext.v1",
        plan.composite_name(),
    )
}

pub fn compile_stage4_gemm_ext_kernel(
    req: &CompileKernelRequest,
) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4GemmExtPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    let emitted = plan
        .emit_kernel()
        .map_err(|err| emission_failure(plan.composite_name(), err))?;
    finalize_stage4_compile(
        req,
        target_sm,
        emitted,
        &[],
        plan.uses_pdl,
        plan.composite_name(),
    )
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::row_major_layout;
    use crate::wire::{
        ArchSuffix, CompileKernelRequest, DeviceTarget, Dtype, TensorDesc,
    };

    fn b300_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 1980,
            smem_per_block_optin: 232_448,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64], has_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if has_layout {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    #[test]
    fn rxe4_chained_gemm_pins_per_weight_width_and_validates_unused_n_dim() {
        let b300 = b300_target();
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_CHAINED_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[64, 64], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[64, 64], false),
            ],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan_res) = plan_region(&req).unwrap() else {
            panic!("expected 2-output ChainedGemm accepted");
        };
        let dec = Stage4GemmExtPlan::decode(&plan_res.backend_config).unwrap();
        assert_eq!(dec.encode().unwrap(), plan_res.backend_config);

        // Compile with matching W1 [64, 64] succeeds.
        let ok = compile_kernel(&CompileKernelRequest {
            backend_config: plan_res.backend_config.clone(),
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 64], true),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 64], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        });
        assert!(ok.is_ok(), "matching chained GEMM compile must succeed: {ok:?}");

        // Compile with wider W1 [128, 64] / result1 [64, 128] MUST be rejected by FormalKernelAbi
        // because W_p dim 0 is pinned to Fixed(n_dims[p]) (no silent truncation beyond W0's grid!).
        let bad_w1 = compile_kernel(&CompileKernelRequest {
            backend_config: plan_res.backend_config.clone(),
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[128, 64], true),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 128], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        });
        assert!(
            bad_w1.is_err(),
            "ChainedGemm must reject W1 wider than planned n_dims[1]"
        );

        // Unused n_dims[2] != 0 for num_outputs == 2 is rejected symmetrically by encode() & decode().
        let mut bad_n2 = dec;
        if let Stage4GemmExtKind::ChainedGemm { ref mut n_dims, .. } = bad_n2.kind {
            n_dims[2] = 64;
        }
        assert!(bad_n2.encode().is_err());
        let mut raw = plan_res.backend_config;
        // ChainedGemm tail layout: n_dims[2] (4 bytes) + has_bias (1 byte) -> offset len - 5.
        let pos = raw.len() - 5;
        raw[pos..pos + 4].copy_from_slice(&64u32.to_le_bytes());
        assert!(Stage4GemmExtPlan::decode(&raw).is_err());

        // Non-finite ScaleConst is rejected symmetrically by validate()/encode() and decode().
        let bad_hook = Stage4GemmExtPlan {
            target_sm: TargetSm::Sm103a,
            max_smem_bytes: 227 * 1024,
            sm_count: 148,
            uses_pdl: false,
            kind: Stage4GemmExtKind::HookEpilogue {
                ops: vec![GemmHookOp::ScaleConst {
                    scale_bits: f32::INFINITY.to_bits(),
                }],
                out_dtype: ReductionIoDType::Bf16,
                cotangent_dtype: ReductionIoDType::Bf16,
                num_sides: 0,
                accurate: false,
            },
        };
        assert!(bad_hook.encode().is_err());
    }
}
