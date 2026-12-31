//! Stage 5.4 in-process XLA:GPU bridge for specialized GEMM composites:
//! - `rime.syrk` (symmetric `C = A @ A^T` with upper-triangle skipping & single-TMA reuse)
//! - `rime.chained_gemm` (single-TMA shared-`X` 2/3-output QKV / Gate+Up GEMM)
//! - `rime.batched_gemm` (3D batched `Y[B, M, N] = A[B, M, K] @ B[B, N, K]^T` with 3D TMA)
//!
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::gemm::{
    BatchedGemmSpec, ChainedGemmSpec, GemmEpilogue, GemmOutputDType, PlannedGemmKernel, SplitPair,
    SyrkSpec, emit_batched_gemm_pair_with_facts, emit_batched_gemm_ptx_with_facts,
    emit_chained_gemm_ptx_with_facts, emit_syrk_ptx_with_facts, plan_batched_gemm_pair_with_facts,
    plan_batched_gemm_with_facts, plan_chained_gemm_with_facts, plan_syrk_with_facts,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, Stage4LaunchInput, Stage4LaunchPlan, check_compile_target, check_plan_target,
    device_facts, emission_failure, emit_reason, finalize_stage4_compile,
    finalize_stage4_compile_launches, finalize_stage4_plan_abi, finalize_stage4_plan_launches,
    positive_u32_dim, read_plan_header, wire_dtype_to_mma_dtype, write_plan_header, write_wire,
};
use crate::wire::{
    CompileKernelRequest, Dtype, OutputAlias, RegionPlanRequest, ScratchBufferSpec,
};
use crate::XlaError;

const TAG_SYRK: u8 = 2;
const TAG_CHAINED_GEMM: u8 = 3;
const TAG_BATCHED_GEMM: u8 = 4;

/// Binary magic header for Stage 5.4 specialized GEMM plans (`"RXE4"`).
pub const MAGIC_STAGE4_GEMM_EXT_PLAN: &[u8; 4] = b"RXE4";

pub use crate::schema::{COMPOSITE_BATCHED_GEMM, COMPOSITE_CHAINED_GEMM, COMPOSITE_SYRK};

pub fn is_stage4_gemm_ext_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::GemmExt)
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
    Syrk {
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        batch: Option<u32>,
        m: u32,
        k: u32,
        a_km: bool,
        accumulate: bool,
        requested_tile: u32,
    },
    ChainedGemm {
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        num_outputs: u8,
        m: u32,
        k: u32,
        n_dims: Vec<u32>,
        has_bias: bool,
    },
    BatchedGemm {
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        epilogue: GemmEpilogue,
        batch: u32,
        b_batch: u32,
        m: u32,
        n: u32,
        k: u32,
        a_km: bool,
        b_kn: bool,
        accumulate: bool,
        accurate: bool,
        deterministic: bool,
    },
}

impl Stage4GemmExtKind {
    /// Names every non-product fused capability this specialized GEMM launch performs.
    pub(crate) fn fused_parts(&self) -> Vec<&'static str> {
        let mut parts = Vec::new();
        match self {
            Self::Syrk { accumulate, .. } => {
                if *accumulate {
                    parts.push("accumulate");
                }
            }
            Self::ChainedGemm { has_bias, .. } => {
                if *has_bias {
                    parts.push("bias");
                }
            }
            Self::BatchedGemm { epilogue, accumulate, .. } => {
                if !matches!(epilogue, GemmEpilogue::Plain) {
                    parts.push(epilogue.tag());
                }
                if *accumulate {
                    parts.push("accumulate");
                }
            }
        }
        parts
    }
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
            Stage4GemmExtKind::Syrk {
                dtype, output_dtype, batch, m, k, a_km, accumulate, requested_tile,
            } => Stage4GemmExtSpec::Syrk(SyrkSpec {
                target_sm: self.target_sm,
                dtype: *dtype, output_dtype: *output_dtype, batch: *batch,
                m: *m, k: *k, a_km: *a_km, accumulate: *accumulate,
                uses_pdl: self.uses_pdl, requested_tile: *requested_tile,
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
                n_dims: n_dims.clone(),
                has_bias: *has_bias,
                uses_pdl: self.uses_pdl,
            }),
            Stage4GemmExtKind::BatchedGemm {
                dtype, output_dtype, epilogue, batch, b_batch, m, n, k, a_km, b_kn, accumulate, accurate, deterministic,
            } => Stage4GemmExtSpec::BatchedGemm(BatchedGemmSpec {
                target_sm: self.target_sm,
                dtype: *dtype,
                output_dtype: *output_dtype,
                epilogue: *epilogue,
                batch: *batch,
                b_batch: *b_batch,
                m: *m,
                n: *n,
                k: *k,
                a_km: *a_km,
                b_kn: *b_kn,
                accumulate: *accumulate,
                uses_pdl: self.uses_pdl,
                accurate: *accurate,
                deterministic: *deterministic,
            }),
        };
        Ok((spec, facts))
    }

    fn plan_pair(&self) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        match &spec {
            Stage4GemmExtSpec::BatchedGemm(s) => {
                plan_batched_gemm_pair_with_facts(*s, facts).map_err(emit_reason)
            }
            Stage4GemmExtSpec::Syrk(_) | Stage4GemmExtSpec::ChainedGemm(_) => Ok(None),
        }
    }

    fn emit_pair(&self) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        match &spec {
            Stage4GemmExtSpec::BatchedGemm(s) => {
                emit_batched_gemm_pair_with_facts(*s, facts).map_err(emit_reason)
            }
            Stage4GemmExtSpec::Syrk(_) | Stage4GemmExtSpec::ChainedGemm(_) => Ok(None),
        }
    }

    fn plan_kernel(&self) -> Result<PlannedGemmKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match &spec {
            Stage4GemmExtSpec::Syrk(s) => plan_syrk_with_facts(*s, facts),
            Stage4GemmExtSpec::ChainedGemm(s) => plan_chained_gemm_with_facts(s, facts),
            Stage4GemmExtSpec::BatchedGemm(s) => plan_batched_gemm_with_facts(*s, facts),
        };
        res.map_err(emit_reason)
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let generated = match &spec {
            Stage4GemmExtSpec::Syrk(s) => {
                emit_syrk_ptx_with_facts(*s, facts).map_err(emit_reason)?
            }
            Stage4GemmExtSpec::ChainedGemm(s) => {
                emit_chained_gemm_ptx_with_facts(s, facts).map_err(emit_reason)?
            }
            Stage4GemmExtSpec::BatchedGemm(s) => {
                emit_batched_gemm_ptx_with_facts(*s, facts).map_err(emit_reason)?
            }
        };
        Ok(generated)
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate().map_err(XlaError::Wire)?;
        let mut out = write_plan_header(
            MAGIC_STAGE4_GEMM_EXT_PLAN,
            self.target_sm,
            self.max_smem_bytes,
            self.sm_count,
        );
        write_wire(&mut out, &self.uses_pdl)?;
        match &self.kind {
            Stage4GemmExtKind::Syrk {
                dtype, output_dtype, batch, m, k, a_km, accumulate, requested_tile,
            } => {
                out.push(TAG_SYRK);
                write_wire(&mut out, dtype)?;
                write_wire(&mut out, output_dtype)?;
                write_wire(&mut out, m)?;
                write_wire(&mut out, k)?;
                write_wire(&mut out, accumulate)?;
                write_wire(&mut out, requested_tile)?;
                let flags = u8::from(*a_km) | (u8::from(batch.is_some()) << 1);
                if flags != 0 {
                    out.push(flags);
                    if let Some(b) = batch {
                        write_wire(&mut out, b)?;
                    }
                }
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
                out.push(TAG_CHAINED_GEMM);
                write_wire(&mut out, dtype)?;
                write_wire(&mut out, output_dtype)?;
                write_wire(&mut out, num_outputs)?;
                write_wire(&mut out, m)?;
                write_wire(&mut out, k)?;
                for d in n_dims {
                    write_wire(&mut out, d)?;
                }
                if *num_outputs == 2 {
                    write_wire(&mut out, &0u32)?;
                }
                write_wire(&mut out, has_bias)?;
            }
            Stage4GemmExtKind::BatchedGemm {
                dtype, output_dtype, epilogue, batch, b_batch, m, n, k, a_km, b_kn, accumulate, accurate, deterministic,
            } => {
                out.push(TAG_BATCHED_GEMM);
                write_wire(&mut out, dtype)?;
                write_wire(&mut out, output_dtype)?;
                write_wire(&mut out, epilogue)?;
                for dim in [batch, m, n, k] {
                    write_wire(&mut out, dim)?;
                }
                write_wire(&mut out, accumulate)?;
                write_wire(&mut out, accurate)?;
                let has_b_bcast = *b_batch != 0 && *b_batch != *batch;
                let layout_flags = u8::from(*a_km)
                    | (u8::from(*b_kn) << 1)
                    | (u8::from(*deterministic) << 2)
                    | (u8::from(has_b_bcast) << 3);
                if layout_flags != 0 {
                    out.push(layout_flags);
                    if has_b_bcast {
                        write_wire(&mut out, b_batch)?;
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let (mut cur, target_sm, max_smem_bytes, sm_count) =
            read_plan_header(bytes, MAGIC_STAGE4_GEMM_EXT_PLAN, "Stage4GemmExtPlan")?;
        let uses_pdl = cur.read_bool()?;
        let kind = match cur.read_u8()? {
            TAG_SYRK => {
                let dtype = cur.read_wire()?;
                let output_dtype = cur.read_wire()?;
                let m = cur.read_u32()?;
                let k = cur.read_u32()?;
                let accumulate = cur.read_bool()?;
                let requested_tile = cur.read_u32()?;
                let (a_km, batch) = if cur.remaining() > 0 {
                    let flags = cur.read_u8()?;
                    if flags == 0 || flags > 3 {
                        return Err(XlaError::Wire(format!(
                            "invalid Syrk layout/batch trailer 0x{flags:02x}"
                        )));
                    }
                    let a_km = (flags & 1) != 0;
                    let batch = if (flags & 2) != 0 { Some(cur.read_u32()?) } else { None };
                    (a_km, batch)
                } else {
                    (false, None)
                };
                Stage4GemmExtKind::Syrk {
                    dtype, output_dtype, batch, m, k, a_km, accumulate, requested_tile,
                }
            }
            TAG_CHAINED_GEMM => {
                let dtype = cur.read_wire()?;
                let output_dtype = cur.read_wire()?;
                let num_outputs = cur.read_u8()?;
                let m = cur.read_u32()?;
                let k = cur.read_u32()?;
                if num_outputs < 2 {
                    return Err(XlaError::Wire(format!(
                        "ChainedGemm num_outputs {num_outputs} must be >= 2"
                    )));
                }
                let mut n_dims = Vec::with_capacity(usize::from(num_outputs));
                for _ in 0..usize::from(num_outputs) {
                    n_dims.push(cur.read_u32()?);
                }
                if num_outputs == 2 {
                    let pad = cur.read_u32()?;
                    if pad != 0 {
                        return Err(XlaError::Wire(format!(
                            "ChainedGemm num_outputs=2 expected 0 padding width, got {pad}"
                        )));
                    }
                }
                let has_bias = cur.read_bool()?;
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
            TAG_BATCHED_GEMM => {
                let dtype = cur.read_wire()?;
                let output_dtype = cur.read_wire()?;
                let epilogue = cur.read_wire()?;
                let batch = cur.read_u32()?;
                let m = cur.read_u32()?;
                let n = cur.read_u32()?;
                let k = cur.read_u32()?;
                let accumulate = cur.read_bool()?;
                let accurate = cur.read_bool()?;
                let (a_km, b_kn, deterministic, b_batch) = if cur.remaining() > 0 {
                    let flags = cur.read_u8()?;
                    if flags == 0 || flags > 15 {
                        return Err(XlaError::Wire(format!(
                            "invalid BatchedGemm layout trailer 0x{flags:02x}"
                        )));
                    }
                    let bb = if (flags & 8) != 0 {
                        let v = cur.read_u32()?;
                        if v == 0 || v >= batch || !batch.is_multiple_of(v) {
                            return Err(XlaError::Wire(format!(
                                "invalid BatchedGemm broadcast b_batch {v} for batch {batch}"
                            )));
                        }
                        v
                    } else {
                        batch
                    };
                    ((flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0, bb)
                } else {
                    (false, false, false, batch)
                };
                Stage4GemmExtKind::BatchedGemm {
                    dtype, output_dtype, epilogue, batch, b_batch, m, n, k, a_km, b_kn, accumulate, accurate, deterministic,
                }
            }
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
            Stage4GemmExtKind::Syrk {
                dtype,
                output_dtype,
                batch,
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
                if *m == 0 || *k == 0 || *batch == Some(0) {
                    return Err("Syrk batch, m, and k must be positive".into());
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
                if *num_outputs < 2 || *m == 0 || *k == 0 || n_dims.len() != usize::from(*num_outputs) {
                    return Err("ChainedGemm dimensions or num_outputs invalid".into());
                }
                if n_dims.contains(&0) {
                    return Err("ChainedGemm requires positive n_dims".into());
                }
                Ok(())
            }
            Stage4GemmExtKind::BatchedGemm {
                dtype,
                output_dtype,
                epilogue,
                batch,
                b_batch,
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
                let eff_bb = if *b_batch == 0 { *batch } else { *b_batch };
                if *batch == 0 || eff_bb == 0 || eff_bb > *batch || !batch.is_multiple_of(eff_bb) || *m == 0 || *n == 0 || *k == 0 {
                    return Err("BatchedGemm dimensions must be positive and b_batch must divide batch".into());
                }
                Ok(())
            }
        }
    }
}

fn build_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
) -> Result<Result<(Stage4GemmExtPlan, bool), String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let mut want_inplace = req.has_inplace_accumulator;
    let kind = match req.composite_name.as_str() {
        COMPOSITE_SYRK => {
            let rank = req.operands.first().map_or(0, |op| op.dims.len());
            if req.operands.is_empty()
                || (!results_optional && req.results.len() != 1)
                || !matches!(rank, 2 | 3)
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.syrk requires rank-2 A[M, K]/A[K, M] or rank-3 A[B, M, K]/A[B, K, M] and 1 result".into(),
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
                None if results_optional && req.results.is_empty() => {
                    wire_dtype_to_output_dtype(req.operands[0].dtype).unwrap_or(GemmOutputDType::F32)
                }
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
            let a_km = match attrs.take_str("a_layout")? {
                None | Some("mk") => false,
                Some("km") => true,
                Some(other) => {
                    return Ok(Err(format!(
                        "unsupported rime.syrk a_layout {other:?} (expected \"mk\" or \"km\")"
                    )));
                }
            };
            let (accumulate, inplace) =
                attrs.take_accumulate_and_inplace(req.has_inplace_accumulator)?;
            want_inplace = inplace;
            let requested_tile = attrs.take_u32("requested_tile", 0)?;
            let (batch, m_dim, k_dim) = if rank == 3 {
                let Ok(b) = positive_u32_dim(req.operands[0].dims[0], "B") else {
                    return Ok(Err("rime.syrk batch dimension exceeds u32 or is zero".into()));
                };
                (Some(b), if a_km { 2 } else { 1 }, if a_km { 1 } else { 2 })
            } else {
                (None, if a_km { 1 } else { 0 }, if a_km { 0 } else { 1 })
            };
            let (Ok(m), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[m_dim], "M"),
                positive_u32_dim(req.operands[0].dims[k_dim], "K"),
            ) else {
                return Ok(Err("rime.syrk dimensions exceed u32 or are zero".into()));
            };
            Stage4GemmExtKind::Syrk {
                dtype, output_dtype, batch, m, k, a_km, accumulate, requested_tile,
            }
        }
        COMPOSITE_CHAINED_GEMM => {
            let (p_cnt, has_bias) = if results_optional && req.results.is_empty() {
                let extra = req.operands.len().saturating_sub(1);
                // Biases are rank-1 `[N_p]` trailing operands while weights are rank-2 `[N_p, K]`.
                let default_bias = req.operands.last().is_some_and(|op| op.dims.len() == 1);
                let hb = attrs.take_bool("has_bias", default_bias)?;
                let p = if hb {
                    if !extra.is_multiple_of(2) {
                        return Err(XlaError::InvalidContract {
                            composite: req.composite_name.clone(),
                            detail: format!(
                                "rime.chained_gemm has_bias=true requires 1 + 2*P operands, got {}",
                                req.operands.len()
                            ),
                        });
                    }
                    extra / 2
                } else {
                    extra
                };
                (p, hb)
            } else {
                let p = req.results.len();
                let hb = attrs.take_bool("has_bias", req.operands.len() == 1 + 2 * p)?;
                (p, hb)
            };
            if p_cnt < 2 || p_cnt > usize::from(u8::MAX) || req.operands.len() < 1 + p_cnt {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "rime.chained_gemm requires >= 2 outputs and >= 1+P operands, got ({}, {})",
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
                None if results_optional && req.results.is_empty() => {
                    wire_dtype_to_output_dtype(req.operands[0].dtype).unwrap_or(GemmOutputDType::F32)
                }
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
            let (Ok(m), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(req.operands[0].dims[1], "K"),
            ) else {
                return Ok(Err("rime.chained_gemm M/K dimensions exceed u32 or are zero".into()));
            };
            let mut n_dims = Vec::with_capacity(p_cnt);
            for p in 0..p_cnt {
                if req.operands[1 + p].dims.len() != 2 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: format!("rime.chained_gemm weight {p} must be rank 2"),
                    });
                }
                match positive_u32_dim(req.operands[1 + p].dims[0], "N_p") {
                    Ok(np) => n_dims.push(np),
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
                || (!results_optional && req.results.len() != 1)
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
                None if results_optional && req.results.is_empty() => {
                    wire_dtype_to_output_dtype(req.operands[0].dtype).unwrap_or(GemmOutputDType::F32)
                }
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
            let a_km = match attrs.take_str("a_layout")? {
                None | Some("mk") => false,
                Some("km") => true,
                Some(other) => {
                    return Ok(Err(format!(
                        "unsupported rime.batched_gemm a_layout {other:?} (expected \"mk\" or \"km\")"
                    )));
                }
            };
            let b_kn = match attrs.take_str("b_layout")? {
                None | Some("nk") => false,
                Some("kn") => true,
                Some(other) => {
                    return Ok(Err(format!(
                        "unsupported rime.batched_gemm b_layout {other:?} (expected \"nk\" or \"kn\")"
                    )));
                }
            };
            let epilogue = match attrs.take_str("epilogue")? {
                Some(s) => match GemmEpilogue::from_str_name(s) {
                    Ok(ep) => ep,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => GemmEpilogue::Plain,
            };
            let (accumulate, inplace) =
                attrs.take_accumulate_and_inplace(req.has_inplace_accumulator)?;
            want_inplace = inplace;
            let accurate = attrs.take_bool("accurate", false)?;
            let deterministic = attrs.take_bool("deterministic", false)?;
            let (a_m_dim, a_k_dim) = if a_km { (2, 1) } else { (1, 2) };
            let (b_n_dim, b_k_dim) = if b_kn { (2, 1) } else { (1, 2) };
            let (Ok(batch), Ok(b_batch), Ok(m), Ok(n), Ok(k)) = (
                positive_u32_dim(req.operands[0].dims[0], "B"),
                positive_u32_dim(req.operands[1].dims[0], "B_b"),
                positive_u32_dim(req.operands[0].dims[a_m_dim], "M"),
                positive_u32_dim(req.operands[1].dims[b_n_dim], "N"),
                positive_u32_dim(req.operands[0].dims[a_k_dim], "K"),
            ) else {
                return Ok(Err(
                    "rime.batched_gemm dimensions exceed u32 or are zero".into(),
                ));
            };
            if !batch.is_multiple_of(b_batch)
                || req.operands[1].dims[b_k_dim] != req.operands[0].dims[a_k_dim]
            {
                return Ok(Err(
                    "rime.batched_gemm batch or contracting dimensions mismatch".into(),
                ));
            }
            Stage4GemmExtKind::BatchedGemm {
                dtype, output_dtype, epilogue, batch, b_batch, m, n, k, a_km, b_kn, accumulate, accurate, deterministic,
            }
        }
        other => return Ok(Err(format!("unsupported specialized GEMM composite {other:?}"))),
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok((
        Stage4GemmExtPlan {
            target_sm,
            max_smem_bytes: req.target.smem_per_block_optin,
            sm_count: req.target.sm_count,
            uses_pdl,
            kind,
        },
        want_inplace,
    )))
}

enum Stage4GemmExtSpec {
    Syrk(SyrkSpec),
    ChainedGemm(ChainedGemmSpec),
    BatchedGemm(BatchedGemmSpec),
}

pub fn plan_stage4_gemm_ext_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_stage4_gemm_ext_composite_detailed(req, false, true)?.outcome)
}

pub(crate) fn plan_stage4_gemm_ext_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
    defer_to_xla_reference: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let (plan, want_inplace) = match build_plan(req, target_sm, results_optional)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let deferred_hopper_ext = defer_to_xla_reference
        && plan.to_spec_and_facts().is_ok_and(|(spec, facts)| match spec {
            Stage4GemmExtSpec::BatchedGemm(ref bs) => {
                rime_ptx::codegen::cost::defers_hopper_bf16_batched_gemm(bs, &facts)
            }
            Stage4GemmExtSpec::Syrk(ref ss) => {
                rime_ptx::codegen::cost::defers_hopper_bf16_syrk(ss, &facts)
            }
            Stage4GemmExtSpec::ChainedGemm(_) => false,
        });
    if let Some(pair) = match plan.plan_pair() {
        Ok(p) => p,
        Err(EmitError::Plan(reason)) => {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    } {
        if want_inplace {
            return Ok(PlanResult::declined(format!(
                "in-place accumulator aliasing unsupported for split-K {}",
                plan.composite_name()
            )));
        }
        let scratch = vec![ScratchBufferSpec { size_bytes: pair.scratch_bytes, align_bytes: 16 }];
        let plans = [
            Stage4LaunchPlan {
                formal_abi: &pair.sums.formal_abi,
                ptx_version: pair.sums.isa_plan.ptx_version,
                operand_indices: &pair.sums_operands,
                result_indices: &[],
                scratch_bindings: &[(0, 0)],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
            Stage4LaunchPlan {
                formal_abi: &pair.finish.formal_abi,
                ptx_version: pair.finish.isa_plan.ptx_version,
                operand_indices: &pair.finish_operands,
                result_indices: &[0],
                scratch_bindings: &[(0, 0)],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
        ];
        let res = finalize_stage4_plan_launches(
            req,
            target_sm,
            Vec::new(),
            scratch,
            &plans,
            plan.encode()?,
            b"rime.xla.plan.stage4_gemm_ext.v1",
            plan.composite_name(),
            results_optional,
        )?
        .with_launch(pair.sums.launch_plan);
        if deferred_hopper_ext && matches!(res.outcome, PlanOutcome::Accepted(_)) {
            return Ok(PlanResult::reference(format!(
                "compute-bound Hopper BF16 {} deferred to XLA cuBLASLt",
                plan.composite_name()
            )));
        }
        return Ok(res);
    }
    let planned = match plan.plan_kernel() {
        Ok(p) => p,
        Err(EmitError::Plan(reason)) => {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    };
    let output_aliases = if want_inplace {
        let Some(rule) = planned
            .formal_abi
            .allowed_aliases
            .iter()
            .find(|a| a.ret_index == 0)
        else {
            return Ok(PlanResult::declined(format!(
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
    let res = finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        output_aliases,
        &[],
        backend_config,
        b"rime.xla.plan.stage4_gemm_ext.v1",
        plan.composite_name(),
        results_optional,
    )?
    .with_launch(planned.launch_plan);
    if deferred_hopper_ext && matches!(res.outcome, PlanOutcome::Accepted(_)) {
        return Ok(PlanResult::reference(format!(
            "compute-bound Hopper BF16 {} deferred to XLA cuBLASLt",
            plan.composite_name()
        )));
    }
    Ok(res)
}

pub fn compile_stage4_gemm_ext_kernel(
    req: &CompileKernelRequest,
) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4GemmExtPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    if let Some(pair) = plan
        .emit_pair()
        .map_err(|err| emission_failure(plan.composite_name(), err))?
    {
        let scratch = vec![ScratchBufferSpec { size_bytes: pair.scratch_bytes, align_bytes: 16 }];
        let inputs = vec![
            Stage4LaunchInput {
                emitted: pair.sums,
                operand_indices: pair.sums_operands,
                result_indices: Vec::new(),
                scratch_bindings: vec![(0, 0)],
                free_scalars: Vec::new(),
                zeroed_scratch_regions: Vec::new(),
                use_pdl: plan.uses_pdl,
            },
            Stage4LaunchInput {
                emitted: pair.finish,
                operand_indices: pair.finish_operands,
                result_indices: vec![0],
                scratch_bindings: vec![(0, 0)],
                free_scalars: Vec::new(),
                zeroed_scratch_regions: Vec::new(),
                use_pdl: false,
            },
        ];
        return finalize_stage4_compile_launches(
            req,
            target_sm,
            scratch,
            inputs,
            plan.composite_name(),
        );
    }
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
    use crate::plan::{plan_region, plan_region_with_output_dims};
    use crate::stage4_bridge::row_major_layout;
    use crate::wire::{CompileKernelRequest, DeviceTarget, Dtype, TensorDesc};

    fn b300_target() -> DeviceTarget {
        DeviceTarget {
            clock_mhz: 1980,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
            ..DeviceTarget::B300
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

        // Backward-compatible legacy P=2 wire encoding carries a zero 3rd width before `has_bias`;
        // nonzero padding in that slot is rejected cleanly.
        let mut legacy_p2 = plan_res.backend_config.clone();
        let dec_p2 = Stage4GemmExtPlan::decode(&legacy_p2).unwrap();
        assert_eq!(dec_p2.encode().unwrap(), legacy_p2);
        let pad_off = legacy_p2.len() - 5;
        assert_eq!(&legacy_p2[pad_off..pad_off + 4], &0u32.to_le_bytes());
        legacy_p2[pad_off..pad_off + 4].copy_from_slice(&64u32.to_le_bytes());
        assert!(Stage4GemmExtPlan::decode(&legacy_p2).is_err());

        // Mismatched n_dims.len() != num_outputs is rejected symmetrically by encode() & decode().
        let mut bad_n = dec;
        if let Stage4GemmExtKind::ChainedGemm { ref mut n_dims, .. } = bad_n.kind {
            n_dims.push(64);
        }
        assert!(bad_n.encode().is_err());
        let mut raw = plan_res.backend_config;
        raw.extend_from_slice(&64u32.to_le_bytes());
        assert!(Stage4GemmExtPlan::decode(&raw).is_err());

        // 4-output non-first-widest ChainedGemm (`n_dims = [64, 128, 64, 256]`) plans and compiles cleanly.
        let req4 = RegionPlanRequest {
            composite_name: COMPOSITE_CHAINED_GEMM.to_string(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[128, 64], false),
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[256, 64], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[64, 128], false),
                tensor(Dtype::Bf16, &[64, 64], false),
                tensor(Dtype::Bf16, &[64, 256], false),
            ],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan4) = plan_region(&req4).unwrap() else {
            panic!("expected 4-output non-first-widest ChainedGemm accepted");
        };
        let dec4 = Stage4GemmExtPlan::decode(&plan4.backend_config).unwrap();
        assert_eq!(dec4.encode().unwrap(), plan4.backend_config);
        let ok4 = compile_kernel(&CompileKernelRequest {
            backend_config: plan4.backend_config,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[128, 64], true),
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[256, 64], true),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 128], true),
                tensor(Dtype::Bf16, &[64, 64], true),
                tensor(Dtype::Bf16, &[64, 256], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        });
        assert!(ok4.is_ok(), "4-output non-first-widest ChainedGemm compile must succeed: {ok4:?}");
    }

    #[test]
    fn chained_gemm_output_dims_infers_implicit_bias_for_five_and_seven_operands() {
        let b300 = b300_target();
        let make_req = |operands: Vec<TensorDesc>| RegionPlanRequest {
            composite_name: COMPOSITE_CHAINED_GEMM.to_string(),
            composite_version: 1,
            target: b300,
            operands,
            results: Vec::new(),
            has_inplace_accumulator: false,
            attrs: Vec::new(),
        };
        let dims_2 = crate::plan::plan_composite_output_dims(&make_req(vec![
            tensor(Dtype::Bf16, &[64, 64], true),
            tensor(Dtype::Bf16, &[128, 64], true),
            tensor(Dtype::Bf16, &[64, 64], true),
            tensor(Dtype::F32, &[128], true),
            tensor(Dtype::F32, &[64], true),
        ]))
        .unwrap()
        .expect("5-operand biased chained_gemm should be accepted");
        assert_eq!(
            dims_2,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(1, 0)])]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![(2, 0)])]),
            ]
        );
        let dims_3 = crate::plan::plan_composite_output_dims(&make_req(vec![
            tensor(Dtype::Bf16, &[64, 64], true),
            tensor(Dtype::Bf16, &[128, 64], true),
            tensor(Dtype::Bf16, &[64, 64], true),
            tensor(Dtype::Bf16, &[64, 64], true),
            tensor(Dtype::F32, &[128], true),
            tensor(Dtype::F32, &[64], true),
            tensor(Dtype::F32, &[64], true),
        ]))
        .unwrap()
        .expect("7-operand biased chained_gemm should be accepted");
        assert_eq!(
            dims_3,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(1, 0)])]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![(2, 0)])]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![(3, 0)])]),
            ]
        );
    }

    #[test]
    fn batched_gemm_a_and_b_layouts_plan_encode_compile_and_reject_invalid() {
        let b300 = b300_target();
        for (a_layout, b_layout, a_dims, b_dims) in [
            ("mk", "kn", vec![3u64, 64, 128], vec![3u64, 128, 96]),
            ("km", "nk", vec![3, 128, 64], vec![3, 96, 128]),
            ("km", "kn", vec![3, 128, 64], vec![3, 128, 96]),
        ] {
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_BATCHED_GEMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &a_dims, false),
                    tensor(Dtype::Bf16, &b_dims, false),
                ],
                results: vec![tensor(Dtype::F32, &[3, 64, 96], false)],
                attrs: vec![
                    ("a_layout".into(), crate::wire::AttrValue::Str(a_layout.into())),
                    ("b_layout".into(), crate::wire::AttrValue::Str(b_layout.into())),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan_res) = plan_region(&req).unwrap() else {
                panic!("expected batched_gemm ({a_layout}, {b_layout}) accepted");
            };
            let dec = Stage4GemmExtPlan::decode(&plan_res.backend_config).unwrap();
            assert_eq!(dec.encode().unwrap(), plan_res.backend_config);
            let ok = compile_kernel(&CompileKernelRequest {
                backend_config: plan_res.backend_config,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &a_dims, true),
                    tensor(Dtype::Bf16, &b_dims, true),
                ],
                results: vec![tensor(Dtype::F32, &[3, 64, 96], true)],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            });
            assert!(ok.is_ok(), "batched_gemm ({a_layout}, {b_layout}) compile failed: {ok:?}");
            // Verify output-dim inference tracks the right free dimensions of A and B.
            let inferred = crate::plan::plan_composite_output_dims(&RegionPlanRequest {
                results: Vec::new(),
                ..req
            })
            .unwrap()
            .expect("output dims inferred");
            let a_m = if a_layout == "km" { 2 } else { 1 };
            let b_n = if b_layout == "kn" { 2 } else { 1 };
            assert_eq!(
                inferred,
                vec![Some(vec![Some(vec![(0, 0)]), Some(vec![(0, a_m)]), Some(vec![(1, b_n)])])]
            );
        }

        // Invalid layout name or mismatched K dim must be declined cleanly.
        for (bad_attrs, a_dims, b_dims) in [
            (vec![("a_layout".into(), crate::wire::AttrValue::Str("bad".into()))], vec![2, 64, 64], vec![2, 64, 64]),
            (vec![("b_layout".into(), crate::wire::AttrValue::Str("bad".into()))], vec![2, 64, 64], vec![2, 64, 64]),
            (
                vec![("a_layout".into(), crate::wire::AttrValue::Str("km".into())), ("b_layout".into(), crate::wire::AttrValue::Str("kn".into()))],
                vec![2, 128, 64],
                vec![2, 64, 96],
            ),
        ] {
            let bad = RegionPlanRequest {
                composite_name: COMPOSITE_BATCHED_GEMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &a_dims, false),
                    tensor(Dtype::Bf16, &b_dims, false),
                ],
                results: vec![tensor(Dtype::F32, &[2, 64, 96], false)],
                attrs: bad_attrs,
                has_inplace_accumulator: false,
            };
            assert!(matches!(plan_region(&bad).unwrap(), PlanOutcome::Declined(_)));
        }

        // Legacy RXE4 tag 4 wire compatibility: frozen byte literal (magic "RXE4", ABI v6,
        // Sm103a=1031, smem=232448, sm_count=160, uses_pdl=0, tag=4, Bf16=0, F32=0, Plain=0,
        // B=2, M=64, N=64, K=64, accumulate=1, accurate=0) so header/tag/discriminant drift fails.
        const PRIOR_BATCHED_BYTES: &[u8] = &[
            b'R', b'X', b'E', b'4',
            6, 0, 0, 0,             // RIME_XLA_ABI_VERSION = 6
            0x07, 0x04,             // TargetSm::Sm103a = 1031
            0x00, 0x8c, 0x03, 0x00, // max_smem_bytes = 232_448
            0xa0, 0x00, 0x00, 0x00, // sm_count = 160
            0,                      // uses_pdl = false
            4,                      // TAG_BATCHED_GEMM = 4
            0, 0, 0,                // Bf16=0, F32=0, Plain=0
            2, 0, 0, 0,             // batch = 2
            64, 0, 0, 0,            // m = 64
            64, 0, 0, 0,            // n = 64
            64, 0, 0, 0,            // k = 64
            1, 0,                   // accumulate = true, accurate = false
        ];

        let mk_nk = Stage4GemmExtPlan {
            target_sm: TargetSm::Sm103a,
            max_smem_bytes: 232_448,
            sm_count: 160,
            uses_pdl: false,
            kind: Stage4GemmExtKind::BatchedGemm {
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                batch: 2,
                b_batch: 2,
                m: 64,
                n: 64,
                k: 64,
                a_km: false,
                b_kn: false,
                accumulate: true,
                accurate: false,
                deterministic: false,
            },
        };
        assert_eq!(Stage4GemmExtPlan::decode(PRIOR_BATCHED_BYTES).unwrap(), mk_nk);
        assert_eq!(mk_nk.encode().unwrap().as_slice(), PRIOR_BATCHED_BYTES);
        let mut km_kn = mk_nk;
        if let Stage4GemmExtKind::BatchedGemm { ref mut a_km, ref mut b_kn, ref mut deterministic, .. } = km_kn.kind {
            *a_km = true;
            *b_kn = true;
            *deterministic = true;
        }
        let trailer_bytes = km_kn.encode().unwrap();
        assert_eq!(trailer_bytes.len(), PRIOR_BATCHED_BYTES.len() + 1);
        assert_eq!(*trailer_bytes.last().unwrap(), 0x07);
        assert_eq!(Stage4GemmExtPlan::decode(&trailer_bytes).unwrap(), km_kn);
        for bad_trailer in [0x00u8, 0x08u8] {
            let mut bad_wire = PRIOR_BATCHED_BYTES.to_vec();
            bad_wire.push(bad_trailer);
            assert!(
                Stage4GemmExtPlan::decode(&bad_wire).is_err(),
                "layout trailer 0x{bad_trailer:02x} must be rejected"
            );
        }
        // Broadcast dim-3 (`b_batch` dividing `batch`): wire round-trip + composite planning/compile.
        let mut bcast_plan = km_kn;
        if let Stage4GemmExtKind::BatchedGemm { ref mut batch, ref mut b_batch, .. } = bcast_plan.kind {
            *batch = 6;
            *b_batch = 2;
        }
        let bcast_wire = bcast_plan.encode().unwrap();
        assert_eq!(Stage4GemmExtPlan::decode(&bcast_wire).unwrap(), bcast_plan);
        let bcast_req = RegionPlanRequest {
            composite_name: COMPOSITE_BATCHED_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[6, 64, 64], false), tensor(Dtype::Bf16, &[2, 64, 64], false)],
            results: vec![tensor(Dtype::F32, &[6, 64, 64], false)],
            attrs: vec![("output_dtype".into(), crate::wire::AttrValue::Str("f32".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(bcast_resp) = plan_region(&bcast_req).unwrap() else {
            panic!("expected accepted broadcast rime.batched_gemm");
        };
        let compiled_bcast = compile_kernel(&CompileKernelRequest {
            backend_config: bcast_resp.backend_config,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[6, 64, 64], true),
                tensor(Dtype::Bf16, &[2, 64, 64], true),
            ],
            results: vec![tensor(Dtype::F32, &[6, 64, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("broadcast rime.batched_gemm compile failed");
        assert_eq!(compiled_bcast.launches.len(), 1);
        let bcast_launch = &compiled_bcast.launches[0];
        assert_eq!(bcast_launch.grid_dims[2], 6);
        assert_eq!(bcast_launch.tma_descriptors.len(), 2);
        assert_eq!((bcast_launch.tma_descriptors[0].rank, bcast_launch.tma_descriptors[0].global_dims[2]), (3, 6));
        assert_eq!((bcast_launch.tma_descriptors[1].rank, bcast_launch.tma_descriptors[1].global_dims[2]), (3, 2));
        assert!(matches!(bcast_launch.payload, crate::wire::CompiledKernelPayload::Ptx(_)));
        let mut bad_bcast = bcast_req;
        bad_bcast.operands[1] = tensor(Dtype::Bf16, &[4, 64, 64], false);
        assert!(matches!(plan_region(&bad_bcast).unwrap(), PlanOutcome::Declined(_)));

        // Batched & K-major `rime.syrk` planning, compilation, and frozen RXE4 tag 2 literal fixture.
        const PRIOR_SYRK_BYTES: &[u8] = &[
            b'R', b'X', b'E', b'4',
            6, 0, 0, 0,             // RIME_XLA_ABI_VERSION = 6
            0x07, 0x04,             // TargetSm::Sm103a = 1031
            0x00, 0x8c, 0x03, 0x00, // max_smem_bytes = 232_448
            0xa0, 0x00, 0x00, 0x00, // sm_count = 160
            0,                      // uses_pdl = false
            2,                      // TAG_SYRK = 2
            0, 0,                   // Bf16=0, F32=0
            128, 0, 0, 0,           // m = 128
            64, 0, 0, 0,            // k = 64
            1,                      // accumulate = true
            0, 0, 0, 0,             // requested_tile = 0
        ];

        let syrk_2d_mk = Stage4GemmExtPlan {
            target_sm: TargetSm::Sm103a,
            max_smem_bytes: 232_448,
            sm_count: 160,
            uses_pdl: false,
            kind: Stage4GemmExtKind::Syrk {
                dtype: MmaDType::Bf16, output_dtype: GemmOutputDType::F32, batch: None,
                m: 128, k: 64, a_km: false, accumulate: true, requested_tile: 0,
            },
        };
        assert_eq!(Stage4GemmExtPlan::decode(PRIOR_SYRK_BYTES).unwrap(), syrk_2d_mk);
        assert_eq!(syrk_2d_mk.encode().unwrap().as_slice(), PRIOR_SYRK_BYTES);

        for (batch, a_km, want_flag, extra_len) in [
            (None, true, 0x01u8, 1usize),
            (Some(4), false, 0x02u8, 5usize),
            (Some(4), true, 0x03u8, 5usize),
        ] {
            let mut p = syrk_2d_mk.clone();
            if let Stage4GemmExtKind::Syrk { batch: ref mut b, a_km: ref mut km, .. } = p.kind {
                *b = batch;
                *km = a_km;
            }
            let encoded = p.encode().unwrap();
            assert_eq!(encoded.len(), PRIOR_SYRK_BYTES.len() + extra_len);
            assert_eq!(encoded[PRIOR_SYRK_BYTES.len()], want_flag);
            assert_eq!(Stage4GemmExtPlan::decode(&encoded).unwrap(), p);
        }
        for bad_trailer in [0x00u8, 0x04u8] {
            let mut bad_wire = PRIOR_SYRK_BYTES.to_vec();
            bad_wire.push(bad_trailer);
            assert!(Stage4GemmExtPlan::decode(&bad_wire).is_err());
        }

        let bad_syrk_req = RegionPlanRequest {
            composite_name: COMPOSITE_SYRK.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[2, 64, 128], false)],
            results: vec![tensor(Dtype::F32, &[2, 64, 65], false)],
            attrs: vec![("a_layout".into(), crate::wire::AttrValue::Str("mk".into()))],
            has_inplace_accumulator: false,
        };
        let bad_syrk = plan_region_with_output_dims(&bad_syrk_req).unwrap();
        assert!(matches!(bad_syrk.outcome, PlanOutcome::Declined(_)));
        assert_eq!(bad_syrk.gemm_launch, None);
        assert_eq!(bad_syrk.splits, None);

        for (a_dims, out_dims, layout) in [
            (vec![128, 64], vec![64, 64], "km"),
            (vec![4, 64, 128], vec![4, 64, 64], "mk"),
            (vec![4, 128, 64], vec![4, 64, 64], "km"),
        ] {
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_SYRK.into(),
                composite_version: 1,
                target: b300,
                operands: vec![tensor(Dtype::Bf16, &a_dims, false)],
                results: vec![tensor(Dtype::F32, &out_dims, false)],
                attrs: vec![("a_layout".into(), crate::wire::AttrValue::Str(layout.into()))],
                has_inplace_accumulator: false,
            };
            let detailed = plan_region_with_output_dims(&req).unwrap();
            assert!(detailed.gemm_launch.is_some());
            assert_eq!(detailed.splits, Some(1));
            let PlanOutcome::Accepted(plan) = detailed.outcome else {
                panic!("expected Accepted for rime.syrk a_dims={a_dims:?} layout={layout}");
            };
            let compile_req = CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b300,
                operands: vec![tensor(Dtype::Bf16, &a_dims, true)],
                results: vec![tensor(Dtype::F32, &out_dims, true)],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            };
            let compiled = compile_kernel(&compile_req).unwrap();
            assert_eq!(compiled.launches.len(), 1);
        }

        // Explicit `inplace=true` attribute aliasing & `inplace=true, accumulate=false` rejection
        // across `rime.syrk`, `rime.batched_gemm`, and `rime.chained_gemm` (`has_inplace_accumulator`).
        for (name, operands, results, attrs, expected_alias_op) in [
            (
                COMPOSITE_SYRK,
                vec![tensor(Dtype::Bf16, &[4, 64, 128], false), tensor(Dtype::F32, &[4, 64, 64], false)],
                vec![tensor(Dtype::F32, &[4, 64, 64], false)],
                vec![("inplace".into(), crate::wire::AttrValue::Bool(true))],
                1u32,
            ),
            (
                COMPOSITE_BATCHED_GEMM,
                vec![
                    tensor(Dtype::Bf16, &[4, 64, 128], false),
                    tensor(Dtype::Bf16, &[4, 96, 128], false),
                    tensor(Dtype::F32, &[4, 64, 96], false),
                ],
                vec![tensor(Dtype::F32, &[4, 64, 96], false)],
                vec![
                    ("epilogue".into(), crate::wire::AttrValue::Str("silu".into())),
                    ("accumulate".into(), crate::wire::AttrValue::Bool(true)),
                    ("inplace".into(), crate::wire::AttrValue::Bool(true)),
                ],
                2u32,
            ),
            (
                COMPOSITE_BATCHED_GEMM,
                vec![
                    tensor(Dtype::Bf16, &[4, 64, 128], false),
                    tensor(Dtype::Bf16, &[4, 96, 128], false),
                    tensor(Dtype::F32, &[4, 96], false),
                    tensor(Dtype::Bf16, &[4, 64, 96], false),
                ],
                vec![tensor(Dtype::Bf16, &[4, 64, 96], false)],
                vec![
                    ("epilogue".into(), crate::wire::AttrValue::Str("bias".into())),
                    ("inplace".into(), crate::wire::AttrValue::Bool(true)),
                ],
                3u32,
            ),
        ] {
            let req = RegionPlanRequest {
                composite_name: name.into(),
                composite_version: 1,
                target: b300,
                operands: operands.clone(),
                results: results.clone(),
                attrs: attrs.clone(),
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("expected Accepted for {name} inplace attrs={attrs:?}");
            };
            assert_eq!(
                plan.output_aliases,
                vec![OutputAlias { result_index: 0, operand_index: expected_alias_op }]
            );
            let with_layout = |ts: &[TensorDesc]| -> Vec<TensorDesc> {
                ts.iter()
                    .map(|t| tensor(t.dtype, &t.dims, true))
                    .collect()
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b300,
                operands: with_layout(&operands),
                results: with_layout(&results),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(compiled.launches.len(), 1);

            let mut conflict_attrs = attrs;
            conflict_attrs.retain(|(k, _)| k != "accumulate");
            conflict_attrs.push(("accumulate".into(), crate::wire::AttrValue::Bool(false)));
            let conflict = RegionPlanRequest {
                attrs: conflict_attrs,
                ..req
            };
            assert!(
                matches!(plan_region(&conflict), Err(XlaError::InvalidContract { .. })),
                "{name} with inplace=true and accumulate=false must return InvalidContract"
            );
        }

        // `rime.chained_gemm` declines `has_inplace_accumulator = true` cleanly.
        let t64 = tensor(Dtype::Bf16, &[64, 64], false);
        let chained_inplace = RegionPlanRequest {
            composite_name: COMPOSITE_CHAINED_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![t64.clone(); 3],
            results: vec![t64; 2],
            attrs: Vec::new(),
            has_inplace_accumulator: true,
        };
        assert!(matches!(plan_region(&chained_inplace).unwrap(), PlanOutcome::Declined(_)));

        // Deterministic 2-launch ordered partial-plane Split-K `rime.batched_gemm` for BF16 & F32
        // (zero atomics, zero memset, works under both `deterministic=false` and `true`).
        for (out_str, out_dt, det) in [
            ("bf16", Dtype::Bf16, true),
            ("f32", Dtype::F32, true),
            ("bf16", Dtype::Bf16, false),
        ] {
            let mut attrs = vec![("output_dtype".into(), crate::wire::AttrValue::Str(out_str.into()))];
            if det {
                attrs.push(("deterministic".into(), crate::wire::AttrValue::Bool(true)));
            }
            let split_req = RegionPlanRequest {
                composite_name: COMPOSITE_BATCHED_GEMM.into(),
                composite_version: 1,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &[12, 64, 1024], false),
                    tensor(Dtype::Bf16, &[12, 64, 1024], false),
                ],
                results: vec![tensor(out_dt, &[12, 64, 64], false)],
                attrs,
                has_inplace_accumulator: false,
            };
            let split_detailed = plan_region_with_output_dims(&split_req).unwrap();
            assert!(split_detailed.splits.is_some_and(|s| s > 1));
            let PlanOutcome::Accepted(split_plan) = split_detailed.outcome else {
                panic!("expected Accepted for {out_str} det={det} split-K rime.batched_gemm");
            };
            assert_eq!(split_plan.scratch_buffers.len(), 1);
            let split_compiled = compile_kernel(&CompileKernelRequest {
                backend_config: split_plan.backend_config,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &[12, 64, 1024], true),
                    tensor(Dtype::Bf16, &[12, 64, 1024], true),
                ],
                results: vec![tensor(out_dt, &[12, 64, 64], true)],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(split_compiled.launches.len(), 2);
            assert!(split_compiled.launches[0].zeroed_scratch_regions.is_empty());
            assert!(split_compiled.launches[1].zeroed_scratch_regions.is_empty());
        }
    }

    #[test]
    fn hopper_compute_bound_bf16_batched_gemm_and_syrk_defer_to_reference() {
        let b300 = b300_target();
        let h100 = DeviceTarget { sm_major: 9, sm_minor: 0, sm_count: 132, ..b300 };
        let req = |dev: DeviceTarget, m: u64, n: u64, k: u64| RegionPlanRequest {
            composite_name: COMPOSITE_BATCHED_GEMM.into(),
            composite_version: 1,
            target: dev,
            operands: vec![
                tensor(Dtype::Bf16, &[4, m, k], false),
                tensor(Dtype::Bf16, &[4, n, k], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[4, m, n], false)],
            attrs: vec![("output_dtype".into(), crate::wire::AttrValue::Str("bf16".into()))],
            has_inplace_accumulator: false,
        };
        assert!(
            matches!(plan_region(&req(h100, 1024, 2048, 1024)).unwrap(), PlanOutcome::Reference(_)),
            "Hopper compute-bound BF16 batched GEMM must defer to cuBLASLt"
        );
        assert!(
            matches!(crate::plan::plan_region_standalone(&req(h100, 1024, 2048, 1024)).unwrap(), PlanOutcome::Accepted(_)),
            "standalone mode must still accept Hopper BF16 batched GEMM"
        );
        assert!(
            matches!(plan_region(&req(h100, 64, 128, 128)).unwrap(), PlanOutcome::Accepted(_)),
            "small Hopper BF16 batched GEMM must stay on Rime"
        );
        assert!(
            matches!(plan_region(&req(b300, 1024, 2048, 1024)).unwrap(), PlanOutcome::Accepted(_)),
            "Blackwell compute-bound BF16 batched GEMM must stay on Rime"
        );
        let syrk_req = |dev: DeviceTarget, m: u64, k: u64| RegionPlanRequest {
            composite_name: COMPOSITE_SYRK.into(),
            composite_version: 1,
            target: dev,
            operands: vec![tensor(Dtype::Bf16, &[4, m, k], false)],
            results: vec![tensor(Dtype::Bf16, &[4, m, m], false)],
            attrs: vec![("output_dtype".into(), crate::wire::AttrValue::Str("bf16".into()))],
            has_inplace_accumulator: false,
        };
        assert!(
            matches!(plan_region(&syrk_req(h100, 1024, 2048)).unwrap(), PlanOutcome::Reference(_)),
            "Hopper compute-bound BF16 syrk must defer to cuBLASLt"
        );
        assert!(
            matches!(crate::plan::plan_region_standalone(&syrk_req(h100, 1024, 2048)).unwrap(), PlanOutcome::Accepted(_)),
            "standalone mode must still accept Hopper BF16 syrk"
        );
        assert!(
            matches!(plan_region(&syrk_req(h100, 64, 128)).unwrap(), PlanOutcome::Accepted(_)),
            "small Hopper BF16 syrk must stay on Rime"
        );
        assert!(
            matches!(plan_region(&syrk_req(b300, 1024, 2048)).unwrap(), PlanOutcome::Accepted(_)),
            "Blackwell compute-bound BF16 syrk must stay on Rime"
        );
    }
}
