//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 dense/persistent/CLC/ping-pong/block-scaled
//! GEMM (`rime.gemm`) and MoE ragged grouped GEMM (`rime.grouped_gmm`, `rime.grouped_tgmm`),
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmGatherMode, GemmHardwareFacts, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest, GemmScaleMode, GroupedGemmSpec, Stage4GemmSpec,
    emit_grouped_gmm_ptx_with_facts, emit_grouped_tgmm_ptx_with_facts,
    emit_stage4_gemm_ptx_with_facts,
};
use rime_ptx::codegen::ir::GeneratedKernel;

use crate::compile::{assemble_or_wrap_ptx, compute_kernel_digest};
use crate::plan::{PlanOutcome, driver_ptx_supports_target};
use crate::stage4_bridge::{
    AttrMap, PlanCursor, driver_ptx_supports_version, evaluate_formal_abi_launch,
    mma_dtype_from_u8, mma_dtype_to_u8, row_major_layout, wire_dtype_to_mma_dtype,
};
use crate::wire::{
    CompileKernelRequest, CompileKernelResponse, Dtype, OutputAlias, RegionPlanRequest,
    RegionPlanResponse,
};
use crate::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

/// Binary magic header for encoded Stage 4 GEMM / grouped-GEMM kernel plans (`"RXG4"`).
pub const MAGIC_STAGE4_GEMM_PLAN: &[u8; 4] = b"RXG4";

pub const COMPOSITE_STAGE4_GEMM: &str = "rime.gemm";
pub const COMPOSITE_GROUPED_GMM: &str = "rime.grouped_gmm";
pub const COMPOSITE_GROUPED_TGMM: &str = "rime.grouped_tgmm";

/// Returns whether `composite_name` belongs to the Stage 4 GEMM / MoE grouped-GEMM family.
pub fn is_stage4_gemm_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_STAGE4_GEMM | COMPOSITE_GROUPED_GMM | COMPOSITE_GROUPED_TGMM
    )
}

fn kind_to_u8(kind: GemmKernelKind) -> u8 {
    match kind {
        GemmKernelKind::Dense => 0,
        GemmKernelKind::GroupedGmm => 1,
        GemmKernelKind::GroupedTgmm => 2,
    }
}

fn kind_from_u8(v: u8) -> Result<GemmKernelKind, XlaError> {
    match v {
        0 => Ok(GemmKernelKind::Dense),
        1 => Ok(GemmKernelKind::GroupedGmm),
        2 => Ok(GemmKernelKind::GroupedTgmm),
        other => Err(XlaError::Wire(format!("unknown GemmKernelKind tag {other}"))),
    }
}

fn output_dtype_to_u8(dt: GemmOutputDType) -> u8 {
    match dt {
        GemmOutputDType::F32 => 0,
        GemmOutputDType::Bf16 => 1,
        GemmOutputDType::F16 => 2,
        GemmOutputDType::F8E4M3 => 3,
        GemmOutputDType::MxFp8 => 4,
        GemmOutputDType::NvFp4 => 5,
    }
}

fn output_dtype_from_u8(v: u8) -> Result<GemmOutputDType, XlaError> {
    match v {
        0 => Ok(GemmOutputDType::F32),
        1 => Ok(GemmOutputDType::Bf16),
        2 => Ok(GemmOutputDType::F16),
        3 => Ok(GemmOutputDType::F8E4M3),
        4 => Ok(GemmOutputDType::MxFp8),
        5 => Ok(GemmOutputDType::NvFp4),
        other => Err(XlaError::Wire(format!(
            "unknown GemmOutputDType tag {other}"
        ))),
    }
}

fn epilogue_to_u8(ep: GemmEpilogue) -> u8 {
    match ep {
        GemmEpilogue::Plain => 0,
        GemmEpilogue::Bias => 1,
        GemmEpilogue::ResidualAdd => 2,
        GemmEpilogue::BiasResidualAdd => 3,
        GemmEpilogue::Silu => 4,
        GemmEpilogue::Gelu => 5,
        GemmEpilogue::ReluSq => 6,
        GemmEpilogue::SwigluPacked => 7,
    }
}

fn epilogue_from_u8(v: u8) -> Result<GemmEpilogue, XlaError> {
    match v {
        0 => Ok(GemmEpilogue::Plain),
        1 => Ok(GemmEpilogue::Bias),
        2 => Ok(GemmEpilogue::ResidualAdd),
        3 => Ok(GemmEpilogue::BiasResidualAdd),
        4 => Ok(GemmEpilogue::Silu),
        5 => Ok(GemmEpilogue::Gelu),
        6 => Ok(GemmEpilogue::ReluSq),
        7 => Ok(GemmEpilogue::SwigluPacked),
        other => Err(XlaError::Wire(format!("unknown GemmEpilogue tag {other}"))),
    }
}

fn scale_mode_to_u8(mode: GemmScaleMode) -> u8 {
    match mode {
        GemmScaleMode::None => 0,
        GemmScaleMode::StepScales1x128 => 1,
        GemmScaleMode::BlockScaledMxFp8 => 2,
        GemmScaleMode::BlockScaledNvFp4 => 3,
    }
}

fn scale_mode_from_u8(v: u8) -> Result<GemmScaleMode, XlaError> {
    match v {
        0 => Ok(GemmScaleMode::None),
        1 => Ok(GemmScaleMode::StepScales1x128),
        2 => Ok(GemmScaleMode::BlockScaledMxFp8),
        3 => Ok(GemmScaleMode::BlockScaledNvFp4),
        other => Err(XlaError::Wire(format!("unknown GemmScaleMode tag {other}"))),
    }
}

fn gather_mode_to_u8(mode: GemmGatherMode) -> u8 {
    match mode {
        GemmGatherMode::None => 0,
        GemmGatherMode::GatheredRows => 1,
        GemmGatherMode::GatheredSteps => 2,
    }
}

fn gather_mode_from_u8(v: u8) -> Result<GemmGatherMode, XlaError> {
    match v {
        0 => Ok(GemmGatherMode::None),
        1 => Ok(GemmGatherMode::GatheredRows),
        2 => Ok(GemmGatherMode::GatheredSteps),
        other => Err(XlaError::Wire(format!("unknown GemmGatherMode tag {other}"))),
    }
}

fn infer_output_dtype(results: &[crate::wire::TensorDesc]) -> Option<GemmOutputDType> {
    match (results.first()?.dtype, results.len()) {
        (Dtype::F32, 1) => Some(GemmOutputDType::F32),
        (Dtype::Bf16, 1) => Some(GemmOutputDType::Bf16),
        (Dtype::F16, 1) => Some(GemmOutputDType::F16),
        (Dtype::F8E4M3Fn, 1) => Some(GemmOutputDType::F8E4M3),
        (Dtype::F8E4M3Fn, 2) => Some(GemmOutputDType::MxFp8),
        _ => None,
    }
}

fn validate_out_tensor_scale(
    kind: GemmKernelKind,
    output_dtype: GemmOutputDType,
    bits_opt: Option<u32>,
) -> Result<(), String> {
    let needs_scale =
        matches!(kind, GemmKernelKind::Dense) && matches!(output_dtype, GemmOutputDType::NvFp4);
    match (needs_scale, bits_opt) {
        (true, Some(bits)) => {
            let val = f32::from_bits(bits);
            if !val.is_finite() || val <= 0.0 {
                return Err("GEMM NvFp4 out_tensor_scale must be finite and strictly positive".into());
            }
            Ok(())
        }
        (true, None) => Err("GEMM NvFp4 output requires explicit out_tensor_scale attribute".into()),
        (false, Some(_)) => Err(
            "out_tensor_scale attribute is only valid for dense GEMM with nvfp4 output_dtype".into(),
        ),
        (false, None) => Ok(()),
    }
}

fn effective_gemm_facts(
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
) -> Result<GemmHardwareFacts, String> {
    let mut facts = GemmHardwareFacts::for_sm(target_sm)
        .map_err(|err| format!("unsupported GEMM target {target_sm}: {err:?}"))?;
    if max_smem_bytes > 0 {
        facts.max_smem_bytes = facts.max_smem_bytes.min(max_smem_bytes);
    }
    if sm_count > 0 {
        facts.multiprocessors = sm_count.clamp(1, 4096);
    }
    Ok(facts)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4GemmPlan {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    pub out_tensor_scale_bits: Option<u32>,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
}

impl Stage4GemmPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.req.kind {
            GemmKernelKind::Dense => COMPOSITE_STAGE4_GEMM,
            GemmKernelKind::GroupedGmm => COMPOSITE_GROUPED_GMM,
            GemmKernelKind::GroupedTgmm => COMPOSITE_GROUPED_TGMM,
        }
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, String> {
        let facts = effective_gemm_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let res = match self.req.kind {
            GemmKernelKind::Dense => emit_stage4_gemm_ptx_with_facts(
                Stage4GemmSpec {
                    target_sm: self.target_sm,
                    req: self.req,
                },
                facts,
            ),
            GemmKernelKind::GroupedGmm => emit_grouped_gmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: self.target_sm,
                    req: self.req,
                },
                facts,
            ),
            GemmKernelKind::GroupedTgmm => emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: self.target_sm,
                    req: self.req,
                },
                facts,
            ),
        };
        res.map_err(|err| format!("{err:?}"))
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(MAGIC_STAGE4_GEMM_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm.as_u16().to_le_bytes());
        out.push(kind_to_u8(self.req.kind));
        out.push(mma_dtype_to_u8(self.req.dtype));
        out.push(output_dtype_to_u8(self.req.output_dtype));
        out.push(epilogue_to_u8(self.req.epilogue));
        out.push(scale_mode_to_u8(self.req.scale_mode));
        out.push(gather_mode_to_u8(self.req.gather_mode));
        out.extend_from_slice(&self.req.m.to_le_bytes());
        out.extend_from_slice(&self.req.n.to_le_bytes());
        out.extend_from_slice(&self.req.k.to_le_bytes());
        out.extend_from_slice(&self.req.groups.to_le_bytes());
        out.push(u8::from(self.req.accumulate));
        out.push(u8::from(self.req.tiled_scales));
        out.push(u8::from(self.req.persistent));
        out.push(u8::from(self.req.uses_pdl));
        out.push(u8::from(self.req.uses_clc));
        out.push(u8::from(self.req.accurate));
        out.extend_from_slice(&self.req.requested_tile_m.to_le_bytes());
        out.extend_from_slice(&self.req.requested_tile_n.to_le_bytes());
        out.extend_from_slice(&self.req.requested_tile_k.to_le_bytes());
        out.extend_from_slice(&self.req.requested_stages.to_le_bytes());
        match self.out_tensor_scale_bits {
            Some(bits) => {
                out.push(1);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&self.max_smem_bytes.to_le_bytes());
        out.extend_from_slice(&self.sm_count.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_GEMM_PLAN, "Stage4GemmPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let kind = kind_from_u8(cur.read_u8()?)?;
        let dtype = mma_dtype_from_u8(cur.read_u8()?)?;
        let output_dtype = output_dtype_from_u8(cur.read_u8()?)?;
        let epilogue = epilogue_from_u8(cur.read_u8()?)?;
        let scale_mode = scale_mode_from_u8(cur.read_u8()?)?;
        let gather_mode = gather_mode_from_u8(cur.read_u8()?)?;
        let m = cur.read_u32()?;
        let n = cur.read_u32()?;
        let k = cur.read_u32()?;
        let groups = cur.read_u32()?;
        let accumulate = cur.read_bool()?;
        let tiled_scales = cur.read_bool()?;
        let persistent = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let uses_clc = cur.read_bool()?;
        let accurate = cur.read_bool()?;
        let requested_tile_m = cur.read_u32()?;
        let requested_tile_n = cur.read_u32()?;
        let requested_tile_k = cur.read_u32()?;
        let requested_stages = cur.read_u32()?;
        let out_tensor_scale_bits = if cur.read_bool()? {
            Some(cur.read_u32()?)
        } else {
            None
        };
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        cur.finish()?;
        validate_out_tensor_scale(kind, output_dtype, out_tensor_scale_bits)
            .map_err(XlaError::Wire)?;
        Ok(Self {
            target_sm,
            req: GemmPlanRequest {
                kind,
                dtype,
                output_dtype,
                epilogue,
                scale_mode,
                gather_mode,
                m,
                n,
                k,
                groups,
                accumulate,
                tiled_scales,
                persistent,
                uses_pdl,
                uses_clc,
                accurate,
                requested_tile_m,
                requested_tile_n,
                requested_tile_k,
                requested_stages,
            },
            out_tensor_scale_bits,
            max_smem_bytes,
            sm_count,
        })
    }
}

fn dim_to_u32(val: u64, label: &str) -> Result<u32, String> {
    if val == 0 {
        return Err(format!("{label} must be positive"));
    }
    u32::try_from(val).map_err(|_| format!("{label}={val} exceeds u32::MAX"))
}

fn build_gemm_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<Stage4GemmPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let kind = match req.composite_name.as_str() {
        COMPOSITE_STAGE4_GEMM => GemmKernelKind::Dense,
        COMPOSITE_GROUPED_GMM => GemmKernelKind::GroupedGmm,
        COMPOSITE_GROUPED_TGMM => GemmKernelKind::GroupedTgmm,
        other => {
            return Ok(Err(format!("unsupported Stage 4 GEMM composite {other:?}")));
        }
    };
    if req.operands.len() < 2 || req.results.is_empty() {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: format!(
                "expected at least 2 operands and 1 result, got ({}, {})",
                req.operands.len(),
                req.results.len()
            ),
        });
    }

    let Some(dtype) = wire_dtype_to_mma_dtype(req.operands[0].dtype) else {
        return Ok(Err(format!(
            "unsupported GEMM operand dtype {:?}",
            req.operands[0].dtype
        )));
    };
    let output_dtype = match attrs.take_str("output_dtype")? {
        Some(s) => match GemmOutputDType::from_str_name(s) {
            Ok(dt) => dt,
            Err(reason) => return Ok(Err(reason)),
        },
        None => match infer_output_dtype(&req.results) {
            Some(dt) => dt,
            None => {
                return Ok(Err(format!(
                    "cannot infer GEMM output_dtype from result[0]={:?} (results={}); specify output_dtype explicitly",
                    req.results[0].dtype,
                    req.results.len()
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
    let scale_mode = match attrs.take_str("scale_mode")? {
        Some(s) => match GemmScaleMode::from_str_name(s) {
            Ok(sm) => sm,
            Err(reason) => return Ok(Err(reason)),
        },
        None => GemmScaleMode::None,
    };
    let gather_mode = match attrs.take_str("gather_mode")? {
        Some(s) => match GemmGatherMode::from_str_name(s) {
            Ok(gm) => gm,
            Err(reason) => return Ok(Err(reason)),
        },
        None => GemmGatherMode::None,
    };
    let accumulate = attrs.take_bool("accumulate", req.has_inplace_accumulator)?;
    if req.has_inplace_accumulator && !accumulate {
        return Err(XlaError::InvalidContract {
            composite: req.composite_name.clone(),
            detail: "has_inplace_accumulator=true requires accumulate=true".into(),
        });
    }
    let tiled_scales = attrs.take_bool("tiled_scales", false)?;
    let persistent = attrs.take_bool("persistent", true)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let uses_clc = attrs.take_bool("uses_clc", false)?;
    let accurate = attrs.take_bool("accurate", false)?;
    let requested_tile_m = attrs.take_u32("requested_tile_m", 0)?;
    let requested_tile_n = attrs.take_u32("requested_tile_n", 0)?;
    let requested_tile_k = attrs.take_u32("requested_tile_k", 0)?;
    let requested_stages = attrs.take_u32("requested_stages", 0)?;
    let out_tensor_scale_bits = if matches!(kind, GemmKernelKind::Dense)
        && matches!(output_dtype, GemmOutputDType::NvFp4)
    {
        Some(attrs.take_req_f32("out_tensor_scale")?.to_bits())
    } else {
        None
    };

    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    if let Err(reason) = validate_out_tensor_scale(kind, output_dtype, out_tensor_scale_bits) {
        return Ok(Err(reason));
    }

    let (m, n, k, groups) = match kind {
        GemmKernelKind::Dense => {
            if req.operands[0].dims.len() != 2 || req.operands[1].dims.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.gemm requires rank-2 operands A [M, K] and B [N, K]".into(),
                });
            }
            let (Ok(m), Ok(n), Ok(k)) = (
                dim_to_u32(req.operands[0].dims[0], "M"),
                dim_to_u32(req.operands[1].dims[0], "N"),
                dim_to_u32(req.operands[0].dims[1], "K"),
            ) else {
                return Ok(Err("rime.gemm dimensions exceed u32 or are zero".into()));
            };
            (m, n, k, 1)
        }
        GemmKernelKind::GroupedGmm => {
            if req.operands.len() < 3
                || req.operands[0].dims.len() != 2
                || req.operands[1].dims.len() != 3
                || req.operands[2].dims.len() != 1
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.grouped_gmm requires A [M_src, K], W [G, N, K], offsets [G+1]"
                        .into(),
                });
            }
            let m_raw = if matches!(gather_mode, GemmGatherMode::GatheredRows) {
                let Some(gather) = req.operands.get(3) else {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "rime.grouped_gmm gather_mode=gathered_rows requires operand 3 gather_indices"
                            .into(),
                    });
                };
                if gather.dims.len() != 1 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "rime.grouped_gmm gather_indices must be rank 1".into(),
                    });
                }
                gather.dims[0]
            } else {
                req.operands[0].dims[0]
            };
            let (Ok(m), Ok(g), Ok(n), Ok(k)) = (
                dim_to_u32(m_raw, "M"),
                dim_to_u32(req.operands[1].dims[0], "G"),
                dim_to_u32(req.operands[1].dims[1], "N"),
                dim_to_u32(req.operands[0].dims[1], "K"),
            ) else {
                return Ok(Err(
                    "rime.grouped_gmm dimensions exceed u32 or are zero".into(),
                ));
            };
            (m, n, k, g)
        }
        GemmKernelKind::GroupedTgmm => {
            if req.operands.len() < 3
                || req.operands[0].dims.len() != 2
                || req.operands[1].dims.len() != 2
                || req.operands[2].dims.len() != 1
                || req.operands[2].dims[0] < 2
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.grouped_tgmm requires dY [M_tok, N], X [M_src, K], offsets [G+1>=2]"
                        .into(),
                });
            }
            let g_raw = req.operands[2].dims[0] - 1;
            let (Ok(m), Ok(n), Ok(k), Ok(g)) = (
                dim_to_u32(req.operands[0].dims[0], "M"),
                dim_to_u32(req.operands[0].dims[1], "N"),
                dim_to_u32(req.operands[1].dims[1], "K"),
                dim_to_u32(g_raw, "G"),
            ) else {
                return Ok(Err(
                    "rime.grouped_tgmm dimensions exceed u32 or are zero".into(),
                ));
            };
            (m, n, k, g)
        }
    };

    Ok(Ok(Stage4GemmPlan {
        target_sm,
        req: GemmPlanRequest {
            kind,
            dtype,
            output_dtype,
            epilogue,
            scale_mode,
            gather_mode,
            m,
            n,
            k,
            groups,
            accumulate,
            tiled_scales,
            persistent,
            uses_pdl,
            uses_clc,
            accurate,
            requested_tile_m,
            requested_tile_n,
            requested_tile_k,
            requested_stages,
        },
        out_tensor_scale_bits,
        max_smem_bytes: req.target.smem_per_block_optin,
        sm_count: req.target.sm_count,
    }))
}

/// Plans one Stage 4 GEMM (`rime.gemm`, `rime.grouped_gmm`, `rime.grouped_tgmm`) composite inside
/// XLA:GPU's HLO pass.
pub fn plan_stage4_gemm_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    if req.composite_version != 1 {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported {} version {}",
            req.composite_name, req.composite_version
        )));
    }
    let Some(target_sm) = req.target.to_target_sm() else {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        )));
    };
    if !driver_ptx_supports_target(
        target_sm,
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
    ) {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }

    let plan = match build_gemm_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let generated = match plan.emit_kernel() {
        Ok(k) => k,
        Err(reason) => {
            return Ok(PlanOutcome::Declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
    };

    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && generated.formal_abi.smem_bytes > smem_limit {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {} SMEM {} B exceeds target smem_per_block_optin {} B",
            plan.composite_name(),
            generated.formal_abi.smem_bytes,
            smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = generated.module.ptx_version;
    if !driver_ptx_supports_version(
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
        ptx_maj,
        ptx_min,
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }

    let output_aliases = if req.has_inplace_accumulator {
        let Some(rule) = generated
            .formal_abi
            .allowed_aliases
            .iter()
            .find(|a| a.ret_index == 0)
        else {
            return Ok(PlanOutcome::Declined(format!(
                "in-place accumulator aliasing unsupported for {} with current launch plan",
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

    let f32_slice: &[u32] = match plan.out_tensor_scale_bits {
        Some(ref bits) => std::slice::from_ref(bits),
        None => &[],
    };
    if let Err(err) = evaluate_formal_abi_launch(
        &generated.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &output_aliases,
        f32_slice,
        false,
        plan.composite_name(),
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {} ABI check declined: {err}",
            plan.composite_name()
        )));
    }

    let operand_layouts: Vec<Vec<u32>> = req
        .operands
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect();
    let result_layouts: Vec<Vec<u32>> = req
        .results
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect();
    let backend_config = plan.encode();

    let mut dw = DigestWriter::new(b"rime.xla.plan.stage4_gemm.v1");
    dw.write_u32(RIME_XLA_ABI_VERSION);
    dw.write_str(plan.composite_name());
    dw.write_bytes(&backend_config);
    for l in &operand_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    for l in &result_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    dw.write_u32(output_aliases.len() as u32);
    for a in &output_aliases {
        dw.write_u32(a.result_index);
        dw.write_u32(a.operand_index);
    }

    Ok(PlanOutcome::Accepted(RegionPlanResponse {
        plan_digest: dw.finalize().0,
        custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
        operand_layouts,
        result_layouts,
        output_aliases,
        backend_config,
    }))
}

/// Compiles a planned Stage 4 GEMM / MoE grouped-GEMM `"__rime$kernel"` custom call after XLA
/// `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_gemm_kernel(
    req: &CompileKernelRequest,
) -> Result<CompileKernelResponse, XlaError> {
    let target_sm = req.target.to_target_sm().ok_or_else(|| {
        XlaError::Verification(format!(
            "unsupported CUDA target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ))
    })?;
    let plan = Stage4GemmPlan::decode(&req.backend_config)?;
    if plan.target_sm != target_sm {
        return Err(XlaError::Verification(format!(
            "Stage 4 {} plan target {} != compile request target {target_sm}",
            plan.composite_name(),
            plan.target_sm
        )));
    }
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_target(
            target_sm,
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
        )
    {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }

    let generated = plan.emit_kernel().map_err(|reason| {
        XlaError::Verification(format!(
            "Stage 4 {} PTX emission failed: {reason}",
            plan.composite_name()
        ))
    })?;
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && generated.formal_abi.smem_bytes > smem_limit {
        return Err(XlaError::Verification(format!(
            "Stage 4 {} SMEM {} B exceeds target smem_per_block_optin {} B",
            plan.composite_name(),
            generated.formal_abi.smem_bytes,
            smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = generated.module.ptx_version;
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_version(
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
            ptx_maj,
            ptx_min,
        )
    {
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }

    let entry_symbol = generated
        .module
        .kernels
        .first()
        .map(|k| k.name.clone())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            XlaError::Verification("Stage 4 GEMM emitter returned empty PTX module".into())
        })?;
    let f32_slice: &[u32] = match plan.out_tensor_scale_bits {
        Some(ref bits) => std::slice::from_ref(bits),
        None => &[],
    };
    let evaluated = evaluate_formal_abi_launch(
        &generated.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &req.output_aliases,
        f32_slice,
        true,
        plan.composite_name(),
    )?;

    let (payload, metrics) =
        assemble_or_wrap_ptx(generated.ptx_text, target_sm, &entry_symbol, req)?;
    let block_dims = generated.formal_abi.required_block;
    let raw_cluster = generated.formal_abi.required_cluster;
    let cluster_dims = if raw_cluster == [1, 1, 1] {
        [0, 0, 0]
    } else {
        raw_cluster
    };
    let shared_memory_bytes = generated.formal_abi.smem_bytes;
    let zeroed_output_indices = Vec::new();
    let use_pdl = plan.req.uses_pdl;
    let kernel_digest = compute_kernel_digest(
        target_sm,
        &entry_symbol,
        &payload,
        evaluated.grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        &evaluated.arg_bindings,
        &evaluated.tma_descriptors,
        &zeroed_output_indices,
        use_pdl,
    );

    Ok(CompileKernelResponse {
        kernel_digest,
        entry_symbol,
        payload,
        grid_dims: evaluated.grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        arg_bindings: evaluated.arg_bindings,
        tma_descriptors: evaluated.tma_descriptors,
        zeroed_output_indices,
        use_pdl,
        metrics,
    })
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test --workspace`;
// skip under Miri so `rime-xla` Miri UB checks focus on the `c_api`/`wire` boundary within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, KernelArgBinding, TensorDesc,
    };

    fn target(
        sm_major: u16,
        sm_minor: u16,
        accel: bool,
        smem: u32,
        sm_count: u32,
        ptx_min: u16,
    ) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: if accel {
                ArchSuffix::Accelerated
            } else {
                ArchSuffix::Base
            },
            sm_count,
            clock_mhz: 1980,
            smem_per_block_optin: smem,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: ptx_min,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64], with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if with_layout {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    fn plan_and_compile(
        composite: &str,
        tgt: DeviceTarget,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        has_inplace_accumulator: bool,
    ) -> (RegionPlanResponse, CompileKernelResponse) {
        let plan_req = RegionPlanRequest {
            composite_name: composite.into(),
            composite_version: 1,
            target: tgt,
            operands: operands.clone(),
            results: results.clone(),
            attrs,
            has_inplace_accumulator,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&plan_req).expect("plan_region") else {
            panic!("{composite} must be accepted on {tgt:?}");
        };
        let comp_operands = operands
            .into_iter()
            .zip(plan.operand_layouts.iter())
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let comp_results = results
            .into_iter()
            .zip(plan.result_layouts.iter())
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let compiled = compile_kernel(&CompileKernelRequest {
            target: tgt,
            backend_config: plan.backend_config.clone(),
            operands: comp_operands,
            results: comp_results,
            output_aliases: plan.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("compile_kernel");
        (plan, compiled)
    }

    #[test]
    fn stage4_dense_gemm_blackwell_hopper_ampere_tma_swiglu_mxfp8_nvfp4_and_accumulate() {
        let b300 = target(10, 3, true, 232_448, 148, 8);
        let h100 = target(9, 0, true, 232_448, 132, 6);
        let a100 = target(8, 0, false, 166_912, 108, 4);

        // 1. B300 BF16 dense persistent GEMM with 2D TMA descriptors for A and B.
        let (b300_plan, b300_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[512, 256], false),
                tensor(Dtype::Bf16, &[512, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[512, 512], false)],
            vec![("uses_pdl".into(), AttrValue::Bool(true))],
            false,
        );
        assert!(b300_plan.output_aliases.is_empty());
        assert!(b300_res.entry_symbol.contains("rime_gemm_s4_bf16"));
        assert_eq!(b300_res.tma_descriptors.len(), 2);
        assert!(b300_res.tma_descriptors.iter().all(|t| t.rank == 2 && !t.is_result));
        assert!(b300_res.use_pdl);
        assert!(matches!(b300_res.payload, CompiledKernelPayload::Ptx(_)));

        // 2. H100 BF16 SwiGLU packed epilogue (`[M, 2N] -> [M, N]`) with 2D TMA.
        let (_, h100_swiglu) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            h100,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[512, 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[256, 256], false)],
            vec![("epilogue".into(), AttrValue::Str("swiglu".into()))],
            false,
        );
        assert!(h100_swiglu.entry_symbol.contains("swiglu"));
        assert_eq!(h100_swiglu.tma_descriptors.len(), 2);

        // 3. A100 BF16 GEMM: compare in-place accumulation (`output_aliases = [ret 0 -> op 2]`)
        //    against out-of-place accumulation (`output_aliases = []`), both with zero TMA.
        let acc_ops = vec![
            tensor(Dtype::Bf16, &[256, 128], false),
            tensor(Dtype::Bf16, &[256, 128], false),
            tensor(Dtype::Bf16, &[256, 256], false),
        ];
        let acc_rets = vec![tensor(Dtype::Bf16, &[256, 256], false)];
        let (a100_in_plan, a100_in_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            a100,
            acc_ops.clone(),
            acc_rets.clone(),
            vec![("accumulate".into(), AttrValue::Bool(true))],
            true,
        );
        assert_eq!(
            a100_in_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }]
        );
        assert!(a100_in_res.tma_descriptors.is_empty());
        assert!(a100_in_res.arg_bindings.contains(&KernelArgBinding::Operand(2)));

        let (a100_out_plan, a100_out_res) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            a100,
            acc_ops,
            acc_rets,
            vec![("accumulate".into(), AttrValue::Bool(true))],
            false,
        );
        assert!(a100_out_plan.output_aliases.is_empty());
        assert!(a100_out_res.arg_bindings.contains(&KernelArgBinding::Operand(2)));

        // 4. Shared Stage 4 parser aliases (`scale_mode="step_scales"`, `output_dtype="float8_e4m3fn"`)
        //    match `rime-py/src/codegen_py.rs` on B300 FP8 GEMM.
        let (_, fp8_step) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F8E4M3Fn, &[256, 256], false),
                tensor(Dtype::F32, &[2, 256], false),
                tensor(Dtype::F32, &[2, 256], false),
            ],
            vec![tensor(Dtype::F8E4M3Fn, &[256, 256], false)],
            vec![
                ("scale_mode".into(), AttrValue::Str("step_scales".into())),
                ("output_dtype".into(), AttrValue::Str("float8_e4m3fn".into())),
            ],
            false,
        );
        assert!(fp8_step.entry_symbol.contains("step128"));
        assert!(fp8_step.entry_symbol.contains("f8e4m3"));

        // 5. B300 post-GEMM NVFP4 quantizing epilogue (2 results + explicit f32 `out_tensor_scale`).
        let (_, nvfp4) = plan_and_compile(
            COMPOSITE_STAGE4_GEMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            vec![
                tensor(Dtype::U8, &[256, 128], false),
                tensor(Dtype::U8, &[256, 16], false),
            ],
            vec![
                ("output_dtype".into(), AttrValue::Str("nvfp4".into())),
                ("out_tensor_scale".into(), AttrValue::F64(1.5)),
            ],
            false,
        );
        assert!(nvfp4.arg_bindings.contains(&KernelArgBinding::Result(1)));
        assert!(
            nvfp4
                .arg_bindings
                .contains(&KernelArgBinding::ScalarF32Bits(1.5f32.to_bits()))
        );

        // 6. Missing or non-positive `out_tensor_scale` on NVFP4 is rejected cleanly.
        let bad_scale = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[256, 256], false),
                tensor(Dtype::Bf16, &[256, 256], false),
            ],
            results: vec![
                tensor(Dtype::U8, &[256, 128], false),
                tensor(Dtype::U8, &[256, 16], false),
            ],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("nvfp4".into())),
                ("out_tensor_scale".into(), AttrValue::F64(0.0)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_scale).unwrap(), PlanOutcome::Declined(_)));
    }

    #[test]
    fn stage4_grouped_gmm_and_tgmm_roundtrip_with_gather_and_multi_split_sub_arg_dim() {
        let b300 = target(10, 3, true, 232_448, 148, 8);

        // 1. `rime.grouped_gmm` with `GatheredRows` + `Bias`.
        let (_, gmm) = plan_and_compile(
            COMPOSITE_GROUPED_GMM,
            b300,
            vec![
                tensor(Dtype::Bf16, &[512, 256], false),    // A [M_src, K]
                tensor(Dtype::Bf16, &[8, 256, 256], false), // W [G, N, K]
                tensor(Dtype::S32, &[9], false),            // offsets [G + 1]
                tensor(Dtype::S32, &[384], false),          // gather_indices [M_out]
                tensor(Dtype::F32, &[8, 256], false),       // bias [G, N]
            ],
            vec![tensor(Dtype::Bf16, &[384, 256], false)],
            vec![
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("epilogue".into(), AttrValue::Str("bias".into())),
            ],
            false,
        );
        assert!(gmm.entry_symbol.contains("rime_gmm_bf16"));
        assert!(gmm.tma_descriptors.is_empty());
        assert!(gmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(8)));
        assert!(gmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(384)));

        // 2. `rime.grouped_tgmm` on B300 with `M_tok=16384, N=128, K=128, G=4` (`GatheredSteps`):
        //    output tiles = 4 * ceil(128/64) * ceil(128/64) = 16 (< 148 SMs), reduction tiles =
        //    ceil(16384/32) = 512 (max_by_k = 256 >= 8, 16 * 8 = 128 <= 2 * 148), so the
        //    independent expected split factor is strictly 8 -> `dW` shape `[32, 128, 128]`.
        let tgmm_ops = vec![
            tensor(Dtype::Bf16, &[16_384, 128], false), // dY [M_tok, N]
            tensor(Dtype::Bf16, &[8_192, 128], false),  // X [M_src, K]
            tensor(Dtype::S32, &[5], false),            // offsets [G + 1] -> G = 4 via SubArgDim
            tensor(Dtype::S32, &[16_384], false),       // gather_indices [M_tok]
        ];
        let (_, tgmm) = plan_and_compile(
            COMPOSITE_GROUPED_TGMM,
            b300,
            tgmm_ops.clone(),
            vec![tensor(Dtype::Bf16, &[32, 128, 128], false)],
            vec![("gather_mode".into(), AttrValue::Str("gathered_steps".into()))],
            false,
        );
        assert!(tgmm.entry_symbol.contains("rime_tgmm_bf16_bf16_sp8_gath"));
        assert!(tgmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(4)));
        assert!(tgmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(16_384)));
        assert!(tgmm.arg_bindings.contains(&KernelArgBinding::ScalarU32(8_192)));

        // Reject undersized unsplit return shape `[4, 128, 128]` and reject in-place aliasing on
        // multi-split `tgmm` (output `[32, 128, 128]` cannot alias `[4, 128, 128]` accumulator).
        let undersized = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_TGMM.into(),
            composite_version: 1,
            target: b300,
            operands: tgmm_ops.clone(),
            results: vec![tensor(Dtype::Bf16, &[4, 128, 128], false)],
            attrs: vec![("gather_mode".into(), AttrValue::Str("gathered_steps".into()))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&undersized).unwrap(), PlanOutcome::Declined(_)));

        let mut alias_ops = tgmm_ops;
        alias_ops.push(tensor(Dtype::Bf16, &[4, 128, 128], false));
        let bad_alias = RegionPlanRequest {
            composite_name: COMPOSITE_GROUPED_TGMM.into(),
            composite_version: 1,
            target: b300,
            operands: alias_ops,
            results: vec![tensor(Dtype::Bf16, &[32, 128, 128], false)],
            attrs: vec![
                ("gather_mode".into(), AttrValue::Str("gathered_steps".into())),
                ("accumulate".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
        };
        assert!(matches!(plan_region(&bad_alias).unwrap(), PlanOutcome::Declined(_)));
    }
}
