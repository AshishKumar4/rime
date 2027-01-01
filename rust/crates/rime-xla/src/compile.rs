//! Finalized-layout kernel emission for XLA's native `"__rime$kernel"` handler.
//!
//! Dispatches canonical Stage 4 family plan payloads (`RXR1`, `RXF4`, `RXG4`, `RXE4`, `RXA4`,
//! `RXR4`) plus finalized XLA `minor_to_major` layouts into either verified PTX or a verified
//! `ET_EXEC` zero-spill CUBIN plus `xla::gpu::CustomKernelThunk` launch metadata.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;
#[cfg(not(miri))]
use std::sync::LazyLock;

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
#[cfg(not(miri))]
use rime_ptx::codegen::cache::Cache;
use rime_ptx::codegen::floor::{Choice, Evidence, Serial, certify_serial};
use rime_ptx::codegen::gemm::GemmKernelKind;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::tma::{BufferContract, KernelParamBinding};
use rime_ptx::ptxas::assemble_ptx;

use crate::stage4_attention::{Stage4AttentionKind, Stage4AttentionPlan};
use crate::stage4_bits::BitsPlan;
use crate::stage4_indexer::IndexerPlan;
use crate::stage4_families::{
    MAGIC_STAGE4_FAMILIES_PLAN, Stage4FamilyPlan, compile_stage4_family_kernel,
};
use crate::stage4_gemm::{MAGIC_STAGE4_GEMM_PLAN, Stage4GemmPlan, compile_stage4_gemm_kernel};
use crate::stage4_gemm_ext::{
    MAGIC_STAGE4_GEMM_EXT_PLAN, Stage4GemmExtKind, Stage4GemmExtPlan,
    compile_stage4_gemm_ext_kernel,
};
use crate::stage4_proj::{
    MAGIC_STAGE4_PROJ_PLAN, Stage4ProjPlan, compile_stage4_proj_kernel,
};
use crate::stage4_recurrence::{Stage4RecurrenceKind, Stage4RecurrencePlan};
use crate::stage4_rows::{MAGIC_STAGE4_ROWS_PLAN, Stage4RowsPlan, compile_rows_kernel};
use crate::stage4_walk::WalkPlan;
use crate::wire::{
    CompileKernelRequest, CompileKernelResponse, CompiledKernelPayload, KernelArgBinding,
    KernelLaunchSpec, KernelMetrics, ScratchBufferSpec, ScratchZeroRegion,
};
use crate::XlaError;

/// Composite buffer bound to one launch argument or result slot in [`EmittedKernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaunchSlot {
    /// Composite input operand at `index`.
    Operand(u32),
    /// Composite output result at `index` (when bound as an input of a later launch, must have
    /// been written by an earlier launch in the sequence; legal for `TmaInput` on XLA ABI v6).
    Result(u32),
    /// Composite whole-buffer scratch at `index` (`byte_offset == 0`; legal for `DeviceArg` /
    /// `DeviceRet` everywhere and for `TmaInput` / `TmaOutput` in standalone `rime-pjrt`).
    Scratch(u32),
}

impl LaunchSlot {
    pub const fn as_operand(self) -> Option<u32> {
        match self {
            Self::Operand(i) => Some(i),
            Self::Result(_) | Self::Scratch(_) => None,
        }
    }

    pub const fn as_result(self) -> Option<u32> {
        match self {
            Self::Result(i) => Some(i),
            Self::Operand(_) | Self::Scratch(_) => None,
        }
    }

    pub const fn as_scratch(self) -> Option<u32> {
        match self {
            Self::Scratch(i) => Some(i),
            Self::Operand(_) | Self::Result(_) => None,
        }
    }
}

/// A composite compiled for finalized tensors (one or more ordered kernel launches).
#[derive(Debug, Clone)]
pub struct CompiledKernel {
    /// Its code and how XLA launches it on those tensors.
    pub response: CompileKernelResponse,
    /// What a runtime of Rime's own launches (one entry per launch in `response.launches`).
    pub emitted: Vec<EmittedKernel>,
    /// True when at least one launch binds a TMA descriptor to a `LaunchSlot::Scratch` buffer
    /// (valid for standalone `rime-pjrt` / `rime-runtime`, rejected by XLA ABI v6 `compile_kernel`).
    pub(crate) has_scratch_tma: bool,
}

/// A kernel with the ABI its launches follow, on any tensors that ABI accepts: one launch of a composite.
#[derive(Debug, Clone)]
pub struct EmittedKernel {
    pub kernel: GeneratedKernel,
    /// The tensors it was compiled for, as the ABI sees them.
    pub args: Vec<BufferContract>,
    pub rets: Vec<BufferContract>,
    /// The typed free scalar parameters (`ScalarU32`/`ScalarU64`/`ScalarF32Bits`/`ScalarF64Bits`)
    /// that the ABI leaves to the caller, in its order.
    pub scalars: Vec<KernelParamBinding>,
    /// The composite slot (`Operand`/`Result`/`Scratch`) bound to each argument and result.
    pub operands: Vec<LaunchSlot>,
    pub results: Vec<LaunchSlot>,
    /// The composite's scratch buffer that each of its scratch parameters is in, and the byte that it starts at.
    pub scratch: Vec<(u32, u64)>,
    /// What of the scratch buffers holds zeros when it starts.
    pub zeroed_scratch: Vec<ScratchZeroRegion>,
}

/// Compiles a planned `"__rime$kernel"` call after XLA `LayoutAssignment`.
pub fn compile_kernel(req: &CompileKernelRequest) -> Result<CompileKernelResponse, XlaError> {
    let compiled = compile_kernel_cached(req)?;
    if compiled.has_scratch_tma {
        return Err(XlaError::Verification(
            "compiled plan binds TMA descriptors to scratch buffers, which XLA ABI v6 does not support (use standalone runtime or quantized_cotangent=true)".into(),
        ));
    }
    Ok(compiled.response.clone())
}

/// Certifies the chosen multi-launch compiled pipeline among semantically equivalent
/// alternatives (for example, direct vs split-K sums+finish, or unfused `[norm, gemm]`
/// vs fused `[split_norm, hooked_gemm]`), lowering each emitted launch to its `nvgpu-lean`
/// hardware floor (`Evidence::of`) and verifying `Rime.Flight.checked_rewrite_pipeline_gap`
/// via [`certify_serial`].
///
/// The caller is responsible for establishing semantic equivalence across all supplied
/// pipelines (`hequiv` in `Rime.Flight.checked_rewrite_pipeline_gap`); this function certifies
/// that the selected pipeline's quoted price is minimal among the candidates and bounded below
/// by the emitted hardware floors.
pub fn certify_compiled_pipelines(
    pipelines: &[(&[&CompiledKernel], f64)],
    selected: usize,
) -> Result<Choice, XlaError> {
    if pipelines.is_empty() {
        return Err(XlaError::Verification(
            "certify_compiled_pipelines requires at least one pipeline".into(),
        ));
    }
    let mut all_evidences: Vec<(Vec<Evidence>, f64)> = Vec::with_capacity(pipelines.len());
    for &(compiled_seq, quoted_seconds) in pipelines {
        if !quoted_seconds.is_finite() || quoted_seconds < 0.0 {
            return Err(XlaError::Verification(format!(
                "invalid quoted_seconds {quoted_seconds}"
            )));
        }
        let mut seq_ev = Vec::new();
        for compiled in compiled_seq {
            for emitted in &compiled.emitted {
                let ev = Evidence::of(&emitted.kernel, &emitted.args, &emitted.rets, &emitted.scalars)
                    .map_err(|why| {
                        XlaError::Verification(format!("emitted floor evidence failed: {why}"))
                    })?;
                seq_ev.push(ev);
            }
        }
        if seq_ev.is_empty() {
            return Err(XlaError::Verification(
                "each certified pipeline must contain at least one launch".into(),
            ));
        }
        all_evidences.push((seq_ev, quoted_seconds));
    }
    let sku_name = all_evidences[0].0[0].bound.gpu.as_str();
    let sku = rime_facts::bounds::SkuBounds::for_sku(sku_name)
        .map_err(|e| XlaError::Verification(format!("SKU bounds for {sku_name}: {e:?}")))?;
    let refs: Vec<(Vec<&Evidence>, u128)> = all_evidences
        .iter()
        .map(|(evs, secs)| {
            let quoted_cycles = (secs * (sku.clock_mhz as f64) * 1e6).ceil() as u128;
            (evs.iter().collect(), quoted_cycles)
        })
        .collect();
    let serials: Vec<Serial<'_>> = refs
        .iter()
        .map(|(launches, quoted)| Serial { launches: launches.as_slice(), quoted: *quoted })
        .collect();
    certify_serial(&serials, selected)
        .map_err(|why| XlaError::Verification(format!("pipeline optimality certification failed: {why}")))
}

/// The selected family plan and its temporary buffers. A single source
/// composite can use distinct plan families on different targets.
pub fn plan_config(config: &[u8]) -> Result<(&[u8], Vec<ScratchBufferSpec>), XlaError> {
    Ok(match crate::stage4_bridge::decode_scratch_envelope(config)? {
        Some(plan) => (plan.inner_config, plan.scratch_buffers),
        None => (config, Vec::new()),
    })
}

/// Typed family, effective issue arithmetic, and named fused parts decoded from a planned
/// `"__rime$kernel"` `backend_config` wire payload (Rows 20615 & 21180 attribution).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDescription {
    /// One of `"gemm"`, `"attention"`, `"recurrence"`, `"rows"`, `"reduce"`.
    pub family: &'static str,
    /// Effective issue arithmetic for GEMM-family kernels: `"bf16"`, `"fp16"`, `"tf32"`, `"fp8"`,
    /// `"nvfp4"`, or `"f32"` (for vector Split-K GEMV); `None` for non-GEMM families.
    pub arithmetic: Option<&'static str>,
    /// Whether a GEMM's launch computes more than its product (`!parts.is_empty()`): a
    /// program whose launch was fused with what reads it and lost that shows here. `None` for non-GEMM families.
    pub fused: Option<bool>,
    /// Named non-product capabilities fused into this GEMM launch (empty for plain products and non-GEMM families).
    pub parts: Vec<&'static str>,
}

const fn mma_dtype_arithmetic(dtype: MmaDType) -> &'static str {
    match dtype {
        MmaDType::Bf16 => "bf16",
        MmaDType::F16 => "fp16",
        MmaDType::Tf32 => "tf32",
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => "fp8",
        MmaDType::NvFp4 => "nvfp4",
        MmaDType::MxFp4 => "mxfp4",
    }
}

fn describe_gemm_plan(plan: &Stage4GemmPlan) -> Option<PlanDescription> {
    match plan.req.kind {
        GemmKernelKind::SplitKGemvMerge | GemmKernelKind::LinearCeMerge => Some(PlanDescription {
            family: "reduce",
            arithmetic: None,
            fused: None,
            parts: Vec::new(),
        }),
        GemmKernelKind::SplitKGemv => {
            // Reuse the hooked planner (`plan_kernel`) so invalid/unadmitted plans propagate `None`
            // and `tile_m > 1` matches `emit_splitk_gemv_ptx_hooked`'s exact tensor-vs-vector split.
            let launch = plan.plan_kernel().ok()?.launch_plan?;
            let arithmetic = if launch.tile_m > 1 {
                mma_dtype_arithmetic(plan.req.dtype)
            } else {
                "f32"
            };
            let parts = plan.fused_parts();
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some(arithmetic),
                fused: Some(!parts.is_empty()),
                parts,
            })
        }
        GemmKernelKind::Dense
        | GemmKernelKind::GroupedGmm
        | GemmKernelKind::GroupedTgmm
        | GemmKernelKind::LinearCe => {
            let parts = plan.fused_parts();
            Some(PlanDescription {
                family: "gemm",
                // `WeightOnlyMxFp8` and `WeightOnlyNvFp4` carry their decompressed MMA issue type
                // (`Bf16`/`F16`) in `plan.req.dtype`, so `mma_dtype_arithmetic` reports the effective
                // tensor-core issue precision directly.
                arithmetic: Some(mma_dtype_arithmetic(plan.req.dtype)),
                fused: Some(!parts.is_empty()),
                parts,
            })
        }
    }
}

/// Decodes a binary `RegionPlanResponse::backend_config` (with or without an `RXSE` scratch
/// envelope) into its typed family and effective issue arithmetic. Returns `None` for any unknown
/// magic or malformed payload.
pub fn describe_plan_bytes(backend_config: &[u8]) -> Option<PlanDescription> {
    let (inner, _) = plan_config(backend_config).ok()?;
    if inner.starts_with(MAGIC_STAGE4_GEMM_PLAN) {
        let plan = Stage4GemmPlan::decode(inner).ok()?;
        describe_gemm_plan(&plan)
    } else if inner.starts_with(MAGIC_STAGE4_GEMM_EXT_PLAN) {
        let plan = Stage4GemmExtPlan::decode(inner).ok()?;
        let dtype = match plan.kind {
            Stage4GemmExtKind::Syrk { dtype, .. }
            | Stage4GemmExtKind::ChainedGemm { dtype, .. }
            | Stage4GemmExtKind::BatchedGemm { dtype, .. } => dtype,
        };
        let parts = plan.kind.fused_parts();
        Some(PlanDescription {
            family: "gemm",
            arithmetic: Some(mma_dtype_arithmetic(dtype)),
            fused: Some(!parts.is_empty()),
            parts,
        })
    } else if inner.starts_with(MAGIC_STAGE4_PROJ_PLAN) {
        let plan = Stage4ProjPlan::decode(inner).ok()?;
        Some(PlanDescription {
            family: "gemm",
            arithmetic: Some(plan.recipe.arithmetic()),
            fused: Some(true),
            parts: vec!["proj_recipe"],
        })
    } else if inner.starts_with(MAGIC_STAGE4_ROWS_PLAN) {
        Stage4RowsPlan::decode(inner).ok()?;
        Some(PlanDescription {
            family: "rows",
            arithmetic: None,
            fused: None,
            parts: Vec::new(),
        })
    } else if inner.starts_with(MAGIC_STAGE4_FAMILIES_PLAN) {
        match Stage4FamilyPlan::decode(inner).ok()? {
            Stage4FamilyPlan::Reduction { .. } => Some(PlanDescription {
                family: "rows",
                arithmetic: None,
                fused: None,
                parts: Vec::new(),
            }),
            Stage4FamilyPlan::Attention { dtype, surface, .. } => Some(PlanDescription {
                family: "attention",
                arithmetic: Some(if surface.uses_tensor_core() {
                    mma_dtype_arithmetic(dtype)
                } else {
                    "f32"
                }),
                fused: None,
                parts: Vec::new(),
            }),
        }
    } else if inner.starts_with(crate::stage4_attention::MAGIC_STAGE4_ATTENTION_PLAN) {
        let plan = Stage4AttentionPlan::decode(inner).ok()?;
        match plan.kind {
            Stage4AttentionKind::DecodeMerge => Some(PlanDescription {
                family: "reduce",
                arithmetic: None,
                fused: None,
                parts: Vec::new(),
            }),
            Stage4AttentionKind::DecodeSplitKv | Stage4AttentionKind::DecodeDirect => {
                Some(PlanDescription {
                    family: "attention",
                    arithmetic: Some("f32"),
                    fused: None,
                    parts: Vec::new(),
                })
            }
        }
    } else if inner.starts_with(crate::stage4_bits::MAGIC_STAGE4_BITS_PLAN) {
        BitsPlan::decode(inner).ok()?;
        Some(PlanDescription {
            family: "attention",
            arithmetic: None,
            fused: None,
            parts: Vec::new(),
        })
    } else if inner.starts_with(crate::stage4_indexer::MAGIC_STAGE4_INDEXER_PLAN) {
        let plan = IndexerPlan::decode(inner).ok()?;
        Some(PlanDescription {
            family: "attention",
            arithmetic: Some(mma_dtype_arithmetic(plan.spec.dtype)),
            fused: None,
            parts: Vec::new(),
        })
    } else if inner.starts_with(crate::stage4_recurrence::MAGIC_STAGE4_RECURRENCE_PLAN) {
        let plan = Stage4RecurrencePlan::decode(inner).ok()?;
        let arithmetic = match plan.kind {
            Stage4RecurrenceKind::ChunkBwdDqDh
            | Stage4RecurrenceKind::ChunkBwdWyKey
            | Stage4RecurrenceKind::ChunkFwdWu
            | Stage4RecurrenceKind::ChunkFwdH
            | Stage4RecurrenceKind::ChunkFwdO
            | Stage4RecurrenceKind::ChunkWuBwd => mma_dtype_arithmetic(plan.io_dtype.to_mma_dtype()),
            Stage4RecurrenceKind::RecurrentStep
            | Stage4RecurrenceKind::RecurrentBackward
            | Stage4RecurrenceKind::DepthwiseConv1dFwd
            | Stage4RecurrenceKind::DepthwiseConv1dBwd
            | Stage4RecurrenceKind::RecurrentStepPool
            | Stage4RecurrenceKind::RecurrentStepStaged => "f32",
        };
        Some(PlanDescription {
            family: "recurrence",
            arithmetic: Some(arithmetic),
            fused: None,
            parts: Vec::new(),
        })
    } else if inner.starts_with(crate::stage4_walk::MAGIC_STAGE4_WALK_PLAN) {
        WalkPlan::decode(inner).ok()?;
        Some(PlanDescription {
            family: "recurrence",
            arithmetic: Some("f32"),
            fused: None,
            parts: Vec::new(),
        })
    } else if inner.starts_with(crate::stage4_tiled_fused::MAGIC_STAGE4_TILED_FUSED_PLAN) {
        let plan = crate::stage4_tiled_fused::Stage4TiledFusedPlan::decode(inner).ok()?;
        let family = if plan
            .dag
            .stages
            .iter()
            .any(|s| matches!(s.kind, rime_schedule::fused_dag::FusedStageKind::Attention { .. }))
        {
            "attention"
        } else if plan
            .dag
            .stages
            .iter()
            .any(|s| matches!(s.kind, rime_schedule::fused_dag::FusedStageKind::Recurrence { .. }))
        {
            "recurrence"
        } else {
            "gemm"
        };
        // Derive arithmetic from the primary matmul/product stage operand dtype rather than
        // blindly reading `dag.inputs[0]` (which can be a norm or attention input), and label
        // F32 as `"f32"` because `cute/schedule.rs` lowers F32 products via scalar `fma.rn.f32`.
        let primary_dtype = plan
            .dag
            .stages
            .iter()
            .find_map(|s| match s.kind {
                rime_schedule::fused_dag::FusedStageKind::Gemm { .. } => {
                    s.operands.first().and_then(|r| match *r {
                        rime_schedule::fused_dag::FusedValueRef::ExternalInput(i) => {
                            plan.dag.inputs.get(i as usize).map(|sl| sl.dtype)
                        }
                        rime_schedule::fused_dag::FusedValueRef::StageOutput { stage, output } => plan
                            .dag
                            .stages
                            .get(stage as usize)
                            .and_then(|ps| ps.result_dtypes.get(output as usize).copied()),
                    })
                }
                _ => None,
            })
            .or_else(|| plan.dag.inputs.first().map(|s| s.dtype));
        let arithmetic = match primary_dtype {
            Some(rime_schedule::ir::ScalarDType::Bf16) => "bf16",
            Some(rime_schedule::ir::ScalarDType::F16) => "fp16",
            Some(rime_schedule::ir::ScalarDType::F8E4M3 | rime_schedule::ir::ScalarDType::F8E5M2) => "fp8",
            Some(rime_schedule::ir::ScalarDType::F4E2M1) => "nvfp4",
            _ => "f32",
        };
        Some(PlanDescription {
            family,
            arithmetic: Some(arithmetic),
            fused: Some(true),
            parts: vec!["tiled_fused"],
        })
    } else {
        None
    }
}

pub fn encode_base64_standard(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn decode_base64_standard(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = (idx + 1) * 4 == bytes.len();
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        match (chunk[2], chunk[3]) {
            (b'=', b'=') if is_last => {
                if (b & 0x0f) != 0 {
                    return None;
                }
                out.push((a << 2) | (b >> 4));
            }
            (c_byte, b'=') if is_last => {
                let c = val(c_byte)?;
                if (c & 0x03) != 0 {
                    return None;
                }
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            }
            (c_byte, d_byte) => {
                let c = val(c_byte)?;
                let d = val(d_byte)?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

/// Decodes a base64-encoded `"__rime$kernel"` `plan_b64` payload into its typed family and
/// effective issue arithmetic. Returns `None` for any unknown or malformed input.
pub fn describe_plan_b64(plan_b64: &str) -> Option<PlanDescription> {
    let raw = decode_base64_standard(plan_b64.trim())?;
    describe_plan_bytes(&raw)
}

/// Scans one quoted MLIR string literal starting at `bytes[*i] == b'"'`, returning the inner
/// slice and advancing `*i` past the closing quote.
fn scan_quoted_mlir_str<'a>(s: &'a str, i: &mut usize) -> Option<&'a str> {
    let bytes = s.as_bytes();
    if *i >= bytes.len() || bytes[*i] != b'"' {
        return None;
    }
    *i += 1;
    let start = *i;
    let mut escaped = false;
    while *i < bytes.len() {
        if escaped {
            escaped = false;
        } else if bytes[*i] == b'\\' {
            escaped = true;
        } else if bytes[*i] == b'"' {
            let inner = &s[start..*i];
            *i += 1;
            return Some(inner);
        }
        *i += 1;
    }
    None
}

/// Advances `*i` across one balanced non-empty MLIR attribute value up to the next top-level `,` or
/// end of dictionary body, enforcing balanced `{}`, `[]`, `()`, `<>` and closed quoted strings.
fn skip_balanced_mlir_value(s: &str, i: &mut usize) -> Option<()> {
    let bytes = s.as_bytes();
    let start = *i;
    let mut stack: Vec<u8> = Vec::new();
    while *i < bytes.len() {
        match bytes[*i] {
            b'"' => {
                scan_quoted_mlir_str(s, i)?;
                continue;
            }
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'(' => stack.push(b')'),
            b'<' => stack.push(b'>'),
            b'}' | b']' | b')' | b'>' => {
                if stack.pop() != Some(bytes[*i]) {
                    return None;
                }
            }
            b',' if stack.is_empty() => break,
            _ => {}
        }
        *i += 1;
    }
    if !stack.is_empty() || s[start..*i].trim().is_empty() {
        return None;
    }
    Some(())
}

/// Extracts and decodes the top-level `plan_b64` field from an XLA
/// `custom_call_backend_config.attributes` MLIR dictionary string (e.g. `"{plan_b64 = \"...\"}"`).
/// Validates the entire top-level dictionary (balanced delimiters, no duplicate keys, no malformed
/// entries) and ignores nested dictionaries, returning `None` when absent, unknown, or malformed.
pub fn describe_custom_call_attributes(attrs: &str) -> Option<PlanDescription> {
    let inner = attrs.trim().strip_prefix('{')?.strip_suffix('}')?;
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let mut seen_keys = std::collections::BTreeSet::new();
    let mut plan_b64_val: Option<&str> = None;

    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    skip_ws(&mut i);
    if i >= bytes.len() {
        return None;
    }
    loop {
        let key = if bytes[i] == b'"' {
            scan_quoted_mlir_str(inner, &mut i)?
        } else {
            let key_start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || bytes[i] == b'.'
                    || bytes[i] == b'$'
                    || bytes[i] == b'-')
            {
                i += 1;
            }
            if i == key_start {
                return None;
            }
            &inner[key_start..i]
        };
        if !seen_keys.insert(key) {
            return None;
        }
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b'=' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);
        if i >= bytes.len() {
            return None;
        }
        if key == "plan_b64" {
            if bytes[i] != b'"' {
                return None;
            }
            let val = scan_quoted_mlir_str(inner, &mut i)?;
            plan_b64_val = Some(val);
        } else {
            skip_balanced_mlir_value(inner, &mut i)?;
        }
        skip_ws(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b',' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);
        if i >= bytes.len() {
            return None;
        }
    }
    describe_plan_b64(plan_b64_val?)
}

#[cfg(not(miri))]
static COMPILE_CACHE: LazyLock<Cache<[u8; 32], Arc<CompiledKernel>, ()>> =
    LazyLock::new(|| Cache::with_capacity(1024));

fn compile_kernel_cached(req: &CompileKernelRequest) -> Result<Arc<CompiledKernel>, XlaError> {
    #[cfg(not(miri))]
    {
        let digest = rime_canon::framing::blake3_domain(b"rime.xla.compile_req.v1", &req.encode()?);
        COMPILE_CACHE.get_or_try_build(digest, || {
            compile_kernel_with_abi_uncached(req).map(Arc::new)
        })
    }
    #[cfg(miri)]
    compile_kernel_with_abi_uncached(req).map(Arc::new)
}

/// Compiles as [`compile_kernel`] does, for whoever launches the kernel by its own ABI.
pub fn compile_kernel_with_abi(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    compile_kernel_cached(req).map(Arc::unwrap_or_clone)
}

fn compile_kernel_with_abi_uncached(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let (inner, expected_scratch) = plan_config(&req.backend_config)?;
    let compiled = if inner.starts_with(MAGIC_STAGE4_ROWS_PLAN) {
        compile_rows_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_FAMILIES_PLAN) {
        compile_stage4_family_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_GEMM_PLAN) {
        compile_stage4_gemm_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_GEMM_EXT_PLAN) {
        compile_stage4_gemm_ext_kernel(req)?
    } else if inner.starts_with(MAGIC_STAGE4_PROJ_PLAN) {
        compile_stage4_proj_kernel(req)?
    } else if inner.starts_with(crate::stage4_attention::MAGIC_STAGE4_ATTENTION_PLAN) {
        crate::stage4_attention::compile_stage4_attention_kernel(req)?
    } else if inner.starts_with(crate::stage4_recurrence::MAGIC_STAGE4_RECURRENCE_PLAN) {
        crate::stage4_recurrence::compile_stage4_recurrence_kernel(req)?
    } else if inner.starts_with(crate::stage4_walk::MAGIC_STAGE4_WALK_PLAN) {
        crate::stage4_walk::compile_stage4_walk_kernel(req)?
    } else if inner.starts_with(crate::stage4_bits::MAGIC_STAGE4_BITS_PLAN) {
        crate::stage4_bits::compile_stage4_bits_kernel(req)?
    } else if inner.starts_with(crate::stage4_indexer::MAGIC_STAGE4_INDEXER_PLAN) {
        crate::stage4_indexer::compile_stage4_indexer_kernel(req)?
    } else if inner.starts_with(crate::stage4_tiled_fused::MAGIC_STAGE4_TILED_FUSED_PLAN) {
        crate::stage4_tiled_fused::compile_stage4_tiled_fused_kernel(req)?
    } else {
        return Err(XlaError::Wire(
            "unknown Rime backend_config plan magic header".into(),
        ));
    };
    if compiled.response.scratch_buffers != expected_scratch {
        return Err(XlaError::Verification(format!(
            "compiled scratch_buffers {:?} != planned {:?}",
            compiled.response.scratch_buffers, expected_scratch
        )));
    }
    Ok(compiled)
}

pub(crate) fn assemble_or_wrap_ptx(
    ptx: String,
    target_sm: TargetSm,
    entry_symbol: &str,
    req: &CompileKernelRequest,
) -> Result<(CompiledKernelPayload, Option<KernelMetrics>), XlaError> {
    match (&req.ptxas_path, &req.scratch_dir) {
        (None, _) => Ok((CompiledKernelPayload::Ptx(ptx), None)),
        (Some(_), None) => Err(XlaError::Verification(
            "ptxas_path requires an explicit scratch_dir".into(),
        )),
        (Some(ptxas_path), Some(scratch_dir)) => {
            let assembled = assemble_ptx(
                &ptx,
                target_sm,
                Path::new(ptxas_path),
                Path::new(scratch_dir),
                &[],
            )?;
            if !assembled.info.is_executable() {
                return Err(XlaError::Verification(format!(
                    "assembled CUBIN for {entry_symbol} is not ET_EXEC (e_type={})",
                    assembled.info.elf_type
                )));
            }
            let Some(kinfo) = assembled
                .info
                .kernels
                .iter()
                .find(|k| k.name == entry_symbol)
            else {
                return Err(XlaError::Verification(format!(
                    "assembled CUBIN missing entry symbol {entry_symbol}"
                )));
            };
            if !kinfo.is_kernel_entry || !kinfo.has_text {
                return Err(XlaError::Verification(format!(
                    "symbol {entry_symbol} is not a launchable STO_CUDA_ENTRY kernel with text"
                )));
            }
            if kinfo.frame_bytes != 0 || kinfo.min_stack_bytes != 0 {
                return Err(XlaError::Verification(format!(
                    "kernel {entry_symbol} spilled frame_bytes={} min_stack_bytes={}",
                    kinfo.frame_bytes, kinfo.min_stack_bytes
                )));
            }
            if let Some(note) = assembled.notes.iter().find(|n| n.code == "C7507") {
                return Err(XlaError::Verification(format!(
                    "kernel {entry_symbol} triggered ptxas C7507 IGNORED_RAISE: {}",
                    note.message
                )));
            }
            Ok((
                CompiledKernelPayload::Cubin(assembled.cubin),
                Some(KernelMetrics {
                    registers: kinfo.registers,
                    frame_bytes: kinfo.frame_bytes,
                }),
            ))
        }
    }
}

pub(crate) fn compute_kernel_digest(
    target_sm: TargetSm,
    scratch_buffers: &[ScratchBufferSpec],
    launches: &[KernelLaunchSpec],
) -> [u8; 32] {
    let mut dw = DigestWriter::new(b"rime.xla.kernel.v4");
    dw.write_u16(target_sm.as_u16());
    dw.write_u32(scratch_buffers.len() as u32);
    for s in scratch_buffers {
        dw.write_u64(s.size_bytes);
        dw.write_u32(s.align_bytes);
    }
    dw.write_u32(launches.len() as u32);
    for launch in launches {
        dw.write_str(&launch.entry_symbol);
        match &launch.payload {
            CompiledKernelPayload::Ptx(ptx) => {
                dw.write_u8(0);
                dw.write_bytes(ptx.as_bytes());
            }
            CompiledKernelPayload::Cubin(cubin) => {
                dw.write_u8(1);
                dw.write_bytes(cubin);
            }
        }
        for d in launch.grid_dims {
            dw.write_u32(d);
        }
        for d in launch.block_dims {
            dw.write_u32(d);
        }
        for d in launch.cluster_dims {
            dw.write_u32(d);
        }
        dw.write_u32(launch.shared_memory_bytes);
        dw.write_u32(launch.arg_bindings.len() as u32);
        for b in &launch.arg_bindings {
            match *b {
                KernelArgBinding::Operand(i) => {
                    dw.write_u8(0);
                    dw.write_u32(i);
                }
                KernelArgBinding::Result(i) => {
                    dw.write_u8(1);
                    dw.write_u32(i);
                }
                KernelArgBinding::ScalarU32(v) => {
                    dw.write_u8(2);
                    dw.write_u32(v);
                }
                KernelArgBinding::ScalarU64(v) => {
                    dw.write_u8(3);
                    dw.write_u64(v);
                }
                KernelArgBinding::ScalarF32Bits(v) => {
                    dw.write_u8(4);
                    dw.write_u32(v);
                }
                KernelArgBinding::ScalarF64Bits(v) => {
                    dw.write_u8(5);
                    dw.write_u64(v);
                }
                KernelArgBinding::Scratch { index, byte_offset } => {
                    dw.write_u8(6);
                    dw.write_u32(index);
                    dw.write_u64(byte_offset);
                }
            }
        }
        dw.write_u32(launch.tma_descriptors.len() as u32);
        for tma in &launch.tma_descriptors {
            let rank = usize::from(tma.rank).min(5);
            dw.write_u8(u8::from(tma.is_result));
            dw.write_u32(tma.buffer_index);
            dw.write_u8(tma.rank);
            dw.write_u8(tma.element_byte_width);
            dw.write_u8(tma.data_type);
            for &d in &tma.global_dims[..rank] {
                dw.write_u64(d);
            }
            for &s in &tma.global_strides[..rank.saturating_sub(1)] {
                dw.write_u64(s);
            }
            for &b in &tma.box_dims[..rank] {
                dw.write_u32(b);
            }
            for &es in &tma.element_strides[..rank] {
                dw.write_u32(es);
            }
            dw.write_u8(tma.interleave);
            dw.write_u8(tma.swizzle);
            dw.write_u8(tma.l2_promotion);
            dw.write_u8(tma.float_oob_fill);
        }
        dw.write_u32(launch.zeroed_output_indices.len() as u32);
        for &idx in &launch.zeroed_output_indices {
            dw.write_u32(idx);
        }
        dw.write_u32(launch.zeroed_scratch_regions.len() as u32);
        for zr in &launch.zeroed_scratch_regions {
            dw.write_u32(zr.scratch_index);
            dw.write_u64(zr.offset_bytes);
            dw.write_u64(zr.size_bytes);
        }
        dw.write_bool(launch.use_pdl);
    }
    dw.finalize().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{PlanOutcome, plan_region};
    use crate::stage4_rows::COMPOSITE_SWIGLU;
    use rime_ptx::codegen::gemm::{GemmEpilogue, GemmOutputDType};
    use crate::wire::{
        ArchSuffix, AttrValue, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc,
    };

    fn sm_target(sm_major: u16, sm_minor: u16, ptx_maj: u16, ptx_min: u16) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 132,
            clock_mhz: 1830,
            smem_per_block_optin: 232_448,
            l2_bytes: 52_428_800,
            driver_ptx_major: ptx_maj,
            driver_ptx_minor: ptx_min,
        }
    }

    fn bf16_desc(dims: Vec<u64>, minor_to_major: Vec<u32>) -> TensorDesc {
        TensorDesc {
            dtype: Dtype::Bf16,
            dims,
            minor_to_major,
        }
    }

    #[test]
    fn rejects_unknown_plan_header_and_no_scratch_ptxas() {
        let bad = CompileKernelRequest {
            backend_config: b"NOPE1234".to_vec(),
            target: sm_target(10, 3, 8, 8),
            operands: vec![bf16_desc(vec![64, 256], vec![1, 0])],
            results: vec![bf16_desc(vec![64, 128], vec![1, 0])],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad), Err(XlaError::Wire(_))));

        let target = sm_target(10, 3, 8, 8);
        let plan_req = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target,
            operands: vec![bf16_desc(vec![64, 256], vec![1, 0])],
            results: vec![bf16_desc(vec![64, 128], vec![1, 0])],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&plan_req).unwrap() else {
            panic!("expected accepted Stage 4 SwiGLU plan");
        };
        let creq = CompileKernelRequest {
            backend_config: plan.backend_config,
            target,
            operands: plan_req.operands,
            results: plan_req.results,
            output_aliases: Vec::new(),
            ptxas_path: Some("/usr/local/cuda/bin/ptxas".into()),
            scratch_dir: None,
        };
        assert!(matches!(
            compile_kernel(&creq),
            Err(XlaError::Verification(_))
        ));
    }

    fn b64_encode(bytes: &[u8]) -> String {
        encode_base64_standard(bytes)
    }

    #[test]
    fn describes_native_plans_and_rejects_malformed_payloads() {
        let b300 = sm_target(10, 3, 8, 8);
        let plan_for = |req: RegionPlanRequest| -> Vec<u8> {
            match crate::plan::plan_region_standalone(&req).unwrap() {
                PlanOutcome::Accepted(plan) => plan.backend_config,
                PlanOutcome::Declined(why) | PlanOutcome::Reference(why) => {
                    panic!("expected accepted plan for {}, declined: {why}", req.composite_name)
                }
            }
        };

        // 1. BF16 GEMM -> family "gemm", arithmetic "bf16" (via both plan_b64 and attributes dict), its launch the
        //    product alone; the same product with an element program after it is fused.
        let product = |attrs: Vec<(&str, &str)>| RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                bf16_desc(vec![256, 256], vec![1, 0]),
                bf16_desc(vec![256, 256], vec![1, 0]),
            ],
            results: vec![bf16_desc(vec![256, 256], vec![1, 0])],
            attrs: attrs.into_iter().map(|(name, value)| (name.into(), AttrValue::Str(value.into()))).collect(),
            has_inplace_accumulator: false,
        };
        let b64 = b64_encode(&plan_for(product(vec![("output_dtype", "bf16")])));
        let expected = Some(PlanDescription {
            family: "gemm",
            arithmetic: Some("bf16"),
            fused: Some(false),
            parts: Vec::new(),
        });
        let hook = "h1 l1;lane 0;round bf16 0;neg 1;o 2 bf16";
        assert_eq!(
            describe_plan_bytes(&plan_for(product(vec![("output_dtype", "bf16"), ("hook", hook)]))),
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some("bf16"),
                fused: Some(true),
                parts: vec!["hook_epilogue"],
            })
        );
        assert_eq!(describe_plan_b64(&b64), expected);
        assert_eq!(
            describe_custom_call_attributes(&format!("{{other = 1, plan_b64 = \"{b64}\"}}")),
            expected
        );

        // 1b. A sum onto an accumulator, a result in blocks, and grouped table reads (`gather_rows`,
        //     `scatter`, `first`) are named in `parts` alongside `fused`.
        let fused = |bytes: &[u8]| describe_plan_bytes(bytes).and_then(|described| described.fused);
        let u8_desc = |dims: Vec<u64>| TensorDesc { dtype: Dtype::U8, dims, minor_to_major: vec![1, 0] };
        let mut quantized = product(vec![("output_dtype", "nvfp4")]);
        quantized.results = vec![u8_desc(vec![256, 128]), u8_desc(vec![256, 16])];
        quantized.attrs.push(("out_tensor_scale".into(), AttrValue::F64(1.5)));
        let q_desc = describe_plan_bytes(&plan_for(quantized)).unwrap();
        assert_eq!(q_desc.fused, Some(true));
        assert_eq!(q_desc.parts, vec!["block_quant_out", "epilogue_scales"]);
        // Row 21180: grouped table reads (`gather_rows`, `scatter`, `first`) count as fused parts.
        let s32_desc = |dims: Vec<u64>| TensorDesc { dtype: Dtype::S32, dims, minor_to_major: vec![0] };
        let mut gmm_req = RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_GROUPED_GMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                bf16_desc(vec![64, 128], vec![1, 0]),
                TensorDesc { dtype: Dtype::Bf16, dims: vec![4, 128, 128], minor_to_major: vec![2, 1, 0] },
                s32_desc(vec![5]),
                s32_desc(vec![64]),
                s32_desc(vec![1]),
                s32_desc(vec![64]),
            ],
            results: vec![bf16_desc(vec![64, 128], vec![1, 0])],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("first".into(), AttrValue::Bool(true)),
                ("scatter".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let gmm_desc = describe_plan_bytes(&plan_for(gmm_req.clone())).unwrap();
        assert_eq!(gmm_desc.fused, Some(true));
        assert_eq!(gmm_desc.parts, vec!["gather_rows", "scatter", "first"]);
        gmm_req.operands.truncate(3);
        gmm_req.attrs.truncate(1);
        let bare_gmm_desc = describe_plan_bytes(&plan_for(gmm_req)).unwrap();
        assert_eq!(bare_gmm_desc.fused, Some(false));
        assert!(bare_gmm_desc.parts.is_empty());
        for accumulate in [false, true] {
            let batched = Stage4GemmExtPlan {
                target_sm: TargetSm::Sm103a,
                max_smem_bytes: 232_448,
                sm_count: 160,
                uses_pdl: false,
                kind: Stage4GemmExtKind::BatchedGemm {
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::Plain,
                    batch: 4,
                    b_batch: 4,
                    m: 256,
                    n: 256,
                    k: 256,
                    a_km: false,
                    b_kn: false,
                    accumulate,
                    accurate: false,
                    deterministic: false,
                },
            };
            assert_eq!(fused(&batched.encode().unwrap()), Some(accumulate));
        }

        // 2. FP8 GEMM -> family "gemm", arithmetic "fp8".
        let fp8_desc = |dims: Vec<u64>| TensorDesc {
            dtype: Dtype::F8E4M3Fn,
            dims,
            minor_to_major: vec![1, 0],
        };
        let fp8_gemm = plan_for(RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![fp8_desc(vec![256, 256]), fp8_desc(vec![256, 256])],
            results: vec![bf16_desc(vec![256, 256], vec![1, 0])],
            attrs: vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&fp8_gemm),
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some("fp8"),
                fused: Some(false),
                parts: Vec::new(),
            })
        );

        // 3. NVFP4 block-scaled GEMM -> family "gemm", arithmetic "nvfp4".
        let nvfp4_gemm = plan_for(RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                TensorDesc { dtype: Dtype::U8, dims: vec![256, 128], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: Dtype::U8, dims: vec![256, 128], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: Dtype::F8E4M3Fn, dims: vec![256, 16], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: Dtype::F8E4M3Fn, dims: vec![256, 16], minor_to_major: vec![1, 0] },
            ],
            results: vec![bf16_desc(vec![256, 256], vec![1, 0])],
            attrs: vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("scale_mode".into(), AttrValue::Str("nvfp4".into())),
            ],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&nvfp4_gemm),
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some("nvfp4"),
                fused: Some(false),
                parts: Vec::new(),
            })
        );

        // 3b. Weight-only NVFP4 grouped GEMM (`nvfp4_w`) decompresses into BF16 MMA -> arithmetic "bf16".
        let nvfp4_w_gmm = plan_for(RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_GROUPED_GMM.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                bf16_desc(vec![32, 256], vec![1, 0]),
                TensorDesc { dtype: Dtype::U8, dims: vec![8, 256, 128], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: Dtype::S32, dims: vec![9], minor_to_major: vec![0] },
                TensorDesc { dtype: Dtype::F8E4M3Fn, dims: vec![8, 256, 16], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: Dtype::S32, dims: vec![32], minor_to_major: vec![0] },
            ],
            results: vec![TensorDesc { dtype: Dtype::F32, dims: vec![32, 256], minor_to_major: vec![1, 0] }],
            attrs: vec![
                ("scale_mode".into(), AttrValue::Str("nvfp4_w".into())),
                ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                ("output_dtype".into(), AttrValue::Str("f32".into())),
            ],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&nvfp4_w_gmm),
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some("bf16"),
                fused: Some(true),
                parts: vec!["gather_rows"],
            })
        );

        // 4. Attention (BF16 tensor core, `highest` BF16 stays BF16, output-form default delta -> f32).
        let attn_fwd = plan_for(RegionPlanRequest {
            composite_name: crate::schema::COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                TensorDesc { dtype: Dtype::Bf16, dims: vec![4, 256, 64], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: Dtype::Bf16, dims: vec![4, 256, 64], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: Dtype::Bf16, dims: vec![4, 256, 64], minor_to_major: vec![2, 1, 0] },
            ],
            results: vec![
                TensorDesc { dtype: Dtype::F32, dims: vec![4, 256, 64], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: Dtype::F32, dims: vec![4, 256], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: Dtype::F32, dims: vec![4, 256], minor_to_major: vec![1, 0] },
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(128)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&attn_fwd),
            Some(PlanDescription {
                family: "attention",
                arithmetic: Some("bf16"),
                fused: None,
                parts: Vec::new(),
            })
        );
        // Mutating decoded attention plan: `highest` keeps bf16 tensor arithmetic, while default
        // output-form delta (`delta=true, delta_products=false, accurate=false`) reports `f32`.
        let mut attn_plan = Stage4FamilyPlan::decode(&attn_fwd).unwrap();
        if let Stage4FamilyPlan::Attention { ref mut surface, .. } = attn_plan {
            surface.highest = true;
        }
        assert_eq!(
            describe_plan_bytes(&attn_plan.encode()),
            Some(PlanDescription {
                family: "attention",
                arithmetic: Some("bf16"),
                fused: None,
                parts: Vec::new(),
            })
        );
        if let Stage4FamilyPlan::Attention {
            ref mut direction,
            ref mut surface,
            ..
        } = attn_plan
        {
            *direction = rime_ptx::codegen::attention::AttentionDirection::BackwardDkvDq;
            surface.highest = false;
            surface.delta = true;
            surface.delta_products = false;
            surface.accurate = false;
        }
        assert_eq!(
            describe_plan_bytes(&attn_plan.encode()),
            Some(PlanDescription {
                family: "attention",
                arithmetic: Some("f32"),
                fused: None,
                parts: Vec::new(),
            })
        );

        // 4. Admitted SplitKGemv: tensor GEMV (`m=4`) -> `"bf16"`, vector GEMV (`m=1`) -> `"f32"`,
        //     and mutating only `requested_tile_k=3` (unadmitted tile) propagates `None`.
        let tensor_gemv = plan_for(RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_SPLITK_GEMV.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                bf16_desc(vec![4, 1024], vec![1, 0]),
                bf16_desc(vec![512, 1024], vec![1, 0]),
            ],
            results: vec![bf16_desc(vec![4, 256], vec![1, 0])],
            attrs: vec![
                ("epilogue".into(), AttrValue::Str("geglu_packed".into())),
                ("round_pre_act".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&tensor_gemv),
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some("bf16"),
                fused: Some(true),
                parts: vec!["geglu"],
            })
        );
        let vec_gemv = plan_for(RegionPlanRequest {
            composite_name: crate::stage4_gemm::COMPOSITE_SPLITK_GEMV.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                bf16_desc(vec![4, 1024], vec![1, 0]),
                TensorDesc { dtype: Dtype::Bf16, dims: vec![8, 512, 1024], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: Dtype::S32, dims: vec![8], minor_to_major: vec![0] },
            ],
            results: vec![TensorDesc { dtype: Dtype::F32, dims: vec![8, 4, 2, 256], minor_to_major: vec![3, 2, 1, 0] }],
            attrs: vec![("epilogue".into(), AttrValue::Str("swiglu_packed".into()))],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&vec_gemv),
            Some(PlanDescription {
                family: "gemm",
                arithmetic: Some("f32"),
                // The partial sum reads selected rows. Activation belongs
                // to the merge, so only the gather is fused here.
                fused: Some(true),
                parts: vec!["gather_rows"],
            })
        );
        let mut bad_gemv = Stage4GemmPlan::decode(&vec_gemv).unwrap();
        bad_gemv.req.requested_tile_k = 3;
        assert_eq!(describe_plan_bytes(&bad_gemv.encode().unwrap()), None);

        // 5. Stage 4 Rows -> family "rows", arithmetic None.
        let swiglu = plan_for(RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: b300,
            operands: vec![bf16_desc(vec![64, 256], vec![1, 0])],
            results: vec![bf16_desc(vec![64, 128], vec![1, 0])],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        });
        assert_eq!(
            describe_plan_bytes(&swiglu),
            Some(PlanDescription {
                family: "rows",
                arithmetic: None,
                fused: None,
                parts: Vec::new(),
            })
        );

        // 6. Unknown / malformed / nested / duplicate dictionary attributes -> None.
        assert_eq!(describe_plan_bytes(b"NOPE1234"), None);
        assert_eq!(describe_plan_b64("not-valid-base64!!!"), None);
        assert_eq!(describe_plan_b64(&b64_encode(b"RXG4short")), None);
        assert_eq!(describe_custom_call_attributes("{other = \"foo\"}"), None);
        assert_eq!(describe_custom_call_attributes("malformed"), None);
        assert_eq!(
            describe_custom_call_attributes(&format!("{{x = {{a = 0, plan_b64 = \"{b64}\"}}}}")),
            None
        );
        assert_eq!(
            describe_custom_call_attributes(&format!("{{plan_b64 = \"{b64}\", broken}}")),
            None
        );
        assert_eq!(
            describe_custom_call_attributes(&format!("{{plan_b64 = \"{b64}\", plan_b64 = \"{b64}\"}}")),
            None
        );
        assert_eq!(
            describe_custom_call_attributes(&format!("{{x = {{a = 1, b = [2, 3]}}, plan_b64 = \"{b64}\"}}")),
            expected
        );
    }

    #[test]
    fn certify_compiled_pipelines_certifies_split_k_and_equivalent_rewrite_pipelines() {
        use crate::plan::{PlanOutcome, plan_region_with_output_dims};
        use crate::schema::{COMPOSITE_ROW_NORM_FWD, COMPOSITE_STAGE4_GEMM};
        use crate::wire::{AttrValue, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc};

        let b300 = DeviceTarget {
            clock_mhz: 2100,
            l2_bytes: 132_644_864,
            driver_ptx_major: 9,
            ..DeviceTarget::B300
        };
        let desc = |dtype, dims: Vec<u64>| {
            let rank = dims.len();
            TensorDesc { dtype, dims, minor_to_major: (0..rank as u32).rev().collect() }
        };
        let plan_and_emit = |name: &str, operands: Vec<TensorDesc>, results: Vec<TensorDesc>, attrs: Vec<(String, AttrValue)>| {
            let req = RegionPlanRequest {
                composite_name: name.into(),
                composite_version: 1,
                target: b300,
                operands: operands.clone(),
                results: results.clone(),
                attrs,
                has_inplace_accumulator: false,
            };
            let detailed = plan_region_with_output_dims(&req).expect("plan_region_with_output_dims");
            let secs = detailed.gemm_seconds().expect("gemm_seconds");
            let PlanOutcome::Accepted(plan) = detailed.outcome else {
                panic!("{name} must plan on B300");
            };
            let backend_config = plan.backend_config.clone();
            let compiled = compile_kernel_with_abi(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b300,
                operands,
                results,
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("compile_kernel_with_abi");
            (compiled, secs, backend_config)
        };

        // 1. Direct single-launch vs two-launch split-K pair (`[direct]` vs `[sums, finish]`).
        let a = desc(Dtype::Bf16, vec![64, 512]);
        let b = desc(Dtype::Bf16, vec![128, 512]);
        let y = desc(Dtype::Bf16, vec![64, 128]);
        let (direct_k, direct_s, _) = plan_and_emit(
            COMPOSITE_STAGE4_GEMM,
            vec![a.clone(), b.clone()],
            vec![y.clone()],
            vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("requested_splits".into(), AttrValue::I64(1)),
                ("explicit".into(), AttrValue::Bool(true)),
            ],
        );
        let (split_k, split_s, _) = plan_and_emit(
            COMPOSITE_STAGE4_GEMM,
            vec![a.clone(), b.clone()],
            vec![y.clone()],
            vec![
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("requested_splits".into(), AttrValue::I64(2)),
            ],
        );
        assert_eq!(direct_k.emitted.len(), 1);
        assert_eq!(split_k.emitted.len(), 2);
        let (ds, ss) = (direct_s.unwrap(), split_s.unwrap());
        let direct_seq = [&direct_k];
        let split_seq = [&split_k];
        let alts: [(&[&CompiledKernel], f64); 2] = [(&direct_seq, ds), (&split_seq, ss)];
        let best = usize::from(ss < ds);
        let choice = certify_compiled_pipelines(&alts, best).expect("best split/direct must certify");
        assert_eq!(choice.selected, best);
        assert!(choice.lower > 0 && choice.price >= choice.lower);
        assert!(certify_compiled_pipelines(&alts, 1 - best).is_err());

        // 2. Real semantically equivalent rewrite pipeline produced by `rewrite_graph_admitted`:
        //    unfused `[row_norm_fwd(x, sc) -> (y, msq), bare_gemm(y, w)]` vs
        //    fused `[stats_only_row_norm_fwd(x) -> (y_unused, msq), hooked_rms_gemm(x, w, msq, sc)]`,
        //    both priced in the same currency (rows model seconds + GEMM `gemm_seconds`).
        use crate::stage4_rows::Stage4RowsPlan;
        use rime_fusion::RewriteOptions;
        use rime_fusion::ir::{AttrVal, Dtype as FusionDtype, Graph, Op as FusionOp, Shape as FusionShape};
        use rime_ptx::codegen::cost::{RowPriceSpec, row_plan_seconds};
        let (rows, cols, out_n) = (18944u32, 1024u32, 128u32);
        let facts = crate::device_facts(TargetSm::Sm103a, b300.smem_per_block_optin, b300.sm_count).unwrap();
        let row_norm_s = |backend_config: &[u8]| {
            let plan = Stage4RowsPlan::decode(backend_config).unwrap().0;
            let (spec, backward, opts) = plan.row_norm_price_opts(rows, cols).expect("expected RowNorm plan");
            row_plan_seconds(
                RowPriceSpec::RowNorm { spec, backward, fixed_ctas: None, opts },
                rows,
                cols,
                &facts,
            )
            .unwrap()
        };

        let x_d = desc(Dtype::Bf16, vec![rows.into(), cols.into()]);
        let sc_d = desc(Dtype::F32, vec![cols.into()]);
        let msq_d = desc(Dtype::F32, vec![rows.into()]);
        let w_d = desc(Dtype::Bf16, vec![cols.into(), out_n.into()]);
        let out_d = desc(Dtype::Bf16, vec![rows.into(), out_n.into()]);
        let (unfused_norm_k, _, unfused_norm_cfg) = plan_and_emit(
            COMPOSITE_ROW_NORM_FWD,
            vec![x_d.clone(), sc_d.clone()],
            vec![x_d.clone(), msq_d.clone()],
            vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("after_cast".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
        );
        let (bare_gemm_k, bare_gemm_s, _) = plan_and_emit(
            COMPOSITE_STAGE4_GEMM,
            vec![x_d.clone(), w_d.clone()],
            vec![out_d.clone()],
            vec![
                ("b_layout".into(), AttrValue::Str("kn".into())),
                ("explicit".into(), AttrValue::Bool(true)),
            ],
        );

        let mut g = Graph::default();
        let (_, gx) = g.push_node(FusionOp::Parameter(0), vec![], vec![FusionShape::new(FusionDtype::Bf16, [rows.into(), cols.into()])]);
        let (_, gsc) = g.push_node(FusionOp::Parameter(1), vec![], vec![FusionShape::new(FusionDtype::F32, [cols.into()])]);
        let (_, gw) = g.push_node(FusionOp::Parameter(2), vec![], vec![FusionShape::new(FusionDtype::Bf16, [cols.into(), out_n.into()])]);
        let (_, gnorm) = g.push_node(
            FusionOp::Composite {
                name: COMPOSITE_ROW_NORM_FWD.into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("after_cast".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![gx[0], gsc[0]],
            vec![
                FusionShape::new(FusionDtype::Bf16, [rows.into(), cols.into()]),
                FusionShape::new(FusionDtype::F32, [rows.into()]),
            ],
        );
        let (_, gmm) = g.push_node(
            FusionOp::Composite {
                name: COMPOSITE_STAGE4_GEMM.into(),
                version: 1,
                attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
            },
            vec![gnorm[0], gw[0]],
            vec![FusionShape::new(FusionDtype::Bf16, [rows.into(), out_n.into()])],
        );
        g.outputs = vec![gmm[0]];
        let rw = crate::fusion_wire::rewrite_graph_admitted(&g, b300, &RewriteOptions::default())
            .expect("rms split rewrite must succeed");
        assert_eq!(rw.replacements.len(), 2);
        let rep_to_wire = |rep: &rime_fusion::ir::Replacement| {
            let to_desc = |s: &rime_fusion::ir::SlotShape| {
                let dt = match s.dtype {
                    FusionDtype::Bf16 => Dtype::Bf16,
                    FusionDtype::F32 => Dtype::F32,
                    other => panic!("unexpected dtype {other:?}"),
                };
                desc(dt, s.composite_dims.clone())
            };
            let attrs = rep
                .attrs
                .iter()
                .map(|(k, v)| {
                    let wv = match v {
                        AttrVal::Bool(b) => AttrValue::Bool(*b),
                        AttrVal::I64(i) => AttrValue::I64(*i),
                        AttrVal::F64(f) => AttrValue::F64(*f),
                        AttrVal::Str(s) => AttrValue::Str(s.clone()),
                        AttrVal::I64List(xs) => AttrValue::I64List(xs.clone()),
                    };
                    (k.clone(), wv)
                })
                .collect();
            (
                rep.operands.iter().map(to_desc).collect::<Vec<_>>(),
                rep.results.iter().map(to_desc).collect::<Vec<_>>(),
                attrs,
            )
        };
        let split_norm_rep = rw
            .replacements
            .iter()
            .find(|r| r.composite_name == COMPOSITE_ROW_NORM_FWD)
            .expect("split norm replacement");
        let hooked_gemm_rep = rw
            .replacements
            .iter()
            .find(|r| r.composite_name == COMPOSITE_STAGE4_GEMM)
            .expect("hooked gemm replacement");
        let (sn_ops, sn_rets, sn_attrs) = rep_to_wire(split_norm_rep);
        let (hg_ops, hg_rets, hg_attrs) = rep_to_wire(hooked_gemm_rep);
        let (split_norm_k, _, split_norm_cfg) = plan_and_emit(COMPOSITE_ROW_NORM_FWD, sn_ops, sn_rets, sn_attrs);
        let (hooked_gemm_k, hooked_gemm_s, _) = plan_and_emit(COMPOSITE_STAGE4_GEMM, hg_ops, hg_rets, hg_attrs);

        let plain_norm_s = row_norm_s(&unfused_norm_cfg);
        let stats_norm_s = row_norm_s(&split_norm_cfg);

        let unfused_seq = [&unfused_norm_k, &bare_gemm_k];
        let fused_seq = [&split_norm_k, &hooked_gemm_k];
        let unfused_s = plain_norm_s + bare_gemm_s.unwrap();
        let fused_s = stats_norm_s + hooked_gemm_s.unwrap();
        let best_rw = usize::from(fused_s < unfused_s);
        let rewrite_alts: [(&[&CompiledKernel], f64); 2] = [(&unfused_seq, unfused_s), (&fused_seq, fused_s)];
        let rw_choice = certify_compiled_pipelines(&rewrite_alts, best_rw)
            .expect("cheaper semantically equivalent rewrite pipeline must certify");
        assert_eq!(rw_choice.selected, best_rw);
        assert!(rw_choice.lower > 0 && rw_choice.price >= rw_choice.lower);
        assert!(certify_compiled_pipelines(&rewrite_alts, 1 - best_rw).is_err());
    }
}
