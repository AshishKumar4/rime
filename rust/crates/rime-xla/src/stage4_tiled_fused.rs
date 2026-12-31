//! Stage 5 & Stage 6 unified lowering for arbitrary cross-template Tile-Graph fusions
//! (`rime.tiled_fused`, `#![forbid(unsafe_code)]`).
//!
//! Decodes a canonical `"RTFD"` v1 [`TiledFusedDag`] carried in the `dag_hex` attribute, builds
//! ONE certified [`TiledProgram`] via [`rime_schedule::fused_dag::build_tiled_fused_program`],
//! lowers it via [`rime_ptx::codegen::cute::lower_tiled_schedule`], prices it honestly with
//! `rime_facts::work::launch_seconds` (including CTA-grid recompute scaling), and certifies the
//! emitted PTX/CUBIN through [`rime_ptx::codegen::certify::certify_kernel`].

#![forbid(unsafe_code)]

use rime_canon::framing::blake3_domain;
use rime_facts::TargetSm;
use rime_fusion::tiled_fused::{decode_dag_hex, target_capabilities_for};
use rime_ptx::codegen::certify::{EmitError, certify_kernel};
use rime_ptx::codegen::cute::lower_tiled_schedule;
use rime_ptx::codegen::ir::PtxRegDecl;
use rime_ptx::codegen::legalize::{LegalizedIsaPlan, NvidiaIsaFamily, NvidiaTargetFacts};
use rime_ptx::codegen::ratchet::Emitter;
use rime_schedule::fused_dag::{
    FusedStageKind, TiledFusedDag, build_tiled_fused_program,
};
use rime_schedule::ir::{ScalarDType, ScheduleOp, TiledProgram};

use crate::compile::CompiledKernel;
use crate::plan::PlanResult;
use crate::schema::COMPOSITE_TILED_FUSED;
use crate::stage4_bridge::{
    AttrMap, check_compile_target, check_plan_target, device_facts, emission_failure, emit_reason,
    finalize_stage4_compile, finalize_stage4_plan_abi, read_plan_header, write_plan_header,
};
use crate::wire::{CompileKernelRequest, Dtype, RegionPlanRequest, TensorDesc};
use crate::XlaError;

/// Binary magic header for encoded Stage 4 `rime.tiled_fused` plans (`"RXT4"`).
pub const MAGIC_STAGE4_TILED_FUSED_PLAN: &[u8; 4] = b"RXT4";

/// Planned `rime.tiled_fused` launch carried in `backend_config` from plan to compile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4TiledFusedPlan {
    pub target_sm: TargetSm,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
    pub uses_pdl: bool,
    pub dag: TiledFusedDag,
}

impl Stage4TiledFusedPlan {
    pub fn encode(&self) -> Vec<u8> {
        let dag_bytes = self.dag.encode();
        let mut out = write_plan_header(
            MAGIC_STAGE4_TILED_FUSED_PLAN,
            self.target_sm,
            self.max_smem_bytes,
            self.sm_count,
        );
        out.push(u8::from(self.uses_pdl));
        out.extend_from_slice(&(dag_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&dag_bytes);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let (mut cur, target_sm, max_smem_bytes, sm_count) =
            read_plan_header(bytes, MAGIC_STAGE4_TILED_FUSED_PLAN, "Stage4TiledFusedPlan")?;
        let uses_pdl = cur.read_bool()?;
        let dag_len = cur.read_u32()? as usize;
        let dag_bytes = cur.read_bytes_bounded(dag_len, "TiledFusedDag")?;
        cur.finish()?;
        let dag = TiledFusedDag::decode(&dag_bytes).map_err(XlaError::Wire)?;
        dag.validate()
            .map_err(|e| XlaError::Wire(format!("invalid Stage4TiledFusedPlan DAG: {e:?}")))?;
        Ok(Self { target_sm, max_smem_bytes, sm_count, uses_pdl, dag })
    }
}

fn slot_matches_desc(dtype: ScalarDType, shape: &[u64], desc: &TensorDesc) -> bool {
    desc.dims.as_slice() == shape
        && matches!(
            (dtype, desc.dtype),
            (ScalarDType::F32, Dtype::F32)
                | (ScalarDType::F16, Dtype::F16)
                | (ScalarDType::Bf16, Dtype::Bf16)
                | (ScalarDType::F8E4M3, Dtype::F8E4M3Fn)
                | (ScalarDType::F8E5M2, Dtype::F8E5M2)
                | (ScalarDType::I32, Dtype::S32)
                | (ScalarDType::U32, Dtype::U32)
                | (ScalarDType::I8, Dtype::S8)
                | (ScalarDType::F64, Dtype::F64)
                | (ScalarDType::Bool, Dtype::Pred)
        )
}

fn kernel_symbol_for_dag(dag: &TiledFusedDag) -> String {
    let digest = blake3_domain(b"rime.tiled_fused.sym.v1", &dag.encode());
    let mut hex = String::with_capacity(12);
    for &b in &digest[..6] {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    format!("rime_tiled_fused_{hex}")
}

/// Returns total logical `(bf16_f16_flops, fp8_flops, tf32_flops)` across every stage in `dag`
/// (excluding per-CTA grid recomputation, used for exact `model_flops` accounting).
pub fn dag_flops(dag: &TiledFusedDag) -> (f64, f64, f64) {
    let (mut std_flops, mut fp8_flops, mut tf32_flops) = (0.0f64, 0.0f64, 0.0f64);
    for st in &dag.stages {
        match &st.kind {
            FusedStageKind::Gemm { m, n, k, batch, .. } => {
                let fl = 2.0 * (*batch as f64) * (*m as f64) * (*n as f64) * (*k as f64);
                let in_dt = st.operands.first().and_then(|r| match *r {
                    rime_schedule::fused_dag::FusedValueRef::ExternalInput(i) => {
                        dag.inputs.get(i as usize).map(|s| s.dtype)
                    }
                    rime_schedule::fused_dag::FusedValueRef::StageOutput { stage, output } => {
                        dag.stages
                            .get(stage as usize)
                            .and_then(|p| p.result_dtypes.get(output as usize).copied())
                    }
                });
                match in_dt {
                    Some(ScalarDType::F8E4M3 | ScalarDType::F8E5M2) => fp8_flops += fl,
                    Some(ScalarDType::F32) => tf32_flops += fl,
                    _ => std_flops += fl,
                }
            }
            FusedStageKind::Attention { heads_q, head_dim, value_dim, causal, bshd, .. } => {
                // Q@K^T + P@V: `2 * B * Hq * Sq * Skv * (Dq + Dv)` (halved for causal).
                let q_sh = st.operands.first().and_then(|r| match *r {
                    rime_schedule::fused_dag::FusedValueRef::ExternalInput(i) => {
                        dag.inputs.get(i as usize).map(|s| s.shape.as_slice())
                    }
                    _ => None,
                });
                let k_sh = st.operands.get(1).and_then(|r| match *r {
                    rime_schedule::fused_dag::FusedValueRef::ExternalInput(i) => {
                        dag.inputs.get(i as usize).map(|s| s.shape.as_slice())
                    }
                    _ => None,
                });
                if let (Some(q), Some(k)) = (q_sh, k_sh) {
                    let (batch, seq_q, seq_kv) = match (q.len(), k.len()) {
                        (2, 2) => (1.0f64, q[0] as f64, k[1] as f64),
                        (4, 4) if *bshd => (q[0] as f64, q[1] as f64, k[1] as f64),
                        (4, 4) => (q[0] as f64, q[2] as f64, k[2] as f64),
                        _ => (0.0, 0.0, 0.0),
                    };
                    let mut pairs = batch * f64::from(*heads_q) * seq_q * seq_kv;
                    if *causal {
                        pairs *= 0.5;
                    }
                    std_flops += 2.0 * pairs * f64::from(*head_dim + *value_dim);
                }
            }
            FusedStageKind::Recurrence { heads, head_dim, value_dim, .. } => {
                if let Some(sh) = st.result_shapes.first() {
                    let elems: u64 = sh.iter().copied().product();
                    let denom = u64::from(*heads).max(1).saturating_mul(u64::from(*value_dim).max(1));
                    let tokens = elems / denom;
                    std_flops += 4.0 * (tokens as f64) * f64::from(*heads) * f64::from(*head_dim) * f64::from(*value_dim);
                }
            }
            FusedStageKind::RowReduce { .. } | FusedStageKind::Elementwise { .. } => {}
        }
    }
    (std_flops, fp8_flops, tf32_flops)
}

/// Prices a lowered `TiledFusedDag` on `facts` via `rime_facts::work::launch_seconds`, honestly
/// scaling producer-stage compute and L2 traffic by the consumer's `grid[1]` replication factor
/// whenever `build_tiled_fused_program` recomputes a producer tile across multiple N-output CTAs.
fn estimate_tiled_fused_seconds(
    dag: &TiledFusedDag,
    prog: &TiledProgram,
    smem_bytes: u32,
    facts: NvidiaTargetFacts,
) -> Option<f64> {
    let priced = rime_ptx::codegen::cost::priced_target(&facts).ok()?;
    let grid = prog.schedule.grid;
    let programs = i64::from(grid[0].max(1))
        .saturating_mul(i64::from(grid[1].max(1)))
        .saturating_mul(i64::from(grid[2].max(1)));
    let threads = prog
        .schedule
        .block
        .iter()
        .copied()
        .fold(1u32, u32::saturating_mul)
        .clamp(32, facts.max_threads_per_block);
    let resident = rime_ptx::codegen::cost::attention_cta_resident(threads, smem_bytes, 0, &facts)
        .min(facts.resident_blocks)
        .max(1);

    let external_bytes: u64 = dag
        .inputs
        .iter()
        .map(|s| s.dtype.byte_size_of(s.shape.iter().copied().product::<u64>()))
        .chain(
            dag.outputs
                .iter()
                .map(|s| s.dtype.byte_size_of(s.shape.iter().copied().product::<u64>())),
        )
        .fold(0u64, u64::saturating_add);

    // When `grid[1] > 1` on a multi-stage producer -> Gemm chain, each `by` tile of the trailing
    // Gemm recomputes the producer stages (`Gemm1` / `Attention` / `RowReduce`) from L2.
    let gy = f64::from(grid[1].max(1));
    let (mut std_flops, mut fp8_flops, mut tf32_flops) = (0.0f64, 0.0f64, 0.0f64);
    let last_stage = dag.stages.len().saturating_sub(1);
    for (idx, st) in dag.stages.iter().enumerate() {
        let rep = if idx < last_stage && matches!(dag.stages[last_stage].kind, FusedStageKind::Gemm { .. }) {
            gy
        } else {
            1.0
        };
        let sub = TiledFusedDag {
            version: dag.version,
            inputs: dag.inputs.clone(),
            outputs: Vec::new(),
            stages: vec![st.clone()],
            bridges: Vec::new(),
            accurate: dag.accurate,
        };
        let (s, f8, t32) = dag_flops(&sub);
        std_flops += s * rep;
        fp8_flops += f8 * rep;
        tf32_flops += t32 * rep;
    }

    // Charge replicated L2 reads for producer inputs (all inputs except the final stage's RHS).
    let producer_input_bytes: u64 = dag
        .inputs
        .iter()
        .take(dag.inputs.len().saturating_sub(1))
        .map(|s| s.dtype.byte_size_of(s.shape.iter().copied().product::<u64>()))
        .fold(0u64, u64::saturating_add);
    let device_bytes = external_bytes as f64;
    let l2_bytes = device_bytes + (gy - 1.0).max(0.0) * (producer_input_bytes as f64);

    let work = rime_facts::work::Work {
        flops: std_flops,
        fp8_flops,
        tf32_flops,
        device_bytes,
        l2_bytes,
        compulsory_l2_bytes: device_bytes,
        shared_bytes: (programs as f64) * f64::from(smem_bytes),
        kernels: 1.0,
        ..rime_facts::work::Work::default()
    };
    let secs = rime_facts::work::launch_seconds(
        &work,
        programs,
        &priced,
        i64::from(resident),
        f64::from(threads) / 32.0,
        None,
    );
    (secs.is_finite() && secs >= 0.0).then_some(secs)
}

/// Plans one `rime.tiled_fused` request via `build_tiled_fused_program` + `lower_tiled_schedule`.
pub(crate) fn plan_stage4_tiled_fused_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED} aliases no operand")));
    }
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let dag_hex = attrs.take_req_str("dag_hex")?;
    let accurate = attrs.take_bool("accurate", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    if let Err(why) = attrs.ensure_empty() {
        return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: {why}")));
    }
    if dag_hex.is_empty() {
        return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: missing dag_hex")));
    }
    let dag = match decode_dag_hex(&dag_hex) {
        Ok(d) => d,
        Err(why) => return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: invalid dag_hex: {why}"))),
    };
    if dag.accurate != accurate {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: accurate attr {accurate} != dag.accurate {}",
            dag.accurate
        )));
    }
    if req.operands.len() != dag.inputs.len() {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: operand count {} != dag.inputs {}",
            req.operands.len(),
            dag.inputs.len()
        )));
    }
    for (i, (slot, desc)) in dag.inputs.iter().zip(&req.operands).enumerate() {
        if !slot_matches_desc(slot.dtype, &slot.shape, desc) {
            return Ok(PlanResult::declined(format!(
                "{COMPOSITE_TILED_FUSED}: operand {i} {:?} {:?} != expected {:?} {:?}",
                desc.dtype, desc.dims, slot.dtype, slot.shape
            )));
        }
    }
    if !(results_optional && req.results.is_empty()) {
        if req.results.len() != dag.outputs.len() {
            return Ok(PlanResult::declined(format!(
                "{COMPOSITE_TILED_FUSED}: result count {} != dag.outputs {}",
                req.results.len(),
                dag.outputs.len()
            )));
        }
        for (i, (slot, desc)) in dag.outputs.iter().zip(&req.results).enumerate() {
            if !slot_matches_desc(slot.dtype, &slot.shape, desc) {
                return Ok(PlanResult::declined(format!(
                    "{COMPOSITE_TILED_FUSED}: result {i} {:?} {:?} != expected {:?} {:?}",
                    desc.dtype, desc.dims, slot.dtype, slot.shape
                )));
            }
        }
    }
    let facts = match device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count) {
        Ok(f) => f,
        Err(why) => return Ok(PlanResult::declined(why)),
    };
    let Some(caps) = target_capabilities_for(facts) else {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: target capabilities unavailable for {target_sm}"
        )));
    };
    let sym = kernel_symbol_for_dag(&dag);
    let prog = match build_tiled_fused_program(&sym, &dag, &caps) {
        Ok(p) => p,
        Err(why) => return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: {why:?}"))),
    };
    let lowered = match lower_tiled_schedule(&prog, target_sm) {
        Ok(l) => l,
        Err(why) => return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: lower failed: {why:?}"))),
    };
    if lowered.smem_bytes > req.target.smem_per_block_optin {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: smem {} B > limit {} B",
            lowered.smem_bytes, req.target.smem_per_block_optin
        )));
    }
    if lowered.abi.arg_specs.len() != dag.inputs.len()
        || lowered.abi.ret_specs.len() != dag.outputs.len()
    {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: lowered ABI ({} args, {} rets) != DAG ({} inputs, {} outputs)",
            lowered.abi.arg_specs.len(),
            lowered.abi.ret_specs.len(),
            dag.inputs.len(),
            dag.outputs.len()
        )));
    }
    let plan = Stage4TiledFusedPlan {
        target_sm,
        max_smem_bytes: req.target.smem_per_block_optin,
        sm_count: req.target.sm_count,
        uses_pdl,
        dag,
    };
    let secs = estimate_tiled_fused_seconds(&plan.dag, &prog, lowered.smem_bytes, facts);
    Ok(finalize_stage4_plan_abi(
        req,
        target_sm,
        &lowered.abi,
        lowered.module.ptx_version,
        Vec::new(),
        &[],
        plan.encode(),
        b"rime.xla.plan.stage4_tiled_fused.v1",
        COMPOSITE_TILED_FUSED,
        results_optional,
    )?
    .with_seconds(secs))
}

/// Compiles a planned `rime.tiled_fused` custom call through the shared `build_tiled_fused_program`
/// + `lower_tiled_schedule` + `certify_kernel` pipeline.
pub fn compile_stage4_tiled_fused_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4TiledFusedPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, COMPOSITE_TILED_FUSED)?;
    let facts = device_facts(target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(|reason| emission_failure(COMPOSITE_TILED_FUSED, EmitError::Internal(reason)))?;
    let caps = target_capabilities_for(facts).ok_or_else(|| {
        emission_failure(
            COMPOSITE_TILED_FUSED,
            EmitError::Internal(format!("target capabilities unavailable for {target_sm}")),
        )
    })?;
    let sym = kernel_symbol_for_dag(&plan.dag);
    let prog = build_tiled_fused_program(&sym, &plan.dag, &caps).map_err(|err| {
        emission_failure(COMPOSITE_TILED_FUSED, EmitError::Internal(format!("{err:?}")))
    })?;
    let mut lowered = lower_tiled_schedule(&prog, target_sm).map_err(|err| {
        emission_failure(COMPOSITE_TILED_FUSED, EmitError::Internal(format!("{err:?}")))
    })?;
    // `lower_tiled_schedule` already calls `hooks::emit::declared`; strip `%hk*` bank decls so
    // `certify_kernel`'s `hooks::emit::declared` pass never duplicates hook register declarations.
    lowered
        .kernel
        .reg_decls
        .retain(|d| !matches!(d, PtxRegDecl::Bank { prefix, .. } if prefix.starts_with("%hk")));
    let warp_group_threads = if facts.family == NvidiaIsaFamily::HopperWgmmaTma { 128 } else { 32 };
    let cta_group_size = if prog
        .schedule
        .ops
        .iter()
        .any(|op| matches!(op, ScheduleOp::Product { cta_group: 2, .. }))
    {
        2
    } else {
        1
    };
    let isa_plan = LegalizedIsaPlan {
        family: facts.family,
        ptx_version: lowered.module.ptx_version,
        max_smem_bytes: facts.max_smem_bytes,
        max_tmem_columns: facts.max_tmem_columns,
        resident_threads: facts.resident_threads,
        warp_group_threads,
        cta_group_size,
    };
    let emitted = certify_kernel::<String>(
        Emitter::TiledFused,
        facts,
        isa_plan,
        lowered.peak_tmem_columns,
        lowered.kernel,
        lowered.abi,
    )
    .map_err(|err| emission_failure(COMPOSITE_TILED_FUSED, emit_reason(err)))?;
    finalize_stage4_compile(req, target_sm, emitted, &[], plan.uses_pdl, COMPOSITE_TILED_FUSED)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use rime_fusion::tiled_fused::encode_dag_hex;
    use rime_schedule::fused_dag::{
        BridgePlacement, BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot,
        FusedRecurrenceKind, FusedStage, FusedTensorSlot, FusedValueRef, TILED_FUSED_DAG_VERSION,
    };
    use rime_schedule::tile_graph::RowReduceMode;

    use crate::compile::{compile_kernel, describe_plan_bytes};
    use crate::plan::{PlanOutcome, plan_region, plan_region_with_output_dims};
    use crate::wire::{AttrValue, DeviceTarget};

    fn td(dtype: Dtype, dims: &[u64]) -> TensorDesc {
        TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
    }

    fn slot(dtype: ScalarDType, shape: &[u64]) -> FusedTensorSlot {
        FusedTensorSlot { dtype, shape: shape.to_vec() }
    }

    fn gemm_stage_2d(m: u64, n: u64, k: u64, lhs: FusedValueRef, rhs: FusedValueRef, dt: ScalarDType) -> FusedStage {
        FusedStage {
            kind: FusedStageKind::Gemm {
                m, n, k, batch: 1, transpose_a: false, transpose_b: false,
                accum_dtype: ScalarDType::F32, cta_group: 1,
            },
            operands: vec![lhs, rhs],
            result_dtypes: vec![dt],
            result_shapes: vec![vec![m, n]],
        }
    }

    fn fused_dag_2stage(
        inputs: Vec<FusedTensorSlot>,
        out_shape: Vec<u64>,
        stages: Vec<FusedStage>,
        space: BridgeSpace,
    ) -> TiledFusedDag {
        let out = FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: ScalarDType::F32,
            shape: out_shape,
            escapes: true,
        };
        let br = FusedBridge {
            producer_stage: 0,
            producer_output: 0,
            consumer_stage: 1,
            consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16,
            placement: BridgePlacement::OnChipOnly,
            space,
        };
        TiledFusedDag {
            accurate: false,
            bridges: vec![br],
            stages,
            outputs: vec![out],
            inputs,
            version: TILED_FUSED_DAG_VERSION,
        }
    }

    fn make_req(target: DeviceTarget, dag: &TiledFusedDag, operands: Vec<TensorDesc>, results: Vec<TensorDesc>) -> RegionPlanRequest {
        RegionPlanRequest {
            composite_name: COMPOSITE_TILED_FUSED.into(),
            composite_version: 1,
            target,
            operands,
            results,
            attrs: vec![("dag_hex".into(), AttrValue::Str(encode_dag_hex(dag)))],
            has_inplace_accumulator: false,
        }
    }

    fn compile_planned(req: &RegionPlanRequest, plan: &crate::wire::RegionPlanResponse) -> crate::wire::CompileKernelResponse {
        let bind = |ts: &[TensorDesc], ls: &[Vec<u32>]| {
            ts.iter().zip(ls).map(|(t, l)| TensorDesc { minor_to_major: l.clone(), ..t.clone() }).collect()
        };
        compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: req.target,
            operands: bind(&req.operands, &plan.operand_layouts),
            results: bind(&req.results, &plan.result_layouts),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap()
    }

    #[test]
    fn stage4_tiled_fused_plans_compiles_prices_and_certifies_cross_template_chains() {
        let b300 = DeviceTarget::B300;
        let h100 = DeviceTarget { sm_major: 9, sm_minor: 0, sm_count: 132, ..b300 };

        // 1. `Gemm1 -> Gemm2` across Blackwell (TS TMEM) and Hopper (SMEM WGMMA) + recompute pricing monotonicity.
        let mk_gemm_chain = |n2: u64| {
            fused_dag_2stage(
                vec![slot(ScalarDType::Bf16, &[128, 64]), slot(ScalarDType::Bf16, &[64, 64]), slot(ScalarDType::Bf16, &[64, n2])],
                vec![128, n2],
                vec![
                    gemm_stage_2d(128, 64, 64, FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), ScalarDType::Bf16),
                    gemm_stage_2d(128, n2, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2), ScalarDType::F32),
                ],
                BridgeSpace::Auto,
            )
        };

        for dev in [b300, h100] {
            let dag64 = mk_gemm_chain(64);
            let req64 = make_req(
                dev,
                &dag64,
                vec![td(Dtype::Bf16, &[128, 64]), td(Dtype::Bf16, &[64, 64]), td(Dtype::Bf16, &[64, 64])],
                vec![td(Dtype::F32, &[128, 64])],
            );
            let res64 = plan_region_with_output_dims(&req64).unwrap();
            let secs64 = res64.plan_seconds().unwrap().expect("plan_seconds must be present");
            assert!(secs64 > 0.0 && secs64.is_finite());
            let PlanOutcome::Accepted(plan64) = res64.outcome else {
                panic!("Gemm->Gemm must admit on sm_{}{}", dev.sm_major, dev.sm_minor);
            };
            let dec = Stage4TiledFusedPlan::decode(&plan64.backend_config).unwrap();
            assert_eq!(dec.encode(), plan64.backend_config);
            let desc = describe_plan_bytes(&plan64.backend_config).unwrap();
            assert_eq!(desc.family, "gemm");
            assert_eq!(desc.fused, Some(true));
            assert_eq!(compile_planned(&req64, &plan64).launches.len(), 1);

            let dag512 = mk_gemm_chain(512);
            let req512 = make_req(
                dev,
                &dag512,
                vec![td(Dtype::Bf16, &[128, 64]), td(Dtype::Bf16, &[64, 64]), td(Dtype::Bf16, &[64, 512])],
                vec![td(Dtype::F32, &[128, 512])],
            );
            let secs512 = plan_region_with_output_dims(&req512).unwrap().plan_seconds().unwrap().unwrap();
            assert!(secs512 > secs64, "recomputed N2=512 ({secs512}) must cost > N2=64 ({secs64})");
        }

        // 2. `RowReduce(RmsNorm) -> Gemm` plan + certified compile.
        {
            let dag = fused_dag_2stage(
                vec![slot(ScalarDType::Bf16, &[128, 64]), slot(ScalarDType::Bf16, &[64]), slot(ScalarDType::Bf16, &[64, 64])],
                vec![128, 64],
                vec![
                    FusedStage {
                        kind: FusedStageKind::RowReduce {
                            mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() },
                            has_weight: true,
                        },
                        operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)],
                        result_dtypes: vec![ScalarDType::Bf16],
                        result_shapes: vec![vec![128, 64]],
                    },
                    gemm_stage_2d(128, 64, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            let req = make_req(
                b300,
                &dag,
                vec![td(Dtype::Bf16, &[128, 64]), td(Dtype::Bf16, &[64]), td(Dtype::Bf16, &[64, 64])],
                vec![td(Dtype::F32, &[128, 64])],
            );
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("RowReduce(RmsNorm)->Gemm must admit");
            };
            assert_eq!(compile_planned(&req, &plan).launches.len(), 1);
        }

        // 3. `Attention -> Gemm` plan + certified compile.
        {
            let dag = fused_dag_2stage(
                vec![
                    slot(ScalarDType::Bf16, &[64, 64]),
                    slot(ScalarDType::Bf16, &[64, 64]),
                    slot(ScalarDType::Bf16, &[64, 64]),
                    slot(ScalarDType::Bf16, &[64, 64]),
                ],
                vec![64, 64],
                vec![
                    FusedStage {
                        kind: FusedStageKind::Attention {
                            heads_q: 1, heads_kv: 1, head_dim: 64, value_dim: 64,
                            scale_bits: 0.125f32.to_bits(), causal: false, softcap_bits: 0,
                            window_left: None, window_right: None,
                            has_bias: false, has_mask: false, has_sinks: false, has_seg_ids: false, bshd: false,
                        },
                        operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2)],
                        result_dtypes: vec![ScalarDType::Bf16],
                        result_shapes: vec![vec![64, 64]],
                    },
                    gemm_stage_2d(64, 64, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(3), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            let req = make_req(
                b300,
                &dag,
                vec![td(Dtype::Bf16, &[64, 64]); 4],
                vec![td(Dtype::F32, &[64, 64])],
            );
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("Attention->Gemm must admit");
            };
            assert_eq!(describe_plan_bytes(&plan.backend_config).unwrap().family, "attention");
            assert_eq!(compile_planned(&req, &plan).launches.len(), 1);
        }

        // 4. `Recurrence(ChunkO) -> Gemm` plans, compiles to 1 certified launch, and unsupported delta_rule/malformed hex decline cleanly.
        {
            let rec_dag = fused_dag_2stage(
                vec![
                    slot(ScalarDType::Bf16, &[128, 64]),
                    slot(ScalarDType::Bf16, &[128, 64]),
                    slot(ScalarDType::Bf16, &[128, 64]),
                    slot(ScalarDType::F32, &[128]),
                    slot(ScalarDType::Bf16, &[64, 64]),
                ],
                vec![128, 64],
                vec![
                    FusedStage {
                        kind: FusedStageKind::Recurrence {
                            kind: FusedRecurrenceKind::ChunkO, chunk_size: 64, heads: 1,
                            head_dim: 64, value_dim: 64, decay_kind: FusedDecayKind::PerHead, delta_rule: false,
                        },
                        operands: vec![
                            FusedValueRef::ExternalInput(0),
                            FusedValueRef::ExternalInput(1),
                            FusedValueRef::ExternalInput(2),
                            FusedValueRef::ExternalInput(3),
                        ],
                        result_dtypes: vec![ScalarDType::Bf16],
                        result_shapes: vec![vec![128, 64]],
                    },
                    gemm_stage_2d(128, 64, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(4), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            let req = make_req(
                b300,
                &rec_dag,
                vec![
                    td(Dtype::Bf16, &[128, 64]),
                    td(Dtype::Bf16, &[128, 64]),
                    td(Dtype::Bf16, &[128, 64]),
                    td(Dtype::F32, &[128]),
                    td(Dtype::Bf16, &[64, 64]),
                ],
                vec![td(Dtype::F32, &[128, 64])],
            );
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("Recurrence(ChunkO)->Gemm must admit");
            };
            assert_eq!(describe_plan_bytes(&plan.backend_config).unwrap().family, "recurrence");
            assert_eq!(compile_planned(&req, &plan).launches.len(), 1);

            let mut delta_dag = rec_dag;
            if let FusedStageKind::Recurrence { delta_rule, .. } = &mut delta_dag.stages[0].kind {
                *delta_rule = true;
            }
            let delta_req = make_req(b300, &delta_dag, req.operands.clone(), req.results.clone());
            assert!(matches!(plan_region(&delta_req).unwrap(), PlanOutcome::Declined(_)));

            let bad_req = RegionPlanRequest {
                attrs: vec![("dag_hex".into(), AttrValue::Str("zzzz".into()))],
                ..req
            };
            assert!(matches!(plan_region(&bad_req).unwrap(), PlanOutcome::Declined(_)));
        }
    }
}
