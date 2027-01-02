//! Stage 5 & Stage 6 unified lowering for arbitrary cross-template Tile-Graph fusions
//! (`rime.tiled_fused`, `#![forbid(unsafe_code)]`).
//!
//! Decodes a canonical `"RTFD"` [`TiledFusedDag`] carried in the `dag_hex` attribute, builds
//! ONE certified [`TiledProgram`] via [`rime_schedule::fused_dag::build_tiled_fused_program`],
//! lowers it via [`rime_ptx::codegen::cute::lower_tiled_schedule`], prices it honestly with
//! `rime_facts::work::launch_seconds` (including CTA-grid recompute scaling), and certifies the
//! emitted PTX/CUBIN through [`rime_ptx::codegen::certify::certify_kernel`].

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;
#[cfg(not(miri))]
use std::sync::LazyLock;

use rime_canon::framing::blake3_domain;
use rime_facts::TargetSm;
use rime_fusion::tiled_fused::{decode_dag_hex, target_capabilities_for};
#[cfg(not(miri))]
use rime_ptx::codegen::cache::Cache;
use rime_ptx::codegen::certify::{EmitError, certify_kernel};
use rime_ptx::codegen::cute::{CopyExecKind, LoweredSchedule, ProductExecKind, TiledLaunch, lower_tiled_schedule_with};
use rime_ptx::codegen::inst::PtxStmt;
use rime_ptx::codegen::legalize::{LegalizedIsaPlan, NvidiaTargetFacts};
use rime_ptx::codegen::ratchet::Emitter;
use rime_schedule::fused_dag::{
    BridgePlacement, FusedStageKind, TiledFusedDag, build_tiled_fused_program,
};
use rime_schedule::ir::{MemorySpace, ScalarDType, ScheduleOp, TensorView};
use rime_schedule::tile_graph::{DrainMode, ReduceKind, TileOpAttachment, TiledProgram};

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

/// The entry of `dag`'s kernel: the DAG's digest, and whether it launches dependents programmatically, whose PTX differs.
fn kernel_symbol_for_dag(dag: &TiledFusedDag, uses_pdl: bool) -> String {
    let digest = blake3_domain(b"rime.tiled_fused.sym.v1", &dag.encode());
    let mut hex = String::with_capacity(12);
    for &b in &digest[..6] {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    format!("rime_tiled_fused_{hex}{}", if uses_pdl { "_pdl" } else { "" })
}

#[cfg(not(miri))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LoweredCacheKey {
    dag_digest: [u8; 32],
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
    uses_pdl: bool,
}

type LoweredTiledFused = Arc<(TiledProgram, LoweredSchedule)>;

#[cfg(not(miri))]
static LOWERED_CACHE: LazyLock<Cache<LoweredCacheKey, LoweredTiledFused, ()>> =
    LazyLock::new(|| Cache::with_capacity(256));

/// Shared schedule-build + PTX-lowering step cached across plan and compile so one `TiledFusedDag`
/// is lowered once per target instead of twice.
fn build_and_lower_tiled_fused(
    dag: &TiledFusedDag,
    facts: NvidiaTargetFacts,
    uses_pdl: bool,
) -> Result<LoweredTiledFused, String> {
    let build = || -> Result<LoweredTiledFused, String> {
        let caps = target_capabilities_for(facts)
            .ok_or_else(|| format!("target capabilities unavailable for {}", facts.target_sm))?;
        let sym = kernel_symbol_for_dag(dag, uses_pdl);
        let prog = build_tiled_fused_program(&sym, dag, &caps).map_err(|e| format!("{e:?}"))?;
        let lowered = lower_tiled_schedule_with(&prog, facts.target_sm, TiledLaunch { dynamic_work: None, uses_pdl })
            .map_err(|e| format!("lower failed: {e:?}"))?;
        for (i, op) in prog.schedule.ops.iter().enumerate() {
            if matches!(op, ScheduleOp::Product { .. }) && !lowered.product_exec_kinds.contains_key(&i)
                || matches!(op, ScheduleOp::AsyncCopy { .. }) && !lowered.copy_exec_kinds.contains_key(&i)
            {
                return Err(format!("missing physical execution record for operation {i}"));
            }
        }
        Ok(Arc::new((prog, lowered)))
    };
    #[cfg(not(miri))]
    {
        let cache_key = LoweredCacheKey {
            dag_digest: blake3_domain(b"rime.xla.tiled_fused.lower.v1", &dag.encode()),
            target_sm: facts.target_sm,
            max_smem_bytes: facts.max_smem_bytes,
            sm_count: facts.multiprocessors,
            uses_pdl,
        };
        LOWERED_CACHE.get_or_try_build(cache_key, build)
    }
    #[cfg(miri)]
    {
        build()
    }
}

fn attention_logical_pairs(
    seq_q: f64,
    seq_kv: f64,
    causal: bool,
    window_left: Option<u32>,
    window_right: Option<u32>,
) -> f64 {
    let causal_pairs = |q: f64| {
        let tri = q.min(seq_kv);
        tri * (tri + 1.0) / 2.0 + (q - tri) * seq_kv
    };
    if causal {
        match window_left {
            Some(wl) => {
                let win = f64::from(wl) + 1.0;
                (causal_pairs(seq_q) - causal_pairs((seq_q - win).max(0.0))).max(0.0)
            }
            None => causal_pairs(seq_q),
        }
    } else if window_left.is_some() || window_right.is_some() {
        let wl = window_left.map_or(seq_kv, |w| f64::from(w) + 1.0);
        let wr = window_right.map_or(seq_kv, f64::from);
        (seq_q * (wl + wr).min(seq_kv)).min(seq_q * seq_kv)
    } else {
        seq_q * seq_kv
    }
}

fn resolve_value_dtype(dag: &TiledFusedDag, val: rime_schedule::fused_dag::FusedValueRef) -> Option<ScalarDType> {
    match val {
        rime_schedule::fused_dag::FusedValueRef::ExternalInput(i) => {
            dag.inputs.get(i as usize).map(|s| s.dtype)
        }
        rime_schedule::fused_dag::FusedValueRef::StageOutput { stage, output } => dag
            .stages
            .get(stage as usize)
            .and_then(|p| p.result_dtypes.get(output as usize).copied()),
    }
}

/// Returns total logical `(bf16_f16_flops, fp8_flops, tf32_flops)` across every stage in `dag`
/// (excluding per-CTA grid recomputation and masked padding, used for exact `model_flops`
/// accounting). Resolves operand dtypes against the full `dag` and its bridges.
pub fn dag_flops(dag: &TiledFusedDag) -> (f64, f64, f64) {
    let (mut std_flops, mut fp8_flops, mut tf32_flops) = (0.0f64, 0.0f64, 0.0f64);
    for (st_idx, st) in dag.stages.iter().enumerate() {
        match &st.kind {
            FusedStageKind::Gemm { m, n, k, batch, .. } => {
                let fl = 2.0 * (*batch as f64) * (*m as f64) * (*n as f64) * (*k as f64);
                let in_dt = dag
                    .bridges
                    .iter()
                    .find(|b| b.consumer_stage == st_idx as u32 && b.consumer_operand == 0)
                    .map(|b| b.handoff_dtype)
                    .or_else(|| st.operands.first().and_then(|&r| resolve_value_dtype(dag, r)));
                match in_dt {
                    Some(ScalarDType::F8E4M3 | ScalarDType::F8E5M2) => fp8_flops += fl,
                    Some(ScalarDType::F32) => tf32_flops += fl,
                    _ => std_flops += fl,
                }
            }
            FusedStageKind::Attention {
                heads_q,
                head_dim,
                value_dim,
                causal,
                window_left,
                window_right,
                bshd,
                ..
            } => {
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
                    let pairs = batch
                        * f64::from(*heads_q)
                        * attention_logical_pairs(seq_q, seq_kv, *causal, *window_left, *window_right);
                    std_flops += 2.0 * pairs * f64::from(*head_dim + *value_dim);
                }
            }
            FusedStageKind::Recurrence {
                chunk_size,
                heads_v,
                head_dim,
                value_dim,
                whole,
                ..
            } => {
                if let Some(sh) = st.result_shapes.first() {
                    let elems: u64 = sh.iter().copied().product();
                    let denom = u64::from(*heads_v).max(1).saturating_mul(u64::from(*value_dim).max(1));
                    let tokens = elems / denom;
                    let hv = f64::from(*heads_v);
                    let dk = f64::from(*head_dim);
                    let dv = f64::from(*value_dim);
                    let c = f64::from(*chunk_size);
                    // ChunkO: `Q @ H` (`2*T*Hv*Dk*Dv`) + causal `Q @ K^T` (`T*Hv*C*Dk`) + `S @ V` (`T*Hv*C*Dv`).
                    let qh_sv = (tokens as f64) * hv * (2.0 * dk * dv + c * dv);
                    let qk = (tokens as f64) * hv * c * dk;
                    if *whole {
                        tf32_flops += qh_sv;
                        std_flops += qk;
                    } else {
                        std_flops += qh_sv + qk;
                    }
                }
            }
            FusedStageKind::RowReduce { .. } | FusedStageKind::Elementwise { .. } => {}
        }
    }
    (std_flops, fp8_flops, tf32_flops)
}

#[derive(Debug, Clone, Default)]
struct ScheduledWorkSummary {
    std_flops: f64,
    fp8_flops: f64,
    tf32_flops: f64,
    fused_multiply_adds: f64,
    integer_operations: f64,
    operations: f64,
    exponentials: f64,
    conversions: f64,
    shuffles: f64,
    device_bytes: f64,
    l2_bytes: f64,
    shared_bytes: f64,
    global_reductions: f64,
    chain: rime_facts::work::Chain,
}

fn hook_has_sfu(hook: &str) -> bool {
    use rime_ptx::codegen::hooks::{Binary, Node, Program, Unary};
    Program::parse(hook).is_ok_and(|p| {
        p.nodes().iter().any(|n| {
            matches!(
                n,
                Node::Unary(
                    Unary::Exp
                        | Unary::Exp2
                        | Unary::Log
                        | Unary::Log2
                        | Unary::Sqrt
                        | Unary::Rsqrt
                        | Unary::Recip
                        | Unary::Tanh
                        | Unary::Sigmoid
                        | Unary::Silu
                        | Unary::GeluTanh
                        | Unary::Erf,
                    _,
                ) | Node::Binary(Binary::Div, _, _)
            )
        })
    })
}

/// Price the emitted instructions in their physical tile domains.
/// Availability of the required execution records is checked at lowering.
fn scheduled_work(
    dag: &TiledFusedDag,
    prog: &TiledProgram,
    lowered: &LoweredSchedule,
    facts: NvidiaTargetFacts,
) -> Option<ScheduledWorkSummary> {
    let grid = prog.schedule.grid;
    let programs = f64::from(grid[0].max(1)) * f64::from(grid[1].max(1)) * f64::from(grid[2].max(1));
    let threads_f = f64::from(
        prog.schedule
            .block
            .iter()
            .copied()
            .fold(1u32, u32::saturating_mul)
            .max(32),
    );
    let views: HashMap<u32, &TensorView> = prog.schedule.views.iter().map(|v| (v.id, v)).collect();
    let maps: HashMap<_, _> = prog.tile_maps.iter().map(|m| (m.view_id, &m.global_shape)).collect();
    let mut traffic = HashMap::new();
    for view in prog.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem) {
        let global = maps.get(&view.id).copied().unwrap_or(&view.shape);
        let bytes = rime_ptx::codegen::cost::tiled_transfer_bytes(view, global)?;
        traffic.insert(view.id, bytes as f64);
    }
    let pinned = rime_facts::quote::sku_of(facts.target_sm)
        .and_then(rime_facts::catalog::pinned_facts_for);
    let clock = pinned.and_then(|_| rime_facts::catalog::target_for_sm(facts.target_sm).ok())
        .and_then(|spec| spec.loaded_clock_hz());
    let latency = |cycles: Option<u32>| cycles.zip(clock).map(|(n, hz)| f64::from(n) / hz);
    let smem_latency = latency(pinned.and_then(|p| p.smem_latency));
    let l2_latency = latency(pinned.and_then(|p| p.l2_near_hit_latency));

    let mut loop_stack: Vec<u64> = Vec::new();
    let mut loop_mult = 1.0f64;
    let mut in_async_batch = false;
    let mut summary = ScheduledWorkSummary::default();

    let view_elems = |vid: u32| -> f64 {
        views
            .get(&vid)
            .map_or(0.0, |v| v.shape.iter().copied().product::<u64>() as f64)
    };
    let space_view_bytes = |vid: u32, space: MemorySpace| -> Option<f64> {
        views
            .get(&vid)
            .filter(|v| v.space == space)
            .map(|v| v.bytes() as f64)
    };
    let charge_view = |summary: &mut ScheduledWorkSummary, vid: u32, mult: f64, scale: f64| {
        if views[&vid].space == MemorySpace::Gmem {
            summary.l2_bytes += scale * traffic[&vid] * mult * programs;
        } else if let Some(b) = space_view_bytes(vid, MemorySpace::Smem) {
            summary.shared_bytes += scale * b * mult * programs;
        }
    };

    for (op_idx, op) in prog.schedule.ops.iter().enumerate() {
        match op {
            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                in_async_batch = false;
                loop_stack.push(*trip_count_hint);
                loop_mult *= *trip_count_hint as f64;
            }
            ScheduleOp::LoopEnd { .. } => {
                in_async_batch = false;
                let _ = loop_stack.pop();
                loop_mult = loop_stack.iter().fold(1.0f64, |acc, &t| acc * (t as f64));
            }
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, .. } => {
                in_async_batch = false;
                let mf = f64::from(*m);
                let nf = f64::from(*n);
                let kf = f64::from(*k);
                let lhs_dt = views[lhs].dtype;
                let rhs_dt = views[rhs].dtype;
                let exec_kind = lowered.product_exec_kinds[&op_idx];
                match exec_kind {
                    ProductExecKind::ScalarFma => {
                        // `cute/schedule.rs` lowered this product via scalar `fma.rn.f32` loops
                        // (CUDA cores, never TF32 or tensor cores).
                        let fmas = mf * nf * kf * loop_mult * programs;
                        summary.fused_multiply_adds += fmas;
                        let elem_b = (lhs_dt.byte_size_of(1) + rhs_dt.byte_size_of(1)) as f64;
                        summary.shared_bytes += elem_b * mf * nf * kf * loop_mult * programs;
                        summary.chain.barriers += loop_mult;
                    }
                    ProductExecKind::Tcgen05OrWgmma => {
                        let fl = 2.0 * mf * nf * kf * loop_mult * programs;
                        match lhs_dt {
                            ScalarDType::F8E4M3 | ScalarDType::F8E5M2 => {
                                summary.fp8_flops += fl;
                            }
                            _ => summary.std_flops += fl,
                        }
                        let k_steps = (kf / 16.0).max(1.0) * loop_mult;
                        summary.chain.products += k_steps;
                        summary.chain.columns += (nf / 8.0).max(1.0) * k_steps;
                    }
                    ProductExecKind::MmaSync => {
                        let fl = 2.0 * mf * nf * kf * loop_mult * programs;
                        match lhs_dt {
                            ScalarDType::F8E4M3 | ScalarDType::F8E5M2 => {
                                summary.fp8_flops += fl;
                            }
                            _ => summary.std_flops += fl,
                        }
                        // Legacy warp-level `mma.sync` on SMEM tiles (unpipelined vs tcgen05/wgmma):
                        // account for per-MMA latency, ldmatrix/addressing overhead, and SMEM drain.
                        let mma_count = (mf / 16.0).ceil().max(1.0)
                            * (nf / 8.0).ceil().max(1.0)
                            * (kf / 16.0).ceil().max(1.0)
                            * loop_mult;
                        summary.chain.mma_products += mma_count;
                        summary.chain.mma_columns += mma_count * 8.0;
                        summary.operations += (mf * nf * kf / 16.0) * loop_mult * programs;
                        summary.chain.barriers += loop_mult;
                    }
                }
                if exec_kind != ProductExecKind::ScalarFma {
                    charge_view(&mut summary, *lhs, loop_mult, 1.0);
                    charge_view(&mut summary, *rhs, loop_mult, 1.0);
                }
                charge_view(&mut summary, *acc, loop_mult, 1.0);
            }
            ScheduleOp::AsyncCopy { src, dst, bytes, ring, .. } => {
                let tile_b = *bytes as f64;
                let src_space = views.get(src).map(|v| v.space);
                let dst_space = views.get(dst).map(|v| v.space);
                if let Some(sp) = src_space {
                    match sp {
                        MemorySpace::Gmem => summary.l2_bytes += traffic[src] * loop_mult * programs,
                        MemorySpace::Smem => summary.shared_bytes += tile_b * loop_mult * programs,
                        _ => {}
                    }
                }
                let is_reduce_add = matches!(
                    prog.op_attachment(op_idx),
                    Some(TileOpAttachment::Drain(DrainMode::ReduceAdd))
                );
                if let Some(sp) = dst_space {
                    let rmw = if is_reduce_add { 2.0 } else { 1.0 };
                    match sp {
                        MemorySpace::Gmem => summary.l2_bytes += rmw * traffic[dst] * loop_mult * programs,
                        MemorySpace::Smem => summary.shared_bytes += rmw * tile_b * loop_mult * programs,
                        _ => {}
                    }
                }
                let copy_kind = lowered.copy_exec_kinds[&op_idx];
                match copy_kind {
                    CopyExecKind::HardwareAsync => {
                        if src_space == Some(MemorySpace::Gmem) {
                            if ring.is_none() {
                                // `cute/schedule.rs` coalesces consecutive unringed `Gmem -> Smem`
                                // `cp.async` copies into one shared wait group (`pending_unringed_cp`).
                                if !in_async_batch {
                                    summary.chain.copies += loop_mult;
                                    in_async_batch = true;
                                }
                                summary.chain.copy_bytes += tile_b * loop_mult;
                            } else {
                                in_async_batch = false;
                                summary.chain.copies += loop_mult;
                                summary.chain.copy_bytes += tile_b * loop_mult;
                            }
                        }
                        if dst_space == Some(MemorySpace::Gmem) {
                            in_async_batch = false;
                            summary.chain.stores += loop_mult;
                            summary.chain.store_bytes += tile_b * loop_mult;
                        }
                    }
                    CopyExecKind::VectorizedTmem => {
                        in_async_batch = false;
                        if dst_space == Some(MemorySpace::Gmem) {
                            summary.chain.stores += loop_mult;
                            summary.chain.store_bytes += tile_b * loop_mult;
                        }
                    }
                    CopyExecKind::ElementReduceAdd => {
                        in_async_batch = false;
                        summary.chain.reduced_stores += loop_mult;
                        summary.chain.reduced_store_bytes += tile_b * loop_mult;
                        let iters = ((tile_b / 4.0) / threads_f).ceil() * loop_mult;
                        summary.operations += (tile_b / 4.0) * loop_mult * programs;
                        summary.global_reductions += (tile_b / 128.0).ceil() * loop_mult * programs;
                        if let Some(latency) = smem_latency { summary.chain.seconds += iters * latency; }
                    }
                    CopyExecKind::ByteLoop { with_div_rem } => {
                        // Scalar 1-byte/iteration `ld.u8 -> st.u8` fallback loop (`ILP = 1` per
                        // thread, optional `div.u32`+`rem.u32` per byte for mapped views).
                        in_async_batch = false;
                        let iters = (tile_b / threads_f).ceil() * loop_mult;
                        let from_global = src_space == Some(MemorySpace::Gmem);
                        if let Some(latency) = if from_global { l2_latency } else { smem_latency } {
                            summary.chain.seconds += iters * latency;
                        } else if from_global {
                            // The catalog copy chain prices targets without pinned L2 cycles.
                            summary.chain.copies += iters;
                            summary.chain.copy_bytes += tile_b * loop_mult;
                        }
                        summary.operations += 4.0 * tile_b * loop_mult * programs;
                        if with_div_rem {
                            summary.integer_operations += 24.0 * tile_b * loop_mult * programs;
                        }
                        summary.chain.barriers += loop_mult;
                    }
                }
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                in_async_batch = false;
                let out_elems = view_elems(*output);
                let out_dt = views.get(output).map(|v| v.dtype);
                let mut has_cvt = false;
                for &inp in inputs {
                    charge_view(&mut summary, inp, loop_mult, 1.0);
                    if views.get(&inp).map(|v| v.dtype) != out_dt {
                        has_cvt = true;
                    }
                }
                charge_view(&mut summary, *output, loop_mult, 1.0);
                summary.operations += out_elems * loop_mult * programs;
                if has_cvt {
                    summary.conversions += out_elems * loop_mult * programs;
                }
                let ew_iters = (out_elems / threads_f).ceil() * loop_mult;
                if let Some(TileOpAttachment::Hook { program_canonical }) = prog.op_attachment(op_idx)
                    && hook_has_sfu(program_canonical)
                {
                    summary.exponentials += out_elems * loop_mult * programs;
                }
                if let Some(latency) = smem_latency { summary.chain.seconds += ew_iters * latency; }
                summary.chain.barriers += loop_mult;
            }
            ScheduleOp::Reduce { src, dst, .. } => {
                in_async_batch = false;
                let src_elems = view_elems(*src);
                charge_view(&mut summary, *src, loop_mult, 1.0);
                charge_view(&mut summary, *dst, loop_mult, 1.0);
                // Charge warp/SMEM reduction scratch traffic, shuffles, and SFU normalization ops.
                if let Some(v) = views.get(src) {
                    summary.shared_bytes += 2.0 * (v.bytes() as f64) * loop_mult * programs;
                }
                summary.operations += src_elems * loop_mult * programs;
                summary.shuffles += (src_elems * 5.0 / 32.0) * loop_mult * programs;
                let rows = views[src].shape[0] as f64;
                let transcendental = match prog.op_attachment(op_idx) {
                    Some(TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax { .. }
                        | ReduceKind::ChunkDecay { .. })) => src_elems,
                    Some(TileOpAttachment::Reduce(ReduceKind::FlashSoftmaxFinalize { .. }
                        | ReduceKind::RmsNorm { .. })) => rows,
                    _ => 0.0,
                };
                summary.exponentials += transcendental * loop_mult * programs;
                summary.chain.barriers += 2.0 * loop_mult;
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                in_async_batch = false;
                let out_elems = view_elems(*output).max(view_elems(*input));
                charge_view(&mut summary, *state, loop_mult, 2.0);
                charge_view(&mut summary, *input, loop_mult, 1.0);
                charge_view(&mut summary, *output, loop_mult, 1.0);
                summary.operations += out_elems * loop_mult * programs;
                summary.chain.barriers += loop_mult;
            }
            ScheduleOp::BarrierWait { .. } => {
                in_async_batch = false;
                summary.chain.barriers += loop_mult;
            }
            ScheduleOp::GenericStore { dst, .. } => {
                in_async_batch = false;
                charge_view(&mut summary, *dst, loop_mult, 1.0);
                if let Some(b) = space_view_bytes(*dst, MemorySpace::Gmem) {
                    summary.chain.stores += loop_mult;
                    summary.chain.store_bytes += b * loop_mult;
                }
            }
            _ => {}
        }
    }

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
    summary.device_bytes = external_bytes as f64;
    summary.l2_bytes = summary.l2_bytes.max(summary.device_bytes);
    Some(summary)
}

/// Returns `(model_flops, hardware_flops)` for a planned `Stage4TiledFusedPlan`, separating
/// logical DAG FLOPs (`dag_flops`) from actual scheduled hardware FLOPs (`scheduled_work`, which
/// includes grid-replicated producer tiles and full KV loop iterations).
pub fn tiled_fused_flops(plan: &Stage4TiledFusedPlan) -> Result<(f64, f64), XlaError> {
    let (ms, mf8, mt32) = dag_flops(&plan.dag);
    let model_flops = ms + mf8 + mt32;
    let facts = device_facts(plan.target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(|reason| emission_failure(COMPOSITE_TILED_FUSED, EmitError::Internal(reason)))?;
    let built = build_and_lower_tiled_fused(&plan.dag, facts, plan.uses_pdl)
        .map_err(|reason| emission_failure(COMPOSITE_TILED_FUSED, EmitError::Internal(reason)))?;
    let sw = scheduled_work(&plan.dag, &built.0, &built.1, facts)
        .ok_or_else(|| XlaError::Wire("tile transfer extent overflow".into()))?;
    let hardware_flops =
        sw.std_flops + sw.fp8_flops + sw.tf32_flops + 2.0 * sw.fused_multiply_adds;
    Ok((model_flops, hardware_flops))
}

/// Prices a lowered `TiledFusedDag` on `facts` via CM02 GBDT-calibrated
/// [`rime_ptx::codegen::cost::calibrated_launch_seconds`], walking the actual scheduled views,
/// loops, and lowered PTX instruction mix (`profile`). Returns `None` when calibration is
/// unavailable (never silently falling back to uncalibrated analytic seconds).
fn estimate_tiled_fused_seconds(
    dag: &TiledFusedDag,
    prog: &TiledProgram,
    lowered: &LoweredSchedule,
    facts: NvidiaTargetFacts,
) -> Option<f64> {
    let smem_bytes = lowered.smem_bytes;
    let peak_tmem_columns = lowered.peak_tmem_columns;
    let zeroed_ret_indices = &lowered.abi.zeroed_ret_indices;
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
    let hw_resident = rime_ptx::codegen::cost::attention_cta_resident(
        threads,
        smem_bytes,
        peak_tmem_columns,
        &facts,
    )
    .min(facts.resident_blocks)
    .max(1);
    let per_sm = u64::try_from(programs.max(1))
        .unwrap_or(1)
        .div_ceil(u64::from(facts.multiprocessors.max(1)));
    let resident = i64::from(hw_resident).min(i64::try_from(per_sm).unwrap_or(i64::MAX).max(1));

    let sw = scheduled_work(dag, prog, lowered, facts)?;
    let work = rime_facts::work::Work {
        flops: sw.std_flops,
        fp8_flops: sw.fp8_flops,
        tf32_flops: sw.tf32_flops,
        fused_multiply_adds: sw.fused_multiply_adds,
        integer_operations: sw.integer_operations,
        operations: sw.operations,
        exponentials: sw.exponentials,
        conversions: sw.conversions,
        shuffles: sw.shuffles,
        device_bytes: sw.device_bytes,
        l2_bytes: sw.l2_bytes,
        shared_bytes: sw.shared_bytes,
        compulsory_l2_bytes: sw.device_bytes,
        global_reductions: sw.global_reductions,
        kernels: 1.0,
        chains: vec![sw.chain],
        ..rime_facts::work::Work::default()
    };
    let family = if dag.stages.iter().any(|s| matches!(s.kind, FusedStageKind::Attention { .. })) {
        "attention"
    } else if dag.stages.iter().any(|s| matches!(s.kind, FusedStageKind::Recurrence { .. })) {
        "recurrence"
    } else {
        "gemm"
    };
    let clear_bytes: Vec<u64> = zeroed_ret_indices
        .iter()
        .filter_map(|&ret_idx| dag.outputs.get(usize::from(ret_idx)))
        .map(|slot| slot.dtype.byte_size_of(slot.shape.iter().copied().product::<u64>()))
        .collect();
    rime_ptx::codegen::cost::calibrated_launch_seconds(
        &facts,
        family,
        work,
        (programs, resident, threads, smem_bytes),
        &clear_bytes,
    )
    .ok()
    .filter(|secs| secs.is_finite() && *secs >= 0.0)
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
    let deterministic = attrs.take_bool("deterministic", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    if let Err(why) = attrs.ensure_empty() {
        return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: {why}")));
    }
    if dag_hex.is_empty() {
        return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: missing dag_hex")));
    }
    let dag = match decode_dag_hex(dag_hex) {
        Ok(d) => d,
        Err(why) => return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: invalid dag_hex: {why}"))),
    };
    if deterministic
        && dag.bridges.iter().any(|b| b.placement == BridgePlacement::ReduceAcrossGrid)
    {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: deterministic mode declines unordered ReduceAcrossGrid atomics"
        )));
    }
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
    let built = match build_and_lower_tiled_fused(&dag, facts, uses_pdl) {
        Ok(b) => b,
        Err(why) => return Ok(PlanResult::declined(format!("{COMPOSITE_TILED_FUSED}: {why}"))),
    };
    let (prog, lowered) = (&built.0, &built.1);
    if deterministic
        && lowered.kernel.body.stmts().is_ok_and(|stmts| {
            stmts
                .iter()
                .any(|s| matches!(s, PtxStmt::Op { inst, .. } if inst.is_unordered_float_atomic()))
        })
    {
        return Ok(PlanResult::declined(format!(
            "{COMPOSITE_TILED_FUSED}: deterministic mode declines unordered floating-point atomics"
        )));
    }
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
    let secs = estimate_tiled_fused_seconds(&plan.dag, prog, lowered, facts);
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
    let built = build_and_lower_tiled_fused(&plan.dag, facts, plan.uses_pdl)
        .map_err(|reason| emission_failure(COMPOSITE_TILED_FUSED, EmitError::Internal(reason)))?;
    let (prog, lowered) = (&built.0, &built.1);
    let warp_group_threads = if facts.supports_pingpong { 128 } else { 32 };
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
        lowered.kernel.clone(),
        lowered.abi.clone(),
    )
    .map_err(|err| emission_failure(COMPOSITE_TILED_FUSED, emit_reason(err)))?;
    finalize_stage4_compile(req, target_sm, emitted, &[], plan.uses_pdl, COMPOSITE_TILED_FUSED)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use rime_fusion::tiled_fused::encode_dag_hex;
    use rime_schedule::fused_dag::{
        BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot, FusedReadout,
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
    fn streamed_intermediate_values_and_rounded_replay_match_dense_contraction() {
        use rime_ptx::codegen::numbers::{Argument, Shape, run};
        let mut dag = fused_dag_2stage(
            vec![slot(ScalarDType::Bf16,&[16,16]), slot(ScalarDType::Bf16,&[16,4096]),
                slot(ScalarDType::Bf16,&[4096,16])],
            vec![16,16],
            vec![gemm_stage_2d(16,4096,16,FusedValueRef::ExternalInput(0),FusedValueRef::ExternalInput(1),ScalarDType::Bf16),
                gemm_stage_2d(16,16,4096,FusedValueRef::StageOutput { stage: 0, output: 0 },
                    FusedValueRef::ExternalInput(2),ScalarDType::F32)],
            BridgeSpace::Auto);
        dag.outputs.push(FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 0, output: 0 },
            dtype: ScalarDType::Bf16, shape: vec![16,4096], escapes: true });
        dag.bridges[0].placement = BridgePlacement::OnChipAndMaterialize;
        let dev = DeviceTarget::B300;
        let facts = device_facts(TargetSm::Sm103a, dev.smem_per_block_optin, dev.sm_count).unwrap();
        let built = build_and_lower_tiled_fused(&dag, facts, false).unwrap();
        let (sched, code) = (&built.0.schedule, &built.1);
        let shape = Shape { grid: sched.grid, block: sched.block, cluster: sched.cluster,
            shared_bytes: code.smem_bytes, turns: 0 };
        let args: Vec<_> = ["p_arg_0","p_arg_1","p_arg_2","p_ret_0","p_ret_1"].iter().enumerate()
            .map(|(buffer,&name)| (name, Argument::Buffer { buffer, first: 0 })).collect();
        let encode = |values: Vec<f32>| values.into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>();
        let a: Vec<f32> = (0..16*16).map(|i| if i % 17 == 0 { 1.0 } else { 1.0/4096.0 }).collect();
        let w: Vec<f32> = (0..16*4096).map(|i| 1.0 + ((i / 4096 + i % 4096) % 7) as f32).collect();
        let v: Vec<f32> = (0..4096*16).map(|i| ((3*i / 16 + i%16) % 5) as f32 - 2.0).collect();
        let mut expected = Vec::new();
        let mut hidden = Vec::new();
        for row in 0..16 {
            let mut sums = [0.0f32;16];
            for j in 0..4096 {
                let dot = (0..16).map(|k| a[row*16+k]*w[k*4096+j]).sum::<f32>();
                let bits = dot.to_bits();
                let rounded = f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
                hidden.push(rounded);
                for col in 0..16 { sums[col] += rounded * v[j*16+col]; }
            }
            expected.extend(sums);
        }
        let outcome = run(code.kernel.body.stmts().unwrap(),Some("smem_sched"),shape,&args,
            vec![encode(a),encode(w),encode(v),vec![0;16*16*4],vec![0;16*4096*2]]).unwrap();
        let (words, tail) = outcome.buffers[3].as_chunks::<4>();
        assert!(tail.is_empty());
        let got: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
        assert_eq!(got,expected);
        let want = encode(hidden);
        assert_eq!(outcome.buffers[4].iter().zip(want).position(|(&got,want)| got != want), None);
    }

    #[test]
    fn streamed_projection_prices_real_strips_and_owns_escaping_tiles_once() {
        let device = DeviceTarget::B300;
        let facts = device_facts(TargetSm::Sm103a, device.smem_per_block_optin, device.sm_count).unwrap();
        let make = |n: u64, export: bool| {
            let mut dag = fused_dag_2stage(
                vec![slot(ScalarDType::Bf16,&[128,64]), slot(ScalarDType::Bf16,&[64,4096]),
                    slot(ScalarDType::Bf16,&[4096,n])], vec![128,n],
                vec![
                    gemm_stage_2d(128,4096,64,FusedValueRef::ExternalInput(0),FusedValueRef::ExternalInput(1),ScalarDType::Bf16),
                    gemm_stage_2d(128,n,4096,FusedValueRef::StageOutput { stage: 0, output: 0 },
                        FusedValueRef::ExternalInput(2),ScalarDType::F32),
                ], BridgeSpace::Auto);
            if export {
                dag.outputs.push(FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 0, output: 0 },
                    dtype: ScalarDType::Bf16, shape: vec![128,4096], escapes: true });
                dag.bridges[0].placement = BridgePlacement::OnChipAndMaterialize;
            }
            dag
        };
        for (n, export) in [(64, false), (512, false), (512, true)] {
            let dag = make(n, export);
            let mut results = vec![td(Dtype::F32, &[128,n])];
            if export { results.push(td(Dtype::Bf16, &[128,4096])); }
            let request = make_req(device, &dag, vec![td(Dtype::Bf16,&[128,64]), td(Dtype::Bf16,&[64,4096]),
                td(Dtype::Bf16,&[4096,n])], results);
            let built = build_and_lower_tiled_fused(&dag, facts, false).unwrap();
            let (program, lowered) = (&built.0, &built.1);
            assert!(lowered.smem_bytes <= device.smem_per_block_optin);
            assert_eq!(lowered.abi.arg_specs.len(), 3);
            assert_eq!(lowered.abi.ret_specs.len(), 1 + usize::from(export));
            assert!(lowered.abi.zeroed_ret_indices.is_empty());
            let physical = Stage4TiledFusedPlan {
                target_sm: facts.target_sm, max_smem_bytes: facts.max_smem_bytes, sm_count: facts.multiprocessors,
                dag: dag.clone(), uses_pdl: false,
            };
            let (model, executed) = tiled_fused_flops(&physical).unwrap();
            assert!(executed >= model);
            if export {
                assert_eq!(program.schedule.grid[1], 1);
                assert!(!program.shared_backing_map().unwrap().is_empty());
            }
            let outcome = plan_region_with_output_dims(&request).unwrap();
            assert!(outcome.plan_seconds().unwrap().is_some_and(|s| s > 0.0));
            let PlanOutcome::Accepted(plan) = outcome.outcome else { panic!("streamed product plan") };
            assert_eq!(Stage4TiledFusedPlan::decode(&plan.backend_config).unwrap().dag, dag);
            let compiled = compile_planned(&request, &plan);
            assert_eq!(compiled.launches.len(), 1);
        }
    }

    #[test]
    fn stage4_tiled_fused_plans_compiles_prices_and_certifies_cross_template_chains() {
        let b300 = DeviceTarget::B300;
        let h100 = DeviceTarget { sm_major: 9, sm_minor: 0, sm_count: 132, ..b300 };

        // 1. `Gemm1 -> Gemm2` across Blackwell (TS TMEM) and Hopper (SMEM WGMMA) + recompute pricing monotonicity.
        let mk_gemm_chain = |m: u64, n2: u64| {
            fused_dag_2stage(
                vec![slot(ScalarDType::Bf16, &[m, 64]), slot(ScalarDType::Bf16, &[64, 64]), slot(ScalarDType::Bf16, &[64, n2])],
                vec![m, n2],
                vec![
                    gemm_stage_2d(m, 64, 64, FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), ScalarDType::Bf16),
                    gemm_stage_2d(m, n2, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2), ScalarDType::F32),
                ],
                BridgeSpace::Auto,
            )
        };

        for dev in [b300, h100] {
            let dag64 = mk_gemm_chain(128, 64);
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

            // At GPU-filling M=16384 (128+ M-tiles), N2=512 replicates producer GEMM1 8× across
            // grid[1]=8 (1024 CTAs) and must price strictly higher than N2=64 (128 CTAs).
            let dag_big64 = mk_gemm_chain(16384, 64);
            let req_big64 = make_req(
                dev,
                &dag_big64,
                vec![td(Dtype::Bf16, &[16384, 64]), td(Dtype::Bf16, &[64, 64]), td(Dtype::Bf16, &[64, 64])],
                vec![td(Dtype::F32, &[16384, 64])],
            );
            let secs_big64 = plan_region_with_output_dims(&req_big64).unwrap().plan_seconds().unwrap().unwrap();
            let dag_big512 = mk_gemm_chain(16384, 512);
            let req_big512 = make_req(
                dev,
                &dag_big512,
                vec![td(Dtype::Bf16, &[16384, 64]), td(Dtype::Bf16, &[64, 64]), td(Dtype::Bf16, &[64, 512])],
                vec![td(Dtype::F32, &[16384, 512])],
            );
            let secs_big512 = plan_region_with_output_dims(&req_big512).unwrap().plan_seconds().unwrap().unwrap();
            assert!(secs_big512 > secs_big64, "recomputed N2=512 ({secs_big512}) must cost > N2=64 ({secs_big64})");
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

            // 2b. F32 64x64 `RowReduce(RmsNorm) -> Gemm` lowers via scalar `fma.rn.f32`:
            //     must price as CUDA `fused_multiply_adds` (zero `tf32_flops`), include
            //     reduction shuffles/SFU, and describe arithmetic as `"f32"` (never `"tf32"`).
            let mut f32_dag = fused_dag_2stage(
                vec![slot(ScalarDType::F32, &[64, 64]), slot(ScalarDType::F32, &[64]), slot(ScalarDType::F32, &[64, 64])],
                vec![64, 64],
                vec![
                    FusedStage {
                        kind: FusedStageKind::RowReduce {
                            mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() },
                            has_weight: true,
                        },
                        operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)],
                        result_dtypes: vec![ScalarDType::F32],
                        result_shapes: vec![vec![64, 64]],
                    },
                    gemm_stage_2d(64, 64, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            f32_dag.bridges[0].handoff_dtype = ScalarDType::F32;
            let f32_req = make_req(
                b300,
                &f32_dag,
                vec![td(Dtype::F32, &[64, 64]), td(Dtype::F32, &[64]), td(Dtype::F32, &[64, 64])],
                vec![td(Dtype::F32, &[64, 64])],
            );
            let PlanOutcome::Accepted(f32_plan) = plan_region(&f32_req).unwrap() else {
                panic!("F32 RowReduce(RmsNorm)->Gemm must admit");
            };
            let desc = crate::compile::describe_plan_bytes(&f32_plan.backend_config)
                .expect("describe f32 tiled_fused");
            assert_eq!(desc.arithmetic, Some("f32"), "scalar F32 tiled_fused must not be labeled tf32");
            let b300_facts = device_facts(TargetSm::Sm103a, b300.smem_per_block_optin, b300.sm_count).unwrap();
            let built_f32 = build_and_lower_tiled_fused(&f32_dag, b300_facts, false).unwrap();
            assert!(
                built_f32.1.product_exec_kinds.values().all(|&k| k == ProductExecKind::ScalarFma),
                "F32 RowReduce->Gemm must record ScalarFma per product: {:?}",
                built_f32.1.product_exec_kinds
            );
            let sw_f32 = scheduled_work(&f32_dag, &built_f32.0, &built_f32.1, b300_facts).unwrap();
            assert_eq!(sw_f32.tf32_flops, 0.0, "scalar F32 product must never charge tf32_flops");
            assert!(sw_f32.fused_multiply_adds > 0.0 && sw_f32.shuffles > 0.0 && sw_f32.exponentials > 0.0);

            // 2c. Mixed tensor-core + scalar-FMA chain witness: BF16 attention (`Sq=64, Skv=40, D=64`)
            //     + projection (`W_o [64, 64]`) where QK (`K=64`) and projection (`K=64`) use tensor
            //     cores while PV (`K=40`, `40 % 16 != 0`) falls back to scalar `fma.rn.f32`:
            //     per-op `product_exec_kinds` must price QK/proj as tensor FLOPs and PV strictly
            //     as scalar `fused_multiply_adds` (never mispricing PV as tensor FLOPs).
            let mut mix_dag = fused_dag_2stage(
                vec![
                    slot(ScalarDType::Bf16, &[1, 1, 64, 64]),
                    slot(ScalarDType::Bf16, &[1, 1, 40, 64]),
                    slot(ScalarDType::Bf16, &[1, 1, 40, 64]),
                    slot(ScalarDType::Bf16, &[64, 64]),
                ],
                vec![64, 64],
                vec![
                    FusedStage {
                        kind: FusedStageKind::Attention {
                            causal: false,
                            softcap_bits: 0,
                            window_left: None,
                            window_right: None,
                            has_bias: false,
                            has_mask: false,
                            has_sinks: false,
                            has_seg_ids: false,
                            bshd: false,
                            lse_log2: false,
                            heads_q: 1,
                            heads_kv: 1,
                            head_dim: 64,
                            value_dim: 64,
                            scale_bits: 0.125f32.to_bits(),
                        },
                        operands: vec![
                            FusedValueRef::ExternalInput(0),
                            FusedValueRef::ExternalInput(1),
                            FusedValueRef::ExternalInput(2),
                        ],
                        result_dtypes: vec![ScalarDType::Bf16],
                        result_shapes: vec![vec![1, 1, 64, 64]],
                    },
                    gemm_stage_2d(
                        64,
                        64,
                        64,
                        FusedValueRef::StageOutput { stage: 0, output: 0 },
                        FusedValueRef::ExternalInput(3),
                        ScalarDType::F32,
                    ),
                ],
                BridgeSpace::Smem,
            );
            mix_dag.bridges[0].placement = BridgePlacement::OnChipOnly;
            let built_mix = build_and_lower_tiled_fused(&mix_dag, b300_facts, false).unwrap();
            let has_tc = built_mix
                .1
                .product_exec_kinds
                .values()
                .any(|&k| matches!(k, ProductExecKind::Tcgen05OrWgmma | ProductExecKind::MmaSync));
            let has_scalar = built_mix
                .1
                .product_exec_kinds
                .values()
                .any(|&k| k == ProductExecKind::ScalarFma);
            assert!(
                has_tc && has_scalar,
                "mixed Sq=64,Skv=40,D=64 BF16 attention+proj must record both tensor-core and scalar-FMA products: {:?}",
                built_mix.1.product_exec_kinds
            );
            let sw_mix = scheduled_work(&mix_dag, &built_mix.0, &built_mix.1, b300_facts).unwrap();
            let want_pv_fmas = 64.0 * 64.0 * 40.0;
            let want_tc_flops = 2.0 * (64.0 * 40.0 * 64.0 + 64.0 * 64.0 * 64.0);
            assert!(
                (sw_mix.fused_multiply_adds - want_pv_fmas).abs() < 1e-3,
                "PV (K=40) must be priced strictly as scalar FMAs ({want_pv_fmas}), got {}",
                sw_mix.fused_multiply_adds
            );
            assert!(
                (sw_mix.std_flops - want_tc_flops).abs() < 1e-3,
                "QK + projection must be priced as tensor FLOPs ({want_tc_flops}), got {}",
                sw_mix.std_flops
            );
        }

        // 3. Production multi-head GQA causal + sliding-window + softcap `Attention -> Gemm`
        //    (BOTH BHSD and BSHD, `ReduceAdd` across heads -> `zeroed_output_indices = [0]`).
        for bshd in [false, true] {
            let q_sh: [u64; 4] = if bshd { [2, 64, 4, 64] } else { [2, 4, 64, 64] };
            let kv_sh: [u64; 4] = if bshd { [2, 64, 2, 64] } else { [2, 2, 64, 64] };
            let mut dag = fused_dag_2stage(
                vec![
                    slot(ScalarDType::Bf16, &q_sh),
                    slot(ScalarDType::Bf16, &kv_sh),
                    slot(ScalarDType::Bf16, &kv_sh),
                    slot(ScalarDType::Bf16, &[256, 64]),
                ],
                vec![128, 64],
                vec![
                    FusedStage {
                        kind: FusedStageKind::Attention {
                            heads_q: 4, heads_kv: 2, head_dim: 64, value_dim: 64,
                            scale_bits: 0.125f32.to_bits(), causal: true,
                            softcap_bits: 30.0f32.to_bits(),
                            window_left: Some(31), window_right: None,
                            has_bias: false, has_mask: false, has_sinks: false, has_seg_ids: false, bshd, lse_log2: false,
                        },
                        operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2)],
                        result_dtypes: vec![ScalarDType::Bf16],
                        result_shapes: vec![q_sh.to_vec()],
                    },
                    gemm_stage_2d(128, 64, 256, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(3), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            dag.bridges[0].placement = BridgePlacement::ReduceAcrossGrid;
            let req = make_req(
                b300,
                &dag,
                vec![td(Dtype::Bf16, &q_sh), td(Dtype::Bf16, &kv_sh), td(Dtype::Bf16, &kv_sh), td(Dtype::Bf16, &[256, 64])],
                vec![td(Dtype::F32, &[128, 64])],
            );
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("production GQA Attention->Gemm (bshd={bshd}) must admit");
            };
            assert_eq!(describe_plan_bytes(&plan.backend_config).unwrap().family, "attention");
            let comp = compile_planned(&req, &plan);
            assert_eq!(comp.launches.len(), 1);
            assert_eq!(comp.launches[0].zeroed_output_indices, vec![0], "multi-head Attention->Gemm must zero Y");

            // Its LSE escaping too (the base-2 log `rime.attention` exports, `lse_log2`), as a training step
            // keeps it for the backward pass: a second result, `[B, Hq, Sq]` in both layouts.
            let mut lse_dag = dag.clone();
            if let FusedStageKind::Attention { lse_log2, .. } = &mut lse_dag.stages[0].kind {
                *lse_log2 = true;
            }
            lse_dag.stages[0].result_dtypes.push(ScalarDType::F32);
            lse_dag.stages[0].result_shapes.push(vec![2, 4, 64]);
            lse_dag.outputs.push(FusedOutputSlot {
                source: FusedValueRef::StageOutput { stage: 0, output: 1 },
                dtype: ScalarDType::F32,
                shape: vec![2, 4, 64],
                escapes: true,
            });
            let lse_req = make_req(
                b300,
                &lse_dag,
                req.operands.clone(),
                vec![td(Dtype::F32, &[128, 64]), td(Dtype::F32, &[2, 4, 64])],
            );
            let PlanOutcome::Accepted(lse_plan) = plan_region(&lse_req).unwrap() else {
                panic!("Attention->Gemm exporting its LSE (bshd={bshd}) must admit");
            };
            let lse_comp = compile_planned(&lse_req, &lse_plan);
            assert_eq!(lse_comp.launches.len(), 1);
            assert_eq!(lse_comp.launches[0].zeroed_output_indices, vec![0], "Y alone is accumulated across heads");
        }

        // 4. Production GQA `rime.recurrence_chunk_o` (`[q, k, v_new, h_chunks, decay, W_o] -> [Y, scores, qg]`)
        //    plans, compiles to 1 certified launch with `zeroed_output_indices = [0]`, and unsupported
        //    `has_write_gate=true` / malformed hex decline cleanly.
        {
            let chunk_kind = FusedStageKind::Recurrence {
                kind: FusedRecurrenceKind::ChunkO,
                chunk_size: 64, heads_k: 2, heads_v: 4, head_dim: 64, value_dim: 64,
                decay: FusedDecayKind::PerHead, readout: FusedReadout::After, ranks: 1,
                delta_rule: true, score_tape: true, query_tape: true,
                has_write_gate: false, has_chunks: false, has_own: false,
                wide: false, whole: false, step_exponents: false,
            };
            let mut rec_dag = fused_dag_2stage(
                vec![
                    slot(ScalarDType::Bf16, &[1, 128, 2, 64]),
                    slot(ScalarDType::Bf16, &[1, 128, 2, 64]),
                    slot(ScalarDType::Bf16, &[1, 128, 4, 64]),
                    slot(ScalarDType::F32, &[1, 4, 2, 64, 64]),
                    slot(ScalarDType::F32, &[1, 128, 4]),
                    slot(ScalarDType::Bf16, &[256, 64]),
                ],
                vec![128, 64],
                vec![
                    FusedStage {
                        kind: chunk_kind,
                        operands: (0..5u32).map(FusedValueRef::ExternalInput).collect(),
                        result_dtypes: vec![ScalarDType::Bf16; 3],
                        result_shapes: vec![vec![1, 128, 4, 64]; 3],
                    },
                    gemm_stage_2d(128, 64, 256, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(5), ScalarDType::F32),
                ],
                BridgeSpace::Smem,
            );
            rec_dag.bridges[0].placement = BridgePlacement::ReduceAcrossGrid;
            for output in [1u32, 2u32] {
                rec_dag.outputs.push(FusedOutputSlot {
                    source: FusedValueRef::StageOutput { stage: 0, output },
                    dtype: ScalarDType::Bf16,
                    shape: vec![1, 128, 4, 64],
                    escapes: true,
                });
            }
            let req = make_req(
                b300,
                &rec_dag,
                vec![
                    td(Dtype::Bf16, &[1, 128, 2, 64]),
                    td(Dtype::Bf16, &[1, 128, 2, 64]),
                    td(Dtype::Bf16, &[1, 128, 4, 64]),
                    td(Dtype::F32, &[1, 4, 2, 64, 64]),
                    td(Dtype::F32, &[1, 128, 4]),
                    td(Dtype::Bf16, &[256, 64]),
                ],
                vec![
                    td(Dtype::F32, &[128, 64]),
                    td(Dtype::Bf16, &[1, 128, 4, 64]),
                    td(Dtype::Bf16, &[1, 128, 4, 64]),
                ],
            );
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("production GQA Recurrence(ChunkO)->Gemm must admit");
            };
            assert_eq!(describe_plan_bytes(&plan.backend_config).unwrap().family, "recurrence");
            let comp = compile_planned(&req, &plan);
            assert_eq!(comp.launches.len(), 1);
            assert_eq!(comp.launches[0].zeroed_output_indices, vec![0], "multi-head ChunkO->Gemm must zero Y");

            let mut det_req = req.clone();
            det_req.attrs.push(("deterministic".into(), AttrValue::Bool(true)));
            assert!(
                matches!(plan_region(&det_req).unwrap(), PlanOutcome::Declined(_)),
                "deterministic=true must decline ReduceAcrossGrid ChunkO->Gemm"
            );

            let mut gated_dag = rec_dag;
            if let FusedStageKind::Recurrence { has_write_gate, .. } = &mut gated_dag.stages[0].kind {
                *has_write_gate = true;
            }
            let gated_req = make_req(b300, &gated_dag, req.operands.clone(), req.results.clone());
            assert!(matches!(plan_region(&gated_req).unwrap(), PlanOutcome::Declined(_)));

            let bad_req = RegionPlanRequest {
                attrs: vec![("dag_hex".into(), AttrValue::Str("zzzz".into()))],
                ..req
            };
            assert!(matches!(plan_region(&bad_req).unwrap(), PlanOutcome::Declined(_)));

            // 5. `uses_pdl=true` launches dependents programmatically: the kernel waits for the grids before it
            //    and lets its dependents launch as it ends, under its own entry (its PTX differs).
            let mut pdl_req = make_req(
                b300,
                &mk_gemm_chain(128, 64),
                vec![td(Dtype::Bf16, &[128, 64]), td(Dtype::Bf16, &[64, 64]), td(Dtype::Bf16, &[64, 64])],
                vec![td(Dtype::F32, &[128, 64])],
            );
            pdl_req.attrs.push(("uses_pdl".into(), AttrValue::Bool(true)));
            let PlanOutcome::Accepted(pdl_plan) = plan_region(&pdl_req).unwrap() else {
                panic!("uses_pdl=true Gemm chain must admit");
            };
            let pdl = compile_planned(&pdl_req, &pdl_plan);
            let [pdl_launch] = &pdl.launches[..] else { panic!("one launch: {:?}", pdl.launches) };
            assert!(pdl_launch.use_pdl && pdl_launch.entry_symbol.ends_with("_pdl"), "{}", pdl_launch.entry_symbol);
            let crate::wire::CompiledKernelPayload::Ptx(ptx) = &pdl_launch.payload else {
                panic!("PTX payload");
            };
            let roles = rime_ptx::codegen::abi::ptx_entry_pdl_roles(ptx, &pdl_launch.entry_symbol);
            assert!(roles.producer && roles.consumer, "{roles:?}");

            // 6. Schedule-walked pricing + `tiled_fused_flops` accuracy:
            //    - `Gemm1(BF16) -> Gemm2(BF16 -> F32)` classifies BOTH products as BF16 (`tf32_flops == 0.0`).
            //    - Permuted `ExternalInput` order (`[W2, A, W1]`) produces identical `scheduled_work`.
            //    - Replicated `N2=512` (`gy=8`) yields `hardware_flops > model_flops` (exact 8× Gemm1).
            let facts_b300 = device_facts(TargetSm::Sm103a, b300.smem_per_block_optin, b300.sm_count).unwrap();
            let dag_ord = mk_gemm_chain(256, 512);
            let prog_ord = build_and_lower_tiled_fused(&dag_ord, facts_b300, false).unwrap();
            let sw_ord = scheduled_work(&dag_ord, &prog_ord.0, &prog_ord.1, facts_b300).unwrap();
            assert_eq!(sw_ord.tf32_flops, 0.0, "BF16 handoff into F32-output Gemm2 must never price as TF32");
            let dag_perm = fused_dag_2stage(
                vec![slot(ScalarDType::Bf16, &[64, 512]), slot(ScalarDType::Bf16, &[256, 64]), slot(ScalarDType::Bf16, &[64, 64])],
                vec![256, 512],
                vec![
                    gemm_stage_2d(256, 64, 64, FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2), ScalarDType::Bf16),
                    gemm_stage_2d(256, 512, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(0), ScalarDType::F32),
                ],
                BridgeSpace::Auto,
            );
            let prog_perm = build_and_lower_tiled_fused(&dag_perm, facts_b300, false).unwrap();
            let sw_perm = scheduled_work(&dag_perm, &prog_perm.0, &prog_perm.1, facts_b300).unwrap();
            assert_eq!(sw_ord.l2_bytes, sw_perm.l2_bytes, "scheduled_work L2 must be invariant to ExternalInput order");
            assert_eq!(sw_ord.std_flops, sw_perm.std_flops);
            let plan_rep = Stage4TiledFusedPlan {
                target_sm: TargetSm::Sm103a,
                max_smem_bytes: b300.smem_per_block_optin,
                sm_count: b300.sm_count,
                uses_pdl: false,
                dag: dag_ord,
            };
            let (m_fl, h_fl) = tiled_fused_flops(&plan_rep).unwrap();
            let want_model = 2.0 * 256.0 * 64.0 * 64.0 + 2.0 * 256.0 * 512.0 * 64.0;
            let want_hw = 8.0 * (2.0 * 256.0 * 64.0 * 64.0) + 2.0 * 256.0 * 512.0 * 64.0;
            assert_eq!(m_fl, want_model);
            assert_eq!(h_fl, want_hw);
        }
    }
}
