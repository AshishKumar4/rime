//! Stage 5.4 Specialized GEMM Emitters (`#![forbid(unsafe_code)]`), collapsed onto the shared
//! [`TiledProgram`] + [`NvidiaPtxLowerer`] pipeline:
//! - **SYRK (`emit_syrk_ptx`)**: symmetric `C[M, M] = A[M, K] @ A[M, K]^T` (+ optional `accumulate`)
//!   with single-TMA operand reuse (`shared_backing`) and upper-triangle tile skipping (`DrainMode::SymmetricMirror`).
//! - **Chained / Beside QKV GEMM (`emit_chained_gemm_ptx`)**: single-TMA shared-`X` contraction
//!   against `P >= 2` separate weights `W_0[N_0, K]..W_{P-1}[N_{P-1}, K]` into separate outputs
//!   `Y_0..Y_{P-1}` (+ optional per-output bias via `rime-hooks`).
//! - **3D Batched GEMM (`emit_batched_gemm_ptx`)**: `Y[B, M, N] = A[B, M, K] @ B_w[B_b, N, K]^T`
//!   with 3D TMA, GQA broadcast (`GridDiv`), atomic or ordered Split-K, chunked `B128` 3D TMA Store,
//!   and arbitrary fused `rime-hooks` epilogues.

use rime_facts::TargetSm;
use rime_schedule::gemm_programs::{
    BatchedGemmPipelinedConfig, BatchedGemmTiledConfig, ChainedGemmPipelinedConfig,
    ChainedGemmTiledConfig, SyrkPipelinedConfig, SyrkTiledConfig,
    build_tiled_batched_gemm_pipelined_program, build_tiled_batched_gemm_program,
    build_tiled_chained_gemm_pipelined_program, build_tiled_chained_gemm_program,
    build_tiled_syrk_pipelined_program, build_tiled_syrk_program,
};
use crate::codegen::hooks::{
    Axis as HookAxis, Binary as HookBinary, Builder as HookBuilder, Dtype as HookDtype,
    Index as HookIndex, Unary as HookUnary,
};
use rime_schedule::ir::{MemorySpace, PrecisionMode, ScalarDType};
use rime_schedule::tile_graph::{GridRemap, TiledProgram, TiledScheduleLowerer};

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
    GridDimRule, ScalarParamRule, ScratchFactor, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::schedule::{LoweredSchedule, NvidiaPtxLowerer};
use crate::codegen::gemm::epilogue::{
    PlannedGemmKernel, epilogue_side_elem_bytes, legalize_gemm_aux_request,
    legalize_gemm_isa_request,
};
use crate::codegen::gemm::persistent::SplitPair;
use crate::codegen::gemm::plan::{
    BatchedSplitPolicy, GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan,
    GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmScaleMode, RawOperand,
    derive_batched_gemm_plan, derive_gemm_plan, next_tmem_pow2, raw_operand_bytes,
};
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
    SwizzleMode, checked_align_up, hopper_setmaxnreg_budgets,
};
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::prefetch::one_tile;
use crate::codegen::ratchet::Emitter;
use crate::codegen::tma::BufferDType;

fn spec_output_mask(out: GemmOutputDType) -> u16 {
    match out {
        GemmOutputDType::F32 => dtype_bit(BufferDType::F32),
        GemmOutputDType::Bf16 => dtype_bit(BufferDType::Bf16),
        GemmOutputDType::F16 => dtype_bit(BufferDType::F16),
        GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8 => {
            dtype_bit(BufferDType::F8E4M3Fn) | dtype_bit(BufferDType::U8)
        }
        GemmOutputDType::NvFp4 => dtype_bit(BufferDType::U8),
    }
}

fn tma_k_align_for(dtype: MmaDType) -> u32 {
    match dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        _ => 16,
    }
}

fn mma_to_scalar(dt: MmaDType) -> Result<ScalarDType, GemmPlanError> {
    match dt {
        MmaDType::Bf16 => Ok(ScalarDType::Bf16),
        MmaDType::F16 => Ok(ScalarDType::F16),
        MmaDType::Tf32 => Ok(ScalarDType::F32),
        MmaDType::F8E4M3 => Ok(ScalarDType::F8E4M3),
        MmaDType::F8E5M2 => Ok(ScalarDType::F8E5M2),
        _ => Err(GemmPlanError::TileUnsupportedOnFamily),
    }
}

fn out_to_scalar(dt: GemmOutputDType) -> Result<ScalarDType, GemmPlanError> {
    match dt {
        GemmOutputDType::F32 => Ok(ScalarDType::F32),
        GemmOutputDType::Bf16 => Ok(ScalarDType::Bf16),
        GemmOutputDType::F16 => Ok(ScalarDType::F16),
        GemmOutputDType::F8E4M3 => Ok(ScalarDType::F8E4M3),
        _ => Err(GemmPlanError::TileUnsupportedOnFamily),
    }
}

fn out_to_hook_dtype(dt: GemmOutputDType) -> Result<HookDtype, GemmPlanError> {
    match dt {
        GemmOutputDType::F32 => Ok(HookDtype::F32),
        GemmOutputDType::Bf16 => Ok(HookDtype::Bf16),
        GemmOutputDType::F16 => Ok(HookDtype::F16),
        GemmOutputDType::F8E4M3 => Ok(HookDtype::F8E4M3),
        _ => Err(GemmPlanError::TileUnsupportedOnFamily),
    }
}

/// Lowers a verified [`TiledProgram`] through [`NvidiaPtxLowerer::lower_tiled`], returning the
/// synchronized [`PlannedGemmKernel`] (with `starts`/`ptx_blake3` cleared to match `certify_kernel`
/// plan-vs-emit contracts) alongside the [`LoweredSchedule`].
#[allow(clippy::too_many_arguments)]
fn lower_specialized_tiled(
    prog: &TiledProgram,
    target_sm: TargetSm,
    isa_plan: crate::codegen::legalize::LegalizedIsaPlan,
    mut plan: GemmLaunchPlan,
    exec_family: NvidiaIsaFamily,
    b_kn_swz: Option<SwizzleMode>,
    ret_dims: &[[DimConstraint; 5]],
) -> Result<(PlannedGemmKernel, LoweredSchedule), EmitError<GemmPlanError>> {
    let mut lowered = NvidiaPtxLowerer
        .lower_tiled(prog, &target_sm)
        .map_err(|e| EmitError::Internal(format!("specialized tiled lowering failed: {e:?}")))?;
    for (ret_spec, &dims) in lowered.abi.ret_specs.iter_mut().zip(ret_dims) {
        ret_spec.dims = dims;
    }
    lowered.abi.validate_self().map_err(EmitError::Internal)?;
    let threads_per_block = lowered.abi.required_block[0];
    let tmem_columns = lowered.peak_tmem_columns;
    plan.smem_bytes = lowered.smem_bytes;
    plan.threads_per_block = threads_per_block;
    plan.tmem_columns = tmem_columns;
    plan.uses_tma = !lowered.abi.tma_expectations.is_empty();
    plan.active_ctas = prog.schedule.grid[0]
        .saturating_mul(prog.schedule.grid[1])
        .saturating_mul(prog.schedule.grid[2]);
    let mut plan_abi = lowered.abi.clone();
    plan_abi.ptx_blake3 = [0u8; 32];
    plan_abi.starts = Default::default();
    let planned = PlannedGemmKernel {
        target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family,
        b_kn_swz,
        tmem_columns,
        threads_per_block,
        formal_abi: plan_abi,
        kernel_name: lowered.kernel.name.clone(),
        params: lowered.kernel.params.clone(),
    };
    Ok((planned, lowered))
}

fn specialized_threads_per_block(plan: &GemmLaunchPlan) -> u32 {
    if matches!(plan.exec_family(), NvidiaIsaFamily::HopperWgmmaTma) {
        plan.threads_per_block
    } else {
        128
    }
}

/// Builds a canonical `rime-hooks` epilogue program and its side operand specs for 3D Batched GEMM
/// (`Bias`, `ResidualAdd`, `BiasResidualAdd`, `Silu`, `Gelu`, `ReluSq`, and/or `accumulate`).
#[allow(clippy::type_complexity)]
fn build_batched_epilogue_hook(
    epilogue: GemmEpilogue,
    output_dtype: GemmOutputDType,
    accumulate: bool,
    batch: u64,
    m: u64,
    n: u64,
) -> Result<Option<(String, Vec<(ScalarDType, Vec<u64>, bool)>)>, EmitError<GemmPlanError>> {
    if matches!(epilogue, GemmEpilogue::Plain) && !accumulate {
        return Ok(None);
    }
    let out_hdt = out_to_hook_dtype(output_dtype)?;
    let out_sdt = out_to_scalar(output_dtype)?;
    let mut b = HookBuilder::new(1);
    let mut val = b
        .lane(0)
        .map_err(|e| EmitError::Internal(format!("batched hook lane: {e}")))?;
    let mut sides = Vec::new();
    if epilogue.has_bias() {
        let bias = b
            .side(
                HookDtype::F32,
                HookIndex { group: true, row: HookAxis::Broadcast, col: HookAxis::EACH },
            )
            .map_err(|e| EmitError::Internal(format!("batched hook bias: {e}")))?;
        val = b
            .binary(HookBinary::Add, val, bias)
            .map_err(|e| EmitError::Internal(format!("batched hook add bias: {e}")))?;
        sides.push((ScalarDType::F32, vec![batch, n], false));
    }
    val = match epilogue {
        GemmEpilogue::Silu => b
            .unary(HookUnary::Silu, val)
            .map_err(|e| EmitError::Internal(format!("batched hook silu: {e}")))?,
        GemmEpilogue::Gelu => b
            .unary(HookUnary::GeluTanh, val)
            .map_err(|e| EmitError::Internal(format!("batched hook gelu: {e}")))?,
        GemmEpilogue::ReluSq => {
            let zero = b
                .constant(0.0)
                .map_err(|e| EmitError::Internal(format!("batched hook zero: {e}")))?;
            let relu = b
                .binary(HookBinary::Max, val, zero)
                .map_err(|e| EmitError::Internal(format!("batched hook relu: {e}")))?;
            b.binary(HookBinary::Mul, relu, relu)
                .map_err(|e| EmitError::Internal(format!("batched hook sq: {e}")))?
        }
        _ => val,
    };
    if epilogue.has_residual() {
        let res = b
            .side(
                out_hdt,
                HookIndex { group: true, row: HookAxis::EACH, col: HookAxis::EACH },
            )
            .map_err(|e| EmitError::Internal(format!("batched hook residual: {e}")))?;
        val = b
            .binary(HookBinary::Add, val, res)
            .map_err(|e| EmitError::Internal(format!("batched hook add residual: {e}")))?;
        sides.push((out_sdt, vec![batch, m, n], false));
    }
    if accumulate {
        let acc = b
            .side(
                out_hdt,
                HookIndex { group: true, row: HookAxis::EACH, col: HookAxis::EACH },
            )
            .map_err(|e| EmitError::Internal(format!("batched hook acc: {e}")))?;
        val = b
            .binary(HookBinary::Add, val, acc)
            .map_err(|e| EmitError::Internal(format!("batched hook add acc: {e}")))?;
        sides.push((out_sdt, vec![batch, m, n], true));
    }
    b.output(val, out_hdt)
        .map_err(|e| EmitError::Internal(format!("batched hook output: {e}")))?;
    let prog = b
        .finish()
        .map_err(|e| EmitError::Internal(format!("batched hook finish: {e}")))?;
    Ok(Some((prog.canonical(), sides)))
}

// =================================================================================================
// 1. SYRK: Symmetric `C[M, M] = A[M, K] @ A[M, K]^T` or `A[K, M]^T @ A[K, M]` (2D or 3D batched)
// =================================================================================================

/// Complete specification for Stage 5.4 symmetric rank-K update (`rime.syrk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyrkSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    /// `None` for 2D `A[M, K]`/`A[K, M] -> C[M, M]`; `Some(B)` for 3D batched `A[B, M, K]`/`A[B, K, M] -> C[B, M, M]`.
    pub batch: Option<u32>,
    pub m: u32,
    pub k: u32,
    /// `false` = `A[..., M, K]` (`A @ A^T`), `true` = `A[..., K, M]` (`A^T @ A`).
    pub a_km: bool,
    pub accumulate: bool,
    pub uses_pdl: bool,
    pub requested_tile: u32,
}

/// Emits symmetric `C[M, M] = A[M, K] @ A[M, K]^T` (`rime.syrk`) across `sm_80`..`sm_120a`.
pub fn emit_syrk_ptx(spec: SyrkSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_syrk_ptx_with_facts(spec, facts)
}

fn prepare_syrk_tiled(
    spec: SyrkSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedGemmKernel, LoweredSchedule), EmitError<GemmPlanError>> {
    if spec.batch == Some(0) {
        return Err(GemmPlanError::InvalidDimensions.into());
    }
    if facts.target_sm != spec.target_sm
        || spec.dtype.is_block_scaled_fp4()
        || !matches!(
            spec.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let tile_req = if spec.requested_tile > 0 {
        spec.requested_tile
    } else if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) && spec.m >= 128 {
        128
    } else {
        64
    };
    let req = GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype: spec.dtype,
        output_dtype: spec.output_dtype,
        epilogue: GemmEpilogue::Plain,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: spec.m,
        n: spec.m,
        k: spec.k,
        groups: 1,
        accumulate: spec.accumulate,
        tiled_scales: false,
        persistent: false,
        uses_pdl: spec.uses_pdl,
        uses_clc: false,
        accurate: false,
        requested_tile_m: tile_req,
        requested_tile_n: tile_req,
        requested_tile_k: 0,
        requested_stages: 0,
        requested_splits: 0,
    };
    let b_syrk = spec.batch.unwrap_or(1);
    let (mut raw_plan, a_km_swz, _) = derive_batched_gemm_plan(
        req,
        facts,
        (b_syrk, b_syrk),
        (spec.a_km, spec.a_km),
        BatchedSplitPolicy::None,
    )?;
    raw_plan.threads_per_block = specialized_threads_per_block(&raw_plan);
    let syrk_tiles = u64::from(spec.m.div_ceil(raw_plan.tile_m));
    let syrk_out_tiles = u64::from(b_syrk).saturating_mul(syrk_tiles * (syrk_tiles + 1) / 2);
    if let Some(s) = super::epilogue::blackwell_half_smem_stages(raw_plan, syrk_out_tiles, facts)
        && let Ok((capped, _, _)) = derive_batched_gemm_plan(
            GemmPlanRequest { requested_stages: s, ..req },
            facts,
            (b_syrk, b_syrk),
            (spec.a_km, spec.a_km),
            BatchedSplitPolicy::None,
        )
    {
        raw_plan = capped;
    }
    let mut plan = one_tile(req, raw_plan);
    plan.threads_per_block = specialized_threads_per_block(&plan);
    if plan.tile_m != plan.tile_n || plan.uses_cta_group_2 {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let tile = plan.tile_m;
    let tile_k = plan.tile_k;
    let exec_family = plan.exec_family();
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let dtype = mma_to_scalar(spec.dtype)?;
    let out_dtype = out_to_scalar(spec.output_dtype)?;
    let a_inner = if spec.a_km { spec.m } else { spec.k };
    let tma_aligned = a_inner.is_multiple_of(tma_k_align_for(spec.dtype));
    let use_pipelined = plan.uses_tma
        && tma_aligned
        && matches!(
            exec_family,
            NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
        )
        && !(matches!(spec.dtype, MmaDType::Tf32) && spec.a_km);
    plan.uses_tma = use_pipelined;
    let spec_key = format!(
        "rime_syrk_{}_{}{}{}{}{}{}_{}x{}_s{}_{}x{}_b{}_{}",
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        if spec.batch.is_some() { "_b3d" } else { "" },
        if spec.a_km { "_akm" } else { "" },
        if spec.accumulate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        if use_pipelined { "" } else { "_st" },
        tile,
        tile_k,
        plan.stages,
        spec.m,
        spec.k,
        b_syrk,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_syrk_{}", spec.dtype.tag()),
        &spec_key,
    );
    let prog = if use_pipelined {
        let use_tmem = matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let k_tiles = spec.k.div_ceil(tile_k).max(1);
        let consumer_threads = if use_tmem {
            128
        } else {
            ((tile / 64).max(1) * 128).min(256)
        };
        let half_room = (u64::from(facts.smem_per_sm) / 2)
            .saturating_sub(u64::from(facts.reserved_smem_per_cta));
        let stage_bytes =
            2 * dtype.byte_size_of(u64::from(tile) * u64::from(tile_k)).next_multiple_of(128);
        let max_half_stages = if use_tmem && tile <= 128 && stage_bytes > 0 {
            (half_room.saturating_sub(256) / stage_bytes) as u32
        } else {
            0
        };
        let eff_stages = if max_half_stages >= 2 {
            plan.stages.min(k_tiles).min(max_half_stages).max(1)
        } else {
            plan.stages.min(k_tiles).max(1)
        };
        let fits_half = use_tmem
            && tile <= 128
            && stage_bytes * u64::from(eff_stages) + 256 <= half_room;
        let consumer_regs = if use_tmem {
            if fits_half { 216 } else { 256 }
        } else if consumer_threads == 256 {
            232
        } else {
            256
        };
        build_tiled_syrk_pipelined_program(SyrkPipelinedConfig {
            name: kernel_name,
            batch: spec.batch,
            m: u64::from(spec.m),
            k: u64::from(spec.k),
            tile,
            tile_k,
            stages: eff_stages,
            dtype,
            out_dtype,
            a_km: spec.a_km,
            accumulate: spec.accumulate,
            use_tmem,
            consumer_threads,
            consumer_regs,
        })
        .map_err(|e| EmitError::Internal(format!("build_tiled_syrk_pipelined_program: {e:?}")))?
    } else {
        build_tiled_syrk_program(SyrkTiledConfig {
            name: kernel_name,
            batch: spec.batch,
            m: u64::from(spec.m),
            k: u64::from(spec.k),
            tile,
            tile_k,
            dtype,
            out_dtype,
            a_km: spec.a_km,
            accumulate: spec.accumulate,
            stage_space: MemorySpace::Smem,
            block_threads: 128,
        })
        .map_err(|e| EmitError::Internal(format!("build_tiled_syrk_program: {e:?}")))?
    };
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let m_dim = u8::from(spec.batch.is_some()) + u8::from(spec.a_km);
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: m_dim };
    let syrk_ret_dims = if spec.batch.is_some() {
        [
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            eq_m,
            eq_m,
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ]
    } else {
        [eq_m, eq_m, DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos]
    };
    lower_specialized_tiled(&prog, spec.target_sm, isa_plan, plan, exec_family, a_km_swz, &[syrk_ret_dims])
}

/// Plans symmetric `C = A @ A^T` or `A^T @ A` (2D or 3D batched) under explicit
/// [`NvidiaTargetFacts`] without running `audit_protocol`.
pub fn plan_syrk_with_facts(
    spec: SyrkSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    Ok(prepare_syrk_tiled(spec, facts)?.0)
}

/// Emits symmetric `C[M, M] = A[M, K] @ A[M, K]^T` under explicit [`NvidiaTargetFacts`].
pub fn emit_syrk_ptx_with_facts(
    spec: SyrkSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let (planned, lowered) = prepare_syrk_tiled(spec, facts)?;
    certify_kernel(
        Emitter::Syrk,
        facts,
        planned.isa_plan,
        lowered.peak_tmem_columns,
        lowered.kernel,
        lowered.abi,
    )
}

// =================================================================================================
// 2. Chained / Beside QKV GEMM: Shared-`X` Multi-Output `Y_p[M, N_p] = X[M, K] @ W_p[N_p, K]^T`
// =================================================================================================

/// Complete specification for Stage 5.4 single-TMA shared-`X` multi-output GEMM (`rime.chained_gemm`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainedGemmSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    /// Number of parallel weight/output projections (`num_outputs >= 2`, bounded by TMEM/SMEM/register capacity).
    pub num_outputs: u8,
    pub m: u32,
    pub k: u32,
    /// Output widths (`n_dims.len() == num_outputs`, each positive, arbitrary ordering).
    pub n_dims: Vec<u32>,
    pub has_bias: bool,
    pub uses_pdl: bool,
}

/// Emits shared-`X` multi-output QKV / Gate+Up GEMM (`rime.chained_gemm`) across `sm_80`..`sm_120a`.
pub fn emit_chained_gemm_ptx(spec: ChainedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_chained_gemm_ptx_with_facts(&spec, facts)
}

fn prepare_chained_gemm_tiled(
    spec: &ChainedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedGemmKernel, LoweredSchedule), EmitError<GemmPlanError>> {
    let p_cnt = usize::from(spec.num_outputs);
    if facts.target_sm != spec.target_sm
        || p_cnt < 2
        || spec.dtype.is_block_scaled_fp4()
        || !matches!(
            spec.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    if spec.m == 0 || spec.k == 0 || spec.n_dims.len() != p_cnt || spec.n_dims.contains(&0) {
        return Err(GemmPlanError::InvalidDimensions.into());
    }
    let max_n = *spec.n_dims.iter().max().ok_or(GemmPlanError::InvalidDimensions)?;
    let trailer = 1024u32;
    if facts.max_smem_bytes <= trailer {
        return Err(GemmPlanError::SmemBudgetExceeded.into());
    }
    let is_blackwell_dc = matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(facts.family, NvidiaIsaFamily::HopperWgmmaTma);
    let per_p_overhead = 3u32 + if spec.has_bias { 2 } else { 0 };
    let base_reg_overhead = 32u32;
    let reg_budget = if is_hopper {
        hopper_setmaxnreg_budgets(2, 1).1.min(facts.thread_registers)
    } else {
        facts.thread_registers
    };
    let tile_candidates: Vec<(u32, u32)> = if is_blackwell_dc {
        let tm = if spec.m >= 128 { 128 } else { 64 };
        let widths: &[u32] = if max_n >= 128 { &[128, 64, 32, 16] } else { &[64, 32, 16] };
        widths
            .iter()
            .copied()
            .filter(|&tn| {
                (p_cnt as u32)
                    .checked_mul(tn)
                    .and_then(|cols| next_tmem_pow2(cols).ok())
                    .is_some_and(|cols| cols <= facts.max_tmem_columns)
            })
            .map(|tn| (tm, tn))
            .collect()
    } else if is_hopper {
        [64u32, 32, 16, 8]
            .into_iter()
            .filter(|&tn| {
                let acc_per_p = tn / 2;
                (p_cnt as u32)
                    .checked_mul(acc_per_p + per_p_overhead)
                    .and_then(|r| r.checked_add(base_reg_overhead))
                    .is_some_and(|regs| regs <= reg_budget)
            })
            .map(|tn| (64u32, tn))
            .collect()
    } else {
        [(64u32, 64u32), (64, 32), (64, 16), (32, 16)]
            .into_iter()
            .filter(|&(tm, tn)| {
                let acc_per_p = (tm * tn) / 128;
                (p_cnt as u32)
                    .checked_mul(acc_per_p + per_p_overhead)
                    .and_then(|r| r.checked_add(base_reg_overhead))
                    .is_some_and(|regs| regs <= reg_budget)
            })
            .collect()
    };
    if tile_candidates.is_empty() {
        return Err(if is_blackwell_dc {
            GemmPlanError::TmemBudgetExceeded.into()
        } else {
            GemmPlanError::TileUnsupportedOnFamily.into()
        });
    }
    let stage_stride_of = |plan: GemmLaunchPlan| -> Option<u32> {
        let staged = !plan.uses_tma
            && matches!(
                plan.exec_family(),
                NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
            );
        let operand = |rows: u32| {
            let raw = if staged {
                raw_operand_bytes(RawOperand::Elements(spec.dtype), rows, plan.tile_k).ok()?
            } else {
                0
            };
            spec.dtype.checked_tile_bytes(rows * plan.tile_k)?.checked_add(raw)
        };
        let weights = operand(plan.tile_n)?.checked_mul(p_cnt as u32)?;
        checked_align_up(operand(plan.tile_m)?.checked_add(weights)?, 1024)
    };
    let mut chosen: Option<(GemmPlanRequest, GemmLaunchPlan, u32)> = None;
    let mut last_err = GemmPlanError::SmemBudgetExceeded;
    for (tile_m_req, tile_n_req) in tile_candidates {
        let cand_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: spec.dtype,
            output_dtype: spec.output_dtype,
            epilogue: if spec.has_bias { GemmEpilogue::Bias } else { GemmEpilogue::Plain },
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: spec.m,
            n: max_n,
            k: spec.k,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: spec.uses_pdl,
            uses_clc: false,
            accurate: false,
            requested_tile_m: tile_m_req,
            requested_tile_n: tile_n_req,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let mut plan = match derive_gemm_plan(cand_req, facts) {
            Ok(p) => p,
            Err(e) => {
                last_err = e;
                continue;
            }
        };
        let acc_overhead: u64 = if is_blackwell_dc {
            0
        } else {
            // Non-TMEM ChainedGemm holds `P` running FP32 accumulators + 2 shared partial/scan
            // FP32 tiles in SMEM (`(P + 2) * tile_m * tile_n * 4`).
            u64::from((p_cnt + 2) as u32)
                .saturating_mul(u64::from(plan.tile_m))
                .saturating_mul(u64::from(plan.tile_n))
                .saturating_mul(4)
        };
        let mut stride = stage_stride_of(plan);
        let min_stages: u64 = if is_blackwell_dc || is_hopper { 2 } else { 1 };
        let fits_min = |s: Option<u32>| {
            s.is_some_and(|st| {
                min_stages
                    .saturating_mul(u64::from(st))
                    .saturating_add(acc_overhead)
                    .saturating_add(u64::from(trailer))
                    <= u64::from(facts.max_smem_bytes)
            })
        };
        if !fits_min(stride) && plan.tile_k >= 32 {
            if let Ok(half) = derive_gemm_plan(
                GemmPlanRequest { requested_tile_k: plan.tile_k / 2, ..cand_req },
                facts,
            ) {
                let half_stride = stage_stride_of(half);
                if fits_min(half_stride) {
                    plan = half;
                    stride = half_stride;
                }
            }
        }
        if let Some(st) = stride
            && fits_min(Some(st))
        {
            chosen = Some((cand_req, plan, st));
            break;
        }
        last_err = GemmPlanError::SmemBudgetExceeded;
    }
    let (base_req, mut plan, stage_stride) = chosen.ok_or(last_err)?;
    plan.threads_per_block = specialized_threads_per_block(&plan);
    let exec_family = plan.exec_family();
    let max_stages = ((facts.max_smem_bytes - trailer) / stage_stride).min(4);
    if max_stages < 2 {
        return Err(GemmPlanError::SmemBudgetExceeded.into());
    }
    plan.stages = max_stages;
    plan.stage_stride_bytes = stage_stride;
    plan.smem_bytes = stage_stride * max_stages + trailer;
    if matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        let total_cols = next_tmem_pow2(plan.tile_n * (p_cnt as u32))?;
        if total_cols > facts.max_tmem_columns {
            return Err(GemmPlanError::TmemBudgetExceeded.into());
        }
        plan.tmem_columns = total_cols;
        plan.tmem_turns = 1;
    }

    let dtype = mma_to_scalar(spec.dtype)?;
    let out_dtype = out_to_scalar(spec.output_dtype)?;
    let tma_aligned = spec.k.is_multiple_of(tma_k_align_for(spec.dtype));
    let hopper_acc_smem = if is_hopper {
        u64::from((p_cnt + 2) as u32) * u64::from(plan.tile_m) * u64::from(plan.tile_n) * 4
    } else {
        0
    };
    let k_tiles = spec.k.div_ceil(plan.tile_k).max(1);
    let pipe_stages = if is_hopper && hopper_acc_smem > 0 {
        let rem = u64::from(facts.max_smem_bytes).saturating_sub(hopper_acc_smem + u64::from(trailer));
        (rem / u64::from(stage_stride)).min(u64::from(plan.stages)) as u32
    } else {
        plan.stages
    }
    .min(k_tiles)
    .max(1);
    let use_pipelined = plan.uses_tma
        && tma_aligned
        && matches!(
            exec_family,
            NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
        )
        && (u64::from(pipe_stages) * u64::from(stage_stride) + hopper_acc_smem + u64::from(trailer)
            <= u64::from(facts.max_smem_bytes));
    plan.uses_tma = use_pipelined;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let widths_tag: String = spec.n_dims.iter().map(|n| format!("_{n}")).collect();
    let spec_key = format!(
        "rime_chained{}_{}_{}{}{}{}_{}x{}x{}_m{}k{}{}_{}",
        p_cnt,
        spec.dtype.ptx_elem(),
        spec.output_dtype.tag(),
        if spec.has_bias { "_bias" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        if use_pipelined { "" } else { "_st" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        spec.m,
        spec.k,
        widths_tag,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_chained_{}", spec.dtype.tag()),
        &spec_key,
    );
    let n_dims64: Vec<u64> = spec.n_dims.iter().map(|&n| u64::from(n)).collect();
    let prog = if use_pipelined {
        let use_tmem = matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let consumer_threads = if use_tmem {
            128
        } else {
            ((plan.tile_m / 64).max(1) * 128).min(256)
        };
        let consumer_regs = if use_tmem {
            let half_room = (u64::from(facts.smem_per_sm) / 2)
                .saturating_sub(u64::from(facts.reserved_smem_per_cta));
            if plan.tmem_columns <= 256
                && u64::from(stage_stride) * u64::from(pipe_stages) + 128 <= half_room
            {
                216
            } else {
                256
            }
        } else if consumer_threads == 256 {
            232
        } else {
            256
        };
        build_tiled_chained_gemm_pipelined_program(ChainedGemmPipelinedConfig {
            name: kernel_name,
            m: u64::from(spec.m),
            k: u64::from(spec.k),
            n_dims: n_dims64,
            tile_m: plan.tile_m,
            tile_n: plan.tile_n,
            tile_k: plan.tile_k,
            stages: pipe_stages,
            dtype,
            out_dtype,
            has_bias: spec.has_bias,
            use_tmem,
            consumer_threads,
            consumer_regs,
        })
        .map_err(|e| EmitError::Internal(format!("build_tiled_chained_gemm_pipelined_program: {e:?}")))?
    } else {
        let block_threads = if is_hopper {
            ((plan.tile_m / 64).max(1) * 128).min(256)
        } else {
            128
        };
        build_tiled_chained_gemm_program(ChainedGemmTiledConfig {
            name: kernel_name,
            m: u64::from(spec.m),
            k: u64::from(spec.k),
            n_dims: n_dims64,
            tile_m: plan.tile_m,
            tile_n: plan.tile_n,
            tile_k: plan.tile_k,
            dtype,
            out_dtype,
            has_bias: spec.has_bias,
            stage_space: MemorySpace::Smem,
            block_threads,
        })
        .map_err(|e| EmitError::Internal(format!("build_tiled_chained_gemm_program: {e:?}")))?
    };
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, base_req, plan, exec_family, facts)?;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let chained_ret_dims: Vec<[DimConstraint; 5]> = (0..p_cnt)
        .map(|p| {
            [
                eq_m,
                DimConstraint::EqArgDim { arg: (1 + p) as u8, dim: 0 },
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ]
        })
        .collect();
    lower_specialized_tiled(&prog, spec.target_sm, isa_plan, plan, exec_family, None, &chained_ret_dims)
}

/// Plans shared-`X` multi-output GEMM under explicit [`NvidiaTargetFacts`] without running `audit_protocol`.
pub fn plan_chained_gemm_with_facts(
    spec: &ChainedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    Ok(prepare_chained_gemm_tiled(spec, facts)?.0)
}

/// Emits shared-`X` multi-output QKV / Gate+Up GEMM under explicit [`NvidiaTargetFacts`].
pub fn emit_chained_gemm_ptx_with_facts(
    spec: &ChainedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let (planned, lowered) = prepare_chained_gemm_tiled(spec, facts)?;
    certify_kernel(
        Emitter::ChainedGemm,
        facts,
        planned.isa_plan,
        lowered.peak_tmem_columns,
        lowered.kernel,
        lowered.abi,
    )
}

// =================================================================================================
// 3. 3D Batched GEMM: `Y[B, M, N] = A[B, M, K] @ B_w[B_b, N, K]^T` (+ optional bias/residual/acc/act)
// =================================================================================================

/// Complete specification for Stage 5.4 3D Batched GEMM (`rime.batched_gemm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedGemmSpec {
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub output_dtype: GemmOutputDType,
    pub epilogue: GemmEpilogue,
    pub batch: u32,
    /// Batch dimension of `B` (`0` means equal to `batch`; otherwise a positive divisor of `batch`,
    /// broadcasting `B[b / (batch / b_batch), ...]` across each head/batch group without copying).
    pub b_batch: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// When `true`, `A` is stored M-minor `[B, K, M]` (`a_layout="km"`), else `[B, M, K]`.
    pub a_km: bool,
    /// When `true`, `B` is stored N-minor `[B, K, N]` (`b_layout="kn"`), else `[B, N, K]`.
    pub b_kn: bool,
    pub accumulate: bool,
    pub uses_pdl: bool,
    pub accurate: bool,
    /// When `true`, forbids nondeterministic atomic Split-K reductions (`splits == 1`).
    pub deterministic: bool,
}

impl BatchedGemmSpec {
    /// Effective batch extent of `B`, or `None` when `batch == 0` or `b_batch` does not divide `batch`.
    pub const fn effective_b_batch(self) -> Option<u32> {
        if self.batch == 0 {
            return None;
        }
        let bb = if self.b_batch == 0 { self.batch } else { self.b_batch };
        if bb == 0 || bb > self.batch || !self.batch.is_multiple_of(bb) {
            return None;
        }
        Some(bb)
    }
}

/// Emits 3D Batched GEMM (`rime.batched_gemm`) across `sm_80`..`sm_120a`.
pub fn emit_batched_gemm_ptx(spec: BatchedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_batched_gemm_ptx_with_facts(spec, facts)
}

fn batched_plan_request(spec: BatchedGemmSpec, facts: NvidiaTargetFacts) -> GemmPlanRequest {
    let tile_m_req = if matches!(
        facts.family,
        NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
    ) && spec.m >= 128
    {
        128
    } else {
        64
    };
    let tile_n_req = if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && tile_m_req == 128
        && spec.n >= 256
        && matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
        && u64::from(spec.batch)
            .saturating_mul(u64::from(spec.m.div_ceil(128)))
            .saturating_mul(u64::from(spec.n.div_ceil(256)))
            >= u64::from(facts.multiprocessors)
    {
        256
    } else {
        0
    };
    GemmPlanRequest {
        kind: GemmKernelKind::Dense,
        dtype: spec.dtype,
        output_dtype: spec.output_dtype,
        epilogue: spec.epilogue,
        scale_mode: GemmScaleMode::None,
        gather_mode: GemmGatherMode::None,
        m: spec.m,
        n: spec.n,
        k: spec.k,
        groups: 1,
        accumulate: spec.accumulate,
        tiled_scales: false,
        persistent: false,
        uses_pdl: spec.uses_pdl,
        uses_clc: false,
        accurate: spec.accurate,
        requested_tile_m: tile_m_req,
        requested_tile_n: tile_n_req,
        requested_tile_k: 0,
        requested_stages: 0,
        requested_splits: 0,
    }
}

fn prepare_batched_gemm_tiled(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
    ordered_partials: bool,
) -> Result<(PlannedGemmKernel, LoweredSchedule), EmitError<GemmPlanError>> {
    if facts.target_sm != spec.target_sm
        || spec.dtype.is_block_scaled_fp4()
        || spec.output_dtype.is_block_quant()
        || spec.epilogue.is_gated_packed()
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let Some(b_batch) = spec.effective_b_batch() else {
        return Err(GemmPlanError::InvalidDimensions.into());
    };
    let b_group = spec.batch / b_batch;
    let req = batched_plan_request(spec, facts);
    let split_policy = if ordered_partials {
        BatchedSplitPolicy::OrderedPair
    } else if spec.deterministic {
        BatchedSplitPolicy::None
    } else {
        BatchedSplitPolicy::Atomic
    };
    let (mut raw_plan, _a_km_swz, b_kn_swz) = derive_batched_gemm_plan(
        req,
        facts,
        (spec.batch, b_batch),
        (spec.a_km, spec.b_kn),
        split_policy,
    )?;
    raw_plan.threads_per_block = specialized_threads_per_block(&raw_plan);
    let bg_out_tiles = u64::from(spec.batch)
        .saturating_mul(u64::from(spec.m.div_ceil(raw_plan.tile_m)))
        .saturating_mul(u64::from(spec.n.div_ceil(raw_plan.tile_n)))
        .saturating_mul(u64::from(raw_plan.splits.max(1)));
    if let Some(s) = super::epilogue::blackwell_half_smem_stages(raw_plan, bg_out_tiles, facts)
        && let Ok((capped, _, _)) = derive_batched_gemm_plan(
            GemmPlanRequest { requested_stages: s, ..req },
            facts,
            (spec.batch, b_batch),
            (spec.a_km, spec.b_kn),
            split_policy,
        )
    {
        raw_plan = capped;
    }
    let mut plan = one_tile(req, raw_plan);
    plan.threads_per_block = specialized_threads_per_block(&plan);
    let exec_family = plan.exec_family();
    let dtype = mma_to_scalar(spec.dtype)?;
    let out_dtype = if ordered_partials {
        ScalarDType::F32
    } else {
        out_to_scalar(spec.output_dtype)?
    };
    let tma_align = tma_k_align_for(spec.dtype);
    let a_inner = if spec.a_km { spec.m } else { spec.k };
    let b_inner = if spec.b_kn { spec.n } else { spec.k };
    let tma_aligned = a_inner.is_multiple_of(tma_align) && b_inner.is_multiple_of(tma_align);
    let use_pipelined = plan.uses_tma
        && tma_aligned
        && matches!(
            exec_family,
            NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma
        )
        && !(matches!(spec.dtype, MmaDType::Tf32) && (spec.a_km || spec.b_kn));
    plan.uses_tma = use_pipelined;

    let (epilogue_hook, hook_sides) = if ordered_partials {
        (None, Vec::new())
    } else {
        match build_batched_epilogue_hook(
            spec.epilogue,
            spec.output_dtype,
            spec.accumulate,
            u64::from(spec.batch),
            u64::from(spec.m),
            u64::from(spec.n),
        )? {
            Some((h, s)) => (Some(h), s),
            None => (None, Vec::new()),
        }
    };
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_bgemm_{}_{}_{}{}{}{}{}{}{}{}{}{}_{}x{}x{}_s{}_b{}m{}n{}k{}_{}",
        spec.dtype.ptx_elem(),
        if ordered_partials { "f32" } else { spec.output_dtype.tag() },
        if ordered_partials { "ord_sums" } else { spec.epilogue.tag() },
        if spec.a_km { "_akm" } else { "" },
        if spec.b_kn { "_bkn" } else { "" },
        if b_group > 1 { format!("_bg{b_group}") } else { String::new() },
        if spec.accumulate { "_acc" } else { "" },
        if spec.accurate { "_ex" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        if plan.splits > 1 { format!("_sp{}", plan.splits) } else { String::new() },
        if use_pipelined { "" } else { "_st" },
        if ordered_partials { "_ord" } else { "" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        spec.batch,
        spec.m,
        spec.n,
        spec.k,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_bgemm_{}", spec.dtype.tag()),
        &spec_key,
    );
    let mut prog = if use_pipelined {
        let use_tmem = matches!(exec_family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let splits_eff = plan.splits.max(1);
        let k_tiles_per_split = spec.k.div_ceil(plan.tile_k).div_ceil(splits_eff).max(1);
        let eff_stages = plan.stages.min(k_tiles_per_split).max(1);
        let consumer_threads = if use_tmem {
            128
        } else {
            ((plan.tile_m / 64).max(1) * 128).min(256)
        };
        let half_room = (u64::from(facts.smem_per_sm) / 2)
            .saturating_sub(u64::from(facts.reserved_smem_per_cta));
        let stage_bytes = dtype.byte_size_of(u64::from(plan.tile_m) * u64::from(plan.tile_k)).next_multiple_of(128)
            + dtype.byte_size_of(u64::from(plan.tile_n) * u64::from(plan.tile_k)).next_multiple_of(128);
        let out_eb = epilogue_side_elem_bytes(spec.output_dtype);
        let use_tma_store = use_tmem
            && !ordered_partials
            && epilogue_hook.is_none()
            && plan.tile_m == 128
            && u64::from(spec.n)
                .saturating_mul(u64::from(out_eb))
                .is_multiple_of(16)
            && matches!(
                spec.output_dtype,
                GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
            )
            && (plan.splits <= 1 || spec.output_dtype == GemmOutputDType::F32);
        let tma_store_smem = if use_tma_store { 16_384u64 } else { 0 };
        let max_half_stages = if use_tmem && plan.tile_n <= 256 && stage_bytes > 0 {
            (half_room.saturating_sub(tma_store_smem + 256) / stage_bytes) as u32
        } else {
            0
        };
        let eff_stages = if max_half_stages >= 2 {
            eff_stages.min(max_half_stages)
        } else {
            eff_stages
        };
        let fits_half = use_tmem
            && plan.tile_n <= 256
            && stage_bytes * u64::from(eff_stages) + tma_store_smem + 256 <= half_room;
        let consumer_regs = if use_tmem {
            if fits_half { 216 } else { 256 }
        } else if consumer_threads == 256 {
            232
        } else {
            256
        };
        build_tiled_batched_gemm_pipelined_program(BatchedGemmPipelinedConfig {
            name: kernel_name,
            batch: spec.batch,
            b_batch,
            m: u64::from(spec.m),
            n: u64::from(spec.n),
            k: u64::from(spec.k),
            tile_m: plan.tile_m,
            tile_n: plan.tile_n,
            tile_k: plan.tile_k,
            stages: eff_stages,
            splits: splits_eff,
            ordered_partials,
            dtype,
            out_dtype,
            a_km: spec.a_km,
            b_kn: spec.b_kn,
            use_tmem,
            use_tma_store,
            consumer_threads,
            consumer_regs,
            epilogue_hook,
            hook_sides,
            grid_remap: GridRemap::Identity,
        })
        .map_err(|e| EmitError::Internal(format!("build_tiled_batched_gemm_pipelined_program: {e:?}")))?
    } else {
        let block_threads = if matches!(exec_family, NvidiaIsaFamily::HopperWgmmaTma) {
            ((plan.tile_m / 64).max(1) * 128).min(256)
        } else {
            128
        };
        build_tiled_batched_gemm_program(BatchedGemmTiledConfig {
            name: kernel_name,
            batch: spec.batch,
            b_batch,
            m: u64::from(spec.m),
            n: u64::from(spec.n),
            k: u64::from(spec.k),
            tile_m: plan.tile_m,
            tile_n: plan.tile_n,
            tile_k: plan.tile_k,
            splits: plan.splits.max(1),
            ordered_partials,
            dtype,
            out_dtype,
            a_km: spec.a_km,
            b_kn: spec.b_kn,
            epilogue_hook,
            hook_sides,
            stage_space: MemorySpace::Smem,
            block_threads,
            grid_remap: GridRemap::Identity,
        })
        .map_err(|e| EmitError::Internal(format!("build_tiled_batched_gemm_program: {e:?}")))?
    };
    if spec.accurate {
        prog.schedule.precision = PrecisionMode::Accurate;
    }
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;
    let ret_dims: Vec<[DimConstraint; 5]> = if ordered_partials {
        Vec::new()
    } else {
        let a_m = if spec.a_km { 2 } else { 1 };
        let b_n = if spec.b_kn { 2 } else { 1 };
        vec![[
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            DimConstraint::EqArgDim { arg: 0, dim: a_m },
            DimConstraint::EqArgDim { arg: 1, dim: b_n },
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ]]
    };
    lower_specialized_tiled(&prog, spec.target_sm, isa_plan, plan, exec_family, b_kn_swz, &ret_dims)
}

/// Plans 3D Batched GEMM under explicit [`NvidiaTargetFacts`] without running `audit_protocol`.
pub fn plan_batched_gemm_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    Ok(prepare_batched_gemm_tiled(spec, facts, false)?.0)
}

/// Emits 3D Batched GEMM under explicit [`NvidiaTargetFacts`].
pub fn emit_batched_gemm_ptx_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let (planned, lowered) = prepare_batched_gemm_tiled(spec, facts, false)?;
    certify_kernel(
        Emitter::BatchedGemm,
        facts,
        planned.isa_plan,
        lowered.peak_tmem_columns,
        lowered.kernel,
        lowered.abi,
    )
}

/// Derives `(vec4, col_blocks, threads, col_threads, row_threads, col_loop)` for the ordered
/// partial-plane finish kernel (`build_batched_finish`).
fn batched_finish_geometry(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> (bool, u32, u32, u32, u32, bool) {
    let vec4 = spec.n.is_multiple_of(4);
    let work_cols = if vec4 { spec.n / 4 } else { spec.n };
    let total_items = u64::from(spec.batch)
        .saturating_mul(u64::from(spec.m))
        .saturating_mul(u64::from(work_cols));
    let target_threads = if total_items >= u64::from(facts.multiprocessors).saturating_mul(128) {
        128u32
    } else {
        64u32
    };
    let max_threads = facts.max_threads_per_block.min(256);
    let (col_blocks, mut col_threads, col_loop) = if work_cols <= max_threads {
        (1, work_cols.next_power_of_two().min(max_threads), false)
    } else {
        let tz = work_cols.trailing_zeros();
        let exact_ct = (1u32 << tz.min(max_threads.trailing_zeros())).min(max_threads);
        if exact_ct >= 32 {
            let blocks = work_cols / exact_ct;
            if blocks <= crate::codegen::abi::CUDA_MAX_GRID_X {
                (blocks, exact_ct, false)
            } else {
                (1, max_threads, true)
            }
        } else {
            (1, max_threads, true)
        }
    };
    let max_r = (target_threads / col_threads).max(1).min(max_threads / col_threads);
    let row_threads = 1u32 << spec.m.trailing_zeros().min(max_r.trailing_zeros());
    if col_threads * row_threads < 32 {
        col_threads = 32 / row_threads;
    }
    let threads = col_threads * row_threads;
    (vec4, col_blocks, threads, col_threads, row_threads, col_loop)
}

fn prepare_batched_pair(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<Option<(SplitPair<PlannedGemmKernel>, LoweredSchedule)>, EmitError<GemmPlanError>> {
    if facts.target_sm != spec.target_sm
        || spec.dtype.is_block_scaled_fp4()
        || !matches!(
            spec.output_dtype,
            GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
        )
        || !matches!(spec.epilogue, GemmEpilogue::Plain)
        || spec.accumulate
        || spec.accurate
    {
        return Ok(None);
    }
    let Some(b_batch) = spec.effective_b_batch() else {
        return Ok(None);
    };
    let b_group = spec.batch / b_batch;
    let req = batched_plan_request(spec, facts);
    let Ok((raw_plan, _, _)) = derive_batched_gemm_plan(
        req,
        facts,
        (spec.batch, b_batch),
        (spec.a_km, spec.b_kn),
        BatchedSplitPolicy::OrderedPair,
    ) else {
        return Ok(None);
    };
    if raw_plan.splits <= 1
        || !raw_plan.uses_tma
        || !matches!(raw_plan.exec_family(), NvidiaIsaFamily::BlackwellTcgen05Tmem)
    {
        return Ok(None);
    }
    let tma_align = tma_k_align_for(spec.dtype);
    let a_inner = if spec.a_km { spec.m } else { spec.k };
    let b_inner = if spec.b_kn { spec.n } else { spec.k };
    if !a_inner.is_multiple_of(tma_align) || !b_inner.is_multiple_of(tma_align) {
        return Ok(None);
    }

    // Launch 1 (`sums`): unified `TiledProgram` writing `[B * splits, M, N]` F32 scratch planes.
    let (mut sums, mut sums_lowered) = prepare_batched_gemm_tiled(spec, facts, true)?;
    let plan = sums
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let (a_m_dim, b_n_dim) = (if spec.a_km { 2u8 } else { 1u8 }, if spec.b_kn { 2u8 } else { 1u8 });
    let scratch_spec = |finishes: bool| FormalScratchSpec {
        min_align: 16,
        size_factors: [
            ScratchFactor::ArgDim { arg: 0, dim: 0 },
            ScratchFactor::ArgDim { arg: 0, dim: a_m_dim },
            ScratchFactor::ArgDim { arg: 1, dim: b_n_dim },
            ScratchFactor::Fixed(4u64.saturating_mul(u64::from(plan.splits))),
        ],
        needs_initialized: finishes,
        writes_output: !finishes,
        unique_writes: !finishes,
    };
    // Rebind the tiled kernel's single `DeviceRet(0)` (`p_ret_0`) as `Scratch(0)`.
    let rebind_ret_to_scratch = |abi: &mut FormalKernelAbi| {
        for role in &mut abi.param_roles {
            if matches!(role, FormalParamRole::DeviceRet(0)) {
                *role = FormalParamRole::Scratch(0);
            }
        }
        abi.ret_specs.clear();
        abi.scratch_specs = vec![scratch_spec(false)];
    };
    rebind_ret_to_scratch(&mut sums.formal_abi);
    rebind_ret_to_scratch(&mut sums_lowered.abi);

    // Launch 2 (`finish`): reduces `[B, splits, M, N]` in ascending `0..splits` order.
    let (vec4, col_blocks, finish_threads, col_threads, row_threads, col_loop) =
        batched_finish_geometry(spec, facts);
    let finish_isa = legalize_gemm_aux_request(
        crate::codegen::gemm::epilogue::gemm_finish_aux_isa_req(
            spec.target_sm,
            spec.dtype,
            finish_threads,
        ),
        facts,
        spec.dtype,
        spec.output_dtype,
    )?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_100a");
    let work_cols = if vec4 { spec.n / 4 } else { spec.n };
    let col_exact = !col_loop && col_blocks.saturating_mul(col_threads) == work_cols;
    let finish_key = format!(
        "rime_bgemm_finish_{}_{}_sp{}_gx{}_t{}_c{}{}{}_{}",
        spec.output_dtype.tag(),
        if vec4 { "v4" } else { "s1" },
        plan.splits,
        col_blocks,
        finish_threads,
        col_threads,
        if col_loop { "_cl" } else { "" },
        if col_exact { "" } else { "_tail" },
        arch,
    );
    let finish_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_bgemm_finish_{}", spec.output_dtype.tag()),
        &finish_key,
    );
    let finish_params = vec![
        PtxParam { name: "p_sums".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ];
    let in_mask = mma_dtype_mask(spec.dtype);
    let out_mask = spec_output_mask(spec.output_dtype);
    let d_any = DimConstraint::AnyPos;
    let [eq_b, eq_m, eq_n, eq_k] = [
        DimConstraint::EqArgDim { arg: 0, dim: 0 },
        DimConstraint::EqArgDim { arg: 0, dim: a_m_dim },
        DimConstraint::EqArgDim { arg: 1, dim: b_n_dim },
        DimConstraint::EqArgDim { arg: 0, dim: if spec.a_km { 1 } else { 2 } },
    ];
    let [fix_b, fix_m, fix_n, fix_k] = [spec.batch, spec.m, spec.n, spec.k]
        .map(|v| DimConstraint::Fixed(u64::from(v)));
    let a_dims = if spec.a_km {
        [fix_b, fix_k, fix_m, d_any, d_any]
    } else {
        [fix_b, fix_m, fix_k, d_any, d_any]
    };
    let b_b_rule = if b_group > 1 { DimConstraint::Fixed(u64::from(b_batch)) } else { eq_b };
    let b_dims = if spec.b_kn {
        [b_b_rule, eq_k, fix_n, d_any, d_any]
    } else {
        [b_b_rule, fix_n, eq_k, d_any, d_any]
    };
    let arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: a_dims, same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: b_dims, same_dtype_as_arg: Some(0) },
    ];
    let finish_abi = FormalKernelAbi {
        param_roles: vec![
            FormalParamRole::Scratch(0),
            FormalParamRole::DeviceRet(0),
            FormalParamRole::ScalarU32,
            FormalParamRole::ScalarU32,
        ],
        scalar_rules: vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Fixed(spec.m),
            ScalarParamRule::Fixed(spec.n),
        ],
        arg_specs,
        ret_specs: vec![FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(3),
            dims: [eq_b, eq_m, eq_n, d_any, d_any],
            same_dtype_as_arg: None,
        }],
        scratch_specs: vec![scratch_spec(true)],
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [finish_threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(col_blocks),
            GridDimRule::Fixed(spec.m / row_threads),
            GridDimRule::Fixed(spec.batch),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let finish = PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan: finish_isa,
        launch_plan: None,
        exec_family: facts.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: finish_threads,
        formal_abi: finish_abi,
        kernel_name: finish_name,
        params: finish_params,
    };
    let scratch_bytes = u64::from(spec.batch)
        .checked_mul(u64::from(spec.m))
        .and_then(|v| v.checked_mul(u64::from(spec.n)))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(u64::from(plan.splits)))
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;

    Ok(Some((
        SplitPair {
            sums,
            finish,
            sums_operands: vec![0, 1],
            finish_operands: vec![0, 1],
            scratch_bytes,
            zero_scratch: false,
        },
        sums_lowered,
    )))
}

/// Plans a deterministic 2-launch ordered partial-plane `SplitPair` for Blackwell Split-K 3D
/// `BatchedGemm` (`output_dtype ∈ {F32, Bf16, F16}`, plain epilogue, `!accumulate`, zero atomics,
/// zero `cuMemset`). Returns `Ok(None)` when unsplit single-launch execution applies.
pub fn plan_batched_gemm_pair_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<GemmPlanError>> {
    Ok(prepare_batched_pair(spec, facts)?.map(|(pair, _)| pair))
}

/// Emits the deterministic 2-launch ordered partial-plane `SplitPair` planned by
/// [`plan_batched_gemm_pair_with_facts`], each launch certified.
pub fn emit_batched_gemm_pair_with_facts(
    spec: BatchedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<GemmPlanError>> {
    let Some((pair, sums_lowered)) = prepare_batched_pair(spec, facts)? else {
        return Ok(None);
    };
    let SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch } = pair;
    let plan = sums
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let sums = certify_kernel(
        Emitter::BatchedGemm,
        facts,
        sums.isa_plan,
        sums_lowered.peak_tmem_columns,
        sums_lowered.kernel,
        sums_lowered.abi,
    )?;
    let (vec4, col_blocks, finish_threads, col_threads, row_threads, col_loop) =
        batched_finish_geometry(spec, facts);
    let finish_kernel = build_batched_finish(
        spec,
        plan.splits,
        (vec4, col_blocks, finish_threads, col_threads, row_threads, col_loop),
        finish.kernel_name,
        finish.params,
    );
    let finish = certify_kernel(
        Emitter::BatchedGemm,
        facts,
        finish.isa_plan,
        0,
        finish_kernel,
        finish.formal_abi,
    )?;
    Ok(Some(SplitPair {
        sums,
        finish,
        sums_operands,
        finish_operands,
        scratch_bytes,
        zero_scratch,
    }))
}

#[allow(clippy::too_many_arguments)]
fn build_batched_finish(
    spec: BatchedGemmSpec,
    splits: u32,
    (vec4, col_blocks, threads, col_threads, row_threads, col_loop): (bool, u32, u32, u32, u32, bool),
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let out_shift = spec.output_dtype.element_bytes().trailing_zeros();
    let work_cols = if vec4 { spec.n / 4 } else { spec.n };
    let col_exact = !col_loop && col_blocks.saturating_mul(col_threads) == work_cols;
    let has_col_guard = !col_exact || col_loop;
    let use_loop = splits > 32;
    let mut body = Vec::with_capacity(64);
    body.push("// Stage 5.4 Ordered Partial-Plane Batched GEMM Finish (strict 0..splits FP32 sum)".into());
    body.push("ld.param.u64 %rd_sums, [p_sums];".into());
    body.push("cvta.to.global.u64 %rd_sums, %rd_sums;".into());
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.z;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    if col_blocks > 1 {
        body.push("mov.u32 %r_cx, %ctaid.x;".into());
        if row_threads == 1 {
            body.push(format!("mad.lo.u32 %r_col, %r_cx, {col_threads}, %r_tid;"));
            body.push("mov.u32 %r_row, %r_cy;".into());
        } else {
            body.push(format!("and.b32 %r_lc, %r_tid, {};", col_threads - 1));
            body.push(format!("shr.u32 %r_lr, %r_tid, {};", col_threads.trailing_zeros()));
            body.push(format!("mad.lo.u32 %r_col, %r_cx, {col_threads}, %r_lc;"));
            body.push(format!("mad.lo.u32 %r_row, %r_cy, {row_threads}, %r_lr;"));
        }
    } else if row_threads == 1 {
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("mov.u32 %r_row, %r_cy;".into());
    } else {
        body.push(format!("and.b32 %r_col, %r_tid, {};", col_threads - 1));
        body.push(format!("shr.u32 %r_lr, %r_tid, {};", col_threads.trailing_zeros()));
        body.push(format!("mad.lo.u32 %r_row, %r_cy, {row_threads}, %r_lr;"));
    }
    if vec4 {
        body.push("shl.b32 %r_col, %r_col, 2;".into());
    }

    body.push("mul.wide.u32 %rd_plane_elems, %r_M, %r_N;".into());
    body.push("shl.b64 %rd_plane_stride, %rd_plane_elems, 2;".into());
    body.push(format!("mul.lo.u32 %r_tmp, %r_b, {splits};"));
    body.push("cvt.u64.u32 %rd_off, %r_tmp;".into());
    body.push("mul.lo.u64 %rd_off, %rd_off, %rd_plane_stride;".into());
    body.push("add.u64 %rd_sums, %rd_sums, %rd_off;".into());
    body.push("cvt.u64.u32 %rd_off, %r_b;".into());
    body.push("mul.lo.u64 %rd_off, %rd_off, %rd_plane_elems;".into());
    if out_shift > 0 {
        body.push(format!("shl.b64 %rd_off, %rd_off, {out_shift};"));
    }
    body.push("add.u64 %rd_out, %rd_out, %rd_off;".into());
    body.push("mul.wide.u32 %rd_row_off, %r_row, %r_N;".into());

    if col_loop {
        body.push("L_COL:".into());
    }
    if has_col_guard {
        body.push("setp.ge.u32 %p_oob, %r_col, %r_N;".into());
        body.push("@%p_oob bra L_EXIT;".into());
    }

    body.push("cvt.u64.u32 %rd_tmp, %r_col;".into());
    body.push("add.u64 %rd_in_plane, %rd_row_off, %rd_tmp;".into());
    body.push("shl.b64 %rd_tmp, %rd_in_plane, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_sums, %rd_tmp;".into());

    if vec4 {
        body.push("ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_ptr];".into());
        if use_loop {
            body.extend([
                "mov.u32 %r_sp, 1;".into(),
                "L_SP:".into(),
                "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                "ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];".into(),
                "add.f32 %f0, %f0, %f_v0;".into(),
                "add.f32 %f1, %f1, %f_v1;".into(),
                "add.f32 %f2, %f2, %f_v2;".into(),
                "add.f32 %f3, %f3, %f_v3;".into(),
                "add.u32 %r_sp, %r_sp, 1;".into(),
                format!("setp.lt.u32 %p_sp, %r_sp, {splits};"),
                "@%p_sp bra L_SP;".into(),
            ]);
        } else {
            for _ in 1..splits {
                body.extend([
                    "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                    "ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];".into(),
                    "add.f32 %f0, %f0, %f_v0;".into(),
                    "add.f32 %f1, %f1, %f_v1;".into(),
                    "add.f32 %f2, %f2, %f_v2;".into(),
                    "add.f32 %f3, %f3, %f_v3;".into(),
                ]);
            }
        }
    } else {
        body.push("ld.global.f32 %f0, [%rd_ptr];".into());
        if use_loop {
            body.extend([
                "mov.u32 %r_sp, 1;".into(),
                "L_SP:".into(),
                "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                "ld.global.f32 %f_v0, [%rd_ptr];".into(),
                "add.f32 %f0, %f0, %f_v0;".into(),
                "add.u32 %r_sp, %r_sp, 1;".into(),
                format!("setp.lt.u32 %p_sp, %r_sp, {splits};"),
                "@%p_sp bra L_SP;".into(),
            ]);
        } else {
            for _ in 1..splits {
                body.extend([
                    "add.u64 %rd_ptr, %rd_ptr, %rd_plane_stride;".into(),
                    "ld.global.f32 %f_v0, [%rd_ptr];".into(),
                    "add.f32 %f0, %f0, %f_v0;".into(),
                ]);
            }
        }
    }

    if out_shift > 0 {
        body.push(format!("shl.b64 %rd_off, %rd_in_plane, {out_shift};"));
        body.push("add.u64 %rd_ptr, %rd_out, %rd_off;".into());
    } else {
        body.push("add.u64 %rd_ptr, %rd_out, %rd_in_plane;".into());
    }

    if vec4 {
        match spec.output_dtype {
            GemmOutputDType::F32 => {
                body.push("st.global.v4.f32 [%rd_ptr], {%f0, %f1, %f2, %f3};".into());
            }
            GemmOutputDType::Bf16 => {
                body.push("cvt.rn.bf16x2.f32 %b_vp0, %f1, %f0;".into());
                body.push("cvt.rn.bf16x2.f32 %b_vp1, %f3, %f2;".into());
                body.push("st.global.v2.b32 [%rd_ptr], {%b_vp0, %b_vp1};".into());
            }
            GemmOutputDType::F16 => {
                body.push("cvt.rn.f16x2.f32 %b_vp0, %f1, %f0;".into());
                body.push("cvt.rn.f16x2.f32 %b_vp1, %f3, %f2;".into());
                body.push("st.global.v2.b32 [%rd_ptr], {%b_vp0, %b_vp1};".into());
            }
            _ => unreachable!("batched finish admits only F32/Bf16/F16"),
        }
    } else {
        match spec.output_dtype {
            GemmOutputDType::F32 => {
                body.push("st.global.f32 [%rd_ptr], %f0;".into());
            }
            GemmOutputDType::Bf16 => {
                body.push("cvt.rn.bf16.f32 %h0, %f0;".into());
                body.push("st.global.b16 [%rd_ptr], %h0;".into());
            }
            GemmOutputDType::F16 => {
                body.push("cvt.rn.f16.f32 %h0, %f0;".into());
                body.push("st.global.b16 [%rd_ptr], %h0;".into());
            }
            _ => unreachable!("batched finish admits only F32/Bf16/F16"),
        }
    }
    if col_loop {
        let col_step = if vec4 { col_threads * 4 } else { col_threads };
        body.push(format!("add.u32 %r_col, %r_col, {col_step};"));
        body.push("bra L_COL;".into());
    }
    if has_col_guard {
        body.push("L_EXIT:".into());
    }
    body.push("ret;".into());

    let mut preds: Vec<String> = Vec::new();
    if has_col_guard {
        preds.push("%p_oob".into());
    }
    let mut u32s: Vec<String> = [
        "%r_M", "%r_N", "%r_tid", "%r_b", "%r_lc", "%r_lr", "%r_cx", "%r_cy", "%r_col", "%r_row",
        "%r_tmp",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if use_loop {
        preds.push("%p_sp".into());
        u32s.push("%r_sp".into());
    }
    let mut reg_decls = Vec::new();
    if !preds.is_empty() {
        reg_decls.push(PtxRegDecl::Named { ty: PtxType::Pred, names: preds });
    }
    reg_decls.extend([
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1"]),
        PtxRegDecl::Named { ty: PtxType::U32, names: u32s },
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_sums",
                "%rd_out",
                "%rd_plane_elems",
                "%rd_plane_stride",
                "%rd_row_off",
                "%rd_in_plane",
                "%rd_tmp",
                "%rd_off",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f0", "%f1", "%f2", "%f3", "%f_v0", "%f_v1", "%f_v2", "%f_v3"],
        ),
    ]);
    crate::codegen::gemm::epilogue::finish_ptx_kernel(kernel_name, params, threads, reg_decls, body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::gemm::epilogue::GemmEpilogueScales;
    use crate::codegen::gemm::{
        GroupedGemmSpec, SplitKGemvSpec, emit_grouped_gmm_ptx, emit_grouped_tgmm_ptx,
        emit_splitk_gemv_ptx,
    };
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f32_to_bf16, f32_to_e4m3fn_satfinite,
        read_bf16s, read_f32s, run_ptx_grid, run_ptx_grid_3d,
    };
    use crate::codegen::reduction::ReductionIoDType;
    use crate::codegen::tma::{BufferContract, BufferDType};

    /// Binds kernel parameters strictly via `FormalKernelAbi::param_roles` + `tma_expectations`,
    /// returning `(owned_names, param_vals)` and the exact `[gx, gy, gz]` grid from `grid_rules`.
    fn run_abi_kernel(
        gk: &GeneratedKernel,
        arg_specs: &[(usize, [usize; 3], u32)],
        ret_specs: &[(usize, [usize; 3], u32)],
        scratch_bufs: &[usize],
        buffers: Vec<Vec<u8>>,
    ) -> crate::codegen::machine::launch::EvalResult {
        let abi = &gk.formal_abi;
        let kparams = &gk.module.kernels[0].params;
        let grid = [
            match abi.grid_rules[0] { GridDimRule::Fixed(v) => v, other => panic!("unexpected grid[0] {other:?}") },
            match abi.grid_rules[1] { GridDimRule::Fixed(v) => v, other => panic!("unexpected grid[1] {other:?}") },
            match abi.grid_rules[2] { GridDimRule::Fixed(v) => v, other => panic!("unexpected grid[2] {other:?}") },
        ];
        let mut vals: Vec<(&str, ParamVal)> = Vec::with_capacity(kparams.len());
        let mk_tma = |param_idx: usize, buf: usize, [batches, rows, cols]: [usize; 3], elem_bytes: u32| -> ParamVal {
            let tma = abi
                .tma_expectations
                .iter()
                .find(|e| usize::from(e.param_index) == param_idx)
                .unwrap_or_else(|| panic!("missing TMA expectation for param {param_idx}"));
            let map = if tma.rank == 3 {
                ParamVal::Tma3d {
                    buf,
                    batches: batches as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    box_rows: tma.box_dim[1],
                    box_cols: tma.box_dim[0],
                    elem_bytes,
                }
            } else {
                ParamVal::Tma2d {
                    buf,
                    rows: rows as u32,
                    cols: cols as u32,
                    box_rows: tma.box_dim[1],
                    box_cols: tma.box_dim[0],
                    elem_bytes,
                }
            };
            ParamVal::Swizzled(Box::new(map), tma.swizzle)
        };
        for (pi, (param, role)) in kparams.iter().zip(&abi.param_roles).enumerate() {
            let pv = match *role {
                FormalParamRole::DeviceArg(i) => ParamVal::Buf(arg_specs[usize::from(i)].0),
                FormalParamRole::TmaInput(i) => {
                    let (buf, dims, eb) = arg_specs[usize::from(i)];
                    mk_tma(pi, buf, dims, eb)
                }
                FormalParamRole::DeviceRet(i) => ParamVal::Buf(ret_specs[usize::from(i)].0),
                FormalParamRole::TmaOutput(i) => {
                    let (buf, dims, eb) = ret_specs[usize::from(i)];
                    mk_tma(pi, buf, dims, eb)
                }
                FormalParamRole::Scratch(i) => ParamVal::Buf(scratch_bufs[usize::from(i)]),
                other => panic!("unexpected param role {other:?} in tiled specialized kernel"),
            };
            vals.push((param.name.as_str(), pv));
        }
        run_ptx_grid_3d(&gk.ptx_text, grid, gk.threads_per_block, gk.smem_bytes, &vals, buffers)
    }

    fn decode_ue4m3(byte: u8) -> f64 {
        let exp = (byte >> 3) & 0xF;
        let man = byte & 0x7;
        if exp == 0 {
            (man as f64) * 2.0_f64.powi(-9)
        } else {
            (1.0 + (man as f64) / 8.0) * 2.0_f64.powi((exp as i32) - 7)
        }
    }

    fn decode_e2m1(nib: u8) -> f64 {
        const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = MAG[(nib & 7) as usize];
        if (nib & 8) != 0 { -v } else { v }
    }

    fn decode_ue8m0(byte: u8) -> f64 {
        if byte == 0 {
            2.0_f64.powi(-127)
        } else {
            2.0_f64.powi((byte as i32) - 127)
        }
    }

    #[test]
    fn behavioral_witness_quantized_mxfp8_and_nvfp4_decode_gemv() {
        let (m, n, k) = (2usize, 16usize, 128usize);
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)))
            .collect();
        let x_bytes = bf16_bytes(&x_f32);
        let w_e4m3: Vec<u8> = (0..n * k)
            .map(|i| f32_to_e4m3fn_satfinite((((i * 11 + 5) % 17) as f32 - 8.0) * 0.25))
            .collect();
        let sf_pool: [u8; 4] = [126, 127, 128, 125];
        let wsf: Vec<u8> = (0..n * (k / 32))
            .map(|i| sf_pool[(i * 3 + 1) % sf_pool.len()])
            .collect();

        for target_sm in [TargetSm::Sm100a, TargetSm::Sm80] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let gk = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest { requested_splits: 1, ..req },
                round_pre_act: false,
            })
            .unwrap();
            let res = run_ptx_grid(
                &gk.ptx_text,
                [(n as u32).div_ceil(16), m as u32],
                64,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_wsf", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m_src", ParamVal::U32(m as u32)),
                    ("p_m_out", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_groups", ParamVal::U32(1)),
                ],
                vec![x_bytes.clone(), w_e4m3.clone(), wsf.clone(), vec![0u8; m * n * 4]],
            );
            let out = read_f32s(&res.buffers[3]);
            for r in 0..m {
                for c in 0..n {
                    let mut exp = 0.0_f64;
                    for kk in 0..k {
                        let wv = e4m3fn_to_f32(w_e4m3[c * k + kk]) as f64
                            * decode_ue8m0(wsf[c * (k / 32) + kk / 32]);
                        exp += (x_f32[r * k + kk] as f64) * wv;
                    }
                    assert!(
                        (out[r * n + c] as f64 - exp).abs() < 1e-3,
                        "{target_sm} MXFP8 GEMV mismatch at ({r},{c}): got {} vs {exp}",
                        out[r * n + c]
                    );
                }
            }
        }

        let (g, m_src, m_out, n_full, k_fp4) = (4usize, 2usize, 4usize, 32usize, 128usize);
        let out_n = n_full / 2;
        let x2_f32: Vec<f32> = (0..m_src * k_fp4)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 13) as f32 - 6.0) * 0.125)))
            .collect();
        let x2_bytes = bf16_bytes(&x2_f32);
        let mut w_fp4 = vec![0u8; g * n_full * (k_fp4 / 2)];
        let ue4_pool: [u8; 4] = [0x38, 0x3C, 0x34, 0x40];
        let mut wsf_fp4 = vec![0u8; g * n_full * (k_fp4 / 16)];
        for e in 0..g {
            for r in 0..n_full {
                for kb in 0..(k_fp4 / 16) {
                    wsf_fp4[(e * n_full + r) * (k_fp4 / 16) + kb] =
                        ue4_pool[(e + r + kb) % ue4_pool.len()];
                }
                for kk in 0..k_fp4 {
                    let nib = ((e * 3 + r * 5 + kk * 7) % 16) as u8;
                    let idx = (e * n_full + r) * (k_fp4 / 2) + (kk >> 1);
                    w_fp4[idx] |= nib << ((kk & 1) * 4);
                }
            }
        }
        let routes_i32: [i32; 4] = [2, -1, 0, 3];
        let mut routes_bytes = Vec::with_capacity(16);
        for &r in &routes_i32 {
            routes_bytes.extend_from_slice(&r.to_le_bytes());
        }
        let w_tscale = 0.375_f32;
        let req_fp4 = GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::SwigluPacked,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            gather_mode: GemmGatherMode::GatheredRows,
            m: m_out as u32,
            n: n_full as u32,
            k: k_fp4 as u32,
            groups: g as u32,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let gk_fp4 = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest { requested_splits: 1, ..req_fp4 },
            round_pre_act: false,
        })
        .unwrap();
        let res_fp4 = run_ptx_grid(
            &gk_fp4.ptx_text,
            [(out_n as u32).div_ceil(16), m_out as u32],
            64,
            0,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_routes", ParamVal::Buf(2)),
                ("p_wsf", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_m_src", ParamVal::U32(m_src as u32)),
                ("p_m_out", ParamVal::U32(m_out as u32)),
                ("p_n", ParamVal::U32(n_full as u32)),
                ("p_k", ParamVal::U32(k_fp4 as u32)),
                ("p_groups", ParamVal::U32(g as u32)),
                ("p_w_tscale", ParamVal::U32(w_tscale.to_bits())),
            ],
            vec![x2_bytes, w_fp4.clone(), routes_bytes, wsf_fp4.clone(), vec![0u8; m_out * out_n * 4]],
        );
        let out_fp4 = read_f32s(&res_fp4.buffers[4]);
        for mo in 0..m_out {
            let exp_id = routes_i32[mo];
            let src_r = mo / 2;
            for c in 0..out_n {
                let exp_val = if exp_id < 0 || (exp_id as usize) >= g {
                    0.0_f64
                } else {
                    let e = exp_id as usize;
                    let mut g_dot = 0.0_f64;
                    let mut u_dot = 0.0_f64;
                    for kk in 0..k_fp4 {
                        let xv = x2_f32[src_r * k_fp4 + kk] as f64;
                        let g_nib = (w_fp4[(e * n_full + c) * (k_fp4 / 2) + (kk >> 1)] >> ((kk & 1) * 4)) & 0xF;
                        let g_sf = decode_ue4m3(wsf_fp4[(e * n_full + c) * (k_fp4 / 16) + kk / 16]);
                        g_dot += xv * decode_e2m1(g_nib) * g_sf;
                        let u_nib = (w_fp4[(e * n_full + out_n + c) * (k_fp4 / 2) + (kk >> 1)] >> ((kk & 1) * 4)) & 0xF;
                        let u_sf = decode_ue4m3(wsf_fp4[(e * n_full + out_n + c) * (k_fp4 / 16) + kk / 16]);
                        u_dot += xv * decode_e2m1(u_nib) * u_sf;
                    }
                    let g_s = g_dot * (w_tscale as f64);
                    let u_s = u_dot * (w_tscale as f64);
                    (g_s / (1.0 + (-g_s).exp())) * u_s
                };
                assert!(
                    (out_fp4[mo * out_n + c] as f64 - exp_val).abs() < 1e-2,
                    "NVFP4 routed SwiGLU GEMV mismatch at ({mo},{c}): got {} vs {exp_val}",
                    out_fp4[mo * out_n + c]
                );
            }
        }
    }

    #[test]
    fn behavioral_witness_syrk_chained_qkv_and_batched_gemm() {
        let all_targets = [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm120a];
        syrk_chained_qkv_and_batched_match(64, 64, &all_targets);
        syrk_chained_qkv_and_batched_match(64, 65, &all_targets);
        syrk_chained_qkv_and_batched_match(128, 64, &[TargetSm::Sm120a, TargetSm::Sm90a]);
    }

    fn syrk_chained_qkv_and_batched_match(m: usize, k: usize, targets: &[TargetSm]) {
        // 1. SYRK `C[M,M] = A[M,K] @ A^T + C_in`.
        let a_f32: Vec<f32> = (0..m * k)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 7) % 17) as f32 - 8.0) * 0.125)))
            .collect();
        let a_bytes = bf16_bytes(&a_f32);
        let mut c_in_f32 = vec![0.0_f32; m * m];
        for r in 0..m {
            for c in r..m {
                let v = ((r * 3 + c * 5) % 11) as f32 * 0.25 - 1.0;
                c_in_f32[r * m + c] = v;
                c_in_f32[c * m + r] = v;
            }
        }
        let c_in_bytes: Vec<u8> = c_in_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        for &target_sm in targets {
            let syrk_tile = if matches!(target_sm, TargetSm::Sm90a) && m >= 128 { 128 } else { 64 };
            let gk = emit_syrk_ptx(SyrkSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                batch: None,
                m: m as u32,
                k: k as u32,
                a_km: false,
                accumulate: true,
                uses_pdl: false,
                requested_tile: syrk_tile,
            })
            .unwrap();
            if matches!(target_sm, TargetSm::Sm120a) {
                assert_eq!(gk.threads_per_block, 128);
            } else if matches!(target_sm, TargetSm::Sm90a) && m >= 128 && k.is_multiple_of(8) {
                assert_eq!(gk.threads_per_block, 384);
            }
            let res = run_abi_kernel(
                &gk,
                &[(0, [1, m, k], 2), (1, [1, m, m], 4)],
                &[(2, [1, m, m], 4)],
                &[],
                vec![a_bytes.clone(), c_in_bytes.clone(), vec![0u8; m * m * 4]],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..m {
                    assert_eq!(out[r * m + c], out[c * m + r], "{target_sm} SYRK asymmetry at ({r},{c})");
                    let mut exp = c_in_f32[r * m + c] as f64;
                    for kk in 0..k {
                        exp += (a_f32[r * k + kk] as f64) * (a_f32[c * k + kk] as f64);
                    }
                    assert!(
                        (out[r * m + c] as f64 - exp).abs() < 1e-3,
                        "{target_sm} SYRK mismatch at ({r},{c}): got {} vs {exp}",
                        out[r * m + c]
                    );
                }
            }
        }

        // 2. Chained QKV GEMM (`N_q=64, N_k=32, N_v=32`, has_bias=true).
        let (nq, nk, nv) = (64usize, 32usize, 32usize);
        let mk_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (seed + 3) + seed) % 15) as f32 - 7.0) * 0.125)))
                .collect()
        };
        let wq = mk_mat(nq, k, 1);
        let wk = mk_mat(nk, k, 2);
        let wv = mk_mat(nv, k, 4);
        let bq: Vec<f32> = (0..nq).map(|i| (i as f32) * 0.05 - 1.0).collect();
        let bk: Vec<f32> = (0..nk).map(|i| (i as f32) * 0.03 + 0.25).collect();
        let bv: Vec<f32> = (0..nv).map(|i| -(i as f32) * 0.04 + 0.5).collect();
        let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        for &target_sm in targets {
            let gk = emit_chained_gemm_ptx(ChainedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                num_outputs: 3,
                m: m as u32,
                k: k as u32,
                n_dims: vec![nq as u32, nk as u32, nv as u32],
                has_bias: true,
                uses_pdl: false,
            })
            .unwrap();
            if matches!(target_sm, TargetSm::Sm120a) {
                assert_eq!(gk.threads_per_block, 128);
            }
            let res = run_abi_kernel(
                &gk,
                &[
                    (0, [1, m, k], 2),
                    (1, [1, nq, k], 2),
                    (2, [1, nk, k], 2),
                    (3, [1, nv, k], 2),
                    (4, [1, 1, nq], 4),
                    (5, [1, 1, nk], 4),
                    (6, [1, 1, nv], 4),
                ],
                &[(7, [1, m, nq], 4), (8, [1, m, nk], 4), (9, [1, m, nv], 4)],
                &[],
                vec![
                    a_bytes.clone(),
                    bf16_bytes(&wq),
                    bf16_bytes(&wk),
                    bf16_bytes(&wv),
                    to_f32_bytes(&bq),
                    to_f32_bytes(&bk),
                    to_f32_bytes(&bv),
                    vec![0u8; m * nq * 4],
                    vec![0u8; m * nk * 4],
                    vec![0u8; m * nv * 4],
                ],
            );
            for (bi, (n_out, w_ref, b_ref)) in [
                (7usize, (nq, &wq, &bq)),
                (8usize, (nk, &wk, &bk)),
                (9usize, (nv, &wv, &bv)),
            ] {
                let got = read_f32s(&res.buffers[bi]);
                for r in 0..m {
                    for c in 0..n_out {
                        let mut exp = b_ref[c] as f64;
                        for kk in 0..k {
                            exp += (a_f32[r * k + kk] as f64) * (w_ref[c * k + kk] as f64);
                        }
                        assert!(
                            (got[r * n_out + c] as f64 - exp).abs() < 1e-3,
                            "{target_sm} ChainedGemm out {bi} mismatch at ({r},{c}): got {} vs {exp}",
                            got[r * n_out + c]
                        );
                    }
                }
            }
        }

        // 3. 3D Batched GEMM (`B=2, M=m, N=64, K=k`, Bias + accumulate).
        let (batch, bn) = (2usize, 64usize);
        let ba = mk_mat(batch * m, k, 5);
        let bb = mk_mat(batch * bn, k, 8);
        let bbias: Vec<f32> = (0..batch * bn).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let bacc: Vec<f32> = (0..batch * m * bn).map(|i| ((i % 7) as f32) * 0.1).collect();
        for &target_sm in targets {
            let gk = emit_batched_gemm_ptx(BatchedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Bias,
                batch: batch as u32,
                b_batch: 0,
                m: m as u32,
                n: bn as u32,
                k: k as u32,
                a_km: false,
                b_kn: false,
                accumulate: true,
                uses_pdl: false,
                accurate: false,
                deterministic: false,
            })
            .unwrap();
            if matches!(target_sm, TargetSm::Sm120a) {
                assert_eq!(gk.threads_per_block, 128);
            } else if matches!(target_sm, TargetSm::Sm90a) && m >= 128 && k.is_multiple_of(8) {
                assert_eq!(gk.threads_per_block, 384);
            }
            let buffers = vec![
                bf16_bytes(&ba),
                bf16_bytes(&bb),
                to_f32_bytes(&bbias),
                to_f32_bytes(&bacc),
                vec![0u8; batch * m * bn * 4],
            ];
            let res = run_abi_kernel(
                &gk,
                &[
                    (0, [batch, m, k], 2),
                    (1, [batch, bn, k], 2),
                    (2, [1, batch, bn], 4),
                    (3, [batch, m, bn], 4),
                ],
                &[(4, [batch, m, bn], 4)],
                &[],
                buffers,
            );
            let got = read_f32s(&res.buffers[4]);
            for b in 0..batch {
                for r in 0..m {
                    for c in 0..bn {
                        let at = (b * m + r) * bn + c;
                        let mut exp = (bbias[b * bn + c] + bacc[at]) as f64;
                        for kk in 0..k {
                            let (row, col) = ((b * m + r) * k, (b * bn + c) * k);
                            exp += (ba[row + kk] as f64) * (bb[col + kk] as f64);
                        }
                        assert!(
                            (got[at] as f64 - exp).abs() < 1e-3,
                            "{target_sm} BatchedGemm mismatch at ({b},{r},{c}): got {} vs {exp}",
                            got[at]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn witness_grouped_gmm_and_tgmm_blackwell_2cta_cluster_multicast() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::SwigluPacked,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 1024,
            n: 256,
            k: 128,
            groups: 4,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: true,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 256,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let assert_typed_2cta = |label: &str, kern: &GeneratedKernel, expect_direct_2cta_tma: bool| {
            use crate::codegen::inst::{PtxInst, PtxStmt};
            assert_eq!(kern.formal_abi.required_cluster, [2, 1, 1], "{label} cluster ABI");
            assert_eq!(
                kern.module.kernels[0].directives.reqnctapercluster,
                Some([2, 1, 1]),
                "{label} cluster directive"
            );
            let stmts = kern.module.kernels[0]
                .body
                .stmts()
                .unwrap_or_else(|e| panic!("{label} PTX parse failed: {e}"));
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::Tcgen05Mma { group: 2, .. }, .. }
                )),
                "{label} must emit typed cta_group::2 MMA"
            );
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::Tcgen05Commit { group: 2, peers: Some(_), .. }, .. }
                )),
                "{label} must emit typed cta_group::2 multicast commit"
            );
            if expect_direct_2cta_tma {
                assert!(
                    stmts.iter().any(|s| matches!(
                        s,
                        PtxStmt::Op { inst: PtxInst::TmaLoad { cta_group_2: true, .. }, .. }
                    )),
                    "{label} must emit typed cta_group::2 TMA load"
                );
            }
        };
        let gmm_plan = derive_gemm_plan(gmm_req, b300).unwrap();
        assert!(gmm_plan.uses_cta_group_2);
        assert_eq!((gmm_plan.tile_m, gmm_plan.cluster_ctas), (256, 2));
        let gmm_k = emit_grouped_gmm_ptx(GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: gmm_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert_typed_2cta("sm103 grouped_gmm swiglu 2-CTA", &gmm_k, true);

        let tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            epilogue: GemmEpilogue::Plain,
            output_dtype: GemmOutputDType::F32,
            m: 2048,
            n: 256,
            k: 128,
            groups: 4,
            requested_tile_m: 256,
            ..gmm_req
        };
        let tgmm_plan = derive_gemm_plan(tgmm_req, b300).unwrap();
        assert!(tgmm_plan.uses_cta_group_2);
        assert_eq!((tgmm_plan.tile_m, tgmm_plan.cluster_ctas), (256, 2));
        let tgmm_k = emit_grouped_tgmm_ptx(GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: tgmm_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert_typed_2cta("sm103 grouped_tgmm 2-CTA", &tgmm_k, false);
    }

    #[test]
    fn a_kernel_gradient_whose_rows_lie_mn_major_multiplies_one_ctas_wide_tiles() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 8192,
            n: 2048,
            k: 512,
            groups: 32,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let plan = derive_gemm_plan(req, b300).unwrap();
        assert_eq!((plan.tile_m, plan.tile_n, plan.cluster_ctas, plan.uses_cta_group_2), (128, 256, 1, false));
        let narrow = derive_gemm_plan(GemmPlanRequest { k: 192, ..req }, b300).unwrap();
        assert_eq!((narrow.tile_m, narrow.tile_n, narrow.uses_cta_group_2), (128, 128, false));
        let gathered =
            derive_gemm_plan(GemmPlanRequest { gather_mode: GemmGatherMode::GatheredSteps, ..req }, b300).unwrap();
        assert_eq!(
            (gathered.tile_m, gathered.tile_n, gathered.cluster_ctas, gathered.uses_cta_group_2),
            (128, 256, 1, false)
        );
        let paired = derive_gemm_plan(
            GemmPlanRequest { gather_mode: GemmGatherMode::GatheredSteps, requested_tile_m: 256, ..req },
            b300,
        )
        .unwrap();
        assert!(paired.uses_cta_group_2);
    }

    #[test]
    fn chained_gemm_four_outputs_non_first_widest_emulated() {
        let (m, k) = (64usize, 64usize);
        let widths = [32usize, 64, 32, 96];
        let mk_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (seed + 5) + seed) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        let x = mk_mat(m, k, 1);
        let ws: Vec<Vec<f32>> = widths.iter().enumerate().map(|(p, &n)| mk_mat(n, k, 2 + p)).collect();
        let buf2 = |dt: BufferDType, d0: usize, d1: usize| BufferContract {
            dtype: dt,
            rank: 2,
            dims: [d0 as u64, d1 as u64, 0, 0, 0],
        };
        for target_sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            let spec = ChainedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                num_outputs: 4,
                m: m as u32,
                k: k as u32,
                n_dims: widths.iter().map(|&n| n as u32).collect(),
                has_bias: false,
                uses_pdl: false,
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let planned = plan_chained_gemm_with_facts(&spec, facts).unwrap();
            let lp = planned.launch_plan.unwrap();
            let gk = emit_chained_gemm_ptx(spec).unwrap();
            let mut arg_contracts = vec![buf2(BufferDType::Bf16, m, k)];
            let mut ret_contracts = Vec::with_capacity(widths.len());
            for &n in &widths {
                arg_contracts.push(buf2(BufferDType::Bf16, n, k));
                ret_contracts.push(buf2(BufferDType::F32, m, n));
            }
            let [gx, gy, gz] = gk
                .formal_abi
                .eval_launch(target_sm, &arg_contracts, &ret_contracts, &[], None)
                .unwrap()
                .grid();
            assert_eq!(gz, 1);
            let max_n = *widths.iter().max().unwrap();
            assert_eq!(gx, m.div_ceil(lp.tile_m as usize) as u32);
            assert_eq!(gy, max_n.div_ceil(lp.tile_n as usize) as u32);
            let mut arg_specs = vec![(0usize, [1, m, k], 2u32)];
            let mut ret_specs = Vec::new();
            let mut bufs = vec![bf16_bytes(&x)];
            for (p, &n) in widths.iter().enumerate() {
                arg_specs.push((1 + p, [1, n, k], 2));
                bufs.push(bf16_bytes(&ws[p]));
            }
            for (p, &n) in widths.iter().enumerate() {
                ret_specs.push((5 + p, [1, m, n], 4));
                bufs.push(vec![0u8; m * n * 4]);
            }
            let res = run_abi_kernel(&gk, &arg_specs, &ret_specs, &[], bufs);
            for (p, &n) in widths.iter().enumerate() {
                let got = read_f32s(&res.buffers[5 + p]);
                for r in 0..m {
                    for c in 0..n {
                        let exp: f32 = (0..k).map(|kk| x[r * k + kk] * ws[p][c * k + kk]).sum();
                        assert!(got[r * n + c].is_finite(), "non-finite at out {p} ({r},{c})");
                        assert!(
                            (got[r * n + c] - exp).abs() < 1e-2,
                            "{target_sm:?} 4-out non-first-widest out {p} mismatch at ({r},{c}): got {} vs {exp}",
                            got[r * n + c]
                        );
                    }
                }
            }
        }

        // Derived tile-width fitting: P=13 Hopper BF16 fits cleanly at tile_n=16.
        let p13_widths: Vec<u32> = (0..13).map(|i| if i == 10 { 64 } else { 32 }).collect();
        let p13_spec = ChainedGemmSpec {
            target_sm: TargetSm::Sm90a,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            num_outputs: 13,
            m: 64,
            k: 64,
            n_dims: p13_widths.clone(),
            has_bias: false,
            uses_pdl: false,
        };
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let p13_plan = plan_chained_gemm_with_facts(&p13_spec, h100).unwrap();
        assert_eq!(p13_plan.launch_plan.unwrap().tile_n, 16);
        let p13_gk = emit_chained_gemm_ptx(p13_spec).unwrap();
        let mut p13_args = vec![buf2(BufferDType::Bf16, 64, 64)];
        let mut p13_rets = Vec::with_capacity(13);
        for &w in &p13_widths {
            p13_args.push(buf2(BufferDType::Bf16, w as usize, 64));
            p13_rets.push(buf2(BufferDType::Bf16, 64, w as usize));
        }
        let p13_grid = p13_gk
            .formal_abi
            .eval_launch(TargetSm::Sm90a, &p13_args, &p13_rets, &[], None)
            .unwrap()
            .grid();
        assert_eq!(p13_grid, [1, 4, 1]);
    }

    #[test]
    fn batched_gemm_all_layouts_behavioral_ptx_eval() {
        let mk_mat = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + seed * 13) % 19) as f32 - 9.0) * 0.125)))
                .collect()
        };
        let run_case = |target_sm: TargetSm,
                        dtype: MmaDType,
                        [batch, m, n, k]: [usize; 4],
                        (a_km, b_kn): (bool, bool),
                        expect_tma: bool,
                        tol: f64| {
            let spec = BatchedGemmSpec {
                target_sm,
                dtype,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                batch: batch as u32,
                b_batch: 0,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                a_km,
                b_kn,
                accumulate: false,
                uses_pdl: false,
                accurate: false,
                deterministic: false,
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let planned = plan_batched_gemm_with_facts(spec, facts).unwrap();
            let plan = planned.launch_plan.unwrap();
            let grid = [
                (m as u32).div_ceil(plan.tile_m),
                (n as u32).div_ceil(plan.tile_n),
                batch as u32,
            ];
            assert_eq!(plan.splits, 1, "{target_sm} {dtype:?} batched plan must keep splits == 1");
            assert_eq!(plan.active_ctas, grid[0] * grid[1] * grid[2]);
            let gk = emit_batched_gemm_ptx_with_facts(spec, facts).unwrap();
            assert_eq!(gk.uses_tma, expect_tma, "{target_sm} {dtype:?} ({m},{n},{k}) a_km={a_km} b_kn={b_kn}");
            let a_dims = if a_km { [batch, k, m] } else { [batch, m, k] };
            let b_dims = if b_kn { [batch, k, n] } else { [batch, n, k] };
            let elem_bytes = if dtype == MmaDType::Bf16 { 2u32 } else { 1u32 };
            let (a_bytes, b_bytes, a_f64, b_f64): (Vec<u8>, Vec<u8>, Vec<f64>, Vec<f64>) =
                if dtype == MmaDType::Bf16 {
                    let ba = mk_mat(batch * m * k, 3 + usize::from(a_km));
                    let bb = mk_mat(batch * n * k, 11 + usize::from(b_kn));
                    (
                        bf16_bytes(&ba),
                        bf16_bytes(&bb),
                        ba.iter().map(|&v| v as f64).collect(),
                        bb.iter().map(|&v| v as f64).collect(),
                    )
                } else {
                    let a_u8: Vec<u8> = (0..batch * k * m)
                        .map(|i| f32_to_e4m3fn_satfinite((((i * 5 + 3) % 13) as f32 - 6.0) * 0.25))
                        .collect();
                    let b_u8: Vec<u8> = (0..batch * k * n)
                        .map(|i| f32_to_e4m3fn_satfinite((((i * 7 + 1) % 11) as f32 - 5.0) * 0.25))
                        .collect();
                    let af = a_u8.iter().map(|&b| e4m3fn_to_f32(b) as f64).collect();
                    let bf = b_u8.iter().map(|&b| e4m3fn_to_f32(b) as f64).collect();
                    (a_u8, b_u8, af, bf)
                };
            let res = run_abi_kernel(
                &gk,
                &[(0, a_dims, elem_bytes), (1, b_dims, elem_bytes)],
                &[(2, [batch, m, n], 4)],
                &[],
                vec![a_bytes, b_bytes, vec![0u8; batch * m * n * 4]],
            );
            let got = read_f32s(&res.buffers[2]);
            for b in 0..batch {
                for r in 0..m {
                    for c in 0..n {
                        let mut exp = 0.0f64;
                        for kk in 0..k {
                            let av = if a_km { a_f64[(b * k + kk) * m + r] } else { a_f64[(b * m + r) * k + kk] };
                            let bv = if b_kn { b_f64[(b * k + kk) * n + c] } else { b_f64[(b * n + c) * k + kk] };
                            exp += av * bv;
                        }
                        let actual = got[(b * m + r) * n + c] as f64;
                        assert!(
                            (actual - exp).abs() < tol,
                            "{target_sm} {dtype:?} ({m},{n},{k}) a_km={a_km} b_kn={b_kn} mismatch at ({b},{r},{c}): got {actual} vs {exp}"
                        );
                    }
                }
            }
        };

        for &(target_sm, dims, expect_tma) in &[
            (TargetSm::Sm103a, [2, 128, 64, 64], true),
            (TargetSm::Sm103a, [2, 65, 67, 65], false),
            (TargetSm::Sm90a, [2, 128, 64, 64], true),
            (TargetSm::Sm90a, [2, 65, 67, 65], false),
            (TargetSm::Sm80, [2, 65, 67, 65], false),
            (TargetSm::Sm120a, [2, 64, 64, 64], false),
        ] {
            for layouts in [(false, true), (true, false), (true, true)] {
                run_case(target_sm, MmaDType::Bf16, dims, layouts, expect_tma, 1e-3);
            }
        }
        for &(target_sm, dtype, k, expect_tma) in &[
            (TargetSm::Sm90a, MmaDType::F8E4M3, 64usize, false),
            (TargetSm::Sm90a, MmaDType::F8E4M3, 1025usize, false),
            (TargetSm::Sm103a, MmaDType::F8E4M3, 1025usize, true),
            (TargetSm::Sm90a, MmaDType::Bf16, 1025usize, true),
        ] {
            run_case(target_sm, dtype, [2, 64, 64, k], (true, true), expect_tma, 1e-2);
        }
    }

    #[test]
    fn batched_and_km_syrk_behavioral_ptx_eval() {
        let mk_mat = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + seed * 11) % 17) as f32 - 8.0) * 0.125)))
                .collect()
        };
        let run_case = |target_sm: TargetSm,
                        batch: Option<usize>,
                        m: usize,
                        k: usize,
                        a_km: bool,
                        accumulate: bool,
                        expect_tma: bool| {
            let b_cnt = batch.unwrap_or(1);
            let spec = SyrkSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                batch: batch.map(|b| b as u32),
                m: m as u32,
                k: k as u32,
                a_km,
                accumulate,
                uses_pdl: false,
                requested_tile: 0,
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let planned = plan_syrk_with_facts(spec, facts).unwrap();
            let plan = planned.launch_plan.unwrap();
            let tiles = (m as u32).div_ceil(plan.tile_m);
            assert_eq!(plan.splits, 1);
            assert_eq!(plan.active_ctas, tiles * tiles * b_cnt as u32);
            let gk = emit_syrk_ptx_with_facts(spec, facts).unwrap();
            assert_eq!(gk.uses_tma, expect_tma, "{target_sm} batch={batch:?} ({m},{k}) a_km={a_km}");

            let a_f32 = mk_mat(b_cnt * m * k, 3 + usize::from(a_km) + b_cnt);
            let a_bytes = bf16_bytes(&a_f32);
            let mut acc_f32 = vec![0.0f32; b_cnt * m * m];
            if accumulate {
                for b in 0..b_cnt {
                    for r in 0..m {
                        for c in 0..m {
                            acc_f32[(b * m + r) * m + c] =
                                (((b * 7 + r * 13 + c * 5) % 19) as f32 - 9.0) * 0.25;
                        }
                    }
                }
            }
            let acc_bytes: Vec<u8> = acc_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (rows, cols) = if a_km { (k, m) } else { (m, k) };
            for &inplace in if accumulate { [false, true].as_slice() } else { [false].as_slice() } {
                let mut buffers = vec![a_bytes.clone()];
                let mut arg_specs = vec![(0usize, [b_cnt, rows, cols], 2u32)];
                let out_idx = if accumulate && inplace {
                    let idx = buffers.len();
                    buffers.push(acc_bytes.clone());
                    arg_specs.push((idx, [b_cnt, m, m], 4));
                    idx
                } else {
                    if accumulate {
                        arg_specs.push((buffers.len(), [b_cnt, m, m], 4));
                        buffers.push(acc_bytes.clone());
                    }
                    let idx = buffers.len();
                    buffers.push(vec![0u8; b_cnt * m * m * 4]);
                    idx
                };
                let res = run_abi_kernel(&gk, &arg_specs, &[(out_idx, [b_cnt, m, m], 4)], &[], buffers);
                let got = read_f32s(&res.buffers[out_idx]);
                for b in 0..b_cnt {
                    for r in 0..m {
                        for c in 0..m {
                            let mut exp = if accumulate { acc_f32[(b * m + r) * m + c] as f64 } else { 0.0 };
                            for kk in 0..k {
                                let av = if a_km { a_f32[(b * k + kk) * m + r] } else { a_f32[(b * m + r) * k + kk] } as f64;
                                let bv = if a_km { a_f32[(b * k + kk) * m + c] } else { a_f32[(b * m + c) * k + kk] } as f64;
                                exp += av * bv;
                            }
                            let actual = got[(b * m + r) * m + c] as f64;
                            assert!(
                                (actual - exp).abs() < 1e-3,
                                "{target_sm} batch={batch:?} ({m},{k}) a_km={a_km} acc={accumulate} inplace={inplace} mismatch at ({b},{r},{c}): {actual} vs {exp}"
                            );
                        }
                    }
                }
            }
        };

        for &(sm, expect_tma) in &[(TargetSm::Sm103a, true), (TargetSm::Sm90a, true), (TargetSm::Sm80, false)] {
            run_case(sm, None, 64, 64, true, false, expect_tma);
            run_case(sm, Some(2), 64, 64, false, true, expect_tma);
            run_case(sm, Some(2), 64, 96, true, false, expect_tma);
            run_case(sm, Some(2), 64, 65, false, false, false);
            run_case(sm, Some(2), 65, 65, true, false, false);
        }
    }

    #[test]
    fn blackwell_batched_gemm_split_k_behavioral_ptx_eval() {
        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let (batch, m, n, k_plan) = (3usize, 64usize, 64usize, 512usize);
        let spec = BatchedGemmSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            batch: batch as u32,
            b_batch: 0,
            m: m as u32,
            n: n as u32,
            k: k_plan as u32,
            a_km: false,
            b_kn: false,
            accumulate: false,
            uses_pdl: false,
            accurate: false,
            deterministic: false,
        };
        let planned = plan_batched_gemm_with_facts(spec, facts).unwrap();
        let lp = planned.launch_plan.unwrap();
        assert!(lp.splits > 1, "B=3 M=64 N=64 K=512 on B300 must split K, got {lp:?}");
        assert_eq!(lp.active_ctas, (batch as u32) * lp.splits);
        assert_eq!(planned.formal_abi.zeroed_ret_indices, vec![0]);
        let det_planned = plan_batched_gemm_with_facts(BatchedGemmSpec { deterministic: true, ..spec }, facts).unwrap();
        assert_eq!(det_planned.launch_plan.unwrap().splits, 1);
        assert!(det_planned.formal_abi.zeroed_ret_indices.is_empty());

        let make_ab = |k_len: usize| -> (Vec<f32>, Vec<f32>) {
            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            (
                (0..batch * m * k_len).map(|i| r_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.0625)).collect(),
                (0..batch * n * k_len).map(|i| r_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.0625)).collect(),
            )
        };
        for (k, expect_split) in [(k_plan, true), (256usize, true), (128usize, false)] {
            let kspec = BatchedGemmSpec { k: k as u32, ..spec };
            let kp = plan_batched_gemm_with_facts(kspec, facts).unwrap().launch_plan.unwrap();
            assert_eq!(kp.splits > 1, expect_split, "K={k} split-K mismatch: {kp:?}");
            let gk = emit_batched_gemm_ptx_with_facts(kspec, facts).unwrap();
            if expect_split {
                assert!(
                    gk.ptx_text.contains("red.global.add.v4.f32")
                        || gk.ptx_text.contains("cp.reduce.async.bulk.tensor"),
                    "split-K K={k} must emit vectorized global or TMA reduce-add"
                );
            }
            let (a, b) = make_ab(k);
            let res = run_abi_kernel(
                &gk,
                &[(0, [batch, m, k], 2), (1, [batch, n, k], 2)],
                &[(2, [batch, m, n], 4)],
                &[],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; batch * m * n * 4]],
            );
            assert_batched_gemm_near(&a, &b, &read_f32s(&res.buffers[2]), (batch, m, n, k), 2e-3, &format!("Split-K BatchedGemm K={k}"));
        }
    }

    fn assert_batched_gemm_near(
        a: &[f32],
        b: &[f32],
        got: &[f32],
        (batch, m, n, k): (usize, usize, usize, usize),
        tol: f64,
        label: &str,
    ) {
        for bi in 0..batch {
            for r in 0..m {
                for c in 0..n {
                    let exp: f64 = (0..k)
                        .map(|kk| f64::from(a[(bi * m + r) * k + kk]) * f64::from(b[(bi * n + c) * k + kk]))
                        .sum();
                    let actual = f64::from(got[(bi * m + r) * n + c]);
                    assert!(
                        (actual - exp).abs() < tol * exp.abs().max(1.0),
                        "{label} mismatch at ({bi},{r},{c}): {actual} vs {exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn blackwell_batched_gemm_ordered_split_pair_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::f16_to_f32;

        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let mk_bf16_spec = |target_sm, output_dtype, batch, b_batch, m, n, k, deterministic| BatchedGemmSpec {
            target_sm, dtype: MmaDType::Bf16, output_dtype, epilogue: GemmEpilogue::Plain,
            batch: batch as u32, b_batch: b_batch as u32, m: m as u32, n: n as u32, k: k as u32,
            a_km: false, b_kn: false, accumulate: false, uses_pdl: false, accurate: false, deterministic,
        };
        for &(out_dt, out_buf_dt, batch, m, n, k, det) in &[
            (GemmOutputDType::Bf16, BufferDType::Bf16, 3usize, 64usize, 64usize, 512usize, true),
            (GemmOutputDType::F32, BufferDType::F32, 3, 64, 64, 512, true),
            (GemmOutputDType::F16, BufferDType::F16, 3, 64, 64, 512, false),
            (GemmOutputDType::Bf16, BufferDType::Bf16, 2, 65, 66, 512, true),
        ] {
            let spec = mk_bf16_spec(sm, out_dt, batch, 0, m, n, k, det);
            let planned = plan_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
            let lp = planned.sums.launch_plan.unwrap();
            let pair = emit_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
            assert!(!pair.zero_scratch);
            assert!(pair.sums.formal_abi.zeroed_ret_indices.is_empty());
            assert!(pair.finish.formal_abi.zeroed_ret_indices.is_empty());
            for kmod in [&pair.sums, &pair.finish] {
                let stmts = kmod.module.kernels[0].body.stmts().unwrap();
                assert!(!stmts.iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::RedGlobal { .. }
                            | crate::codegen::inst::PtxInst::TmaReduceAdd { .. },
                        ..
                    }
                )));
            }
            assert!(lp.splits > 1);
            assert_eq!(pair.scratch_bytes, (batch * m * n * 4 * lp.splits as usize) as u64);

            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            let a: Vec<f32> = (0..batch * m * k).map(|i| r_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.0625)).collect();
            let b: Vec<f32> = (0..batch * n * k).map(|i| r_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.0625)).collect();
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: out_buf_dt, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let finish_grid = pair.finish.formal_abi.eval_launch(sm, &ops, &rets, &[], None).unwrap().grid();
            let sentinel_scratch: Vec<u8> = (0..(pair.scratch_bytes as usize) / 4)
                .flat_map(|_| f32::NAN.to_le_bytes())
                .collect();
            let sums_res = run_abi_kernel(
                &pair.sums,
                &[(0, [batch, m, k], 2), (1, [batch, n, k], 2)],
                &[],
                &[2],
                vec![bf16_bytes(&a), bf16_bytes(&b), sentinel_scratch],
            );
            let out_bytes = batch * m * n * (out_dt.element_bytes() as usize);
            let finish_params = [
                ("p_sums", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)),
            ];
            let finish_res = run_ptx_grid_3d(&pair.finish.ptx_text, finish_grid, pair.finish.threads_per_block, pair.finish.smem_bytes, &finish_params, vec![sums_res.buffers[2].clone(), vec![0u8; out_bytes]]);
            let got: Vec<f32> = match out_dt {
                GemmOutputDType::F32 => read_f32s(&finish_res.buffers[1]),
                GemmOutputDType::Bf16 => read_bf16s(&finish_res.buffers[1]),
                GemmOutputDType::F16 => finish_res.buffers[1]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                _ => unreachable!(),
            };
            let tol = if out_dt == GemmOutputDType::F32 { 2e-3 } else { 2e-2 };
            assert_batched_gemm_near(&a, &b, &got, (batch, m, n, k), tol, &format!("Ordered SplitPair BatchedGemm {out_dt:?} {batch}x{m}x{n}x{k}"));
        }

        for &(target_sm, batch, b_batch, m, n, k, use_pair) in &[
            (TargetSm::Sm103a, 6usize, 2usize, 64usize, 64usize, 64usize, false),
            (TargetSm::Sm103a, 4, 1, 64, 64, 512, true),
            (TargetSm::Sm90a, 6, 2, 64, 64, 64, false),
            (TargetSm::Sm120a, 6, 2, 64, 64, 64, false),
            (TargetSm::Sm80, 6, 2, 64, 64, 64, false),
        ] {
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let spec = mk_bf16_spec(target_sm, GemmOutputDType::F32, batch, b_batch, m, n, k, true);
            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            let a: Vec<f32> = (0..batch * m * k).map(|i| r_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.0625)).collect();
            let b: Vec<f32> = (0..b_batch * n * k).map(|i| r_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625)).collect();
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [b_batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let got = if use_pair {
                let pair = emit_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
                let finish_grid = pair.finish.formal_abi.eval_launch(target_sm, &ops, &rets, &[], None).unwrap().grid();
                let sres = run_abi_kernel(
                    &pair.sums,
                    &[(0, [batch, m, k], 2), (1, [b_batch, n, k], 2)],
                    &[],
                    &[2],
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; pair.scratch_bytes as usize]],
                );
                let fres = run_ptx_grid_3d(
                    &pair.finish.ptx_text, finish_grid, pair.finish.threads_per_block, pair.finish.smem_bytes,
                    &[("p_sums", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)), ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32))],
                    vec![sres.buffers[2].clone(), vec![0u8; batch * m * n * 4]],
                );
                read_f32s(&fres.buffers[1])
            } else {
                let gk = emit_batched_gemm_ptx_with_facts(spec, facts).unwrap();
                let res = run_abi_kernel(
                    &gk,
                    &[(0, [batch, m, k], 2), (1, [b_batch, n, k], 2)],
                    &[(2, [batch, m, n], 4)],
                    &[],
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; batch * m * n * 4]],
                );
                read_f32s(&res.buffers[2])
            };
            let b_group = batch / b_batch;
            for bi in 0..batch {
                let bb = bi / b_group;
                for r in [0usize, 17, m - 1] {
                    for c in [0usize, 19, n - 1] {
                        let exp: f64 = (0..k)
                            .map(|kk| f64::from(a[(bi * m + r) * k + kk]) * f64::from(b[(bb * n + c) * k + kk]))
                            .sum();
                        let actual = f64::from(got[(bi * m + r) * n + c]);
                        assert!(
                            (actual - exp).abs() < 2e-3 * exp.abs().max(1.0),
                            "Broadcast BatchedGemm {target_sm:?} {batch}/{b_batch} pair={use_pair} ({bi},{r},{c}): {actual} vs {exp}"
                        );
                    }
                }
            }
        }
        assert!(plan_batched_gemm_with_facts(
            BatchedGemmSpec {
                target_sm: TargetSm::Sm103a, dtype: MmaDType::Bf16, output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain, batch: 6, b_batch: 4, m: 64, n: 64, k: 64,
                a_km: false, b_kn: false, accumulate: false, uses_pdl: false, accurate: false, deterministic: true,
            },
            facts,
        ).is_err());

        let mk_pair_spec = |batch: u32, m: u32, n: u32, k: u32| BatchedGemmSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            batch,
            b_batch: 0,
            m,
            n,
            k,
            a_km: false,
            b_kn: false,
            accumulate: false,
            uses_pdl: false,
            accurate: false,
            deterministic: true,
        };
        let p124 = plan_batched_gemm_pair_with_facts(mk_pair_spec(1, 65, 124, 512), facts).unwrap().unwrap();
        let p128 = plan_batched_gemm_pair_with_facts(mk_pair_spec(1, 65, 128, 512), facts).unwrap().unwrap();
        assert_ne!(p124.finish.kernel_name, p128.finish.kernel_name);

        for &(batch, m, n, k, expect_gt_32, expect_gt_64_ctas, run_emu) in &[
            (1usize, 64usize, 64usize, 20_480usize, true, false, true),
            (2, 128, 128, 32_768, true, true, false),
            (1, 65, 62, 32_768, true, true, true),
            (1, 65, 1030, 512, false, true, true),
        ] {
            let spec = mk_pair_spec(batch as u32, m as u32, n as u32, k as u32);
            let planned = plan_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
            let splits = planned.sums.launch_plan.unwrap().splits as usize;
            if expect_gt_32 {
                assert!(splits > 32);
            } else {
                assert!(splits > 1);
            }
            let pair = emit_batched_gemm_pair_with_facts(spec, facts).unwrap().unwrap();
            let ops = [
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, m as u64, k as u64, 1, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, n as u64, k as u64, 1, 1] },
            ];
            let rets = [BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, m as u64, n as u64, 1, 1] }];
            let finish_grid = pair.finish.formal_abi.eval_launch(sm, &ops, &rets, &[], None).unwrap().grid();
            let finish_ctas = u64::from(finish_grid[0]) * u64::from(finish_grid[1]) * u64::from(finish_grid[2]);
            if expect_gt_64_ctas {
                assert!(finish_ctas > 64);
            }
            crate::codegen::protocol::verify_launch_scratch_coverage(
                &pair.sums.module.kernels[0],
                &pair.sums.formal_abi,
                sm,
                &ops,
                &[],
                &[],
            )
            .unwrap_or_else(|e| panic!("sums affine scratch coverage failed on {batch}x{m}x{n}x{k}: {e}"));
            crate::codegen::protocol::verify_launch_scratch_coverage(
                &pair.finish.module.kernels[0],
                &pair.finish.formal_abi,
                sm,
                &ops,
                &rets,
                &[],
            )
            .unwrap_or_else(|e| panic!("finish affine scratch coverage failed on {batch}x{m}x{n}x{k}: {e}"));
            if !run_emu {
                continue;
            }
            let mut sums_buf = vec![0u8; batch * splits * m * n * 4];
            let mut expected = vec![0.0f32; batch * m * n];
            for bi in 0..batch {
                for sp in 0..splits {
                    for r in 0..m {
                        for c in 0..n {
                            let v = if sp == 0 {
                                16_777_216.0f32
                            } else {
                                (((bi * 13 + sp * 7 + r * 3 + c * 5) % 11) as f32 - 5.0) * 0.25
                            };
                            let idx = ((bi * splits + sp) * m + r) * n + c;
                            sums_buf[idx * 4..(idx + 1) * 4].copy_from_slice(&v.to_le_bytes());
                            expected[(bi * m + r) * n + c] += v;
                        }
                    }
                }
            }
            let finish_params = [
                ("p_sums", ParamVal::Buf(0)),
                ("p_out", ParamVal::Buf(1)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
            ];
            let res = run_ptx_grid_3d(
                &pair.finish.ptx_text,
                finish_grid,
                pair.finish.threads_per_block,
                pair.finish.smem_bytes,
                &finish_params,
                vec![sums_buf, vec![0u8; batch * m * n * 4]],
            );
            let got = read_f32s(&res.buffers[1]);
            for idx in 0..batch * m * n {
                assert_eq!(got[idx].to_bits(), expected[idx].to_bits());
            }
        }
    }

    #[test]
    fn blackwell_syrk_and_batched_half_smem_2cta_and_coalesced_mirror_exact() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let half_room = (b300.smem_per_sm / 2).saturating_sub(b300.reserved_smem_per_cta);
        let mk_dyadic = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + seed * 7 + 1) % 9) as f32 - 4.0) * 0.125)))
                .collect()
        };

        // 1. Multi-wave Blackwell SYRK caps stages to half-SMEM (2 CTAs/SM).
        let big_syrk = SyrkSpec {
            target_sm: TargetSm::Sm103a,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            batch: Some(3328),
            m: 512,
            k: 2048,
            a_km: false,
            accumulate: false,
            uses_pdl: false,
            requested_tile: 0,
        };
        let big_syrk_p = plan_syrk_with_facts(big_syrk, b300).unwrap().launch_plan.unwrap();
        assert_eq!((big_syrk_p.tile_m, big_syrk_p.stages), (128, 3));
        assert!(big_syrk_p.smem_bytes <= half_room, "SYRK must fit half-SMEM: {big_syrk_p:?}");
        let big_syrk_k = emit_syrk_ptx_with_facts(big_syrk, b300).unwrap();
        assert_eq!(big_syrk_k.module.kernels[0].directives.minnctapersm, Some(2));

        // 2. SYRK on both `tile=128` (`B=2, M=256, K=128`) and `tile=64` (`B=1, M=128, K=64`).
        let b300_2 = NvidiaTargetFacts { multiprocessors: 2, ..b300 };
        for (b_cnt, m, k, req_tile) in [(2usize, 256usize, 128usize, 0u32), (1, 128, 64, 64)] {
            let spec = SyrkSpec {
                target_sm: TargetSm::Sm103a,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                batch: Some(b_cnt as u32),
                m: m as u32,
                k: k as u32,
                a_km: false,
                accumulate: false,
                uses_pdl: false,
                requested_tile: req_tile,
            };
            let gk = emit_syrk_ptx_with_facts(spec, b300_2).unwrap();
            let a = mk_dyadic(b_cnt * m * k, b_cnt + m);
            let res = run_abi_kernel(
                &gk,
                &[(0, [b_cnt, m, k], 2)],
                &[(1, [b_cnt, m, m], 4)],
                &[],
                vec![bf16_bytes(&a), vec![0u8; b_cnt * m * m * 4]],
            );
            let got = read_f32s(&res.buffers[1]);
            for b in 0..b_cnt {
                for r in 0..m {
                    for c in 0..m {
                        let dot: f64 = (0..k)
                            .map(|kk| f64::from(a[(b * m + r) * k + kk]) * f64::from(a[(b * m + c) * k + kk]))
                            .sum();
                        let g = got[(b * m + r) * m + c];
                        let gm = got[(b * m + c) * m + r];
                        assert!(
                            g == dot as f32 && g.to_bits() == gm.to_bits(),
                            "SYRK tile={req_tile} ({b},{r},{c}): got={g} mirror={gm} exp={dot}",
                        );
                    }
                }
            }
        }

        // 3. Multi-wave Blackwell Batched GEMM (`b_kn=true`, `N>=256`) selects `128x256x64 st=2`
        //    (half-SMEM, 2 CTAs/SM, hardware 3D B128 TMA Store!) and matches exact rounded BF16.
        let big_bg = BatchedGemmSpec {
            target_sm: TargetSm::Sm103a,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            batch: 3328,
            b_batch: 0,
            m: 512,
            n: 2048,
            k: 512,
            a_km: false,
            b_kn: true,
            accumulate: false,
            deterministic: false,
            accurate: false,
            uses_pdl: false,
        };
        let big_bg_p = plan_batched_gemm_with_facts(big_bg, b300).unwrap().launch_plan.unwrap();
        assert_eq!((big_bg_p.tile_m, big_bg_p.tile_n, big_bg_p.stages), (128, 256, 2));
        assert!(big_bg_p.smem_bytes <= half_room, "BatchedGemm 128x256 must fit half-SMEM: {big_bg_p:?}");
        let big_bg_k = emit_batched_gemm_ptx_with_facts(big_bg, b300).unwrap();
        assert_eq!(big_bg_k.module.kernels[0].directives.minnctapersm, Some(2));

        let (bg_b, bg_m, bg_n, bg_k) = (2usize, 128usize, 256usize, 128usize);
        let small_bg = BatchedGemmSpec {
            batch: bg_b as u32,
            m: bg_m as u32,
            n: bg_n as u32,
            k: bg_k as u32,
            ..big_bg
        };
        let bg_p = plan_batched_gemm_with_facts(small_bg, b300_2).unwrap().launch_plan.unwrap();
        assert_eq!((bg_p.tile_m, bg_p.tile_n, bg_p.stages), (128, 256, 2));
        let bg_gk = emit_batched_gemm_ptx_with_facts(small_bg, b300_2).unwrap();
        let a_bg = mk_dyadic(bg_b * bg_m * bg_k, 3);
        let b_bg = mk_dyadic(bg_b * bg_k * bg_n, 11);
        let bg_res = run_abi_kernel(
            &bg_gk,
            &[(0, [bg_b, bg_m, bg_k], 2), (1, [bg_b, bg_k, bg_n], 2)],
            &[(2, [bg_b, bg_m, bg_n], 2)],
            &[],
            vec![bf16_bytes(&a_bg), bf16_bytes(&b_bg), vec![0u8; bg_b * bg_m * bg_n * 2]],
        );
        let bg_got = read_bf16s(&bg_res.buffers[2]);
        for b in 0..bg_b {
            for r in 0..bg_m {
                for c in 0..bg_n {
                    let dot: f64 = (0..bg_k)
                        .map(|kk| f64::from(a_bg[(b * bg_m + r) * bg_k + kk]) * f64::from(b_bg[(b * bg_k + kk) * bg_n + c]))
                        .sum();
                    let exp = bf16_to_f32(f32_to_bf16(dot as f32));
                    let g = bg_got[(b * bg_m + r) * bg_n + c];
                    assert!(g == exp, "BatchedGemm 128x256 b_kn ({b},{r},{c}): got={g} exp={exp}");
                }
            }
        }
    }
}
