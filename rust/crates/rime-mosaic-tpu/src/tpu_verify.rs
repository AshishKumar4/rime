//! TPU hardware & Mosaic MLIR legality verifier for [`KernelSchedule`].
//!
//! Runs BOTH:
//! 1. The Aeneas-verified backend-agnostic [`rime_schedule::verify::verify_schedule`] projected
//!    onto `caps.to_schedule_capabilities()`, ensuring balanced loops/masks, barrier/ring phase
//!    discipline, and complete `operand_dims`/`output_dims` provenance;
//! 2. TPU-specific hardware checks derived strictly from [`TpuCapabilities`] (`rime-facts`
//!    `v5e`/`v5p`/`v6e`/`tpu7x`):
//!    - rejects CUDA-only spaces (`Smem`, `Tmem`) and CUDA-only ops (`TmemAlloc`, `TmemDealloc`,
//!      `ClusterPeerRelease`) on TPU;
//!    - verifies `total_vmem_bytes <= caps.scoped_vmem_bytes` with 4 KiB VMEM tile alignment;
//!    - enforces generation dtype support (`F16` only on `v6e`, `F8E4M3`/`F8E5M2` only on
//!      `v6e`/`tpu7x`, rejects `F64` and `F4E2M1` on current TPU MXU/VPU);
//!    - verifies `Product` operand shapes and MXU alignment against `(caps.mxu_rows, caps.mxu_cols)`
//!      and `vreg` lane geometry `(8, 128)`.

use std::collections::BTreeMap;

use rime_facts::TargetSm;
use rime_schedule::hook_ir::{Dtype as HookDtype, Kind as HookKind, Program as HookProgram};
use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleAccessPlan, ScheduleContractError,
    ScheduleOp, TpuCapabilities,
};
use rime_schedule::tile_graph::{
    TileIndexSource, TileOpAttachment, TiledProgram, TiledProgramError, TiledProgramReport,
    ViewTileMap, validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::{VerifiedReport, VerifyFailure};

/// Exact per-axis ragged-tail descriptor for a mapped HBM view whose edge tile overhangs
/// `global_shape[axis]`, derived once from the shared Tile-Graph access plan and consumed by
/// `mlir.rs` to emit bounded HBM/VMEM DMA slices and inactive-lane zeroing (P0 21550).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpuAxisTail {
    pub axis: usize,
    pub tile_dim: u64,
    pub global_dim: u64,
    pub max_origin: u64,
    pub tail_len: u64,
    /// True when `max_origin == 0` (`global_dim < tile_dim`): every access is strictly the tail
    /// slice of length `tail_len = global_dim` (no `scf.if` full branch required).
    pub always_tail: bool,
}

fn hook_dtype_matches_scalar(hd: HookDtype, sd: ScalarDType) -> bool {
    matches!(
        (hd, sd),
        (HookDtype::F32, ScalarDType::F32)
            | (HookDtype::Bf16, ScalarDType::Bf16)
            | (HookDtype::F16, ScalarDType::F16)
            | (HookDtype::F8E4M3, ScalarDType::F8E4M3)
            | (HookDtype::F8E5M2, ScalarDType::F8E5M2)
            | (HookDtype::U32, ScalarDType::U32 | ScalarDType::I32)
            | (HookDtype::Pred, ScalarDType::Bool | ScalarDType::I8)
            | (HookDtype::U8, ScalarDType::I8)
    )
}

fn derive_view_tail_axes(
    sched: &KernelSchedule,
    tiled_report: &TiledProgramReport,
    tm: Option<&ViewTileMap>,
    vid: BufferId,
    tile_shape: &[u64],
) -> Result<Vec<TpuAxisTail>, TpuVerifyError> {
    let gshape = tiled_report
        .global_shapes
        .get(&vid)
        .map_or(tile_shape, Vec::as_slice);
    let mut out = Vec::new();
    for (axis, (&td, &gd)) in tile_shape.iter().zip(gshape).enumerate() {
        let mut const_off = 0u64;
        let mut max_origin = 0u64;
        let mut min_step = u64::MAX;
        if let Some(tm) = tm {
            let mut grid_steps: BTreeMap<usize, u64> = BTreeMap::new();
            let mut grid_div_steps: BTreeMap<(usize, u32), u64> = BTreeMap::new();
            let mut grid_mod_steps: BTreeMap<(usize, u32), u64> = BTreeMap::new();
            let mut loop_steps: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
            for m in tm.mappings.iter().filter(|m| m.axis == axis) {
                match m.source {
                    TileIndexSource::Grid(ga) | TileIndexSource::GridDiv { axis: ga, div: 1 } => {
                        *grid_steps.entry(ga.index()).or_insert(0) += m.step;
                    }
                    TileIndexSource::GridDiv { axis: ga, div } => {
                        *grid_div_steps.entry((ga.index(), div)).or_insert(0) += m.step;
                    }
                    TileIndexSource::GridMod { axis: ga, modulus } => {
                        *grid_mod_steps.entry((ga.index(), modulus)).or_insert(0) += m.step;
                    }
                    TileIndexSource::Const => {
                        const_off = const_off.saturating_add(m.step);
                    }
                    TileIndexSource::Loop(d) => {
                        loop_steps.entry(d).or_insert((0, 0)).0 += m.step;
                    }
                    TileIndexSource::LoopReverse(d) => {
                        loop_steps.entry(d).or_insert((0, 0)).1 += m.step;
                    }
                }
            }
            for (ga, step) in grid_steps {
                let ext = u64::from(sched.grid[ga]);
                if ext > 1 && step > 0 {
                    max_origin = max_origin.saturating_add((ext - 1).saturating_mul(step));
                    min_step = min_step.min(step);
                }
            }
            for ((ga, div), step) in grid_div_steps {
                let ext = u64::from(sched.grid[ga]);
                let div_ext = ext.saturating_sub(1) / u64::from(div) + 1;
                if div_ext > 1 && step > 0 {
                    max_origin = max_origin.saturating_add((div_ext - 1).saturating_mul(step));
                    min_step = min_step.min(step);
                }
            }
            for ((ga, modulus), step) in grid_mod_steps {
                let ext = u64::from(sched.grid[ga]).min(u64::from(modulus));
                if ext > 1 && step > 0 {
                    max_origin = max_origin.saturating_add((ext - 1).saturating_mul(step));
                    min_step = min_step.min(step);
                }
            }
            for (d, (fwd, rev)) in loop_steps {
                let ext = tiled_report.loop_max_trips.get(d as usize).copied().unwrap_or(1);
                let max_i = ext.saturating_sub(1);
                const_off = const_off.saturating_add(max_i.saturating_mul(fwd.min(rev)));
                let net = fwd.abs_diff(rev);
                if ext > 1 && net > 0 {
                    max_origin = max_origin.saturating_add(max_i.saturating_mul(net));
                    min_step = min_step.min(net);
                }
            }
            max_origin = max_origin.saturating_add(const_off);
        }
        if max_origin.saturating_add(td) <= gd {
            continue;
        }
        let tail_len = gd.saturating_sub(max_origin);
        if max_origin == 0 {
            out.push(TpuAxisTail {
                axis,
                tile_dim: td,
                global_dim: gd,
                max_origin: 0,
                tail_len: gd,
                always_tail: true,
            });
        } else {
            let overhang = max_origin.saturating_add(td).saturating_sub(gd);
            if min_step < overhang {
                return Err(TpuVerifyError::UnsupportedOp {
                    op: "non-uniform multi-tail HBM slice (step < tail overhang) on TPU",
                });
            }
            out.push(TpuAxisTail {
                axis,
                tile_dim: td,
                global_dim: gd,
                max_origin,
                tail_len,
                always_tail: false,
            });
        }
    }
    Ok(out)
}

/// Structured TPU hardware verification error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TpuVerifyError {
    #[error("target lookup failed: {0}")]
    TargetLookup(String),
    #[error("schedule verification failed: {0:?}")]
    ScheduleVerify(VerifyFailure),
    #[error("schedule op contract invalid: {0}")]
    OpContract(ScheduleContractError),
    #[error("tiled program invalid: {0}")]
    Tiled(#[from] TiledProgramError),
    #[error("unsupported TPU memory space {space:?} on view {view_id}")]
    UnsupportedMemorySpace { view_id: u32, space: MemorySpace },
    #[error("unsupported schedule operation `{op}` on TPU Mosaic backend")]
    UnsupportedOp { op: &'static str },
    #[error("dtype {dtype:?} on view {view_id} is not supported on TPU {target}")]
    UnsupportedDtype { view_id: u32, dtype: ScalarDType, target: TargetSm },
    #[error("schedule VMEM usage {needed} B exceeds {target} scoped VMEM limit {limit} B")]
    VmemExceedsLimit { needed: u64, limit: u64, target: TargetSm },
    #[error("launch geometry grid={grid:?} cluster={cluster:?} cta_group={cta_group} is invalid on TPU")]
    InvalidTpuGeometry { grid: [u32; 3], cluster: [u32; 3], cta_group: u8 },
    #[error("VMEM ring {ring_id} must target MemorySpace::Vmem, got {space:?}")]
    InvalidRingSpace { ring_id: u32, space: MemorySpace },
}

/// Certified TPU schedule bundle returned by [`verify_tiled_tpu_program`] / [`verify_tpu_schedule`].
#[derive(Debug, Clone)]
pub struct VerifiedTpuSchedule<'a> {
    pub caps: TpuCapabilities,
    pub report: VerifiedReport,
    pub access_plan: ScheduleAccessPlan,
    pub tiled_report: TiledProgramReport,
    pub view_tails: BTreeMap<BufferId, Vec<TpuAxisTail>>,
    pub active: std::borrow::Cow<'a, TiledProgram>,
}

/// Validates a plain single-tile `schedule` by wrapping it into [`TiledProgram::single_tile`].
pub fn verify_tpu_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<VerifiedTpuSchedule<'static>, TpuVerifyError> {
    if schedule.grid != [1, 1, 1] {
        return Err(TpuVerifyError::InvalidTpuGeometry {
            grid: schedule.grid,
            cluster: schedule.cluster,
            cta_group: schedule.cta_group,
        });
    }
    let single = TiledProgram::single_tile(schedule.clone());
    let verified = verify_tiled_tpu_program(&single, target)?;
    Ok(VerifiedTpuSchedule {
        caps: verified.caps,
        report: verified.report,
        access_plan: verified.access_plan,
        tiled_report: verified.tiled_report,
        view_tails: verified.view_tails,
        active: std::borrow::Cow::Owned(verified.active.into_owned()),
    })
}

/// Validates `program` (`KernelSchedule` + `GridRemap` + `ViewTileMap`s + `TileOpAttachment`s)
/// against `target`'s pinned `rime-facts` [`TpuCapabilities`], the shared Aeneas-verified
/// `verify_schedule` core, [`TiledProgram::prepare_access`], and
/// [`validate_tiled_program`].
pub fn verify_tiled_tpu_program(
    program: &TiledProgram,
    target: TargetSm,
) -> Result<VerifiedTpuSchedule<'_>, TpuVerifyError> {
    let spec = rime_facts::catalog::target_for_sm(target)
        .map_err(|e| TpuVerifyError::TargetLookup(e.to_string()))?;
    let caps = TpuCapabilities::from_target_spec(target, &spec)
        .map_err(|e| TpuVerifyError::TargetLookup(e.into()))?;

    let mut active = program
        .normalize_zero_trip_loops()
        .map_err(TpuVerifyError::ScheduleVerify)?;
    let prog = active.as_ref();
    let sched = &prog.schedule;

    if sched.grid.contains(&0) || sched.cluster != [1, 1, 1] || sched.cta_group != 1 {
        return Err(TpuVerifyError::InvalidTpuGeometry {
            grid: sched.grid,
            cluster: sched.cluster,
            cta_group: sched.cta_group,
        });
    }

    for view in &sched.views {
        if matches!(view.space, MemorySpace::Smem | MemorySpace::Tmem | MemorySpace::Reg) {
            return Err(TpuVerifyError::UnsupportedMemorySpace {
                view_id: view.id,
                space: view.space,
            });
        }
        let dtype_ok = match view.dtype {
            ScalarDType::Bf16
            | ScalarDType::F32
            | ScalarDType::I32
            | ScalarDType::U32
            | ScalarDType::I8
            | ScalarDType::Bool => true,
            ScalarDType::F16 => caps.supports_f16,
            ScalarDType::F8E4M3 | ScalarDType::F8E5M2 => caps.supports_fp8,
            ScalarDType::F64 | ScalarDType::F4E2M1 => false,
        };
        if !dtype_ok {
            return Err(TpuVerifyError::UnsupportedDtype {
                view_id: view.id,
                dtype: view.dtype,
                target,
            });
        }
    }

    for ring in &sched.rings {
        if ring.space != MemorySpace::Vmem {
            return Err(TpuVerifyError::InvalidRingSpace {
                ring_id: ring.id,
                space: ring.space,
            });
        }
    }

    for (&op_idx, att) in &prog.op_attachments {
        if let Some(op) = match att {
            TileOpAttachment::RowProgram { .. } => Some("TileOpAttachment::RowProgram"),
            TileOpAttachment::RowReduceProgram { .. } => Some("TileOpAttachment::RowReduceProgram"),
            TileOpAttachment::RowPersistentReduce { .. } => Some("TileOpAttachment::RowPersistentReduce"),
            TileOpAttachment::Drain(rime_schedule::tile_graph::DrainMode::SymmetricMirror { .. }) => Some("DrainMode::SymmetricMirror"),
            TileOpAttachment::PredicatedOob => Some("TileOpAttachment::PredicatedOob"),
            TileOpAttachment::PersistentTileLoop { .. } => Some("TileOpAttachment::PersistentTileLoop"),
            TileOpAttachment::LoopDomain(_) => Some("TileOpAttachment::LoopDomain"),
            TileOpAttachment::FragmentCopy { .. } => Some("TileOpAttachment::FragmentCopy"),
            TileOpAttachment::LoopReuseWait { .. } => Some("TileOpAttachment::LoopReuseWait"),
            TileOpAttachment::SubWg { .. } => Some("TileOpAttachment::SubWg"),
            TileOpAttachment::SharedBacking { .. } => Some("TileOpAttachment::SharedBacking"),
            TileOpAttachment::TmaTransfer { .. } => Some("TileOpAttachment::TmaTransfer"),
            TileOpAttachment::TmaBulkWait { .. } => Some("TileOpAttachment::TmaBulkWait"),
            TileOpAttachment::TcgenCommit { .. } => Some("TileOpAttachment::TcgenCommit"),
            TileOpAttachment::TmemSliceSpec { .. } => Some("TileOpAttachment::TmemSliceSpec"),
            _ => None,
        } {
            return Err(TpuVerifyError::UnsupportedOp { op });
        }
        if *att == TileOpAttachment::Drain(rime_schedule::tile_graph::DrainMode::ReleaseBeforeStore) {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "DrainMode::ReleaseBeforeStore",
            });
        }
        if *att == TileOpAttachment::Drain(rime_schedule::tile_graph::DrainMode::ReduceAdd)
            && !matches!(sched.ops.get(op_idx), Some(ScheduleOp::AsyncCopy { .. }))
        {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "DrainMode::ReduceAdd on non-AsyncCopy op on TPU",
            });
        }
    }

    let require_vmem = |vid: u32| -> Result<(), TpuVerifyError> {
        if let Some(v) = sched.views.iter().find(|v| v.id == vid)
            && v.space != MemorySpace::Vmem
        {
            return Err(TpuVerifyError::UnsupportedMemorySpace {
                view_id: v.id,
                space: v.space,
            });
        }
        Ok(())
    };
    for (op_idx, op) in sched.ops.iter().enumerate() {
        match op {
            ScheduleOp::TmemAlloc { .. } => {
                return Err(TpuVerifyError::UnsupportedOp { op: "TmemAlloc" });
            }
            ScheduleOp::TmemDealloc { .. } => {
                return Err(TpuVerifyError::UnsupportedOp { op: "TmemDealloc" });
            }
            ScheduleOp::ClusterPeerRelease { .. } => {
                return Err(TpuVerifyError::UnsupportedOp { op: "ClusterPeerRelease" });
            }
            ScheduleOp::ProxyFence { .. } => {
                return Err(TpuVerifyError::UnsupportedOp { op: "ProxyFence" });
            }
            ScheduleOp::MaskedStart { .. } | ScheduleOp::MaskedEnd { .. } => {
                return Err(TpuVerifyError::UnsupportedOp { op: "MaskedRegion" });
            }
            ScheduleOp::GenericStore { dst, .. } => {
                require_vmem(*dst)?;
            }
            ScheduleOp::Product { lhs, rhs, acc, .. } => {
                require_vmem(*lhs)?;
                require_vmem(*rhs)?;
                require_vmem(*acc)?;
                if let Some(av) = sched.views.iter().find(|v| v.id == *acc)
                    && av.dtype.bits() != 32
                {
                    return Err(TpuVerifyError::UnsupportedDtype {
                        view_id: av.id,
                        dtype: av.dtype,
                        target,
                    });
                }
            }
            ScheduleOp::Reduce { src, dst, .. } => {
                require_vmem(*src)?;
                require_vmem(*dst)?;
                if let Some(TileOpAttachment::Reduce(kind)) = prog.op_attachments.get(&op_idx) {
                    kind.visit_auxiliary_views(|id, _| require_vmem(id))?;
                }
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                require_vmem(*state)?;
                require_vmem(*input)?;
                require_vmem(*output)?;
            }
            ScheduleOp::Elementwise { inputs, output, .. }
                if !matches!(
                    prog.op_attachments.get(&op_idx),
                    Some(
                        TileOpAttachment::Hook { .. }
                            | TileOpAttachment::RaggedGroupedGemm { .. }
                    )
                ) =>
            {
                for &inp in inputs {
                    require_vmem(inp)?;
                }
                require_vmem(*output)?;
            }
            _ => {}
        }
    }

    let vmem_needed = sched
        .checked_total_vmem_bytes()
        .ok_or(TpuVerifyError::VmemExceedsLimit {
            needed: u64::MAX,
            limit: caps.scoped_vmem_bytes,
            target,
        })?;
    if vmem_needed > caps.scoped_vmem_bytes {
        return Err(TpuVerifyError::VmemExceedsLimit {
            needed: vmem_needed,
            limit: caps.scoped_vmem_bytes,
            target,
        });
    }

    let (report, access_plan) = TiledProgram::prepare_access(
        &mut active, caps.to_schedule_capabilities(),
        TpuVerifyError::ScheduleVerify, TpuVerifyError::OpContract,
    )?;
    let prog = active.as_ref();
    let sched = &prog.schedule;
    let tiled_report = validate_tiled_program_with_access_plan(prog, Some(&access_plan))?;
    if sched.grid.iter().any(|&g| i32::try_from(g).is_err()) {
        return Err(TpuVerifyError::InvalidTpuGeometry {
            grid: sched.grid,
            cluster: sched.cluster,
            cta_group: sched.cta_group,
        });
    }
    for (vid, gshape) in &tiled_report.global_shapes {
        if gshape.iter().any(|&d| i32::try_from(d).is_err()) {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "HBM global dimension exceeds i32::MAX required by tpu.memref_slice",
            });
        }
        let _ = vid;
    }
    let tile_map_by_id: BTreeMap<BufferId, &ViewTileMap> =
        prog.tile_maps.iter().map(|tm| (tm.view_id, tm)).collect();
    let mut view_tails: BTreeMap<BufferId, Vec<TpuAxisTail>> = BTreeMap::new();
    for v in sched.views.iter().filter(|v| v.space == MemorySpace::Gmem) {
        let tails = derive_view_tail_axes(sched, &tiled_report, tile_map_by_id.get(&v.id).copied(), v.id, &v.shape)?;
        if !tails.is_empty() {
            view_tails.insert(v.id, tails);
        }
    }
    for op in &sched.ops {
        if let ScheduleOp::AsyncCopy { src, dst, ring: Some(_), .. } = op
            && (view_tails.contains_key(src) || view_tails.contains_key(dst))
        {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "tail-overhang HBM slice on multi-stage async ring copy on TPU",
            });
        }
    }
    // Validate every attached canonical Hook op (both standalone `TileOpAttachment::Hook` and
    // `TileOpAttachment::RaggedGroupedGemm` epilogue hooks) through ONE shared contract.
    for (&op_idx, att) in &prog.op_attachments {
        let (program_canonical, prim_idx, side_start, require_exact_out_dt) = match att {
            TileOpAttachment::Hook { program_canonical } => (program_canonical.as_str(), 0usize, 1usize, true),
            TileOpAttachment::RaggedGroupedGemm { epilogue_hook: Some(program_canonical), .. } => {
                (program_canonical.as_str(), 0usize, 3usize, false)
            }
            _ => continue,
        };
        let ScheduleOp::Elementwise { inputs, output, .. } = &sched.ops[op_idx] else {
            continue;
        };
        let hprog = HookProgram::parse(program_canonical).map_err(|_| {
            TpuVerifyError::UnsupportedOp { op: "invalid TileOpAttachment::Hook program" }
        })?;
        let side_inputs = inputs.get(side_start..).unwrap_or(&[]);
        if hprog.lanes() != 1
            || hprog.outputs().len() != 1
            || hprog.outputs()[0].summed.is_some()
            || side_inputs.len() != hprog.sides().len()
        {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "TileOpAttachment::Hook requires 1 lane, 1 unsummarized output, and matching side count on TPU",
            });
        }
        let prim_v = sched.views.iter().find(|v| v.id == inputs[prim_idx]).expect("verified input view");
        let prim_ok = match hprog.lane_kind(0) {
            HookKind::F32 => matches!(
                prim_v.dtype,
                ScalarDType::F32
                    | ScalarDType::Bf16
                    | ScalarDType::F16
                    | ScalarDType::F8E4M3
                    | ScalarDType::F8E5M2
            ),
            HookKind::U32 => matches!(prim_v.dtype, ScalarDType::U32 | ScalarDType::I32 | ScalarDType::I8),
            HookKind::Pred => matches!(
                prim_v.dtype,
                ScalarDType::Bool | ScalarDType::I8 | ScalarDType::I32 | ScalarDType::U32
            ),
        };
        if !prim_ok {
            return Err(TpuVerifyError::UnsupportedDtype {
                view_id: prim_v.id,
                dtype: prim_v.dtype,
                target,
            });
        }
        let out_v = sched.views.iter().find(|v| v.id == *output).expect("verified output view");
        if require_exact_out_dt && !hook_dtype_matches_scalar(hprog.outputs()[0].dtype, out_v.dtype) {
            return Err(TpuVerifyError::UnsupportedDtype {
                view_id: out_v.id,
                dtype: out_v.dtype,
                target,
            });
        }
        let gshape = tiled_report
            .global_shapes
            .get(output)
            .map_or(out_v.shape.as_slice(), Vec::as_slice);
        let (groups, global_rows, global_cols) = match *gshape {
            [n] => (1u64, 1u64, n),
            [m, n] => (1u64, m, n),
            [g, m, n] => (g, m, n),
            _ => {
                return Err(TpuVerifyError::UnsupportedOp {
                    op: "TileOpAttachment::Hook expects rank 1, 2, or 3 output on TPU",
                });
            }
        };
        for (&sv_id, side) in side_inputs.iter().zip(hprog.sides()) {
            let sv = sched.views.iter().find(|v| v.id == sv_id).expect("verified side view");
            if !hook_dtype_matches_scalar(side.dtype, sv.dtype) {
                return Err(TpuVerifyError::UnsupportedDtype {
                    view_id: sv.id,
                    dtype: sv.dtype,
                    target,
                });
            }
            let sv_shape = tiled_report
                .global_shapes
                .get(&sv_id)
                .map_or(sv.shape.as_slice(), Vec::as_slice);
            let want = side.index.expected_shape(groups, global_rows, global_cols);
            if sv_shape != want.as_slice() {
                return Err(TpuVerifyError::UnsupportedOp {
                    op: "TileOpAttachment::Hook side shape mismatches declared index on TPU",
                });
            }
        }
    }
    Ok(VerifiedTpuSchedule {
        caps,
        report,
        access_plan,
        tiled_report,
        view_tails,
        active,
    })
}
