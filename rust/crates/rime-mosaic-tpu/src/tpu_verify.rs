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

use rime_facts::TargetSm;
use rime_schedule::ir::{
    KernelSchedule, MemorySpace, ScalarDType, ScheduleAccessPlan, ScheduleContractError,
    ScheduleOp, TpuCapabilities, validate_schedule_op_contracts_with_attachments,
};
use rime_schedule::tile_graph::{
    TileOpAttachment, TiledProgram, TiledProgramError, TiledProgramReport,
    validate_tiled_program_with_access_plan,
};
use rime_schedule::verify::{VerifiedReport, VerifyFailure, verify_schedule};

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
        active: std::borrow::Cow::Owned(verified.active.into_owned()),
    })
}

/// Validates `program` (`KernelSchedule` + `GridRemap` + `ViewTileMap`s + `TileOpAttachment`s)
/// against `target`'s pinned `rime-facts` [`TpuCapabilities`], the shared Aeneas-verified
/// `verify_schedule` core, [`validate_schedule_op_contracts_with_attachments`], and
/// [`validate_tiled_program`].
pub fn verify_tiled_tpu_program(
    program: &TiledProgram,
    target: TargetSm,
) -> Result<VerifiedTpuSchedule<'_>, TpuVerifyError> {
    let spec = rime_facts::catalog::target_for_sm(target)
        .map_err(|e| TpuVerifyError::TargetLookup(e.to_string()))?;
    let caps = TpuCapabilities::from_target_spec(target, &spec)
        .map_err(|e| TpuVerifyError::TargetLookup(e.into()))?;

    let active = program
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
        if matches!(att, TileOpAttachment::Hook { .. }) {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "TileOpAttachment::Hook",
            });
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
                match prog.op_attachments.get(&op_idx) {
                    Some(TileOpAttachment::Reduce(
                        rime_schedule::tile_graph::ReduceKind::OnlineSoftmax {
                            p_view,
                            sum_view,
                            acc_view,
                            mask_view,
                            bias_view,
                            ..
                        },
                    )) => {
                        require_vmem(*p_view)?;
                        require_vmem(*sum_view)?;
                        if let Some(av) = acc_view {
                            require_vmem(*av)?;
                        }
                        if let Some(mv) = mask_view {
                            require_vmem(*mv)?;
                        }
                        if let Some(bv) = bias_view {
                            require_vmem(*bv)?;
                        }
                    }
                    Some(TileOpAttachment::Reduce(
                        rime_schedule::tile_graph::ReduceKind::SoftmaxBwdAccumD {
                            dp_view,
                            lse_view,
                            mask_view,
                            bias_view,
                            vis_view,
                            ..
                        },
                    )) => {
                        require_vmem(*dp_view)?;
                        require_vmem(*lse_view)?;
                        if let Some(mv) = mask_view {
                            require_vmem(*mv)?;
                        }
                        if let Some(bv) = bias_view {
                            require_vmem(*bv)?;
                        }
                        if let Some(vv) = vis_view {
                            require_vmem(*vv)?;
                        }
                    }
                    Some(TileOpAttachment::Reduce(
                        rime_schedule::tile_graph::ReduceKind::SoftmaxBwdGrad {
                            dp_view,
                            lse_view,
                            d_view,
                            p_view,
                            mask_view,
                            bias_view,
                            vis_view,
                            d_out_view,
                            ..
                        },
                    )) => {
                        require_vmem(*dp_view)?;
                        require_vmem(*lse_view)?;
                        require_vmem(*d_view)?;
                        require_vmem(*p_view)?;
                        if let Some(mv) = mask_view {
                            require_vmem(*mv)?;
                        }
                        if let Some(bv) = bias_view {
                            require_vmem(*bv)?;
                        }
                        if let Some(vv) = vis_view {
                            require_vmem(*vv)?;
                        }
                        if let Some(dov) = d_out_view {
                            require_vmem(*dov)?;
                        }
                    }
                    Some(TileOpAttachment::Reduce(
                        rime_schedule::tile_graph::ReduceKind::RmsNorm {
                            weight_view,
                            inv_view,
                            ..
                        },
                    )) => {
                        if let Some(wv) = weight_view {
                            require_vmem(*wv)?;
                        }
                        if let Some(iv) = inv_view {
                            require_vmem(*iv)?;
                        }
                    }
                    Some(TileOpAttachment::Reduce(
                        rime_schedule::tile_graph::ReduceKind::RmsNormBwd {
                            x_view,
                            inv_view,
                            weight_view,
                            dw_view,
                        },
                    )) => {
                        require_vmem(*x_view)?;
                        require_vmem(*inv_view)?;
                        if let Some(wv) = weight_view {
                            require_vmem(*wv)?;
                        }
                        if let Some(dw) = dw_view {
                            require_vmem(*dw)?;
                        }
                    }
                    Some(TileOpAttachment::Reduce(
                        rime_schedule::tile_graph::ReduceKind::ChunkDecay { g_view, .. },
                    )) => {
                        if let Some(gv) = g_view {
                            require_vmem(*gv)?;
                        }
                    }
                    _ => {}
                }
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                require_vmem(*state)?;
                require_vmem(*input)?;
                require_vmem(*output)?;
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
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

    let report = verify_schedule(sched, caps.to_schedule_capabilities())
        .map_err(TpuVerifyError::ScheduleVerify)?;
    let access_plan = validate_schedule_op_contracts_with_attachments(sched, &prog.op_attachments)
        .map_err(TpuVerifyError::OpContract)?;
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
    if !tiled_report.views_needing_tail_bounds.is_empty() {
        return Err(TpuVerifyError::UnsupportedOp {
            op: "tail-overhang HBM slice (global_shape must cover tile windows on TPU)",
        });
    }
    for &vid in &tiled_report.reduce_add_outputs {
        if let Some(dv) = sched.views.iter().find(|v| v.id == vid)
            && let Some(gshape) = tiled_report.global_shapes.get(&vid)
            && gshape
                .iter()
                .zip(&dv.shape)
                .any(|(&gd, &td)| td == 0 || !gd.is_multiple_of(td))
        {
            return Err(TpuVerifyError::UnsupportedOp {
                op: "DrainMode::ReduceAdd HBM output shape must be divisible by tile shape on TPU",
            });
        }
    }
    Ok(VerifiedTpuSchedule {
        caps,
        report,
        access_plan,
        tiled_report,
        active,
    })
}
