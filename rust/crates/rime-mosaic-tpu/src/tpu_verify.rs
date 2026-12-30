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
    ScheduleOp, TpuCapabilities, validate_schedule_op_contracts,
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

/// Certified TPU schedule bundle returned by [`verify_tpu_schedule`].
#[derive(Debug, Clone)]
pub struct VerifiedTpuSchedule<'a> {
    pub caps: TpuCapabilities,
    pub report: VerifiedReport,
    pub access_plan: ScheduleAccessPlan,
    pub active: std::borrow::Cow<'a, KernelSchedule>,
}

/// Validates `schedule` against `target`'s pinned `rime-facts` [`TpuCapabilities`], the shared
/// Aeneas-verified `verify_schedule` core, and [`validate_schedule_op_contracts`].
pub fn verify_tpu_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<VerifiedTpuSchedule<'_>, TpuVerifyError> {
    let spec = rime_facts::catalog::target_for_sm(target)
        .map_err(|e| TpuVerifyError::TargetLookup(e.to_string()))?;
    let caps = TpuCapabilities::from_target_spec(target, &spec)
        .map_err(|e| TpuVerifyError::TargetLookup(e.into()))?;

    let active = schedule
        .normalize_zero_trip_loops()
        .map_err(TpuVerifyError::ScheduleVerify)?;
    let sched = active.as_ref();

    // Unindexed HBM views cannot safely run across multiple grid programs without explicit
    // per-program block-spec window indexing.
    if sched.grid != [1, 1, 1] || sched.cluster != [1, 1, 1] || sched.cta_group != 1 {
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

    for op in &sched.ops {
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
            ScheduleOp::LoopStart { trip_count_hint, .. } if *trip_count_hint > 1 => {
                return Err(TpuVerifyError::UnsupportedOp {
                    op: "LoopStart(trip_count_hint > 1) without explicit loop-indexed tile map",
                });
            }
            ScheduleOp::Product { acc, .. } => {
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
    let access_plan = validate_schedule_op_contracts(sched).map_err(TpuVerifyError::OpContract)?;
    Ok(VerifiedTpuSchedule {
        caps,
        report,
        access_plan,
        active,
    })
}
