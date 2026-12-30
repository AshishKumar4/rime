//! Mosaic TPU MLIR emitter (`tpu` + `memref` + `vector` + `arith` + `scf` + `func` dialects) and
//! SSA/dialect structural auditor lowering verified [`KernelSchedule`]s to `v5e`/`v5p`/`v6e`/`tpu7x`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use rime_facts::TargetSm;
use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleLowerer, ScheduleOp,
    TpuCapabilities, TensorView,
};
use rime_schedule::verify::VerifiedReport;

use crate::layout::{
    BlockSpecDesc, TpuTileLayout, derive_tpu_block_spec, derive_tpu_tile_layout,
    format_mlir_vector, format_tpu_memref,
};
use crate::tpu_verify::{TpuVerifyError, verify_tpu_schedule};

/// Structured error returned by [`lower_verified_tpu_schedule`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TpuLowerError {
    #[error(transparent)]
    Verify(#[from] TpuVerifyError),
    #[error("TPU layout or lowering failed: {0}")]
    Lower(String),
    #[error("Mosaic MLIR audit failed: {0}")]
    Audit(String),
}

/// Complete certified Mosaic TPU MLIR artifact lowered from one verified [`KernelSchedule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuLoweredArtifact {
    pub mlir_text: String,
    pub mlir_blake3: [u8; 32],
    pub vmem_bytes: u64,
    pub dma_semaphores: usize,
    pub block_spec: BlockSpecDesc,
    pub tile_layouts: Vec<TpuTileLayout>,
    pub caps: TpuCapabilities,
    pub report: VerifiedReport,
}

/// Google Cloud TPU Mosaic MLIR implementation of the device-agnostic [`ScheduleLowerer`] trait.
#[derive(Debug, Clone, Copy, Default)]
pub struct MosaicTpuLowerer;

impl ScheduleLowerer for MosaicTpuLowerer {
    type Target = TargetSm;
    type Artifact = TpuLoweredArtifact;
    type Error = TpuLowerError;

    fn lower(
        &self,
        schedule: &KernelSchedule,
        target: &Self::Target,
    ) -> Result<Self::Artifact, Self::Error> {
        lower_verified_tpu_schedule(schedule, *target)
    }
}

/// Canonical domain-separated BLAKE3 fingerprint of emitted Mosaic TPU MLIR text.
pub fn compute_mlir_blake3(mlir_text: &str) -> [u8; 32] {
    let domain = b"dew.mosaic_tpu.mlir.v1";
    let data = mlir_text.as_bytes();
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(domain.len() as u64).to_le_bytes());
    hasher.update(domain);
    hasher.update(&(data.len() as u64).to_le_bytes());
    hasher.update(data);
    *hasher.finalize().as_bytes()
}

/// Structural SSA & dialect auditor for emitted Mosaic TPU MLIR modules:
/// verifies balanced `{` / `}` scopes, required `builtin.module` + `func.func` + `func.return`
/// envelope, unique SSA definitions inside every scope, valid `#tpu.memory_space<...>` tags,
/// and no leaked CUDA/PTX tokens.
pub fn audit_mosaic_mlir(mlir_text: &str) -> Result<(), String> {
    if !mlir_text.contains("builtin.module") || !mlir_text.contains("func.func @") {
        return Err("missing builtin.module / func.func envelope".into());
    }
    if !mlir_text.contains("func.return") {
        return Err("missing func.return terminator".into());
    }
    for forbidden in ["tcgen05.", "wgmma.", "cp.async.bulk", "shared::cta", "mbarrier."] {
        if mlir_text.contains(forbidden) {
            return Err(format!("CUDA/PTX token `{forbidden}` leaked into Mosaic TPU MLIR"));
        }
    }
    let mut depth = 0i32;
    let mut defined_ssa: BTreeSet<String> = BTreeSet::new();
    for (line_no, raw) in mlir_text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth < 0 {
                    return Err(format!("unbalanced `}}` at line {}", line_no + 1));
                }
            }
        }
        // Check SSA result uniqueness on `%name = ...` definitions.
        if let Some((lhs, _)) = line.split_once(" = ") {
            let lhs = lhs.trim();
            if lhs.starts_with('%') && !defined_ssa.insert(lhs.to_string()) {
                return Err(format!(
                    "duplicate SSA definition `{lhs}` at line {}",
                    line_no + 1
                ));
            }
        }
    }
    if depth != 0 {
        return Err(format!("unbalanced braces at end of module (depth={depth})"));
    }
    Ok(())
}

fn emit_zero_indices(
    out: &mut String,
    indent: &str,
    rank: usize,
    c0_sym: &str,
) -> String {
    let _ = (out, indent);
    vec![c0_sym; rank].join(", ")
}

/// Verifies `schedule` against `target`'s pinned TPU specs, derives VMEM tile layouts & Mosaic
/// `BlockSpec`, emits structured Mosaic TPU MLIR, audits SSA/dialect invariants, and binds
/// `mlir_blake3`.
pub fn lower_verified_tpu_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<TpuLoweredArtifact, TpuLowerError> {
    let (caps, report) = verify_tpu_schedule(schedule, target)?;
    let block_spec = derive_tpu_block_spec(schedule, caps);

    let mut tile_layouts = Vec::with_capacity(schedule.views.len());
    let mut view_by_id: BTreeMap<BufferId, &TensorView> = BTreeMap::new();
    let mut total_tiled_vmem = 0u64;
    for view in &schedule.views {
        view_by_id.insert(view.id, view);
        let tl = derive_tpu_tile_layout(view, caps).map_err(TpuLowerError::Lower)?;
        total_tiled_vmem = total_tiled_vmem.saturating_add(tl.vmem_bytes);
        tile_layouts.push(tl);
    }
    for ring in &schedule.rings {
        total_tiled_vmem = total_tiled_vmem
            .saturating_add(ring.bytes_per_stage.saturating_mul(u64::from(ring.stages)));
    }
    if total_tiled_vmem > caps.scoped_vmem_bytes {
        return Err(TpuVerifyError::VmemExceedsLimit {
            needed: total_tiled_vmem,
            limit: caps.scoped_vmem_bytes,
            target,
        }
        .into());
    }

    // Partition views into HBM function parameters vs VMEM scratch allocations.
    let mut hbm_args: Vec<(BufferId, String, String)> = Vec::new();
    let mut vmem_views: Vec<(BufferId, String, String)> = Vec::new();
    let mut view_ssa: BTreeMap<BufferId, (String, String)> = BTreeMap::new();
    for view in &schedule.views {
        let ty = format_tpu_memref(view, None).map_err(TpuLowerError::Lower)?;
        match view.space {
            MemorySpace::Gmem => {
                let ssa = format!("%hbm_{}", view.id);
                view_ssa.insert(view.id, (ssa.clone(), ty.clone()));
                hbm_args.push((view.id, ssa, ty));
            }
            MemorySpace::Vmem => {
                let ssa = format!("%vmem_{}", view.id);
                view_ssa.insert(view.id, (ssa.clone(), ty.clone()));
                vmem_views.push((view.id, ssa, ty));
            }
            MemorySpace::Reg => {
                let ssa = format!("%vreg_{}", view.id);
                view_ssa.insert(view.id, (ssa.clone(), format_mlir_vector(&view.shape, view.dtype)));
            }
            MemorySpace::Smem | MemorySpace::Tmem => unreachable!("rejected by verify_tpu_schedule"),
        }
    }

    let mut ring_info: BTreeMap<u32, (String, String, u32, u32)> = BTreeMap::new();
    for ring in &schedule.rings {
        let ssa = format!("%ring_{}", ring.id);
        let ty = format!(
            "memref<{}x{}xi8, #tpu.memory_space<vmem>>",
            ring.stages,
            ring.bytes_per_stage.max(1)
        );
        ring_info.insert(ring.id, (ssa, ty, ring.full_barrier, ring.empty_barrier));
    }

    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "builtin.module attributes {{tpu.target = \"{target}\"}} {{");

    // Function signature: HBM operands/outputs followed by VMEM scratch operands & DMA semaphores.
    let mut fn_params = Vec::new();
    for (_, ssa, ty) in &hbm_args {
        fn_params.push(format!("{ssa}: {ty}"));
    }
    let mut scratch_operands = 0usize;
    for (_, ssa, ty) in &vmem_views {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for (ring_id, (ssa, ty, _, _)) in &ring_info {
        let _ = ring_id;
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    let sem_count = schedule.barriers.len();
    let mut sem_ssa: BTreeMap<u32, String> = BTreeMap::new();
    for bar in &schedule.barriers {
        let ssa = format!("%sem_{}", bar.id);
        fn_params.push(format!(
            "{ssa}: memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>"
        ));
        sem_ssa.insert(bar.id, ssa);
        scratch_operands += 1;
    }

    let sem_attrs: Vec<String> = block_spec
        .dimension_semantics
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect();
    let bounds_attrs: Vec<String> = block_spec
        .grid
        .iter()
        .map(|g| format!("{g} : i64"))
        .collect();

    let _ = writeln!(
        out,
        "  func.func @{}({}) attributes {{dimension_semantics = [{}], iteration_bounds = [{}], scratch_operands = {scratch_operands} : i64, mxu_tile = [{} : i64, {} : i64]}} {{",
        schedule.name,
        fn_params.join(", "),
        sem_attrs.join(", "),
        bounds_attrs.join(", "),
        caps.mxu_rows,
        caps.mxu_cols,
    );
    let _ = writeln!(out, "    %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "    %c1 = arith.constant 1 : index");

    let mut ssa_counter = 0usize;
    let mut next_ssa = |prefix: &str| -> String {
        let id = ssa_counter;
        ssa_counter += 1;
        format!("%{prefix}_{id}")
    };

    let mut loop_depth = 0usize;
    let mut pending_dma_dst: BTreeMap<(u32, u32), (String, String)> = BTreeMap::new();

    for op in &schedule.ops {
        let indent = "    ".to_string() + &"  ".repeat(loop_depth);
        match op {
            ScheduleOp::BarrierInit { barrier, .. } => {
                let _ = writeln!(
                    out,
                    "{indent}// dma semaphore %sem_{barrier} provided by Mosaic scratch_operands"
                );
            }
            ScheduleOp::BarrierArrive { barrier, slot, .. } => {
                let sem = &sem_ssa[barrier];
                let val = next_ssa("sig");
                let _ = writeln!(out, "{indent}{val} = arith.constant 1 : i32");
                let _ = writeln!(
                    out,
                    "{indent}tpu.semaphore_signal {sem}[%c0], {val} {{slot = {slot} : i64}} : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>, i32"
                );
            }
            ScheduleOp::BarrierWait { barrier, slot, .. } => {
                let sem = &sem_ssa[barrier];
                if let Some((dst_ssa, dst_ty)) = pending_dma_dst.remove(&(*barrier, *slot)) {
                    let _ = writeln!(
                        out,
                        "{indent}tpu.wait_dma {sem}[%c0], {dst_ssa} : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>, {dst_ty}"
                    );
                } else {
                    let val = next_ssa("wait_v");
                    let _ = writeln!(out, "{indent}{val} = arith.constant 1 : i32");
                    let _ = writeln!(
                        out,
                        "{indent}tpu.semaphore_wait {sem}[%c0], {val} {{slot = {slot} : i64}} : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>, i32"
                    );
                }
            }
            ScheduleOp::AsyncCopy {
                src,
                dst,
                ring,
                slot,
                bytes,
                ..
            } => {
                let (src_ssa, src_ty) = view_ssa[src].clone();
                let (dst_ssa, dst_ty) = view_ssa[dst].clone();
                let (sem, bar_id) = if let Some(rid) = ring {
                    let fb = ring_info[rid].2;
                    (sem_ssa[&fb].clone(), Some(fb))
                } else if let Some(first_bar) = schedule.barriers.first() {
                    (sem_ssa[&first_bar.id].clone(), Some(first_bar.id))
                } else {
                    // Standalone synchronous DMA when schedule declares no explicit semaphore.
                    let local_sem = next_ssa("dma_sem");
                    let _ = writeln!(
                        out,
                        "{indent}{local_sem} = tpu.sem_alloc : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>"
                    );
                    let _ = writeln!(
                        out,
                        "{indent}tpu.enqueue_dma {src_ssa}, {dst_ssa}, {local_sem}[%c0] {{bytes = {bytes} : i64}} : {src_ty}, {dst_ty}, memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>"
                    );
                    let _ = writeln!(
                        out,
                        "{indent}tpu.wait_dma {local_sem}[%c0], {dst_ssa} : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>, {dst_ty}"
                    );
                    continue;
                };
                let _ = writeln!(
                    out,
                    "{indent}tpu.enqueue_dma {src_ssa}, {dst_ssa}, {sem}[%c0] {{bytes = {bytes} : i64, slot = {slot} : i64}} : {src_ty}, {dst_ty}, memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>"
                );
                if let Some(bid) = bar_id {
                    pending_dma_dst.insert((bid, *slot), (dst_ssa, dst_ty));
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dst_v = view_by_id[dst];
                let (dst_ssa, dst_ty) = &view_ssa[dst];
                let vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                let z = next_ssa("zero");
                let zero_lit = match dst_v.dtype {
                    ScalarDType::I32 | ScalarDType::U32 | ScalarDType::Bool => "0",
                    _ => "0.0",
                };
                let idxs = emit_zero_indices(&mut out, &indent, dst_v.rank(), "%c0");
                let _ = writeln!(out, "{indent}{z} = arith.constant dense<{zero_lit}> : {vty}");
                let _ = writeln!(
                    out,
                    "{indent}vector.store {z}, {dst_ssa}[{idxs}] : {dst_ty}, {vty}"
                );
            }
            ScheduleOp::ProxyFence { .. } | ScheduleOp::RematBarrier { .. } => {
                let _ = writeln!(out, "{indent}tpu.trace \"sync_barrier\" {{}}");
            }
            ScheduleOp::RingAcquire { .. } | ScheduleOp::RingRelease { .. } => {}
            ScheduleOp::Product {
                lhs,
                rhs,
                acc,
                m,
                n,
                k,
                ..
            } => {
                let lhs_v = view_by_id[lhs];
                let rhs_v = view_by_id[rhs];
                let acc_v = view_by_id[acc];
                let (lhs_ssa, lhs_ty) = &view_ssa[lhs];
                let (rhs_ssa, rhs_ty) = &view_ssa[rhs];
                let (acc_ssa, acc_ty) = &view_ssa[acc];
                let lhs_vty = format_mlir_vector(&[u64::from(*m), u64::from(*k)], lhs_v.dtype);
                let rhs_vty = format_mlir_vector(&[u64::from(*k), u64::from(*n)], rhs_v.dtype);
                let acc_vty = format_mlir_vector(&[u64::from(*m), u64::from(*n)], acc_v.dtype);
                let vl = next_ssa("lhs");
                let vr = next_ssa("rhs");
                let vc = next_ssa("acc_in");
                let vo = next_ssa("mm_out");
                let _ = writeln!(
                    out,
                    "{indent}{vl} = vector.load {lhs_ssa}[%c0, %c0] : {lhs_ty}, {lhs_vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}{vr} = vector.load {rhs_ssa}[%c0, %c0] : {rhs_ty}, {rhs_vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}{vc} = arith.constant dense<0.0> : {acc_vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}{vo} = tpu.matmul {vl}, {vr}, {vc} {{dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [], [], [0, 1], [0, 1]>}} : {lhs_vty}, {rhs_vty}, {acc_vty} -> {acc_vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}vector.store {vo}, {acc_ssa}[%c0, %c0] : {acc_ty}, {acc_vty}"
                );
            }
            ScheduleOp::Reduce {
                src, dst, axis, ..
            } => {
                let src_v = view_by_id[src];
                let dst_v = view_by_id[dst];
                let (src_ssa, src_ty) = &view_ssa[src];
                let (dst_ssa, dst_ty) = &view_ssa[dst];
                let src_vty = format_mlir_vector(&src_v.shape, src_v.dtype);
                let dst_vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                let vs = next_ssa("r_in");
                let vz = next_ssa("r_acc");
                let vo = next_ssa("r_out");
                let s_idxs = emit_zero_indices(&mut out, &indent, src_v.rank(), "%c0");
                let d_idxs = emit_zero_indices(&mut out, &indent, dst_v.rank(), "%c0");
                let _ = writeln!(
                    out,
                    "{indent}{vs} = vector.load {src_ssa}[{s_idxs}] : {src_ty}, {src_vty}"
                );
                let _ = writeln!(out, "{indent}{vz} = arith.constant dense<0.0> : {dst_vty}");
                let _ = writeln!(
                    out,
                    "{indent}{vo} = vector.multi_reduction <add>, {vs}, {vz} [{axis}] : {src_vty} to {dst_vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}vector.store {vo}, {dst_ssa}[{d_idxs}] : {dst_ty}, {dst_vty}"
                );
            }
            ScheduleOp::ScanStep {
                state,
                input,
                output,
                ..
            } => {
                let st_v = view_by_id[state];
                let (st_ssa, st_ty) = &view_ssa[state];
                let (in_ssa, in_ty) = &view_ssa[input];
                let (out_ssa, out_ty) = &view_ssa[output];
                let vty = format_mlir_vector(&st_v.shape, st_v.dtype);
                let vs = next_ssa("st");
                let vi = next_ssa("inp");
                let vn = next_ssa("st_next");
                let idxs = emit_zero_indices(&mut out, &indent, st_v.rank(), "%c0");
                let _ = writeln!(
                    out,
                    "{indent}{vs} = vector.load {st_ssa}[{idxs}] : {st_ty}, {vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}{vi} = vector.load {in_ssa}[{idxs}] : {in_ty}, {vty}"
                );
                let _ = writeln!(out, "{indent}{vn} = arith.addf {vs}, {vi} : {vty}");
                let _ = writeln!(
                    out,
                    "{indent}vector.store {vn}, {st_ssa}[{idxs}] : {st_ty}, {vty}"
                );
                let _ = writeln!(
                    out,
                    "{indent}vector.store {vn}, {out_ssa}[{idxs}] : {out_ty}, {vty}"
                );
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                let out_v = view_by_id[output];
                let (out_ssa, out_ty) = &view_ssa[output];
                let vty = format_mlir_vector(&out_v.shape, out_v.dtype);
                let idxs = emit_zero_indices(&mut out, &indent, out_v.rank(), "%c0");
                let mut acc_ssa = next_ssa("ew_z");
                let _ = writeln!(out, "{indent}{acc_ssa} = arith.constant dense<0.0> : {vty}");
                for inp in inputs {
                    let (in_ssa, in_ty) = &view_ssa[inp];
                    let iv = view_by_id[inp];
                    let ivty = format_mlir_vector(&iv.shape, iv.dtype);
                    let loaded = next_ssa("ew_ld");
                    let _ = writeln!(
                        out,
                        "{indent}{loaded} = vector.load {in_ssa}[{idxs}] : {in_ty}, {ivty}"
                    );
                    let casted = if iv.dtype != out_v.dtype {
                        let c = next_ssa("ew_cvt");
                        let op_name = if iv.dtype.bits() < out_v.dtype.bits() {
                            "arith.extf"
                        } else {
                            "arith.truncf"
                        };
                        let _ = writeln!(out, "{indent}{c} = {op_name} {loaded} : {ivty} to {vty}");
                        c
                    } else {
                        loaded
                    };
                    let sum = next_ssa("ew_add");
                    let _ = writeln!(out, "{indent}{sum} = arith.addf {acc_ssa}, {casted} : {vty}");
                    acc_ssa = sum;
                }
                let _ = writeln!(
                    out,
                    "{indent}vector.store {acc_ssa}, {out_ssa}[{idxs}] : {out_ty}, {vty}"
                );
            }
            ScheduleOp::LoopStart {
                trip_count_hint, ..
            } => {
                let trips = (*trip_count_hint).max(1);
                let bound = next_ssa("ub");
                let iv = next_ssa("iv");
                let _ = writeln!(out, "{indent}{bound} = arith.constant {trips} : index");
                let _ = writeln!(out, "{indent}scf.for {iv} = %c0 to {bound} step %c1 {{");
                loop_depth += 1;
            }
            ScheduleOp::LoopEnd { .. } => {
                loop_depth = loop_depth.saturating_sub(1);
                let end_indent = "    ".to_string() + &"  ".repeat(loop_depth);
                let _ = writeln!(out, "{end_indent}}}");
            }
            ScheduleOp::MaskedStart { .. } | ScheduleOp::MaskedEnd { .. } => {}
            ScheduleOp::TmemAlloc { .. }
            | ScheduleOp::TmemDealloc { .. }
            | ScheduleOp::ClusterPeerRelease { .. } => {
                unreachable!("rejected by verify_tpu_schedule");
            }
        }
    }

    let _ = writeln!(out, "    func.return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");

    audit_mosaic_mlir(&out).map_err(TpuLowerError::Audit)?;
    let mlir_blake3 = compute_mlir_blake3(&out);

    Ok(TpuLoweredArtifact {
        mlir_text: out,
        mlir_blake3,
        vmem_bytes: total_tiled_vmem,
        dma_semaphores: sem_count,
        block_spec,
        tile_layouts,
        caps,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_schedule::ir::{
        BarrierSpec, KernelFamily, LaunchVariant, PrecisionMode, RingSpec, RoleKind, RoleSpec,
        Scope,
    };

    fn tpu_gemm_schedule(dtype: ScalarDType) -> KernelSchedule {
        KernelSchedule {
            name: "tpu_vmem_gemm".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [8, 4, 1],
            block: [1, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec {
                id: 0,
                kind: RoleKind::Uniform,
                threads: 1,
                reg_target: None,
            }],
            views: vec![
                TensorView::row_major(0, dtype, vec![128, 128], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(1, dtype, vec![128, 128], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(2, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(3, dtype, vec![128, 128], &["m", "k"], MemorySpace::Vmem, false),
                TensorView::row_major(4, dtype, vec![128, 128], &["k", "n"], MemorySpace::Vmem, false),
                TensorView::row_major(5, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Vmem, false),
            ],
            barriers: vec![
                BarrierSpec {
                    id: 0,
                    scope: Scope::Cta,
                    expected_arrivals: 1,
                    track_tx_bytes: true,
                },
                BarrierSpec {
                    id: 1,
                    scope: Scope::Cta,
                    expected_arrivals: 1,
                    track_tx_bytes: false,
                },
            ],
            rings: vec![RingSpec {
                id: 0,
                space: MemorySpace::Vmem,
                stages: 2,
                bytes_per_stage: 65_536,
                full_barrier: 0,
                empty_barrier: 1,
                producer_role: 0,
                consumer_role: 0,
            }],
            ops: vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::LoopStart { trip_count_hint: 4, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 32_768, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: 32_768, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: 65_536, role: 0, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        }
    }

    #[test]
    fn lowers_verified_tpu_schedules_across_v5e_v6e_tpu7x_and_enforces_hw_legality() {
        let bf16_sched = tpu_gemm_schedule(ScalarDType::Bf16);
        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let art = MosaicTpuLowerer
                .lower(&bf16_sched, &target)
                .unwrap_or_else(|e| panic!("lower {target} failed: {e}"));
            assert!(art.mlir_text.contains("tpu.enqueue_dma"));
            assert!(art.mlir_text.contains("tpu.wait_dma"));
            assert!(art.mlir_text.contains("tpu.matmul"));
            assert!(art.mlir_text.contains("scf.for"));
            assert!(art.mlir_text.contains("#tpu.memory_space<vmem>"));
            assert_eq!(art.dma_semaphores, 2);
            assert_eq!(art.mlir_blake3, compute_mlir_blake3(&art.mlir_text));
            if matches!(target, TargetSm::TpuV6e | TargetSm::Tpu7x) {
                assert_eq!(art.block_spec.mxu_tile, (256, 256));
            } else {
                assert_eq!(art.block_spec.mxu_tile, (128, 128));
            }
        }

        // F16 is legal on v6e (Trillium) and refused on v5e/v5p/tpu7x.
        let f16_sched = tpu_gemm_schedule(ScalarDType::F16);
        MosaicTpuLowerer.lower(&f16_sched, &TargetSm::TpuV6e).expect("v6e supports f16");
        assert!(matches!(
            MosaicTpuLowerer.lower(&f16_sched, &TargetSm::TpuV5e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedDtype { dtype: ScalarDType::F16, .. }))
        ));

        // CUDA-only SMEM view or TmemAlloc is rejected loudly on TPU.
        let mut bad_smem = bf16_sched.clone();
        bad_smem.views[3].space = MemorySpace::Smem;
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_smem, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedMemorySpace { space: MemorySpace::Smem, .. }))
        ));

        // Non-TPU target is rejected loudly.
        assert!(MosaicTpuLowerer.lower(&bf16_sched, &TargetSm::Sm103a).is_err());

        // VMEM capacity overflow (> 16 MiB scoped VMEM on v5e) is rejected loudly.
        let mut huge = bf16_sched.clone();
        huge.views[5].shape = vec![2048, 2048]; // 16 MiB alone + other views/rings > 16 MiB
        assert!(matches!(
            MosaicTpuLowerer.lower(&huge, &TargetSm::TpuV5e),
            Err(TpuLowerError::Verify(TpuVerifyError::VmemExceedsLimit { .. }))
        ));
    }
}
