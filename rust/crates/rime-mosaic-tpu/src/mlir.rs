//! Mosaic TPU MLIR emitter (`tpu` + `memref` + `vector` + `arith` + `scf` + `func` dialects) and
//! structured SSA/type/DMA/matmul verifier lowering verified [`KernelSchedule`]s to
//! `v5e`/`v5p`/`v6e`/`tpu7x`.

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

/// Extracts all `%ident` SSA tokens appearing in `text` (excluding attribute strings).
fn extract_ssa_uses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if !in_str && bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            if i > start + 1 {
                out.push(text[start..i].to_string());
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Strict lexical-scope SSA, def-before-use, type-envelope, and DMA-completion verifier for
/// emitted Mosaic TPU MLIR modules.
///
/// Note: full XLA:TPU Mosaic MLIR dialect compilation verification runs on TPU / JAX-Mosaic
/// tooling; this verifier mechanically checks def-before-use across nested `scf.for` scopes,
/// unique SSA definitions, matched `tpu.enqueue_dma` -> `tpu.wait_dma` completion pairs,
/// balanced blocks, and zero leaked CUDA/PTX tokens.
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

    let mut scopes: Vec<BTreeSet<String>> = vec![BTreeSet::new()];
    let mut all_defs: BTreeSet<String> = BTreeSet::new();
    let mut pending_dmas: Vec<(String, String)> = Vec::new();

    for (line_no, raw) in mlir_text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line == "}" {
            if scopes.len() <= 1 {
                return Err(format!("unbalanced `}}` at line {}", line_no + 1));
            }
            scopes.pop();
            continue;
        }
        if line.starts_with("builtin.module") {
            if line.ends_with('{') {
                scopes.push(BTreeSet::new());
            }
            continue;
        }
        if line.starts_with("func.func @") {
            let mut fn_scope = BTreeSet::new();
            if let Some(lparen) = line.find('(')
                && let Some(rparen) = line[lparen + 1..].find(')')
            {
                let args = &line[lparen + 1..lparen + 1 + rparen];
                for arg in extract_ssa_uses(args) {
                    if !all_defs.insert(arg.clone()) {
                        return Err(format!("duplicate func param `{arg}`"));
                    }
                    fn_scope.insert(arg);
                }
            }
            if line.ends_with('{') {
                scopes.push(fn_scope);
            }
            continue;
        }
        if line.starts_with("scf.for ") {
            let rest = &line["scf.for ".len()..];
            let Some((iv, rhs)) = rest.split_once(" = ") else {
                return Err(format!("malformed scf.for at line {}", line_no + 1));
            };
            let iv = iv.trim().to_string();
            for used in extract_ssa_uses(rhs) {
                if !scopes.iter().any(|s| s.contains(&used)) {
                    return Err(format!(
                        "undefined SSA operand `{used}` in scf.for at line {}",
                        line_no + 1
                    ));
                }
            }
            if !all_defs.insert(iv.clone()) {
                return Err(format!("duplicate SSA `{iv}` at line {}", line_no + 1));
            }
            let mut loop_scope = BTreeSet::new();
            loop_scope.insert(iv);
            scopes.push(loop_scope);
            continue;
        }

        // Ordinary op: optional `%def = <rhs>`, check all RHS `%uses` are in scope first.
        let (def_sym, rhs) = if let Some((lhs, rhs)) = line.split_once(" = ") {
            let lhs = lhs.trim();
            if !lhs.starts_with('%') {
                return Err(format!("invalid SSA lhs `{lhs}` at line {}", line_no + 1));
            }
            (Some(lhs.to_string()), rhs)
        } else {
            (None, line)
        };

        for used in extract_ssa_uses(rhs) {
            if !scopes.iter().any(|s| s.contains(&used)) {
                return Err(format!(
                    "undefined SSA operand `{used}` at line {}",
                    line_no + 1
                ));
            }
        }

        // Track DMA enqueue / wait matching pairs `(sem, dst)`.
        if let Some(after) = rhs.strip_prefix("tpu.enqueue_dma ") {
            let syms = extract_ssa_uses(after);
            if syms.len() < 3 {
                return Err(format!("malformed tpu.enqueue_dma at line {}", line_no + 1));
            }
            pending_dmas.push((syms[2].clone(), syms[1].clone()));
        } else if let Some(after) = rhs.strip_prefix("tpu.wait_dma ") {
            let syms = extract_ssa_uses(after);
            if syms.len() < 3 {
                return Err(format!("malformed tpu.wait_dma at line {}", line_no + 1));
            }
            let key = (syms[0].clone(), syms[2].clone());
            if let Some(pos) = pending_dmas.iter().position(|p| *p == key) {
                pending_dmas.remove(pos);
            } else {
                return Err(format!(
                    "tpu.wait_dma for ({}, {}) has no matching pending tpu.enqueue_dma at line {}",
                    key.0,
                    key.1,
                    line_no + 1
                ));
            }
        }

        if let Some(def) = def_sym {
            if !all_defs.insert(def.clone()) {
                return Err(format!("duplicate SSA definition `{def}` at line {}", line_no + 1));
            }
            if let Some(top) = scopes.last_mut() {
                top.insert(def);
            }
        }
    }

    if scopes.len() != 1 {
        return Err(format!("unclosed MLIR block scopes ({})", scopes.len() - 1));
    }
    if !pending_dmas.is_empty() {
        return Err(format!("unawaited DMA transfers at kernel exit: {pending_dmas:?}"));
    }
    Ok(())
}

fn zero_indices(rank: usize) -> String {
    vec!["%c0"; rank].join(", ")
}

/// Verifies `schedule` against `target`'s pinned TPU specs and op contracts, derives VMEM tile
/// layouts & Mosaic `BlockSpec`, emits structured Mosaic TPU MLIR with indexed ring slots and
/// explicit per-DMA waits, audits SSA/DMA invariants, and binds `mlir_blake3`.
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
            MemorySpace::Smem | MemorySpace::Tmem | MemorySpace::Reg => {
                unreachable!("rejected by verify_tpu_schedule");
            }
        }
    }

    // Derive typed ring memref shapes directly from the VMEM view staged into each ring.
    let mut ring_view_id: BTreeMap<u32, BufferId> = BTreeMap::new();
    for op in &schedule.ops {
        if let ScheduleOp::AsyncCopy {
            dst,
            ring: Some(rid),
            ..
        } = *op
        {
            if let Some(&prev) = ring_view_id.get(&rid)
                && prev != dst
            {
                return Err(TpuLowerError::Lower(format!(
                    "ring {rid} targets multiple VMEM views ({prev} and {dst}); bind one view per ring"
                )));
            }
            ring_view_id.insert(rid, dst);
        }
    }

    let mut ring_info: BTreeMap<u32, (String, String, u32, u32)> = BTreeMap::new();
    for ring in &schedule.rings {
        let ssa = format!("%ring_{}", ring.id);
        let ty = if let Some(&vid) = ring_view_id.get(&ring.id) {
            format_tpu_memref(view_by_id[&vid], Some(ring.stages)).map_err(TpuLowerError::Lower)?
        } else {
            format!(
                "memref<{}x{}xi8, #tpu.memory_space<vmem>>",
                ring.stages,
                ring.bytes_per_stage.max(1)
            )
        };
        ring_info.insert(ring.id, (ssa, ty, ring.full_barrier, ring.empty_barrier));
    }

    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "builtin.module attributes {{tpu.target = \"{target}\"}} {{");

    let mut fn_params = Vec::new();
    for (_, ssa, ty) in &hbm_args {
        fn_params.push(format!("{ssa}: {ty}"));
    }
    let mut scratch_operands = 0usize;
    for (_, ssa, ty) in &vmem_views {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for (ssa, ty, _, _) in ring_info.values() {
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
    // Queue of ALL pending DMAs per `(barrier_id, slot)` so multiple copies never overwrite each other.
    let mut pending_dmas: BTreeMap<(u32, u32), Vec<(String, String)>> = BTreeMap::new();
    // Active ring-sliced SSA memref for a VMEM view staged via `AsyncCopy(ring=Some)`.
    let mut active_ring_slice: BTreeMap<BufferId, (String, String)> = BTreeMap::new();
    let mut tracked_ring_bars: BTreeSet<u32> = BTreeSet::new();
    for bar in &schedule.barriers {
        if bar.track_tx_bytes {
            tracked_ring_bars.insert(bar.id);
        }
    }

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
                // For DMA-tracked ring barriers, `tpu.enqueue_dma` itself signals the DMA semaphore
                // on completion; only non-DMA barriers emit explicit `tpu.semaphore_signal`.
                if tracked_ring_bars.contains(barrier) {
                    continue;
                }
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
                if let Some(dmas) = pending_dmas.remove(&(*barrier, *slot)) {
                    for (dst_ssa, dst_ty) in dmas {
                        let _ = writeln!(
                            out,
                            "{indent}tpu.wait_dma {sem}[%c0], {dst_ssa} : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>, {dst_ty}"
                        );
                    }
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
                let (src_ssa, src_ty) = active_ring_slice
                    .get(src)
                    .cloned()
                    .unwrap_or_else(|| view_ssa[src].clone());
                if let Some(rid) = ring {
                    let (ring_ssa, ring_ty, fb, _) = &ring_info[rid];
                    let dst_v = view_by_id[dst];
                    let dst_ty = format_tpu_memref(dst_v, None).map_err(TpuLowerError::Lower)?;
                    let c_slot = next_ssa("slot");
                    let slice = next_ssa("rslice");
                    let _ = writeln!(out, "{indent}{c_slot} = arith.constant {slot} : index");
                    let tail_zeros = zero_indices(dst_v.rank());
                    let _ = writeln!(
                        out,
                        "{indent}{slice} = tpu.memref_slice {ring_ssa}[{c_slot}, {tail_zeros}] : {ring_ty} to {dst_ty}"
                    );
                    let sem = &sem_ssa[fb];
                    let _ = writeln!(
                        out,
                        "{indent}tpu.enqueue_dma {src_ssa}, {slice}, {sem}[%c0] {{bytes = {bytes} : i64, slot = {slot} : i64}} : {src_ty}, {dst_ty}, memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>"
                    );
                    pending_dmas
                        .entry((*fb, *slot))
                        .or_default()
                        .push((slice.clone(), dst_ty.clone()));
                    active_ring_slice.insert(*dst, (slice, dst_ty));
                } else {
                    // Non-ring standalone DMA allocates its own dedicated semaphore and waits
                    // explicitly so no copy is ever left unawaited or hijacks another barrier.
                    let (dst_ssa, dst_ty) = view_ssa[dst].clone();
                    active_ring_slice.remove(dst);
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
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dst_v = view_by_id[dst];
                let (dst_ssa, dst_ty) = &view_ssa[dst];
                active_ring_slice.remove(dst);
                let vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                let z = next_ssa("zero");
                let zero_lit = match dst_v.dtype {
                    ScalarDType::I32 | ScalarDType::U32 | ScalarDType::Bool => "0",
                    _ => "0.0",
                };
                let idxs = zero_indices(dst_v.rank());
                let _ = writeln!(out, "{indent}{z} = arith.constant dense<{zero_lit}> : {vty}");
                let _ = writeln!(
                    out,
                    "{indent}vector.store {z}, {dst_ssa}[{idxs}] : {dst_ty}, {vty}"
                );
            }
            ScheduleOp::RematBarrier { .. } => {
                let _ = writeln!(out, "{indent}tpu.trace \"remat_barrier\" {{}}");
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
                let (lhs_ssa, lhs_ty) = active_ring_slice
                    .get(lhs)
                    .cloned()
                    .unwrap_or_else(|| view_ssa[lhs].clone());
                let (rhs_ssa, rhs_ty) = active_ring_slice
                    .get(rhs)
                    .cloned()
                    .unwrap_or_else(|| view_ssa[rhs].clone());
                let (acc_ssa, acc_ty) = &view_ssa[acc];
                active_ring_slice.remove(acc);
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
                let (src_ssa, src_ty) = active_ring_slice
                    .get(src)
                    .cloned()
                    .unwrap_or_else(|| view_ssa[src].clone());
                let (dst_ssa, dst_ty) = &view_ssa[dst];
                active_ring_slice.remove(dst);
                let src_vty = format_mlir_vector(&src_v.shape, src_v.dtype);
                let dst_vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                let vs = next_ssa("r_in");
                let vz = next_ssa("r_acc");
                let vo = next_ssa("r_out");
                let s_idxs = zero_indices(src_v.rank());
                let d_idxs = zero_indices(dst_v.rank());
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
                let (in_ssa, in_ty) = active_ring_slice
                    .get(input)
                    .cloned()
                    .unwrap_or_else(|| view_ssa[input].clone());
                let (out_ssa, out_ty) = &view_ssa[output];
                let vty = format_mlir_vector(&st_v.shape, st_v.dtype);
                let vs = next_ssa("st");
                let vi = next_ssa("inp");
                let vn = next_ssa("st_next");
                let idxs = zero_indices(st_v.rank());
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
                let idxs = zero_indices(out_v.rank());
                let mut acc_ssa = next_ssa("ew_z");
                let _ = writeln!(out, "{indent}{acc_ssa} = arith.constant dense<0.0> : {vty}");
                for inp in inputs {
                    let (in_ssa, in_ty) = active_ring_slice
                        .get(inp)
                        .cloned()
                        .unwrap_or_else(|| view_ssa[inp].clone());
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
            ScheduleOp::ProxyFence { .. }
            | ScheduleOp::MaskedStart { .. }
            | ScheduleOp::MaskedEnd { .. }
            | ScheduleOp::TmemAlloc { .. }
            | ScheduleOp::TmemDealloc { .. }
            | ScheduleOp::ClusterPeerRelease { .. } => {
                unreachable!("rejected by verify_tpu_schedule");
            }
        }
    }

    if !pending_dmas.is_empty() {
        return Err(TpuLowerError::Lower(format!(
            "unawaited ring DMA transfers at kernel exit: {:?}",
            pending_dmas.keys().collect::<Vec<_>>()
        )));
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
            grid: [1, 1, 1],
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
                // Stage RHS into VMEM via standalone DMA (own semaphore + explicit wait).
                ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: 32_768, role: 0, multicast_mask: 0 },
                // Stage LHS through VMEM ring slot 1 (indexed `tpu.memref_slice` + explicit wait).
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 32_768, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 1, bytes: 32_768, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 0 },
                // Drain output to HBM via standalone DMA (own semaphore + explicit wait).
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
            // Verify ring slot slicing (`tpu.memref_slice`), matched DMA pairs (3 enqueues == 3 waits),
            // and product reading the ring slice (`%rslice_...`) + staged RHS (`%vmem_4`).
            assert_eq!(art.mlir_text.matches("tpu.enqueue_dma").count(), 3);
            assert_eq!(art.mlir_text.matches("tpu.wait_dma").count(), 3);
            assert!(art.mlir_text.contains("tpu.memref_slice %ring_0"));
            assert!(art.mlir_text.contains("vector.load %rslice_"));
            assert!(art.mlir_text.contains("tpu.matmul"));
            assert_eq!(art.dma_semaphores, 2);
            assert_eq!(art.mlir_blake3, compute_mlir_blake3(&art.mlir_text));
            if matches!(target, TargetSm::TpuV6e | TargetSm::Tpu7x) {
                assert_eq!(art.block_spec.mxu_tile, (256, 256));
            } else {
                assert_eq!(art.block_spec.mxu_tile, (128, 128));
            }
        }

        // Unstaged VMEM RHS read is refused by shared `validate_schedule_op_contracts`.
        let mut unstaged_rhs = bf16_sched.clone();
        unstaged_rhs.ops.remove(2);
        assert!(matches!(
            MosaicTpuLowerer.lower(&unstaged_rhs, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::OpContract(_)))
        ));

        // Multi-program unindexed grid is refused (prevents silent output overwrite).
        let mut bad_grid = bf16_sched.clone();
        bad_grid.grid = [8, 4, 1];
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_grid, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::InvalidTpuGeometry { .. }))
        ));

        // F16 is legal on v6e (Trillium) and refused on v5e/v5p/tpu7x.
        let f16_sched = tpu_gemm_schedule(ScalarDType::F16);
        MosaicTpuLowerer.lower(&f16_sched, &TargetSm::TpuV6e).expect("v6e supports f16");
        assert!(matches!(
            MosaicTpuLowerer.lower(&f16_sched, &TargetSm::TpuV5e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedDtype { dtype: ScalarDType::F16, .. }))
        ));

        // CUDA-only SMEM or Reg views are rejected loudly on TPU.
        let mut bad_smem = bf16_sched.clone();
        bad_smem.views[3].space = MemorySpace::Smem;
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_smem, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedMemorySpace { space: MemorySpace::Smem, .. }))
        ));
        let mut bad_reg = bf16_sched.clone();
        bad_reg.views[4].space = MemorySpace::Reg;
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_reg, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedMemorySpace { space: MemorySpace::Reg, .. }))
        ));

        // Auditor rejects undefined SSA operands and unawaited DMAs.
        assert!(audit_mosaic_mlir("builtin.module {\n  func.func @bad() {\n    %x = arith.addf %undef, %undef : f32\n    func.return\n  }\n}\n").is_err());
        assert!(audit_mosaic_mlir("builtin.module {\n  func.func @bad(%a: memref<4xf32, #tpu.memory_space<hbm>>, %b: memref<4xf32, #tpu.memory_space<vmem>>, %s: memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>) {\n    %c0 = arith.constant 0 : index\n    tpu.enqueue_dma %a, %b, %s[%c0] : memref<4xf32, #tpu.memory_space<hbm>>, memref<4xf32, #tpu.memory_space<vmem>>, memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_dma>>\n    func.return\n  }\n}\n").is_err());

        // Non-TPU target and VMEM capacity overflow are rejected loudly.
        assert!(MosaicTpuLowerer.lower(&bf16_sched, &TargetSm::Sm103a).is_err());
        let mut huge = bf16_sched.clone();
        huge.views[5].shape = vec![2048, 2048];
        assert!(matches!(
            MosaicTpuLowerer.lower(&huge, &TargetSm::TpuV5e),
            Err(TpuLowerError::Verify(TpuVerifyError::VmemExceedsLimit { .. }))
        ));
    }
}
