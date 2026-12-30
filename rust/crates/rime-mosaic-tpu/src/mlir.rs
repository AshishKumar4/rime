//! Mosaic TPU MLIR emitter (`tpu` + `memref` + `vector` + `arith` + `scf` + `func` dialects)
//! matching pinned OpenXLA `xla/mosaic/dialect/tpu/{tpu,tpu_enums,tpu_ops,tpu_matmul_ops}.td`
//! (`#tpu.memory_space<hbm|vmem|semaphore_mem>`, `!tpu.dma_semaphore` / `!tpu.semaphore`,
//! `tpu.memref_slice` + `tpu.memref_squeeze` with `i32` indices, `tpu.enqueue_dma` /
//! `tpu.wait_dma` with `source(...) target(...) target_semaphore(...)`, `tpu.sem_signal` /
//! `tpu.sem_wait`, and 7-list `#tpu.dot_dimension_numbers` + `transpose_lhs_hint = false`).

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

struct PendingDma {
    dst_view: BufferId,
    src_ssa: String,
    src_ty: String,
    dst_ssa: String,
    dst_ty: String,
}

const DMA_SEM_TY: &str = "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>";
const SYNC_SEM_TY: &str = "memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>";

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

/// Extracts all `%ident` SSA tokens appearing in `text` (ignoring quoted string literals).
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
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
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

/// Pure-Rust lexical-scope SSA, def-before-use, and DMA `(source, target, semaphore)` completion
/// audit for emitted Mosaic TPU MLIR (paired with live `jaxlib.mlir` + `tpu.register_dialect`
/// `ir.Module.parse` + `operation.verify()` in `tests/test_stage34_codegen.py`).
pub fn audit_mosaic_mlir(mlir_text: &str) -> Result<(), String> {
    if !mlir_text.contains("builtin.module") || !mlir_text.contains("func.func @") {
        return Err("missing builtin.module / func.func envelope".into());
    }
    if !mlir_text.contains("func.return") {
        return Err("missing func.return terminator".into());
    }
    if !mlir_text.contains("#tpu.dimension_semantics<") || !mlir_text.contains("array<i64:") {
        return Err("missing typed Mosaic #tpu.dimension_semantics / DenseI64 iteration_bounds".into());
    }
    for forbidden in ["tcgen05.", "wgmma.", "cp.async.bulk", "shared::cta", "mbarrier."] {
        if mlir_text.contains(forbidden) {
            return Err(format!("CUDA/PTX token `{forbidden}` leaked into Mosaic TPU MLIR"));
        }
    }

    let mut scopes: Vec<BTreeSet<String>> = vec![BTreeSet::new()];
    let mut all_defs: BTreeSet<String> = BTreeSet::new();
    let mut pending_dmas: Vec<(String, String, String)> = Vec::new();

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
        if let Some(rest) = line.strip_prefix("scf.for ") {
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

        let (def_sym, rhs) = if line.starts_with('%') {
            let Some((lhs, rhs)) = line.split_once(" = ") else {
                return Err(format!("expected `%ssa = <op>` at line {}", line_no + 1));
            };
            (Some(lhs.trim().to_string()), rhs)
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

        if let Some(after) = rhs.strip_prefix("tpu.enqueue_dma ") {
            let syms = extract_ssa_uses(after);
            if syms.len() < 3 {
                return Err(format!("malformed tpu.enqueue_dma at line {}", line_no + 1));
            }
            pending_dmas.push((syms[0].clone(), syms[1].clone(), syms[2].clone()));
        } else if let Some(after) = rhs.strip_prefix("tpu.wait_dma ") {
            let syms = extract_ssa_uses(after);
            if syms.len() < 3 {
                return Err(format!("malformed tpu.wait_dma at line {}", line_no + 1));
            }
            let key = (syms[0].clone(), syms[1].clone(), syms[2].clone());
            if let Some(pos) = pending_dmas.iter().position(|p| *p == key) {
                pending_dmas.remove(pos);
            } else {
                return Err(format!(
                    "tpu.wait_dma for ({}, {}, {}) has no matching pending tpu.enqueue_dma at line {}",
                    key.0,
                    key.1,
                    key.2,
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

fn repeated_tokens(tok: &str, count: usize) -> String {
    std::iter::repeat_n(tok, count).collect::<Vec<_>>().join(", ")
}

fn is_float_dtype(dt: ScalarDType) -> bool {
    matches!(
        dt,
        ScalarDType::Bf16
            | ScalarDType::F16
            | ScalarDType::F32
            | ScalarDType::F64
            | ScalarDType::F8E4M3
            | ScalarDType::F8E5M2
            | ScalarDType::F4E2M1
    )
}

fn numeric_zero_and_add(dt: ScalarDType, op_name: &str) -> Result<(&'static str, &'static str), TpuLowerError> {
    match dt {
        ScalarDType::Bf16 | ScalarDType::F16 | ScalarDType::F32 | ScalarDType::F8E4M3 | ScalarDType::F8E5M2 => {
            Ok(("0.0", "arith.addf"))
        }
        ScalarDType::I32 => Ok(("0", "arith.addi")),
        other => Err(TpuLowerError::Lower(format!(
            "{op_name} does not support non-signless/non-float dtype {other:?} in MLIR arith"
        ))),
    }
}

fn scalar_cast_op(from: ScalarDType, to: ScalarDType) -> Result<&'static str, TpuLowerError> {
    match (from, to) {
        (a, b) if is_float_dtype(a) && is_float_dtype(b) => {
            if a.bits() < b.bits() {
                Ok("arith.extf")
            } else if a.bits() > b.bits() {
                Ok("arith.truncf")
            } else {
                Err(TpuLowerError::Lower(format!(
                    "same-width float cast {from:?} -> {to:?} requires explicit intermediate"
                )))
            }
        }
        (ScalarDType::I32, b) if is_float_dtype(b) => Ok("arith.sitofp"),
        (a, ScalarDType::I32) if is_float_dtype(a) => Ok("arith.fptosi"),
        _ => Err(TpuLowerError::Lower(format!(
            "unsupported MLIR vector cast {from:?} -> {to:?}"
        ))),
    }
}

fn require_row_major_layout(view: &TensorView, op_name: &str) -> Result<(), TpuLowerError> {
    let want: Vec<u32> = (0..view.shape.len() as u32).collect();
    if view.major_to_minor != want {
        return Err(TpuLowerError::Lower(format!(
            "{op_name} view {} non-canonical layout {:?} requires explicit transpose",
            view.id, view.major_to_minor
        )));
    }
    Ok(())
}

fn resolve_view_ssa(
    consumer_ring_slice: &BTreeMap<BufferId, (u32, u32, String, String)>,
    view_ssa: &BTreeMap<BufferId, (String, String)>,
    id: BufferId,
) -> (String, String) {
    consumer_ring_slice
        .get(&id)
        .map(|(_, _, ssa, ty)| (ssa.clone(), ty.clone()))
        .unwrap_or_else(|| view_ssa[&id].clone())
}

#[allow(clippy::too_many_arguments)]
fn emit_load_shaped_and_cast(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
    view: &TensorView,
    ssa: &str,
    memref_ty: &str,
    target_shape: &[u64],
    target_dtype: ScalarDType,
) -> Result<String, TpuLowerError> {
    let idxs = repeated_tokens("%c0", view.rank());
    let ivty = format_mlir_vector(&view.shape, view.dtype);
    let mut val = next_ssa("v_ld");
    let _ = writeln!(out, "{indent}{val} = vector.load {ssa}[{idxs}] : {memref_ty}, {ivty}");
    let cur_vty = if view.shape.as_slice() != target_shape {
        let shaped_vty = format_mlir_vector(target_shape, view.dtype);
        let cast = next_ssa("v_sc");
        let _ = writeln!(out, "{indent}{cast} = vector.shape_cast {val} : {ivty} to {shaped_vty}");
        val = cast;
        shaped_vty
    } else {
        ivty
    };
    if view.dtype != target_dtype {
        let dst_vty = format_mlir_vector(target_shape, target_dtype);
        let cvt_op = scalar_cast_op(view.dtype, target_dtype)?;
        let cast = next_ssa("v_cvt");
        let _ = writeln!(out, "{indent}{cast} = {cvt_op} {val} : {cur_vty} to {dst_vty}");
        val = cast;
    }
    Ok(val)
}

/// Verifies `schedule` against `target`'s pinned TPU specs and shared `ScheduleAccessPlan`,
/// derives VMEM tile layouts & Mosaic `BlockSpec`, emits OpenXLA Mosaic TPU MLIR with per-slot
/// semaphores and consumer-bound ring slices, audits SSA/DMA pairs, and binds `mlir_blake3`.
pub fn lower_verified_tpu_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<TpuLoweredArtifact, TpuLowerError> {
    let verified = verify_tpu_schedule(schedule, target)?;
    let (caps, report, access_plan, active) = (
        verified.caps,
        verified.report,
        verified.access_plan,
        verified.active,
    );
    let schedule = active.as_ref();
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

    let mut ring_view_id: BTreeMap<u32, BufferId> = BTreeMap::new();
    for cp in access_plan.ring_copies.values() {
        if let Some(&prev) = ring_view_id.get(&cp.ring)
            && prev != cp.dst
        {
            return Err(TpuLowerError::Lower(format!(
                "ring {} targets multiple VMEM views ({prev} and {}); bind one view per ring",
                cp.ring, cp.dst
            )));
        }
        ring_view_id.insert(cp.ring, cp.dst);
    }

    let mut barrier_slots: BTreeMap<u32, u32> = BTreeMap::new();
    let mut barrier_arrivals: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dma_barriers: BTreeSet<u32> = BTreeSet::new();
    for bar in &schedule.barriers {
        barrier_slots.insert(bar.id, 1);
        barrier_arrivals.insert(bar.id, bar.expected_arrivals.max(1));
        if bar.track_tx_bytes {
            dma_barriers.insert(bar.id);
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
        dma_barriers.insert(ring.full_barrier);
        for bid in [ring.full_barrier, ring.empty_barrier] {
            let e = barrier_slots.entry(bid).or_insert(1);
            *e = (*e).max(ring.stages);
        }
    }

    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "// target: {target}");
    let _ = writeln!(out, "builtin.module {{");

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

    let mut sem_count = 0usize;
    let mut sem_slot_ssa: BTreeMap<(u32, u32), (String, &'static str)> = BTreeMap::new();
    for bar in &schedule.barriers {
        let slots = barrier_slots.get(&bar.id).copied().unwrap_or(1);
        let sem_ty = if dma_barriers.contains(&bar.id) {
            DMA_SEM_TY
        } else {
            SYNC_SEM_TY
        };
        for s in 0..slots {
            let ssa = format!("%sem_{}_s{s}", bar.id);
            fn_params.push(format!("{ssa}: {sem_ty}"));
            sem_slot_ssa.insert((bar.id, s), (ssa, sem_ty));
            scratch_operands += 1;
            sem_count += 1;
        }
    }

    let sem_attrs: Vec<String> = block_spec
        .dimension_semantics
        .iter()
        .map(|s| format!("#tpu.dimension_semantics<{s}>"))
        .collect();
    let bounds_attrs: Vec<String> = block_spec.grid.iter().map(u32::to_string).collect();

    let _ = writeln!(
        out,
        "  func.func @{}({}) attributes {{dimension_semantics = [{}], iteration_bounds = array<i64: {}>, scalar_prefetch = 0 : i64, scratch_operands = {scratch_operands} : i64}} {{",
        schedule.name,
        fn_params.join(", "),
        sem_attrs.join(", "),
        bounds_attrs.join(", "),
    );
    let _ = writeln!(out, "    %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "    %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "    %c0_i32 = arith.constant 0 : i32");

    let mut ssa_counter = 0usize;
    let mut next_ssa = |prefix: &str| -> String {
        let id = ssa_counter;
        ssa_counter += 1;
        format!("%{prefix}_{id}")
    };

    let mut loop_depth = 0usize;
    let mut pending_dmas: BTreeMap<(u32, u32), Vec<PendingDma>> = BTreeMap::new();
    let mut ring_slot_slices: BTreeMap<(u32, u32), BTreeMap<BufferId, (String, String)>> =
        BTreeMap::new();
    let mut consumer_ring_slice: BTreeMap<BufferId, (u32, u32, String, String)> = BTreeMap::new();

    for (op_idx, op) in schedule.ops.iter().enumerate() {
        let indent = "    ".to_string() + &"  ".repeat(loop_depth);
        match op {
            ScheduleOp::BarrierInit { barrier, .. } => {
                let _ = writeln!(
                    out,
                    "{indent}// semaphore(s) for barrier {barrier} supplied via scratch_operands"
                );
            }
            ScheduleOp::BarrierArrive { barrier, slot, .. } => {
                if dma_barriers.contains(barrier) {
                    continue;
                }
                let (sem, sem_ty) = &sem_slot_ssa[&(*barrier, *slot)];
                let val = next_ssa("sig");
                let _ = writeln!(out, "{indent}{val} = arith.constant 1 : i32");
                let _ = writeln!(out, "{indent}tpu.sem_signal {sem}, {val} : {sem_ty}");
            }
            ScheduleOp::BarrierWait { barrier, slot, .. } => {
                let (sem, sem_ty) = &sem_slot_ssa[&(*barrier, *slot)];
                if let Some(dmas) = pending_dmas.remove(&(*barrier, *slot)) {
                    for dma in dmas {
                        let _ = writeln!(
                            out,
                            "{indent}tpu.wait_dma source({} : {}) target({} : {}) target_semaphore({sem} : {sem_ty}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>",
                            dma.src_ssa, dma.src_ty, dma.dst_ssa, dma.dst_ty
                        );
                    }
                } else {
                    if dma_barriers.contains(barrier) {
                        return Err(TpuLowerError::Lower(format!(
                            "BarrierWait on DMA barrier {barrier} slot {slot} has no pending DMA transfer"
                        )));
                    }
                    let expected = barrier_arrivals.get(barrier).copied().unwrap_or(1);
                    let val = next_ssa("wait_v");
                    let _ = writeln!(out, "{indent}{val} = arith.constant {expected} : i32");
                    let _ = writeln!(out, "{indent}tpu.sem_wait {sem}, {val} : {sem_ty}");
                }
            }
            ScheduleOp::RingAcquire {
                ring,
                slot,
                for_producer,
                ..
            } => {
                if *for_producer {
                    ring_slot_slices.insert((*ring, *slot), BTreeMap::new());
                } else if let Some(bound) = ring_slot_slices.get(&(*ring, *slot)) {
                    for (&vid, (ssa, ty)) in bound {
                        consumer_ring_slice.insert(vid, (*ring, *slot, ssa.clone(), ty.clone()));
                    }
                }
            }
            ScheduleOp::RingRelease {
                ring,
                slot,
                for_producer,
                ..
            } => {
                if !*for_producer {
                    consumer_ring_slice.retain(|_, &mut (r, s, _, _)| !(r == *ring && s == *slot));
                }
            }
            ScheduleOp::AsyncCopy { src, dst, ring, slot, bytes, .. } => {
                let sv = view_by_id[src];
                let dv = view_by_id[dst];
                if *bytes != sv.bytes() || *bytes != dv.bytes() {
                    return Err(TpuLowerError::Lower(format!(
                        "Mosaic TPU DMA requires exact full-memref bytes={bytes} matching src({})={} B and dst({})={} B",
                        sv.id,
                        sv.bytes(),
                        dv.id,
                        dv.bytes()
                    )));
                }
                if sv.shape != dv.shape || sv.dtype != dv.dtype {
                    return Err(TpuLowerError::Lower(format!(
                        "Mosaic TPU DMA requires identical src/dst shape and dtype: src={:?}/{:?}, dst={:?}/{:?}",
                        sv.shape, sv.dtype, dv.shape, dv.dtype
                    )));
                }
                let (src_ssa, src_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                if let Some(rid) = ring {
                    let cp = access_plan.ring_copies.get(&op_idx).ok_or_else(|| {
                        TpuLowerError::Lower(format!("missing validated RingCopyPlan for op {op_idx}"))
                    })?;
                    if cp.src_byte_offset != 0 || cp.dst_slot_byte_offset != 0 {
                        return Err(TpuLowerError::Lower(format!(
                            "Mosaic TPU ring copy op {op_idx} requires full-slot non-subdivided transfer"
                        )));
                    }
                    let (ring_ssa, ring_ty, fb, _) = &ring_info[rid];
                    let slice_1_ty = format_tpu_memref(dv, Some(1)).map_err(TpuLowerError::Lower)?;
                    let dst_ty = format_tpu_memref(dv, None).map_err(TpuLowerError::Lower)?;
                    let c_slot = next_ssa("slot");
                    let raw_slice = next_ssa("rraw");
                    let slice = next_ssa("rslice");
                    let tail_zeros = repeated_tokens("%c0_i32", dv.rank());
                    let _ = writeln!(out, "{indent}{c_slot} = arith.constant {slot} : i32");
                    let _ = writeln!(
                        out,
                        "{indent}{raw_slice} = tpu.memref_slice {ring_ssa}[{c_slot}, {tail_zeros}] : {ring_ty} -> {slice_1_ty}"
                    );
                    let _ = writeln!(
                        out,
                        "{indent}{slice} = tpu.memref_squeeze {raw_slice} : {slice_1_ty} -> {dst_ty}"
                    );
                    let (sem, sem_ty) = &sem_slot_ssa[&(*fb, *slot)];
                    let _ = writeln!(
                        out,
                        "{indent}tpu.enqueue_dma source({src_ssa} : {src_ty}) target({slice} : {dst_ty}) target_semaphore({sem} : {sem_ty}) <{{priority = 0 : i32, strict_ordering = false}}>"
                    );
                    pending_dmas.entry((*fb, *slot)).or_default().push(PendingDma {
                        dst_view: *dst,
                        src_ssa,
                        src_ty,
                        dst_ssa: slice.clone(),
                        dst_ty: dst_ty.clone(),
                    });
                    ring_slot_slices
                        .entry((*rid, *slot))
                        .or_default()
                        .insert(*dst, (slice, dst_ty));
                } else {
                    let (dst_ssa, dst_ty) = view_ssa[dst].clone();
                    consumer_ring_slice.remove(dst);
                    let local_sem = next_ssa("dma_sem");
                    let _ = writeln!(out, "{indent}{local_sem} = tpu.sem_alloc : {DMA_SEM_TY}");
                    let _ = writeln!(
                        out,
                        "{indent}tpu.enqueue_dma source({src_ssa} : {src_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({local_sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
                    );
                    let _ = writeln!(
                        out,
                        "{indent}tpu.wait_dma source({src_ssa} : {src_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({local_sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
                    );
                }
            }
            ScheduleOp::GenericStore { dst, .. } => {
                let dst_v = view_by_id[dst];
                require_row_major_layout(dst_v, "GenericStore")?;
                let (dst_ssa, dst_ty) = &view_ssa[dst];
                consumer_ring_slice.remove(dst);
                let vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                let z = next_ssa("zero");
                let zero_lit = if is_float_dtype(dst_v.dtype) { "0.0" } else { "0" };
                let idxs = repeated_tokens("%c0", dst_v.rank());
                let _ = writeln!(out, "{indent}{z} = arith.constant dense<{zero_lit}> : {vty}");
                let _ = writeln!(
                    out,
                    "{indent}vector.store {z}, {dst_ssa}[{idxs}] : {dst_ty}, {vty}"
                );
            }
            ScheduleOp::RematBarrier { buffer, .. } => {
                // Guarantee every pending DMA targeting `buffer` (or any staged view) has been
                // awaited before the remat/gradient barrier boundary.
                if pending_dmas
                    .values()
                    .any(|list| list.iter().any(|d| d.dst_view == *buffer))
                {
                    return Err(TpuLowerError::Lower(format!(
                        "RematBarrier on view {buffer} while a ring DMA into {buffer} is still pending; BarrierWait must precede RematBarrier"
                    )));
                }
                let _ = writeln!(
                    out,
                    "{indent}\"tpu.trace_start\"() <{{level = 0 : i32, message = \"remat_barrier\"}}> : () -> ()"
                );
                let _ = writeln!(out, "{indent}\"tpu.trace_stop\"() : () -> ()");
            }
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, .. } => {
                let lhs_v = view_by_id[lhs];
                let rhs_v = view_by_id[rhs];
                let acc_v = view_by_id[acc];
                require_row_major_layout(lhs_v, "Product lhs")?;
                require_row_major_layout(rhs_v, "Product rhs")?;
                require_row_major_layout(acc_v, "Product acc")?;
                let (lhs_ssa, lhs_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *lhs);
                let (rhs_ssa, rhs_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *rhs);
                let (acc_ssa, acc_ty) = &view_ssa[acc];
                consumer_ring_slice.remove(acc);
                let lhs_vty = format_mlir_vector(&[u64::from(*m), u64::from(*k)], lhs_v.dtype);
                let rhs_vty = format_mlir_vector(&[u64::from(*k), u64::from(*n)], rhs_v.dtype);
                let acc_vty = format_mlir_vector(&[u64::from(*m), u64::from(*n)], acc_v.dtype);
                let zero_lit = if is_float_dtype(acc_v.dtype) { "0.0" } else { "0" };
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
                let _ = writeln!(out, "{indent}{vc} = arith.constant dense<{zero_lit}> : {acc_vty}");
                let _ = writeln!(
                    out,
                    "{indent}{vo} = tpu.matmul {vl}, {vr}, {vc} <{{dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false}}> : {lhs_vty}, {rhs_vty}, {acc_vty} -> {acc_vty}"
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
                require_row_major_layout(src_v, "Reduce src")?;
                require_row_major_layout(dst_v, "Reduce dst")?;
                let (zero_lit, _) = numeric_zero_and_add(src_v.dtype, "Reduce")?;
                let (src_ssa, src_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                let (dst_ssa, dst_ty) = &view_ssa[dst];
                consumer_ring_slice.remove(dst);
                let ax = *axis as usize;
                let mut reduced_shape = src_v.shape.clone();
                reduced_shape.remove(ax);
                if reduced_shape.is_empty() {
                    return Err(TpuLowerError::Lower("Reduce to rank-0 scalar vector unsupported on TPU".into()));
                }
                let src_vty = format_mlir_vector(&src_v.shape, src_v.dtype);
                let red_vty = format_mlir_vector(&reduced_shape, src_v.dtype);
                let vs = next_ssa("r_in");
                let vz = next_ssa("r_acc");
                let mut vo = next_ssa("r_out");
                let s_idxs = repeated_tokens("%c0", src_v.rank());
                let d_idxs = repeated_tokens("%c0", dst_v.rank());
                let _ = writeln!(
                    out,
                    "{indent}{vs} = vector.load {src_ssa}[{s_idxs}] : {src_ty}, {src_vty}"
                );
                let _ = writeln!(out, "{indent}{vz} = arith.constant dense<{zero_lit}> : {red_vty}");
                let _ = writeln!(
                    out,
                    "{indent}{vo} = vector.multi_reduction <add>, {vs}, {vz} [{axis}] : {src_vty} to {red_vty}"
                );
                let mut cur_vty = red_vty;
                if reduced_shape != dst_v.shape {
                    let shaped_vty = format_mlir_vector(&dst_v.shape, src_v.dtype);
                    let sc = next_ssa("r_sc");
                    let _ = writeln!(out, "{indent}{sc} = vector.shape_cast {vo} : {cur_vty} to {shaped_vty}");
                    vo = sc;
                    cur_vty = shaped_vty;
                }
                let dst_vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                if src_v.dtype != dst_v.dtype {
                    let cvt = scalar_cast_op(src_v.dtype, dst_v.dtype)?;
                    let c = next_ssa("r_cvt");
                    let _ = writeln!(out, "{indent}{c} = {cvt} {vo} : {cur_vty} to {dst_vty}");
                    vo = c;
                }
                let _ = writeln!(
                    out,
                    "{indent}vector.store {vo}, {dst_ssa}[{d_idxs}] : {dst_ty}, {dst_vty}"
                );
            }
            ScheduleOp::ScanStep { state, input, output, .. } => {
                let st_v = view_by_id[state];
                let in_v = view_by_id[input];
                let out_v = view_by_id[output];
                require_row_major_layout(st_v, "ScanStep state")?;
                require_row_major_layout(in_v, "ScanStep input")?;
                require_row_major_layout(out_v, "ScanStep output")?;
                let (_, add_op) = numeric_zero_and_add(st_v.dtype, "ScanStep")?;
                let (st_ssa, st_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *state);
                let (in_ssa, in_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *input);
                let (out_ssa, out_ty) = &view_ssa[output];
                consumer_ring_slice.remove(output);
                let st_vty = format_mlir_vector(&st_v.shape, st_v.dtype);
                let vs = emit_load_shaped_and_cast(
                    &mut out, &indent, &mut next_ssa, st_v, &st_ssa, &st_ty, &st_v.shape, st_v.dtype,
                )?;
                let vi = emit_load_shaped_and_cast(
                    &mut out, &indent, &mut next_ssa, in_v, &in_ssa, &in_ty, &st_v.shape, st_v.dtype,
                )?;
                let vn = next_ssa("st_next");
                let st_idxs = repeated_tokens("%c0", st_v.rank());
                let _ = writeln!(out, "{indent}{vn} = {add_op} {vs}, {vi} : {st_vty}");
                let _ = writeln!(
                    out,
                    "{indent}vector.store {vn}, {st_ssa}[{st_idxs}] : {st_ty}, {st_vty}"
                );
                let mut out_val = vn;
                let mut cur_vty = st_vty;
                if st_v.shape != out_v.shape {
                    let shaped = format_mlir_vector(&out_v.shape, st_v.dtype);
                    let sc = next_ssa("st_sc");
                    let _ = writeln!(out, "{indent}{sc} = vector.shape_cast {out_val} : {cur_vty} to {shaped}");
                    out_val = sc;
                    cur_vty = shaped;
                }
                let out_vty = format_mlir_vector(&out_v.shape, out_v.dtype);
                if st_v.dtype != out_v.dtype {
                    let cvt = scalar_cast_op(st_v.dtype, out_v.dtype)?;
                    let c = next_ssa("st_cvt");
                    let _ = writeln!(out, "{indent}{c} = {cvt} {out_val} : {cur_vty} to {out_vty}");
                    out_val = c;
                }
                let out_idxs = repeated_tokens("%c0", out_v.rank());
                let _ = writeln!(
                    out,
                    "{indent}vector.store {out_val}, {out_ssa}[{out_idxs}] : {out_ty}, {out_vty}"
                );
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                let out_v = view_by_id[output];
                require_row_major_layout(out_v, "Elementwise output")?;
                let (zero_lit, add_op) = numeric_zero_and_add(out_v.dtype, "Elementwise")?;
                let (out_ssa, out_ty) = &view_ssa[output];
                let vty = format_mlir_vector(&out_v.shape, out_v.dtype);
                let out_idxs = repeated_tokens("%c0", out_v.rank());
                let mut acc_ssa = next_ssa("ew_z");
                let _ = writeln!(out, "{indent}{acc_ssa} = arith.constant dense<{zero_lit}> : {vty}");
                for inp in inputs {
                    let iv = view_by_id[inp];
                    require_row_major_layout(iv, "Elementwise input")?;
                    let (in_ssa, in_ty) = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *inp);
                    let casted = emit_load_shaped_and_cast(
                        &mut out, &indent, &mut next_ssa, iv, &in_ssa, &in_ty, &out_v.shape, out_v.dtype,
                    )?;
                    let sum = next_ssa("ew_add");
                    let _ = writeln!(out, "{indent}{sum} = {add_op} {acc_ssa}, {casted} : {vty}");
                    acc_ssa = sum;
                }
                consumer_ring_slice.remove(output);
                let _ = writeln!(
                    out,
                    "{indent}vector.store {acc_ssa}, {out_ssa}[{out_idxs}] : {out_ty}, {vty}"
                );
            }
            ScheduleOp::LoopStart {
                trip_count_hint, ..
            } => {
                let bound = next_ssa("ub");
                let iv = next_ssa("iv");
                let _ = writeln!(out, "{indent}{bound} = arith.constant {trip_count_hint} : index");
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

    fn tpu_2slot_gemm_schedule(dtype: ScalarDType) -> KernelSchedule {
        KernelSchedule {
            name: "tpu_vmem_2slot_gemm".into(),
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
                TensorView::row_major(1, dtype, vec![128, 128], &["m", "k"], MemorySpace::Gmem, false),
                TensorView::row_major(2, dtype, vec![128, 128], &["k", "n"], MemorySpace::Gmem, false),
                TensorView::row_major(3, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(4, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Gmem, true),
                TensorView::row_major(5, dtype, vec![128, 128], &["m", "k"], MemorySpace::Vmem, false),
                TensorView::row_major(6, dtype, vec![128, 128], &["k", "n"], MemorySpace::Vmem, false),
                TensorView::row_major(7, ScalarDType::F32, vec![128, 128], &["m", "n"], MemorySpace::Vmem, false),
            ],
            barriers: vec![
                BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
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
                ScheduleOp::AsyncCopy { src: 2, dst: 6, ring: None, slot: 0, bytes: 32_768, role: 0, multicast_mask: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 32_768, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: Some(0), slot: 0, bytes: 32_768, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 32_768, masked_drain: false },
                ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(0), slot: 1, bytes: 32_768, role: 0, multicast_mask: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 5, rhs: 6, acc: 7, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 0 },
                ScheduleOp::AsyncCopy { src: 7, dst: 3, ring: None, slot: 0, bytes: 65_536, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierWait { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, phase: 0 },
                ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 0 },
                ScheduleOp::Product { lhs: 5, rhs: 6, acc: 7, m: 128, n: 128, k: 128, cta_group: 1, role: 0 },
                ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 0 },
                ScheduleOp::AsyncCopy { src: 7, dst: 4, ring: None, slot: 0, bytes: 65_536, role: 0, multicast_mask: 0 },
            ],
            requires_gradient_barrier: false,
        }
    }

    #[test]
    fn lowers_verified_tpu_schedules_across_v5e_v6e_tpu7x_and_enforces_hw_legality() {
        let bf16_sched = tpu_2slot_gemm_schedule(ScalarDType::Bf16);
        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let art = MosaicTpuLowerer
                .lower(&bf16_sched, &target)
                .unwrap_or_else(|e| panic!("lower {target} failed: {e}"));
            assert_eq!(art.dma_semaphores, 4);
            assert_eq!(art.mlir_blake3, compute_mlir_blake3(&art.mlir_text));
            let want_mxu = if matches!(target, TargetSm::TpuV6e | TargetSm::Tpu7x) {
                (256, 256)
            } else {
                (128, 128)
            };
            assert_eq!(art.block_spec.mxu_tile, want_mxu);
        }

        // Unstaged VMEM RHS read, partial-bytes ring DMA, RematBarrier before DMA wait,
        // multi-program grid, non-canonical layout, unsupported dtype/space, and VMEM overflow
        // are all refused loudly.
        let mut unstaged_rhs = bf16_sched.clone();
        unstaged_rhs.ops.remove(2);
        assert!(matches!(
            MosaicTpuLowerer.lower(&unstaged_rhs, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::OpContract(_)))
        ));

        let mut partial_ring = bf16_sched.clone();
        partial_ring.barriers[0].expected_arrivals = 2;
        for idx in [4usize, 8usize] {
            if let ScheduleOp::BarrierArrive { tx_bytes, .. } = &mut partial_ring.ops[idx] {
                *tx_bytes = 16_384;
            }
        }
        for idx in [5usize, 9usize] {
            if let ScheduleOp::AsyncCopy { bytes, .. } = &mut partial_ring.ops[idx] {
                *bytes = 16_384;
            }
        }
        partial_ring.ops.insert(
            10,
            ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: Some(0), slot: 1, bytes: 16_384, role: 0, multicast_mask: 0 },
        );
        partial_ring.ops.insert(
            10,
            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 16_384, masked_drain: false },
        );
        partial_ring.ops.insert(
            6,
            ScheduleOp::AsyncCopy { src: 0, dst: 5, ring: Some(0), slot: 0, bytes: 16_384, role: 0, multicast_mask: 0 },
        );
        partial_ring.ops.insert(
            6,
            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16_384, masked_drain: false },
        );
        assert!(matches!(
            MosaicTpuLowerer.lower(&partial_ring, &TargetSm::TpuV6e),
            Err(TpuLowerError::Lower(_))
        ));

        let mut remat_before_wait = bf16_sched.clone();
        remat_before_wait.requires_gradient_barrier = true;
        remat_before_wait.ops.insert(
            7,
            ScheduleOp::RematBarrier {
                kind: rime_schedule::ir::GradientBarrierKind::GradientsFormed,
                buffer: 5,
                role: 0,
            },
        );
        assert!(matches!(
            MosaicTpuLowerer.lower(&remat_before_wait, &TargetSm::TpuV6e),
            Err(TpuLowerError::Lower(_))
        ));

        let mut bad_grid = bf16_sched.clone();
        bad_grid.grid = [8, 4, 1];
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_grid, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::InvalidTpuGeometry { .. }))
        ));

        let mut bad_layout = bf16_sched.clone();
        bad_layout.views[6].major_to_minor = vec![1, 0];
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_layout, &TargetSm::TpuV6e),
            Err(TpuLowerError::Lower(_))
        ));

        let f16_sched = tpu_2slot_gemm_schedule(ScalarDType::F16);
        MosaicTpuLowerer.lower(&f16_sched, &TargetSm::TpuV6e).expect("v6e supports f16");
        assert!(matches!(
            MosaicTpuLowerer.lower(&f16_sched, &TargetSm::TpuV5e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedDtype { dtype: ScalarDType::F16, .. }))
        ));

        let mut bad_smem = bf16_sched.clone();
        bad_smem.views[5].space = MemorySpace::Smem;
        assert!(matches!(
            MosaicTpuLowerer.lower(&bad_smem, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedMemorySpace { space: MemorySpace::Smem, .. }))
        ));

        let mut huge = bf16_sched.clone();
        huge.views[7].shape = vec![2048, 2048];
        assert!(matches!(
            MosaicTpuLowerer.lower(&huge, &TargetSm::TpuV5e),
            Err(TpuLowerError::Verify(TpuVerifyError::VmemExceedsLimit { .. }))
        ));

        assert!(MosaicTpuLowerer.lower(&bf16_sched, &TargetSm::Sm103a).is_err());
        assert!(audit_mosaic_mlir("builtin.module {\n  func.func @bad() attributes {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], iteration_bounds = array<i64: 1>} {\n    %x = arith.addf %undef, %undef : f32\n    func.return\n  }\n}\n").is_err());
        assert!(audit_mosaic_mlir("builtin.module {\n  func.func @bad(%a: memref<4xf32, #tpu.memory_space<hbm>>, %b: memref<4xf32, #tpu.memory_space<vmem>>, %s: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) attributes {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], iteration_bounds = array<i64: 1>} {\n    tpu.enqueue_dma source(%a : memref<4xf32, #tpu.memory_space<hbm>>) target(%b : memref<4xf32, #tpu.memory_space<vmem>>) target_semaphore(%s : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) <{priority = 0 : i32, strict_ordering = false}>\n    func.return\n  }\n}\n").is_err());
    }
}
