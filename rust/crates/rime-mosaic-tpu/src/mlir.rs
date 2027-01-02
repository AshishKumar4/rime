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
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleAccessPlan, ScheduleLowerer,
    ScheduleOp, TensorView, TpuCapabilities,
};
use rime_schedule::tile_graph::{
    ProbabilityInput, PullbackOutput, ScoreTransform,
    ElementwiseBinOp, GridRemap, ReduceKind, TileIndexSource, TileOpAttachment, TiledProgram,
    TiledProgramReport, TiledScheduleLowerer, ViewTileMap,
};
use rime_schedule::verify::VerifiedReport;

use crate::attention_emit::{
    TpuCoordCtx, TpuScoreInputs, TpuGradientViews, emit_tpu_flash_softmax_finalize,
    emit_tpu_flash_softmax_sink_bwd, emit_tpu_online_softmax, emit_tpu_softmax_bwd,
};
use crate::hook_emit::{HookOpScratch, emit_tpu_hook_op, plan_hook_scratches};
use crate::layout::{
    BlockSpecDesc, ReduceAddScratch, TpuTileLayout, derive_tpu_block_spec_for_program,
    derive_tpu_tile_layout, format_mlir_vector, format_tpu_memref, format_tpu_memref_shape,
    format_tpu_smem_scalar, is_unit_squeeze, plan_tpu_reduce_add_scratches,
};
use crate::moe_emit::{RaggedGemmScratch, emit_tpu_ragged_grouped_gemm, plan_ragged_gemm_scratches};
use crate::recurrence_emit::{
    emit_tpu_chunk_cumsum, emit_tpu_chunk_decay, emit_tpu_gated_rms_norm, emit_tpu_matmul_op,
    emit_tpu_per_key_intra_grad, emit_tpu_per_key_intra_scores, emit_tpu_qk_norm_rope,
    emit_tpu_row_dot_sum, emit_tpu_terminal_grad_accum, emit_tpu_unit_lower_tri_solve,
};
use crate::tpu_verify::{TpuAxisTail, TpuVerifyError, verify_tiled_tpu_program};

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

/// A buffer at the Mosaic custom-call boundary, before the tile windows
/// select a subarray. The view ID relates it to the producer/consumer graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HbmBuffer {
    pub view_id: BufferId,
    pub dtype: ScalarDType,
    pub shape: Vec<u64>,
}

/// Complete certified Mosaic TPU MLIR artifact lowered from one verified [`KernelSchedule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuLoweredArtifact {
    pub inputs: Vec<HbmBuffer>,
    pub outputs: Vec<HbmBuffer>,
    pub input_output_aliases: Vec<(usize, usize)>,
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

impl TiledScheduleLowerer for MosaicTpuLowerer {
    type Target = TargetSm;
    type Artifact = TpuLoweredArtifact;
    type Error = TpuLowerError;

    fn lower_tiled(
        &self,
        program: &TiledProgram,
        target: &Self::Target,
    ) -> Result<Self::Artifact, Self::Error> {
        lower_tiled_tpu_schedule(program, *target)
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
    // Tracks open block kinds so `scf.if` / `} else {` verify per-branch DMA balance.
    enum BlockKind {
        Other,
        IfThen { before: Vec<(String, String, String)> },
        IfElse { then_end: Vec<(String, String, String)> },
    }
    let mut blocks: Vec<BlockKind> = Vec::new();

    for (line_no, raw) in mlir_text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line == "} else {" {
            if scopes.len() <= 1 {
                return Err(format!("unexpected `}} else {{` at line {}", line_no + 1));
            }
            scopes.pop();
            let Some(BlockKind::IfThen { before }) = blocks.pop() else {
                return Err(format!("`}} else {{` without matching `scf.if` at line {}", line_no + 1));
            };
            let then_end = std::mem::replace(&mut pending_dmas, before);
            blocks.push(BlockKind::IfElse { then_end });
            scopes.push(BTreeSet::new());
            continue;
        }
        if line == "}" {
            if scopes.len() <= 1 {
                return Err(format!("unbalanced `}}` at line {}", line_no + 1));
            }
            scopes.pop();
            match blocks.pop() {
                Some(BlockKind::IfThen { before }) if pending_dmas != before => {
                    return Err(format!(
                        "unbalanced DMA state across one-sided scf.if at line {}",
                        line_no + 1
                    ));
                }
                Some(BlockKind::IfElse { then_end }) if pending_dmas != then_end => {
                    return Err(format!(
                        "mismatched pending DMA state between scf.if then/else branches at line {}",
                        line_no + 1
                    ));
                }
                _ => {}
            }
            continue;
        }
        if line.starts_with("builtin.module") {
            if line.ends_with('{') {
                scopes.push(BTreeSet::new());
                blocks.push(BlockKind::Other);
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
                blocks.push(BlockKind::Other);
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
            blocks.push(BlockKind::Other);
            continue;
        }
        if let Some(rest) = line.strip_prefix("scf.if ") {
            if !rest.ends_with('{') {
                return Err(format!("malformed scf.if at line {}", line_no + 1));
            }
            for used in extract_ssa_uses(rest) {
                if !scopes.iter().any(|s| s.contains(&used)) {
                    return Err(format!(
                        "undefined SSA operand `{used}` in scf.if at line {}",
                        line_no + 1
                    ));
                }
            }
            blocks.push(BlockKind::IfThen { before: pending_dmas.clone() });
            scopes.push(BTreeSet::new());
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

pub(crate) fn repeated_tokens(tok: &str, count: usize) -> String {
    std::iter::repeat_n(tok, count).collect::<Vec<_>>().join(", ")
}

pub(crate) fn is_smem_scalar_view(view: &TensorView) -> bool {
    view.space == MemorySpace::Vmem && view.shape == [1]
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
        ScalarDType::I32 | ScalarDType::U32 | ScalarDType::I8 => Ok(("0", "arith.addi")),
        ScalarDType::Bool => Ok(("0", "arith.ori")),
        other => Err(TpuLowerError::Lower(format!(
            "{op_name} does not support non-signless/non-float dtype {other:?} in MLIR arith"
        ))),
    }
}

fn needs_cast(from: ScalarDType, to: ScalarDType) -> bool {
    from != to && !matches!((from, to),
        (ScalarDType::Bool | ScalarDType::I32 | ScalarDType::U32, ScalarDType::I32 | ScalarDType::U32)
    )
}

pub(crate) fn scalar_cast_op(from: ScalarDType, to: ScalarDType) -> Result<&'static str, TpuLowerError> {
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
        (ScalarDType::Bool | ScalarDType::U32, b) if is_float_dtype(b) => Ok("arith.uitofp"),
        (a, ScalarDType::U32) if is_float_dtype(a) => Ok("arith.fptoui"),
        (a, ScalarDType::I32) if is_float_dtype(a) => Ok("arith.fptosi"),
        _ => Err(TpuLowerError::Lower(format!(
            "unsupported MLIR vector cast {from:?} -> {to:?}"
        ))),
    }
}

fn require_row_major_layout(view: &TensorView) -> Result<(), TpuLowerError> {
    if !view.major_to_minor.iter().copied().eq(0..view.rank() as u32) {
        return Err(TpuLowerError::Lower(format!(
            "Mosaic buffer {} non-canonical layout {:?} requires explicit transpose",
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
    next_ssa: &mut dyn FnMut(&str) -> String,
    view: &TensorView,
    ssa: &str,
    memref_ty: &str,
    target_shape: &[u64],
    target_dtype: ScalarDType,
) -> Result<String, TpuLowerError> {
    let ivty = format_mlir_vector(&view.shape, view.dtype);
    let mut val = next_ssa("v_ld");
    if is_smem_scalar_view(view) {
        let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(view.dtype));
        let sc = next_ssa("s_ld");
        let _ = writeln!(out, "{indent}{sc} = memref.load {ssa}[%c0] : {memref_ty}");
        let _ = writeln!(out, "{indent}{val} = vector.broadcast {sc} : {elem} to {ivty}");
    } else {
        let idxs = repeated_tokens("%c0", view.rank());
        let _ = writeln!(out, "{indent}{val} = vector.load {ssa}[{idxs}] : {memref_ty}, {ivty}");
    }
    let cur_vty = if view.shape.as_slice() != target_shape {
        let shaped_vty = format_mlir_vector(target_shape, view.dtype);
        let cast = next_ssa("v_sc");
        let _ = writeln!(out, "{indent}{cast} = vector.shape_cast {val} : {ivty} to {shaped_vty}");
        val = cast;
        shaped_vty
    } else {
        ivty
    };
    if needs_cast(view.dtype, target_dtype) {
        let dst_vty = format_mlir_vector(target_shape, target_dtype);
        let cvt_op = scalar_cast_op(view.dtype, target_dtype)?;
        let cast = next_ssa("v_cvt");
        let _ = writeln!(out, "{indent}{cast} = {cvt_op} {val} : {cur_vty} to {dst_vty}");
        val = cast;
    }
    Ok(val)
}

#[allow(clippy::too_many_arguments)]
fn emit_store_vec_or_smem(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    view: &TensorView,
    ssa: &str,
    memref_ty: &str,
    val: &str,
    vty: &str,
    tag: &str,
) {
    if is_smem_scalar_view(view) {
        let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(view.dtype));
        let sc = next_ssa(tag);
        let _ = writeln!(out, "{indent}{sc} = vector.extract {val}[0] : {elem} from {vty}");
        let _ = writeln!(out, "{indent}memref.store {sc}, {ssa}[%c0] : {memref_ty}");
    } else {
        let idxs = repeated_tokens("%c0", view.rank());
        let _ = writeln!(out, "{indent}vector.store {val}, {ssa}[{idxs}] : {memref_ty}, {vty}");
    }
}

/// Emits `i32` logical grid coordinates `(bx, by, bz)` from raw `i32` loop coordinates `(rx, ry, rz)`,
/// performing 2D swizzle linearization in `i64` so large grids with `gx * gy > u32::MAX` never wrap.
fn emit_tpu_grid_remap(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    grid: [u32; 3],
    remap: GridRemap,
    raw: [String; 3],
) -> [String; 3] {
    let [gx, gy, _] = grid;
    let [rx, ry, rz] = raw;
    let (group_x, longest_first) = match remap {
        GridRemap::Identity => return [rx, ry, rz],
        GridRemap::SwizzleGroup { group_x } => (group_x.max(1), false),
        GridRemap::CausalBandPartition {
            group_x,
            longest_first,
        } => (group_x.max(1), longest_first),
    };
    let (mut lx, ly) = if gx > 1 && gy > 1 && group_x > 1 {
        let rx64 = next_ssa("rx64");
        let ry64 = next_ssa("ry64");
        let c_gx = next_ssa("gx");
        let c_grp = next_ssa("grp");
        let c_pt = next_ssa("pt");
        let prod = next_ssa("rygx");
        let lin = next_ssa("lin");
        let panel = next_ssa("pan");
        let rem = next_ssa("rem");
        let px0 = next_ssa("px0");
        let span = next_ssa("span");
        let pw = next_ssa("pw");
        let ly64 = next_ssa("ly64");
        let rx_in = next_ssa("rxin");
        let lx64 = next_ssa("lx64");
        let ly_v = next_ssa("ly");
        let lx_v = next_ssa("lx");
        let panel_tiles = u64::from(group_x) * u64::from(gy);
        let _ = writeln!(out, "{indent}{rx64} = arith.extui {rx} : i32 to i64");
        let _ = writeln!(out, "{indent}{ry64} = arith.extui {ry} : i32 to i64");
        let _ = writeln!(out, "{indent}{c_gx} = arith.constant {gx} : i64");
        let _ = writeln!(out, "{indent}{c_grp} = arith.constant {group_x} : i64");
        let _ = writeln!(out, "{indent}{c_pt} = arith.constant {panel_tiles} : i64");
        let _ = writeln!(out, "{indent}{prod} = arith.muli {ry64}, {c_gx} : i64");
        let _ = writeln!(out, "{indent}{lin} = arith.addi {prod}, {rx64} : i64");
        let _ = writeln!(out, "{indent}{panel} = arith.divui {lin}, {c_pt} : i64");
        let _ = writeln!(out, "{indent}{rem} = arith.remui {lin}, {c_pt} : i64");
        let _ = writeln!(out, "{indent}{px0} = arith.muli {panel}, {c_grp} : i64");
        let _ = writeln!(out, "{indent}{span} = arith.subi {c_gx}, {px0} : i64");
        let _ = writeln!(out, "{indent}{pw} = arith.minui {span}, {c_grp} : i64");
        let _ = writeln!(out, "{indent}{ly64} = arith.divui {rem}, {pw} : i64");
        let _ = writeln!(out, "{indent}{rx_in} = arith.remui {rem}, {pw} : i64");
        let _ = writeln!(out, "{indent}{lx64} = arith.addi {px0}, {rx_in} : i64");
        let _ = writeln!(out, "{indent}{ly_v} = arith.trunci {ly64} : i64 to i32");
        let _ = writeln!(out, "{indent}{lx_v} = arith.trunci {lx64} : i64 to i32");
        (lx_v, ly_v)
    } else {
        (rx, ry)
    };
    if longest_first && gx > 1 {
        let c_last = next_ssa("glast");
        let rev = next_ssa("lxr");
        let _ = writeln!(out, "{indent}{c_last} = arith.constant {} : i32", gx - 1);
        let _ = writeln!(out, "{indent}{rev} = arith.subi {c_last}, {lx} : i32");
        lx = rev;
    }
    [lx, ly, rz]
}

/// Computes the dynamic `i32` tile origin along one axis of a mapped HBM view, supporting
/// `Grid`, `GridDiv`, `Loop`, and `LoopReverse`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_axis_offset(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    view_id: BufferId,
    tm: &ViewTileMap,
    axis: usize,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<String, TpuLowerError> {
    let mut cur = "%c0_i32".to_string();
    let mut step_gcd: u64 = 0;
    for m in tm.mappings.iter().filter(|m| m.axis == axis) {
        let step = i32::try_from(m.step).map_err(|_| {
            TpuLowerError::Lower(format!("view {view_id} tile step {} exceeds i32", m.step))
        })?;
        step_gcd = if step_gcd == 0 {
            m.step
        } else {
            let (mut a, mut b) = (step_gcd, m.step);
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a
        };
        let idx_i32 = match m.source {
            TileIndexSource::Grid(ga) | TileIndexSource::GridDiv { axis: ga, div: 1 } => {
                grid_coords[ga.index()].clone()
            }
            TileIndexSource::GridDiv { axis: ga, div } => {
                let d_i32 = i32::try_from(div).map_err(|_| {
                    TpuLowerError::Lower(format!("view {view_id} GridDiv divisor {div} exceeds i32"))
                })?;
                let c_div = next_ssa("gdiv_c");
                let q = next_ssa("gdiv");
                let _ = writeln!(out, "{indent}{c_div} = arith.constant {d_i32} : i32");
                let _ = writeln!(out, "{indent}{q} = arith.divui {}, {c_div} : i32", grid_coords[ga.index()]);
                q
            }
            TileIndexSource::GridMod { axis: ga, modulus } => {
                let m_i32 = i32::try_from(modulus).map_err(|_| {
                    TpuLowerError::Lower(format!("view {view_id} GridMod modulus {modulus} exceeds i32"))
                })?;
                let c_mod = next_ssa("gmod_c");
                let r = next_ssa("gmod");
                let _ = writeln!(out, "{indent}{c_mod} = arith.constant {m_i32} : i32");
                let _ = writeln!(out, "{indent}{r} = arith.remui {}, {c_mod} : i32", grid_coords[ga.index()]);
                r
            }
            TileIndexSource::Const => {
                let c_one = next_ssa("const_idx");
                let _ = writeln!(out, "{indent}{c_one} = arith.constant 1 : i32");
                c_one
            }
            TileIndexSource::Loop(depth) => {
                let (iv, _) = loop_ivs.get(depth as usize).ok_or_else(|| {
                    TpuLowerError::Lower(format!(
                        "view {view_id} references missing loop depth {depth}"
                    ))
                })?;
                let cast = next_ssa("lidx");
                let _ = writeln!(out, "{indent}{cast} = arith.index_cast {iv} : index to i32");
                cast
            }
            TileIndexSource::LoopReverse(depth) => {
                let (iv, trips) = loop_ivs.get(depth as usize).ok_or_else(|| {
                    TpuLowerError::Lower(format!(
                        "view {view_id} references missing loop depth {depth}"
                    ))
                })?;
                let last = i32::try_from(trips.saturating_sub(1)).map_err(|_| {
                    TpuLowerError::Lower(format!(
                        "view {view_id} LoopReverse trip count {trips} exceeds i32"
                    ))
                })?;
                let cast = next_ssa("lidx");
                let clast = next_ssa("rlast");
                let rev = next_ssa("ridx");
                let _ = writeln!(out, "{indent}{cast} = arith.index_cast {iv} : index to i32");
                let _ = writeln!(out, "{indent}{clast} = arith.constant {last} : i32");
                let _ = writeln!(out, "{indent}{rev} = arith.subi {clast}, {cast} : i32");
                rev
            }
        };
        let term = if step == 1 {
            idx_i32
        } else {
            let c_step = next_ssa("step");
            let prod = next_ssa("term");
            let _ = writeln!(out, "{indent}{c_step} = arith.constant {step} : i32");
            let _ = writeln!(out, "{indent}{prod} = arith.muli {idx_i32}, {c_step} : i32");
            prod
        };
        if cur == "%c0_i32" {
            cur = term;
        } else {
            let sum = next_ssa("off");
            let _ = writeln!(out, "{indent}{sum} = arith.addi {cur}, {term} : i32");
            cur = sum;
        }
    }
    // Emit `tpu.assume_multiple` when dynamic offset is guaranteed aligned to >= 8 (TPU sublane/lane tile).
    let pow2_align = step_gcd.isolate_lowest_one();
    if cur != "%c0_i32" && pow2_align >= 8 {
        let al = next_ssa("oal");
        let _ = writeln!(out, "{indent}{al} = tpu.assume_multiple {cur}, {pow2_align} : i32");
        cur = al;
    }
    Ok(cur)
}

/// Computes all per-axis `i32` offsets for `view`.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_hbm_offsets(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    view: &TensorView,
    tm: Option<&ViewTileMap>,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<Vec<String>, TpuLowerError> {
    let mut offs = Vec::with_capacity(view.rank());
    for a in 0..view.rank() {
        if let Some(tm) = tm {
            offs.push(emit_tpu_axis_offset(out, indent, next_ssa, view.id, tm, a, grid_coords, loop_ivs)?);
        } else {
            offs.push("%c0_i32".into());
        }
    }
    Ok(offs)
}

/// Slices a non-overhanging mapped HBM memref down to `view`'s local tile shape.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_hbm_slice(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    view: &TensorView,
    base_ssa: &str,
    base_ty: &str,
    tm: &ViewTileMap,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(String, String), TpuLowerError> {
    let tile_ty = format_tpu_memref(view, None).map_err(TpuLowerError::Lower)?;
    let axis_offs = emit_tpu_hbm_offsets(out, indent, next_ssa, view, Some(tm), grid_coords, loop_ivs)?;
    let slice = next_ssa("hslice");
    let _ = writeln!(
        out,
        "{indent}{slice} = tpu.memref_slice {base_ssa}[{}] : {base_ty} -> {tile_ty}",
        axis_offs.join(", ")
    );
    Ok((slice, tile_ty))
}

/// Initializes ONLY inactive staging lanes (`coord[a] >= live_shape[a]`) to zero in-place after
/// a bounded tail DMA into `vmem_ssa`, preserving all DMA-loaded active lanes untouched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_zero_inactive_lanes(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    vmem_shape: &[u64],
    dtype: ScalarDType,
    vmem_ssa: &str,
    vmem_ty: &str,
    live_shape: &[u64],
) -> Result<(), TpuLowerError> {
    if vmem_shape == live_shape {
        return Ok(());
    }
    let rank = vmem_shape.len();
    let vty = format_mlir_vector(vmem_shape, dtype);
    let idxs = repeated_tokens("%c0", rank);
    let raw = next_ssa("tl_raw");
    let _ = writeln!(out, "{indent}{raw} = vector.load {vmem_ssa}[{idxs}] : {vmem_ty}, {vty}");

    // Lift rank-1 tail masking to 2D `[1, len]` so every `tpu.iota` / `arith.select` runs on 2D
    // vectors (avoiding 1D `i1` predicates and large 1D constants in `libtpu`).
    let work_shape: Vec<u64> = if rank == 1 { vec![1, vmem_shape[0]] } else { vmem_shape.to_vec() };
    let work_live: Vec<u64> = if rank == 1 { vec![1, live_shape[0]] } else { live_shape.to_vec() };
    let work_vty = format_mlir_vector(&work_shape, dtype);
    let work_raw = if rank == 1 {
        let r2 = next_ssa("tl_r2");
        let _ = writeln!(out, "{indent}{r2} = vector.shape_cast {raw} : {vty} to {work_vty}");
        r2
    } else {
        raw
    };
    let i1_vty = format!(
        "vector<{}xi1>",
        work_shape.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
    );
    let i32_nd_vty = format_mlir_vector(&work_shape, ScalarDType::I32);
    let mut mask_opt: Option<String> = None;
    for (a, (&td, &ld)) in work_shape.iter().zip(&work_live).enumerate() {
        if ld >= td {
            continue;
        }
        let lim = i32::try_from(ld)
            .map_err(|_| TpuLowerError::Lower(format!("tail live dim {ld} exceeds i32")))?;
        let st32 = crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, &work_shape, a, "tl_io");
        let c_lim = next_ssa("tl_lm");
        let ok_nd = next_ssa("tl_ok");
        let _ = writeln!(out, "{indent}{c_lim} = arith.constant dense<{lim}> : {i32_nd_vty}");
        let _ = writeln!(out, "{indent}{ok_nd} = arith.cmpi slt, {st32}, {c_lim} : {i32_nd_vty}");
        mask_opt = Some(match mask_opt {
            None => ok_nd,
            Some(prev) => {
                let both = next_ssa("tl_and");
                let _ = writeln!(out, "{indent}{both} = arith.andi {prev}, {ok_nd} : {i1_vty}");
                both
            }
        });
    }
    if let Some(in_bounds) = mask_opt {
        let zlit = if is_float_dtype(dtype) { "0.0" } else { "0" };
        let zero = next_ssa("tl_z");
        let clean2 = next_ssa("tl_cln");
        let _ = writeln!(out, "{indent}{zero} = arith.constant dense<{zlit}> : {work_vty}");
        let _ = writeln!(out, "{indent}{clean2} = arith.select {in_bounds}, {work_raw}, {zero} : {i1_vty}, {work_vty}");
        let clean = if rank == 1 {
            let c1 = next_ssa("tl_c1");
            let _ = writeln!(out, "{indent}{c1} = vector.shape_cast {clean2} : {work_vty} to {vty}");
            c1
        } else {
            clean2
        };
        let _ = writeln!(out, "{indent}vector.store {clean}, {vmem_ssa}[{idxs}] : {vmem_ty}, {vty}");
    }
    Ok(())
}

/// Computes the exact squeezed VMEM slice dims corresponding to `hbm_slice_dims`, matching
/// trailing non-unit dims first so `Sq = 1` decode `[1, 1, 1, D] -> [1, D]` is unambiguous.
fn squeezed_vmem_dims(hbm_tile_shape: &[u64], vmem_shape: &[u64], hbm_slice_dims: &[u64]) -> Vec<u64> {
    let hr = hbm_tile_shape.len();
    let vr = vmem_shape.len();
    if hr == vr {
        return hbm_slice_dims.to_vec();
    }
    if hr > vr
        && hbm_tile_shape[hr - vr..] == *vmem_shape
        && hbm_tile_shape[..hr - vr].iter().all(|&d| d == 1)
    {
        return hbm_slice_dims[hr - vr..].to_vec();
    }
    let mut out = Vec::with_capacity(vr);
    let mut vi = 0usize;
    for (hi, &hd) in hbm_tile_shape.iter().enumerate() {
        if vi < vr && hd == vmem_shape[vi] {
            out.push(hbm_slice_dims[hi]);
            vi += 1;
        }
    }
    out
}

/// Recursive `scf.if` tail-tree dispatcher for bounded HBM DMA transfers.
/// Substitutes compile-time constant `ta.max_origin` inside the tail branch so `libtpu` statically
/// verifies both 4096-bit word alignment and end-of-buffer boundary tiles across `v5e` and `v6e`.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_tail_tree(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    offs: &mut [String],
    tails: &[TpuAxisTail],
    cur_dims: &mut [u64],
    leaf: &mut impl FnMut(&mut String, &str, &mut dyn FnMut(&str) -> String, &[String], &[u64]) -> Result<(), TpuLowerError>,
) -> Result<(), TpuLowerError> {
    let Some((&ta, rest)) = tails.split_first() else {
        return leaf(out, indent, next_ssa, offs, cur_dims);
    };
    // Only the final origin can be partial. Comparing with that
    // origin also works for an overhanging constant-offset tile.
    let origin = i32::try_from(ta.max_origin)
        .map_err(|_| TpuLowerError::Lower("DMA origin exceeds i32".into()))?;
    let last = next_ssa("toff");
    let _ = writeln!(out, "{indent}{last} = arith.constant {origin} : i32");
    let sub = if ta.always_tail {
        indent.to_owned()
    } else {
        let is_full = next_ssa("tfull");
        let _ = writeln!(out, "{indent}{is_full} = arith.cmpi ult, {}, {last} : i32", offs[ta.axis]);
        let _ = writeln!(out, "{indent}scf.if {is_full} {{");
        let sub = format!("{indent}  ");
        emit_tpu_tail_tree(out, &sub, next_ssa, offs, rest, cur_dims, leaf)?;
        let _ = writeln!(out, "{indent}}} else {{");
        sub
    };
    let prev_d = std::mem::replace(&mut cur_dims[ta.axis], ta.tail_len);
    let prev_o = std::mem::replace(&mut offs[ta.axis], last);
    let result = emit_tpu_tail_tree(out, &sub, next_ssa, offs, rest, cur_dims, leaf);
    cur_dims[ta.axis] = prev_d;
    offs[ta.axis] = prev_o;
    if !ta.always_tail {
        let _ = writeln!(out, "{indent}}}");
    }
    result
}

/// Resolved HBM-side and VMEM/SMEM-side memref slice operands `(h_ssa, h_ty, v_ssa, v_ty,
/// effective_shape, is_smem)` for a single Mosaic TPU DMA transfer.
type TpuDmaSlicePair = (String, String, String, String, Vec<u64>, bool);

/// Shared HBM + VMEM/SMEM tile slice pair emitter for bounded loads, stores, and ReduceAdd RMW.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_slice_hbm_and_vmem(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    hbm_v: &TensorView,
    hbm_base: &(String, String),
    vmem_ssa: &str,
    vmem_ty: &str,
    vmem_shape: &[u64],
    is_smem: bool,
    has_tm: bool,
    offs: &[String],
    slice_dims: &[u64],
) -> Result<TpuDmaSlicePair, TpuLowerError> {
    let h_slice_ty = format_tpu_memref_shape(slice_dims, hbm_v.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let (mut h_ssa, mut h_ty) = if has_tm || slice_dims != hbm_v.shape.as_slice() {
        let sl = nssa("hsl");
        let _ = writeln!(
            out,
            "{ind}{sl} = tpu.memref_slice {}[{}] : {} -> {h_slice_ty}",
            hbm_base.0,
            offs.join(", "),
            hbm_base.1
        );
        (sl, h_slice_ty)
    } else {
        hbm_base.clone()
    };
    let live_vmem = squeezed_vmem_dims(&hbm_v.shape, vmem_shape, slice_dims);
    if live_vmem.len() < slice_dims.len() {
        let sq_ty = format_tpu_memref_shape(&live_vmem, hbm_v.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let sq = nssa("hsq");
        let _ = writeln!(out, "{ind}{sq} = tpu.memref_squeeze {h_ssa} : {h_ty} -> {sq_ty}");
        h_ssa = sq;
        h_ty = sq_ty;
    }
    let is_tail = !is_smem && live_vmem.as_slice() != vmem_shape;
    let (v_ssa, v_ty) = if is_tail {
        let vt_ty = format_tpu_memref_shape(&live_vmem, hbm_v.dtype, MemorySpace::Vmem, None)
            .map_err(TpuLowerError::Lower)?;
        let vs = nssa("vsl");
        let zoffs = repeated_tokens("%c0_i32", vmem_shape.len());
        let _ = writeln!(out, "{ind}{vs} = tpu.memref_slice {vmem_ssa}[{zoffs}] : {vmem_ty} -> {vt_ty}");
        (vs, vt_ty)
    } else {
        (vmem_ssa.to_string(), vmem_ty.to_string())
    };
    Ok((h_ssa, h_ty, v_ssa, v_ty, live_vmem, is_tail))
}

fn emit_tpu_sync_dma(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    src_ssa: &str,
    src_ty: &str,
    dst_ssa: &str,
    dst_ty: &str,
) {
    let sem = nssa("dma_sem");
    let _ = writeln!(out, "{ind}{sem} = tpu.sem_alloc : {DMA_SEM_TY}");
    let _ = writeln!(
        out,
        "{ind}tpu.enqueue_dma source({src_ssa} : {src_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
    );
    let _ = writeln!(
        out,
        "{ind}tpu.wait_dma source({src_ssa} : {src_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
    );
}

/// Emits bounded HBM -> VMEM/SMEM DMA load, initializing ONLY inactive staging lanes on tail tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_bounded_hbm_load(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    hbm_v: &TensorView,
    hbm_base: &(String, String),
    dst_ssa: &str,
    dst_ty: &str,
    dst_shape: &[u64],
    tm: Option<&ViewTileMap>,
    tails: &[TpuAxisTail],
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(), TpuLowerError> {
    let mut offs = emit_tpu_hbm_offsets(out, indent, next_ssa, hbm_v, tm, grid_coords, loop_ivs)?;
    let mut cur_dims = hbm_v.shape.clone();
    let is_smem = dst_shape == [1] && dst_ty.contains("<smem>");
    emit_tpu_tail_tree(out, indent, next_ssa, &mut offs, tails, &mut cur_dims, &mut |out, ind, nssa, cur_offs, slice_dims| {
        let (h_ssa, h_ty, v_ssa, v_ty, live_vmem, is_tail) = emit_tpu_slice_hbm_and_vmem(
            out, ind, nssa, hbm_v, hbm_base, dst_ssa, dst_ty, dst_shape, is_smem, tm.is_some(), cur_offs, slice_dims,
        )?;
        emit_tpu_sync_dma(out, ind, nssa, &h_ssa, &h_ty, &v_ssa, &v_ty);
        if is_tail {
            emit_zero_inactive_lanes(out, ind, nssa, dst_shape, hbm_v.dtype, dst_ssa, dst_ty, &live_vmem)?;
        }
        Ok(())
    })
}

/// Emits bounded VMEM/SMEM -> HBM DMA store (plain `DrainMode::Store`), writing ONLY active
/// elements on tail tiles so out-of-bounds HBM memory is never touched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_bounded_hbm_store(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    hbm_v: &TensorView,
    hbm_base: &(String, String),
    src_ssa: &str,
    src_ty: &str,
    src_shape: &[u64],
    tm: Option<&ViewTileMap>,
    tails: &[TpuAxisTail],
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(), TpuLowerError> {
    let mut offs = emit_tpu_hbm_offsets(out, indent, next_ssa, hbm_v, tm, grid_coords, loop_ivs)?;
    let mut cur_dims = hbm_v.shape.clone();
    let is_smem = src_shape == [1] && src_ty.contains("<smem>");
    emit_tpu_tail_tree(out, indent, next_ssa, &mut offs, tails, &mut cur_dims, &mut |out, ind, nssa, cur_offs, slice_dims| {
        let (h_ssa, h_ty, v_ssa, v_ty, _, _) = emit_tpu_slice_hbm_and_vmem(
            out, ind, nssa, hbm_v, hbm_base, src_ssa, src_ty, src_shape, is_smem, tm.is_some(), cur_offs, slice_dims,
        )?;
        emit_tpu_sync_dma(out, ind, nssa, &v_ssa, &v_ty, &h_ssa, &h_ty);
        Ok(())
    })
}

/// Emits bounded VMEM/SMEM -> HBM `DrainMode::ReduceAdd` read-modify-write accumulation.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_bounded_radd_rmw(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    hbm_v: &TensorView,
    hbm_base: &(String, String),
    src_ssa: &str,
    src_ty: &str,
    radd_ssa: &str,
    radd_ty: &str,
    radd_shape: &[u64],
    tm: Option<&ViewTileMap>,
    tails: &[TpuAxisTail],
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(), TpuLowerError> {
    let mut offs = emit_tpu_hbm_offsets(out, indent, next_ssa, hbm_v, tm, grid_coords, loop_ivs)?;
    let mut cur_dims = hbm_v.shape.clone();
    let is_smem = radd_shape == [1] && radd_ty.contains("<smem>");
    emit_tpu_tail_tree(out, indent, next_ssa, &mut offs, tails, &mut cur_dims, &mut |out, ind, nssa, cur_offs, slice_dims| {
        let (h_ssa, h_ty, r_ssa, r_ty, live_vmem, is_tail) = emit_tpu_slice_hbm_and_vmem(
            out, ind, nssa, hbm_v, hbm_base, radd_ssa, radd_ty, radd_shape, is_smem, tm.is_some(), cur_offs, slice_dims,
        )?;
        emit_tpu_sync_dma(out, ind, nssa, &h_ssa, &h_ty, &r_ssa, &r_ty);
        if is_smem {
            let v_cur = nssa("rcur");
            let v_inc = nssa("rinc");
            let v_sum = nssa("rsum");
            let _ = writeln!(out, "{ind}{v_cur} = memref.load {radd_ssa}[%c0] : {radd_ty}");
            let _ = writeln!(out, "{ind}{v_inc} = memref.load {src_ssa}[%c0] : {src_ty}");
            let _ = writeln!(out, "{ind}{v_sum} = arith.addf {v_cur}, {v_inc} : f32");
            let _ = writeln!(out, "{ind}memref.store {v_sum}, {radd_ssa}[%c0] : {radd_ty}");
        } else {
            if is_tail {
                emit_zero_inactive_lanes(out, ind, nssa, radd_shape, hbm_v.dtype, radd_ssa, radd_ty, &live_vmem)?;
            }
            let vty = format_mlir_vector(radd_shape, hbm_v.dtype);
            let idxs = repeated_tokens("%c0", radd_shape.len());
            let v_cur = nssa("rcur");
            let v_inc = nssa("rinc");
            let v_sum = nssa("rsum");
            let _ = writeln!(out, "{ind}{v_cur} = vector.load {radd_ssa}[{idxs}] : {radd_ty}, {vty}");
            let _ = writeln!(out, "{ind}{v_inc} = vector.load {src_ssa}[{idxs}] : {src_ty}, {vty}");
            let _ = writeln!(out, "{ind}{v_sum} = arith.addf {v_cur}, {v_inc} : {vty}");
            let _ = writeln!(out, "{ind}vector.store {v_sum}, {radd_ssa}[{idxs}] : {radd_ty}, {vty}");
        }
        emit_tpu_sync_dma(out, ind, nssa, &r_ssa, &r_ty, &h_ssa, &h_ty);
        Ok(())
    })
}

/// Recursively zero-initializes a `DrainMode::ReduceAdd` HBM buffer across its exact `gshape`,
/// handling full tiles + ragged tails without ever overrunning HBM bounds.
#[allow(clippy::too_many_arguments)]
fn emit_radd_zero_hbm(
    out: &mut String,
    depth: usize,
    next_ssa: &mut dyn FnMut(&str) -> String,
    axis: usize,
    dv: &TensorView,
    gshape: &[u64],
    base_ssa: &str,
    base_ty: &str,
    radd_ssa: &str,
    radd_ty: &str,
    radd_shape: &[u64],
    slice_offs: &mut [String],
    slice_dims: &mut [u64],
) -> Result<(), TpuLowerError> {
    if axis == dv.rank() {
        let zi = "    ".to_string() + &"  ".repeat(depth);
        let is_smem = radd_shape == [1] && radd_ty.contains("<smem>");
        let (mut h_ssa, mut h_ty) = if gshape != slice_dims {
            let h_ty = format_tpu_memref_shape(slice_dims, dv.dtype, MemorySpace::Gmem, None)
                .map_err(TpuLowerError::Lower)?;
            let sl = next_ssa("zhbm");
            let _ = writeln!(
                out,
                "{zi}{sl} = tpu.memref_slice {base_ssa}[{}] : {base_ty} -> {h_ty}",
                slice_offs.join(", ")
            );
            (sl, h_ty)
        } else {
            (base_ssa.to_string(), base_ty.to_string())
        };
        let live_radd = squeezed_vmem_dims(&dv.shape, radd_shape, slice_dims);
        if live_radd.len() < slice_dims.len() {
            let sq_ty = format_tpu_memref_shape(&live_radd, dv.dtype, MemorySpace::Gmem, None)
                .map_err(TpuLowerError::Lower)?;
            let sq = next_ssa("zhsq");
            let _ = writeln!(out, "{zi}{sq} = tpu.memref_squeeze {h_ssa} : {h_ty} -> {sq_ty}");
            h_ssa = sq;
            h_ty = sq_ty;
        }
        let (r_ssa, r_ty) = if !is_smem && live_radd.as_slice() != radd_shape {
            let rt_ty = format_tpu_memref_shape(&live_radd, dv.dtype, MemorySpace::Vmem, None)
                .map_err(TpuLowerError::Lower)?;
            let rs = next_ssa("zrsl");
            let zoffs = repeated_tokens("%c0_i32", radd_shape.len());
            let _ = writeln!(out, "{zi}{rs} = tpu.memref_slice {radd_ssa}[{zoffs}] : {radd_ty} -> {rt_ty}");
            (rs, rt_ty)
        } else {
            (radd_ssa.to_string(), radd_ty.to_string())
        };
        let z_sem = next_ssa("zsem");
        let _ = writeln!(out, "{zi}{z_sem} = tpu.sem_alloc : {DMA_SEM_TY}");
        let _ = writeln!(
            out,
            "{zi}tpu.enqueue_dma source({r_ssa} : {r_ty}) target({h_ssa} : {h_ty}) target_semaphore({z_sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
        );
        let _ = writeln!(
            out,
            "{zi}tpu.wait_dma source({r_ssa} : {r_ty}) target({h_ssa} : {h_ty}) target_semaphore({z_sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
        );
        return Ok(());
    }
    let gd = gshape[axis];
    let td = dv.shape[axis];
    let full_count = gd / td;
    let rem = gd % td;
    let zi = "    ".to_string() + &"  ".repeat(depth);
    if full_count > 0 {
        slice_dims[axis] = td;
        if full_count == 1 {
            slice_offs[axis] = "%c0_i32".into();
            emit_radd_zero_hbm(
                out, depth, next_ssa, axis + 1, dv, gshape, base_ssa, base_ty, radd_ssa, radd_ty, radd_shape,
                slice_offs, slice_dims,
            )?;
        } else {
            let full_end = full_count * td;
            let ub = next_ssa("zub");
            let st = next_ssa("zst");
            let iv = next_ssa("ziv");
            let iv32 = next_ssa("zi32");
            let _ = writeln!(out, "{zi}{ub} = arith.constant {full_end} : index");
            let _ = writeln!(out, "{zi}{st} = arith.constant {td} : index");
            let _ = writeln!(out, "{zi}scf.for {iv} = %c0 to {ub} step {st} {{");
            let bi = "    ".to_string() + &"  ".repeat(depth + 1);
            let _ = writeln!(out, "{bi}{iv32} = arith.index_cast {iv} : index to i32");
            let pow2_align = td.isolate_lowest_one();
            slice_offs[axis] = if pow2_align >= 8 {
                let al = next_ssa("zal");
                let _ = writeln!(out, "{bi}{al} = tpu.assume_multiple {iv32}, {pow2_align} : i32");
                al
            } else {
                iv32
            };
            emit_radd_zero_hbm(
                out, depth + 1, next_ssa, axis + 1, dv, gshape, base_ssa, base_ty, radd_ssa, radd_ty, radd_shape,
                slice_offs, slice_dims,
            )?;
            let _ = writeln!(out, "{zi}}}");
        }
    }
    if rem > 0 {
        slice_dims[axis] = rem;
        if full_count == 0 {
            slice_offs[axis] = "%c0_i32".into();
        } else {
            let off_i32 = i32::try_from(full_count * td)
                .map_err(|_| TpuLowerError::Lower("radd tail offset exceeds i32".into()))?;
            let c_off = next_ssa("zto");
            let _ = writeln!(out, "{zi}{c_off} = arith.constant {off_i32} : i32");
            slice_offs[axis] = c_off;
        }
        emit_radd_zero_hbm(
            out, depth, next_ssa, axis + 1, dv, gshape, base_ssa, base_ty, radd_ssa, radd_ty, radd_shape,
            slice_offs, slice_dims,
        )?;
    }
    Ok(())
}

/// Loads a 1D `I32` staged view (`<smem>` scalar `[1]` or `<vmem>` `[len]`/`[1]`) as `vector<{len}xi32>`.
pub(crate) fn emit_tpu_load_i32_vec(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    v: &TensorView,
    loc: &(String, String),
    len: u64,
    tag: &str,
) -> String {
    let dst_vty = format!("vector<{len}xi32>");
    if is_smem_scalar_view(v) {
        let s = next_ssa(&format!("{tag}_s"));
        let b = next_ssa(tag);
        let _ = writeln!(out, "{indent}{s} = memref.load {}[%c0] : {}", loc.0, loc.1);
        let _ = writeln!(out, "{indent}{b} = vector.broadcast {s} : i32 to {dst_vty}");
        b
    } else if v.shape == [1] && len > 1 {
        let s = next_ssa(&format!("{tag}_l"));
        let b = next_ssa(tag);
        let _ = writeln!(out, "{indent}{s} = vector.load {}[%c0] : {}, vector<1xi32>", loc.0, loc.1);
        let _ = writeln!(out, "{indent}{b} = vector.broadcast {s} : vector<1xi32> to {dst_vty}");
        b
    } else {
        let r = next_ssa(tag);
        let _ = writeln!(out, "{indent}{r} = vector.load {}[%c0] : {}, {dst_vty}", loc.0, loc.1);
        r
    }
}

/// Loads a VMEM (or `<smem>` `[1]` scalar) memref as an F32 MLIR vector (casting from BF16/F16/etc. when needed).
pub(crate) fn emit_tpu_load_f32_vec(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    v: &TensorView,
    loc: &(String, String),
    tag: &str,
) -> Result<String, TpuLowerError> {
    let raw_vty = format_mlir_vector(&v.shape, v.dtype);
    let mut ssa = next_ssa(tag);
    if is_smem_scalar_view(v) {
        let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(v.dtype));
        let sc = next_ssa(&format!("{tag}_s"));
        let _ = writeln!(out, "{indent}{sc} = memref.load {}[%c0] : {}", loc.0, loc.1);
        let _ = writeln!(out, "{indent}{ssa} = vector.broadcast {sc} : {elem} to {raw_vty}");
    } else {
        let idxs = repeated_tokens("%c0", v.rank());
        let _ = writeln!(out, "{indent}{ssa} = vector.load {}[{idxs}] : {}, {raw_vty}", loc.0, loc.1);
    }
    if v.dtype != ScalarDType::F32 {
        let f32_vty = format_mlir_vector(&v.shape, ScalarDType::F32);
        let cvt = scalar_cast_op(v.dtype, ScalarDType::F32)?;
        let c = next_ssa("cvt_f32");
        let _ = writeln!(out, "{indent}{c} = {cvt} {ssa} : {raw_vty} to {f32_vty}");
        ssa = c;
    }
    Ok(ssa)
}

/// Stores an F32 MLIR vector into a VMEM (or `<smem>` `[1]` scalar) memref (casting to `v.dtype` when needed).
pub(crate) fn emit_tpu_store_f32_vec(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    v: &TensorView,
    loc: &(String, String),
    mut val_ssa: String,
    tag: &str,
) -> Result<(), TpuLowerError> {
    let dst_vty = format_mlir_vector(&v.shape, v.dtype);
    if v.dtype != ScalarDType::F32 {
        let f32_vty = format_mlir_vector(&v.shape, ScalarDType::F32);
        let cvt = scalar_cast_op(ScalarDType::F32, v.dtype)?;
        let c = next_ssa(tag);
        let _ = writeln!(out, "{indent}{c} = {cvt} {val_ssa} : {f32_vty} to {dst_vty}");
        val_ssa = c;
    }
    emit_store_vec_or_smem(out, indent, next_ssa, v, &loc.0, &loc.1, &val_ssa, &dst_vty, &format!("{tag}_s"));
    Ok(())
}

/// Emits device-agnostic row RMSNorm (`Y = X * rsqrt(mean(X^2) + eps) * W?`, optional `inv_rms`)
/// in OpenXLA Mosaic TPU MLIR.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_rms_norm(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    weight_v: Option<(&TensorView, &(String, String))>,
    inv_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    eps_bits: u32,
) -> Result<(), TpuLowerError> {
    let (m, k) = (src_v.shape[0], src_v.shape[1]);
    let x_vty = format_mlir_vector(&[m, k], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let k_vty = format_mlir_vector(&[k], ScalarDType::F32);

    let x_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "rn_x")?;
    let x2 = next_ssa("rn_x2");
    let z1d = next_ssa("rn_z1d");
    let sum = next_ssa("rn_sum");
    let inv_k_bits = (1.0f32 / (k as f32)).to_bits();
    let ik_s = next_ssa("rn_iks");
    let ik_v = next_ssa("rn_ikv");
    let msq = next_ssa("rn_msq");
    let eps_s = next_ssa("rn_epss");
    let eps_v = next_ssa("rn_epsv");
    let msq_e = next_ssa("rn_msqe");
    let inv = next_ssa("rn_inv");
    let _ = writeln!(out, "{indent}{x2} = arith.mulf {x_f32}, {x_f32} : {x_vty}");
    let _ = writeln!(out, "{indent}{z1d} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{sum} = vector.multi_reduction <add>, {x2}, {z1d} [1] : {x_vty} to {m_vty}");
    let _ = writeln!(out, "{indent}{ik_s} = arith.constant 0x{inv_k_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{ik_v} = vector.broadcast {ik_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{msq} = arith.mulf {sum}, {ik_v} : {m_vty}");
    let _ = writeln!(out, "{indent}{eps_s} = arith.constant 0x{eps_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{eps_v} = vector.broadcast {eps_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{msq_e} = arith.addf {msq}, {eps_v} : {m_vty}");
    let _ = writeln!(out, "{indent}{inv} = math.rsqrt {msq_e} : {m_vty}");
    if let Some((iv, iloc)) = inv_v {
        emit_tpu_store_f32_vec(out, indent, next_ssa, iv, iloc, inv.clone(), "rn_icvt")?;
    }
    let inv1 = next_ssa("rn_inv1");
    let inv2d = next_ssa("rn_inv2d");
    let mut y = next_ssa("rn_y");
    let _ = writeln!(out, "{indent}{inv1} = vector.shape_cast {inv} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{inv2d} = vector.broadcast {inv1} : {m1_vty} to {x_vty}");
    let _ = writeln!(out, "{indent}{y} = arith.mulf {x_f32}, {inv2d} : {x_vty}");
    if let Some((wv, wloc)) = weight_v {
        let w_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, wv, wloc, "rn_w")?;
        let w2d = next_ssa("rn_w2d");
        let yw = next_ssa("rn_yw");
        let _ = writeln!(out, "{indent}{w2d} = vector.broadcast {w_f32} : {k_vty} to {x_vty}");
        let _ = writeln!(out, "{indent}{yw} = arith.mulf {y}, {w2d} : {x_vty}");
        y = yw;
    }
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, y, "rn_ycvt")?;
    Ok(())
}

/// Emits device-agnostic row RMSNorm backward (`dX` + optional per-tile `dW`) in OpenXLA Mosaic TPU MLIR.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_rms_norm_bwd(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    x_v: &TensorView,
    inv_v: &TensorView,
    weight_v: Option<(&TensorView, &(String, String))>,
    dw_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    x_loc: &(String, String),
    inv_loc: &(String, String),
) -> Result<(), TpuLowerError> {
    let (m, k) = (src_v.shape[0], src_v.shape[1]);
    let x_vty = format_mlir_vector(&[m, k], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let k_vty = format_mlir_vector(&[k], ScalarDType::F32);

    let dy_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "rnb_dy")?;
    let x_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, x_v, x_loc, "rnb_x")?;
    let inv_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, inv_v, inv_loc, "rnb_inv")?;

    let dy_w = if let Some((wv, wloc)) = weight_v {
        let w_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, wv, wloc, "rnb_w")?;
        let w2d = next_ssa("rnb_w2d");
        let prod = next_ssa("rnb_dyw");
        let _ = writeln!(out, "{indent}{w2d} = vector.broadcast {w_f32} : {k_vty} to {x_vty}");
        let _ = writeln!(out, "{indent}{prod} = arith.mulf {dy_f32}, {w2d} : {x_vty}");
        prod
    } else {
        dy_f32.clone()
    };

    let dywx = next_ssa("rnb_dywx");
    let z_m = next_ssa("rnb_zm");
    let dot = next_ssa("rnb_dot");
    let inv_k_bits = (1.0f32 / (k as f32)).to_bits();
    let ik_s = next_ssa("rnb_iks");
    let ik_v = next_ssa("rnb_ikv");
    let mean = next_ssa("rnb_mean");
    let inv2 = next_ssa("rnb_inv2");
    let coeff = next_ssa("rnb_coeff");
    let coeff1 = next_ssa("rnb_c1");
    let coeff2d = next_ssa("rnb_c2d");
    let inv1 = next_ssa("rnb_i1");
    let inv2d = next_ssa("rnb_i2d");
    let xc = next_ssa("rnb_xc");
    let diff = next_ssa("rnb_diff");
    let dx = next_ssa("rnb_dx");
    let _ = writeln!(out, "{indent}{dywx} = arith.mulf {dy_w}, {x_f32} : {x_vty}");
    let _ = writeln!(out, "{indent}{z_m} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{dot} = vector.multi_reduction <add>, {dywx}, {z_m} [1] : {x_vty} to {m_vty}");
    let _ = writeln!(out, "{indent}{ik_s} = arith.constant 0x{inv_k_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{ik_v} = vector.broadcast {ik_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{mean} = arith.mulf {dot}, {ik_v} : {m_vty}");
    let _ = writeln!(out, "{indent}{inv2} = arith.mulf {inv_f32}, {inv_f32} : {m_vty}");
    let _ = writeln!(out, "{indent}{coeff} = arith.mulf {mean}, {inv2} : {m_vty}");
    let _ = writeln!(out, "{indent}{coeff1} = vector.shape_cast {coeff} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{coeff2d} = vector.broadcast {coeff1} : {m1_vty} to {x_vty}");
    let _ = writeln!(out, "{indent}{inv1} = vector.shape_cast {inv_f32} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{inv2d} = vector.broadcast {inv1} : {m1_vty} to {x_vty}");
    let _ = writeln!(out, "{indent}{xc} = arith.mulf {x_f32}, {coeff2d} : {x_vty}");
    let _ = writeln!(out, "{indent}{diff} = arith.subf {dy_w}, {xc} : {x_vty}");
    let _ = writeln!(out, "{indent}{dx} = arith.mulf {inv2d}, {diff} : {x_vty}");
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, dx, "rnb_dxcvt")?;

    if let Some((dwv, dwloc)) = dw_v {
        let dyx = next_ssa("rnb_dyx");
        let dyxi = next_ssa("rnb_dyxi");
        let z_k = next_ssa("rnb_zk");
        let dw = next_ssa("rnb_dw");
        let _ = writeln!(out, "{indent}{dyx} = arith.mulf {dy_f32}, {x_f32} : {x_vty}");
        let _ = writeln!(out, "{indent}{dyxi} = arith.mulf {dyx}, {inv2d} : {x_vty}");
        let _ = writeln!(out, "{indent}{z_k} = arith.constant dense<0.0> : {k_vty}");
        let _ = writeln!(out, "{indent}{dw} = vector.multi_reduction <add>, {dyxi}, {z_k} [0] : {x_vty} to {k_vty}");
        emit_tpu_store_f32_vec(out, indent, next_ssa, dwv, dwloc, dw, "rnb_dwcvt")?;
    }
    Ok(())
}

/// Computes dynamic `(valid_rows, last_live)` `i32` bounds for ragged final recurrence chunks
/// (`gdim % chunk_len != 0`) from `seq_bounds_from`, returning `(None, None)` when exact.
#[allow(clippy::too_many_arguments)]
fn emit_chunk_valid_and_last_live(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    seq_bounds_from: Option<(BufferId, usize)>,
    chunk_len: u64,
    tile_map_by_id: &BTreeMap<BufferId, &ViewTileMap>,
    tiled_report: &TiledProgramReport,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(Option<String>, Option<String>), TpuLowerError> {
    let Some((bv, ba)) = seq_bounds_from else {
        return Ok((None, None));
    };
    let gdim = tiled_report
        .global_shapes
        .get(&bv)
        .and_then(|s| s.get(ba).copied())
        .unwrap_or(chunk_len);
    if gdim.is_multiple_of(chunk_len) {
        return Ok((None, None));
    }
    let origin = if let Some(&tm) = tile_map_by_id.get(&bv) {
        emit_tpu_axis_offset(out, indent, next_ssa, bv, tm, ba, grid_coords, loop_ivs)?
    } else {
        "%c0_i32".into()
    };
    let c_gdim = next_ssa("sb_gd");
    let c_clen = next_ssa("sb_cl");
    let c_one = next_ssa("sb_1");
    let rem = next_ssa("sb_rm");
    let valid = next_ssa("sb_vl");
    let last = next_ssa("sb_ls");
    let _ = writeln!(out, "{indent}{c_gdim} = arith.constant {gdim} : i32");
    let _ = writeln!(out, "{indent}{c_clen} = arith.constant {chunk_len} : i32");
    let _ = writeln!(out, "{indent}{c_one} = arith.constant 1 : i32");
    let _ = writeln!(out, "{indent}{rem} = arith.subi {c_gdim}, {origin} : i32");
    let _ = writeln!(out, "{indent}{valid} = arith.minsi {rem}, {c_clen} : i32");
    let _ = writeln!(out, "{indent}{last} = arith.subi {valid}, {c_one} : i32");
    Ok((Some(valid), Some(last)))
}

type PipelinedRingMatch = (usize, u64, std::ops::Range<usize>, std::ops::Range<usize>);

/// Matches a single-level `LoopStart..LoopEnd` carrying 2-stage `RingCycle` producer-prefix ->
/// consumer-body DMA double-buffering so `mlir.rs` can lower it as an unrolled `step 2` ping-pong
/// pipeline overlapping `slot 1` HBM loads with `slot 0` MXU compute. Explicitly rejects
/// `RingCycle` rings with `stages != 2` rather than silently pinning slots 0/1.
fn try_match_pipelined_ring_loop(
    prog: &TiledProgram,
    l_start: usize,
    cur_depth: usize,
) -> Result<Option<PipelinedRingMatch>, TpuLowerError> {
    let ops = &prog.schedule.ops;
    let ScheduleOp::LoopStart { trip_count_hint: trips, .. } = ops[l_start] else {
        return Ok(None);
    };
    if trips == 0 {
        return Ok(None);
    }
    let mut l_end = None;
    for (idx, op) in ops.iter().enumerate().skip(l_start + 1) {
        match op {
            ScheduleOp::LoopStart { .. } => return Ok(None),
            ScheduleOp::LoopEnd { .. } => {
                l_end = Some(idx);
                break;
            }
            _ => {}
        }
    }
    let Some(l_end) = l_end else {
        return Ok(None);
    };
    let mut has_ring_cycle = false;
    for (idx, op) in ops.iter().enumerate().take(l_end).skip(l_start + 1) {
        if let Some(TileOpAttachment::RingCycle { loop_depth }) = prog.op_attachments.get(&idx) {
            if usize::from(*loop_depth) != cur_depth {
                return Ok(None);
            }
            has_ring_cycle = true;
            let ring_id = match op {
                ScheduleOp::RingAcquire { ring, .. }
                | ScheduleOp::RingRelease { ring, .. }
                | ScheduleOp::AsyncCopy { ring: Some(ring), .. } => Some(*ring),
                _ => None,
            };
            if let Some(rid) = ring_id
                && let Some(r) = prog.schedule.rings.iter().find(|r| r.id == rid)
                && r.stages != 2
            {
                return Err(TpuLowerError::Lower(format!(
                    "Mosaic TPU RingCycle supports exact 2-stage rings, got ring {rid} stages={}",
                    r.stages
                )));
            }
        }
    }
    if !has_ring_cycle {
        return Ok(None);
    }
    let mut split = l_start + 1;
    while split < l_end {
        let is_prod = matches!(
            ops[split],
            ScheduleOp::RingAcquire { for_producer: true, .. }
                | ScheduleOp::BarrierArrive { .. }
                | ScheduleOp::AsyncCopy { ring: Some(_), .. }
                | ScheduleOp::RingRelease { for_producer: true, .. }
        ) && matches!(
            prog.op_attachments.get(&split),
            Some(TileOpAttachment::RingCycle { .. })
        );
        if !is_prod {
            break;
        }
        split += 1;
    }
    if split == l_start + 1 || split == l_end {
        return Ok(None);
    }
    for op in &ops[split..l_end] {
        if matches!(
            op,
            ScheduleOp::RingAcquire { for_producer: true, .. }
                | ScheduleOp::RingRelease { for_producer: true, .. }
                | ScheduleOp::AsyncCopy { ring: Some(_), .. }
        ) {
            return Ok(None);
        }
    }
    Ok(Some((l_end, trips, l_start + 1..split, split..l_end)))
}

type V5eTailScratch = (String, String, u64, u64, u64);

/// Emits a `v5e`-legal 3D `[B, H, T]` HBM <-> 1D `[C]` VMEM transfer when the ragged minor tail
/// is `< 512 B` (below `v5e`'s 4096-bit VMEM DMA floor): full chunks use aligned VMEM DMA, while
/// the tail chunk stages `[1, H, tail_len]` at constant `(h=0, t=max_origin)` via 4-byte `<smem>`
/// scalar DMA and transfers live scalars in/out of the VMEM register vector.
#[allow(clippy::too_many_arguments)]
fn emit_v5e_smem_1d_tail_xfer(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    hbm_v: &TensorView,
    hbm_loc: &(String, String),
    hbm_gshape: &[u64],
    vmem_v: &TensorView,
    vmem_loc: (&str, &str),
    tm: Option<&ViewTileMap>,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
    (sm_ssa, sm_ty, tail_len, h_dim, max_origin): (&str, &str, u64, u64, u64),
    is_store: bool,
) -> Result<(), TpuLowerError> {
    let offs = emit_tpu_hbm_offsets(out, indent, next_ssa, hbm_v, tm, grid_coords, loop_ivs)?;
    let c_len = vmem_v.shape[0];
    let full_lim = hbm_gshape[2] - c_len;
    let c_lim = next_ssa("v5l");
    let is_full = next_ssa("v5f");
    let _ = writeln!(out, "{indent}{c_lim} = arith.constant {full_lim} : i32");
    let _ = writeln!(out, "{indent}{is_full} = arith.cmpi ule, {}, {c_lim} : i32", offs[2]);
    let _ = writeln!(out, "{indent}scf.if {is_full} {{");
    let sub = format!("{indent}  ");
    let (h_ssa, h_ty, v_ssa, v_ty, _, _) = emit_tpu_slice_hbm_and_vmem(
        out, &sub, next_ssa, hbm_v, hbm_loc, vmem_loc.0, vmem_loc.1,
        &vmem_v.shape, false, true, &offs, &hbm_v.shape,
    )?;
    if is_store {
        emit_tpu_sync_dma(out, &sub, next_ssa, &v_ssa, &v_ty, &h_ssa, &h_ty);
    } else {
        emit_tpu_sync_dma(out, &sub, next_ssa, &h_ssa, &h_ty, &v_ssa, &v_ty);
    }
    let _ = writeln!(out, "{indent}}} else {{");
    let c_mo = next_ssa("v5mo");
    let _ = writeln!(out, "{sub}{c_mo} = arith.constant {max_origin} : i32");
    let h3_ty = format_tpu_memref_shape(&[1, h_dim, tail_len], hbm_v.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let h_sq_sh: Vec<u64> = if h_dim > 1 { vec![h_dim, tail_len] } else { vec![tail_len] };
    let hsq_ty = format_tpu_memref_shape(&h_sq_sh, hbm_v.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let h3 = next_ssa("v5h3");
    let hsq = next_ssa("v5hq");
    let _ = writeln!(out, "{sub}{h3} = tpu.memref_slice {}[{}, %c0_i32, {c_mo}] : {} -> {h3_ty}", hbm_loc.0, offs[0], hbm_loc.1);
    let _ = writeln!(out, "{sub}{hsq} = tpu.memref_squeeze {h3} : {h3_ty} -> {hsq_ty}");
    let vty = format_mlir_vector(&[c_len], hbm_v.dtype);
    let i32_1d = format!("vector<{c_len}xi32>");
    let i1_1d = format!("vector<{c_len}xi1>");
    let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(hbm_v.dtype));
    let zlit = if is_float_dtype(hbm_v.dtype) { "0.0" } else { "0" };
    let iota = crate::layout::emit_tpu_iota_i32(out, &sub, next_ssa, &[c_len], 0, "v5io");
    let zvec = next_ssa("v5zv");
    let c_tl = next_ssa("v5tl");
    let h_idx = next_ssa("v5hi");
    let iv = next_ssa("v5iv");
    let _ = writeln!(out, "{sub}{zvec} = arith.constant dense<{zlit}> : {vty}");
    let _ = writeln!(out, "{sub}{c_tl} = arith.constant {tail_len} : index");
    let _ = writeln!(out, "{sub}{h_idx} = arith.index_cast {} : i32 to index", offs[1]);
    let sm_idx = if h_dim > 1 { format!("{h_idx}, {iv}") } else { iv.clone() };
    let li = format!("{sub}  ");
    if is_store {
        if h_dim > 1 {
            emit_tpu_sync_dma(out, &sub, next_ssa, &hsq, &hsq_ty, sm_ssa, sm_ty);
        }
        let vec = next_ssa("v5vc");
        let z0 = next_ssa("v5z0");
        let _ = writeln!(out, "{sub}{vec} = vector.load {}[%c0] : {}, {vty}", vmem_loc.0, vmem_loc.1);
        let _ = writeln!(out, "{sub}{z0} = arith.constant {zlit} : {elem}");
        let _ = writeln!(out, "{sub}scf.for {iv} = %c0 to {c_tl} step %c1 {{");
        let ti32 = next_ssa("v5t3");
        let tiv = next_ssa("v5tv");
        let eq = next_ssa("v5eq");
        let sel = next_ssa("v5sl");
        let sc = next_ssa("v5sc");
        let _ = writeln!(out, "{li}{ti32} = arith.index_cast {iv} : index to i32");
        let _ = writeln!(out, "{li}{tiv} = vector.broadcast {ti32} : i32 to {i32_1d}");
        let _ = writeln!(out, "{li}{eq} = arith.cmpi eq, {iota}, {tiv} : {i32_1d}");
        let _ = writeln!(out, "{li}{sel} = arith.select {eq}, {vec}, {zvec} : {i1_1d}, {vty}");
        let _ = writeln!(out, "{li}{sc} = vector.multi_reduction <add>, {sel}, {z0} [0] : {vty} to {elem}");
        let _ = writeln!(out, "{li}memref.store {sc}, {sm_ssa}[{sm_idx}] : {sm_ty}");
        let _ = writeln!(out, "{sub}}}");
        emit_tpu_sync_dma(out, &sub, next_ssa, sm_ssa, sm_ty, &hsq, &hsq_ty);
    } else {
        emit_tpu_sync_dma(out, &sub, next_ssa, &hsq, &hsq_ty, sm_ssa, sm_ty);
        let _ = writeln!(out, "{sub}vector.store {zvec}, {}[%c0] : {}, {vty}", vmem_loc.0, vmem_loc.1);
        let _ = writeln!(out, "{sub}scf.for {iv} = %c0 to {c_tl} step %c1 {{");
        let acc = next_ssa("v5ac");
        let sv_s = next_ssa("v5sv");
        let vb = next_ssa("v5vb");
        let ti32 = next_ssa("v5t3");
        let tiv = next_ssa("v5tv");
        let eq = next_ssa("v5eq");
        let nx = next_ssa("v5nx");
        let _ = writeln!(out, "{li}{acc} = vector.load {}[%c0] : {}, {vty}", vmem_loc.0, vmem_loc.1);
        let _ = writeln!(out, "{li}{sv_s} = memref.load {sm_ssa}[{sm_idx}] : {sm_ty}");
        let _ = writeln!(out, "{li}{vb} = vector.broadcast {sv_s} : {elem} to {vty}");
        let _ = writeln!(out, "{li}{ti32} = arith.index_cast {iv} : index to i32");
        let _ = writeln!(out, "{li}{tiv} = vector.broadcast {ti32} : i32 to {i32_1d}");
        let _ = writeln!(out, "{li}{eq} = arith.cmpi eq, {iota}, {tiv} : {i32_1d}");
        let _ = writeln!(out, "{li}{nx} = arith.select {eq}, {vb}, {acc} : {i1_1d}, {vty}");
        let _ = writeln!(out, "{li}vector.store {nx}, {}[%c0] : {}, {vty}", vmem_loc.0, vmem_loc.1);
        let _ = writeln!(out, "{sub}}}");
    }
    let _ = writeln!(out, "{indent}}}");
    Ok(())
}

struct TpuEmitCtx<'a> {
    prog: &'a TiledProgram,
    access_plan: &'a ScheduleAccessPlan,
    tiled_report: &'a TiledProgramReport,
    view_by_id: &'a BTreeMap<BufferId, &'a TensorView>,
    view_ssa: &'a BTreeMap<BufferId, (String, String)>,
    tile_map_by_id: &'a BTreeMap<BufferId, &'a ViewTileMap>,
    view_tails: &'a BTreeMap<BufferId, Vec<TpuAxisTail>>,
    ring_info: &'a BTreeMap<u32, (String, String, u32, u32)>,
    sem_slot_ssa: &'a BTreeMap<(u32, u32), (String, &'static str)>,
    dma_barriers: &'a BTreeSet<u32>,
    barrier_arrivals: &'a BTreeMap<u32, u32>,
    radd_scratches: &'a BTreeMap<usize, ReduceAddScratch>,
    hook_scratches: &'a BTreeMap<usize, HookOpScratch>,
    rg_scratches: &'a BTreeMap<usize, RaggedGemmScratch>,
    batch2d_scratches: &'a BTreeMap<usize, (String, String, u64, u64)>,
    smem1d_scratches: &'a BTreeMap<usize, (String, String)>,
    v5e_tail_scratches: &'a BTreeMap<usize, V5eTailScratch>,
    grid_coords: &'a [String; 3],
}

struct TpuEmitState {
    out: String,
    ssa_counter: usize,
    loop_ivs: Vec<(String, u64)>,
    pending_dmas: BTreeMap<(u32, u32), Vec<PendingDma>>,
    ring_slot_slices: BTreeMap<(u32, u32), BTreeMap<BufferId, (String, String)>>,
    consumer_ring_slice: BTreeMap<BufferId, (u32, u32, String, String)>,
}

impl TpuEmitState {
    fn next_ssa(&mut self, prefix: &str) -> String {
        let id = self.ssa_counter;
        self.ssa_counter += 1;
        format!("%{prefix}_{id}")
    }

    fn emit_single_op(
        &mut self,
        ctx: &TpuEmitCtx<'_>,
        op_idx: usize,
        indent: &str,
        forced_ring_slot: Option<u32>,
    ) -> Result<(), TpuLowerError> {
        let op = &ctx.prog.schedule.ops[op_idx];
        let eff_slot = |slot: u32| -> u32 {
            if matches!(ctx.prog.op_attachments.get(&op_idx), Some(TileOpAttachment::RingCycle { .. })) {
                forced_ring_slot.unwrap_or(slot)
            } else {
                slot
            }
        };
        let mut ssa_counter = self.ssa_counter;
        let mut next_ssa = |prefix: &str| -> String {
            let id = ssa_counter;
            ssa_counter += 1;
            format!("%{prefix}_{id}")
        };
        let res = (|| -> Result<(), TpuLowerError> {
            match op {
                ScheduleOp::BarrierInit { barrier, .. } => {
                    let _ = writeln!(
                        self.out,
                        "{indent}// semaphore(s) for barrier {barrier} supplied via scratch_operands"
                    );
                }
                ScheduleOp::BarrierArrive { barrier, slot, .. } => {
                    if ctx.dma_barriers.contains(barrier) {
                        return Ok(());
                    }
                    let slot = eff_slot(*slot);
                    let (sem, sem_ty) = &ctx.sem_slot_ssa[&(*barrier, slot)];
                    let val = next_ssa("sig");
                    let _ = writeln!(self.out, "{indent}{val} = arith.constant 1 : i32");
                    let _ = writeln!(self.out, "{indent}tpu.sem_signal {sem}, {val} : {sem_ty}");
                }
                ScheduleOp::BarrierWait { barrier, slot, .. } => {
                    let slot = eff_slot(*slot);
                    let (sem, sem_ty) = &ctx.sem_slot_ssa[&(*barrier, slot)];
                    if let Some(dmas) = self.pending_dmas.remove(&(*barrier, slot)) {
                        for dma in dmas {
                            let _ = writeln!(
                                self.out,
                                "{indent}tpu.wait_dma source({} : {}) target({} : {}) target_semaphore({sem} : {sem_ty}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>",
                                dma.src_ssa, dma.src_ty, dma.dst_ssa, dma.dst_ty
                            );
                        }
                    } else {
                        if ctx.dma_barriers.contains(barrier) {
                            return Err(TpuLowerError::Lower(format!(
                                "BarrierWait on DMA barrier {barrier} slot {slot} has no pending DMA transfer"
                            )));
                        }
                        let expected = ctx.barrier_arrivals.get(barrier).copied().unwrap_or(1);
                        let val = next_ssa("wait_v");
                        let _ = writeln!(self.out, "{indent}{val} = arith.constant {expected} : i32");
                        let _ = writeln!(self.out, "{indent}tpu.sem_wait {sem}, {val} : {sem_ty}");
                    }
                }
                ScheduleOp::RingAcquire { ring, slot, for_producer, .. } => {
                    let slot = eff_slot(*slot);
                    if *for_producer {
                        self.ring_slot_slices.insert((*ring, slot), BTreeMap::new());
                    } else if let Some(bound) = self.ring_slot_slices.get(&(*ring, slot)) {
                        for (&vid, (ssa, ty)) in bound {
                            self.consumer_ring_slice.insert(vid, (*ring, slot, ssa.clone(), ty.clone()));
                        }
                    }
                }
                ScheduleOp::RingRelease { ring, slot, for_producer, .. } => {
                    let slot = eff_slot(*slot);
                    if !*for_producer {
                        self.consumer_ring_slice
                            .retain(|_, &mut (r, s, _, _)| !(r == *ring && s == slot));
                    }
                }
                ScheduleOp::AsyncCopy { src, dst, ring, slot, bytes, .. } => {
                    let sv = ctx.view_by_id[src];
                    let dv = ctx.view_by_id[dst];
                    if *bytes != sv.bytes() || *bytes != dv.bytes() {
                        return Err(TpuLowerError::Lower(format!(
                            "Mosaic TPU DMA requires exact full-memref bytes={bytes} matching src({})={} B and dst({})={} B",
                            sv.id, sv.bytes(), dv.id, dv.bytes()
                        )));
                    }
                    let shapes_compat = sv.shape == dv.shape
                        || is_unit_squeeze(&sv.shape, &dv.shape)
                        || is_unit_squeeze(&dv.shape, &sv.shape);
                    if !shapes_compat || sv.dtype != dv.dtype {
                        return Err(TpuLowerError::Lower(format!(
                            "Mosaic TPU DMA requires matching or unit-squeezable src/dst shape and identical dtype: src={:?}/{:?}, dst={:?}/{:?}",
                            sv.shape, sv.dtype, dv.shape, dv.dtype
                        )));
                    }
                    if let Some(rid) = ring {
                        let slot = eff_slot(*slot);
                        if sv.rank() < dv.rank() {
                            return Err(TpuLowerError::Lower(format!(
                                "Mosaic TPU ring copy op {op_idx} cannot expand rank {:?} -> {:?}",
                                sv.shape, dv.shape
                            )));
                        }
                        let (mut src_ssa, mut src_ty) = if let Some(&tm) = ctx.tile_map_by_id.get(src) {
                            let (base_ssa, base_ty) = &ctx.view_ssa[src];
                            emit_tpu_hbm_slice(
                                &mut self.out, indent, &mut next_ssa, sv, base_ssa, base_ty, tm,
                                ctx.grid_coords, &self.loop_ivs,
                            )?
                        } else {
                            resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src)
                        };
                        if sv.shape != dv.shape && sv.rank() > dv.rank() {
                            let sq_ty = format_tpu_memref_shape(&dv.shape, sv.dtype, sv.space, None)
                                .map_err(TpuLowerError::Lower)?;
                            let sq = next_ssa("hsq");
                            let _ = writeln!(self.out, "{indent}{sq} = tpu.memref_squeeze {src_ssa} : {src_ty} -> {sq_ty}");
                            src_ssa = sq;
                            src_ty = sq_ty;
                        }
                        let cp = ctx.access_plan.ring_copies.get(&op_idx).ok_or_else(|| {
                            TpuLowerError::Lower(format!("missing validated RingCopyPlan for op {op_idx}"))
                        })?;
                        if cp.src_byte_offset != 0 || cp.dst_slot_byte_offset != 0 {
                            return Err(TpuLowerError::Lower(format!(
                                "Mosaic TPU ring copy op {op_idx} requires full-slot non-subdivided transfer"
                            )));
                        }
                        let (ring_ssa, ring_ty, fb, _) = &ctx.ring_info[rid];
                        let slice_1_ty = format_tpu_memref(dv, Some(1)).map_err(TpuLowerError::Lower)?;
                        let dst_ty = format_tpu_memref(dv, None).map_err(TpuLowerError::Lower)?;
                        let c_slot = next_ssa("slot");
                        let raw_slice = next_ssa("rraw");
                        let slice = next_ssa("rslice");
                        let tail_zeros = repeated_tokens("%c0_i32", dv.rank());
                        let _ = writeln!(self.out, "{indent}{c_slot} = arith.constant {slot} : i32");
                        let _ = writeln!(
                            self.out,
                            "{indent}{raw_slice} = tpu.memref_slice {ring_ssa}[{c_slot}, {tail_zeros}] : {ring_ty} -> {slice_1_ty}"
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}{slice} = tpu.memref_squeeze {raw_slice} : {slice_1_ty} -> {dst_ty}"
                        );
                        let (sem, sem_ty) = &ctx.sem_slot_ssa[&(*fb, slot)];
                        let _ = writeln!(
                            self.out,
                            "{indent}tpu.enqueue_dma source({src_ssa} : {src_ty}) target({slice} : {dst_ty}) target_semaphore({sem} : {sem_ty}) <{{priority = 0 : i32, strict_ordering = false}}>"
                        );
                        self.pending_dmas.entry((*fb, slot)).or_default().push(PendingDma {
                            dst_view: *dst,
                            src_ssa,
                            src_ty,
                            dst_ssa: slice.clone(),
                            dst_ty: dst_ty.clone(),
                        });
                        self.ring_slot_slices
                            .entry((*rid, slot))
                            .or_default()
                            .insert(*dst, (slice, dst_ty));
                    } else {
                        self.consumer_ring_slice.remove(dst);
                        if sv.space == MemorySpace::Gmem && dv.space == MemorySpace::Vmem {
                            let (dst_ssa, dst_ty) = &ctx.view_ssa[dst];
                            if let Some((sm_ssa, sm_ty)) = ctx.smem1d_scratches.get(&op_idx) {
                                // Stage entire small 1D HBM vector `[N]` into `<smem>` and index
                                // element `offs[0]` directly (avoids 1D HBM tile-alignment error).
                                let (h_ssa, h_ty) = &ctx.view_ssa[src];
                                let offs = emit_tpu_hbm_offsets(
                                    &mut self.out, indent, &mut next_ssa, sv,
                                    ctx.tile_map_by_id.get(src).copied(), ctx.grid_coords, &self.loop_ivs,
                                )?;
                                emit_tpu_sync_dma(&mut self.out, indent, &mut next_ssa, h_ssa, h_ty, sm_ssa, sm_ty);
                                let ix = next_ssa("sm1_ix");
                                let val = next_ssa("sm1_v");
                                let _ = writeln!(self.out, "{indent}{ix} = arith.index_cast {} : i32 to index", offs[0]);
                                let _ = writeln!(self.out, "{indent}{val} = memref.load {sm_ssa}[{ix}] : {sm_ty}");
                                let _ = writeln!(self.out, "{indent}memref.store {val}, {dst_ssa}[%c0] : {dst_ty}");
                            } else if let Some((b2_ssa, b2_ty, sub_b, g_b)) = ctx.batch2d_scratches.get(&op_idx) {
                                // Rank-2 `[B, S]` HBM -> 1D `[tile_s]` VMEM (`B > 1`): slice aligned
                                // `[sub_b, live_s]` rows on dim 0 (satisfying TPU `(min(8,B), 128)`
                                // tiling) then select row `b_rem` in pure 2D VPU registers.
                                let (h_ssa, h_ty) = &ctx.view_ssa[src];
                                let tm = ctx.tile_map_by_id.get(src).copied();
                                let offs = emit_tpu_hbm_offsets(
                                    &mut self.out, indent, &mut next_ssa, sv, tm, ctx.grid_coords, &self.loop_ivs,
                                )?;
                                let tile_s = dv.shape[0];
                                let (b_base, b_rem) = if *g_b <= 8 {
                                    ("%c0_i32".to_string(), offs[0].clone())
                                } else {
                                    let c8 = next_ssa("b2_c8");
                                    let q = next_ssa("b2_q");
                                    let r = next_ssa("b2_r");
                                    let base = next_ssa("b2_bs");
                                    let rem = next_ssa("b2_rm");
                                    let _ = writeln!(self.out, "{indent}{c8} = arith.constant 8 : i32");
                                    let _ = writeln!(self.out, "{indent}{q} = arith.divui {}, {c8} : i32", offs[0]);
                                    let _ = writeln!(self.out, "{indent}{r} = arith.muli {q}, {c8} : i32");
                                    let _ = writeln!(self.out, "{indent}{base} = tpu.assume_multiple {r}, 8 : i32");
                                    let _ = writeln!(self.out, "{indent}{rem} = arith.subi {}, {base} : i32", offs[0]);
                                    (base, rem)
                                };
                                let tails = ctx.view_tails.get(src).map(Vec::as_slice).unwrap_or(&[]);
                                let s_tails: Vec<TpuAxisTail> = tails.iter().copied().filter(|t| t.axis == 1).collect();
                                let mut cur_dims = vec![*sub_b, tile_s];
                                let mut b_offs = vec![b_base.clone(), offs[1].clone()];
                                let emit_b2_dma = |out: &mut String,
                                                   ind: &str,
                                                   nssa: &mut dyn FnMut(&str) -> String,
                                                   s_off: &str,
                                                   slice_b: u64,
                                                   live_s: u64|
                                 -> Result<(), TpuLowerError> {
                                    let hsl_ty = format_tpu_memref_shape(&[slice_b, live_s], sv.dtype, MemorySpace::Gmem, None)
                                        .map_err(TpuLowerError::Lower)?;
                                    let hsl = nssa("b2_hsl");
                                    let _ = writeln!(out, "{ind}{hsl} = tpu.memref_slice {h_ssa}[{b_base}, {s_off}] : {h_ty} -> {hsl_ty}");
                                    let (v_ssa, v_ty) = if slice_b != *sub_b || live_s != tile_s {
                                        let vsl_ty = format_tpu_memref_shape(&[slice_b, live_s], sv.dtype, MemorySpace::Vmem, None)
                                            .map_err(TpuLowerError::Lower)?;
                                        let vsl = nssa("b2_vsl");
                                        let _ = writeln!(out, "{ind}{vsl} = tpu.memref_slice {b2_ssa}[%c0_i32, %c0_i32] : {b2_ty} -> {vsl_ty}");
                                        (vsl, vsl_ty)
                                    } else {
                                        (b2_ssa.clone(), b2_ty.clone())
                                    };
                                    emit_tpu_sync_dma(out, ind, nssa, &hsl, &hsl_ty, &v_ssa, &v_ty);
                                    if slice_b != *sub_b || live_s != tile_s {
                                        emit_zero_inactive_lanes(out, ind, nssa, &[*sub_b, tile_s], sv.dtype, b2_ssa, b2_ty, &[slice_b, live_s])?;
                                    }
                                    Ok(())
                                };
                                emit_tpu_tail_tree(
                                    &mut self.out, indent, &mut next_ssa, &mut b_offs, &s_tails, &mut cur_dims,
                                    &mut |out, ind, nssa, cur_offs, sdims| {
                                        let live_s = sdims[1];
                                        let s_off = &cur_offs[1];
                                        if *g_b > 8 && !g_b.is_multiple_of(8) {
                                            let full_b = (*g_b / 8) * 8;
                                            let rem_b = *g_b - full_b;
                                            let c_fb = nssa("b2_fb");
                                            let in_full = nssa("b2_if");
                                            let _ = writeln!(out, "{ind}{c_fb} = arith.constant {full_b} : i32");
                                            let _ = writeln!(out, "{ind}{in_full} = arith.cmpi ult, {}, {c_fb} : i32", offs[0]);
                                            let _ = writeln!(out, "{ind}scf.if {in_full} {{");
                                            let subi = format!("{ind}  ");
                                            emit_b2_dma(out, &subi, nssa, s_off, 8, live_s)?;
                                            let _ = writeln!(out, "{ind}}} else {{");
                                            emit_b2_dma(out, &subi, nssa, s_off, rem_b, live_s)?;
                                            let _ = writeln!(out, "{ind}}}");
                                        } else {
                                            emit_b2_dma(out, ind, nssa, s_off, *sub_b, live_s)?;
                                        }
                                        Ok(())
                                    },
                                )?;
                                // Select row `b_rem` via pure 2D VPU `tpu.iota` + `select` + `multi_reduction <add> [0]`.
                                let v2_ty = format_mlir_vector(&[*sub_b, tile_s], sv.dtype);
                                let v1_ty = format_mlir_vector(&[tile_s], sv.dtype);
                                let i32_2d = format!("vector<{}x{tile_s}xi32>", *sub_b);
                                let i1_2d = format!("vector<{}x{tile_s}xi1>", *sub_b);
                                let zlit = if is_float_dtype(sv.dtype) { "0.0" } else { "0" };
                                let raw = next_ssa("b2_raw");
                                let _ = writeln!(self.out, "{indent}{raw} = vector.load {b2_ssa}[%c0, %c0] : {b2_ty}, {v2_ty}");
                                let rio = crate::layout::emit_tpu_iota_i32(&mut self.out, indent, &mut next_ssa, &[*sub_b, tile_s], 0, "b2_io");
                                let brv = next_ssa("b2_bv");
                                let eq = next_ssa("b2_eq");
                                let z2 = next_ssa("b2_z2");
                                let sel = next_ssa("b2_sl");
                                let z1 = next_ssa("b2_z1");
                                let row = next_ssa("b2_rw");
                                let _ = writeln!(self.out, "{indent}{brv} = vector.broadcast {b_rem} : i32 to {i32_2d}");
                                let _ = writeln!(self.out, "{indent}{eq} = arith.cmpi eq, {rio}, {brv} : {i32_2d}");
                                let _ = writeln!(self.out, "{indent}{z2} = arith.constant dense<{zlit}> : {v2_ty}");
                                let _ = writeln!(self.out, "{indent}{sel} = arith.select {eq}, {raw}, {z2} : {i1_2d}, {v2_ty}");
                                let _ = writeln!(self.out, "{indent}{z1} = arith.constant dense<{zlit}> : {v1_ty}");
                                let _ = writeln!(self.out, "{indent}{row} = vector.multi_reduction <add>, {sel}, {z1} [0] : {v2_ty} to {v1_ty}");
                                let _ = writeln!(self.out, "{indent}vector.store {row}, {dst_ssa}[%c0] : {dst_ty}, {v1_ty}");
                            } else if let Some((sm_ssa, sm_ty, tail_len, h_dim, max_origin)) =
                                ctx.v5e_tail_scratches.get(&op_idx)
                            {
                                let gshape = ctx.tiled_report.global_shapes.get(src).map_or(sv.shape.as_slice(), Vec::as_slice);
                                emit_v5e_smem_1d_tail_xfer(
                                    &mut self.out, indent, &mut next_ssa, sv, &ctx.view_ssa[src], gshape,
                                    dv, (dst_ssa, dst_ty), ctx.tile_map_by_id.get(src).copied(),
                                    ctx.grid_coords, &self.loop_ivs,
                                    (sm_ssa, sm_ty, *tail_len, *h_dim, *max_origin), false,
                                )?;
                            } else {
                                emit_tpu_bounded_hbm_load(
                                    &mut self.out, indent, &mut next_ssa, sv, &ctx.view_ssa[src],
                                    dst_ssa, dst_ty, &dv.shape,
                                    ctx.tile_map_by_id.get(src).copied(),
                                    ctx.view_tails.get(src).map(Vec::as_slice).unwrap_or(&[]),
                                    ctx.grid_coords, &self.loop_ivs,
                                )?;
                            }
                        } else if sv.space == MemorySpace::Vmem && dv.space == MemorySpace::Gmem {
                            let (src_ssa, src_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                            if let Some((radd_ssa, radd_ty, radd_shape)) = ctx.radd_scratches.get(&op_idx) {
                                emit_tpu_bounded_radd_rmw(
                                    &mut self.out, indent, &mut next_ssa, dv, &ctx.view_ssa[dst],
                                    &src_ssa, &src_ty, radd_ssa, radd_ty, radd_shape,
                                    ctx.tile_map_by_id.get(dst).copied(),
                                    ctx.view_tails.get(dst).map(Vec::as_slice).unwrap_or(&[]),
                                    ctx.grid_coords, &self.loop_ivs,
                                )?;
                            } else if let Some((sm_ssa, sm_ty, tail_len, h_dim, max_origin)) =
                                ctx.v5e_tail_scratches.get(&op_idx)
                            {
                                let gshape = ctx.tiled_report.global_shapes.get(dst).map_or(dv.shape.as_slice(), Vec::as_slice);
                                emit_v5e_smem_1d_tail_xfer(
                                    &mut self.out, indent, &mut next_ssa, dv, &ctx.view_ssa[dst], gshape,
                                    sv, (&src_ssa, &src_ty), ctx.tile_map_by_id.get(dst).copied(),
                                    ctx.grid_coords, &self.loop_ivs,
                                    (sm_ssa, sm_ty, *tail_len, *h_dim, *max_origin), true,
                                )?;
                            } else {
                                emit_tpu_bounded_hbm_store(
                                    &mut self.out, indent, &mut next_ssa, dv, &ctx.view_ssa[dst],
                                    &src_ssa, &src_ty, &sv.shape,
                                    ctx.tile_map_by_id.get(dst).copied(),
                                    ctx.view_tails.get(dst).map(Vec::as_slice).unwrap_or(&[]),
                                    ctx.grid_coords, &self.loop_ivs,
                                )?;
                            }
                        } else {
                            let (src_ssa, src_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                            let (dst_ssa, dst_ty) = ctx.view_ssa[dst].clone();
                            emit_tpu_sync_dma(&mut self.out, indent, &mut next_ssa, &src_ssa, &src_ty, &dst_ssa, &dst_ty);
                        }
                    }
                }
                ScheduleOp::GenericStore { dst, .. } => {
                    let dst_v = ctx.view_by_id[dst];
                    let (dst_ssa, dst_ty) = &ctx.view_ssa[dst];
                    self.consumer_ring_slice.remove(dst);
                    let zero_lit = if is_float_dtype(dst_v.dtype) { "0.0" } else { "0" };
                    if is_smem_scalar_view(dst_v) {
                        let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(dst_v.dtype));
                        let z = next_ssa("zero");
                        let _ = writeln!(self.out, "{indent}{z} = arith.constant {zero_lit} : {elem}");
                        let _ = writeln!(self.out, "{indent}memref.store {z}, {dst_ssa}[%c0] : {dst_ty}");
                    } else {
                        let vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                        let z = next_ssa("zero");
                        let idxs = repeated_tokens("%c0", dst_v.rank());
                        let _ = writeln!(self.out, "{indent}{z} = arith.constant dense<{zero_lit}> : {vty}");
                        let _ = writeln!(self.out, "{indent}vector.store {z}, {dst_ssa}[{idxs}] : {dst_ty}, {vty}");
                    }
                }
                ScheduleOp::RematBarrier { buffer, .. } => {
                    if self
                        .pending_dmas
                        .values()
                        .any(|list| list.iter().any(|d| d.dst_view == *buffer))
                    {
                        return Err(TpuLowerError::Lower(format!(
                            "RematBarrier on view {buffer} while a ring DMA into {buffer} is still pending; BarrierWait must precede RematBarrier"
                        )));
                    }
                    let _ = writeln!(
                        self.out,
                        "{indent}\"tpu.trace_start\"() <{{level = 0 : i32, message = \"remat_barrier\"}}> : () -> ()"
                    );
                    let _ = writeln!(self.out, "{indent}\"tpu.trace_stop\"() : () -> ()");
                }
                ScheduleOp::Product { lhs, rhs, acc, m, n, .. } => {
                    let lhs_v = ctx.view_by_id[lhs];
                    let rhs_v = ctx.view_by_id[rhs];
                    let acc_v = ctx.view_by_id[acc];
                    let (lhs_ssa, lhs_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *lhs);
                    let (rhs_ssa, rhs_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *rhs);
                    let (acc_ssa, acc_ty) = &ctx.view_ssa[acc];
                    self.consumer_ring_slice.remove(acc);
                    let (transpose_lhs, transpose_rhs, accumulate_after_first) =
                        match ctx.prog.op_attachments.get(&op_idx) {
                            Some(TileOpAttachment::Product { transpose_lhs, transpose_rhs }) => {
                                (*transpose_lhs, *transpose_rhs, false)
                            }
                            Some(TileOpAttachment::ProductAccum {
                                transpose_lhs,
                                transpose_rhs,
                                accumulate_after_first,
                                ..
                            }) => (*transpose_lhs, *transpose_rhs, *accumulate_after_first),
                            _ => (false, false, false),
                        };
                    let lhs_load_vty = format_mlir_vector(&lhs_v.shape, lhs_v.dtype);
                    let rhs_load_vty = format_mlir_vector(&rhs_v.shape, rhs_v.dtype);
                    let acc_vty = format_mlir_vector(&[u64::from(*m), u64::from(*n)], acc_v.dtype);
                    let zero_lit = if is_float_dtype(acc_v.dtype) { "0.0" } else { "0" };
                    let vl = next_ssa("lhs");
                    let vr = next_ssa("rhs");
                    let vc = next_ssa("acc_in");
                    let vo = next_ssa("mm_out");
                    let _ = writeln!(self.out, "{indent}{vl} = vector.load {lhs_ssa}[%c0, %c0] : {lhs_ty}, {lhs_load_vty}");
                    let _ = writeln!(self.out, "{indent}{vr} = vector.load {rhs_ssa}[%c0, %c0] : {rhs_ty}, {rhs_load_vty}");
                    if accumulate_after_first {
                        let Some((iv, _)) = self.loop_ivs.last() else {
                            return Err(TpuLowerError::Lower(format!(
                                "op {op_idx}: ProductAccum accumulate_after_first requires an enclosing loop"
                            )));
                        };
                        let vz = next_ssa("acc_z");
                        let vp = next_ssa("acc_prev");
                        let vfirst = next_ssa("acc_first");
                        let _ = writeln!(self.out, "{indent}{vz} = arith.constant dense<{zero_lit}> : {acc_vty}");
                        let _ = writeln!(self.out, "{indent}{vp} = vector.load {acc_ssa}[%c0, %c0] : {acc_ty}, {acc_vty}");
                        let _ = writeln!(self.out, "{indent}{vfirst} = arith.cmpi eq, {iv}, %c0 : index");
                        let _ = writeln!(self.out, "{indent}{vc} = arith.select {vfirst}, {vz}, {vp} : {acc_vty}");
                    } else {
                        let _ = writeln!(self.out, "{indent}{vc} = arith.constant dense<{zero_lit}> : {acc_vty}");
                    }
                    // Fuse operand transposes directly into hardware `#tpu.dot_dimension_numbers`.
                    emit_tpu_matmul_op(
                        &mut self.out, indent, &vo, &vl, &vr, &vc,
                        &lhs_load_vty, &rhs_load_vty, &acc_vty, transpose_lhs, transpose_rhs,
                    );
                    let _ = writeln!(self.out, "{indent}vector.store {vo}, {acc_ssa}[%c0, %c0] : {acc_ty}, {acc_vty}");
                }
                ScheduleOp::Reduce { src, dst, axis, .. } => {
                    let src_v = ctx.view_by_id[src];
                    let dst_v = ctx.view_by_id[dst];
                    let red_kind = match ctx.prog.op_attachments.get(&op_idx) {
                        Some(TileOpAttachment::Reduce(k)) => *k,
                        _ => ReduceKind::Sum,
                    };
                    let coord_ctx = TpuCoordCtx {
                        tile_map_by_id: ctx.tile_map_by_id,
                        tiled_report: ctx.tiled_report,
                        grid_coords: ctx.grid_coords,
                        loop_ivs: &self.loop_ivs,
                    };
                    let resolve_opt_loc = |id: Option<BufferId>| {
                        id.map(|v| (v, resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, v)))
                    };
                    fn opt_view_loc<'a, 'b>(
                        views: &BTreeMap<BufferId, &'a TensorView>,
                        opt: &'b Option<(BufferId, (String, String))>,
                    ) -> Option<(&'a TensorView, &'b (String, String))> {
                        opt.as_ref().map(|(id, loc)| (views[id], loc))
                    }
                    if let ReduceKind::OnlineSoftmax {
                        p_view, sum_view, acc_view, mask_view, bias_view, scale_bits, kv_bounds_from, score_cfg,
                    } = red_kind
                    {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let (dst_loc, p_loc, l_loc) = (ctx.view_ssa[dst].clone(), ctx.view_ssa[&p_view].clone(), ctx.view_ssa[&sum_view].clone());
                        let acc_loc = acc_view.map(|id| ctx.view_ssa[&id].clone());
                        let [mask_l, bias_l, qseg_l, kvseg_l, qst_l] = [
                            mask_view, bias_view, score_cfg.q_seg_view, score_cfg.kv_seg_view, score_cfg.q_start_view,
                        ].map(resolve_opt_loc);
                        let score_inputs = TpuScoreInputs {
                            mask_v: opt_view_loc(ctx.view_by_id, &mask_l),
                            bias_v: opt_view_loc(ctx.view_by_id, &bias_l),
                            q_seg_v: opt_view_loc(ctx.view_by_id, &qseg_l),
                            kv_seg_v: opt_view_loc(ctx.view_by_id, &kvseg_l),
                            q_start_v: opt_view_loc(ctx.view_by_id, &qst_l),
                            scale_bits, kv_bounds_from, score_cfg,
                        };
                        emit_tpu_online_softmax(
                            &mut self.out, indent, &mut next_ssa, &coord_ctx, src_v, dst_v,
                            ctx.view_by_id[&p_view], ctx.view_by_id[&sum_view], acc_view.map(|id| ctx.view_by_id[&id]),
                            &score_inputs, &src_loc, &dst_loc, &p_loc, &l_loc, acc_loc.as_ref(),
                            self.loop_ivs.last().map(|(iv, _)| iv.as_str()),
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        self.consumer_ring_slice.remove(&p_view);
                        self.consumer_ring_slice.remove(&sum_view);
                        if let Some(av_id) = acc_view {
                            self.consumer_ring_slice.remove(&av_id);
                        }
                        return Ok(());
                    }
                    if let ReduceKind::SoftmaxPullback {
                        probability: ProbabilityInput::Recompute {
                            gradient: dp_view, stats, save,
                            scores: Some(ScoreTransform {
                                mask_view, bias_view, vis_view, scale_bits, kv_bounds_from, score_cfg, lse_log2,
                            }),
                        }, output, ..
                    } = red_kind {
                        let lse_view = stats.value;
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let dp_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, dp_view);
                        let lse_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, lse_view);
                        let [mask_l, bias_l, qseg_l, kvseg_l, qst_l] = [
                            mask_view, bias_view, score_cfg.q_seg_view, score_cfg.kv_seg_view, score_cfg.q_start_view,
                        ].map(resolve_opt_loc);
                        let vis_loc = vis_view.map(|id| {
                            if output == PullbackOutput::Dot {
                                ctx.view_ssa[&id].clone()
                            } else {
                                resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id)
                            }
                        });
                        let score_inputs = TpuScoreInputs {
                            mask_v: opt_view_loc(ctx.view_by_id, &mask_l),
                            bias_v: opt_view_loc(ctx.view_by_id, &bias_l),
                            q_seg_v: opt_view_loc(ctx.view_by_id, &qseg_l),
                            kv_seg_v: opt_view_loc(ctx.view_by_id, &kvseg_l),
                            q_start_v: opt_view_loc(ctx.view_by_id, &qst_l),
                            scale_bits, kv_bounds_from, score_cfg,
                        };
                        let vis_arg = vis_view.zip(vis_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc));
                        let d_loc_opt = match (output, save) {
                            (PullbackOutput::Gradient { d_view, d_out_view, dbias_view }, Some(store)) => {
                                let p_view = store.view;
                                Some((
                                d_view, resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, d_view),
                                p_view, ctx.view_ssa[&p_view].clone(),
                                d_out_view.map(|id| (id, ctx.view_ssa[&id].clone())),
                                dbias_view.map(|id| (id, ctx.view_ssa[&id].clone())),
                                ))
                            }
                            _ => None,
                        };
                        let grad_arg = d_loc_opt.as_ref().map(|(dv_id, dloc, pv_id, ploc, dov_opt, dbv_opt)| {
                            TpuGradientViews {
                                d: (ctx.view_by_id[dv_id], dloc),
                                p: (ctx.view_by_id[pv_id], ploc),
                                d_out: dov_opt.as_ref().map(|(id, loc)| (ctx.view_by_id[id], loc)),
                                dbias: dbv_opt.as_ref().map(|(id, loc)| (ctx.view_by_id[id], loc)),
                            }
                        });
                        let tail = stats.residual.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        emit_tpu_softmax_bwd(
                            &mut self.out, indent, &mut next_ssa, &coord_ctx, src_v, dst_v,
                            ctx.view_by_id[&dp_view], ctx.view_by_id[&lse_view], &score_inputs,
                            vis_arg, grad_arg, lse_log2, &src_loc, &dst_loc, &dp_loc, &lse_loc,
                            stats.residual.zip(tail.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        for id in red_kind.pullback_writes() { self.consumer_ring_slice.remove(&id); }
                        return Ok(());
                    }
                    if let ReduceKind::FlashSoftmaxFinalize {
                        max_view, sum_view, stats, sinks_view, q_bounds_from, lse_log2,
                    } = red_kind
                    {
                        let lse_view = stats.value;
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let m_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, max_view);
                        let l_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, sum_view);
                        let lse_loc = ctx.view_ssa[&lse_view].clone();
                        let sk_loc = sinks_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        emit_tpu_flash_softmax_finalize(
                            &mut self.out, indent, &mut next_ssa, &coord_ctx, src_v, dst_v,
                            ctx.view_by_id[&max_view], ctx.view_by_id[&sum_view], ctx.view_by_id[&lse_view],
                            sinks_view.zip(sk_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            q_bounds_from, lse_log2, &src_loc, &dst_loc, &m_loc, &l_loc, &lse_loc,
                            stats.residual.map(|id| (ctx.view_by_id[&id], &ctx.view_ssa[&id])),
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        self.consumer_ring_slice.remove(&lse_view);
                        if let Some(id) = stats.residual { self.consumer_ring_slice.remove(&id); }
                        return Ok(());
                    }
                    if let ReduceKind::SinkPullback {
                        lse_view, vis_view, sinks_view, dsinks_view, q_bounds_from, lse_log2,
                    } = red_kind
                    {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let lse_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, lse_view);
                        let vis_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, vis_view);
                        let sk_loc = sinks_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let dsk_loc = dsinks_view.map(|id| ctx.view_ssa[&id].clone());
                        emit_tpu_flash_softmax_sink_bwd(
                            &mut self.out, indent, &mut next_ssa, &coord_ctx, src_v, dst_v,
                            ctx.view_by_id[&lse_view], ctx.view_by_id[&vis_view],
                            sinks_view.zip(sk_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            dsinks_view.zip(dsk_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            q_bounds_from, lse_log2, &src_loc, &dst_loc, &lse_loc, &vis_loc,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        if let Some(dsk) = dsinks_view {
                            self.consumer_ring_slice.remove(&dsk);
                        }
                        return Ok(());
                    }
                    if let ReduceKind::RmsNorm { weight_view, inv_view, eps_bits } = red_kind {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let w_loc = weight_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let inv_loc = inv_view.map(|id| ctx.view_ssa[&id].clone());
                        emit_tpu_rms_norm(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            weight_view.zip(w_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            inv_view.zip(inv_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, eps_bits,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        if let Some(iv_id) = inv_view {
                            self.consumer_ring_slice.remove(&iv_id);
                        }
                        return Ok(());
                    }
                    if let ReduceKind::RmsNormBwd { x_view, inv_view, weight_view, dw_view } = red_kind {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let x_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, x_view);
                        let inv_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, inv_view);
                        let w_loc = weight_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let dw_loc = dw_view.map(|id| ctx.view_ssa[&id].clone());
                        emit_tpu_rms_norm_bwd(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            ctx.view_by_id[&x_view], ctx.view_by_id[&inv_view],
                            weight_view.zip(w_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            dw_view.zip(dw_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, &x_loc, &inv_loc,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        if let Some(dw_id) = dw_view {
                            self.consumer_ring_slice.remove(&dw_id);
                        }
                        return Ok(());
                    }
                    if let ReduceKind::ChunkDecay {
                        g_view,
                        starts_view,
                        seq_bounds_from,
                        scale_bits,
                        mode,
                        base2,
                    } = red_kind
                    {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let g_loc = g_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let st_loc = starts_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let chunk_len = g_view
                            .map(|id| ctx.view_by_id[&id].shape[0])
                            .or_else(|| starts_view.map(|id| ctx.view_by_id[&id].shape[0]))
                            .unwrap_or(src_v.shape[0]);
                        let (valid_rows, last_live) = emit_chunk_valid_and_last_live(
                            &mut self.out, indent, &mut next_ssa, seq_bounds_from, chunk_len,
                            ctx.tile_map_by_id, ctx.tiled_report, ctx.grid_coords, &self.loop_ivs,
                        )?;
                        emit_tpu_chunk_decay(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            g_view.zip(g_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            starts_view.zip(st_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, scale_bits, mode, base2,
                            valid_rows.as_deref(), last_live.as_deref(),
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    if let ReduceKind::ChunkCumsum { starts_view, base2, reverse } = red_kind {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let st_loc = starts_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        emit_tpu_chunk_cumsum(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            starts_view.zip(st_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, base2, reverse,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    if matches!(red_kind, ReduceKind::UnitLowerTriSolve) {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        emit_tpu_unit_lower_tri_solve(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v, &src_loc, &dst_loc,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    if let ReduceKind::PerKeyIntraScores {
                        k_view, g_view, beta_view, starts_view, seq_bounds_from, scale_bits, strict, base2,
                    } = red_kind
                    {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let k_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, k_view);
                        let g_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, g_view);
                        let b_loc = beta_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let st_loc = starts_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let (valid_rows, _) = emit_chunk_valid_and_last_live(
                            &mut self.out, indent, &mut next_ssa, seq_bounds_from, src_v.shape[0],
                            ctx.tile_map_by_id, ctx.tiled_report, ctx.grid_coords, &self.loop_ivs,
                        )?;
                        emit_tpu_per_key_intra_scores(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            ctx.view_by_id[&k_view], ctx.view_by_id[&g_view],
                            beta_view.zip(b_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            starts_view.zip(st_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            valid_rows.as_deref(),
                            &src_loc, &dst_loc, &k_loc, &g_loc, scale_bits, strict, base2,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    if let ReduceKind::PerKeyIntraGrad {
                        q_view, k_view, g_view, beta_view, starts_view, seq_bounds_from, dk_view, scale_bits, strict, base2,
                    } = red_kind
                    {
                        let ds_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dq_loc = ctx.view_ssa[dst].clone();
                        let dk_loc = ctx.view_ssa[&dk_view].clone();
                        let q_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, q_view);
                        let k_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, k_view);
                        let g_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, g_view);
                        let b_loc = beta_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let st_loc = starts_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let (valid_rows, _) = emit_chunk_valid_and_last_live(
                            &mut self.out, indent, &mut next_ssa, seq_bounds_from, dst_v.shape[0],
                            ctx.tile_map_by_id, ctx.tiled_report, ctx.grid_coords, &self.loop_ivs,
                        )?;
                        emit_tpu_per_key_intra_grad(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v, ctx.view_by_id[&dk_view],
                            ctx.view_by_id[&q_view], ctx.view_by_id[&k_view], ctx.view_by_id[&g_view],
                            beta_view.zip(b_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            starts_view.zip(st_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            valid_rows.as_deref(),
                            &ds_loc, &dq_loc, &dk_loc, &q_loc, &k_loc, &g_loc, scale_bits, strict, base2,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        self.consumer_ring_slice.remove(&dk_view);
                        return Ok(());
                    }
                    if let ReduceKind::RowDotSum { rhs_view, scale_bits, add_to_dst, per_col } = red_kind {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let rhs_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, rhs_view);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        emit_tpu_row_dot_sum(
                            &mut self.out, indent, &mut next_ssa, src_v, ctx.view_by_id[&rhs_view], dst_v,
                            &src_loc, &rhs_loc, &dst_loc, scale_bits, add_to_dst, per_col,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    if let ReduceKind::TerminalGradAccum {
                        k_view, dk_inter_view, h_dec_view, dh_next_view, starts_view, seq_bounds_from,
                    } = red_kind
                    {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let k_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, k_view);
                        let dk_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, dk_inter_view);
                        let h_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, h_dec_view);
                        let dh_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, dh_next_view);
                        let st_loc = starts_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let chunk_len = ctx.view_by_id[&k_view].shape[0];
                        let (_, last_live) = emit_chunk_valid_and_last_live(
                            &mut self.out, indent, &mut next_ssa, seq_bounds_from, chunk_len,
                            ctx.tile_map_by_id, ctx.tiled_report, ctx.grid_coords, &self.loop_ivs,
                        )?;
                        emit_tpu_terminal_grad_accum(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            ctx.view_by_id[&k_view], ctx.view_by_id[&dk_inter_view],
                            ctx.view_by_id[&h_dec_view], ctx.view_by_id[&dh_next_view],
                            starts_view.zip(st_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, &k_loc, &dk_loc, &h_loc, &dh_loc,
                            last_live.as_deref(),
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    if let ReduceKind::GatedRmsNorm {
                        gate_view, weight_view, inv_view, eps_bits, activation,
                    } = red_kind
                    {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let gate_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, gate_view);
                        let w_loc = weight_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let inv_loc = inv_view.map(|id| ctx.view_ssa[&id].clone());
                        emit_tpu_gated_rms_norm(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v, ctx.view_by_id[&gate_view],
                            weight_view.zip(w_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            inv_view.zip(inv_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, &gate_loc, eps_bits, activation,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        if let Some(iv_id) = inv_view {
                            self.consumer_ring_slice.remove(&iv_id);
                        }
                        return Ok(());
                    }
                    if let ReduceKind::QkNormRope { cos_view, sin_view, eps_bits, l2_norm } = red_kind {
                        let src_loc = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                        let dst_loc = ctx.view_ssa[dst].clone();
                        let c_loc = cos_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        let s_loc = sin_view.map(|id| resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, id));
                        emit_tpu_qk_norm_rope(
                            &mut self.out, indent, &mut next_ssa, src_v, dst_v,
                            cos_view.zip(c_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            sin_view.zip(s_loc.as_ref()).map(|(id, loc)| (ctx.view_by_id[&id], loc)),
                            &src_loc, &dst_loc, eps_bits, l2_norm,
                        )?;
                        self.consumer_ring_slice.remove(dst);
                        return Ok(());
                    }
                    let (zero_lit, _) = numeric_zero_and_add(src_v.dtype, "Reduce")?;
                    let (src_ssa, src_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *src);
                    let (dst_ssa, dst_ty) = &ctx.view_ssa[dst];
                    self.consumer_ring_slice.remove(dst);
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
                    let _ = writeln!(self.out, "{indent}{vs} = vector.load {src_ssa}[{s_idxs}] : {src_ty}, {src_vty}");
                    let red_op = match red_kind {
                        ReduceKind::Max => {
                            if !is_float_dtype(src_v.dtype) {
                                return Err(TpuLowerError::Lower(
                                    "ReduceKind::Max on TPU currently requires floating-point view".into(),
                                ));
                            }
                            let ns = next_ssa("ninf_s");
                            let _ = writeln!(self.out, "{indent}{ns} = arith.constant 0xFF800000 : f32");
                            let elem = crate::layout::scalar_dtype_to_mlir(src_v.dtype);
                            let init_s = if src_v.dtype != ScalarDType::F32 {
                                let cvt = scalar_cast_op(ScalarDType::F32, src_v.dtype)?;
                                let cs = next_ssa("ninf_c");
                                let _ = writeln!(self.out, "{indent}{cs} = {cvt} {ns} : f32 to {elem}");
                                cs
                            } else {
                                ns
                            };
                            let _ = writeln!(self.out, "{indent}{vz} = vector.broadcast {init_s} : {elem} to {red_vty}");
                            "maximumf"
                        }
                        _ => {
                            let _ = writeln!(self.out, "{indent}{vz} = arith.constant dense<{zero_lit}> : {red_vty}");
                            if dst_v.dtype == ScalarDType::Bool && src_v.dtype == ScalarDType::Bool {
                                "or"
                            } else {
                                "add"
                            }
                        }
                    };
                    let _ = writeln!(
                        self.out,
                        "{indent}{vo} = vector.multi_reduction <{red_op}>, {vs}, {vz} [{axis}] : {src_vty} to {red_vty}"
                    );
                    let mut cur_vty = red_vty;
                    if reduced_shape != dst_v.shape {
                        let shaped_vty = format_mlir_vector(&dst_v.shape, src_v.dtype);
                        let sc = next_ssa("r_sc");
                        let _ = writeln!(self.out, "{indent}{sc} = vector.shape_cast {vo} : {cur_vty} to {shaped_vty}");
                        vo = sc;
                        cur_vty = shaped_vty;
                    }
                    let dst_vty = format_mlir_vector(&dst_v.shape, dst_v.dtype);
                    if needs_cast(src_v.dtype, dst_v.dtype) {
                        let cvt = scalar_cast_op(src_v.dtype, dst_v.dtype)?;
                        let c = next_ssa("r_cvt");
                        let _ = writeln!(self.out, "{indent}{c} = {cvt} {vo} : {cur_vty} to {dst_vty}");
                        vo = c;
                    }
                    let _ = writeln!(self.out, "{indent}vector.store {vo}, {dst_ssa}[{d_idxs}] : {dst_ty}, {dst_vty}");
                }
                ScheduleOp::ScanStep { state, input, output, .. } => {
                    let st_v = ctx.view_by_id[state];
                    let in_v = ctx.view_by_id[input];
                    let out_v = ctx.view_by_id[output];
                    let (_, add_op) = numeric_zero_and_add(st_v.dtype, "ScanStep")?;
                    let (st_ssa, st_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *state);
                    let (in_ssa, in_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *input);
                    let (out_ssa, out_ty) = &ctx.view_ssa[output];
                    self.consumer_ring_slice.remove(output);
                    let st_vty = format_mlir_vector(&st_v.shape, st_v.dtype);
                    let vs = emit_load_shaped_and_cast(
                        &mut self.out, indent, &mut next_ssa, st_v, &st_ssa, &st_ty, &st_v.shape, st_v.dtype,
                    )?;
                    let vi = emit_load_shaped_and_cast(
                        &mut self.out, indent, &mut next_ssa, in_v, &in_ssa, &in_ty, &st_v.shape, st_v.dtype,
                    )?;
                    let vn = next_ssa("st_next");
                    let _ = writeln!(self.out, "{indent}{vn} = {add_op} {vs}, {vi} : {st_vty}");
                    emit_store_vec_or_smem(
                        &mut self.out, indent, &mut next_ssa, st_v, &st_ssa, &st_ty, &vn, &st_vty, "st_s",
                    );
                    if output != state {
                        let mut out_val = vn;
                        let mut cur_vty = st_vty;
                        if st_v.shape != out_v.shape {
                            let shaped = format_mlir_vector(&out_v.shape, st_v.dtype);
                            let sc = next_ssa("st_sc");
                            let _ = writeln!(self.out, "{indent}{sc} = vector.shape_cast {out_val} : {cur_vty} to {shaped}");
                            out_val = sc;
                            cur_vty = shaped;
                        }
                        let out_vty = format_mlir_vector(&out_v.shape, out_v.dtype);
                        if needs_cast(st_v.dtype, out_v.dtype) {
                            let cvt = scalar_cast_op(st_v.dtype, out_v.dtype)?;
                            let c = next_ssa("st_cvt");
                            let _ = writeln!(self.out, "{indent}{c} = {cvt} {out_val} : {cur_vty} to {out_vty}");
                            out_val = c;
                        }
                        emit_store_vec_or_smem(
                            &mut self.out, indent, &mut next_ssa, out_v, out_ssa, out_ty, &out_val, &out_vty, "sto_s",
                        );
                    }
                }
                ScheduleOp::Elementwise { inputs, output, .. } => {
                    if let Some(TileOpAttachment::Hook { program_canonical }) =
                        ctx.prog.op_attachments.get(&op_idx)
                    {
                        emit_tpu_hook_op(
                            &mut self.out, indent, &mut next_ssa, op_idx, program_canonical,
                            inputs, *output, ctx.view_by_id, ctx.view_ssa, &self.consumer_ring_slice,
                            ctx.tile_map_by_id, ctx.tiled_report, ctx.view_tails,
                            &ctx.hook_scratches[&op_idx], ctx.grid_coords, &self.loop_ivs,
                        )?;
                        self.consumer_ring_slice.remove(output);
                        return Ok(());
                    }
                    if let Some(TileOpAttachment::RaggedGroupedGemm {
                        is_tgmm, transpose_b, tile_m, tile_n, tile_k, epilogue_hook, ..
                    }) = ctx.prog.op_attachments.get(&op_idx)
                    {
                        let o_gsh = ctx
                            .tiled_report
                            .global_shapes
                            .get(output)
                            .map_or(ctx.view_by_id[output].shape.as_slice(), Vec::as_slice);
                        emit_tpu_ragged_grouped_gemm(
                            &mut self.out, indent, &mut next_ssa, inputs, *output, o_gsh,
                            ctx.view_by_id, ctx.view_ssa, &ctx.rg_scratches[&op_idx],
                            ctx.grid_coords, *is_tgmm, *transpose_b, *tile_m, *tile_n, *tile_k,
                            epilogue_hook.as_deref(),
                        )?;
                        self.consumer_ring_slice.remove(output);
                        return Ok(());
                    }
                    if matches!(ctx.prog.op_attachments.get(&op_idx), Some(TileOpAttachment::ZeroMaskedRows)) {
                        let data_v = ctx.view_by_id[&inputs[0]];
                        let mask_v = ctx.view_by_id[&inputs[1]];
                        let out_v = ctx.view_by_id[output];
                        let (rows, cols) = (data_v.shape[0], data_v.shape[1]);
                        let (data_ssa, data_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, inputs[0]);
                        let (mask_ssa, mask_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, inputs[1]);
                        let (out_ssa, out_ty) = &ctx.view_ssa[output];
                        let vty = format_mlir_vector(&[rows, cols], out_v.dtype);
                        let i32_m_vty = format!("vector<{rows}xi32>");
                        let i32_m1_vty = format!("vector<{rows}x1xi32>");
                        let i32_2d_vty = format!("vector<{rows}x{cols}xi32>");
                        let i1_2d_vty = format!("vector<{rows}x{cols}xi1>");
                        let raw = next_ssa("zmr_in");
                        let z_i32 = next_ssa("zmr_zi");
                        let seg12 = next_ssa("zmr_s12");
                        let seg2 = next_ssa("zmr_s2");
                        let live2 = next_ssa("zmr_ok");
                        let z_val = next_ssa("zmr_zv");
                        let clean = next_ssa("zmr_cln");
                        let zlit = if is_float_dtype(out_v.dtype) { "0.0" } else { "0" };
                        let _ = writeln!(self.out, "{indent}{raw} = vector.load {data_ssa}[%c0, %c0] : {data_ty}, {vty}");
                        let seg = emit_tpu_load_i32_vec(
                            &mut self.out, indent, &mut next_ssa, mask_v, &(mask_ssa, mask_ty), rows, "zmr_seg",
                        );
                        let _ = writeln!(self.out, "{indent}{seg12} = vector.shape_cast {seg} : {i32_m_vty} to {i32_m1_vty}");
                        let _ = writeln!(self.out, "{indent}{seg2} = vector.broadcast {seg12} : {i32_m1_vty} to {i32_2d_vty}");
                        let _ = writeln!(self.out, "{indent}{z_i32} = arith.constant dense<0> : {i32_2d_vty}");
                        let _ = writeln!(self.out, "{indent}{live2} = arith.cmpi ne, {seg2}, {z_i32} : {i32_2d_vty}");
                        let _ = writeln!(self.out, "{indent}{z_val} = arith.constant dense<{zlit}> : {vty}");
                        let _ = writeln!(self.out, "{indent}{clean} = arith.select {live2}, {raw}, {z_val} : {i1_2d_vty}, {vty}");
                        self.consumer_ring_slice.remove(output);
                        let _ = writeln!(self.out, "{indent}vector.store {clean}, {out_ssa}[%c0, %c0] : {out_ty}, {vty}");
                        return Ok(());
                    }
                    let out_v = ctx.view_by_id[output];
                    let (out_ssa, out_ty) = &ctx.view_ssa[output];
                    let vty = format_mlir_vector(&out_v.shape, out_v.dtype);
                    let out_idxs = repeated_tokens("%c0", out_v.rank());
                    let res_ssa = if let Some(TileOpAttachment::ElementwiseOp(bin_op)) =
                        ctx.prog.op_attachments.get(&op_idx)
                    {
                        let f32_vty = format_mlir_vector(&out_v.shape, ScalarDType::F32);
                        let a_v = ctx.view_by_id[&inputs[0]];
                        let b_v = ctx.view_by_id[&inputs[1]];
                        let (a_ssa, a_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, inputs[0]);
                        let (b_ssa, b_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, inputs[1]);
                        let va = emit_load_shaped_and_cast(
                            &mut self.out, indent, &mut next_ssa, a_v, &a_ssa, &a_ty, &out_v.shape, ScalarDType::F32,
                        )?;
                        let vb = emit_load_shaped_and_cast(
                            &mut self.out, indent, &mut next_ssa, b_v, &b_ssa, &b_ty, &out_v.shape, ScalarDType::F32,
                        )?;
                        let op_name = match bin_op {
                            ElementwiseBinOp::Add => "arith.addf",
                            ElementwiseBinOp::Sub => "arith.subf",
                            ElementwiseBinOp::Mul => "arith.mulf",
                        };
                        let mut r = next_ssa("ew_bin");
                        let _ = writeln!(self.out, "{indent}{r} = {op_name} {va}, {vb} : {f32_vty}");
                        if out_v.dtype != ScalarDType::F32 {
                            let cvt = scalar_cast_op(ScalarDType::F32, out_v.dtype)?;
                            let c = next_ssa("ew_cvt");
                            let _ = writeln!(self.out, "{indent}{c} = {cvt} {r} : {f32_vty} to {vty}");
                            r = c;
                        }
                        r
                    } else {
                        let (zero_lit, add_op) = numeric_zero_and_add(out_v.dtype, "Elementwise")?;
                        let mut acc_ssa = next_ssa("ew_z");
                        let _ = writeln!(self.out, "{indent}{acc_ssa} = arith.constant dense<{zero_lit}> : {vty}");
                        for inp in inputs {
                            let iv = ctx.view_by_id[inp];
                            let (in_ssa, in_ty) = resolve_view_ssa(&self.consumer_ring_slice, ctx.view_ssa, *inp);
                            let casted = emit_load_shaped_and_cast(
                                &mut self.out, indent, &mut next_ssa, iv, &in_ssa, &in_ty, &out_v.shape, out_v.dtype,
                            )?;
                            let sum = next_ssa("ew_add");
                            let _ = writeln!(self.out, "{indent}{sum} = {add_op} {acc_ssa}, {casted} : {vty}");
                            acc_ssa = sum;
                        }
                        acc_ssa
                    };
                    self.consumer_ring_slice.remove(output);
                    let _ = writeln!(self.out, "{indent}vector.store {res_ssa}, {out_ssa}[{out_idxs}] : {out_ty}, {vty}");
                }
                ScheduleOp::LoopStart { .. } | ScheduleOp::LoopEnd { .. } => {
                    unreachable!("loop ops handled by outer driver");
                }
                ScheduleOp::ProxyFence { .. }
                | ScheduleOp::MaskedStart { .. }
                | ScheduleOp::MaskedEnd { .. }
                | ScheduleOp::TmemAlloc { .. }
                | ScheduleOp::TmemDealloc { .. }
                | ScheduleOp::ClusterPeerRelease { .. } => {
                    unreachable!("rejected by verify_tiled_tpu_program");
                }
            }
            Ok(())
        })();
        self.ssa_counter = ssa_counter;
        res
    }
}

/// Verifies single-tile `schedule` against `target`'s pinned TPU specs and lowers via the unified
/// [`lower_tiled_tpu_schedule`] Mosaic TPU MLIR pipeline.
pub fn lower_verified_tpu_schedule(
    schedule: &KernelSchedule,
    target: TargetSm,
) -> Result<TpuLoweredArtifact, TpuLowerError> {
    if schedule.grid != [1, 1, 1] {
        return Err(TpuVerifyError::InvalidTpuGeometry {
            grid: schedule.grid,
            cluster: schedule.cluster,
            cta_group: schedule.cta_group,
        }
        .into());
    }
    lower_tiled_tpu_schedule(&TiledProgram::single_tile(schedule.clone()), target)
}

/// Verifies `program` (`KernelSchedule` + `GridRemap` + `ViewTileMap`s + `TileOpAttachment`s)
/// against `target`'s pinned TPU specs, shared `ScheduleAccessPlan`, and `validate_tiled_program`,
/// emits OpenXLA Mosaic TPU MLIR (native parallel grid or in-body `scf.for` for `ReduceAdd`,
/// hardware-native `tpu.matmul` transpose fusion, 2-stage `RingCycle` DMA double-buffering,
/// chunked GDN/KDA/SSD recurrences, ragged MoE GEMM, and FlashAttention), audits SSA/DMA pairs,
/// and binds `mlir_blake3`.
pub fn lower_tiled_tpu_schedule(
    program: &TiledProgram,
    target: TargetSm,
) -> Result<TpuLoweredArtifact, TpuLowerError> {
    let verified = verify_tiled_tpu_program(program, target)?;
    let (caps, report, access_plan, tiled_report, view_tails, active) = (
        verified.caps,
        verified.report,
        verified.access_plan,
        verified.tiled_report,
        verified.view_tails,
        verified.active,
    );
    let prog = active.as_ref();
    let schedule = &prog.schedule;
    let mut block_spec = derive_tpu_block_spec_for_program(prog, caps);
    let tile_map_by_id: BTreeMap<BufferId, &ViewTileMap> =
        prog.tile_maps.iter().map(|tm| (tm.view_id, tm)).collect();

    let mut tile_layouts = Vec::with_capacity(schedule.views.len());
    let mut view_by_id: BTreeMap<BufferId, &TensorView> = BTreeMap::new();
    let mut total_tiled_vmem = 0u64;
    for view in &schedule.views {
        require_row_major_layout(view)?;
        view_by_id.insert(view.id, view);
        let tl = derive_tpu_tile_layout(view, caps).map_err(TpuLowerError::Lower)?;
        if !is_smem_scalar_view(view) {
            total_tiled_vmem = total_tiled_vmem.saturating_add(tl.vmem_bytes);
        }
        tile_layouts.push(tl);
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

    for ring in &schedule.rings {
        let stage_bytes = match ring_view_id.get(&ring.id) {
            Some(id) => tile_layouts.iter().find(|tile| tile.view_id == *id)
                .expect("verified ring destination").vmem_bytes,
            None => ring.bytes_per_stage,
        };
        total_tiled_vmem = total_tiled_vmem
            .saturating_add(stage_bytes.saturating_mul(u64::from(ring.stages)));
    }

    let (radd_scratches, radd_extra_vmem) =
        plan_tpu_reduce_add_scratches(prog, &view_by_id, caps).map_err(TpuLowerError::Lower)?;
    total_tiled_vmem = total_tiled_vmem.saturating_add(radd_extra_vmem);

    let (hook_scratches, hook_extra_vmem) =
        plan_hook_scratches(prog, &view_by_id, &tiled_report, caps)?;
    total_tiled_vmem = total_tiled_vmem.saturating_add(hook_extra_vmem);

    let (rg_scratches, rg_extra_vmem) = plan_ragged_gemm_scratches(prog, &view_by_id, caps)?;
    total_tiled_vmem = total_tiled_vmem.saturating_add(rg_extra_vmem);

    // Plan sublane-aligned VMEM scratches for rank-2 `[B, S]` HBM -> 1D `[tile_s]` VMEM loads
    // (`B > 1`, e.g., `q_segment_ids`, `kv_segment_ids`, `starts`) and `<smem>` staging buffers
    // for rank-1 `[N]` HBM -> `<smem> [1]` scalar loads (`N > 1`, e.g., `sinks`, `q_start`).
    let mut batch2d_scratches: BTreeMap<usize, (String, String, u64, u64)> = BTreeMap::new();
    let mut smem1d_scratches: BTreeMap<usize, (String, String)> = BTreeMap::new();
    let mut v5e_tail_scratches: BTreeMap<usize, V5eTailScratch> = BTreeMap::new();
    let mut needs_v5e_serial_tail = false;
    for (op_idx, op) in schedule.ops.iter().enumerate() {
        let ScheduleOp::AsyncCopy { src, dst, ring: None, .. } = op else { continue };
        let sv = view_by_id[src];
        let dv = view_by_id[dst];
        if target == TargetSm::TpuV5e {
            let pair = if sv.space == MemorySpace::Gmem && dv.space == MemorySpace::Vmem {
                Some((*src, sv, dv, false))
            } else if sv.space == MemorySpace::Vmem && dv.space == MemorySpace::Gmem {
                Some((*dst, dv, sv, true))
            } else {
                None
            };
            if let Some((hid, hv, vv, is_store)) = pair
                && hv.rank() == 3
                && hv.shape[0] == 1
                && hv.shape[1] == 1
                && vv.rank() == 1
                && !is_smem_scalar_view(vv)
                && matches!(hv.dtype, ScalarDType::F32 | ScalarDType::I32 | ScalarDType::U32)
                && !radd_scratches.contains_key(&op_idx)
                && let Some(tails) = view_tails.get(&hid)
                && tails.len() == 1
                && tails[0].axis == 2
                && !tails[0].always_tail
                && tails[0].tail_len * u64::from(hv.dtype.bits() / 8) < 512
            {
                let gshape = tiled_report.global_shapes.get(&hid).map_or(hv.shape.as_slice(), Vec::as_slice);
                let h_dim = gshape[1];
                let tlen = tails[0].tail_len;
                let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(hv.dtype));
                let ty = if h_dim > 1 {
                    format!("memref<{h_dim}x{tlen}x{elem}, #tpu.memory_space<smem>>")
                } else {
                    format!("memref<{tlen}x{elem}, #tpu.memory_space<smem>>")
                };
                if is_store && h_dim > 1 {
                    needs_v5e_serial_tail = true;
                }
                v5e_tail_scratches.insert(op_idx, (format!("%v5t_{op_idx}"), ty, tlen, h_dim, tails[0].max_origin));
                continue;
            }
        }
        if sv.space != MemorySpace::Gmem || dv.space != MemorySpace::Vmem {
            continue;
        }
        let gshape = tiled_report
            .global_shapes
            .get(src)
            .map_or(sv.shape.as_slice(), Vec::as_slice);
        if is_smem_scalar_view(dv) && sv.rank() == 1 && gshape[0] > 1 {
            let elem = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(sv.dtype));
            let ty = format!("memref<{}x{elem}, #tpu.memory_space<smem>>", gshape[0]);
            smem1d_scratches.insert(op_idx, (format!("%sm1d_{op_idx}"), ty));
        } else if sv.rank() == 2 && sv.shape[0] == 1 && dv.rank() == 1 && gshape[0] > 1 {
            let sub_b = gshape[0].min(u64::from(caps.vreg_sublanes));
            let sh = vec![sub_b, dv.shape[0]];
            let scratch_v = TensorView::row_major(0, sv.dtype, sh.clone(), &["b", "s"], MemorySpace::Vmem, false);
            let tl = derive_tpu_tile_layout(&scratch_v, caps).map_err(TpuLowerError::Lower)?;
            total_tiled_vmem = total_tiled_vmem.saturating_add(tl.vmem_bytes);
            let ty = format_tpu_memref_shape(&sh, sv.dtype, MemorySpace::Vmem, None)
                .map_err(TpuLowerError::Lower)?;
            batch2d_scratches.insert(op_idx, (format!("%b2d_{op_idx}"), ty, sub_b, gshape[0]));
        }
    }
    if needs_v5e_serial_tail {
        block_spec = crate::layout::derive_tpu_block_spec(schedule, caps);
    }

    if total_tiled_vmem > caps.scoped_vmem_bytes {
        return Err(TpuVerifyError::VmemExceedsLimit {
            needed: total_tiled_vmem,
            limit: caps.scoped_vmem_bytes,
            target,
        }
        .into());
    }

    let mut inputs = Vec::with_capacity(report.num_operands);
    let mut outputs = Vec::with_capacity(report.num_outputs);
    let mut vmem_views: Vec<(BufferId, String, String)> = Vec::new();
    let mut view_ssa: BTreeMap<BufferId, (String, String)> = BTreeMap::new();
    for view in &schedule.views {
        match view.space {
            MemorySpace::Gmem => {
                let gshape = tiled_report
                    .global_shapes
                    .get(&view.id)
                    .map_or(view.shape.as_slice(), Vec::as_slice);
                let ty = format_tpu_memref_shape(gshape, view.dtype, MemorySpace::Gmem, None)
                    .map_err(TpuLowerError::Lower)?;
                let ssa = format!("%hbm_{}", view.id);
                view_ssa.insert(view.id, (ssa, ty));
                let buffers = if view.is_output { &mut outputs } else { &mut inputs };
                buffers.push(HbmBuffer { view_id: view.id, dtype: view.dtype, shape: gshape.to_vec() });
            }
            MemorySpace::Vmem => {
                let ty = if is_smem_scalar_view(view) {
                    format_tpu_smem_scalar(view.dtype)
                } else {
                    format_tpu_memref(view, None).map_err(TpuLowerError::Lower)?
                };
                let ssa = format!("%vmem_{}", view.id);
                view_ssa.insert(view.id, (ssa.clone(), ty.clone()));
                vmem_views.push((view.id, ssa, ty));
            }
            MemorySpace::Smem | MemorySpace::Tmem | MemorySpace::Reg => {
                unreachable!("rejected by verify_tiled_tpu_program");
            }
        }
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
    let mut symbol = String::new();
    for b in schedule.name.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            symbol.push(char::from(b));
        } else {
            let _ = write!(symbol, "\\{b:02X}");
        }
    }
    let _ = writeln!(out, "builtin.module @\"{symbol}\" {{");

    let mut fn_params: Vec<_> = (0..block_spec.launch_bounds.len())
        .map(|axis| format!("%grid{axis}: i32")).collect();
    let mut input_output_aliases = Vec::new();
    for (output, buffer) in outputs.iter().enumerate() {
        if let Some(id) = view_by_id[&buffer.view_id].aliased_input {
            let input = inputs.iter().position(|v| v.view_id == id)
                .ok_or_else(|| TpuLowerError::Lower(format!("missing aliased HBM input {id}")))?;
            input_output_aliases.push((input, output));
        }
    }
    for buffer in inputs.iter().chain(&outputs) {
        let (ssa, ty) = &view_ssa[&buffer.view_id];
        fn_params.push(format!("{ssa}: {ty}"));
    }
    let windows = repeated_tokens("{}", inputs.len() + outputs.len());
    let mut scratch_operands = 0usize;
    for (_, ssa, ty) in &vmem_views {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for (ssa, ty, _, _) in ring_info.values() {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for (ssa, ty, _) in radd_scratches.values() {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for hs in hook_scratches.values() {
        if let Some((ref ssa, ref ty, _)) = hs.primary_vmem {
            fn_params.push(format!("{ssa}: {ty}"));
            scratch_operands += 1;
        }
        if let Some((ref ssa, ref ty, _)) = hs.output_vmem {
            fn_params.push(format!("{ssa}: {ty}"));
            scratch_operands += 1;
        }
        for side in hs.side_scratches.iter().flatten() {
            fn_params.push(format!("{}: {}", side.0, side.1));
            scratch_operands += 1;
        }
    }

    for (ssa, ty, _, _) in batch2d_scratches.values() {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for (ssa, ty) in smem1d_scratches.values() {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }
    for (ssa, ty, _, _, _) in v5e_tail_scratches.values() {
        fn_params.push(format!("{ssa}: {ty}"));
        scratch_operands += 1;
    }

    let mut sem_count = 0usize;
    for rg in rg_scratches.values() {
        for (ssa, ty) in [
            &rg.gs_smem, &rg.cur_smem, &rg.start_smem,
            &rg.lhs_slots[0], &rg.lhs_slots[1], &rg.rhs_slots[0], &rg.rhs_slots[1],
            &rg.acc_vmem, &rg.out_vmem,
        ] {
            fn_params.push(format!("{ssa}: {ty}"));
            scratch_operands += 1;
        }
        for (ssa, ty) in rg.lhs_m_tail.iter().chain(&rg.rhs_m_tail).chain(&rg.out_m_tail) {
            fn_params.push(format!("{ssa}: {ty}"));
            scratch_operands += 1;
        }
        for ss in &rg.side_scratches {
            fn_params.push(format!("{}: {}", ss.ssa, ss.ty));
            scratch_operands += 1;
        }
        for sem in rg.dmas_lhs.iter().chain(&rg.dmas_rhs).chain(std::iter::once(&rg.sync_sem)) {
            fn_params.push(format!("{sem}: {DMA_SEM_TY}"));
            scratch_operands += 1;
            sem_count += 1;
        }
    }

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
    let bounds_attrs: Vec<String> = block_spec
        .launch_bounds
        .iter()
        .map(u32::to_string)
        .collect();

    let _ = writeln!(
        out,
        "  func.func @\"{symbol}\"({}) attributes {{tpu.core_type = #tpu.core_type<tc>, window_params = [{windows}], dimension_semantics = [{}], iteration_bounds = array<i64: {}>, scalar_prefetch = 0 : i64, scratch_operands = {scratch_operands} : i64}} {{",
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

    let mut zeroed_views = BTreeSet::new();
    for (&op_idx, (radd_ssa, radd_ty, radd_shape)) in &radd_scratches {
        if let Some(ScheduleOp::AsyncCopy { dst, .. }) = schedule.ops.get(op_idx)
            && zeroed_views.insert(*dst)
        {
            let dv = view_by_id[dst];
            if radd_shape == &[1] && radd_ty.contains("<smem>") {
                let zs = next_ssa("radd_zs");
                let _ = writeln!(out, "    {zs} = arith.constant 0.0 : f32");
                let _ = writeln!(out, "    memref.store {zs}, {radd_ssa}[%c0] : {radd_ty}");
            } else {
                let vty = format_mlir_vector(radd_shape, dv.dtype);
                let idxs = repeated_tokens("%c0", radd_shape.len());
                let zv = next_ssa("radd_z");
                let _ = writeln!(out, "    {zv} = arith.constant dense<0.0> : {vty}");
                let _ = writeln!(out, "    vector.store {zv}, {radd_ssa}[{idxs}] : {radd_ty}, {vty}");
            }
            let gshape = tiled_report
                .global_shapes
                .get(dst)
                .map_or(dv.shape.as_slice(), Vec::as_slice);
            let (base_ssa, base_ty) = &view_ssa[dst];
            let mut slice_offs = vec!["%c0_i32".to_string(); dv.rank()];
            let mut slice_dims = dv.shape.clone();
            emit_radd_zero_hbm(
                &mut out, 0, &mut next_ssa, 0, dv, gshape, base_ssa, base_ty, radd_ssa, radd_ty, radd_shape,
                &mut slice_offs, &mut slice_dims,
            )?;
        }
    }

    let mut loop_depth = 0usize;
    let mut grid_loop_count = 0usize;
    let native_parallel_grid =
        block_spec.launch_bounds == schedule.grid && schedule.grid != [1, 1, 1];
    let mut raw_grid_i32 = if native_parallel_grid {
        ["%grid0".to_string(), "%grid1".to_string(), "%grid2".to_string()]
    } else {
        ["%c0_i32".to_string(), "%c0_i32".to_string(), "%c0_i32".to_string()]
    };
    if !native_parallel_grid {
        for axis in 0..3 {
            if schedule.grid[axis] > 1 {
                let g_indent = "    ".to_string() + &"  ".repeat(loop_depth);
                let ub = next_ssa("gub");
                let iv = next_ssa("giv");
                let iv32 = next_ssa("gi32");
                let _ = writeln!(out, "{g_indent}{ub} = arith.constant {} : index", schedule.grid[axis]);
                let _ = writeln!(out, "{g_indent}scf.for {iv} = %c0 to {ub} step %c1 {{");
                loop_depth += 1;
                grid_loop_count += 1;
                let body_indent = "    ".to_string() + &"  ".repeat(loop_depth);
                let _ = writeln!(out, "{body_indent}{iv32} = arith.index_cast {iv} : index to i32");
                raw_grid_i32[axis] = iv32;
            }
        }
    }
    let grid_indent = "    ".to_string() + &"  ".repeat(loop_depth);
    let grid_coords = if schedule.grid != [1, 1, 1] || prog.grid_remap != GridRemap::Identity {
        emit_tpu_grid_remap(
            &mut out,
            &grid_indent,
            &mut next_ssa,
            schedule.grid,
            prog.grid_remap,
            raw_grid_i32,
        )
    } else {
        raw_grid_i32
    };

    let emit_ctx = TpuEmitCtx {
        prog,
        access_plan: &access_plan,
        tiled_report: &tiled_report,
        view_by_id: &view_by_id,
        view_ssa: &view_ssa,
        tile_map_by_id: &tile_map_by_id,
        view_tails: &view_tails,
        ring_info: &ring_info,
        sem_slot_ssa: &sem_slot_ssa,
        dma_barriers: &dma_barriers,
        barrier_arrivals: &barrier_arrivals,
        radd_scratches: &radd_scratches,
        hook_scratches: &hook_scratches,
        rg_scratches: &rg_scratches,
        batch2d_scratches: &batch2d_scratches,
        smem1d_scratches: &smem1d_scratches,
        v5e_tail_scratches: &v5e_tail_scratches,
        grid_coords: &grid_coords,
    };
    let mut st = TpuEmitState {
        out,
        ssa_counter,
        loop_ivs: Vec::new(),
        pending_dmas: BTreeMap::new(),
        ring_slot_slices: BTreeMap::new(),
        consumer_ring_slice: BTreeMap::new(),
    };

    let mut op_idx = 0usize;
    while op_idx < schedule.ops.len() {
        let indent = "    ".to_string() + &"  ".repeat(loop_depth);
        match &schedule.ops[op_idx] {
            ScheduleOp::LoopStart { trip_count_hint, .. } => {
                let cur_lp_depth = st.loop_ivs.len();
                if let Some((l_end, trips, prod_range, cons_range)) =
                    try_match_pipelined_ring_loop(prog, op_idx, cur_lp_depth)?
                {
                    let even_trips = (trips / 2) * 2;
                    let has_odd = !trips.is_multiple_of(2);
                    if even_trips > 0 {
                        let ub = st.next_ssa("pub");
                        let c2 = st.next_ssa("p2");
                        let iv0 = st.next_ssa("piv");
                        let _ = writeln!(st.out, "{indent}{ub} = arith.constant {even_trips} : index");
                        let _ = writeln!(st.out, "{indent}{c2} = arith.constant 2 : index");
                        let _ = writeln!(st.out, "{indent}scf.for {iv0} = %c0 to {ub} step {c2} {{");
                        let bi = format!("{indent}  ");
                        let iv1 = st.next_ssa("piv1");
                        let _ = writeln!(st.out, "{bi}{iv1} = arith.addi {iv0}, %c1 : index");
                        // Enqueue slot 0 and slot 1 DMAs back-to-back so both transfers overlap!
                        st.loop_ivs.push((iv0.clone(), trips));
                        for i in prod_range.clone() {
                            st.emit_single_op(&emit_ctx, i, &bi, Some(0))?;
                        }
                        st.loop_ivs.pop();
                        st.loop_ivs.push((iv1.clone(), trips));
                        for i in prod_range.clone() {
                            st.emit_single_op(&emit_ctx, i, &bi, Some(1))?;
                        }
                        st.loop_ivs.pop();
                        // Wait & compute slot 0 while slot 1 DMA completes asynchronously!
                        st.loop_ivs.push((iv0, trips));
                        for i in cons_range.clone() {
                            st.emit_single_op(&emit_ctx, i, &bi, Some(0))?;
                        }
                        st.loop_ivs.pop();
                        // Wait & compute slot 1!
                        st.loop_ivs.push((iv1, trips));
                        for i in cons_range.clone() {
                            st.emit_single_op(&emit_ctx, i, &bi, Some(1))?;
                        }
                        st.loop_ivs.pop();
                        let _ = writeln!(st.out, "{indent}}}");
                    }
                    if has_odd {
                        let iv_last = st.next_ssa("pivl");
                        let _ = writeln!(st.out, "{indent}{iv_last} = arith.constant {even_trips} : index");
                        st.loop_ivs.push((iv_last, trips));
                        for i in prod_range {
                            st.emit_single_op(&emit_ctx, i, &indent, Some(0))?;
                        }
                        for i in cons_range {
                            st.emit_single_op(&emit_ctx, i, &indent, Some(0))?;
                        }
                        st.loop_ivs.pop();
                    }
                    op_idx = l_end + 1;
                    continue;
                }
                let bound = st.next_ssa("ub");
                let iv = st.next_ssa("iv");
                let _ = writeln!(st.out, "{indent}{bound} = arith.constant {trip_count_hint} : index");
                let _ = writeln!(st.out, "{indent}scf.for {iv} = %c0 to {bound} step %c1 {{");
                st.loop_ivs.push((iv, *trip_count_hint));
                loop_depth += 1;
            }
            ScheduleOp::LoopEnd { .. } => {
                st.loop_ivs.pop();
                loop_depth = loop_depth.saturating_sub(1);
                let end_indent = "    ".to_string() + &"  ".repeat(loop_depth);
                let _ = writeln!(st.out, "{end_indent}}}");
            }
            _ => {
                st.emit_single_op(&emit_ctx, op_idx, &indent, None)?;
            }
        }
        op_idx += 1;
    }

    if !st.pending_dmas.is_empty() {
        return Err(TpuLowerError::Lower(format!(
            "unawaited ring DMA transfers at kernel exit: {:?}",
            st.pending_dmas.keys().collect::<Vec<_>>()
        )));
    }

    let mut out = st.out;
    for _ in 0..grid_loop_count {
        loop_depth = loop_depth.saturating_sub(1);
        let end_indent = "    ".to_string() + &"  ".repeat(loop_depth);
        let _ = writeln!(out, "{end_indent}}}");
    }

    let _ = writeln!(out, "    func.return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");

    audit_mosaic_mlir(&out).map_err(TpuLowerError::Audit)?;
    let mlir_blake3 = compute_mlir_blake3(&out);

    Ok(TpuLoweredArtifact {
        inputs,
        outputs,
        input_output_aliases,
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
    use rime_schedule::tile_graph::{DrainMode, GridAxis};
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
            let want_mxu = if matches!(target, TargetSm::TpuV6e | TargetSm::Tpu7x) {
                (256, 256)
            } else {
                (128, 128)
            };
            assert_eq!(art.block_spec.mxu_tile, want_mxu);
            if target == TargetSm::TpuV6e {
                // Independent domain-separated BLAKE3 check (non-circular wire contract).
                let domain = b"dew.mosaic_tpu.mlir.v1";
                let mut h = blake3::Hasher::new();
                h.update(&(domain.len() as u64).to_le_bytes());
                h.update(domain);
                h.update(&(art.mlir_text.len() as u64).to_le_bytes());
                h.update(art.mlir_text.as_bytes());
                assert_eq!(art.mlir_blake3, *h.finalize().as_bytes());
            }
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

    #[test]
    fn lowers_multi_program_tiled_gemm_splitk_and_online_softmax_on_tpu() {
        use rime_schedule::tile_graph::{
            build_tiled_flash_attention_program, build_tiled_gemm_program,
        };

        // 1. Shared device-agnostic `build_tiled_gemm_program` with SwizzleGroup + K-loop on TPU.
        let tiled_gemm = build_tiled_gemm_program(
            "tpu_tiled_bf16_gemm",
            (256, 256, 256),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::SwizzleGroup { group_x: 2 },
            1,
        )
        .expect("build_tiled_gemm_program valid");
        for target in [TargetSm::TpuV5e, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let art = MosaicTpuLowerer
                .lower_tiled(&tiled_gemm, &target)
                .unwrap_or_else(|e| panic!("lower_tiled gemm {target} failed: {e}"));
            assert_eq!(art.block_spec.grid, [2, 2, 1]);
        }

        // 2. Split-K (`split_k = 2`, `DrainMode::ReduceAdd`) on TPU allocates scratch VMEM & emits
        //    deterministic read-modify-write accumulation.
        let splitk_gemm = build_tiled_gemm_program(
            "tpu_splitk_bf16_gemm",
            (256, 256, 256),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::Identity,
            2,
        )
        .expect("splitk build_tiled_gemm_program valid");
        let sk_art = MosaicTpuLowerer
            .lower_tiled(&splitk_gemm, &TargetSm::TpuV6e)
            .expect("lower_tiled split-K on v6e");
        assert_eq!(sk_art.block_spec.grid, [2, 2, 2]);
        assert!(sk_art.vmem_bytes > 0);

        // 3. P0 21550: Ragged-tail HBM overhang lowers with bounded HBM/VMEM DMA slices and
        //    inactive-lane-only zeroing (multi-tile overhang, single-tile overhang, and BF16
        //    RMSNorm 192 rows in 128s), while non-uniform multi-tail strides (`step < overhang`)
        //    remain explicitly refused.
        let odd_gemm = build_tiled_gemm_program(
            "tpu_odd_gemm",
            (200, 256, 256),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::Identity,
            1,
        )
        .expect("odd gemm builds");
        let odd_art = MosaicTpuLowerer
            .lower_tiled(&odd_gemm, &TargetSm::TpuV6e)
            .expect("odd 200x256 GEMM lowers with bounded tail DMA");
        assert_eq!(odd_art.block_spec.grid, [2, 2, 1]);
        assert!(odd_art.mlir_text.contains("scf.if") && odd_art.mlir_text.contains("memref<72x128xbf16"));

        let single_oh_gemm = build_tiled_gemm_program(
            "tpu_single_overhang_gemm",
            (64, 128, 128),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::Identity,
            1,
        )
        .expect("single-tile overhang gemm builds");
        let soh_art = MosaicTpuLowerer
            .lower_tiled(&single_oh_gemm, &TargetSm::TpuV6e)
            .expect("single-tile 64x128 GEMM lowers with static tail DMA");
        assert!(soh_art.mlir_text.contains("memref<64x128xbf16"));

        let mut offset = single_oh_gemm.clone();
        let input = offset.tile_maps.iter_mut().find(|map| map.view_id == 0).unwrap();
        input.global_shape[0] = 96;
        input.mappings.push(rime_schedule::tile_graph::TileDimMap {
            axis: 0, source: TileIndexSource::Const, step: 32,
        });
        let verified = verify_tiled_tpu_program(&offset, TargetSm::TpuV6e).unwrap();
        let tail = verified.view_tails[&0][0];
        assert_eq!((tail.max_origin, tail.tail_len, tail.always_tail), (32, 64, true));
        let mut visits = Vec::new();
        emit_tpu_tail_tree(
            &mut String::new(), "", &mut |s| s.to_owned(), &mut ["base".into()], &[tail], &mut [128],
            &mut |_, _, _, _, dims| { visits.push(dims[0]); Ok(()) },
        ).unwrap();
        assert_eq!(visits, [64]);
        MosaicTpuLowerer.lower_tiled(&offset, &TargetSm::TpuV6e).unwrap();

        let rms_192 = rime_schedule::tile_graph::build_tiled_row_norm_program(
            "tpu_rmsnorm_192_in_128s",
            (192, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            1e-6,
            true,
            false,
            true,
        )
        .expect("BF16 RMSNorm 192x128 builds");
        let rn192_art = MosaicTpuLowerer
            .lower_tiled(&rms_192, &TargetSm::TpuV6e)
            .expect("P0 21550: BF16 RMSNorm 192 rows tiled in 128s must lower cleanly on TPU");
        assert_eq!(rn192_art.block_spec.grid, [2, 1, 1]);
        assert!(rn192_art.mlir_text.contains("memref<64x128xbf16"));
        assert!(rn192_art.mlir_text.contains("memref<64xf32"));

        // Non-uniform multi-tail stride (`step = 32 < overhang = 42` for global=150, tile=128, grid=3)
        // must still be refused explicitly.
        let mut bad_multitail = build_tiled_row_norm_program_for_step_test();
        assert!(matches!(
            MosaicTpuLowerer.lower_tiled(&bad_multitail, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedOp { .. }))
        ));
        let _ = &mut bad_multitail;

        // 4. Multi-program `CausalBandPartition` + 2-tile FlashAttention `OnlineSoftmax` loop via
        //    the exact same device-agnostic builder used by NVIDIA PTX tests.
        let flash_prog = build_tiled_flash_attention_program(
            "tpu_tiled_online_softmax_attn",
            (256, 256, 128),
            (128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::CausalBandPartition {
                group_x: 2,
                longest_first: true,
            },
            1.0,
        )
        .expect("build_tiled_flash_attention_program valid");
        let flash_art = MosaicTpuLowerer
            .lower_tiled(&flash_prog, &TargetSm::TpuV6e)
            .expect("lower_tiled online softmax FlashAttention on v6e");
        assert_eq!(flash_art.block_spec.grid, [2, 1, 1]);
        assert_eq!(flash_art.block_spec.launch_bounds, [2, 1, 1]);
        assert_eq!(flash_art.block_spec.dimension_semantics, vec!["parallel", "parallel", "parallel"]);
        assert_eq!(sk_art.block_spec.launch_bounds, [1, 1, 1]);

        // 5. Direct mapped HBM compute op (bypassing AsyncCopy -> VMEM) and unsupported
        //    ReleaseBeforeStore must be refused explicitly on TPU.
        let direct_hbm_ew = TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "tpu_bad_direct_hbm_ew",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [2, 1, 1],
                1,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![128], &["n"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![128], &["n"], MemorySpace::Gmem, true),
                ],
                vec![ScheduleOp::elementwise(vec![0], 1, 0)],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap { view_id: 0, global_shape: vec![256], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
                ViewTileMap { view_id: 1, global_shape: vec![256], mappings: vec![rime_schedule::tile_graph::TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        };
        assert!(matches!(
            MosaicTpuLowerer.lower_tiled(&direct_hbm_ew, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedMemorySpace { space: MemorySpace::Gmem, .. }))
        ));

        let mut bad_rbs = tiled_gemm;
        bad_rbs.op_attachments.insert(7, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
        assert!(matches!(
            MosaicTpuLowerer.lower_tiled(&bad_rbs, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedOp { op: "DrainMode::ReleaseBeforeStore" }))
        ));

        // 6. Device-agnostic FlashAttention backward (exact FP32 `D = sum_k P * dP` + mask + bias
        //    + transposed `Product`s + loop-indexed `ReduceAdd` `dK`/`dV`) and tiled RMSNorm lower
        //    cleanly across `v5e`, `v5p`, `v6e`, `tpu7x`.
        let masked_attention = |backward| {
            use rime_schedule::tile_graph::{
                build_tiled_flash_attention_bwd_program, build_tiled_flash_attention_masked_program,
            };
            let name = if backward { "tpu_tiled_fa_bwd_fp32_d" } else { "tpu_tiled_fa_fwd_masked_biased" };
            let build = if backward {
                build_tiled_flash_attention_bwd_program
            } else {
                build_tiled_flash_attention_masked_program
            };
            build(
                name, (256, 256, 128), (128, 128), ScalarDType::Bf16, MemorySpace::Vmem, 1,
                GridRemap::CausalBandPartition { group_x: 2, longest_first: true },
                0.088_388_35, true, true,
            ).expect("valid masked attention")
        };
        let fa_bwd = masked_attention(true);
        let fa_fwd_masked = masked_attention(false);
        let rms_norm = rime_schedule::tile_graph::build_tiled_row_norm_program(
            "tpu_tiled_rmsnorm",
            (256, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            1e-6,
            true,
            true,
            true,
        )
        .expect("build_tiled_row_norm_program valid");
        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let bwd_art = MosaicTpuLowerer
                .lower_tiled(&fa_bwd, &target)
                .unwrap_or_else(|e| panic!("FA bwd on {target} failed: {e}"));
            assert_eq!(bwd_art.block_spec.grid, [2, 1, 1]);

            let rn_art = MosaicTpuLowerer
                .lower_tiled(&rms_norm, &target)
                .unwrap_or_else(|e| panic!("RMSNorm on {target} failed: {e}"));
            assert_eq!(rn_art.block_spec.grid, [2, 1, 1]);
        }

        // 7. Device-agnostic tiled RMSNorm backward (`dX` + `ReduceAdd` `dW`) and chunked gated +
        //    linear recurrence forward lower cleanly across `v5e`, `v5p`, `v6e`, `tpu7x`.
        let rms_bwd = rime_schedule::tile_graph::build_tiled_row_norm_bwd_program(
            "tpu_tiled_rmsnorm_bwd",
            (256, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            true,
        )
        .expect("build_tiled_row_norm_bwd_program valid");
        let rec_gated = rime_schedule::tile_graph::build_tiled_chunk_recurrence_fwd_program(
            "tpu_tiled_chunk_rec_gated",
            (256, 128, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            0.088_388_35,
            true,
        )
        .expect("build_tiled_chunk_recurrence_fwd_program gated valid");
        let rec_lin = rime_schedule::tile_graph::build_tiled_chunk_recurrence_fwd_program(
            "tpu_tiled_chunk_rec_linear",
            (256, 128, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            0.088_388_35,
            false,
        )
        .expect("build_tiled_chunk_recurrence_fwd_program linear valid");
        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let rnb_art = MosaicTpuLowerer
                .lower_tiled(&rms_bwd, &target)
                .unwrap_or_else(|e| panic!("RMSNorm bwd on {target} failed: {e}"));
            assert_eq!(rnb_art.block_spec.grid, [2, 1, 1]);

            let rg_art = MosaicTpuLowerer
                .lower_tiled(&rec_gated, &target)
                .unwrap_or_else(|e| panic!("Gated chunk rec on {target} failed: {e}"));
            assert_eq!(rg_art.block_spec.grid, [1, 1, 1]);

            let rl_art = MosaicTpuLowerer
                .lower_tiled(&rec_lin, &target)
                .unwrap_or_else(|e| panic!("Linear chunk rec on {target} failed: {e}"));
            assert_eq!(rl_art.block_spec.grid, [1, 1, 1]);
        }

        // 8. Device-agnostic chunked recurrence backward (`LoopReverse(0)`) & multi-expert MoE
        //    grouped GEMM (`GridAxis::Z` experts + `SwizzleGroup`) across `v5e`/`v5p`/`v6e`/`tpu7x`.
        let rec_fwd_tape = rime_schedule::tile_graph::build_tiled_chunk_recurrence_fwd_with_options(
            "tpu_tiled_chunk_rec_fwd_tape",
            (256, 128, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            0.088_388_35,
            true,
            true,
            true,
        )
        .expect("build_tiled_chunk_recurrence_fwd_with_options valid");
        let rec_bwd = rime_schedule::tile_graph::build_tiled_chunk_recurrence_bwd_program(
            "tpu_tiled_chunk_rec_bwd",
            (256, 128, 128),
            128,
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            0.088_388_35,
            true,
        )
        .expect("build_tiled_chunk_recurrence_bwd_program valid");
        let moe_gmm = rime_schedule::tile_graph::build_tiled_grouped_gemm_program(
            "tpu_tiled_grouped_gemm",
            (4, 256, 256, 256),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::SwizzleGroup { group_x: 2 },
            true,
        )
        .expect("build_tiled_grouped_gemm_program valid");
        let mut moe_gmm_radd = moe_gmm.clone();
        let last_op = moe_gmm_radd.schedule.ops.len() - 1;
        moe_gmm_radd.op_attachments.insert(last_op, TileOpAttachment::Drain(DrainMode::ReduceAdd));
        let gm_radd_art = MosaicTpuLowerer
            .lower_tiled(&moe_gmm_radd, &TargetSm::TpuV6e)
            .expect("3D->2D squeezed ReduceAdd Grouped GEMM lowers cleanly on TPU");
        assert_eq!(gm_radd_art.block_spec.grid, [2, 2, 4]);
        let moe_gmm_irr = rime_schedule::tile_graph::build_tiled_grouped_gemm_program(
            "tpu_tiled_grouped_gemm_irregular",
            (4, 200, 256, 256),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::Identity,
            false,
        )
        .expect("irregular 3D GroupedGemm builds");
        let gmm_irr_art = MosaicTpuLowerer
            .lower_tiled(&moe_gmm_irr, &TargetSm::TpuV6e)
            .expect("P0 21550: irregular 3D GroupedGemm lowers with bounded tail DMA");
        assert!(gmm_irr_art.mlir_text.contains("memref<1x72x128xbf16"));

        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let rt_art = MosaicTpuLowerer
                .lower_tiled(&rec_fwd_tape, &target)
                .unwrap_or_else(|e| panic!("Chunk rec fwd tape on {target} failed: {e}"));
            assert_eq!(rt_art.block_spec.grid, [1, 1, 1]);

            let rb_art = MosaicTpuLowerer
                .lower_tiled(&rec_bwd, &target)
                .unwrap_or_else(|e| panic!("Chunk rec bwd on {target} failed: {e}"));
            assert_eq!(rb_art.block_spec.grid, [1, 1, 1]);

            let gm_art = MosaicTpuLowerer
                .lower_tiled(&moe_gmm, &target)
                .unwrap_or_else(|e| panic!("Grouped GEMM on {target} failed: {e}"));
            assert_eq!(gm_art.block_spec.grid, [2, 2, 4]);

            let ffm_art = MosaicTpuLowerer
                .lower_tiled(&fa_fwd_masked, &target)
                .unwrap_or_else(|e| panic!("Masked/biased FA fwd on {target} failed: {e}"));
            assert_eq!(ffm_art.block_spec.grid, [2, 1, 1]);
        }
    }

    fn build_tiled_row_norm_program_for_step_test() -> TiledProgram {
        use rime_schedule::tile_graph::TileDimMap;
        TiledProgram {
            schedule: KernelSchedule::uniform_single_role(
                "tpu_bad_multitail",
                KernelFamily::Reduction,
                LaunchVariant::Main,
                [3, 1, 1],
                1,
                vec![
                    TensorView::row_major(0, ScalarDType::F32, vec![128], &["n"], MemorySpace::Gmem, false),
                    TensorView::row_major(1, ScalarDType::F32, vec![128], &["n"], MemorySpace::Vmem, false),
                    TensorView::row_major(2, ScalarDType::F32, vec![128], &["n"], MemorySpace::Gmem, true),
                ],
                vec![
                    ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 512, role: 0, multicast_mask: 0 },
                    ScheduleOp::AsyncCopy { src: 1, dst: 2, ring: None, slot: 0, bytes: 512, role: 0, multicast_mask: 0 },
                ],
            ),
            grid_remap: GridRemap::Identity,
            tile_maps: vec![
                ViewTileMap { view_id: 0, global_shape: vec![150], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 32 }] },
                ViewTileMap { view_id: 2, global_shape: vec![384], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 }] },
            ],
            op_attachments: BTreeMap::new(),
            physical_layout: None,
        }
    }

    #[test]
    fn lowers_composed_hooks_and_full_12pt_bhsd_flash_attention_on_tpu() {
        use rime_schedule::hook_ir::{Binary, Builder, Dtype, Index, Unary};
        use rime_schedule::tile_graph::{
            FlashAttentionConfig, SinksKind, build_tiled_bhsd_flash_attention_bwd,
            build_tiled_bhsd_flash_attention_fwd, build_tiled_gemm_program,
        };

        // 1. P0 21575 (XAM-7): Composed GEMM + `with_output_hook` (SiLU + col bias) lowers cleanly.
        let mut hb = Builder::new(1);
        let x = hb.lane(0).unwrap();
        let b = hb.side(Dtype::F32, Index::COL).unwrap();
        let s = hb.unary(Unary::Silu, x).unwrap();
        let y = hb.binary(Binary::Add, s, b).unwrap();
        hb.output(y, Dtype::F32).unwrap();
        let hprog = hb.finish().unwrap();

        let mut gemm_hook = build_tiled_gemm_program(
            "tpu_gemm_silu_bias_hook",
            (192, 128, 128),
            (128, 128, 128),
            ScalarDType::Bf16,
            MemorySpace::Vmem,
            1,
            GridRemap::Identity,
            1,
        )
        .expect("ragged GEMM builds");
        let bias_id = gemm_hook.schedule.views.len() as BufferId;
        gemm_hook.schedule.views.push(TensorView::row_major(
            bias_id,
            ScalarDType::F32,
            vec![128],
            &["n"],
            MemorySpace::Gmem,
            false,
        ));
        let composed = gemm_hook
            .with_output_hook(2, &[bias_id], hprog.canonical())
            .expect("with_output_hook valid");
        let hook_art = MosaicTpuLowerer
            .lower_tiled(&composed, &TargetSm::TpuV6e)
            .expect("P0 21575: composed GEMM + Hook lowers on TPU");
        assert_eq!(hook_art.inputs.len(), 3);
        assert_eq!(hook_art.outputs.len(), 1);
        assert_eq!(hook_art.outputs[0].shape, vec![192, 128]);
        assert_eq!(hook_art.outputs[0].dtype, ScalarDType::F32);

        // 1b. Hook side indexing witnesses:
        //     - `Part(1/2)` on rows=192 tiled in 128s (`side_extent=384` divisible by 128): must
        //       bound tail DMA by per-part logical extent `192` (`64`-row tail branch) rather than
        //       the full `384`-row concatenation (which would read past `384` at `192 + 128`).
        //     - Column `Slots(128)` with `Entry(3)` + matrix `[Block(1), Slots(4)]` (`Entry(2)`) +
        //       matrix `[Slots(4), Block(1)]` (`Entry(1)`): each extracts its single slot rather
        //       than returning all slots.
        {
            use rime_schedule::hook_ir::Axis;
            let mut hb2 = Builder::new(1);
            let x0 = hb2.lane(0).unwrap();
            let s_part = hb2
                .side(Dtype::F32, Index { group: false, row: Axis::Part { at: 1, count: 2 }, col: Axis::Block(1) })
                .unwrap();
            let s_cslots = hb2
                .declare(Dtype::F32, Index { group: false, row: Axis::Broadcast, col: Axis::Slots(128) })
                .unwrap();
            let e_c3 = hb2.entry(s_cslots, 3).unwrap();
            let s_rmat = hb2
                .declare(Dtype::F32, Index { group: false, row: Axis::Block(1), col: Axis::Slots(4) })
                .unwrap();
            let e_r2 = hb2.entry(s_rmat, 2).unwrap();
            let s_cmat = hb2
                .declare(Dtype::F32, Index { group: false, row: Axis::Slots(4), col: Axis::Block(1) })
                .unwrap();
            let e_c1 = hb2.entry(s_cmat, 1).unwrap();
            let t1 = hb2.binary(Binary::Add, x0, s_part).unwrap();
            let t2 = hb2.binary(Binary::Add, t1, e_c3).unwrap();
            let t3 = hb2.binary(Binary::Add, t2, e_r2).unwrap();
            let t4 = hb2.binary(Binary::Add, t3, e_c1).unwrap();
            hb2.output(t4, Dtype::F32).unwrap();
            let hp2 = hb2.finish().unwrap();

            let mut base2 = build_tiled_gemm_program(
                "tpu_hook_part_and_slots",
                (192, 128, 128),
                (128, 128, 128),
                ScalarDType::Bf16,
                MemorySpace::Vmem,
                1,
                GridRemap::Identity,
                1,
            )
            .unwrap();
            let add_side = |p: &mut TiledProgram, shape: Vec<u64>| -> BufferId {
                let id = p.schedule.views.len() as BufferId;
                let dims = vec!["d"; shape.len()];
                p.schedule.views.push(TensorView::row_major(
                    id, ScalarDType::F32, shape, &dims, MemorySpace::Gmem, false,
                ));
                id
            };
            let id_part = add_side(&mut base2, vec![384, 128]);
            let id_cslots = add_side(&mut base2, vec![128]);
            let id_rmat = add_side(&mut base2, vec![192, 4]);
            let id_cmat = add_side(&mut base2, vec![4, 128]);
            let composed2 = base2
                .with_output_hook(2, &[id_part, id_cslots, id_rmat, id_cmat], hp2.canonical())
                .unwrap();
            let art2 = MosaicTpuLowerer
                .lower_tiled(&composed2, &TargetSm::TpuV6e)
                .expect("Part(1/2) + col/matrix Slots hook lowers on TPU");
            assert_eq!(art2.inputs.len(), 6);
            // Parse constant/addi defs and `tpu.memref_slice` offset operands so we verify exact
            // DMA offsets rather than only memref types.
            let mut const_i32: BTreeMap<String, i32> = BTreeMap::new();
            let mut addi_rhs: BTreeMap<String, (String, String)> = BTreeMap::new();
            let mut slices: Vec<(String, Vec<String>, String)> = Vec::new();
            let mut cmp_ule_64: Vec<String> = Vec::new();
            for raw_line in art2.mlir_text.lines() {
                let line = raw_line.trim();
                if let Some((lhs, rhs)) = line.split_once(" = arith.constant ")
                    && let Some(num) = rhs.strip_suffix(" : i32")
                    && let Ok(v) = num.parse::<i32>()
                {
                    const_i32.insert(lhs.to_string(), v);
                } else if let Some((lhs, rhs)) = line.split_once(" = arith.addi ")
                    && let Some(ops) = rhs.strip_suffix(" : i32")
                    && let Some((a, b)) = ops.split_once(", ")
                {
                    addi_rhs.insert(lhs.to_string(), (a.to_string(), b.to_string()));
                } else if let Some((_, rhs)) = line.split_once(" = arith.cmpi ule, ")
                    && let Some(ops) = rhs.strip_suffix(" : i32")
                    && let Some((a, b)) = ops.split_once(", ")
                    && const_i32.get(b) == Some(&64)
                {
                    cmp_ule_64.push(a.to_string());
                } else if let Some((_, rhs)) = line.split_once(" = tpu.memref_slice ")
                    && let Some((head, ty_part)) = rhs.split_once(" : ")
                    && let Some((base, idx_rest)) = head.split_once('[')
                    && let Some(idxs) = idx_rest.strip_suffix(']')
                {
                    let offs = idxs.split(", ").map(str::to_string).collect::<Vec<_>>();
                    slices.push((base.to_string(), offs, ty_part.to_string()));
                }
            }
            // Part(1/2) on 192 rows: row slice offset must be `addi(192, r_off)` where the
            // logical origin `r_off` (NOT physical `192 + r_off`) is compared `<= 64`, and the
            // tail slice reads `64x128` inside `384x128`.
            let part_tail = slices
                .iter()
                .find(|(_, _, ty)| ty.contains("memref<384x128xf32") && ty.contains("-> memref<64x128xf32"))
                .expect("Part(1/2) must emit bounded 64x128 tail slice inside 384x128");
            let (base_ssa, logical_r_ssa) = addi_rhs
                .get(&part_tail.1[0])
                .expect("Part(1/2) row offset must be addi(part_base, logical_r_off)");
            assert_eq!(const_i32.get(base_ssa), Some(&192));
            assert!(
                cmp_ule_64.contains(logical_r_ssa),
                "Part(1/2) tail predicate must compare per-part logical {logical_r_ssa} <= 64, saw {cmp_ule_64:?}"
            );
            // Col Slots(128) Entry(3): slices 1 scalar element at exact offset 3.
            let cslot_sl = slices
                .iter()
                .find(|(_, _, ty)| ty.contains("memref<128xf32") && ty.contains("-> memref<1xf32"))
                .expect("col Slots(128) Entry(3) must slice 1 scalar element");
            assert_eq!(const_i32.get(&cslot_sl.1[0]), Some(&3));
            // Matrix [192, 4] Entry(2): tail slice [logical_r_off, 2] of shape 64x1.
            let rmat_sl = slices
                .iter()
                .find(|(_, _, ty)| ty.contains("memref<192x4xf32") && ty.contains("-> memref<64x1xf32"))
                .expect("matrix [192, 4] Entry(2) must emit 64x1 tail slice");
            assert_eq!(const_i32.get(&rmat_sl.1[1]), Some(&2));
            assert!(cmp_ule_64.contains(&rmat_sl.1[0]));
            // Matrix [4, 128] Entry(1): slices row offset 1 of shape 1x128.
            let cmat_sl = slices
                .iter()
                .find(|(_, _, ty)| ty.contains("memref<4x128xf32") && ty.contains("-> memref<1x128xf32"))
                .expect("matrix [4, 128] Entry(1) must slice row 1");
            assert_eq!(const_i32.get(&cmat_sl.1[0]), Some(&1));

            // 1c. Canonical shift >= 32 -> 0, saturating f32 -> u32, and primary U32 lane check.
            use rime_schedule::hook_ir::{Bits, Convert};
            let build_hook_gemm = |name: &str| {
                build_tiled_gemm_program(
                    name,
                    (128, 128, 128),
                    (128, 128, 128),
                    ScalarDType::Bf16,
                    MemorySpace::Vmem,
                    1,
                    GridRemap::Identity,
                    1,
                )
                .unwrap()
            };
            let mut hb_bits = Builder::new(1);
            let lx = hb_bits.lane(0).unwrap();
            let u = hb_bits.convert(Convert::ToU32, lx).unwrap();
            let sh = hb_bits.integer(33).unwrap();
            let shifted = hb_bits.bits(Bits::Shr, u, sh).unwrap();
            let back = hb_bits.convert(Convert::ToF32, shifted).unwrap();
            hb_bits.output(back, Dtype::F32).unwrap();
            let hp_bits = hb_bits.finish().unwrap();
            let comp_bits = build_hook_gemm("tpu_hook_sat_shift")
                .with_output_hook(2, &[], hp_bits.canonical())
                .unwrap();
            let art_bits = MosaicTpuLowerer
                .lower_tiled(&comp_bits, &TargetSm::TpuV6e)
                .expect("guarded shift + saturating ToU32 lowers on TPU");
            // Follow SSA def-use edges back from `arith.fptoui` and `arith.shrui` without pinning
            // SSA names, verifying every guard bound (`0.0`, `2^32`, `u32::MAX`, `31`, `32`, `0`).
            let defs: std::collections::BTreeMap<&str, &str> = art_bits
                .mlir_text
                .lines()
                .filter_map(|l| {
                    let (lhs, rhs) = l.trim().split_once(" = ")?;
                    Some((lhs.trim(), rhs.trim()))
                })
                .collect();
            fn rhs_operands<'a>(rhs: &'a str, op: &str) -> Vec<&'a str> {
                let rest = rhs
                    .strip_prefix(op)
                    .unwrap_or_else(|| panic!("expected `{op}` in `{rhs}`"))
                    .split(" : ")
                    .next()
                    .unwrap_or("");
                rest.split(',').map(str::trim).filter(|s| !s.is_empty()).collect()
            }
            // 1. Saturating `ToU32`: `fptoui` reads clamped select, post-select saturates `>= 2^32`.
            let (&raw_ssa, &fptoui_rhs) = defs
                .iter()
                .find(|(_, rhs)| rhs.starts_with("arith.fptoui "))
                .expect("fptoui emitted");
            let clamp_ssa = rhs_operands(fptoui_rhs, "arith.fptoui ")[0];
            let clamp_ops = rhs_operands(defs[clamp_ssa], "arith.select ");
            let (in_rng_u, x_ssa, zero_f_ssa) = (clamp_ops[0], clamp_ops[1], clamp_ops[2]);
            assert!(defs[zero_f_ssa].starts_with("arith.constant dense<0.000000e+00>"));
            let range_ops = rhs_operands(defs[in_rng_u], "arith.andi ");
            let pos_ops = rhs_operands(defs[range_ops[0]], "arith.cmpf ogt, ");
            assert_eq!((pos_ops[0], pos_ops[1]), (x_ssa, zero_f_ssa));
            let lt_ops = rhs_operands(defs[range_ops[1]], "arith.cmpf olt, ");
            let lim_ssa = lt_ops[1];
            assert_eq!(lt_ops[0], x_ssa);
            assert!(defs[lim_ssa].starts_with("arith.constant dense<4.294967296e+09>"));
            let (&sat_ssa, &sat_rhs) = defs
                .iter()
                .find(|(_, rhs)| {
                    rhs.starts_with("arith.select ")
                        && rhs_operands(rhs, "arith.select ").get(2) == Some(&raw_ssa)
                })
                .expect("saturating select consumes fptoui output");
            let sat_ops = rhs_operands(sat_rhs, "arith.select ");
            let ge_ops = rhs_operands(defs[sat_ops[0]], "arith.cmpf oge, ");
            assert_eq!((ge_ops[0], ge_ops[1]), (x_ssa, lim_ssa));
            assert!(defs[sat_ops[1]].starts_with("arith.constant dense<-1>"));

            // 2. Guarded `Shr`: `shrui` consumes saturated `ToU32`, masks shift by `31`, and
            // outer `select` zeroes shifts `>= 32`.
            let (&shifted_ssa, &shrui_rhs) = defs
                .iter()
                .find(|(_, rhs)| rhs.starts_with("arith.shrui "))
                .expect("shrui emitted");
            let shrui_ops = rhs_operands(shrui_rhs, "arith.shrui ");
            assert_eq!(shrui_ops[0], sat_ssa);
            let mask_ops = rhs_operands(defs[shrui_ops[1]], "arith.andi ");
            let (sh_in_ssa, c31_ssa) = (mask_ops[0], mask_ops[1]);
            assert!(defs[c31_ssa].starts_with("arith.constant dense<31>"));
            let (&_sh_sel_ssa, &sh_sel_rhs) = defs
                .iter()
                .find(|(_, rhs)| {
                    rhs.starts_with("arith.select ")
                        && rhs_operands(rhs, "arith.select ").get(1) == Some(&shifted_ssa)
                })
                .expect("shift guard select consumes shrui output");
            let sh_sel_ops = rhs_operands(sh_sel_rhs, "arith.select ");
            let ult_ops = rhs_operands(defs[sh_sel_ops[0]], "arith.cmpi ult, ");
            assert_eq!(ult_ops[0], sh_in_ssa);
            assert!(defs[ult_ops[1]].starts_with("arith.constant dense<32>"));
            assert!(defs[sh_sel_ops[2]].starts_with("arith.constant dense<0>"));

            // Primary input dtype mismatch: F32 input feeding a U32-kind lane must be refused.
            let mut hb_u32 = Builder::with_lanes(&[rime_schedule::hook_ir::Kind::U32]).unwrap();
            let lu = hb_u32.lane(0).unwrap();
            let lf = hb_u32.convert(Convert::ToF32, lu).unwrap();
            hb_u32.output(lf, Dtype::F32).unwrap();
            let hp_u32 = hb_u32.finish().unwrap();
            let bad_comp = build_hook_gemm("tpu_hook_bad_u32_lane")
                .with_output_hook(2, &[], hp_u32.canonical())
                .unwrap();
            assert!(
                matches!(
                    MosaicTpuLowerer.lower_tiled(&bad_comp, &TargetSm::TpuV6e),
                    Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedDtype { .. }))
                ),
                "F32 primary input into U32 hook lane must be rejected"
            );
        }

        // 2. Full 12-point BHSD FlashAttention fwd + bwd across TPU SKUs (GQA 4:2, softcap,
        //    broadcast bias + dBias, PerHead & PerQuery sinks + dSinks, causal + q_start,
        //    sliding window, segment_ids doc-0, I8 dense mask, ragged Sq=192 Skv=160).
        for sinks in [SinksKind::PerHead, SinksKind::PerQuery] {
            let cfg = FlashAttentionConfig {
                batch: 2,
                num_q_heads: 4,
                num_kv_heads: 2,
                seq_q: 192,
                seq_kv: 160,
                head_dim: 128,
                tile_q: 128,
                tile_kv: 128,
                io_dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::Bf16,
                scale_bits: 0.088_388_35f32.to_bits(),
                softcap_bits: 30.0f32.to_bits(),
                causal: true,
                window_left: Some(63),
                window_right: Some(0),
                bias: Some((1, 4, ScalarDType::Bf16)),
                mask: Some((2, 1, ScalarDType::I8)),
                sinks,
                has_segment_ids: true,
                has_q_start: true,
                lse_log2: sinks == SinksKind::PerHead,
            };
            let fwd = build_tiled_bhsd_flash_attention_fwd(
                "tpu_bhsd_fa_12pt_fwd",
                cfg,
                MemorySpace::Vmem,
                1,
                GridRemap::CausalBandPartition { group_x: 2, longest_first: true },
            )
            .expect("12pt BHSD FA fwd builds");
            let bwd = build_tiled_bhsd_flash_attention_bwd(
                "tpu_bhsd_fa_12pt_bwd",
                cfg,
                MemorySpace::Vmem,
                1,
                GridRemap::Identity,
            )
            .expect("12pt BHSD FA bwd builds");
            for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
                let fa = MosaicTpuLowerer
                    .lower_tiled(&fwd, &target)
                    .unwrap_or_else(|e| panic!("12pt BHSD FA fwd ({sinks:?}) on {target} failed: {e}"));
                assert_eq!(fa.inputs.len(), 9);
                assert_eq!(fa.outputs.len(), 2);
                assert_eq!(fa.outputs[0].shape, vec![2, 4, 192, 128]);
                assert_eq!(fa.outputs[0].dtype, ScalarDType::Bf16);
                assert_eq!(fa.outputs[1].shape, vec![2, 4, 192]);

                let fb = MosaicTpuLowerer
                    .lower_tiled(&bwd, &target)
                    .unwrap_or_else(|e| panic!("12pt BHSD FA bwd ({sinks:?}) on {target} failed: {e}"));
                assert_eq!(fb.inputs.len(), 11);
                assert_eq!(fb.outputs.len(), 5);
                assert_eq!(fb.outputs[0].shape, vec![2, 4, 192, 128]); // dQ
                assert_eq!(fb.outputs[1].shape, vec![2, 2, 160, 128]); // dK (GQA summed)
                assert_eq!(fb.outputs[2].shape, vec![2, 2, 160, 128]); // dV (GQA summed)
                assert_eq!(fb.outputs[3].shape, vec![1, 4, 192, 160]); // dBias (broadcast summed)
                if sinks == SinksKind::PerHead {
                    assert_eq!(fb.outputs[4].shape, vec![4]);
                } else {
                    assert_eq!(fb.outputs[4].shape, vec![2, 4, 192]);
                }
            }
        }

        // 3. Single-token decode (`Sq = 1`, `Skv = 128`) verifies unambiguous unit-squeeze on `[1, 1, 1, D]`.
        let dec_cfg = FlashAttentionConfig {
            batch: 2,
            num_q_heads: 4,
            num_kv_heads: 1,
            seq_q: 1,
            seq_kv: 128,
            head_dim: 64,
            tile_q: 128,
            tile_kv: 128,
            io_dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            scale_bits: 0.125f32.to_bits(),
            softcap_bits: 0,
            causal: true,
            window_left: Some(63),
            window_right: Some(0),
            bias: None,
            mask: None,
            sinks: SinksKind::PerHead,
            has_segment_ids: false,
            has_q_start: true,
            lse_log2: false,
        };
        let dec_fwd = build_tiled_bhsd_flash_attention_fwd(
            "tpu_bhsd_decode_sq1", dec_cfg, MemorySpace::Vmem, 1, GridRemap::Identity,
        ).expect("decode Sq=1 builds");
        let dec_art = MosaicTpuLowerer
            .lower_tiled(&dec_fwd, &TargetSm::TpuV6e)
            .expect("decode Sq=1 lowers cleanly on TPU");
        assert_eq!(dec_art.outputs[0].shape, vec![2, 4, 1, 64]);
        assert_eq!(dec_art.outputs[0].dtype, ScalarDType::Bf16);
        assert!(!dec_art.mlir_text.contains("vector.step"), "TPU MLIR must never emit vector.step");

        // 3b. Bias-only 384×384 auto-tiled (tile_q=256 ragged tail) causal & non-causal in F32 &
        //     BF16 across v5e & v6e: must lower via 2D `tpu.iota` with ZERO `vector.step`.
        for target in [TargetSm::TpuV5e, TargetSm::TpuV6e] {
            for dtype in [ScalarDType::F32, ScalarDType::Bf16] {
                for causal in [false, true] {
                    let mut bcfg = FlashAttentionConfig {
                        batch: 2, num_q_heads: 4, num_kv_heads: 4, seq_q: 384, seq_kv: 384,
                        head_dim: 128, tile_q: 0, tile_kv: 0, io_dtype: dtype, out_dtype: dtype,
                        scale_bits: (1.0f32 / 128.0f32.sqrt()).to_bits(), softcap_bits: 0, causal,
                        window_left: None, window_right: None, bias: Some((2, 4, dtype)),
                        mask: None, sinks: SinksKind::None, has_segment_ids: false,
                        has_q_start: false, lse_log2: false,
                    };
                    let (tq, tk) = crate::layout::plan_tpu_bhsd_flash_attention_tiles(bcfg, false, target).unwrap();
                    bcfg.tile_q = tq;
                    bcfg.tile_kv = tk;
                    let bp = build_tiled_bhsd_flash_attention_fwd(
                        "tpu_bias_only_384", bcfg, MemorySpace::Vmem, 1, GridRemap::Identity,
                    ).unwrap();
                    let ba = MosaicTpuLowerer.lower_tiled(&bp, &target).unwrap();
                    assert!(
                        !ba.mlir_text.contains("vector.step"),
                        "bias-only 384x384 ({target:?}, {dtype:?}, causal={causal}) emitted vector.step"
                    );
                }
            }
        }

        // 4. Segmented BHSD FlashAttention fwd + bwd (`tile_q=128 != tile_kv=64`, `seq_kv=256` with
        //    Pass-2 reload): derive staged `q_s`/`do_s`/`k_s`/`v_s` and exact `q_seg_s`/`kv_seg_s`
        //    directly from HBM input slots (not from `ZeroMaskedRows`), verify the exact mask memref
        //    feeding `arith.cmpi ne`, invalidate on `tpu.enqueue_dma` reloads, and check sanitization
        //    state at the moment of `vector.load` rather than at `tpu.matmul`.
        let seg_cfg = FlashAttentionConfig {
            batch: 1, num_q_heads: 2, num_kv_heads: 2, seq_q: 128, seq_kv: 256, head_dim: 64,
            tile_q: 128, tile_kv: 64, io_dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16,
            scale_bits: 0.125f32.to_bits(), softcap_bits: 0, causal: false,
            window_left: None, window_right: None, bias: None, mask: None,
            sinks: SinksKind::None, has_segment_ids: true, has_q_start: false, lse_log2: false,
        };
        let seg_fwd = build_tiled_bhsd_flash_attention_fwd("tpu_bhsd_doc0_fwd", seg_cfg, MemorySpace::Vmem, 1, GridRemap::Identity).unwrap();
        let seg_bwd = build_tiled_bhsd_flash_attention_bwd("tpu_bhsd_doc0_bwd", seg_cfg, MemorySpace::Vmem, 1, GridRemap::Identity).unwrap();
        let assert_doc0_sanitized_before_loads = |prog: &TiledProgram, mlir: &str, q_inputs: &[u32], kv_inputs: &[u32], q_seg_g: u32, kv_seg_g: u32, tag: &str| {
            let mut staged_of_gmem: BTreeMap<u32, u32> = BTreeMap::new();
            for op in &prog.schedule.ops {
                if let ScheduleOp::AsyncCopy { src, dst, .. } = *op
                    && prog.schedule.views.iter().any(|v| v.id == src && v.space == MemorySpace::Gmem && !v.is_output)
                {
                    staged_of_gmem.insert(src, dst);
                }
            }
            let q_seg_mem = format!("%vmem_{}", staged_of_gmem[&q_seg_g]);
            let kv_seg_mem = format!("%vmem_{}", staged_of_gmem[&kv_seg_g]);
            let mut want_mask_by_mem: BTreeMap<String, String> = BTreeMap::new();
            for &g in q_inputs {
                want_mask_by_mem.insert(format!("%vmem_{}", staged_of_gmem[&g]), q_seg_mem.clone());
            }
            for &g in kv_inputs {
                want_mask_by_mem.insert(format!("%vmem_{}", staged_of_gmem[&g]), kv_seg_mem.clone());
            }

            let mut defs: BTreeMap<&str, &str> = BTreeMap::new();
            let mut sanitized_vmem: BTreeSet<String> = BTreeSet::new();
            let mut checked_loads: BTreeMap<String, usize> = BTreeMap::new();
            // Maps SSA value -> (source VMEM memref, whether that memref was sanitized AT load time).
            let mut load_info: BTreeMap<&str, (String, bool)> = BTreeMap::new();
            for raw_line in mlir.lines() {
                let line = raw_line.trim();
                if let Some((lhs, rhs)) = line.split_once(" = ") {
                    let lhs = lhs.trim();
                    let rhs = rhs.trim();
                    defs.insert(lhs, rhs);
                    if let Some(rest) = rhs.strip_prefix("vector.load ").or_else(|| rhs.strip_prefix("memref.load "))
                        && let Some((mem, _)) = rest.split_once('[')
                    {
                        let mem = mem.trim().to_string();
                        let is_clean = sanitized_vmem.contains(&mem);
                        load_info.insert(lhs, (mem, is_clean));
                    } else if let Some(rest) = rhs.strip_prefix("vector.broadcast ")
                        && let Some((src, _)) = rest.split_once(" : ")
                        && let Some(info) = load_info.get(src.trim()).cloned()
                    {
                        load_info.insert(lhs, info);
                    } else if let Some(rest) = rhs.strip_prefix("vector.transpose ")
                        && let Some((src, _)) = rest.split_once(',')
                        && let Some(info) = load_info.get(src.trim()).cloned()
                    {
                        load_info.insert(lhs, info);
                    } else if let Some(rest) = rhs.strip_prefix("tpu.matmul ") {
                        let args: Vec<&str> = rest.split('<').next().unwrap_or("").split(',').map(str::trim).collect();
                        for op in &args[..2] {
                            if let Some((mem, was_clean_at_load)) = load_info.get(op)
                                && want_mask_by_mem.contains_key(mem)
                            {
                                assert!(
                                    *was_clean_at_load,
                                    "{tag}: tpu.matmul consumes {op} loaded from unsanitized {mem}"
                                );
                                *checked_loads.entry(mem.clone()).or_default() += 1;
                            }
                        }
                    }
                } else if let Some(rest) = line.strip_prefix("vector.store ") {
                    let before_ty = rest.split(" : ").next().unwrap_or("");
                    if let Some((val_ssa, dst_part)) = before_ty.split_once(", ")
                        && let Some((mem, _)) = dst_part.split_once('[')
                    {
                        let mem = mem.trim();
                        if let Some(expected_mask_mem) = want_mask_by_mem.get(mem)
                            && let Some(sel_rhs) = defs.get(val_ssa.trim()).and_then(|r| r.strip_prefix("arith.select "))
                        {
                            let ops: Vec<&str> = sel_rhs.split(" : ").next().unwrap_or("").split(',').map(str::trim).collect();
                            let cmp_rhs = defs.get(ops[0]).and_then(|r| r.strip_prefix("arith.cmpi ne, "));
                            let zero_rhs = defs.get(ops[2]).copied().unwrap_or("");
                            let raw_mem = load_info.get(ops[1]).map(|(m, _)| m.as_str());
                            if let Some(cmp_r) = cmp_rhs {
                                let cmp_ops: Vec<&str> = cmp_r.split(" : ").next().unwrap_or("").split(',').map(str::trim).collect();
                                let seg_sc = defs.get(cmp_ops[0])
                                    .and_then(|r| r.strip_prefix("vector.broadcast "))
                                    .and_then(|r| r.split(" : ").next())
                                    .and_then(|s| defs.get(s.trim()))
                                    .and_then(|r| r.strip_prefix("vector.shape_cast "))
                                    .and_then(|r| r.split(" : ").next())
                                    .map(str::trim);
                                let mask_mem = seg_sc.and_then(|s| load_info.get(s)).map(|(m, _)| m.as_str());
                                let z_i32 = defs.get(cmp_ops[1]).copied().unwrap_or("");
                                if raw_mem == Some(mem)
                                    && mask_mem == Some(expected_mask_mem.as_str())
                                    && zero_rhs.starts_with("arith.constant dense<0.0>")
                                    && z_i32.starts_with("arith.constant dense<0>")
                                {
                                    sanitized_vmem.insert(mem.to_string());
                                }
                            }
                        }
                    }
                } else if line.starts_with("tpu.enqueue_dma ")
                    && line.contains("target(%vmem_")
                    && let Some(after) = line.split("target(").nth(1)
                    && let Some((mem, _)) = after.split_once(' ')
                {
                    sanitized_vmem.remove(mem.trim());
                }
            }
            let expected_keys: BTreeSet<String> = want_mask_by_mem.keys().cloned().collect();
            let got_keys: BTreeSet<String> = checked_loads.keys().cloned().collect();
            assert_eq!(got_keys, expected_keys, "{tag}: every staged Q/dO/K/V must be loaded after exact-mask sanitization");
            if tag == "bhsd_doc0_bwd" {
                // K and V are reloaded in Pass 2 and consumed across Pass 1 + Pass 2 matmuls.
                for &g in kv_inputs {
                    let km = format!("%vmem_{}", staged_of_gmem[&g]);
                    assert!(checked_loads[&km] >= 2, "{tag}: {km} must be sanitized across both passes");
                }
            }
        };
        let sf_art = MosaicTpuLowerer.lower_tiled(&seg_fwd, &TargetSm::TpuV6e).unwrap();
        let sb_art = MosaicTpuLowerer.lower_tiled(&seg_bwd, &TargetSm::TpuV6e).unwrap();
        assert_doc0_sanitized_before_loads(&seg_fwd, &sf_art.mlir_text, &[0], &[1, 2], 3, 4, "bhsd_doc0_fwd");
        assert_doc0_sanitized_before_loads(&seg_bwd, &sb_art.mlir_text, &[0, 3], &[1, 2], 5, 6, "bhsd_doc0_bwd");

        // 5. Scalar decode (`Sq=1`, `tile_q=1`, `has_segment_ids=true`) for BOTH fwd AND bwd:
        //    `[1]` views (`q_seg`, `q_start`, `m`/`l`/`lse`, and bwd `D`/`vis` ScanSteps) live in
        //    TPU `<smem>`, so zero `vector.load` or `vector.store` may ever target `<smem>`.
        let dec_seg_cfg = FlashAttentionConfig {
            batch: 1, num_q_heads: 2, num_kv_heads: 1, seq_q: 1, seq_kv: 128, head_dim: 64,
            tile_q: 1, tile_kv: 128, io_dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16,
            scale_bits: 0.125f32.to_bits(), softcap_bits: 0, causal: true,
            window_left: None, window_right: None, bias: None, mask: None,
            sinks: SinksKind::None, has_segment_ids: true, has_q_start: true, lse_log2: false,
        };
        let dec_seg_fwd = build_tiled_bhsd_flash_attention_fwd(
            "tpu_bhsd_decode_sq1_seg_fwd", dec_seg_cfg, MemorySpace::Vmem, 1, GridRemap::Identity,
        ).unwrap();
        let dec_seg_bwd = build_tiled_bhsd_flash_attention_bwd(
            "tpu_bhsd_decode_sq1_seg_bwd", dec_seg_cfg, MemorySpace::Vmem, 1, GridRemap::Identity,
        ).unwrap();
        let dec_seg_fwd_art = MosaicTpuLowerer.lower_tiled(&dec_seg_fwd, &TargetSm::TpuV6e).unwrap();
        let dec_seg_bwd_art = MosaicTpuLowerer.lower_tiled(&dec_seg_bwd, &TargetSm::TpuV6e).unwrap();
        assert_eq!(dec_seg_fwd_art.outputs[0].shape, vec![1, 2, 1, 64]);
        assert_eq!(dec_seg_bwd_art.outputs[0].shape, vec![1, 2, 1, 64]);
        assert_doc0_sanitized_before_loads(&dec_seg_fwd, &dec_seg_fwd_art.mlir_text, &[0], &[1, 2], 3, 4, "bhsd_doc0_dec_sq1_fwd");
        assert_doc0_sanitized_before_loads(&dec_seg_bwd, &dec_seg_bwd_art.mlir_text, &[0, 3], &[1, 2], 5, 6, "bhsd_doc0_dec_sq1_bwd");
        for (tag, text) in [("fwd", &dec_seg_fwd_art.mlir_text), ("bwd", &dec_seg_bwd_art.mlir_text)] {
            for line in text.lines() {
                let t = line.trim();
                assert!(
                    !((t.contains("vector.load ") || t.contains("vector.store ")) && t.contains("#tpu.memory_space<smem>")),
                    "Sq=1 {tag}: illegal vector op on <smem> scalar view: {t}"
                );
            }
        }
    }

    #[test]
    fn lowers_batched_chunk_gdn_kda_ssd_and_ragged_moe_on_tpu() {
        use crate::layout::{plan_tpu_chunk_recurrence_tiles, plan_tpu_ragged_grouped_gemm_tiles};
        use rime_schedule::batched_graph::{
            BatchedChunkRecurrenceConfig, DecayAxis, GatedRmsNormConfig, QkNormRopeConfig,
            RaggedGroupedGemmConfig, build_tiled_batched_chunk_recurrence_bwd,
            build_tiled_batched_chunk_recurrence_fwd, build_tiled_ragged_grouped_gemm_program,
        };
        use rime_schedule::tile_graph::GateActivation;

        // 1. Batched GQA GDN (PerHead + delta_rule + starts + QkNormRope prologue + GatedRmsNorm
        //    epilogue + 2-stage VMEM ring double-buffering) across v5e/v5p/v6e/tpu7x.
        let gdn_base = BatchedChunkRecurrenceConfig {
            batch: 2,
            num_k_heads: 2,
            num_v_heads: 4,
            seq_len: 256,
            key_dim: 128,
            value_dim: 128,
            chunk_size: 0,
            io_dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            decay: DecayAxis::PerHead,
            delta_rule: true,
            bthd: false,
            scale_bits: 0.08838835f32.to_bits(),
            base2: true,
            input_is_cumsum: false,
            has_beta: true,
            has_initial_state: true,
            emit_chunk_states: true,
            has_starts: true,
            epilogue_norm: Some(GatedRmsNormConfig {
                eps_bits: 1e-6f32.to_bits(),
                activation: GateActivation::Silu,
                has_weight: true,
            }),
            prologue_qknorm_rope: Some(QkNormRopeConfig {
                eps_bits: 1e-6f32.to_bits(),
                l2_norm: true,
                has_rope: true,
            }),
            ring_stages: 0,
        };
        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let (c, stages) = plan_tpu_chunk_recurrence_tiles(gdn_base, false, target).unwrap();
            assert_eq!(stages, 2);
            assert_eq!(c, 128);
            let cfg = BatchedChunkRecurrenceConfig { chunk_size: c, ring_stages: stages, ..gdn_base };
            let fwd_prog = build_tiled_batched_chunk_recurrence_fwd("tpu_gdn_fwd", cfg, MemorySpace::Vmem, 1).unwrap();
            let fwd_art = MosaicTpuLowerer.lower_tiled(&fwd_prog, &target).unwrap();
            assert_eq!(fwd_art.block_spec.launch_bounds, [2, 4, 1]);
            assert_eq!(fwd_art.block_spec.dimension_semantics, vec!["parallel", "parallel", "parallel"]);
            assert!(fwd_art.dma_semaphores >= 6, "2-stage ring must allocate DMA semaphores");
            assert_eq!(fwd_art.outputs[0].shape, vec![2, 4, 256, 128]);
            assert_eq!(fwd_art.outputs[1].shape, vec![2, 4, 128, 128]);
            assert!(!fwd_art.mlir_text.contains("vector.transpose"), "transposes must fuse into dot_dimension_numbers");

            let bwd_cfg = BatchedChunkRecurrenceConfig {
                chunk_size: 64,
                ring_stages: 2,
                epilogue_norm: None,
                prologue_qknorm_rope: None,
                ..gdn_base
            };
            let bwd_prog = build_tiled_batched_chunk_recurrence_bwd("tpu_gdn_bwd", bwd_cfg, MemorySpace::Vmem, 1).unwrap();
            let bwd_art = MosaicTpuLowerer.lower_tiled(&bwd_prog, &target).unwrap();
            // GQA backward uses ReduceAdd on dQ/dK so launch_bounds serializes deterministically.
            assert_eq!(bwd_art.block_spec.launch_bounds, [1, 1, 1]);
            assert_eq!(bwd_art.outputs.len(), 6);
        }

        // 2. KDA (PerKeyDim 2D decay + delta_rule, Hv == Hk -> parallel bwd!) and SSD (delta_rule = false).
        let kda_cfg = BatchedChunkRecurrenceConfig {
            num_k_heads: 4,
            num_v_heads: 4,
            chunk_size: 64,
            decay: DecayAxis::PerKeyDim,
            delta_rule: true,
            has_starts: false,
            epilogue_norm: None,
            prologue_qknorm_rope: None,
            ring_stages: 2,
            ..gdn_base
        };
        let kda_fwd = build_tiled_batched_chunk_recurrence_fwd("tpu_kda_fwd", kda_cfg, MemorySpace::Vmem, 1).unwrap();
        let kda_bwd = build_tiled_batched_chunk_recurrence_bwd("tpu_kda_bwd", kda_cfg, MemorySpace::Vmem, 1).unwrap();
        let kda_fwd_art = MosaicTpuLowerer.lower_tiled(&kda_fwd, &TargetSm::TpuV6e).unwrap();
        let kda_bwd_art = MosaicTpuLowerer.lower_tiled(&kda_bwd, &TargetSm::TpuV6e).unwrap();
        assert_eq!(kda_fwd_art.block_spec.launch_bounds, [2, 4, 1]);
        assert_eq!(kda_bwd_art.block_spec.launch_bounds, [2, 4, 1]);

        let ssd_cfg = BatchedChunkRecurrenceConfig {
            num_k_heads: 4,
            num_v_heads: 4,
            chunk_size: 128,
            decay: DecayAxis::PerHead,
            delta_rule: false,
            has_beta: false,
            has_starts: false,
            epilogue_norm: None,
            prologue_qknorm_rope: None,
            ring_stages: 2,
            ..gdn_base
        };
        let ssd_fwd = build_tiled_batched_chunk_recurrence_fwd("tpu_ssd_fwd", ssd_cfg, MemorySpace::Vmem, 1).unwrap();
        let ssd_bwd = build_tiled_batched_chunk_recurrence_bwd("tpu_ssd_bwd", ssd_cfg, MemorySpace::Vmem, 1).unwrap();
        MosaicTpuLowerer.lower_tiled(&ssd_fwd, &TargetSm::TpuV6e).unwrap();
        MosaicTpuLowerer.lower_tiled(&ssd_bwd, &TargetSm::TpuV6e).unwrap();

        // 3. Dynamic ragged MoE GMM (with fused SiLU Hook + transpose_b) & TGMM across v5e/v6e/tpu7x.
        let mut hb = rime_schedule::hook_ir::Builder::new(1);
        let l0 = hb.lane(0).unwrap();
        let silu = hb.unary(rime_schedule::hook_ir::Unary::Silu, l0).unwrap();
        hb.output(silu, rime_schedule::hook_ir::Dtype::Bf16).unwrap();
        let silu_canon = hb.finish().unwrap().canonical();

        for target in [TargetSm::TpuV5e, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            for is_tgmm in [false, true] {
                for transpose_b in [false, true] {
                    let mut cfg = RaggedGroupedGemmConfig {
                        num_experts: 8,
                        total_tokens: 512,
                        k: 512,
                        n: 512,
                        tile_m: 0,
                        tile_n: 0,
                        tile_k: 0,
                        io_dtype: ScalarDType::Bf16,
                        out_dtype: if is_tgmm { ScalarDType::F32 } else { ScalarDType::Bf16 },
                        is_tgmm,
                        transpose_b,
                        epilogue_hook: (!is_tgmm).then(|| silu_canon.clone()),
                        hook_sides: Vec::new(),
                    };
                    let (tm, tn, tk) = plan_tpu_ragged_grouped_gemm_tiles(&cfg, target).unwrap();
                    if matches!(target, TargetSm::TpuV6e | TargetSm::Tpu7x) {
                        assert_eq!((tm, tn, tk), (256, 256, 256));
                    } else {
                        assert_eq!((tm, tn, tk), (128, 128, 128));
                    }
                    cfg.tile_m = tm;
                    cfg.tile_n = tn;
                    cfg.tile_k = tk;
                    let prog = build_tiled_ragged_grouped_gemm_program("tpu_ragged_moe", cfg, 1).unwrap();
                    let art = MosaicTpuLowerer.lower_tiled(&prog, &target).unwrap();
                    assert_eq!(art.block_spec.dimension_semantics, vec!["parallel", "parallel", "parallel"]);
                    assert!(art.dma_semaphores >= 4);
                }
            }
        }

        // 4. Shared fwd/bwd tape chunk size on v5e (`Dk=Dv=384, T=256, emit_chunk_states=true`),
        //    `input_is_cumsum=true` explicit `chunk_size` guard, ragged `T=192 C=128` SSD, packed
        //    KDA `starts=true`, F32 `out_dtype` bwd `dO` ABI, ragged `M=257` MoE GMM/TGMM, bound
        //    `Index::COL` side + BF16 rounding hook on F32 TGMM, and `RingCycle` stages != 2 refusal.
        let big_v5e = BatchedChunkRecurrenceConfig {
            batch: 1, num_k_heads: 2, num_v_heads: 2, seq_len: 256, key_dim: 384, value_dim: 384,
            chunk_size: 0, ring_stages: 0, emit_chunk_states: true, epilogue_norm: None,
            prologue_qknorm_rope: None, has_starts: false, ..gdn_base
        };
        let (c_fwd, _) = plan_tpu_chunk_recurrence_tiles(big_v5e, false, TargetSm::TpuV5e).unwrap();
        let (c_bwd, _) = plan_tpu_chunk_recurrence_tiles(big_v5e, true, TargetSm::TpuV5e).unwrap();
        assert_eq!(c_fwd, c_bwd, "v5e BF16 Dk=Dv=384 fwd tape & bwd must agree on one shared C");
        // Pinned `ring_stages=2` with `chunk_size=0` on `T=128` must skip `C=128` and pick `C=64`.
        let pin_ring2 = BatchedChunkRecurrenceConfig {
            seq_len: 128, key_dim: 64, value_dim: 64, chunk_size: 0, ring_stages: 2, ..big_v5e
        };
        assert_eq!(
            plan_tpu_chunk_recurrence_tiles(pin_ring2, false, TargetSm::TpuV6e).unwrap(),
            (64, 2)
        );
        assert!(
            plan_tpu_chunk_recurrence_tiles(
                BatchedChunkRecurrenceConfig { input_is_cumsum: true, chunk_size: 0, ..big_v5e },
                false,
                TargetSm::TpuV6e,
            )
            .is_err(),
            "input_is_cumsum=true with auto chunk_size=0 must be rejected"
        );

        let rag_ssd = BatchedChunkRecurrenceConfig {
            batch: 1, num_k_heads: 2, num_v_heads: 2, seq_len: 192, chunk_size: 128,
            key_dim: 64, value_dim: 64, decay: DecayAxis::PerHead, delta_rule: false,
            has_beta: false, input_is_cumsum: true, has_starts: false, ring_stages: 1,
            epilogue_norm: None, prologue_qknorm_rope: None, out_dtype: ScalarDType::F32, ..gdn_base
        };
        let rag_f = build_tiled_batched_chunk_recurrence_fwd("rag_ssd_f", rag_ssd, MemorySpace::Vmem, 1).unwrap();
        let rag_b = build_tiled_batched_chunk_recurrence_bwd("rag_ssd_b", rag_ssd, MemorySpace::Vmem, 1).unwrap();
        let rag_fa = MosaicTpuLowerer.lower_tiled(&rag_f, &TargetSm::TpuV6e).unwrap();
        let rag_ba = MosaicTpuLowerer.lower_tiled(&rag_b, &TargetSm::TpuV6e).unwrap();
        assert_eq!(rag_fa.outputs[0].dtype, ScalarDType::F32);
        assert_eq!(rag_ba.inputs[3].dtype, ScalarDType::F32, "bwd dO must match out_dtype=F32");

        let pk_kda = BatchedChunkRecurrenceConfig {
            batch: 1, num_k_heads: 2, num_v_heads: 2, seq_len: 128, chunk_size: 128,
            key_dim: 64, value_dim: 64, decay: DecayAxis::PerKeyDim, delta_rule: true,
            has_beta: true, has_starts: true, ring_stages: 1, epilogue_norm: None,
            prologue_qknorm_rope: None, ..gdn_base
        };
        MosaicTpuLowerer
            .lower_tiled(
                &build_tiled_batched_chunk_recurrence_fwd("pk_kda_tpu_f", pk_kda, MemorySpace::Vmem, 1).unwrap(),
                &TargetSm::TpuV6e,
            )
            .unwrap();
        MosaicTpuLowerer
            .lower_tiled(
                &build_tiled_batched_chunk_recurrence_bwd("pk_kda_tpu_b", pk_kda, MemorySpace::Vmem, 1).unwrap(),
                &TargetSm::TpuV6e,
            )
            .unwrap();

        let mut hb_col = rime_schedule::hook_ir::Builder::new(1);
        let l0 = hb_col.lane(0).unwrap();
        let s0 = hb_col.side(rime_schedule::hook_ir::Dtype::F32, rime_schedule::hook_ir::Index::COL).unwrap();
        let added = hb_col.binary(rime_schedule::hook_ir::Binary::Add, l0, s0).unwrap();
        hb_col.output(added, rime_schedule::hook_ir::Dtype::Bf16).unwrap();
        let col_bias_canon = hb_col.finish().unwrap().canonical();

        for is_tgmm in [false, true] {
            let mut rcfg = RaggedGroupedGemmConfig {
                num_experts: 4,
                total_tokens: 257,
                k: 256,
                n: 256,
                tile_m: 0,
                tile_n: 0,
                tile_k: 0,
                io_dtype: ScalarDType::Bf16,
                out_dtype: if is_tgmm { ScalarDType::F32 } else { ScalarDType::Bf16 },
                is_tgmm,
                transpose_b: false,
                epilogue_hook: Some(if is_tgmm { silu_canon.clone() } else { col_bias_canon.clone() }),
                hook_sides: if is_tgmm { Vec::new() } else { vec![(ScalarDType::F32, vec![256])] },
            };
            let (tm, tn, tk) = plan_tpu_ragged_grouped_gemm_tiles(&rcfg, TargetSm::TpuV6e).unwrap();
            rcfg.tile_m = tm;
            rcfg.tile_n = tn;
            rcfg.tile_k = tk;
            let prog = build_tiled_ragged_grouped_gemm_program("tpu_rag_m257", rcfg, 1).unwrap();
            let art = MosaicTpuLowerer.lower_tiled(&prog, &TargetSm::TpuV6e).unwrap();
            if is_tgmm {
                // F32 TGMM with Bf16-output hook must round through bf16 before widening back to f32.
                assert!(art.mlir_text.contains("arith.truncf") && art.mlir_text.contains("arith.extf"));
            } else {
                assert_eq!(art.inputs.len(), 4, "GMM with PerCol bias side must expose 4 inputs");
            }
        }
        // Simultaneous sub-sublane M tail + non-lane K/N tail (`M=257, K=200, N=300`) must reject
        // cleanly instead of emitting an unaligned `[1, 44]` VMEM slice.
        let bad_double_tail = RaggedGroupedGemmConfig {
            num_experts: 4, total_tokens: 257, k: 200, n: 300,
            tile_m: 256, tile_n: 256, tile_k: 256,
            io_dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16,
            is_tgmm: false, transpose_b: false, epilogue_hook: None, hook_sides: Vec::new(),
        };
        let bad_dt_prog = build_tiled_ragged_grouped_gemm_program("tpu_bad_dtail", bad_double_tail, 1).unwrap();
        assert!(MosaicTpuLowerer.lower_tiled(&bad_dt_prog, &TargetSm::TpuV6e).is_err());

        // Unsupported 3-stage RingCycle on TPU must error explicitly (never silently drop pipelining).
        let mut ring3 = build_tiled_batched_chunk_recurrence_fwd(
            "tpu_ring3_err",
            BatchedChunkRecurrenceConfig {
                chunk_size: 64, ring_stages: 2, epilogue_norm: None, prologue_qknorm_rope: None,
                has_starts: false, ..gdn_base
            },
            MemorySpace::Vmem,
            1,
        )
        .unwrap();
        ring3.schedule.rings[0].stages = 3;
        assert!(
            MosaicTpuLowerer.lower_tiled(&ring3, &TargetSm::TpuV6e).is_err(),
            "TPU RingCycle with stages=3 must fail explicitly"
        );
    }
}
