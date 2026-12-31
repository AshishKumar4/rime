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
use rime_schedule::tile_graph::{
    ChunkDecayMode, DrainMode, GridRemap, ReduceKind, TileIndexSource, TileOpAttachment,
    TiledProgram, TiledScheduleLowerer, ViewTileMap,
};
use rime_schedule::verify::VerifiedReport;

use crate::layout::{
    BlockSpecDesc, TpuTileLayout, derive_tpu_block_spec, derive_tpu_tile_layout,
    format_mlir_vector, format_tpu_memref, format_tpu_memref_shape,
};
use crate::tpu_verify::{TpuVerifyError, verify_tiled_tpu_program};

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

/// Emits `i32` logical grid coordinates `(bx, by, bz)` from raw `i32` loop coordinates `(rx, ry, rz)`,
/// performing 2D swizzle linearization in `i64` so large grids with `gx * gy > u32::MAX` never wrap.
fn emit_tpu_grid_remap(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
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

/// Slices a mapped HBM memref down to `view`'s local tile shape using `grid_coords` and `loop_ivs`.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_hbm_slice(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
    view: &TensorView,
    base_ssa: &str,
    base_ty: &str,
    tm: &ViewTileMap,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(String, String), TpuLowerError> {
    let tile_ty = format_tpu_memref(view, None).map_err(TpuLowerError::Lower)?;
    let mut axis_offs: Vec<String> = Vec::with_capacity(view.rank());
    for a in 0..view.rank() {
        let mut cur = "%c0_i32".to_string();
        for m in tm.mappings.iter().filter(|m| m.axis == a) {
            let step = i32::try_from(m.step).map_err(|_| {
                TpuLowerError::Lower(format!("view {} tile step {} exceeds i32", view.id, m.step))
            })?;
            let idx_i32 = match m.source {
                TileIndexSource::Grid(ga) => grid_coords[ga.index()].clone(),
                TileIndexSource::Loop(depth) => {
                    let (iv, _) = loop_ivs.get(depth as usize).ok_or_else(|| {
                        TpuLowerError::Lower(format!(
                            "view {} references missing loop depth {depth}",
                            view.id
                        ))
                    })?;
                    let cast = next_ssa("lidx");
                    let _ = writeln!(out, "{indent}{cast} = arith.index_cast {iv} : index to i32");
                    cast
                }
                TileIndexSource::LoopReverse(depth) => {
                    let (iv, trips) = loop_ivs.get(depth as usize).ok_or_else(|| {
                        TpuLowerError::Lower(format!(
                            "view {} references missing loop depth {depth}",
                            view.id
                        ))
                    })?;
                    let last = i32::try_from(trips.saturating_sub(1)).map_err(|_| {
                        TpuLowerError::Lower(format!(
                            "view {} LoopReverse trip count {trips} exceeds i32",
                            view.id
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
            let c_step = next_ssa("step");
            let term = next_ssa("term");
            let _ = writeln!(out, "{indent}{c_step} = arith.constant {step} : i32");
            let _ = writeln!(out, "{indent}{term} = arith.muli {idx_i32}, {c_step} : i32");
            if cur == "%c0_i32" {
                cur = term;
            } else {
                let sum = next_ssa("off");
                let _ = writeln!(out, "{indent}{sum} = arith.addi {cur}, {term} : i32");
                cur = sum;
            }
        }
        axis_offs.push(cur);
    }
    let slice = next_ssa("hslice");
    let _ = writeln!(
        out,
        "{indent}{slice} = tpu.memref_slice {base_ssa}[{}] : {base_ty} -> {tile_ty}",
        axis_offs.join(", ")
    );
    Ok((slice, tile_ty))
}

fn is_unit_squeeze(src_shape: &[u64], dst_shape: &[u64]) -> bool {
    let mut di = 0usize;
    for &sd in src_shape {
        if di < dst_shape.len() && sd == dst_shape[di] {
            di += 1;
        } else if sd != 1 {
            return false;
        }
    }
    di == dst_shape.len()
}

#[allow(clippy::too_many_arguments)]
fn emit_tpu_online_softmax(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    p_v: &TensorView,
    l_v: &TensorView,
    acc_v: Option<&TensorView>,
    mask_v: Option<(&TensorView, &(String, String))>,
    bias_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    p_loc: &(String, String),
    l_loc: &(String, String),
    acc_loc: Option<&(String, String)>,
    scale_bits: u32,
    active_iv: Option<&str>,
) -> Result<(), TpuLowerError> {
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let m_i1_vty = format_mlir_vector(&[m], ScalarDType::Bool);
    let mask_vty = format!("vector<{m}x{n}xi1>");
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();

    let s_val = emit_load_shaped_and_cast(
        out, indent, next_ssa, src_v, &src_loc.0, &src_loc.1, &[m, n], ScalarDType::F32,
    )?;
    let sc_s = next_ssa("sc_s");
    let sc_v = next_ssa("sc_v");
    let mut s_sc = next_ssa("s_sc");
    let _ = writeln!(out, "{indent}{sc_s} = arith.constant 0x{scale_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{sc_v} = vector.broadcast {sc_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{s_sc} = arith.mulf {s_val}, {sc_v} : {s_vty}");
    if let Some((bv, bloc)) = bias_v {
        let b_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, bv, bloc, "sm_bias")?;
        let sb = next_ssa("s_scb");
        let _ = writeln!(out, "{indent}{sb} = arith.addf {s_sc}, {b_f32} : {s_vty}");
        s_sc = sb;
    }

    let ninf_s = next_ssa("ninf_s");
    let ninf_m = next_ssa("ninf_m");
    let ninf_2d = next_ssa("ninf_2d");
    let zero_m = next_ssa("zero_m");
    let zero_2d = next_ssa("zero_2d");
    let l2e_s = next_ssa("l2e_s");
    let l2e_m = next_ssa("l2e_m");
    let l2e_2d = next_ssa("l2e_2d");
    let _ = writeln!(out, "{indent}{ninf_s} = arith.constant 0xFF800000 : f32");
    let _ = writeln!(out, "{indent}{ninf_m} = vector.broadcast {ninf_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{ninf_2d} = vector.broadcast {ninf_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{zero_m} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{zero_2d} = arith.constant dense<0.0> : {s_vty}");
    let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{l2e_m} = vector.broadcast {l2e_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{l2e_2d} = vector.broadcast {l2e_s} : f32 to {s_vty}");

    // Explicit boolean exclusion (NO finite `-0.7 * f32max` floor added to logits) PLUS `-inf`/NaN
    // score exclusion (`logit > -inf`): all-masked and `-inf`-biased tiles keep m, l, acc strictly
    // unchanged and emit P = 0.0 without `(-inf) - (-inf) = NaN`, while preserving biases down to
    // `-f32::MAX` by subtracting `m_new` in natural-log space before multiplying by `LOG2_E`.
    let mut valid = next_ssa("sm_vld");
    let _ = writeln!(out, "{indent}{valid} = arith.cmpf ogt, {s_sc}, {ninf_2d} : {s_vty}");
    if let Some((mv, mloc)) = mask_v {
        let m_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, mv, mloc, "sm_msk")?;
        let m_ok = next_ssa("sm_mok");
        let v2 = next_ssa("sm_vld2");
        let _ = writeln!(out, "{indent}{m_ok} = arith.cmpf ogt, {m_f32}, {zero_2d} : {s_vty}");
        let _ = writeln!(out, "{indent}{v2} = arith.andi {valid}, {m_ok} : {mask_vty}");
        valid = v2;
    }
    let s_for_max = next_ssa("s_mskd");
    let _ = writeln!(
        out,
        "{indent}{s_for_max} = arith.select {valid}, {s_sc}, {ninf_2d} : {mask_vty}, {s_vty}"
    );
    let m_tile = next_ssa("m_tile");
    let _ = writeln!(
        out,
        "{indent}{m_tile} = vector.multi_reduction <maximumf>, {s_for_max}, {ninf_m} [1] : {s_vty} to {m_vty}"
    );

    let (is_first_opt, m_prev, l_prev) = if let Some(iv) = active_iv {
        let is_first = next_ssa("is_first");
        let _ = writeln!(out, "{indent}{is_first} = arith.cmpi eq, {iv}, %c0 : index");
        let m_old = emit_load_shaped_and_cast(
            out, indent, next_ssa, dst_v, &dst_loc.0, &dst_loc.1, &[m], ScalarDType::F32,
        )?;
        let l_old = emit_load_shaped_and_cast(
            out, indent, next_ssa, l_v, &l_loc.0, &l_loc.1, &[m], ScalarDType::F32,
        )?;
        let mp = next_ssa("m_prev");
        let lp = next_ssa("l_prev");
        let _ = writeln!(out, "{indent}{mp} = arith.select {is_first}, {ninf_m}, {m_old} : {m_vty}");
        let _ = writeln!(out, "{indent}{lp} = arith.select {is_first}, {zero_m}, {l_old} : {m_vty}");
        (Some(is_first), mp, lp)
    } else {
        (None, ninf_m.clone(), zero_m.clone())
    };

    let m_new = next_ssa("m_new");
    let eq_m = next_ssa("eq_m");
    let m_diff = next_ssa("m_diff");
    let m_safe = next_ssa("m_safe");
    let m_l2 = next_ssa("m_l2");
    let alpha = next_ssa("alpha");
    let l_scaled = next_ssa("l_sc");
    let _ = writeln!(out, "{indent}{m_new} = arith.maximumf {m_prev}, {m_tile} : {m_vty}");
    let _ = writeln!(out, "{indent}{eq_m} = arith.cmpf oeq, {m_prev}, {m_new} : {m_vty}");
    let _ = writeln!(out, "{indent}{m_diff} = arith.subf {m_prev}, {m_new} : {m_vty}");
    let _ = writeln!(
        out,
        "{indent}{m_safe} = arith.select {eq_m}, {zero_m}, {m_diff} : {m_i1_vty}, {m_vty}"
    );
    let _ = writeln!(out, "{indent}{m_l2} = arith.mulf {m_safe}, {l2e_m} : {m_vty}");
    let _ = writeln!(out, "{indent}{alpha} = math.exp2 {m_l2} : {m_vty}");
    let _ = writeln!(out, "{indent}{l_scaled} = arith.mulf {l_prev}, {alpha} : {m_vty}");

    if let (Some(av), Some(aloc)) = (acc_v, acc_loc) {
        let dv = av.shape[1];
        let acc_f32_vty = format_mlir_vector(&[m, dv], ScalarDType::F32);
        let a_zero = next_ssa("a_z");
        let _ = writeln!(out, "{indent}{a_zero} = arith.constant dense<0.0> : {acc_f32_vty}");
        let mut a_next = if let Some(ref is_first) = is_first_opt {
            let a_old = emit_load_shaped_and_cast(
                out, indent, next_ssa, av, &aloc.0, &aloc.1, &[m, dv], ScalarDType::F32,
            )?;
            let a1 = next_ssa("al1");
            let a2d = next_ssa("al2d");
            let a_sc = next_ssa("a_sc");
            let a_sel = next_ssa("a_sel");
            let _ = writeln!(out, "{indent}{a1} = vector.shape_cast {alpha} : {m_vty} to {m1_vty}");
            let _ = writeln!(out, "{indent}{a2d} = vector.broadcast {a1} : {m1_vty} to {acc_f32_vty}");
            let _ = writeln!(out, "{indent}{a_sc} = arith.mulf {a_old}, {a2d} : {acc_f32_vty}");
            let _ = writeln!(
                out,
                "{indent}{a_sel} = arith.select {is_first}, {a_zero}, {a_sc} : {acc_f32_vty}"
            );
            a_sel
        } else {
            a_zero
        };
        let acc_dst_vty = format_mlir_vector(&[m, dv], av.dtype);
        if av.dtype != ScalarDType::F32 {
            let cvt = scalar_cast_op(ScalarDType::F32, av.dtype)?;
            let c = next_ssa("a_cvt");
            let _ = writeln!(out, "{indent}{c} = {cvt} {a_next} : {acc_f32_vty} to {acc_dst_vty}");
            a_next = c;
        }
        let _ = writeln!(
            out,
            "{indent}vector.store {a_next}, {}[%c0, %c0] : {}, {acc_dst_vty}",
            aloc.0, aloc.1
        );
    }

    let m1 = next_ssa("m1");
    let m2d = next_ssa("m2d");
    let p_sub = next_ssa("p_sub");
    let p_sdiff = next_ssa("p_sdiff");
    let p_l2 = next_ssa("p_l2");
    let p_raw = next_ssa("p_raw");
    let mut p_val = next_ssa("p_val");
    let _ = writeln!(out, "{indent}{m1} = vector.shape_cast {m_new} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{m2d} = vector.broadcast {m1} : {m1_vty} to {s_vty}");
    let _ = writeln!(out, "{indent}{p_sub} = arith.subf {s_sc}, {m2d} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_sdiff} = arith.select {valid}, {p_sub}, {zero_2d} : {mask_vty}, {s_vty}");
    let _ = writeln!(out, "{indent}{p_l2} = arith.mulf {p_sdiff}, {l2e_2d} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_raw} = math.exp2 {p_l2} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_val} = arith.select {valid}, {p_raw}, {zero_2d} : {mask_vty}, {s_vty}");
    let l_new = next_ssa("l_new");
    let _ = writeln!(
        out,
        "{indent}{l_new} = vector.multi_reduction <add>, {p_val}, {l_scaled} [1] : {s_vty} to {m_vty}"
    );

    let p_dst_vty = format_mlir_vector(&[m, n], p_v.dtype);
    if p_v.dtype != ScalarDType::F32 {
        let cvt = scalar_cast_op(ScalarDType::F32, p_v.dtype)?;
        let c = next_ssa("p_cvt");
        let _ = writeln!(out, "{indent}{c} = {cvt} {p_val} : {s_vty} to {p_dst_vty}");
        p_val = c;
    }
    let _ = writeln!(
        out,
        "{indent}vector.store {p_val}, {}[%c0, %c0] : {}, {p_dst_vty}",
        p_loc.0, p_loc.1
    );

    let mut m_out = m_new;
    let dst_vty = format_mlir_vector(&[m], dst_v.dtype);
    if dst_v.dtype != ScalarDType::F32 {
        let cvt = scalar_cast_op(ScalarDType::F32, dst_v.dtype)?;
        let c = next_ssa("m_cvt");
        let _ = writeln!(out, "{indent}{c} = {cvt} {m_out} : {m_vty} to {dst_vty}");
        m_out = c;
    }
    let _ = writeln!(
        out,
        "{indent}vector.store {m_out}, {}[%c0] : {}, {dst_vty}",
        dst_loc.0, dst_loc.1
    );

    let mut l_out = l_new;
    let l_dst_vty = format_mlir_vector(&[m], l_v.dtype);
    if l_v.dtype != ScalarDType::F32 {
        let cvt = scalar_cast_op(ScalarDType::F32, l_v.dtype)?;
        let c = next_ssa("l_cvt");
        let _ = writeln!(out, "{indent}{c} = {cvt} {l_out} : {m_vty} to {l_dst_vty}");
        l_out = c;
    }
    let _ = writeln!(
        out,
        "{indent}vector.store {l_out}, {}[%c0] : {}, {l_dst_vty}",
        l_loc.0, l_loc.1
    );
    Ok(())
}

/// Loads a VMEM memref as an F32 MLIR vector (casting from BF16/F16/etc. when needed).
fn emit_tpu_load_f32_vec(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
    v: &TensorView,
    loc: &(String, String),
    tag: &str,
) -> Result<String, TpuLowerError> {
    let raw_vty = format_mlir_vector(&v.shape, v.dtype);
    let idxs = repeated_tokens("%c0", v.rank());
    let mut ssa = next_ssa(tag);
    let _ = writeln!(out, "{indent}{ssa} = vector.load {}[{idxs}] : {}, {raw_vty}", loc.0, loc.1);
    if v.dtype != ScalarDType::F32 {
        let f32_vty = format_mlir_vector(&v.shape, ScalarDType::F32);
        let cvt = scalar_cast_op(v.dtype, ScalarDType::F32)?;
        let c = next_ssa("cvt_f32");
        let _ = writeln!(out, "{indent}{c} = {cvt} {ssa} : {raw_vty} to {f32_vty}");
        ssa = c;
    }
    Ok(ssa)
}

/// Stores an F32 MLIR vector into a VMEM memref (casting to `v.dtype` when needed).
fn emit_tpu_store_f32_vec(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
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
    let idxs = repeated_tokens("%c0", v.rank());
    let _ = writeln!(out, "{indent}vector.store {val_ssa}, {}[{idxs}] : {}, {dst_vty}", loc.0, loc.1);
    Ok(())
}

struct TpuSoftmaxBwdGradViews<'a> {
    d: (&'a TensorView, &'a (String, String)),
    p: (&'a TensorView, &'a (String, String)),
    d_out: Option<(&'a TensorView, &'a (String, String))>,
}

/// Emits exact FP32 FlashAttention backward score kernel (`SoftmaxBwdAccumD` Pass 1 or
/// `SoftmaxBwdGrad` Pass 2) in OpenXLA Mosaic TPU MLIR: computes `D = sum_k P * dP` directly in
/// FP32 (never `rowsum(bf16(o) * do)`) and guards non-finite LSE / masked entries so padded and
/// multi-document rows stay strictly finite with bit-exact zero `dQ` on single-key rows.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_softmax_bwd(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    dp_v: &TensorView,
    lse_v: &TensorView,
    mask_v: Option<(&TensorView, &(String, String))>,
    bias_v: Option<(&TensorView, &(String, String))>,
    vis_v: Option<(&TensorView, &(String, String))>,
    grad_views: Option<TpuSoftmaxBwdGradViews<'_>>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    dp_loc: &(String, String),
    lse_loc: &(String, String),
    scale_bits: u32,
) -> Result<(), TpuLowerError> {
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let mask_vty = format!("vector<{m}x{n}xi1>");

    let s_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "sb_s")?;
    let dp_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, dp_v, dp_loc, "sb_dp")?;
    let lse_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, lse_v, lse_loc, "sb_lse")?;

    let sc_s = next_ssa("sb_sc_s");
    let sc_v = next_ssa("sb_sc");
    let mut logits = next_ssa("sb_log");
    let _ = writeln!(out, "{indent}{sc_s} = arith.constant 0x{scale_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{sc_v} = vector.broadcast {sc_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{logits} = arith.mulf {s_f32}, {sc_v} : {s_vty}");
    if let Some((bv, bloc)) = bias_v {
        let b_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, bv, bloc, "sb_bias")?;
        let added = next_ssa("sb_logb");
        let _ = writeln!(out, "{indent}{added} = arith.addf {logits}, {b_f32} : {s_vty}");
        logits = added;
    }
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
    let l2e_s = next_ssa("sb_l2e_s");
    let l2e_v = next_ssa("sb_l2e");
    let ninf_s = next_ssa("sb_ninf_s");
    let ninf_v = next_ssa("sb_ninf");
    let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{l2e_v} = vector.broadcast {l2e_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{ninf_s} = arith.constant 0xFF800000 : f32");
    let _ = writeln!(out, "{indent}{ninf_v} = vector.broadcast {ninf_s} : f32 to {s_vty}");

    let lse_1 = next_ssa("sb_lse1");
    let lse_2d = next_ssa("sb_lse2d");
    let lse_abs = next_ssa("sb_labs");
    let pinf_s = next_ssa("sb_pinf_s");
    let pinf_v = next_ssa("sb_pinf");
    let lse_fin = next_ssa("sb_lfin");
    let log_ok = next_ssa("sb_lok");
    let mut valid = next_ssa("sb_vld");
    let z2d = next_ssa("sb_z2d");
    let _ = writeln!(out, "{indent}{lse_1} = vector.shape_cast {lse_f32} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{lse_2d} = vector.broadcast {lse_1} : {m1_vty} to {s_vty}");
    let _ = writeln!(out, "{indent}{lse_abs} = math.absf {lse_2d} : {s_vty}");
    let _ = writeln!(out, "{indent}{pinf_s} = arith.constant 0x7F800000 : f32");
    let _ = writeln!(out, "{indent}{pinf_v} = vector.broadcast {pinf_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{lse_fin} = arith.cmpf olt, {lse_abs}, {pinf_v} : {s_vty}");
    let _ = writeln!(out, "{indent}{log_ok} = arith.cmpf ogt, {logits}, {ninf_v} : {s_vty}");
    let _ = writeln!(out, "{indent}{valid} = arith.andi {lse_fin}, {log_ok} : {mask_vty}");
    let _ = writeln!(out, "{indent}{z2d} = arith.constant dense<0.0> : {s_vty}");

    if let Some((mv, mloc)) = mask_v {
        let m_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, mv, mloc, "sb_msk")?;
        let m_ok = next_ssa("sb_mok");
        let v2 = next_ssa("sb_vld2");
        let _ = writeln!(out, "{indent}{m_ok} = arith.cmpf ogt, {m_f32}, {z2d} : {s_vty}");
        let _ = writeln!(out, "{indent}{v2} = arith.andi {valid}, {m_ok} : {mask_vty}");
        valid = v2;
    }

    let diff = next_ssa("sb_diff");
    let safe_diff = next_ssa("sb_sdiff");
    let diff_l2 = next_ssa("sb_dl2");
    let raw_p = next_ssa("sb_rawp");
    let mut p_f32 = next_ssa("sb_p");
    let safe_dp = next_ssa("sb_sdp");
    let _ = writeln!(out, "{indent}{diff} = arith.subf {logits}, {lse_2d} : {s_vty}");
    let _ = writeln!(out, "{indent}{safe_diff} = arith.select {valid}, {diff}, {z2d} : {mask_vty}, {s_vty}");
    let _ = writeln!(out, "{indent}{diff_l2} = arith.mulf {safe_diff}, {l2e_v} : {s_vty}");
    let _ = writeln!(out, "{indent}{raw_p} = math.exp2 {diff_l2} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_f32} = arith.select {valid}, {raw_p}, {z2d} : {mask_vty}, {s_vty}");
    // Mask dP under `valid` before multiplying/subtracting so masked NaN/Inf dP cannot poison D or dS.
    let _ = writeln!(out, "{indent}{safe_dp} = arith.select {valid}, {dp_f32}, {z2d} : {mask_vty}, {s_vty}");

    if let Some(grad) = grad_views {
        let (d_v, d_loc) = grad.d;
        let (p_v, p_loc) = grad.p;
        let mut singleton_2d: Option<String> = None;
        if let Some((vv, vloc)) = vis_v {
            let vis_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, vv, vloc, "sb_vis")?;
            let vis1 = next_ssa("sb_vis1");
            let vis2d = next_ssa("sb_vis2d");
            let one2d = next_ssa("sb_one2d");
            let is_sgl = next_ssa("sb_sgl");
            let p_one = next_ssa("sb_pone");
            let p_adj = next_ssa("sb_padj");
            let _ = writeln!(out, "{indent}{vis1} = vector.shape_cast {vis_f32} : {m_vty} to {m1_vty}");
            let _ = writeln!(out, "{indent}{vis2d} = vector.broadcast {vis1} : {m1_vty} to {s_vty}");
            let _ = writeln!(out, "{indent}{one2d} = arith.constant dense<1.0> : {s_vty}");
            let _ = writeln!(out, "{indent}{is_sgl} = arith.cmpf ole, {vis2d}, {one2d} : {s_vty}");
            let _ = writeln!(out, "{indent}{p_one} = arith.select {valid}, {one2d}, {z2d} : {mask_vty}, {s_vty}");
            let _ = writeln!(out, "{indent}{p_adj} = arith.select {is_sgl}, {p_one}, {p_f32} : {mask_vty}, {s_vty}");
            p_f32 = p_adj;
            singleton_2d = Some(is_sgl);
        }
        emit_tpu_store_f32_vec(out, indent, next_ssa, p_v, p_loc, p_f32.clone(), "sb_pcvt")?;
        if let Some((dov, doloc)) = grad.d_out {
            let pdp = next_ssa("sb_gpdp");
            let z1d = next_ssa("sb_gz1d");
            let d_out = next_ssa("sb_gdout");
            let _ = writeln!(out, "{indent}{pdp} = arith.mulf {p_f32}, {safe_dp} : {s_vty}");
            let _ = writeln!(out, "{indent}{z1d} = arith.constant dense<0.0> : {m_vty}");
            let _ = writeln!(out, "{indent}{d_out} = vector.multi_reduction <add>, {pdp}, {z1d} [1] : {s_vty} to {m_vty}");
            emit_tpu_store_f32_vec(out, indent, next_ssa, dov, doloc, d_out, "sb_docvt")?;
        }
        let d_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, d_v, d_loc, "sb_d")?;
        let d1 = next_ssa("sb_d1");
        let d2d = next_ssa("sb_d2d");
        let dp_sub_d = next_ssa("sb_dpd");
        let pdpd = next_ssa("sb_pdpd");
        let ds_raw = next_ssa("sb_dsr");
        let mut ds_f32 = next_ssa("sb_ds");
        let _ = writeln!(out, "{indent}{d1} = vector.shape_cast {d_f32} : {m_vty} to {m1_vty}");
        let _ = writeln!(out, "{indent}{d2d} = vector.broadcast {d1} : {m1_vty} to {s_vty}");
        let _ = writeln!(out, "{indent}{dp_sub_d} = arith.subf {safe_dp}, {d2d} : {s_vty}");
        let _ = writeln!(out, "{indent}{pdpd} = arith.mulf {p_f32}, {dp_sub_d} : {s_vty}");
        let _ = writeln!(out, "{indent}{ds_raw} = arith.mulf {pdpd}, {sc_v} : {s_vty}");
        let _ = writeln!(out, "{indent}{ds_f32} = arith.select {valid}, {ds_raw}, {z2d} : {mask_vty}, {s_vty}");
        if let Some(is_sgl) = singleton_2d {
            let ds_adj = next_ssa("sb_dsz");
            let _ = writeln!(out, "{indent}{ds_adj} = arith.select {is_sgl}, {z2d}, {ds_f32} : {mask_vty}, {s_vty}");
            ds_f32 = ds_adj;
        }
        emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, ds_f32, "sb_dscvt")?;
    } else {
        let pdp = next_ssa("sb_pdp");
        let z1d = next_ssa("sb_z1d");
        let d_out = next_ssa("sb_dout");
        let _ = writeln!(out, "{indent}{pdp} = arith.mulf {p_f32}, {safe_dp} : {s_vty}");
        let _ = writeln!(out, "{indent}{z1d} = arith.constant dense<0.0> : {m_vty}");
        let _ = writeln!(out, "{indent}{d_out} = vector.multi_reduction <add>, {pdp}, {z1d} [1] : {s_vty} to {m_vty}");
        emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, d_out, "sb_dcvt")?;
        if let Some((vv, vloc)) = vis_v {
            let one2d = next_ssa("sb_vone");
            let v_sel = next_ssa("sb_vsel");
            let v_cnt = next_ssa("sb_vcnt");
            let _ = writeln!(out, "{indent}{one2d} = arith.constant dense<1.0> : {s_vty}");
            let _ = writeln!(out, "{indent}{v_sel} = arith.select {valid}, {one2d}, {z2d} : {mask_vty}, {s_vty}");
            let _ = writeln!(out, "{indent}{v_cnt} = vector.multi_reduction <add>, {v_sel}, {z1d} [1] : {s_vty} to {m_vty}");
            emit_tpu_store_f32_vec(out, indent, next_ssa, vv, vloc, v_cnt, "sb_vcvt")?;
        }
    }
    Ok(())
}

/// Emits device-agnostic row RMSNorm (`Y = X * rsqrt(mean(X^2) + eps) * W?`, optional `inv_rms`)
/// in OpenXLA Mosaic TPU MLIR.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_rms_norm(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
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
    next_ssa: &mut impl FnMut(&str) -> String,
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

/// Emits device-agnostic chunked linear / gated recurrence decay & causal masking
/// (`ChunkDecayMode::{CausalIntra, RowForward, RowToTerminal, TileTerminal}`) in OpenXLA Mosaic TPU MLIR.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_chunk_decay(
    out: &mut String,
    indent: &str,
    next_ssa: &mut impl FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    g_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    scale_bits: u32,
    mode: ChunkDecayMode,
) -> Result<(), TpuLowerError> {
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);

    let s_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "cd_s")?;
    let sc_s = next_ssa("cd_scs");
    let sc_v = next_ssa("cd_scv");
    let scaled = next_ssa("cd_scaled");
    let _ = writeln!(out, "{indent}{sc_s} = arith.constant 0x{scale_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{sc_v} = vector.broadcast {sc_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{scaled} = arith.mulf {s_f32}, {sc_v} : {s_vty}");

    let res = match mode {
        ChunkDecayMode::CausalIntra => {
            let idx_vty = format!("vector<{m}xindex>");
            let row1_vty = format!("vector<{m}x1xindex>");
            let idx2_vty = format!("vector<{m}x{m}xindex>");
            let mask_vty = format!("vector<{m}x{m}xi1>");
            let idx1 = next_ssa("cd_idx");
            let row1 = next_ssa("cd_r1");
            let row2 = next_ssa("cd_r2");
            let col2 = next_ssa("cd_c2");
            let cmask = next_ssa("cd_cmsk");
            let z2d = next_ssa("cd_z2d");
            let _ = writeln!(out, "{indent}{idx1} = vector.step : {idx_vty}");
            let _ = writeln!(out, "{indent}{row1} = vector.shape_cast {idx1} : {idx_vty} to {row1_vty}");
            let _ = writeln!(out, "{indent}{row2} = vector.broadcast {row1} : {row1_vty} to {idx2_vty}");
            let _ = writeln!(out, "{indent}{col2} = vector.broadcast {idx1} : {idx_vty} to {idx2_vty}");
            let _ = writeln!(out, "{indent}{cmask} = arith.cmpi ule, {col2}, {row2} : {idx2_vty}");
            let _ = writeln!(out, "{indent}{z2d} = arith.constant dense<0.0> : {s_vty}");
            if let Some((gv, gloc)) = g_v {
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let gi1 = next_ssa("cd_gi1");
                let gi2 = next_ssa("cd_gi2");
                let gj2 = next_ssa("cd_gj2");
                let diff = next_ssa("cd_diff");
                let sdiff = next_ssa("cd_sdiff");
                let dec = next_ssa("cd_dec");
                let prod = next_ssa("cd_prod");
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{gi1} = vector.shape_cast {g_f32} : {m_vty} to {m1_vty}");
                let _ = writeln!(out, "{indent}{gi2} = vector.broadcast {gi1} : {m1_vty} to {s_vty}");
                let _ = writeln!(out, "{indent}{gj2} = vector.broadcast {g_f32} : {m_vty} to {s_vty}");
                let _ = writeln!(out, "{indent}{diff} = arith.subf {gi2}, {gj2} : {s_vty}");
                let _ = writeln!(out, "{indent}{sdiff} = arith.select {cmask}, {diff}, {z2d} : {mask_vty}, {s_vty}");
                let _ = writeln!(out, "{indent}{dec} = math.exp {sdiff} : {s_vty}");
                let _ = writeln!(out, "{indent}{prod} = arith.mulf {scaled}, {dec} : {s_vty}");
                let _ = writeln!(out, "{indent}{out_v} = arith.select {cmask}, {prod}, {z2d} : {mask_vty}, {s_vty}");
                out_v
            } else {
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{out_v} = arith.select {cmask}, {scaled}, {z2d} : {mask_vty}, {s_vty}");
                out_v
            }
        }
        ChunkDecayMode::RowForward => {
            if let Some((gv, gloc)) = g_v {
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let eg = next_ssa("cd_eg");
                let eg1 = next_ssa("cd_eg1");
                let eg2 = next_ssa("cd_eg2");
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{eg} = math.exp {g_f32} : {m_vty}");
                let _ = writeln!(out, "{indent}{eg1} = vector.shape_cast {eg} : {m_vty} to {m1_vty}");
                let _ = writeln!(out, "{indent}{eg2} = vector.broadcast {eg1} : {m1_vty} to {s_vty}");
                let _ = writeln!(out, "{indent}{out_v} = arith.mulf {scaled}, {eg2} : {s_vty}");
                out_v
            } else {
                scaled
            }
        }
        ChunkDecayMode::RowToTerminal => {
            if let Some((gv, gloc)) = g_v {
                let c_last = gv.shape[0] - 1;
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let glast_s = next_ssa("cd_gls");
                let glast_v = next_ssa("cd_glv");
                let diff = next_ssa("cd_diff");
                let eg = next_ssa("cd_eg");
                let eg1 = next_ssa("cd_eg1");
                let eg2 = next_ssa("cd_eg2");
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{glast_s} = vector.extract {g_f32}[{c_last}] : f32 from {m_vty}");
                let _ = writeln!(out, "{indent}{glast_v} = vector.broadcast {glast_s} : f32 to {m_vty}");
                let _ = writeln!(out, "{indent}{diff} = arith.subf {glast_v}, {g_f32} : {m_vty}");
                let _ = writeln!(out, "{indent}{eg} = math.exp {diff} : {m_vty}");
                let _ = writeln!(out, "{indent}{eg1} = vector.shape_cast {eg} : {m_vty} to {m1_vty}");
                let _ = writeln!(out, "{indent}{eg2} = vector.broadcast {eg1} : {m1_vty} to {s_vty}");
                let _ = writeln!(out, "{indent}{out_v} = arith.mulf {scaled}, {eg2} : {s_vty}");
                out_v
            } else {
                scaled
            }
        }
        ChunkDecayMode::TileTerminal => {
            if let Some((gv, gloc)) = g_v {
                let c_len = gv.shape[0];
                let c_last = c_len - 1;
                let g_vty = format_mlir_vector(&[c_len], ScalarDType::F32);
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let glast_s = next_ssa("cd_gls");
                let eg_s = next_ssa("cd_egs");
                let eg2 = next_ssa("cd_eg2");
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{glast_s} = vector.extract {g_f32}[{c_last}] : f32 from {g_vty}");
                let _ = writeln!(out, "{indent}{eg_s} = math.exp {glast_s} : f32");
                let _ = writeln!(out, "{indent}{eg2} = vector.broadcast {eg_s} : f32 to {s_vty}");
                let _ = writeln!(out, "{indent}{out_v} = arith.mulf {scaled}, {eg2} : {s_vty}");
                out_v
            } else {
                scaled
            }
        }
    };
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, res, "cd_cvt")?;
    Ok(())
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
/// emits OpenXLA Mosaic TPU MLIR (outer `scf.for` grid loops + `GridRemap` + `tpu.memref_slice` on
/// HBM + `DrainMode::ReduceAdd` + `ReduceKind::{Max, OnlineSoftmax}`), audits SSA/DMA pairs, and
/// binds `mlir_blake3`.
pub fn lower_tiled_tpu_schedule(
    program: &TiledProgram,
    target: TargetSm,
) -> Result<TpuLoweredArtifact, TpuLowerError> {
    let verified = verify_tiled_tpu_program(program, target)?;
    let (caps, report, access_plan, tiled_report, active) = (
        verified.caps,
        verified.report,
        verified.access_plan,
        verified.tiled_report,
        verified.active,
    );
    let prog = active.as_ref();
    let schedule = &prog.schedule;
    let block_spec = derive_tpu_block_spec(schedule, caps);
    let tile_map_by_id: BTreeMap<BufferId, &ViewTileMap> =
        prog.tile_maps.iter().map(|tm| (tm.view_id, tm)).collect();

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

    // Allocate one scratch VMEM tile param for each `DrainMode::ReduceAdd` op targeting HBM,
    // squeezed to `src`'s rank when `dst` carries unit batch/expert dims (`[1, M, N]` -> `[M, N]`).
    let mut radd_scratches: BTreeMap<usize, (String, String, Vec<u64>)> = BTreeMap::new();
    for (&op_idx, att) in &prog.op_attachments {
        if *att == TileOpAttachment::Drain(DrainMode::ReduceAdd)
            && let Some(ScheduleOp::AsyncCopy { src, dst, .. }) = schedule.ops.get(op_idx)
        {
            let sv = view_by_id[src];
            let dv = view_by_id[dst];
            let scratch_shape = if sv.shape != dv.shape && dv.rank() > sv.rank() && is_unit_squeeze(&dv.shape, &sv.shape) {
                sv.shape.clone()
            } else {
                dv.shape.clone()
            };
            let ssa = format!("%radd_{op_idx}");
            let ty = format_tpu_memref_shape(&scratch_shape, dv.dtype, MemorySpace::Vmem, None)
                .map_err(TpuLowerError::Lower)?;
            let mut scratch_view = dv.clone();
            scratch_view.shape = scratch_shape.clone();
            scratch_view.major_to_minor = (0..scratch_shape.len() as u32).collect();
            scratch_view.space = MemorySpace::Vmem;
            let tl = derive_tpu_tile_layout(&scratch_view, caps).map_err(TpuLowerError::Lower)?;
            total_tiled_vmem = total_tiled_vmem.saturating_add(tl.vmem_bytes);
            radd_scratches.insert(op_idx, (ssa, ty, scratch_shape));
        }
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
                let ty = format_tpu_memref(view, None).map_err(TpuLowerError::Lower)?;
                let ssa = format!("%vmem_{}", view.id);
                view_ssa.insert(view.id, (ssa.clone(), ty.clone()));
                vmem_views.push((view.id, ssa, ty));
            }
            MemorySpace::Smem | MemorySpace::Tmem | MemorySpace::Reg => {
                unreachable!("rejected by verify_tiled_tpu_program");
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
    // The function and module use the same MLIR symbol. Quote bytes outside
    // the identifier alphabet so kernel names cannot introduce IR syntax.
    let mut symbol = String::new();
    for b in schedule.name.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            symbol.push(char::from(b));
        } else {
            let _ = write!(symbol, "\\{b:02X}");
        }
    }
    let _ = writeln!(out, "builtin.module @\"{symbol}\" {{");

    // Mosaic supplies one i32 index per launch dimension, followed by all
    // inputs, then all outputs, then scratch. HBM windows are explicit DMAs.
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

    // Zero-initialize every `DrainMode::ReduceAdd` HBM output tile ONCE across its global backing
    // shape in tile-sized steps before the grid loops so both grid-indexed split-K and loop-indexed
    // reductions (e.g. FlashAttention backward `dK`/`dV`) never read stale HBM contents.
    let mut zeroed_views = BTreeSet::new();
    for (&op_idx, (radd_ssa, radd_ty, radd_shape)) in &radd_scratches {
        if let Some(ScheduleOp::AsyncCopy { dst, .. }) = schedule.ops.get(op_idx)
            && zeroed_views.insert(*dst)
        {
            let dv = view_by_id[dst];
            let vty = format_mlir_vector(radd_shape, dv.dtype);
            let idxs = repeated_tokens("%c0", radd_shape.len());
            let zv = next_ssa("radd_z");
            let _ = writeln!(out, "    {zv} = arith.constant dense<0.0> : {vty}");
            let _ = writeln!(out, "    vector.store {zv}, {radd_ssa}[{idxs}] : {radd_ty}, {vty}");
            let gshape = tiled_report
                .global_shapes
                .get(dst)
                .map_or(dv.shape.as_slice(), Vec::as_slice);
            let mut z_depth = 0usize;
            let mut slice_offs: Vec<String> = vec!["%c0_i32".into(); dv.rank()];
            let mut z_loops = 0usize;
            for (axis, (&gd, &td)) in gshape.iter().zip(&dv.shape).enumerate() {
                if gd > td {
                    let zi = "    ".to_string() + &"  ".repeat(z_depth);
                    let ub = next_ssa("zub");
                    let st = next_ssa("zst");
                    let iv = next_ssa("ziv");
                    let iv32 = next_ssa("zi32");
                    let _ = writeln!(out, "{zi}{ub} = arith.constant {gd} : index");
                    let _ = writeln!(out, "{zi}{st} = arith.constant {td} : index");
                    let _ = writeln!(out, "{zi}scf.for {iv} = %c0 to {ub} step {st} {{");
                    z_depth += 1;
                    z_loops += 1;
                    let bi = "    ".to_string() + &"  ".repeat(z_depth);
                    let _ = writeln!(out, "{bi}{iv32} = arith.index_cast {iv} : index to i32");
                    slice_offs[axis] = iv32;
                }
            }
            let zi = "    ".to_string() + &"  ".repeat(z_depth);
            let (base_ssa, base_ty) = &view_ssa[dst];
            let (mut z_dst_ssa, mut z_dst_ty) = if gshape != dv.shape.as_slice() {
                let tile_hbm_ty = format_tpu_memref(dv, None).map_err(TpuLowerError::Lower)?;
                let sl = next_ssa("zhbm");
                let _ = writeln!(
                    out,
                    "{zi}{sl} = tpu.memref_slice {base_ssa}[{}] : {base_ty} -> {tile_hbm_ty}",
                    slice_offs.join(", ")
                );
                (sl, tile_hbm_ty)
            } else {
                (base_ssa.clone(), base_ty.clone())
            };
            if radd_shape.as_slice() != dv.shape.as_slice() {
                let sq_ty = format_tpu_memref_shape(radd_shape, dv.dtype, dv.space, None)
                    .map_err(TpuLowerError::Lower)?;
                let sq = next_ssa("zhsq");
                let _ = writeln!(out, "{zi}{sq} = tpu.memref_squeeze {z_dst_ssa} : {z_dst_ty} -> {sq_ty}");
                z_dst_ssa = sq;
                z_dst_ty = sq_ty;
            }
            let z_sem = next_ssa("zsem");
            let _ = writeln!(out, "{zi}{z_sem} = tpu.sem_alloc : {DMA_SEM_TY}");
            let _ = writeln!(
                out,
                "{zi}tpu.enqueue_dma source({radd_ssa} : {radd_ty}) target({z_dst_ssa} : {z_dst_ty}) target_semaphore({z_sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
            );
            let _ = writeln!(
                out,
                "{zi}tpu.wait_dma source({radd_ssa} : {radd_ty}) target({z_dst_ssa} : {z_dst_ty}) target_semaphore({z_sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
            );
            for _ in 0..z_loops {
                z_depth = z_depth.saturating_sub(1);
                let ei = "    ".to_string() + &"  ".repeat(z_depth);
                let _ = writeln!(out, "{ei}}}");
            }
        }
    }

    let mut loop_depth = 0usize;
    let mut grid_loop_count = 0usize;
    let mut raw_grid_i32 = ["%c0_i32".to_string(), "%c0_i32".to_string(), "%c0_i32".to_string()];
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

    let mut loop_ivs: Vec<(String, u64)> = Vec::new();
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
                let shapes_compat = sv.shape == dv.shape
                    || is_unit_squeeze(&sv.shape, &dv.shape)
                    || is_unit_squeeze(&dv.shape, &sv.shape);
                if !shapes_compat || sv.dtype != dv.dtype {
                    return Err(TpuLowerError::Lower(format!(
                        "Mosaic TPU DMA requires matching or unit-squeezable src/dst shape and identical dtype: src={:?}/{:?}, dst={:?}/{:?}",
                        sv.shape, sv.dtype, dv.shape, dv.dtype
                    )));
                }
                let (mut src_ssa, mut src_ty) = if let Some(&tm) = tile_map_by_id.get(src) {
                    let (base_ssa, base_ty) = &view_ssa[src];
                    emit_tpu_hbm_slice(
                        &mut out, &indent, &mut next_ssa, sv, base_ssa, base_ty, tm, &grid_coords, &loop_ivs,
                    )?
                } else {
                    resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src)
                };
                if sv.shape != dv.shape && sv.rank() > dv.rank() {
                    let sq_ty = format_tpu_memref_shape(&dv.shape, sv.dtype, sv.space, None)
                        .map_err(TpuLowerError::Lower)?;
                    let sq = next_ssa("hsq");
                    let _ = writeln!(
                        out,
                        "{indent}{sq} = tpu.memref_squeeze {src_ssa} : {src_ty} -> {sq_ty}"
                    );
                    src_ssa = sq;
                    src_ty = sq_ty;
                }
                if let Some(rid) = ring {
                    if sv.rank() < dv.rank() {
                        return Err(TpuLowerError::Lower(format!(
                            "Mosaic TPU ring copy op {op_idx} cannot expand rank {:?} -> {:?}",
                            sv.shape, dv.shape
                        )));
                    }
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
                    let (mut dst_ssa, mut dst_ty) = if let Some(&tm) = tile_map_by_id.get(dst) {
                        let (base_ssa, base_ty) = &view_ssa[dst];
                        emit_tpu_hbm_slice(
                            &mut out, &indent, &mut next_ssa, dv, base_ssa, base_ty, tm, &grid_coords, &loop_ivs,
                        )?
                    } else {
                        view_ssa[dst].clone()
                    };
                    if sv.shape != dv.shape && dv.rank() > sv.rank() {
                        let sq_ty = format_tpu_memref_shape(&sv.shape, dv.dtype, dv.space, None)
                            .map_err(TpuLowerError::Lower)?;
                        let sq = next_ssa("hsq");
                        let _ = writeln!(
                            out,
                            "{indent}{sq} = tpu.memref_squeeze {dst_ssa} : {dst_ty} -> {sq_ty}"
                        );
                        dst_ssa = sq;
                        dst_ty = sq_ty;
                    }
                    consumer_ring_slice.remove(dst);
                    if let Some((radd_ssa, radd_ty, radd_shape)) = radd_scratches.get(&op_idx) {
                        let sem_r = next_ssa("dma_sem");
                        let sem_w = next_ssa("dma_sem");
                        let vty = format_mlir_vector(radd_shape, dv.dtype);
                        let idxs = repeated_tokens("%c0", radd_shape.len());
                        let v_cur = next_ssa("rcur");
                        let v_inc = next_ssa("rinc");
                        let v_sum = next_ssa("rsum");
                        let _ = writeln!(out, "{indent}{sem_r} = tpu.sem_alloc : {DMA_SEM_TY}");
                        let _ = writeln!(
                            out,
                            "{indent}tpu.enqueue_dma source({dst_ssa} : {dst_ty}) target({radd_ssa} : {radd_ty}) target_semaphore({sem_r} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
                        );
                        let _ = writeln!(
                            out,
                            "{indent}tpu.wait_dma source({dst_ssa} : {dst_ty}) target({radd_ssa} : {radd_ty}) target_semaphore({sem_r} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
                        );
                        let _ = writeln!(out, "{indent}{v_cur} = vector.load {radd_ssa}[{idxs}] : {radd_ty}, {vty}");
                        let _ = writeln!(out, "{indent}{v_inc} = vector.load {src_ssa}[{idxs}] : {src_ty}, {vty}");
                        let _ = writeln!(out, "{indent}{v_sum} = arith.addf {v_cur}, {v_inc} : {vty}");
                        let _ = writeln!(out, "{indent}vector.store {v_sum}, {radd_ssa}[{idxs}] : {radd_ty}, {vty}");
                        let _ = writeln!(out, "{indent}{sem_w} = tpu.sem_alloc : {DMA_SEM_TY}");
                        let _ = writeln!(
                            out,
                            "{indent}tpu.enqueue_dma source({radd_ssa} : {radd_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({sem_w} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
                        );
                        let _ = writeln!(
                            out,
                            "{indent}tpu.wait_dma source({radd_ssa} : {radd_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({sem_w} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
                        );
                    } else {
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
                let (transpose_lhs, transpose_rhs) = match prog.op_attachments.get(&op_idx) {
                    Some(TileOpAttachment::Product { transpose_lhs, transpose_rhs }) => {
                        (*transpose_lhs, *transpose_rhs)
                    }
                    _ => (false, false),
                };
                let lhs_load_vty = format_mlir_vector(&lhs_v.shape, lhs_v.dtype);
                let rhs_load_vty = format_mlir_vector(&rhs_v.shape, rhs_v.dtype);
                let lhs_vty = format_mlir_vector(&[u64::from(*m), u64::from(*k)], lhs_v.dtype);
                let rhs_vty = format_mlir_vector(&[u64::from(*k), u64::from(*n)], rhs_v.dtype);
                let acc_vty = format_mlir_vector(&[u64::from(*m), u64::from(*n)], acc_v.dtype);
                let zero_lit = if is_float_dtype(acc_v.dtype) { "0.0" } else { "0" };
                let mut vl = next_ssa("lhs");
                let mut vr = next_ssa("rhs");
                let vc = next_ssa("acc_in");
                let vo = next_ssa("mm_out");
                let _ = writeln!(
                    out,
                    "{indent}{vl} = vector.load {lhs_ssa}[%c0, %c0] : {lhs_ty}, {lhs_load_vty}"
                );
                if transpose_lhs {
                    let vlt = next_ssa("lhst");
                    let _ = writeln!(
                        out,
                        "{indent}{vlt} = vector.transpose {vl}, [1, 0] : {lhs_load_vty} to {lhs_vty}"
                    );
                    vl = vlt;
                }
                let _ = writeln!(
                    out,
                    "{indent}{vr} = vector.load {rhs_ssa}[%c0, %c0] : {rhs_ty}, {rhs_load_vty}"
                );
                if transpose_rhs {
                    let vrt = next_ssa("rhst");
                    let _ = writeln!(
                        out,
                        "{indent}{vrt} = vector.transpose {vr}, [1, 0] : {rhs_load_vty} to {rhs_vty}"
                    );
                    vr = vrt;
                }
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
                let red_kind = match prog.op_attachments.get(&op_idx) {
                    Some(TileOpAttachment::Reduce(k)) => *k,
                    _ => ReduceKind::Sum,
                };
                if let ReduceKind::OnlineSoftmax {
                    p_view,
                    sum_view,
                    acc_view,
                    mask_view,
                    bias_view,
                    scale_bits,
                    ..
                } = red_kind
                {
                    let p_v = view_by_id[&p_view];
                    let l_v = view_by_id[&sum_view];
                    let acc_v = acc_view.map(|id| view_by_id[&id]);
                    require_row_major_layout(p_v, "OnlineSoftmax p_view")?;
                    require_row_major_layout(l_v, "OnlineSoftmax sum_view")?;
                    if let Some(av) = acc_v {
                        require_row_major_layout(av, "OnlineSoftmax acc_view")?;
                    }
                    if let Some(mv_id) = mask_view {
                        require_row_major_layout(view_by_id[&mv_id], "OnlineSoftmax mask_view")?;
                    }
                    if let Some(bv_id) = bias_view {
                        require_row_major_layout(view_by_id[&bv_id], "OnlineSoftmax bias_view")?;
                    }
                    let src_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                    let dst_loc = view_ssa[dst].clone();
                    let p_loc = view_ssa[&p_view].clone();
                    let l_loc = view_ssa[&sum_view].clone();
                    let acc_loc = acc_view.map(|id| view_ssa[&id].clone());
                    let mask_loc = mask_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let bias_loc = bias_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let mask_arg = mask_view.zip(mask_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    let bias_arg = bias_view.zip(bias_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    emit_tpu_online_softmax(
                        &mut out,
                        &indent,
                        &mut next_ssa,
                        src_v,
                        dst_v,
                        p_v,
                        l_v,
                        acc_v,
                        mask_arg,
                        bias_arg,
                        &src_loc,
                        &dst_loc,
                        &p_loc,
                        &l_loc,
                        acc_loc.as_ref(),
                        scale_bits,
                        loop_ivs.last().map(|(iv, _)| iv.as_str()),
                    )?;
                    consumer_ring_slice.remove(dst);
                    consumer_ring_slice.remove(&p_view);
                    consumer_ring_slice.remove(&sum_view);
                    if let Some(av_id) = acc_view {
                        consumer_ring_slice.remove(&av_id);
                    }
                    continue;
                }
                if let Some(rime_schedule::tile_graph::SoftmaxBackward {
                    dp_view, lse_view, mask_view, bias_view, vis_view, scale_bits, ..
                }) = red_kind.softmax_backward() {
                    let dp_v = view_by_id[&dp_view];
                    let lse_v = view_by_id[&lse_view];
                    require_row_major_layout(dp_v, "SoftmaxBwd dp_view")?;
                    require_row_major_layout(lse_v, "SoftmaxBwd lse_view")?;
                    let src_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                    let dst_loc = view_ssa[dst].clone();
                    let dp_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, dp_view);
                    let lse_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, lse_view);
                    let mask_loc = mask_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let bias_loc = bias_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let vis_loc = vis_view.map(|id| {
                        if matches!(red_kind, ReduceKind::SoftmaxBwdAccumD { .. }) {
                            view_ssa[&id].clone()
                        } else {
                            resolve_view_ssa(&consumer_ring_slice, &view_ssa, id)
                        }
                    });
                    if let Some(mv_id) = mask_view {
                        require_row_major_layout(view_by_id[&mv_id], "SoftmaxBwd mask_view")?;
                    }
                    if let Some(bv_id) = bias_view {
                        require_row_major_layout(view_by_id[&bv_id], "SoftmaxBwd bias_view")?;
                    }
                    if let Some(vv_id) = vis_view {
                        require_row_major_layout(view_by_id[&vv_id], "SoftmaxBwd vis_view")?;
                    }
                    let mask_arg = mask_view.zip(mask_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    let bias_arg = bias_view.zip(bias_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    let vis_arg = vis_view.zip(vis_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    let d_loc_opt = match red_kind {
                        ReduceKind::SoftmaxBwdGrad {
                            d_view,
                            p_view,
                            d_out_view,
                            ..
                        } => {
                            require_row_major_layout(view_by_id[&d_view], "SoftmaxBwd d_view")?;
                            require_row_major_layout(view_by_id[&p_view], "SoftmaxBwd p_view")?;
                            if let Some(dov_id) = d_out_view {
                                require_row_major_layout(view_by_id[&dov_id], "SoftmaxBwd d_out_view")?;
                            }
                            Some((
                                d_view,
                                resolve_view_ssa(&consumer_ring_slice, &view_ssa, d_view),
                                p_view,
                                view_ssa[&p_view].clone(),
                                d_out_view.map(|id| (id, view_ssa[&id].clone())),
                            ))
                        }
                        _ => None,
                    };
                    let grad_arg = d_loc_opt.as_ref().map(|(dv_id, dloc, pv_id, ploc, dov_opt)| {
                        TpuSoftmaxBwdGradViews {
                            d: (view_by_id[dv_id], dloc),
                            p: (view_by_id[pv_id], ploc),
                            d_out: dov_opt.as_ref().map(|(id, loc)| (view_by_id[id], loc)),
                        }
                    });
                    emit_tpu_softmax_bwd(
                        &mut out,
                        &indent,
                        &mut next_ssa,
                        src_v,
                        dst_v,
                        dp_v,
                        lse_v,
                        mask_arg,
                        bias_arg,
                        vis_arg,
                        grad_arg,
                        &src_loc,
                        &dst_loc,
                        &dp_loc,
                        &lse_loc,
                        scale_bits,
                    )?;
                    consumer_ring_slice.remove(dst);
                    if let ReduceKind::SoftmaxBwdAccumD { vis_view: Some(vv), .. } = red_kind {
                        consumer_ring_slice.remove(&vv);
                    }
                    if let ReduceKind::SoftmaxBwdGrad {
                        p_view,
                        d_out_view,
                        ..
                    } = red_kind
                    {
                        consumer_ring_slice.remove(&p_view);
                        if let Some(dov) = d_out_view {
                            consumer_ring_slice.remove(&dov);
                        }
                    }
                    continue;
                }
                if let ReduceKind::RmsNorm {
                    weight_view,
                    inv_view,
                    eps_bits,
                } = red_kind
                {
                    let src_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                    let dst_loc = view_ssa[dst].clone();
                    let w_loc = weight_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let inv_loc = inv_view.map(|id| view_ssa[&id].clone());
                    if let Some(wv_id) = weight_view {
                        require_row_major_layout(view_by_id[&wv_id], "RmsNorm weight_view")?;
                    }
                    if let Some(iv_id) = inv_view {
                        require_row_major_layout(view_by_id[&iv_id], "RmsNorm inv_view")?;
                    }
                    let w_arg = weight_view.zip(w_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    let inv_arg = inv_view.zip(inv_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    emit_tpu_rms_norm(
                        &mut out,
                        &indent,
                        &mut next_ssa,
                        src_v,
                        dst_v,
                        w_arg,
                        inv_arg,
                        &src_loc,
                        &dst_loc,
                        eps_bits,
                    )?;
                    consumer_ring_slice.remove(dst);
                    if let Some(iv_id) = inv_view {
                        consumer_ring_slice.remove(&iv_id);
                    }
                    continue;
                }
                if let ReduceKind::RmsNormBwd {
                    x_view,
                    inv_view,
                    weight_view,
                    dw_view,
                } = red_kind
                {
                    let x_v = view_by_id[&x_view];
                    let inv_v = view_by_id[&inv_view];
                    require_row_major_layout(x_v, "RmsNormBwd x_view")?;
                    require_row_major_layout(inv_v, "RmsNormBwd inv_view")?;
                    if let Some(wv_id) = weight_view {
                        require_row_major_layout(view_by_id[&wv_id], "RmsNormBwd weight_view")?;
                    }
                    if let Some(dw_id) = dw_view {
                        require_row_major_layout(view_by_id[&dw_id], "RmsNormBwd dw_view")?;
                    }
                    let src_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                    let dst_loc = view_ssa[dst].clone();
                    let x_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, x_view);
                    let inv_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, inv_view);
                    let w_loc = weight_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let dw_loc = dw_view.map(|id| view_ssa[&id].clone());
                    let w_arg = weight_view.zip(w_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    let dw_arg = dw_view.zip(dw_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    emit_tpu_rms_norm_bwd(
                        &mut out,
                        &indent,
                        &mut next_ssa,
                        src_v,
                        dst_v,
                        x_v,
                        inv_v,
                        w_arg,
                        dw_arg,
                        &src_loc,
                        &dst_loc,
                        &x_loc,
                        &inv_loc,
                    )?;
                    consumer_ring_slice.remove(dst);
                    if let Some(dw_id) = dw_view {
                        consumer_ring_slice.remove(&dw_id);
                    }
                    continue;
                }
                if let ReduceKind::ChunkDecay {
                    g_view,
                    scale_bits,
                    mode,
                } = red_kind
                {
                    if let Some(gv_id) = g_view {
                        require_row_major_layout(view_by_id[&gv_id], "ChunkDecay g_view")?;
                    }
                    let src_loc = resolve_view_ssa(&consumer_ring_slice, &view_ssa, *src);
                    let dst_loc = view_ssa[dst].clone();
                    let g_loc = g_view.map(|id| resolve_view_ssa(&consumer_ring_slice, &view_ssa, id));
                    let g_arg = g_view.zip(g_loc.as_ref()).map(|(id, loc)| (view_by_id[&id], loc));
                    emit_tpu_chunk_decay(
                        &mut out,
                        &indent,
                        &mut next_ssa,
                        src_v,
                        dst_v,
                        g_arg,
                        &src_loc,
                        &dst_loc,
                        scale_bits,
                        mode,
                    )?;
                    consumer_ring_slice.remove(dst);
                    continue;
                }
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
                let red_op = match red_kind {
                    ReduceKind::Max => {
                        if !is_float_dtype(src_v.dtype) {
                            return Err(TpuLowerError::Lower(
                                "ReduceKind::Max on TPU currently requires floating-point view".into(),
                            ));
                        }
                        let ns = next_ssa("ninf_s");
                        let _ = writeln!(out, "{indent}{ns} = arith.constant 0xFF800000 : f32");
                        let elem = crate::layout::scalar_dtype_to_mlir(src_v.dtype);
                        let init_s = if src_v.dtype != ScalarDType::F32 {
                            let cvt = scalar_cast_op(ScalarDType::F32, src_v.dtype)?;
                            let cs = next_ssa("ninf_c");
                            let _ = writeln!(out, "{indent}{cs} = {cvt} {ns} : f32 to {elem}");
                            cs
                        } else {
                            ns
                        };
                        let _ = writeln!(out, "{indent}{vz} = vector.broadcast {init_s} : {elem} to {red_vty}");
                        "maximumf"
                    }
                    _ => {
                        let _ = writeln!(out, "{indent}{vz} = arith.constant dense<{zero_lit}> : {red_vty}");
                        "add"
                    }
                };
                let _ = writeln!(
                    out,
                    "{indent}{vo} = vector.multi_reduction <{red_op}>, {vs}, {vz} [{axis}] : {src_vty} to {red_vty}"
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
                loop_ivs.push((iv, *trip_count_hint));
                loop_depth += 1;
            }
            ScheduleOp::LoopEnd { .. } => {
                loop_ivs.pop();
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
                unreachable!("rejected by verify_tiled_tpu_program");
            }
        }
    }

    if !pending_dmas.is_empty() {
        return Err(TpuLowerError::Lower(format!(
            "unawaited ring DMA transfers at kernel exit: {:?}",
            pending_dmas.keys().collect::<Vec<_>>()
        )));
    }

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
    use rime_schedule::tile_graph::GridAxis;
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
            assert_eq!(art.mlir_blake3, compute_mlir_blake3(&art.mlir_text));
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

        // 3. Odd-tail HBM overhang must be refused explicitly on TPU (no silent OOB slice).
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
        assert!(matches!(
            MosaicTpuLowerer.lower_tiled(&odd_gemm, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedOp { .. }))
        ));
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
        assert!(matches!(
            MosaicTpuLowerer.lower_tiled(&single_oh_gemm, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedOp { .. }))
        ));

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
        assert_eq!(flash_art.block_spec.launch_bounds, [1, 1, 1]);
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
            assert_eq!(bwd_art.mlir_blake3, compute_mlir_blake3(&bwd_art.mlir_text));

            let rn_art = MosaicTpuLowerer
                .lower_tiled(&rms_norm, &target)
                .unwrap_or_else(|e| panic!("RMSNorm on {target} failed: {e}"));
            assert_eq!(rn_art.block_spec.grid, [2, 1, 1]);
            assert_eq!(rn_art.mlir_blake3, compute_mlir_blake3(&rn_art.mlir_text));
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
            assert_eq!(rnb_art.mlir_blake3, compute_mlir_blake3(&rnb_art.mlir_text));

            let rg_art = MosaicTpuLowerer
                .lower_tiled(&rec_gated, &target)
                .unwrap_or_else(|e| panic!("Gated chunk rec on {target} failed: {e}"));
            assert_eq!(rg_art.block_spec.grid, [1, 1, 1]);
            assert_eq!(rg_art.mlir_blake3, compute_mlir_blake3(&rg_art.mlir_text));

            let rl_art = MosaicTpuLowerer
                .lower_tiled(&rec_lin, &target)
                .unwrap_or_else(|e| panic!("Linear chunk rec on {target} failed: {e}"));
            assert_eq!(rl_art.block_spec.grid, [1, 1, 1]);
            assert_eq!(rl_art.mlir_blake3, compute_mlir_blake3(&rl_art.mlir_text));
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
        assert!(matches!(
            MosaicTpuLowerer.lower_tiled(&moe_gmm_irr, &TargetSm::TpuV6e),
            Err(TpuLowerError::Verify(TpuVerifyError::UnsupportedOp { .. }))
        ));
        for target in [TargetSm::TpuV5e, TargetSm::TpuV5p, TargetSm::TpuV6e, TargetSm::Tpu7x] {
            let rt_art = MosaicTpuLowerer
                .lower_tiled(&rec_fwd_tape, &target)
                .unwrap_or_else(|e| panic!("Chunk rec fwd tape on {target} failed: {e}"));
            assert_eq!(rt_art.block_spec.grid, [1, 1, 1]);
            assert_eq!(rt_art.mlir_blake3, compute_mlir_blake3(&rt_art.mlir_text));

            let rb_art = MosaicTpuLowerer
                .lower_tiled(&rec_bwd, &target)
                .unwrap_or_else(|e| panic!("Chunk rec bwd on {target} failed: {e}"));
            assert_eq!(rb_art.block_spec.grid, [1, 1, 1]);
            assert_eq!(rb_art.mlir_blake3, compute_mlir_blake3(&rb_art.mlir_text));

            let gm_art = MosaicTpuLowerer
                .lower_tiled(&moe_gmm, &target)
                .unwrap_or_else(|e| panic!("Grouped GEMM on {target} failed: {e}"));
            assert_eq!(gm_art.block_spec.grid, [2, 2, 4]);
            assert_eq!(gm_art.mlir_blake3, compute_mlir_blake3(&gm_art.mlir_text));

            let ffm_art = MosaicTpuLowerer
                .lower_tiled(&fa_fwd_masked, &target)
                .unwrap_or_else(|e| panic!("Masked/biased FA fwd on {target} failed: {e}"));
            assert_eq!(ffm_art.block_spec.grid, [2, 1, 1]);
            assert_eq!(ffm_art.mlir_blake3, compute_mlir_blake3(&ffm_art.mlir_text));
        }
    }
}
