//! Mosaic TPU MLIR lowering for canonical `TileOpAttachment::Hook` ops (P0 `21575` / `XAM-7`).
//!
//! Parses `rime_schedule::hook_ir::Program`, allocates per-op scratch VMEM/SMEM buffers when a
//! hook reads HBM inputs/sides or writes an HBM output (such as `TiledProgram::with_output_hook`),
//! stages bounded tile windows via the shared ragged-tail DMA emitter, broadcasts side operands
//! according to `hook_ir::Index { group, row, col }`, and lowers every typed `hook_ir::Node`
//! directly into MLIR `vector`/`arith`/`math` ops.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rime_schedule::hook_ir::{
    Axis, Binary, Bits, Compare, Convert, Coordinate, Dtype as HookDtype, Index as HookIndex,
    Kind, Logic, Node, Program as HookProgram, Unary,
};
use rime_schedule::ir::{BufferId, MemorySpace, ScalarDType, ScheduleOp, TensorView, TpuCapabilities};
use rime_schedule::tile_graph::{TileOpAttachment, TiledProgram, TiledProgramReport, ViewTileMap};

use crate::layout::{
    derive_tpu_tile_layout, format_mlir_vector, format_tpu_memref_shape, format_tpu_smem_scalar,
    scalar_dtype_to_mlir, storage_dtype,
};
use crate::mlir::{
    TpuLowerError, emit_tpu_axis_offset, emit_tpu_bounded_hbm_load, emit_tpu_bounded_hbm_store,
    emit_zero_inactive_lanes, is_smem_scalar_view, repeated_tokens, scalar_cast_op,
};
use crate::tpu_verify::TpuAxisTail;

/// Pre-allocated VMEM/SMEM scratch params for one `TileOpAttachment::Hook` op.
/// Per-side VMEM/SMEM staging buffer `(ssa, memref_ty, tile_shape, is_smem)`.
pub(crate) type SideScratchSlot = (String, String, Vec<u64>, bool);

pub(crate) struct HookOpScratch {
    /// Optional VMEM staging buffer when primary `inputs[0]` lives in HBM.
    pub primary_vmem: Option<(String, String, Vec<u64>)>,
    /// Optional VMEM staging buffer when `output` lives in HBM (e.g. `with_output_hook`).
    pub output_vmem: Option<(String, String, Vec<u64>)>,
    /// Optional per-side VMEM/SMEM staging buffer when the side operand lives in HBM.
    pub side_scratches: Vec<Option<SideScratchSlot>>,
}

/// Computes the local VMEM tile shape `[R, C]` (or `[N]`) for a hook's primary/output tile,
/// squeezing a leading unit group dimension if present.
pub(crate) fn hook_tile_shape(out_v: &TensorView) -> Vec<u64> {
    if out_v.shape.len() == 3 && out_v.shape[0] == 1 {
        vec![out_v.shape[1], out_v.shape[2]]
    } else {
        out_v.shape.clone()
    }
}

/// Computes the local staged shape for one hook side operand over a `(tile_r, tile_c)` tile.
fn side_stage_shape(
    index: HookIndex,
    tile_r: u64,
    tile_c: u64,
    side_global_shape: &[u64],
) -> Result<Vec<u64>, TpuLowerError> {
    let mut dims = Vec::new();
    let mut g_idx = usize::from(index.group);
    for (axis, tdim) in [(index.row, tile_r), (index.col, tile_c)] {
        match axis {
            Axis::Broadcast => {}
            Axis::Block(1) | Axis::Part { .. } | Axis::Parts(_) => {
                dims.push(tdim);
                g_idx += 1;
            }
            Axis::Block(span) => {
                let s = u64::from(span);
                if !tdim.is_multiple_of(s) {
                    return Err(TpuLowerError::Lower(format!(
                        "TPU hook Axis::Block({span}) requires tile dim {tdim} divisible by {span}"
                    )));
                }
                dims.push(tdim / s);
                g_idx += 1;
            }
            Axis::Periodic(p) => {
                let p64 = u64::from(p);
                if !tdim.is_multiple_of(p64) {
                    return Err(TpuLowerError::Lower(format!(
                        "TPU hook Axis::Periodic({p}) requires tile dim {tdim} divisible by {p}"
                    )));
                }
                dims.push(p64);
                g_idx += 1;
            }
            Axis::Slot { .. } | Axis::Slots(_) => {
                // Single-slot entry (squeezed on matrix sides; scalar `[1]` in SMEM when rank-0).
                g_idx += 1;
            }
            Axis::Member { span, .. } => {
                let s = u64::from(span);
                if !tdim.is_multiple_of(s) {
                    return Err(TpuLowerError::Lower(format!(
                        "TPU hook Axis::Member(span={span}) requires tile dim {tdim} divisible by {span}"
                    )));
                }
                dims.push(tdim / s);
                g_idx += 2;
            }
        }
    }
    let _ = (g_idx, side_global_shape);
    if dims.is_empty() {
        dims.push(1);
    }
    Ok(dims)
}

/// Plans all scratch VMEM/SMEM parameters needed by `TileOpAttachment::Hook` ops in `prog`,
/// returning `(scratches_by_op, extra_vmem_bytes)`.
pub(crate) fn plan_hook_scratches(
    prog: &TiledProgram,
    view_by_id: &BTreeMap<BufferId, &TensorView>,
    tiled_report: &TiledProgramReport,
    caps: TpuCapabilities,
) -> Result<(BTreeMap<usize, HookOpScratch>, u64), TpuLowerError> {
    let mut scratches = BTreeMap::new();
    let mut extra_vmem = 0u64;
    for (&op_idx, att) in &prog.op_attachments {
        let TileOpAttachment::Hook { program_canonical } = att else {
            continue;
        };
        let ScheduleOp::Elementwise { inputs, output, .. } = &prog.schedule.ops[op_idx] else {
            continue;
        };
        let hprog = HookProgram::parse(program_canonical)
            .map_err(|e| TpuLowerError::Lower(format!("invalid Hook program: {e}")))?;
        let out_v = view_by_id[output];
        let prim_v = view_by_id[&inputs[0]];
        let tshape = hook_tile_shape(out_v);
        let (tile_r, tile_c) = match tshape.as_slice() {
            [n] => (1u64, *n),
            [r, c] => (*r, *c),
            other => {
                return Err(TpuLowerError::Lower(format!(
                    "TPU hook expects 1D or 2D local tile, got {other:?}"
                )));
            }
        };

        let account_vmem = |shape: &[u64], dtype: ScalarDType| -> Result<u64, TpuLowerError> {
            let mut tv = TensorView::row_major(0, dtype, shape.to_vec(), &vec!["d"; shape.len()], MemorySpace::Vmem, false);
            tv.major_to_minor = (0..shape.len() as u32).collect();
            let tl = derive_tpu_tile_layout(&tv, caps).map_err(TpuLowerError::Lower)?;
            Ok(tl.vmem_bytes)
        };

        let primary_vmem = if prim_v.space == MemorySpace::Gmem {
            let pshape = hook_tile_shape(prim_v);
            let ssa = format!("%hkin_{op_idx}");
            let ty = format_tpu_memref_shape(&pshape, prim_v.dtype, MemorySpace::Vmem, None)
                .map_err(TpuLowerError::Lower)?;
            extra_vmem = extra_vmem.saturating_add(account_vmem(&pshape, prim_v.dtype)?);
            Some((ssa, ty, pshape))
        } else {
            None
        };

        let output_vmem = if out_v.space == MemorySpace::Gmem {
            let ssa = format!("%hkout_{op_idx}");
            let ty = format_tpu_memref_shape(&tshape, out_v.dtype, MemorySpace::Vmem, None)
                .map_err(TpuLowerError::Lower)?;
            extra_vmem = extra_vmem.saturating_add(account_vmem(&tshape, out_v.dtype)?);
            Some((ssa, ty, tshape.clone()))
        } else {
            None
        };

        let mut side_scratches = Vec::with_capacity(hprog.sides().len());
        for (si, (&sv_id, side)) in inputs[1..].iter().zip(hprog.sides()).enumerate() {
            let sv = view_by_id[&sv_id];
            if sv.space == MemorySpace::Gmem {
                let sg = tiled_report
                    .global_shapes
                    .get(&sv_id)
                    .map_or(sv.shape.as_slice(), Vec::as_slice);
                let sshape = side_stage_shape(side.index, tile_r, tile_c, sg)?;
                let is_smem = sshape == [1];
                let ssa = format!("%hks_{op_idx}_{si}");
                let ty = if is_smem {
                    format_tpu_smem_scalar(sv.dtype)
                } else {
                    extra_vmem = extra_vmem.saturating_add(account_vmem(&sshape, sv.dtype)?);
                    format_tpu_memref_shape(&sshape, sv.dtype, MemorySpace::Vmem, None)
                        .map_err(TpuLowerError::Lower)?
                };
                side_scratches.push(Some((ssa, ty, sshape, is_smem)));
            } else {
                side_scratches.push(None);
            }
        }
        scratches.insert(op_idx, HookOpScratch { primary_vmem, output_vmem, side_scratches });
    }
    Ok((scratches, extra_vmem))
}

/// Emits bounded HBM->VMEM/SMEM staging for a hook side operand given `(g_off?, r_off, c_off)`.
#[allow(clippy::too_many_arguments)]
fn emit_stage_hook_side(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    sv: &TensorView,
    sv_base: &(String, String),
    sv_gshape: &[u64],
    dst_ssa: &str,
    dst_ty: &str,
    dst_shape: &[u64],
    is_smem: bool,
    index: HookIndex,
    entry_override: Option<u16>,
    g_off: Option<&str>,
    r_off: &str,
    c_off: &str,
    global_rows: u64,
    global_cols: u64,
    tile_r: u64,
    tile_c: u64,
) -> Result<(), TpuLowerError> {
    // Build per-HBM-axis `(phys_offset, logical_offset, full_tile_len, logical_gdim, is_squeezed)`.
    // For `Axis::Part`, `logical_off_i32` and `logical_gdim` track the per-part coordinates
    // `[0..global_ext)` while `off_i32` adds the physical part base `at * global_ext`, so tail
    // bounds clamp within the active part rather than the whole concatenated side buffer.
    struct SideAxis {
        off_i32: String,
        logical_off_i32: String,
        full_len: u64,
        logical_gdim: u64,
        squeezed: bool,
    }
    let mut axes: Vec<SideAxis> = Vec::with_capacity(sv_gshape.len());
    let mut ax_i = 0usize;
    if index.group {
        let goff = g_off.unwrap_or("%c0_i32").to_string();
        axes.push(SideAxis {
            off_i32: goff.clone(),
            logical_off_i32: goff,
            full_len: 1,
            logical_gdim: sv_gshape[ax_i],
            squeezed: true,
        });
        ax_i += 1;
    }

    let push_coord_axis = |out: &mut String,
                           next_ssa: &mut dyn FnMut(&str) -> String,
                           axes: &mut Vec<SideAxis>,
                           ax_i: &mut usize,
                           axis: Axis,
                           off: &str,
                           global_ext: u64,
                           tile_ext: u64|
     -> Result<(), TpuLowerError> {
        let effective = match entry_override {
            Some(e) => axis.at_entry(e),
            None => axis,
        };
        match effective {
            Axis::Broadcast => {}
            Axis::Block(1) => {
                axes.push(SideAxis {
                    off_i32: off.to_string(),
                    logical_off_i32: off.to_string(),
                    full_len: tile_ext,
                    logical_gdim: sv_gshape[*ax_i],
                    squeezed: false,
                });
                *ax_i += 1;
            }
            Axis::Block(span) => {
                let c_sp = next_ssa("hsp");
                let div = next_ssa("hbo");
                let _ = writeln!(out, "{indent}{c_sp} = arith.constant {span} : i32");
                let _ = writeln!(out, "{indent}{div} = arith.divui {off}, {c_sp} : i32");
                axes.push(SideAxis {
                    off_i32: div.clone(),
                    logical_off_i32: div,
                    full_len: tile_ext / u64::from(span),
                    logical_gdim: sv_gshape[*ax_i],
                    squeezed: false,
                });
                *ax_i += 1;
            }
            Axis::Periodic(p) => {
                axes.push(SideAxis {
                    off_i32: "%c0_i32".into(),
                    logical_off_i32: "%c0_i32".into(),
                    full_len: u64::from(p),
                    logical_gdim: sv_gshape[*ax_i],
                    squeezed: false,
                });
                *ax_i += 1;
            }
            Axis::Slot { at, .. } => {
                let c_at = next_ssa("hsat");
                let _ = writeln!(out, "{indent}{c_at} = arith.constant {at} : i32");
                axes.push(SideAxis {
                    off_i32: c_at.clone(),
                    logical_off_i32: c_at,
                    full_len: 1,
                    logical_gdim: sv_gshape[*ax_i],
                    squeezed: true,
                });
                *ax_i += 1;
            }
            Axis::Slots(_) => {
                return Err(TpuLowerError::Lower(
                    "hook Slots side requires Node::Entry indexing".into(),
                ));
            }
            Axis::Part { at, .. } => {
                let base = i32::try_from(u64::from(at).saturating_mul(global_ext))
                    .map_err(|_| TpuLowerError::Lower("hook Part offset exceeds i32".into()))?;
                let c_base = next_ssa("hpb");
                let sum = next_ssa("hpo");
                let _ = writeln!(out, "{indent}{c_base} = arith.constant {base} : i32");
                let _ = writeln!(out, "{indent}{sum} = arith.addi {c_base}, {off} : i32");
                axes.push(SideAxis {
                    off_i32: sum,
                    logical_off_i32: off.to_string(),
                    full_len: tile_ext,
                    logical_gdim: global_ext,
                    squeezed: false,
                });
                *ax_i += 1;
            }
            Axis::Member { span, at, .. } => {
                let c_sp = next_ssa("hmsp");
                let div = next_ssa("hmo");
                let c_at = next_ssa("hmat");
                let _ = writeln!(out, "{indent}{c_sp} = arith.constant {span} : i32");
                let _ = writeln!(out, "{indent}{div} = arith.divui {off}, {c_sp} : i32");
                let _ = writeln!(out, "{indent}{c_at} = arith.constant {at} : i32");
                axes.push(SideAxis {
                    off_i32: div.clone(),
                    logical_off_i32: div,
                    full_len: tile_ext / u64::from(span),
                    logical_gdim: sv_gshape[*ax_i],
                    squeezed: false,
                });
                *ax_i += 1;
                axes.push(SideAxis {
                    off_i32: c_at.clone(),
                    logical_off_i32: c_at,
                    full_len: 1,
                    logical_gdim: sv_gshape[*ax_i],
                    squeezed: true,
                });
                *ax_i += 1;
            }
            Axis::Parts(_) => {
                return Err(TpuLowerError::Lower(
                    "hook Parts side requires Node::Entry indexing".into(),
                ));
            }
        }
        Ok(())
    };

    push_coord_axis(out, next_ssa, &mut axes, &mut ax_i, index.row, r_off, global_rows, tile_r)?;
    push_coord_axis(out, next_ssa, &mut axes, &mut ax_i, index.col, c_off, global_cols, tile_c)?;
    if axes.is_empty() {
        axes.push(SideAxis {
            off_i32: "%c0_i32".into(),
            logical_off_i32: "%c0_i32".into(),
            full_len: 1,
            logical_gdim: 1,
            squeezed: false,
        });
    }

    // Build tail descriptors for any side axis whose window can overhang its logical per-part `logical_gdim`.
    let mut tail_info: Vec<(usize, u64, u64, bool)> = Vec::new();
    for (i, ax) in axes.iter().enumerate() {
        if ax.squeezed || ax.full_len == 1 {
            continue;
        }
        if ax.logical_gdim < ax.full_len {
            tail_info.push((i, ax.logical_gdim, ax.logical_gdim, true));
        } else if !ax.logical_gdim.is_multiple_of(ax.full_len) {
            tail_info.push((i, ax.logical_gdim % ax.full_len, ax.logical_gdim - ax.full_len, false));
        }
    }

    // Recursive `scf.if` branch emitter over overhanging side axes.
    #[allow(clippy::too_many_arguments)]
    fn emit_side_branch(
        out: &mut String,
        indent: &str,
        next_ssa: &mut dyn FnMut(&str) -> String,
        sv: &TensorView,
        sv_base: &(String, String),
        dst_ssa: &str,
        dst_ty: &str,
        dst_shape: &[u64],
        is_smem: bool,
        offs: &[String],
        logical_offs: &[String],
        squeezed: &[bool],
        cur_dims: &mut [u64],
        tail_info: &[(usize, u64, u64, bool)],
    ) -> Result<(), TpuLowerError> {
        if let Some((&(ax_idx, tail_len, full_lim, always_tail), rest)) = tail_info.split_first() {
            if always_tail {
                let prev = cur_dims[ax_idx];
                cur_dims[ax_idx] = tail_len;
                emit_side_branch(out, indent, next_ssa, sv, sv_base, dst_ssa, dst_ty, dst_shape, is_smem, offs, logical_offs, squeezed, cur_dims, rest)?;
                cur_dims[ax_idx] = prev;
            } else {
                let c_lim = next_ssa("hsl");
                let is_full = next_ssa("hsf");
                let _ = writeln!(out, "{indent}{c_lim} = arith.constant {full_lim} : i32");
                let _ = writeln!(out, "{indent}{is_full} = arith.cmpi ule, {}, {c_lim} : i32", logical_offs[ax_idx]);
                let _ = writeln!(out, "{indent}scf.if {is_full} {{");
                let sub = format!("{indent}  ");
                emit_side_branch(out, &sub, next_ssa, sv, sv_base, dst_ssa, dst_ty, dst_shape, is_smem, offs, logical_offs, squeezed, cur_dims, rest)?;
                let _ = writeln!(out, "{indent}}} else {{");
                let prev = cur_dims[ax_idx];
                cur_dims[ax_idx] = tail_len;
                emit_side_branch(out, &sub, next_ssa, sv, sv_base, dst_ssa, dst_ty, dst_shape, is_smem, offs, logical_offs, squeezed, cur_dims, rest)?;
                cur_dims[ax_idx] = prev;
                let _ = writeln!(out, "{indent}}}");
            }
            return Ok(());
        }

        let hbm_slice_ty = format_tpu_memref_shape(cur_dims, sv.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let mut h_ssa = next_ssa("hks_sl");
        let _ = writeln!(
            out,
            "{indent}{h_ssa} = tpu.memref_slice {}[{}] : {} -> {hbm_slice_ty}",
            sv_base.0,
            offs.join(", "),
            sv_base.1
        );
        let mut h_ty = hbm_slice_ty;
        let live_vmem_dims: Vec<u64> = cur_dims
            .iter()
            .zip(squeezed)
            .filter_map(|(&d, &sq)| (!sq).then_some(d))
            .collect();
        let live_vmem_dims = if live_vmem_dims.is_empty() { vec![1] } else { live_vmem_dims };
        if live_vmem_dims.len() != cur_dims.len() {
            let sq_ty = format_tpu_memref_shape(&live_vmem_dims, sv.dtype, MemorySpace::Gmem, None)
                .map_err(TpuLowerError::Lower)?;
            let sq = next_ssa("hks_sq");
            let _ = writeln!(out, "{indent}{sq} = tpu.memref_squeeze {h_ssa} : {h_ty} -> {sq_ty}");
            h_ssa = sq;
            h_ty = sq_ty;
        }
        let is_tail = !is_smem && live_vmem_dims.as_slice() != dst_shape;
        let (v_ssa, v_ty) = if is_tail {
            let vt_ty = format_tpu_memref_shape(&live_vmem_dims, sv.dtype, MemorySpace::Vmem, None)
                .map_err(TpuLowerError::Lower)?;
            let vs = next_ssa("hks_vt");
            let zoffs = repeated_tokens("%c0_i32", dst_shape.len());
            let _ = writeln!(out, "{indent}{vs} = tpu.memref_slice {dst_ssa}[{zoffs}] : {dst_ty} -> {vt_ty}");
            (vs, vt_ty)
        } else {
            (dst_ssa.to_string(), dst_ty.to_string())
        };
        let sem = next_ssa("hks_sem");
        let sem_ty = "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>";
        let _ = writeln!(out, "{indent}{sem} = tpu.sem_alloc : {sem_ty}");
        let _ = writeln!(
            out,
            "{indent}tpu.enqueue_dma source({h_ssa} : {h_ty}) target({v_ssa} : {v_ty}) target_semaphore({sem} : {sem_ty}) <{{priority = 0 : i32, strict_ordering = false}}>"
        );
        let _ = writeln!(
            out,
            "{indent}tpu.wait_dma source({h_ssa} : {h_ty}) target({v_ssa} : {v_ty}) target_semaphore({sem} : {sem_ty}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
        );
        if is_tail {
            emit_zero_inactive_lanes(out, indent, next_ssa, dst_shape, sv.dtype, dst_ssa, dst_ty, &live_vmem_dims)?;
        }
        Ok(())
    }

    let offs: Vec<String> = axes.iter().map(|a| a.off_i32.clone()).collect();
    let logical_offs: Vec<String> = axes.iter().map(|a| a.logical_off_i32.clone()).collect();
    let squeezed: Vec<bool> = axes.iter().map(|a| a.squeezed).collect();
    let mut cur_dims: Vec<u64> = axes.iter().map(|a| a.full_len).collect();
    emit_side_branch(
        out, indent, next_ssa, sv, sv_base, dst_ssa, dst_ty, dst_shape, is_smem,
        &offs, &logical_offs, &squeezed, &mut cur_dims, &tail_info,
    )
}

/// Broadcasts a loaded side vector from its staged shape (matching `index`) to the hook's target
/// tile shape (`[R, C]` or `[N]`) in its evaluated `Kind` (`f32`, `i32`, or `i1`).
#[allow(clippy::too_many_arguments)]
fn emit_load_and_broadcast_side(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_ssa: &str,
    src_ty: &str,
    src_shape: &[u64],
    src_dtype: ScalarDType,
    is_smem: bool,
    side_dtype: HookDtype,
    index: HookIndex,
    entry: Option<u16>,
    target_shape: &[u64],
) -> Result<String, TpuLowerError> {
    let kind = side_dtype.kind();
    let target_elem = match kind {
        Kind::F32 => "f32",
        Kind::U32 => "i32",
        Kind::Pred => "i1",
    };
    let target_vty = format!(
        "vector<{}x{target_elem}>",
        target_shape.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
    );

    // 1. Load scalar (`smem` or `[1]`) or vector and convert to the node's semantic `Kind`.
    if is_smem || src_shape == [1] {
        let stor_dt = storage_dtype(src_dtype);
        let stor_elem = scalar_dtype_to_mlir(stor_dt);
        let raw_s = if is_smem {
            let s = next_ssa("hks_ld");
            let _ = writeln!(out, "{indent}{s} = memref.load {src_ssa}[%c0] : {src_ty}");
            s
        } else {
            let v = next_ssa("hks_vld");
            let s = next_ssa("hks_ext");
            let _ = writeln!(out, "{indent}{v} = vector.load {src_ssa}[%c0] : {src_ty}, vector<1x{stor_elem}>");
            let _ = writeln!(out, "{indent}{s} = vector.extract {v}[0] : {stor_elem} from vector<1x{stor_elem}>");
            s
        };
        let conv_s = match kind {
            Kind::F32 => {
                if stor_dt == ScalarDType::F32 {
                    raw_s
                } else {
                    let op = scalar_cast_op(stor_dt, ScalarDType::F32)?;
                    let c = next_ssa("hks_cf");
                    let _ = writeln!(out, "{indent}{c} = {op} {raw_s} : {stor_elem} to f32");
                    c
                }
            }
            Kind::U32 => {
                if stor_dt == ScalarDType::I8 {
                    let c = next_ssa("hks_cu");
                    let _ = writeln!(out, "{indent}{c} = arith.extui {raw_s} : i8 to i32");
                    c
                } else {
                    raw_s
                }
            }
            Kind::Pred => {
                let z = next_ssa("hks_zp");
                let c = next_ssa("hks_cp");
                let _ = writeln!(out, "{indent}{z} = arith.constant 0 : {stor_elem}");
                let _ = writeln!(out, "{indent}{c} = arith.cmpi ne, {raw_s}, {z} : {stor_elem}");
                c
            }
        };
        let bc = next_ssa("hks_bc");
        let _ = writeln!(out, "{indent}{bc} = vector.broadcast {conv_s} : {target_elem} to {target_vty}");
        return Ok(bc);
    }

    let idxs = repeated_tokens("%c0", src_shape.len());
    let raw_vty = format_mlir_vector(src_shape, src_dtype);
    let mut val = next_ssa("hks_ld");
    let _ = writeln!(out, "{indent}{val} = vector.load {src_ssa}[{idxs}] : {src_ty}, {raw_vty}");

    let mut cur_shape = src_shape.to_vec();
    let cur_vty_of = |sh: &[u64], elem: &str| {
        format!(
            "vector<{}x{elem}>",
            sh.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
        )
    };
    let stor_dt = storage_dtype(src_dtype);
    let cur_elem = match kind {
        Kind::F32 => {
            if stor_dt != ScalarDType::F32 {
                let op = scalar_cast_op(stor_dt, ScalarDType::F32)?;
                let dst_vty = cur_vty_of(&cur_shape, "f32");
                let c = next_ssa("hks_cf");
                let _ = writeln!(out, "{indent}{c} = {op} {val} : {raw_vty} to {dst_vty}");
                val = c;
            }
            "f32"
        }
        Kind::U32 => {
            if stor_dt == ScalarDType::I8 {
                let dst_vty = cur_vty_of(&cur_shape, "i32");
                let c = next_ssa("hks_cu");
                let _ = writeln!(out, "{indent}{c} = arith.extui {val} : {raw_vty} to {dst_vty}");
                val = c;
            }
            "i32"
        }
        Kind::Pred => {
            let z = next_ssa("hks_zp");
            let c = next_ssa("hks_cp");
            let _ = writeln!(out, "{indent}{z} = arith.constant dense<0> : {raw_vty}");
            let _ = writeln!(out, "{indent}{c} = arith.cmpi ne, {val}, {z} : {raw_vty}");
            val = c;
            "i1"
        }
    };

    // Extract single entry from an un-staged (VMEM-resident) `Slots(count)` or `Slot { at }` side
    // across either row or col axis (rank-1 vector or rank-2 matrix). HBM sides are already
    // single-slot sliced by `emit_stage_hook_side` and arrive here with `src_shape` squeezed.
    let slot_index = |axis: Axis| -> Option<u16> {
        match (axis, entry) {
            (Axis::Slots(_), Some(e)) => Some(e),
            (Axis::Slot { at, .. }, _) => Some(at),
            _ => None,
        }
    };
    let row_slot = slot_index(index.row);
    let col_slot = slot_index(index.col);
    let is_unit_after_slot = |a: Axis| matches!(a, Axis::Broadcast | Axis::Slot { .. } | Axis::Slots(_));
    // Determine whether the staged VMEM vector still retains a slot axis (`!is_smem` and rank
    // matches raw `index` including slot axes rather than post-DMA squeezed shape).
    let expected_squeezed_rank =
        usize::from(!is_unit_after_slot(index.row)) + usize::from(!is_unit_after_slot(index.col));
    if cur_shape.len() > expected_squeezed_rank {
        if let Some(e) = row_slot {
            if cur_shape.len() == 1 {
                let s = next_ssa("hks_es");
                let b = next_ssa("hks_eb");
                let vty = cur_vty_of(&cur_shape, cur_elem);
                let _ = writeln!(out, "{indent}{s} = vector.extract {val}[{e}] : {cur_elem} from {vty}");
                let _ = writeln!(out, "{indent}{b} = vector.broadcast {s} : {cur_elem} to {target_vty}");
                return Ok(b);
            }
            let vty = cur_vty_of(&cur_shape, cur_elem);
            let sub_ty = cur_vty_of(&cur_shape[1..], cur_elem);
            let ext = next_ssa("hks_er");
            let _ = writeln!(out, "{indent}{ext} = vector.extract {val}[{e}] : {sub_ty} from {vty}");
            val = ext;
            cur_shape.remove(0);
        }
        if let Some(e) = col_slot {
            if cur_shape.len() == 1 {
                let s = next_ssa("hks_es");
                let b = next_ssa("hks_eb");
                let vty = cur_vty_of(&cur_shape, cur_elem);
                let _ = writeln!(out, "{indent}{s} = vector.extract {val}[{e}] : {cur_elem} from {vty}");
                let _ = writeln!(out, "{indent}{b} = vector.broadcast {s} : {cur_elem} to {target_vty}");
                return Ok(b);
            }
            let rows = cur_shape[0];
            let vty = cur_vty_of(&cur_shape, cur_elem);
            let slice_ty = cur_vty_of(&[rows, 1], cur_elem);
            let flat_ty = cur_vty_of(&[rows], cur_elem);
            let ex = next_ssa("hks_ec");
            let sc = next_ssa("hks_ecs");
            let _ = writeln!(
                out,
                "{indent}{ex} = vector.extract_strided_slice {val} offsets = [0, {e}], sizes = [{rows}, 1], strides = [1, 1] : {vty} to {slice_ty}"
            );
            let _ = writeln!(out, "{indent}{sc} = vector.shape_cast {ex} : {slice_ty} to {flat_ty}");
            val = sc;
            cur_shape = vec![rows];
        }
    }

    // Expand `Block(span > 1)` / `Periodic(p)` along each present dimension to full tile extent,
    // then shape_cast + broadcast to `target_shape`.
    let (tile_r, tile_c) = match target_shape {
        [n] => (1u64, *n),
        [r, c] => (*r, *c),
        _ => unreachable!(),
    };
    let row_eff = entry.map_or(index.row, |e| index.row.at_entry(e));
    let col_eff = entry.map_or(index.col, |e| index.col.at_entry(e));

    // Helper expanding 1D vector along Block(span)/Periodic(p) when it has rank 1.
    if cur_shape.len() == 1 {
        let (eff, tdim) = if !is_unit_after_slot(row_eff) && is_unit_after_slot(col_eff) {
            (row_eff, tile_r)
        } else {
            (col_eff, tile_c)
        };
        match eff {
            Axis::Block(span) | Axis::Member { span, .. } if span > 1 => {
                let s = u64::from(span);
                let nblk = cur_shape[0];
                let from_ty = cur_vty_of(&[nblk], cur_elem);
                let mid1 = cur_vty_of(&[nblk, 1], cur_elem);
                let mid2 = cur_vty_of(&[nblk, s], cur_elem);
                let to_ty = cur_vty_of(&[tdim], cur_elem);
                let sc1 = next_ssa("hkb1");
                let bc = next_ssa("hkb2");
                let sc2 = next_ssa("hkb3");
                let _ = writeln!(out, "{indent}{sc1} = vector.shape_cast {val} : {from_ty} to {mid1}");
                let _ = writeln!(out, "{indent}{bc} = vector.broadcast {sc1} : {mid1} to {mid2}");
                let _ = writeln!(out, "{indent}{sc2} = vector.shape_cast {bc} : {mid2} to {to_ty}");
                val = sc2;
                cur_shape = vec![tdim];
            }
            Axis::Periodic(p) => {
                let p64 = u64::from(p);
                let reps = tdim / p64;
                let from_ty = cur_vty_of(&[p64], cur_elem);
                let mid = cur_vty_of(&[reps, p64], cur_elem);
                let to_ty = cur_vty_of(&[tdim], cur_elem);
                let bc = next_ssa("hkp1");
                let sc = next_ssa("hkp2");
                let _ = writeln!(out, "{indent}{bc} = vector.broadcast {val} : {from_ty} to {mid}");
                let _ = writeln!(out, "{indent}{sc} = vector.shape_cast {bc} : {mid} to {to_ty}");
                val = sc;
                cur_shape = vec![tdim];
            }
            _ => {}
        }
    }

    if cur_shape.as_slice() == target_shape {
        return Ok(val);
    }
    if target_shape.len() == 2 && cur_shape.len() == 1 {
        let from_ty = cur_vty_of(&cur_shape, cur_elem);
        if !is_unit_after_slot(row_eff) && is_unit_after_slot(col_eff) {
            let col1_ty = cur_vty_of(&[tile_r, 1], cur_elem);
            let sc = next_ssa("hk_rc");
            let bc = next_ssa("hk_rbc");
            let _ = writeln!(out, "{indent}{sc} = vector.shape_cast {val} : {from_ty} to {col1_ty}");
            let _ = writeln!(out, "{indent}{bc} = vector.broadcast {sc} : {col1_ty} to {target_vty}");
            return Ok(bc);
        }
        let bc = next_ssa("hk_cbc");
        let _ = writeln!(out, "{indent}{bc} = vector.broadcast {val} : {from_ty} to {target_vty}");
        return Ok(bc);
    }
    Err(TpuLowerError::Lower(format!(
        "TPU hook cannot broadcast side shape {cur_shape:?} to {target_shape:?}"
    )))
}

/// Evaluates any side-/coordinate-free `hook_ir::Node` (`Constant`, `Integer`, `Bits`, `Convert`,
/// `Unary`, `Binary`, `Compare`, `Logic`, `Not`, `Select`, `Round`) on `tshape`-shaped vectors.
#[allow(clippy::too_many_arguments)]
fn emit_tpu_pure_hook_node(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    node: Node,
    vals: &[(String, Kind)],
    tshape: &[u64],
    f32_vty: &str,
    i32_vty: &str,
    i1_vty: &str,
) -> Result<(String, Kind), TpuLowerError> {
    let pair = match node {
        Node::Constant(bits) => {
            let cs = next_ssa("hk_cs");
            let cv = next_ssa("hk_cv");
            let _ = writeln!(out, "{indent}{cs} = arith.constant 0x{bits:08X} : f32");
            let _ = writeln!(out, "{indent}{cv} = vector.broadcast {cs} : f32 to {f32_vty}");
            (cv, Kind::F32)
        }
        Node::Integer(val) => {
            let is = next_ssa("hk_is");
            let iv = next_ssa("hk_iv");
            let _ = writeln!(out, "{indent}{is} = arith.constant {} : i32", val as i32);
            let _ = writeln!(out, "{indent}{iv} = vector.broadcast {is} : i32 to {i32_vty}");
            (iv, Kind::U32)
        }
        Node::Bits(op, a, b) => {
            let (ref av, _) = vals[a.index()];
            let (ref bv, _) = vals[b.index()];
            match op {
                Bits::Shl | Bits::Shr => {
                    // Canonical shift semantics (`hook_ir::Program::at_code`): shifts >= 32
                    // yield 0 rather than MLIR/LLVM poison.
                    let c32 = next_ssa("hk_s32");
                    let c31 = next_ssa("hk_s31");
                    let cz = next_ssa("hk_sz");
                    let in_rng = next_ssa("hk_sok");
                    let safe_sh = next_ssa("hk_sh");
                    let shifted = next_ssa("hk_sv");
                    let r = next_ssa("hk_bt");
                    let mnem = if matches!(op, Bits::Shl) { "arith.shli" } else { "arith.shrui" };
                    let _ = writeln!(out, "{indent}{c32} = arith.constant dense<32> : {i32_vty}");
                    let _ = writeln!(out, "{indent}{c31} = arith.constant dense<31> : {i32_vty}");
                    let _ = writeln!(out, "{indent}{cz} = arith.constant dense<0> : {i32_vty}");
                    let _ = writeln!(out, "{indent}{in_rng} = arith.cmpi ult, {bv}, {c32} : {i32_vty}");
                    let _ = writeln!(out, "{indent}{safe_sh} = arith.andi {bv}, {c31} : {i32_vty}");
                    let _ = writeln!(out, "{indent}{shifted} = {mnem} {av}, {safe_sh} : {i32_vty}");
                    let _ = writeln!(out, "{indent}{r} = arith.select {in_rng}, {shifted}, {cz} : {i1_vty}, {i32_vty}");
                    (r, Kind::U32)
                }
                _ => {
                    let mnem = match op {
                        Bits::And => "arith.andi",
                        Bits::Or => "arith.ori",
                        Bits::Xor => "arith.xori",
                        Bits::Add => "arith.addi",
                        Bits::Sub => "arith.subi",
                        Bits::Mul => "arith.muli",
                        Bits::Shl | Bits::Shr => unreachable!(),
                    };
                    let r = next_ssa("hk_bt");
                    let _ = writeln!(out, "{indent}{r} = {mnem} {av}, {bv} : {i32_vty}");
                    (r, Kind::U32)
                }
            }
        }
        Node::Convert(op, a) => {
            let (ref av, _) = vals[a.index()];
            match op {
                Convert::ToF32 => {
                    let r = next_ssa("hk_cv");
                    let _ = writeln!(out, "{indent}{r} = arith.uitofp {av} : {i32_vty} to {f32_vty}");
                    (r, Kind::F32)
                }
                Convert::ToU32 => {
                    // Canonical saturating `f32 as u32` (`hook_ir::Program::at_code`):
                    // `NaN` / `<= 0` -> `0`, `>= 2^32` -> `u32::MAX` (`-1` i32), avoiding
                    // `arith.fptoui` poison on negative/NaN/overflowing inputs.
                    let zf = next_ssa("hk_uz");
                    let lim = next_ssa("hk_ulim");
                    let pos = next_ssa("hk_upos");
                    let lt_hi = next_ssa("hk_uhi");
                    let in_rng = next_ssa("hk_uok");
                    let clamped = next_ssa("hk_ucl");
                    let raw = next_ssa("hk_uraw");
                    let ge_hi = next_ssa("hk_uge");
                    let umax = next_ssa("hk_umax");
                    let r = next_ssa("hk_cv");
                    let _ = writeln!(out, "{indent}{zf} = arith.constant dense<0.000000e+00> : {f32_vty}");
                    let _ = writeln!(out, "{indent}{lim} = arith.constant dense<4.294967296e+09> : {f32_vty}");
                    let _ = writeln!(out, "{indent}{pos} = arith.cmpf ogt, {av}, {zf} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{lt_hi} = arith.cmpf olt, {av}, {lim} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{in_rng} = arith.andi {pos}, {lt_hi} : {i1_vty}");
                    let _ = writeln!(out, "{indent}{clamped} = arith.select {in_rng}, {av}, {zf} : {i1_vty}, {f32_vty}");
                    let _ = writeln!(out, "{indent}{raw} = arith.fptoui {clamped} : {f32_vty} to {i32_vty}");
                    let _ = writeln!(out, "{indent}{ge_hi} = arith.cmpf oge, {av}, {lim} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{umax} = arith.constant dense<-1> : {i32_vty}");
                    let _ = writeln!(out, "{indent}{r} = arith.select {ge_hi}, {umax}, {raw} : {i1_vty}, {i32_vty}");
                    (r, Kind::U32)
                }
                Convert::FromBits => {
                    let r = next_ssa("hk_cv");
                    let _ = writeln!(out, "{indent}{r} = arith.bitcast {av} : {i32_vty} to {f32_vty}");
                    (r, Kind::F32)
                }
                Convert::ToBits => {
                    let r = next_ssa("hk_cv");
                    let _ = writeln!(out, "{indent}{r} = arith.bitcast {av} : {f32_vty} to {i32_vty}");
                    (r, Kind::U32)
                }
            }
        }
        Node::Unary(op, a) => {
            let (ref av, _) = vals[a.index()];
            let r = match op {
                Unary::Neg => { let r = next_ssa("hk_neg"); let _ = writeln!(out, "{indent}{r} = arith.negf {av} : {f32_vty}"); r }
                Unary::Abs => { let r = next_ssa("hk_abs"); let _ = writeln!(out, "{indent}{r} = math.absf {av} : {f32_vty}"); r }
                Unary::Exp => { let r = next_ssa("hk_exp"); let _ = writeln!(out, "{indent}{r} = math.exp {av} : {f32_vty}"); r }
                Unary::Exp2 => { let r = next_ssa("hk_e2"); let _ = writeln!(out, "{indent}{r} = math.exp2 {av} : {f32_vty}"); r }
                Unary::Log => { let r = next_ssa("hk_log"); let _ = writeln!(out, "{indent}{r} = math.log {av} : {f32_vty}"); r }
                Unary::Log2 => { let r = next_ssa("hk_l2"); let _ = writeln!(out, "{indent}{r} = math.log2 {av} : {f32_vty}"); r }
                Unary::Sqrt => { let r = next_ssa("hk_sq"); let _ = writeln!(out, "{indent}{r} = math.sqrt {av} : {f32_vty}"); r }
                Unary::Rsqrt => { let r = next_ssa("hk_rsq"); let _ = writeln!(out, "{indent}{r} = math.rsqrt {av} : {f32_vty}"); r }
                Unary::Tanh => { let r = next_ssa("hk_th"); let _ = writeln!(out, "{indent}{r} = math.tanh {av} : {f32_vty}"); r }
                Unary::Erf => { let r = next_ssa("hk_erf"); let _ = writeln!(out, "{indent}{r} = math.erf {av} : {f32_vty}"); r }
                Unary::Floor => { let r = next_ssa("hk_fl"); let _ = writeln!(out, "{indent}{r} = math.floor {av} : {f32_vty}"); r }
                Unary::Ceil => { let r = next_ssa("hk_cl"); let _ = writeln!(out, "{indent}{r} = math.ceil {av} : {f32_vty}"); r }
                Unary::RoundEven => { let r = next_ssa("hk_re"); let _ = writeln!(out, "{indent}{r} = math.roundeven {av} : {f32_vty}"); r }
                Unary::Trunc => { let r = next_ssa("hk_tr"); let _ = writeln!(out, "{indent}{r} = math.trunc {av} : {f32_vty}"); r }
                Unary::Recip => {
                    let one = next_ssa("hk_1");
                    let r = next_ssa("hk_rcp");
                    let _ = writeln!(out, "{indent}{one} = arith.constant dense<1.0> : {f32_vty}");
                    let _ = writeln!(out, "{indent}{r} = arith.divf {one}, {av} : {f32_vty}");
                    r
                }
                Unary::Sigmoid | Unary::Silu => {
                    let na = next_ssa("hk_na");
                    let ex = next_ssa("hk_ex");
                    let one = next_ssa("hk_1");
                    let den = next_ssa("hk_dn");
                    let sig = next_ssa("hk_sg");
                    let _ = writeln!(out, "{indent}{na} = arith.negf {av} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{ex} = math.exp {na} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{one} = arith.constant dense<1.0> : {f32_vty}");
                    let _ = writeln!(out, "{indent}{den} = arith.addf {one}, {ex} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{sig} = arith.divf {one}, {den} : {f32_vty}");
                    if matches!(op, Unary::Sigmoid) {
                        sig
                    } else {
                        let ninf_s = next_ssa("hk_nis");
                        let ninf_v = next_ssa("hk_niv");
                        let z = next_ssa("hk_z");
                        let gt = next_ssa("hk_gt");
                        let pr = next_ssa("hk_pr");
                        let r = next_ssa("hk_silu");
                        let _ = writeln!(out, "{indent}{ninf_s} = arith.constant 0xFF800000 : f32");
                        let _ = writeln!(out, "{indent}{ninf_v} = vector.broadcast {ninf_s} : f32 to {f32_vty}");
                        let _ = writeln!(out, "{indent}{z} = arith.constant dense<0.0> : {f32_vty}");
                        let _ = writeln!(out, "{indent}{gt} = arith.cmpf ogt, {av}, {ninf_v} : {f32_vty}");
                        let _ = writeln!(out, "{indent}{pr} = arith.mulf {av}, {sig} : {f32_vty}");
                        let _ = writeln!(out, "{indent}{r} = arith.select {gt}, {pr}, {z} : {i1_vty}, {f32_vty}");
                        r
                    }
                }
                Unary::GeluTanh => {
                    let k0_bits = 0.797_884_6f32.to_bits();
                    let k1_bits = 0.044_715f32.to_bits();
                    let k0s = next_ssa("hk_gk0s");
                    let k0v = next_ssa("hk_gk0");
                    let k1s = next_ssa("hk_gk1s");
                    let k1v = next_ssa("hk_gk1");
                    let a2 = next_ssa("hk_ga2");
                    let a3 = next_ssa("hk_ga3");
                    let c3 = next_ssa("hk_gc3");
                    let inner = next_ssa("hk_gin");
                    let arg = next_ssa("hk_garg");
                    let th = next_ssa("hk_gth");
                    let one = next_ssa("hk_g1");
                    let half = next_ssa("hk_gh");
                    let p1 = next_ssa("hk_gp1");
                    let ha = next_ssa("hk_gha");
                    let r = next_ssa("hk_gelu");
                    let _ = writeln!(out, "{indent}{k0s} = arith.constant 0x{k0_bits:08X} : f32");
                    let _ = writeln!(out, "{indent}{k0v} = vector.broadcast {k0s} : f32 to {f32_vty}");
                    let _ = writeln!(out, "{indent}{k1s} = arith.constant 0x{k1_bits:08X} : f32");
                    let _ = writeln!(out, "{indent}{k1v} = vector.broadcast {k1s} : f32 to {f32_vty}");
                    let _ = writeln!(out, "{indent}{a2} = arith.mulf {av}, {av} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{a3} = arith.mulf {a2}, {av} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{c3} = arith.mulf {k1v}, {a3} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{inner} = arith.addf {av}, {c3} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{arg} = arith.mulf {k0v}, {inner} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{th} = math.tanh {arg} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{one} = arith.constant dense<1.0> : {f32_vty}");
                    let _ = writeln!(out, "{indent}{half} = arith.constant dense<0.5> : {f32_vty}");
                    let _ = writeln!(out, "{indent}{p1} = arith.addf {one}, {th} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{ha} = arith.mulf {half}, {av} : {f32_vty}");
                    let _ = writeln!(out, "{indent}{r} = arith.mulf {ha}, {p1} : {f32_vty}");
                    r
                }
            };
            (r, Kind::F32)
        }
        Node::Binary(op, a, b) => {
            let (ref av, _) = vals[a.index()];
            let (ref bv, _) = vals[b.index()];
            let mnem = match op {
                Binary::Add => "arith.addf",
                Binary::Sub => "arith.subf",
                Binary::Mul => "arith.mulf",
                Binary::Div => "arith.divf",
                Binary::Max => "arith.maximumf",
                Binary::Min => "arith.minimumf",
            };
            let r = next_ssa("hk_bn");
            let _ = writeln!(out, "{indent}{r} = {mnem} {av}, {bv} : {f32_vty}");
            (r, Kind::F32)
        }
        Node::Compare(op, a, b) => {
            let (ref av, ak) = vals[a.index()];
            let (ref bv, _) = vals[b.index()];
            let r = next_ssa("hk_cmp");
            if ak == Kind::F32 {
                let pred = match op {
                    Compare::Lt => "olt",
                    Compare::Le => "ole",
                    Compare::Gt => "ogt",
                    Compare::Ge => "oge",
                    Compare::Eq => "oeq",
                    Compare::Ne => "une",
                };
                let _ = writeln!(out, "{indent}{r} = arith.cmpf {pred}, {av}, {bv} : {f32_vty}");
            } else {
                let pred = match op {
                    Compare::Lt => "ult",
                    Compare::Le => "ule",
                    Compare::Gt => "ugt",
                    Compare::Ge => "uge",
                    Compare::Eq => "eq",
                    Compare::Ne => "ne",
                };
                let _ = writeln!(out, "{indent}{r} = arith.cmpi {pred}, {av}, {bv} : {i32_vty}");
            }
            (r, Kind::Pred)
        }
        Node::Logic(op, a, b) => {
            let (ref av, _) = vals[a.index()];
            let (ref bv, _) = vals[b.index()];
            let mnem = match op {
                Logic::And => "arith.andi",
                Logic::Or => "arith.ori",
            };
            let r = next_ssa("hk_lg");
            let _ = writeln!(out, "{indent}{r} = {mnem} {av}, {bv} : {i1_vty}");
            (r, Kind::Pred)
        }
        Node::Not(a) => {
            let (ref av, _) = vals[a.index()];
            let t = next_ssa("hk_t");
            let r = next_ssa("hk_nt");
            let _ = writeln!(out, "{indent}{t} = arith.constant dense<true> : {i1_vty}");
            let _ = writeln!(out, "{indent}{r} = arith.xori {av}, {t} : {i1_vty}");
            (r, Kind::Pred)
        }
        Node::Select(c, t, f) => {
            let (ref cv, _) = vals[c.index()];
            let (ref tv, tk) = vals[t.index()];
            let (ref fv, _) = vals[f.index()];
            let ty = match tk {
                Kind::F32 => f32_vty,
                Kind::U32 => i32_vty,
                Kind::Pred => i1_vty,
            };
            let r = next_ssa("hk_sel");
            let _ = writeln!(out, "{indent}{r} = arith.select {cv}, {tv}, {fv} : {i1_vty}, {ty}");
            (r, tk)
        }
        Node::Round(dt, a) => {
            let (ref av, _) = vals[a.index()];
            let r = match dt {
                HookDtype::F32 => av.clone(),
                HookDtype::Bf16 | HookDtype::F16 | HookDtype::F8E4M3 | HookDtype::F8E5M2 => {
                    let sd = match dt {
                        HookDtype::Bf16 => ScalarDType::Bf16,
                        HookDtype::F16 => ScalarDType::F16,
                        HookDtype::F8E4M3 => ScalarDType::F8E4M3,
                        HookDtype::F8E5M2 => ScalarDType::F8E5M2,
                        _ => unreachable!(),
                    };
                    let mid_vty = format_mlir_vector(tshape, sd);
                    let tr = next_ssa("hk_rtr");
                    let ex = next_ssa("hk_rex");
                    let _ = writeln!(out, "{indent}{tr} = arith.truncf {av} : {f32_vty} to {mid_vty}");
                    let _ = writeln!(out, "{indent}{ex} = arith.extf {tr} : {mid_vty} to {f32_vty}");
                    ex
                }
                other => {
                    return Err(TpuLowerError::Lower(format!(
                        "TPU hook Round({other:?}) is unsupported"
                    )));
                }
            };
            (r, Kind::F32)
        }
        other => {
            return Err(TpuLowerError::Lower(format!(
                "inline TPU hook does not support external/coordinate node {other:?}"
            )));
        }
    };
    Ok(pair)
}

/// Evaluates an inline 1-lane F32 canonical `HookProgram` directly on an in-register
/// `vector<...xf32>` accumulator with optional pre-loaded/broadcast F32 `side_vecs`, enforcing the
/// shared TPU hook contract (`outputs[0].summed.is_none()`, matching side count, and exact
/// `outputs[0].dtype` rounding when the hook narrows below `F32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_inline_f32_hook(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    acc_ssa: String,
    side_vecs: &[String],
    tshape: &[u64],
    program_canonical: &str,
) -> Result<String, TpuLowerError> {
    let hprog = HookProgram::parse(program_canonical)
        .map_err(|e| TpuLowerError::Lower(format!("invalid inline TPU hook program: {e}")))?;
    if hprog.lanes() != 1
        || hprog.outputs().len() != 1
        || hprog.outputs()[0].summed.is_some()
        || hprog.sides().len() != side_vecs.len()
    {
        return Err(TpuLowerError::Lower(
            "inline TPU epilogue hook requires 1 lane, 1 unsummarized output, and matching side count".into(),
        ));
    }
    if hprog.lane_kind(0) != Kind::F32 {
        return Err(TpuLowerError::Lower("inline TPU epilogue hook requires F32 lane 0".into()));
    }
    let f32_vty = format_mlir_vector(tshape, ScalarDType::F32);
    let i32_vty = format_mlir_vector(tshape, ScalarDType::I32);
    let i1_vty = format!(
        "vector<{}xi1>",
        tshape.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
    );
    let mut vals: Vec<(String, Kind)> = Vec::with_capacity(hprog.nodes().len());
    for &node in hprog.nodes() {
        let pair = match node {
            Node::Lane(0) => (acc_ssa.clone(), Kind::F32),
            Node::Side(si) => {
                let s = side_vecs.get(si as usize).ok_or_else(|| {
                    TpuLowerError::Lower(format!("inline TPU hook missing side operand {si}"))
                })?;
                (s.clone(), Kind::F32)
            }
            other => emit_tpu_pure_hook_node(
                out, indent, next_ssa, other, &vals, tshape, &f32_vty, &i32_vty, &i1_vty,
            )?,
        };
        vals.push(pair);
    }
    let out_desc = &hprog.outputs()[0];
    let (res, kind) = &vals[out_desc.value.index()];
    if *kind != Kind::F32 {
        return Err(TpuLowerError::Lower("inline TPU epilogue hook output must be F32".into()));
    }
    // Honor declared hook output dtype rounding (e.g. BF16 identity hook on an F32 accumulator
    // must round through BF16 before widening back to F32).
    let round_dt = match out_desc.dtype {
        rime_schedule::hook_ir::Dtype::F32 => None,
        rime_schedule::hook_ir::Dtype::Bf16 => Some(ScalarDType::Bf16),
        rime_schedule::hook_ir::Dtype::F16 => Some(ScalarDType::F16),
        rime_schedule::hook_ir::Dtype::F8E4M3 => Some(ScalarDType::F8E4M3),
        rime_schedule::hook_ir::Dtype::F8E5M2 => Some(ScalarDType::F8E5M2),
        other => {
            return Err(TpuLowerError::Lower(format!(
                "inline TPU epilogue hook unsupported output dtype {other:?}"
            )));
        }
    };
    if let Some(dt) = round_dt {
        let mid_vty = format_mlir_vector(tshape, dt);
        let to_mid = crate::mlir::scalar_cast_op(ScalarDType::F32, dt)?;
        let to_f32 = crate::mlir::scalar_cast_op(dt, ScalarDType::F32)?;
        let m = next_ssa("hk_rnd");
        let back = next_ssa("hk_f32");
        let _ = writeln!(out, "{indent}{m} = {to_mid} {res} : {f32_vty} to {mid_vty}");
        let _ = writeln!(out, "{indent}{back} = {to_f32} {m} : {mid_vty} to {f32_vty}");
        Ok(back)
    } else {
        Ok(res.clone())
    }
}

/// Emits complete Mosaic TPU MLIR lowering for one `ScheduleOp::Elementwise` carrying
/// `TileOpAttachment::Hook { program_canonical }`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_hook_op(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    op_idx: usize,
    program_canonical: &str,
    inputs: &[BufferId],
    output: BufferId,
    view_by_id: &BTreeMap<BufferId, &TensorView>,
    view_ssa: &BTreeMap<BufferId, (String, String)>,
    consumer_ring_slice: &BTreeMap<BufferId, (u32, u32, String, String)>,
    tile_map_by_id: &BTreeMap<BufferId, &ViewTileMap>,
    tiled_report: &TiledProgramReport,
    view_tails: &BTreeMap<BufferId, Vec<TpuAxisTail>>,
    scratch: &HookOpScratch,
    grid_coords: &[String; 3],
    loop_ivs: &[(String, u64)],
) -> Result<(), TpuLowerError> {
    let hprog = HookProgram::parse(program_canonical)
        .map_err(|e| TpuLowerError::Lower(format!("invalid Hook program: {e}")))?;
    let out_v = view_by_id[&output];
    let prim_v = view_by_id[&inputs[0]];
    let tshape = hook_tile_shape(out_v);
    let gshape = tiled_report
        .global_shapes
        .get(&output)
        .map_or(out_v.shape.as_slice(), Vec::as_slice);
    let (groups, global_rows, global_cols) = match *gshape {
        [n] => (None, 1u64, n),
        [m, n] => (None, m, n),
        [g, m, n] => (Some(g), m, n),
        _ => {
            return Err(TpuLowerError::Lower(format!(
                "TPU hook expects rank 1, 2, or 3 output, got {gshape:?}"
            )));
        }
    };
    let (tile_r, tile_c) = match tshape.as_slice() {
        [n] => (1u64, *n),
        [r, c] => (*r, *c),
        _ => unreachable!(),
    };

    // Derive tile origin `(g_off?, r_off, c_off)` from `output`'s (or `inputs[0]`'s) tile map.
    let coord_vid = if tile_map_by_id.contains_key(&output) {
        output
    } else {
        inputs[0]
    };
    let axis_off = |out: &mut String, next_ssa: &mut dyn FnMut(&str) -> String, axis: usize| -> Result<String, TpuLowerError> {
        if let Some(&tm) = tile_map_by_id.get(&coord_vid) {
            emit_tpu_axis_offset(out, indent, next_ssa, coord_vid, tm, axis, grid_coords, loop_ivs)
        } else {
            Ok("%c0_i32".into())
        }
    };
    let (g_off, r_off, c_off) = match out_v.shape.len() {
        1 => (None, "%c0_i32".to_string(), axis_off(out, next_ssa, 0)?),
        2 => (None, axis_off(out, next_ssa, 0)?, axis_off(out, next_ssa, 1)?),
        3 => (
            Some(axis_off(out, next_ssa, 0)?),
            axis_off(out, next_ssa, 1)?,
            axis_off(out, next_ssa, 2)?,
        ),
        _ => unreachable!(),
    };

    // 1. Stage primary input into VMEM if it lives in HBM.
    let (prim_ssa, prim_ty, prim_shape) = if let Some((ref ssa, ref ty, ref sh)) = scratch.primary_vmem {
        emit_tpu_bounded_hbm_load(
            out, indent, next_ssa, prim_v, &view_ssa[&inputs[0]], ssa, ty, sh,
            tile_map_by_id.get(&inputs[0]).copied(),
            view_tails.get(&inputs[0]).map(Vec::as_slice).unwrap_or(&[]),
            grid_coords, loop_ivs,
        )?;
        (ssa.clone(), ty.clone(), sh.clone())
    } else {
        let (ssa, ty) = consumer_ring_slice
            .get(&inputs[0])
            .map(|(_, _, s, t)| (s.clone(), t.clone()))
            .unwrap_or_else(|| view_ssa[&inputs[0]].clone());
        (ssa, ty, prim_v.shape.clone())
    };

    // Load primary lane 0 as F32 (or I32 if unsigned lane 0).
    let f32_vty = format_mlir_vector(&tshape, ScalarDType::F32);
    let i32_vty = format_mlir_vector(&tshape, ScalarDType::I32);
    let i1_vty = format!(
        "vector<{}xi1>",
        tshape.iter().map(u64::to_string).collect::<Vec<_>>().join("x")
    );
    let lane0_val = {
        let idxs = repeated_tokens("%c0", prim_shape.len());
        let raw_vty = format_mlir_vector(&prim_shape, prim_v.dtype);
        let mut v = next_ssa("hk_l0");
        let _ = writeln!(out, "{indent}{v} = vector.load {prim_ssa}[{idxs}] : {prim_ty}, {raw_vty}");
        let cur_vty = if prim_shape != tshape {
            let sc_ty = format_mlir_vector(&tshape, prim_v.dtype);
            let sc = next_ssa("hk_l0s");
            let _ = writeln!(out, "{indent}{sc} = vector.shape_cast {v} : {raw_vty} to {sc_ty}");
            v = sc;
            sc_ty
        } else {
            raw_vty
        };
        let prim_stor = storage_dtype(prim_v.dtype);
        match hprog.lane_kind(0) {
            Kind::F32 => {
                if prim_stor != ScalarDType::F32 {
                    let op = scalar_cast_op(prim_stor, ScalarDType::F32)?;
                    let c = next_ssa("hk_l0f");
                    let _ = writeln!(out, "{indent}{c} = {op} {v} : {cur_vty} to {f32_vty}");
                    v = c;
                }
            }
            Kind::U32 => {
                if prim_stor == ScalarDType::I8 {
                    let c = next_ssa("hk_l0u");
                    let _ = writeln!(out, "{indent}{c} = arith.extui {v} : {cur_vty} to {i32_vty}");
                    v = c;
                }
            }
            Kind::Pred => {
                let z = next_ssa("hk_l0z");
                let c = next_ssa("hk_l0p");
                let _ = writeln!(out, "{indent}{z} = arith.constant dense<0> : {cur_vty}");
                let _ = writeln!(out, "{indent}{c} = arith.cmpi ne, {v}, {z} : {cur_vty}");
                v = c;
            }
        }
        v
    };

    // 2. Pre-stage all non-entry-indexed GMEM sides once; `Parts`/`Slots` sides stage per `Node::Entry`.
    let is_entry_indexed_side = |idx: HookIndex| {
        matches!(idx.row, Axis::Parts(_) | Axis::Slots(_))
            || matches!(idx.col, Axis::Parts(_) | Axis::Slots(_))
    };
    let mut staged_sides: Vec<(String, String, Vec<u64>, bool)> = Vec::with_capacity(hprog.sides().len());
    for (si, (&sv_id, side)) in inputs[1..].iter().zip(hprog.sides()).enumerate() {
        let sv = view_by_id[&sv_id];
        if let Some((ref ssa, ref ty, ref sh, is_smem)) = scratch.side_scratches[si] {
            if !is_entry_indexed_side(side.index) {
                let sg = tiled_report.global_shapes.get(&sv_id).map_or(sv.shape.as_slice(), Vec::as_slice);
                emit_stage_hook_side(
                    out, indent, next_ssa, sv, &view_ssa[&sv_id], sg,
                    ssa, ty, sh, is_smem, side.index, None,
                    g_off.as_deref(), &r_off, &c_off, global_rows, global_cols, tile_r, tile_c,
                )?;
            }
            staged_sides.push((ssa.clone(), ty.clone(), sh.clone(), is_smem));
        } else {
            let (ssa, ty) = consumer_ring_slice
                .get(&sv_id)
                .map(|(_, _, s, t)| (s.clone(), t.clone()))
                .unwrap_or_else(|| view_ssa[&sv_id].clone());
            staged_sides.push((ssa, ty, sv.shape.clone(), is_smem_scalar_view(sv)));
        }
    }

    // Helper computing global coordinate vector `i32` on demand for `Coordinate`/`Index`.
    let emit_coord_i32 = |out: &mut String, next_ssa: &mut dyn FnMut(&str) -> String, coord: Coordinate| -> String {
        match coord {
            Coordinate::Group => {
                let gs = g_off.as_deref().unwrap_or("%c0_i32");
                let b = next_ssa("hk_cg");
                let _ = writeln!(out, "{indent}{b} = vector.broadcast {gs} : i32 to {i32_vty}");
                b
            }
            Coordinate::Row => {
                if tshape.len() == 1 {
                    let b = next_ssa("hk_cr");
                    let _ = writeln!(out, "{indent}{b} = arith.constant dense<0> : {i32_vty}");
                    b
                } else {
                    let io = crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, &tshape, 0, "hk_rio");
                    let ob = next_ssa("hk_rob");
                    let sum = next_ssa("hk_rsum");
                    let _ = writeln!(out, "{indent}{ob} = vector.broadcast {r_off} : i32 to {i32_vty}");
                    let _ = writeln!(out, "{indent}{sum} = arith.addi {ob}, {io} : {i32_vty}");
                    sum
                }
            }
            Coordinate::Col => {
                let col_dim = tshape.len() - 1;
                let io = crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, &tshape, col_dim, "hk_cio");
                let ob = next_ssa("hk_cob");
                let sum = next_ssa("hk_csum");
                let _ = writeln!(out, "{indent}{ob} = vector.broadcast {c_off} : i32 to {i32_vty}");
                let _ = writeln!(out, "{indent}{sum} = arith.addi {ob}, {io} : {i32_vty}");
                sum
            }
        }
    };

    // 3. Evaluate every node in `hprog.nodes()` in topological SSA order.
    let mut vals: Vec<(String, Kind)> = Vec::with_capacity(hprog.nodes().len());
    for &node in hprog.nodes() {
        let (ssa, kind) = match node {
            Node::Lane(0) => (
                lane0_val.clone(),
                hprog.lane_kind(0),
            ),
            Node::Lane(l) => {
                return Err(TpuLowerError::Lower(format!(
                    "TPU hook op {op_idx} unsupported lane {l}"
                )));
            }
            Node::Side(s) => {
                let si = usize::from(s);
                let side = hprog.sides()[si];
                let sv = view_by_id[&inputs[1 + si]];
                let (ref s_ssa, ref s_ty, ref s_sh, is_smem) = staged_sides[si];
                let v = emit_load_and_broadcast_side(
                    out, indent, next_ssa, s_ssa, s_ty, s_sh, sv.dtype, is_smem,
                    side.dtype, side.index, None, &tshape,
                )?;
                (v, side.dtype.kind())
            }
            Node::Entry(s, e) => {
                let si = usize::from(s);
                let side = hprog.sides()[si];
                let sv_id = inputs[1 + si];
                let sv = view_by_id[&sv_id];
                let (ref s_ssa, ref s_ty, ref s_sh, is_smem) = staged_sides[si];
                if is_entry_indexed_side(side.index) && sv.space == MemorySpace::Gmem {
                    let sg = tiled_report.global_shapes.get(&sv_id).map_or(sv.shape.as_slice(), Vec::as_slice);
                    emit_stage_hook_side(
                        out, indent, next_ssa, sv, &view_ssa[&sv_id], sg,
                        s_ssa, s_ty, s_sh, is_smem, side.index, Some(e),
                        g_off.as_deref(), &r_off, &c_off, global_rows, global_cols, tile_r, tile_c,
                    )?;
                }
                let v = emit_load_and_broadcast_side(
                    out, indent, next_ssa, s_ssa, s_ty, s_sh, sv.dtype, is_smem,
                    side.dtype, side.index, Some(e), &tshape,
                )?;
                (v, side.dtype.kind())
            }
            Node::Index(coord) => (emit_coord_i32(out, next_ssa, coord), Kind::U32),
            Node::Coordinate(coord) => {
                let ci = emit_coord_i32(out, next_ssa, coord);
                let cf = next_ssa("hk_cf");
                let _ = writeln!(out, "{indent}{cf} = arith.uitofp {ci} : {i32_vty} to {f32_vty}");
                (cf, Kind::F32)
            }
            pure => emit_tpu_pure_hook_node(
                out, indent, next_ssa, pure, &vals, &tshape, &f32_vty, &i32_vty, &i1_vty,
            )?,
        };
        vals.push((ssa, kind));
    }

    // 4. Cast final output value to `out_v.dtype`, store into VMEM (or scratch VMEM), and
    //    bounded-DMA store to HBM when `out_v` lives in HBM.
    let out_spec = hprog.outputs()[0];
    let (mut out_val, out_kind) = vals[out_spec.value.index()].clone();
    let dst_vty = format_mlir_vector(&tshape, out_v.dtype);
    let stor_dt = storage_dtype(out_v.dtype);
    match out_kind {
        Kind::F32 => {
            if stor_dt != ScalarDType::F32 {
                let op = scalar_cast_op(ScalarDType::F32, stor_dt)?;
                let c = next_ssa("hk_ocvt");
                let _ = writeln!(out, "{indent}{c} = {op} {out_val} : {f32_vty} to {dst_vty}");
                out_val = c;
            }
        }
        Kind::U32 => {
            if stor_dt == ScalarDType::I8 {
                let c = next_ssa("hk_otr");
                let _ = writeln!(out, "{indent}{c} = arith.trunci {out_val} : {i32_vty} to {dst_vty}");
                out_val = c;
            }
        }
        Kind::Pred => {
            let c = next_ssa("hk_op");
            let _ = writeln!(out, "{indent}{c} = arith.extui {out_val} : {i1_vty} to {dst_vty}");
            out_val = c;
        }
    }

    let idxs = repeated_tokens("%c0", tshape.len());
    if let Some((ref dst_ssa, ref dst_ty, ref dst_sh)) = scratch.output_vmem {
        let _ = writeln!(out, "{indent}vector.store {out_val}, {dst_ssa}[{idxs}] : {dst_ty}, {dst_vty}");
        emit_tpu_bounded_hbm_store(
            out, indent, next_ssa, out_v, &view_ssa[&output], dst_ssa, dst_ty, dst_sh,
            tile_map_by_id.get(&output).copied(),
            view_tails.get(&output).map(Vec::as_slice).unwrap_or(&[]),
            grid_coords, loop_ivs,
        )?;
    } else {
        let (ref out_ssa, ref out_ty) = view_ssa[&output];
        let _ = writeln!(out, "{indent}vector.store {out_val}, {out_ssa}[{idxs}] : {out_ty}, {dst_vty}");
    }
    let _ = groups;
    Ok(())
}
