//! Mosaic TPU MLIR emitter for dynamic ragged grouped MoE GEMM (`GMM` and `TGMM`) lowered from
//! [`rime_schedule::tile_graph::TileOpAttachment::RaggedGroupedGemm`].
//!
//! Uses M-tile-outer hardware-aligned HBM DMA (`tpu.assume_multiple` on every tiled row/column
//! offset so interior HBM slices respect `(8, 128)` TPU sublane/lane tiling even for arbitrary
//! unaligned `group_sizes`), bounded tail DMA + zero-padding on ragged `M`/`N`/`K` boundary tiles,
//! `<smem>` staging for `group_sizes [E]` prefix sums, skips non-overlapping experts, masks only
//! partial expert-boundary tiles in pure 2D VPU, overlaps HBM loads with MXU matmuls via 2-stage
//! VMEM double buffering, fuses transposes into `#tpu.dot_dimension_numbers`, and evaluates optional
//! canonical `hook_ir` epilogues (including bound side tensors and output dtype rounding) directly
//! on VMEM tiles before HBM store.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rime_schedule::hook_ir::{Axis as HookAxis, Index as HookIndex, Program as HookProgram};
use rime_schedule::ir::{BufferId, MemorySpace, ScalarDType, ScheduleOp, TensorView, TpuCapabilities};
use rime_schedule::tile_graph::{TileOpAttachment, TiledProgram};

use crate::hook_emit::emit_tpu_inline_f32_hook;
use crate::layout::{
    derive_tpu_tile_layout, format_mlir_vector, format_tpu_memref_shape, format_tpu_smem_scalar,
};
use crate::mlir::{TpuLowerError, emit_zero_inactive_lanes, repeated_tokens, scalar_cast_op};
use crate::recurrence_emit::emit_tpu_matmul_op;

const DMA_SEM_TY: &str = "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>";

/// Pre-allocated VMEM/SMEM scratch for one bound `epilogue_hook` side tensor.
pub(crate) struct RaggedHookSideScratch {
    pub ssa: String,
    pub ty: String,
    pub dtype: ScalarDType,
    pub index: HookIndex,
}

/// Pre-allocated VMEM/SMEM scratch params and DMA semaphores for one `RaggedGroupedGemm` op.
pub(crate) struct RaggedGemmScratch {
    pub gs_smem: (String, String),
    pub cur_smem: (String, String),
    pub start_smem: (String, String),
    pub lhs_slots: [(String, String); 2],
    pub rhs_slots: [(String, String); 2],
    pub acc_vmem: (String, String),
    pub out_vmem: (String, String),
    /// Dedicated tail VMEM scratches when `total_tokens % tile_m` is not divisible by TPU sublanes
    /// (`8`, e.g. `M=257 -> rem=1`), avoiding illegal sub-sublane `tpu.memref_slice` on full VMEM tiles.
    pub lhs_m_tail: Option<(String, String)>,
    pub rhs_m_tail: Option<(String, String)>,
    pub out_m_tail: Option<(String, String)>,
    pub dmas_lhs: [String; 2],
    pub dmas_rhs: [String; 2],
    pub sync_sem: String,
    pub side_scratches: Vec<RaggedHookSideScratch>,
}

/// Plans all scratch VMEM/SMEM buffers & DMA semaphores needed by `RaggedGroupedGemm` ops,
/// returning `(scratches_by_op, total_extra_vmem_bytes)`.
pub(crate) fn plan_ragged_gemm_scratches(
    prog: &TiledProgram,
    view_by_id: &BTreeMap<BufferId, &TensorView>,
    caps: TpuCapabilities,
) -> Result<(BTreeMap<usize, RaggedGemmScratch>, u64), TpuLowerError> {
    let mut scratches = BTreeMap::new();
    let mut extra_vmem = 0u64;
    for (&op_idx, att) in &prog.op_attachments {
        let TileOpAttachment::RaggedGroupedGemm {
            group_sizes_view,
            is_tgmm,
            transpose_b,
            tile_m,
            tile_n,
            tile_k,
            epilogue_hook,
        } = att
        else {
            continue;
        };
        let ScheduleOp::Elementwise { inputs, output, .. } = &prog.schedule.ops[op_idx] else {
            continue;
        };
        let av = view_by_id[&inputs[0]];
        let bv = view_by_id[&inputs[1]];
        let gsv = view_by_id[group_sizes_view];
        let ov = view_by_id[output];
        let (tm, tn, tk) = (u64::from(*tile_m), u64::from(*tile_n), u64::from(*tile_k));
        let (lhs_sh, rhs_sh, acc_sh) = if *is_tgmm {
            let acc_sh = if *transpose_b { vec![tn, tk] } else { vec![tk, tn] };
            (vec![tm, tk], vec![tm, tn], acc_sh)
        } else {
            let rhs_sh = if *transpose_b { vec![tn, tk] } else { vec![tk, tn] };
            (vec![tm, tk], rhs_sh, vec![tm, tn])
        };

        let mut account = |sh: &[u64], dt: ScalarDType| -> Result<String, TpuLowerError> {
            let tv = TensorView::row_major(0, dt, sh.to_vec(), &vec!["d"; sh.len()], MemorySpace::Vmem, false);
            let tl = derive_tpu_tile_layout(&tv, caps).map_err(TpuLowerError::Lower)?;
            extra_vmem = extra_vmem.saturating_add(tl.vmem_bytes);
            format_tpu_memref_shape(sh, dt, MemorySpace::Vmem, None).map_err(TpuLowerError::Lower)
        };
        let lhs_ty0 = account(&lhs_sh, av.dtype)?;
        let lhs_ty1 = account(&lhs_sh, av.dtype)?;
        let rhs_ty0 = account(&rhs_sh, bv.dtype)?;
        let rhs_ty1 = account(&rhs_sh, bv.dtype)?;
        let acc_ty = account(&acc_sh, ScalarDType::F32)?;
        let out_ty = account(&acc_sh, ov.dtype)?;
        let rem_m = av.shape[0] % tm;
        let k_total = av.shape[1];
        let n_total = if *is_tgmm {
            bv.shape[1]
        } else if *transpose_b {
            bv.shape[1]
        } else {
            bv.shape[2]
        };
        let rem_k = k_total % tk;
        let rem_n = n_total % tn;
        let lanes = u64::from(caps.vreg_lanes);
        if (rem_k > 0 && !rem_k.is_multiple_of(lanes)) || (rem_n > 0 && !rem_n.is_multiple_of(lanes)) {
            return Err(TpuLowerError::Lower(format!(
                "TPU RaggedGroupedGemm K/N tail ({rem_k}/{rem_n}) must be divisible by {lanes} lanes"
            )));
        }
        let sub_m_tail = rem_m > 0 && !rem_m.is_multiple_of(u64::from(caps.vreg_sublanes));
        if sub_m_tail && (rem_k > 0 || rem_n > 0) {
            return Err(TpuLowerError::Lower(
                "TPU RaggedGroupedGemm simultaneous sub-sublane M tail and K/N tail is unsupported".into(),
            ));
        }
        let lhs_m_tail = if sub_m_tail {
            Some((format!("%rg_lt_{op_idx}"), account(&[rem_m, tk], av.dtype)?))
        } else {
            None
        };
        let rhs_m_tail = if sub_m_tail && *is_tgmm {
            Some((format!("%rg_rt_{op_idx}"), account(&[rem_m, tn], bv.dtype)?))
        } else {
            None
        };
        let out_m_tail = if sub_m_tail && !*is_tgmm {
            Some((format!("%rg_ot_{op_idx}"), account(&[rem_m, tn], ov.dtype)?))
        } else {
            None
        };
        let gs_ty = format!("memref<{}xi32, #tpu.memory_space<smem>>", gsv.shape[0]);
        let cur_ty = format_tpu_smem_scalar(ScalarDType::I32);

        let mut side_scratches = Vec::new();
        if let Some(canon) = epilogue_hook {
            let hprog = HookProgram::parse(canon)
                .map_err(|e| TpuLowerError::Lower(format!("invalid MoE epilogue_hook: {e}")))?;
            for (si, (side, &sv_id)) in hprog.sides().iter().zip(inputs[3..].iter()).enumerate() {
                let sv = view_by_id[&sv_id];
                let tile_sh = match (side.index.row, side.index.col) {
                    (HookAxis::Broadcast, HookAxis::Broadcast) => vec![1],
                    (HookAxis::Broadcast, HookAxis::Block(1)) => vec![acc_sh[1]],
                    (HookAxis::Block(1), HookAxis::Broadcast) => vec![acc_sh[0]],
                    (HookAxis::Block(1), HookAxis::Block(1)) => acc_sh.clone(),
                    other => {
                        return Err(TpuLowerError::Lower(format!(
                            "RaggedGroupedGemm epilogue_hook side {si} unsupported index axes {other:?}"
                        )));
                    }
                };
                if side.index.group && !*is_tgmm {
                    return Err(TpuLowerError::Lower(format!(
                        "RaggedGroupedGemm GMM side {si} cannot use group-indexed HookIndex"
                    )));
                }
                let (ssa, ty) = if tile_sh == [1] {
                    (format!("%rg_sd_{op_idx}_{si}"), format_tpu_smem_scalar(sv.dtype))
                } else {
                    (format!("%rg_sd_{op_idx}_{si}"), account(&tile_sh, sv.dtype)?)
                };
                side_scratches.push(RaggedHookSideScratch {
                    ssa,
                    ty,
                    dtype: sv.dtype,
                    index: side.index,
                });
            }
        }

        scratches.insert(
            op_idx,
            RaggedGemmScratch {
                gs_smem: (format!("%rg_gs_{op_idx}"), gs_ty),
                cur_smem: (format!("%rg_cur_{op_idx}"), cur_ty.clone()),
                start_smem: (format!("%rg_st_{op_idx}"), cur_ty),
                lhs_slots: [
                    (format!("%rg_l0_{op_idx}"), lhs_ty0),
                    (format!("%rg_l1_{op_idx}"), lhs_ty1),
                ],
                rhs_slots: [
                    (format!("%rg_r0_{op_idx}"), rhs_ty0),
                    (format!("%rg_r1_{op_idx}"), rhs_ty1),
                ],
                acc_vmem: (format!("%rg_acc_{op_idx}"), acc_ty),
                out_vmem: (format!("%rg_out_{op_idx}"), out_ty),
                lhs_m_tail,
                rhs_m_tail,
                out_m_tail,
                dmas_lhs: [format!("%rg_dl0_{op_idx}"), format!("%rg_dl1_{op_idx}")],
                dmas_rhs: [format!("%rg_dr0_{op_idx}"), format!("%rg_dr1_{op_idx}")],
                sync_sem: format!("%rg_ssem_{op_idx}"),
                side_scratches,
            },
        );
    }
    Ok((scratches, extra_vmem))
}

/// Overlaps 2-stage VMEM DMA loads for `(lhs, rhs)` slots 0 and 1, invoking `on_slot(out, ind, nssa, slot)`
/// for slot 0 while slot 1's DMA finishes in flight.
#[allow(clippy::too_many_arguments)]
fn emit_double_buf_dma_pair(
    out: &mut String,
    ind: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    scratch: &RaggedGemmScratch,
    lhs: [(&str, &str); 2],
    rhs: [(&str, &str); 2],
    mut on_slot: impl FnMut(&mut String, &str, &mut dyn FnMut(&str) -> String, usize),
) {
    for s in 0..2 {
        let _ = writeln!(out, "{ind}tpu.enqueue_dma source({} : {}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", lhs[s].0, lhs[s].1, scratch.lhs_slots[s].0, scratch.lhs_slots[s].1, scratch.dmas_lhs[s]);
        let _ = writeln!(out, "{ind}tpu.enqueue_dma source({} : {}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", rhs[s].0, rhs[s].1, scratch.rhs_slots[s].0, scratch.rhs_slots[s].1, scratch.dmas_rhs[s]);
    }
    for s in 0..2 {
        let _ = writeln!(out, "{ind}tpu.wait_dma source({} : {}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", lhs[s].0, lhs[s].1, scratch.lhs_slots[s].0, scratch.lhs_slots[s].1, scratch.dmas_lhs[s]);
        let _ = writeln!(out, "{ind}tpu.wait_dma source({} : {}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", rhs[s].0, rhs[s].1, scratch.rhs_slots[s].0, scratch.rhs_slots[s].1, scratch.dmas_rhs[s]);
        on_slot(out, ind, next_ssa, s);
    }
}

/// Loads `(lhs_slot, rhs_slot, acc_vmem)`, runs `tpu.matmul` accumulating into `acc_vmem`,
/// and stores back to `acc_vmem`.
#[allow(clippy::too_many_arguments)]
fn emit_slot_matmul_accum(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    scratch: &RaggedGemmScratch,
    slot: usize,
    lhs_vty: &str,
    rhs_vty: &str,
    acc_vty: &str,
    swap_operands: bool,
    transpose_lhs: bool,
    transpose_rhs: bool,
) {
    let vl = nssa("rg_vl");
    let vr = nssa("rg_vr");
    let va = nssa("rg_va");
    let vo = nssa("rg_vo");
    let _ = writeln!(out, "{ind}{vl} = vector.load {}[%c0, %c0] : {}, {lhs_vty}", scratch.lhs_slots[slot].0, scratch.lhs_slots[slot].1);
    let _ = writeln!(out, "{ind}{vr} = vector.load {}[%c0, %c0] : {}, {rhs_vty}", scratch.rhs_slots[slot].0, scratch.rhs_slots[slot].1);
    let _ = writeln!(out, "{ind}{va} = vector.load {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
    if swap_operands {
        emit_tpu_matmul_op(out, ind, &vo, &vr, &vl, &va, rhs_vty, lhs_vty, acc_vty, transpose_lhs, transpose_rhs);
    } else {
        emit_tpu_matmul_op(out, ind, &vo, &vl, &vr, &va, lhs_vty, rhs_vty, acc_vty, transpose_lhs, transpose_rhs);
    }
    let _ = writeln!(out, "{ind}vector.store {vo}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
}

fn emit_sync_dma_sem(
    out: &mut String,
    ind: &str,
    src_ssa: &str,
    src_ty: &str,
    dst_ssa: &str,
    dst_ty: &str,
    sem: &str,
) {
    let _ = writeln!(
        out,
        "{ind}tpu.enqueue_dma source({src_ssa} : {src_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>"
    );
    let _ = writeln!(
        out,
        "{ind}tpu.wait_dma source({src_ssa} : {src_ty}) target({dst_ssa} : {dst_ty}) target_semaphore({sem} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>"
    );
}

/// Completes one bounded HBM <-> VMEM DMA transfer for an already-sliced HBM view `h_ssa`.
/// When `tail_vmem` is supplied for sub-sublane dim-0 tails (`live_r % 8 != 0`, e.g. `M=257 -> 1`),
/// DMAs directly into/out of the dedicated `[live_r, tile_c]` tail scratch and scatters/gathers
/// rows in pure VPU registers so `tpu.memref_slice` never slices unaligned sublanes of VMEM.
#[allow(clippy::too_many_arguments)]
fn emit_bounded_vmem_xfer(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    h_ssa: &str,
    h_ty: &str,
    vmem_ssa: &str,
    vmem_ty: &str,
    sem: &str,
    dtype: ScalarDType,
    tile_shape: &[u64],
    live_shape: &[u64],
    tail_vmem: Option<(&str, &str)>,
    is_store: bool,
) -> Result<(), TpuLowerError> {
    let is_tail = live_shape != tile_shape;
    if is_tail
        && tile_shape.len() == 2
        && live_shape[1] == tile_shape[1]
        && !live_shape[0].is_multiple_of(8)
        && let Some((t_ssa, t_ty)) = tail_vmem
    {
        let (tr, tc, lr) = (tile_shape[0], tile_shape[1], live_shape[0]);
        let full_vty = format_mlir_vector(&[tr, tc], dtype);
        let tail_vty = format_mlir_vector(&[lr, tc], dtype);
        let row1_vty = format_mlir_vector(&[1, tc], dtype);
        let i32_full = format!("vector<{tr}x{tc}xi32>");
        let i1_full = format!("vector<{tr}x{tc}xi1>");
        if is_store {
            let full_f32 = format_mlir_vector(&[tr, tc], ScalarDType::F32);
            let row1d_f32 = format_mlir_vector(&[tc], ScalarDType::F32);
            let row1_f32 = format_mlir_vector(&[1, tc], ScalarDType::F32);
            let mut vfull = nssa("rg_tsf");
            let _ = writeln!(out, "{ind}{vfull} = vector.load {vmem_ssa}[%c0, %c0] : {vmem_ty}, {full_vty}");
            if dtype != ScalarDType::F32 {
                let cvt = scalar_cast_op(dtype, ScalarDType::F32)?;
                let c = nssa("rg_tsc");
                let _ = writeln!(out, "{ind}{c} = {cvt} {vfull} : {full_vty} to {full_f32}");
                vfull = c;
            }
            let rio = crate::layout::emit_tpu_iota_i32(out, ind, nssa, &[tr, tc], 0, "rg_tsio");
            let z2 = nssa("rg_tsz2");
            let z1 = nssa("rg_tsz1");
            let _ = writeln!(out, "{ind}{z2} = arith.constant dense<0.0> : {full_f32}");
            let _ = writeln!(out, "{ind}{z1} = arith.constant dense<0.0> : {row1d_f32}");
            let mut row_vecs = Vec::with_capacity(lr as usize);
            for r in 0..lr {
                let cr = nssa("rg_tsr");
                let eq = nssa("rg_tseq");
                let sel = nssa("rg_tssl");
                let red = nssa("rg_tsrd");
                let r1 = nssa("rg_ts1");
                let _ = writeln!(out, "{ind}{cr} = arith.constant dense<{r}> : {i32_full}");
                let _ = writeln!(out, "{ind}{eq} = arith.cmpi eq, {rio}, {cr} : {i32_full}");
                let _ = writeln!(out, "{ind}{sel} = arith.select {eq}, {vfull}, {z2} : {i1_full}, {full_f32}");
                let _ = writeln!(out, "{ind}{red} = vector.multi_reduction <add>, {sel}, {z1} [0] : {full_f32} to {row1d_f32}");
                let _ = writeln!(out, "{ind}{r1} = vector.shape_cast {red} : {row1d_f32} to {row1_f32}");
                let out_r = if dtype != ScalarDType::F32 {
                    let cvt = scalar_cast_op(ScalarDType::F32, dtype)?;
                    let c = nssa("rg_tsb");
                    let _ = writeln!(out, "{ind}{c} = {cvt} {r1} : {row1_f32} to {row1_vty}");
                    c
                } else {
                    r1
                };
                row_vecs.push(out_r);
            }
            let packed = if lr == 1 {
                row_vecs.pop().unwrap()
            } else {
                let p = nssa("rg_tspk");
                let tys: Vec<&str> = vec![row1_vty.as_str(); lr as usize];
                let _ = writeln!(
                    out,
                    "{ind}{p} = \"tpu.concatenate\"({}) <{{dimension = 0 : i32}}> : ({}) -> {tail_vty}",
                    row_vecs.join(", "),
                    tys.join(", ")
                );
                p
            };
            let _ = writeln!(out, "{ind}vector.store {packed}, {t_ssa}[%c0, %c0] : {t_ty}, {tail_vty}");
            emit_sync_dma_sem(out, ind, t_ssa, t_ty, h_ssa, h_ty, sem);
        } else {
            emit_sync_dma_sem(out, ind, h_ssa, h_ty, t_ssa, t_ty, sem);
            let vtail = nssa("rg_tlt");
            let _ = writeln!(out, "{ind}{vtail} = vector.load {t_ssa}[%c0, %c0] : {t_ty}, {tail_vty}");
            let rio = crate::layout::emit_tpu_iota_i32(out, ind, nssa, &[tr, tc], 0, "rg_tlio");
            let mut acc = nssa("rg_tlz");
            let _ = writeln!(out, "{ind}{acc} = arith.constant dense<0.0> : {full_vty}");
            for r in 0..lr {
                let r1 = if lr == 1 {
                    vtail.clone()
                } else {
                    let s = nssa("rg_tl1");
                    let _ = writeln!(
                        out,
                        "{ind}{s} = vector.extract_strided_slice {vtail} offsets = [{r}, 0], sizes = [1, {tc}], strides = [1, 1] : {tail_vty} to {row1_vty}"
                    );
                    s
                };
                let bc = nssa("rg_tlbc");
                let cr = nssa("rg_tlr");
                let eq = nssa("rg_tleq");
                let nx = nssa("rg_tlnx");
                let _ = writeln!(out, "{ind}{bc} = vector.broadcast {r1} : {row1_vty} to {full_vty}");
                let _ = writeln!(out, "{ind}{cr} = arith.constant dense<{r}> : {i32_full}");
                let _ = writeln!(out, "{ind}{eq} = arith.cmpi eq, {rio}, {cr} : {i32_full}");
                let _ = writeln!(out, "{ind}{nx} = arith.select {eq}, {bc}, {acc} : {i1_full}, {full_vty}");
                acc = nx;
            }
            let _ = writeln!(out, "{ind}vector.store {acc}, {vmem_ssa}[%c0, %c0] : {vmem_ty}, {full_vty}");
        }
        return Ok(());
    }
    let (v_ssa, v_ty) = if is_tail {
        let v_sl_ty = format_tpu_memref_shape(live_shape, dtype, MemorySpace::Vmem, None)
            .map_err(TpuLowerError::Lower)?;
        let vsl = nssa("rg_vsl");
        let z_offs = repeated_tokens("%c0_i32", tile_shape.len());
        let _ = writeln!(out, "{ind}{vsl} = tpu.memref_slice {vmem_ssa}[{z_offs}] : {vmem_ty} -> {v_sl_ty}");
        (vsl, v_sl_ty)
    } else {
        (vmem_ssa.to_string(), vmem_ty.to_string())
    };
    if is_store {
        emit_sync_dma_sem(out, ind, &v_ssa, &v_ty, h_ssa, h_ty, sem);
    } else {
        emit_sync_dma_sem(out, ind, h_ssa, h_ty, &v_ssa, &v_ty, sem);
        if is_tail {
            emit_zero_inactive_lanes(out, ind, nssa, tile_shape, dtype, vmem_ssa, vmem_ty, live_shape)?;
        }
    }
    Ok(())
}

/// Emits a bounded 2D (or 3D expert-indexed when `e_opt` is `Some`) HBM <-> VMEM DMA transfer
/// for `(live_r, live_c) <= (tile_r, tile_c)`, zeroing inactive staging lanes on loads.
#[allow(clippy::too_many_arguments)]
fn emit_bounded_2d_or_expert_dma(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    (hbm_ssa, hbm_ty): (&str, &str),
    (vmem_ssa, vmem_ty): (&str, &str),
    sem: &str,
    dtype: ScalarDType,
    (e_opt, r_off, c_off): (Option<&str>, &str, &str),
    (tile_r, tile_c): (u64, u64),
    (live_r, live_c): (u64, u64),
    tail_vmem: Option<(&str, &str)>,
    is_store: bool,
) -> Result<(), TpuLowerError> {
    let h2_ty = format_tpu_memref_shape(&[live_r, live_c], dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let h_ssa = if let Some(e_i32) = e_opt {
        let h3_ty = format_tpu_memref_shape(&[1, live_r, live_c], dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let h3 = nssa("rg_h3");
        let h2 = nssa("rg_h2");
        let _ = writeln!(out, "{ind}{h3} = tpu.memref_slice {hbm_ssa}[{e_i32}, {r_off}, {c_off}] : {hbm_ty} -> {h3_ty}");
        let _ = writeln!(out, "{ind}{h2} = tpu.memref_squeeze {h3} : {h3_ty} -> {h2_ty}");
        h2
    } else {
        let hsl = nssa("rg_hsl");
        let _ = writeln!(out, "{ind}{hsl} = tpu.memref_slice {hbm_ssa}[{r_off}, {c_off}] : {hbm_ty} -> {h2_ty}");
        hsl
    };
    emit_bounded_vmem_xfer(
        out, ind, nssa, &h_ssa, &h2_ty, vmem_ssa, vmem_ty, sem, dtype,
        &[tile_r, tile_c], &[live_r, live_c], tail_vmem, is_store,
    )
}

/// Computes `tile_idx * tile_size` and attaches `tpu.assume_multiple` so `libtpu` statically
/// proves HBM sublane/lane tile alignment on every dynamic slice offset.
fn emit_aligned_offset(
    out: &mut String,
    ind: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    tile_i32: &str,
    c_tile: &str,
    tile_size: u64,
    tag: &str,
) -> String {
    let raw = next_ssa(&format!("{tag}_r"));
    let _ = writeln!(out, "{ind}{raw} = arith.muli {tile_i32}, {c_tile} : i32");
    if tile_size >= 8 && tile_size.is_power_of_two() {
        let al = next_ssa(tag);
        let _ = writeln!(out, "{ind}{al} = tpu.assume_multiple {raw}, {tile_size} : i32");
        al
    } else {
        raw
    }
}

/// Masks rows `r < rel_lo || r >= rel_hi` of a 2D VMEM tile `[rows, cols]` to `0.0` in pure 2D
/// VPU registers (zero 1D `i1` reshapes, zero unaligned HBM traffic).
#[allow(clippy::too_many_arguments)]
fn emit_mask_row_range_2d(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    vmem_ssa: &str,
    vmem_ty: &str,
    dtype: ScalarDType,
    rows: u64,
    cols: u64,
    rel_lo: &str,
    rel_hi: &str,
) {
    let vty = format_mlir_vector(&[rows, cols], dtype);
    let i32_2d = format!("vector<{rows}x{cols}xi32>");
    let i1_2d = format!("vector<{rows}x{cols}xi1>");
    let raw = next_ssa("rg_mraw");
    let _ = writeln!(out, "{indent}{raw} = vector.load {vmem_ssa}[%c0, %c0] : {vmem_ty}, {vty}");
    let r2 = crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, &[rows, cols], 0, "rg_mr2");
    let lo_v = next_ssa("rg_mlo");
    let hi_v = next_ssa("rg_mhi");
    let ge_lo = next_ssa("rg_mge");
    let lt_hi = next_ssa("rg_mlt");
    let ok = next_ssa("rg_mok");
    let zero = next_ssa("rg_mz");
    let cln = next_ssa("rg_mcl");
    let _ = writeln!(out, "{indent}{lo_v} = vector.broadcast {rel_lo} : i32 to {i32_2d}");
    let _ = writeln!(out, "{indent}{hi_v} = vector.broadcast {rel_hi} : i32 to {i32_2d}");
    let _ = writeln!(out, "{indent}{ge_lo} = arith.cmpi sge, {r2}, {lo_v} : {i32_2d}");
    let _ = writeln!(out, "{indent}{lt_hi} = arith.cmpi slt, {r2}, {hi_v} : {i32_2d}");
    let _ = writeln!(out, "{indent}{ok} = arith.andi {ge_lo}, {lt_hi} : {i1_2d}");
    let _ = writeln!(out, "{indent}{zero} = arith.constant dense<0.0> : {vty}");
    let _ = writeln!(out, "{indent}{cln} = arith.select {ok}, {raw}, {zero} : {i1_2d}, {vty}");
    let _ = writeln!(out, "{indent}vector.store {cln}, {vmem_ssa}[%c0, %c0] : {vmem_ty}, {vty}");
}

/// Computes tile overlap `[rel_lo, rel_hi)` of expert span `[start_e, end_e)` with aligned M-tile
/// `[m_start, m_end)`, returning `(rel_lo, rel_hi, is_partial)`.
#[allow(clippy::too_many_arguments)]
fn emit_tile_overlap_rel(
    out: &mut String,
    ind: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    start_e: &str,
    end_e: &str,
    m_start: &str,
    m_end: &str,
    c_tm: &str,
) -> (String, String, String) {
    let lo = next_ssa("rg_lo");
    let hi = next_ssa("rg_hi");
    let rel_lo = next_ssa("rg_rlo");
    let rel_hi = next_ssa("rg_rhi");
    let p_lo = next_ssa("rg_plo");
    let p_hi = next_ssa("rg_phi");
    let is_partial = next_ssa("rg_prt");
    let _ = writeln!(out, "{ind}{lo} = arith.maxsi {start_e}, {m_start} : i32");
    let _ = writeln!(out, "{ind}{hi} = arith.minsi {end_e}, {m_end} : i32");
    let _ = writeln!(out, "{ind}{rel_lo} = arith.subi {lo}, {m_start} : i32");
    let _ = writeln!(out, "{ind}{rel_hi} = arith.subi {hi}, {m_start} : i32");
    let _ = writeln!(out, "{ind}{p_lo} = arith.cmpi sgt, {rel_lo}, %c0_i32 : i32");
    let _ = writeln!(out, "{ind}{p_hi} = arith.cmpi slt, {rel_hi}, {c_tm} : i32");
    let _ = writeln!(out, "{ind}{is_partial} = arith.ori {p_lo}, {p_hi} : i1");
    (rel_lo, rel_hi, is_partial)
}

/// Branches cleanly over full vs ragged-tail extent along one tiled axis `(dim, tile)`,
/// binding the compile-time constant `total_dim - rem` inside the tail branch so `libtpu`
/// statically verifies both tile-aligned start and end-of-buffer boundary slices.
#[allow(clippy::too_many_arguments)]
fn emit_dim_tail_branch(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    off_i32: &str,
    total_dim: u64,
    tile_dim: u64,
    mut body: impl FnMut(&mut String, &str, &mut dyn FnMut(&str) -> String, &str, u64) -> Result<(), TpuLowerError>,
) -> Result<(), TpuLowerError> {
    let rem = total_dim % tile_dim;
    if rem == 0 {
        body(out, ind, nssa, off_i32, tile_dim)
    } else if total_dim < tile_dim {
        body(out, ind, nssa, "%c0_i32", rem)
    } else {
        let lim = total_dim - tile_dim;
        let tail_off = total_dim - rem;
        let c_lim = nssa("rg_tlm");
        let is_full = nssa("rg_tfl");
        let _ = writeln!(out, "{ind}{c_lim} = arith.constant {lim} : i32");
        let _ = writeln!(out, "{ind}{is_full} = arith.cmpi sle, {off_i32}, {c_lim} : i32");
        let _ = writeln!(out, "{ind}scf.if {is_full} {{");
        let sub = format!("{ind}  ");
        body(out, &sub, nssa, off_i32, tile_dim)?;
        let _ = writeln!(out, "{ind}}} else {{");
        let c_tail = nssa("rg_tof");
        let _ = writeln!(out, "{sub}{c_tail} = arith.constant {tail_off} : i32");
        body(out, &sub, nssa, &c_tail, rem)?;
        let _ = writeln!(out, "{ind}}}");
        Ok(())
    }
}

/// Stages a 1D (or `[E, D]` expert-sliced) hook side tensor of length `live_d <= tile_d` into
/// VMEM and returns its loaded `vector<{tile_d}xf32>` SSA value.
#[allow(clippy::too_many_arguments)]
fn emit_load_1d_hook_side(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    h_ssa: &str,
    h_ty: &str,
    ss: &RaggedHookSideScratch,
    sem: &str,
    e_opt: Option<&str>,
    off: &str,
    tile_d: u64,
    live_d: u64,
) -> Result<String, TpuLowerError> {
    let h1_ty = format_tpu_memref_shape(&[live_d], ss.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let h_sl_ssa = if let Some(e) = e_opt.filter(|_| ss.index.group) {
        let h2_ty = format_tpu_memref_shape(&[1, live_d], ss.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let s2 = nssa("rg_sd2");
        let s1 = nssa("rg_sd1");
        let _ = writeln!(out, "{ind}{s2} = tpu.memref_slice {h_ssa}[{e}, {off}] : {h_ty} -> {h2_ty}");
        let _ = writeln!(out, "{ind}{s1} = tpu.memref_squeeze {s2} : {h2_ty} -> {h1_ty}");
        s1
    } else {
        let s1 = nssa("rg_sd1");
        let _ = writeln!(out, "{ind}{s1} = tpu.memref_slice {h_ssa}[{off}] : {h_ty} -> {h1_ty}");
        s1
    };
    emit_bounded_vmem_xfer(
        out, ind, nssa, &h_sl_ssa, &h1_ty, &ss.ssa, &ss.ty, sem, ss.dtype,
        &[tile_d], &[live_d], None, false,
    )?;
    let raw_vty = format_mlir_vector(&[tile_d], ss.dtype);
    let f32_1d = format_mlir_vector(&[tile_d], ScalarDType::F32);
    let mut v = nssa("rg_sdl");
    let _ = writeln!(out, "{ind}{v} = vector.load {}[%c0] : {}, {raw_vty}", ss.ssa, ss.ty);
    if ss.dtype != ScalarDType::F32 {
        let cvt = scalar_cast_op(ss.dtype, ScalarDType::F32)?;
        let c = nssa("rg_sdc");
        let _ = writeln!(out, "{ind}{c} = {cvt} {v} : {raw_vty} to {f32_1d}");
        v = c;
    }
    Ok(v)
}

/// Stages and broadcasts bound `epilogue_hook` side inputs for output tile `[row_off, col_off]`
/// (`live_r, live_c`) into F32 vectors matching `acc_sh`.
#[allow(clippy::too_many_arguments)]
fn emit_load_ragged_hook_sides(
    out: &mut String,
    ind: &str,
    nssa: &mut dyn FnMut(&str) -> String,
    side_ids: &[BufferId],
    side_scratches: &[RaggedHookSideScratch],
    view_ssa: &BTreeMap<BufferId, (String, String)>,
    sem: &str,
    acc_sh: &[u64; 2],
    (e_opt, r_off, c_off): (Option<&str>, &str, &str),
    (live_r, live_c): (u64, u64),
) -> Result<Vec<String>, TpuLowerError> {
    let f32_2d = format_mlir_vector(acc_sh, ScalarDType::F32);
    let mut out_vecs = Vec::with_capacity(side_scratches.len());
    for (&sv_id, ss) in side_ids.iter().zip(side_scratches) {
        let (h_ssa, h_ty) = &view_ssa[&sv_id];
        let v_f32 = match (ss.index.row, ss.index.col) {
            (HookAxis::Broadcast, HookAxis::Broadcast) => {
                if let Some(e_i32) = e_opt.filter(|_| ss.index.group) {
                    let h1_ty = format_tpu_memref_shape(&[1], ss.dtype, MemorySpace::Gmem, None)
                        .map_err(TpuLowerError::Lower)?;
                    let sl = nssa("rg_sds");
                    let _ = writeln!(out, "{ind}{sl} = tpu.memref_slice {h_ssa}[{e_i32}] : {h_ty} -> {h1_ty}");
                    emit_sync_dma_sem(out, ind, &sl, &h1_ty, &ss.ssa, &ss.ty, sem);
                } else {
                    emit_sync_dma_sem(out, ind, h_ssa, h_ty, &ss.ssa, &ss.ty, sem);
                }
                let sc = nssa("rg_sdv");
                let _ = writeln!(out, "{ind}{sc} = memref.load {}[%c0] : {}", ss.ssa, ss.ty);
                let sc_f32 = if ss.dtype != ScalarDType::F32 {
                    let cvt = scalar_cast_op(ss.dtype, ScalarDType::F32)?;
                    let src_e = crate::layout::scalar_dtype_to_mlir(crate::layout::storage_dtype(ss.dtype));
                    let c = nssa("rg_sdc");
                    let _ = writeln!(out, "{ind}{c} = {cvt} {sc} : {src_e} to f32");
                    c
                } else {
                    sc
                };
                let bc = nssa("rg_sdbc");
                let _ = writeln!(out, "{ind}{bc} = vector.broadcast {sc_f32} : f32 to {f32_2d}");
                bc
            }
            (HookAxis::Broadcast, HookAxis::Block(1)) => {
                let v = emit_load_1d_hook_side(
                    out, ind, nssa, h_ssa, h_ty, ss, sem, e_opt, c_off, acc_sh[1], live_c,
                )?;
                let f32_1d = format_mlir_vector(&[acc_sh[1]], ScalarDType::F32);
                let bc = nssa("rg_sdbc");
                let _ = writeln!(out, "{ind}{bc} = vector.broadcast {v} : {f32_1d} to {f32_2d}");
                bc
            }
            (HookAxis::Block(1), HookAxis::Broadcast) => {
                let v = emit_load_1d_hook_side(
                    out, ind, nssa, h_ssa, h_ty, ss, sem, e_opt, r_off, acc_sh[0], live_r,
                )?;
                let f32_1d = format_mlir_vector(&[acc_sh[0]], ScalarDType::F32);
                let f32_r1 = format_mlir_vector(&[acc_sh[0], 1], ScalarDType::F32);
                let r1 = nssa("rg_sdr1");
                let bc = nssa("rg_sdbc");
                let _ = writeln!(out, "{ind}{r1} = vector.shape_cast {v} : {f32_1d} to {f32_r1}");
                let _ = writeln!(out, "{ind}{bc} = vector.broadcast {r1} : {f32_r1} to {f32_2d}");
                bc
            }
            (HookAxis::Block(1), HookAxis::Block(1)) => {
                emit_bounded_2d_or_expert_dma(
                    out, ind, nssa, (h_ssa, h_ty), (&ss.ssa, &ss.ty), sem, ss.dtype,
                    (e_opt.filter(|_| ss.index.group), r_off, c_off),
                    (acc_sh[0], acc_sh[1]), (live_r, live_c), None, false,
                )?;
                let raw_vty = format_mlir_vector(acc_sh, ss.dtype);
                let mut v = nssa("rg_sdl");
                let _ = writeln!(out, "{ind}{v} = vector.load {}[%c0, %c0] : {}, {raw_vty}", ss.ssa, ss.ty);
                if ss.dtype != ScalarDType::F32 {
                    let cvt = scalar_cast_op(ss.dtype, ScalarDType::F32)?;
                    let c = nssa("rg_sdc");
                    let _ = writeln!(out, "{ind}{c} = {cvt} {v} : {raw_vty} to {f32_2d}");
                    v = c;
                }
                v
            }
            other => {
                return Err(TpuLowerError::Lower(format!(
                    "RaggedGroupedGemm epilogue_hook side unsupported index axes {other:?}"
                )));
            }
        };
        out_vecs.push(v_f32);
    }
    Ok(out_vecs)
}

/// Emits complete Mosaic TPU MLIR for one `TileOpAttachment::RaggedGroupedGemm` (`GMM` or `TGMM`),
/// supporting full & ragged `M`/`N`/`K` tiles and bound `epilogue_hook` side tensors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_ragged_grouped_gemm(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    inputs: &[BufferId],
    output: BufferId,
    o_global_shape: &[u64],
    view_by_id: &BTreeMap<BufferId, &TensorView>,
    view_ssa: &BTreeMap<BufferId, (String, String)>,
    scratch: &RaggedGemmScratch,
    grid_coords: &[String; 3],
    is_tgmm: bool,
    transpose_b: bool,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    epilogue_hook: Option<&str>,
) -> Result<(), TpuLowerError> {
    let av = view_by_id[&inputs[0]];
    let bv = view_by_id[&inputs[1]];
    let gsv = view_by_id[&inputs[2]];
    let ov = view_by_id[&output];
    let (a_hbm, a_ty) = &view_ssa[&inputs[0]];
    let (b_hbm, b_ty) = &view_ssa[&inputs[1]];
    let (gs_hbm, gs_ty) = &view_ssa[&inputs[2]];
    let (o_hbm, o_ty) = &view_ssa[&output];
    let side_ids = &inputs[3..];
    let (tm, tn, tk) = (u64::from(tile_m), u64::from(tile_n), u64::from(tile_k));
    let num_experts = gsv.shape[0];
    let m_total = av.shape[0];

    // Stage group_sizes [E] ONCE from HBM -> TPU <smem>.
    emit_sync_dma_sem(out, indent, gs_hbm, gs_ty, &scratch.gs_smem.0, &scratch.gs_smem.1, &scratch.sync_sem);

    let emit_cast_and_store_out = |out: &mut String,
                                   ind: &str,
                                   nssa: &mut dyn FnMut(&str) -> String,
                                   acc_sh: &[u64; 2],
                                   e_opt: Option<&str>,
                                   r_off: &str,
                                   c_off: &str,
                                   (live_r, live_c): (u64, u64)|
     -> Result<(), TpuLowerError> {
        let f32_vty = format_mlir_vector(acc_sh, ScalarDType::F32);
        let out_vty = format_mlir_vector(acc_sh, ov.dtype);
        let idxs = repeated_tokens("%c0", acc_sh.len());
        let mut val = nssa("rg_accl");
        let _ = writeln!(out, "{ind}{val} = vector.load {}[{idxs}] : {}, {f32_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
        if let Some(canon) = epilogue_hook {
            let side_vecs = emit_load_ragged_hook_sides(
                out, ind, nssa, side_ids, &scratch.side_scratches, view_ssa, &scratch.sync_sem,
                acc_sh, (e_opt, r_off, c_off), (live_r, live_c),
            )?;
            val = emit_tpu_inline_f32_hook(out, ind, nssa, val, &side_vecs, acc_sh, canon)?;
        }
        if ov.dtype != ScalarDType::F32 {
            let cvt = scalar_cast_op(ScalarDType::F32, ov.dtype)?;
            let c = nssa("rg_ocvt");
            let _ = writeln!(out, "{ind}{c} = {cvt} {val} : {f32_vty} to {out_vty}");
            val = c;
        }
        let _ = writeln!(out, "{ind}vector.store {val}, {}[{idxs}] : {}, {out_vty}", scratch.out_vmem.0, scratch.out_vmem.1);
        Ok(())
    };

    let c_tk = next_ssa("rg_tk");
    let c_tn = next_ssa("rg_tn");
    let c_tm = next_ssa("rg_tm");
    let _ = writeln!(out, "{indent}{c_tk} = arith.constant {tk} : i32");
    let _ = writeln!(out, "{indent}{c_tn} = arith.constant {tn} : i32");
    let _ = writeln!(out, "{indent}{c_tm} = arith.constant {tm} : i32");

    if is_tgmm {
        let k_total = av.shape[1];
        let n_total = bv.shape[1];
        let e_i32 = &grid_coords[0];
        let k_off = emit_aligned_offset(out, indent, next_ssa, &grid_coords[1], &c_tk, tk, "rg_koff");
        let n_off = emit_aligned_offset(out, indent, next_ssa, &grid_coords[2], &c_tn, tn, "rg_noff");
        let e_idx = next_ssa("rg_eidx");
        let _ = writeln!(out, "{indent}{e_idx} = arith.index_cast {e_i32} : i32 to index");

        // Compute expert start offset in <smem>: start_e = sum_{j < e} group_sizes[j].
        let _ = writeln!(out, "{indent}memref.store %c0_i32, {}[%c0] : {}", scratch.cur_smem.0, scratch.cur_smem.1);
        let j_iv = next_ssa("rg_j");
        let _ = writeln!(out, "{indent}scf.for {j_iv} = %c0 to {e_idx} step %c1 {{");
        let sub = format!("{indent}  ");
        let prev = next_ssa("rg_ps");
        let gj = next_ssa("rg_gj");
        let sum = next_ssa("rg_ns");
        let _ = writeln!(out, "{sub}{prev} = memref.load {}[%c0] : {}", scratch.cur_smem.0, scratch.cur_smem.1);
        let _ = writeln!(out, "{sub}{gj} = memref.load {}[{j_iv}] : {}", scratch.gs_smem.0, scratch.gs_smem.1);
        let _ = writeln!(out, "{sub}{sum} = arith.addi {prev}, {gj} : i32");
        let _ = writeln!(out, "{sub}memref.store {sum}, {}[%c0] : {}", scratch.cur_smem.0, scratch.cur_smem.1);
        let _ = writeln!(out, "{indent}}}");

        let start_e = next_ssa("rg_ste");
        let sz_e = next_ssa("rg_sze");
        let end_e = next_ssa("rg_ene");
        let acc_sh = if transpose_b { [tn, tk] } else { [tk, tn] };
        let acc_vty = format_mlir_vector(&acc_sh, ScalarDType::F32);
        let z_acc = next_ssa("rg_za");
        let _ = writeln!(out, "{indent}{start_e} = memref.load {}[%c0] : {}", scratch.cur_smem.0, scratch.cur_smem.1);
        let _ = writeln!(out, "{indent}{sz_e} = memref.load {}[{e_idx}] : {}", scratch.gs_smem.0, scratch.gs_smem.1);
        let _ = writeln!(out, "{indent}{end_e} = arith.addi {start_e}, {sz_e} : i32");
        let _ = writeln!(out, "{indent}{z_acc} = arith.constant dense<0.0> : {acc_vty}");
        let _ = writeln!(out, "{indent}vector.store {z_acc}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);

        let lhs_vty = format_mlir_vector(&[tm, tk], av.dtype);
        let rhs_vty = format_mlir_vector(&[tm, tn], bv.dtype);
        let a_sl_ty = format_tpu_memref_shape(&[tm, tk], av.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let b_sl_ty = format_tpu_memref_shape(&[tm, tn], bv.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;

        let emit_tgmm_slot = |out: &mut String,
                              ind: &str,
                              nssa: &mut dyn FnMut(&str) -> String,
                              slot: usize,
                              m_start: &str| {
            let m_end = nssa("rg_me");
            let _ = writeln!(out, "{ind}{m_end} = arith.addi {m_start}, {c_tm} : i32");
            let (rel_lo, rel_hi, is_partial) =
                emit_tile_overlap_rel(out, ind, nssa, &start_e, &end_e, m_start, &m_end, &c_tm);
            let _ = writeln!(out, "{ind}scf.if {is_partial} {{");
            let mi = format!("{ind}  ");
            emit_mask_row_range_2d(out, &mi, nssa, &scratch.lhs_slots[slot].0, &scratch.lhs_slots[slot].1, av.dtype, tm, tk, &rel_lo, &rel_hi);
            emit_mask_row_range_2d(out, &mi, nssa, &scratch.rhs_slots[slot].0, &scratch.rhs_slots[slot].1, bv.dtype, tm, tn, &rel_lo, &rel_hi);
            let _ = writeln!(out, "{ind}}}");
            emit_slot_matmul_accum(out, ind, nssa, scratch, slot, &lhs_vty, &rhs_vty, &acc_vty, transpose_b, true, false);
        };

        let emit_tgmm_k_n = |out: &mut String,
                             ind: &str,
                             nssa: &mut dyn FnMut(&str) -> String,
                             (k_eff, live_k): (&str, u64),
                             (n_eff, live_n): (&str, u64)|
         -> Result<(), TpuLowerError> {
            let fast_full = m_total.is_multiple_of(tm) && live_k == tk && live_n == tn;
            let nonempty = nssa("rg_ne");
            let _ = writeln!(out, "{ind}{nonempty} = arith.cmpi sgt, {sz_e}, %c0_i32 : i32");
            let _ = writeln!(out, "{ind}scf.if {nonempty} {{");
            let bi = format!("{ind}  ");
            let tm_m1 = nssa("rg_tmm1");
            let t_first_i32 = nssa("rg_tf");
            let end_pad = nssa("rg_ep");
            let t_last_i32 = nssa("rg_tl");
            let t_cnt_i32 = nssa("rg_tc");
            let t_cnt = nssa("rg_tci");
            let _ = writeln!(out, "{bi}{tm_m1} = arith.constant {} : i32", tm - 1);
            let _ = writeln!(out, "{bi}{t_first_i32} = arith.divsi {start_e}, {c_tm} : i32");
            let _ = writeln!(out, "{bi}{end_pad} = arith.addi {end_e}, {tm_m1} : i32");
            let _ = writeln!(out, "{bi}{t_last_i32} = arith.divsi {end_pad}, {c_tm} : i32");
            let _ = writeln!(out, "{bi}{t_cnt_i32} = arith.subi {t_last_i32}, {t_first_i32} : i32");
            let _ = writeln!(out, "{bi}{t_cnt} = arith.index_cast {t_cnt_i32} : i32 to index");

            if fast_full {
                let c2_idx = nssa("rg_c2");
                let pair_cnt = nssa("rg_pc");
                let even_cnt = nssa("rg_ec");
                let miv = nssa("rg_miv");
                let _ = writeln!(out, "{bi}{c2_idx} = arith.constant 2 : index");
                let _ = writeln!(out, "{bi}{pair_cnt} = arith.divui {t_cnt}, {c2_idx} : index");
                let _ = writeln!(out, "{bi}{even_cnt} = arith.muli {pair_cnt}, {c2_idx} : index");
                let _ = writeln!(out, "{bi}scf.for {miv} = %c0 to {even_cnt} step {c2_idx} {{");
                let li = format!("{bi}  ");
                let d0_i32 = nssa("rg_d0");
                let t0 = nssa("rg_t0");
                let t1 = nssa("rg_t1");
                let c1_i32 = nssa("rg_c1i");
                let _ = writeln!(out, "{li}{d0_i32} = arith.index_cast {miv} : index to i32");
                let _ = writeln!(out, "{li}{t0} = arith.addi {t_first_i32}, {d0_i32} : i32");
                let _ = writeln!(out, "{li}{c1_i32} = arith.constant 1 : i32");
                let _ = writeln!(out, "{li}{t1} = arith.addi {t0}, {c1_i32} : i32");
                let m0_row = emit_aligned_offset(out, &li, nssa, &t0, &c_tm, tm, "rg_mr0");
                let m1_row = emit_aligned_offset(out, &li, nssa, &t1, &c_tm, tm, "rg_mr1");
                let asl0 = nssa("rg_a0");
                let bsl0 = nssa("rg_b0");
                let asl1 = nssa("rg_a1");
                let bsl1 = nssa("rg_b1");
                let _ = writeln!(out, "{li}{asl0} = tpu.memref_slice {a_hbm}[{m0_row}, {k_eff}] : {a_ty} -> {a_sl_ty}");
                let _ = writeln!(out, "{li}{bsl0} = tpu.memref_slice {b_hbm}[{m0_row}, {n_eff}] : {b_ty} -> {b_sl_ty}");
                let _ = writeln!(out, "{li}{asl1} = tpu.memref_slice {a_hbm}[{m1_row}, {k_eff}] : {a_ty} -> {a_sl_ty}");
                let _ = writeln!(out, "{li}{bsl1} = tpu.memref_slice {b_hbm}[{m1_row}, {n_eff}] : {b_ty} -> {b_sl_ty}");
                emit_double_buf_dma_pair(
                    out, &li, nssa, scratch,
                    [(&asl0, &a_sl_ty), (&asl1, &a_sl_ty)],
                    [(&bsl0, &b_sl_ty), (&bsl1, &b_sl_ty)],
                    |out, subi, s_ssa, s| emit_tgmm_slot(out, subi, s_ssa, s, if s == 0 { &m0_row } else { &m1_row }),
                );
                let _ = writeln!(out, "{bi}}}");
                let has_odd = nssa("rg_ho");
                let _ = writeln!(out, "{bi}{has_odd} = arith.cmpi ult, {even_cnt}, {t_cnt} : index");
                let _ = writeln!(out, "{bi}scf.if {has_odd} {{");
                let oi = format!("{bi}  ");
                let o_i32 = nssa("rg_oi");
                let t_o = nssa("rg_to");
                let _ = writeln!(out, "{oi}{o_i32} = arith.index_cast {even_cnt} : index to i32");
                let _ = writeln!(out, "{oi}{t_o} = arith.addi {t_first_i32}, {o_i32} : i32");
                let o_row = emit_aligned_offset(out, &oi, nssa, &t_o, &c_tm, tm, "rg_or");
                emit_bounded_2d_or_expert_dma(out, &oi, nssa, (a_hbm, a_ty), (&scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1), &scratch.sync_sem, av.dtype, (None, &o_row, k_eff), (tm, tk), (tm, tk), None, false)?;
                emit_bounded_2d_or_expert_dma(out, &oi, nssa, (b_hbm, b_ty), (&scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1), &scratch.sync_sem, bv.dtype, (None, &o_row, n_eff), (tm, tn), (tm, tn), None, false)?;
                emit_tgmm_slot(out, &oi, nssa, 0, &o_row);
                let _ = writeln!(out, "{bi}}}");
            } else {
                // Bounded M-tile walk handling ragged M, K, or N boundary tiles cleanly.
                let miv = nssa("rg_miv");
                let _ = writeln!(out, "{bi}scf.for {miv} = %c0 to {t_cnt} step %c1 {{");
                let li = format!("{bi}  ");
                let d0_i32 = nssa("rg_d0");
                let t0 = nssa("rg_t0");
                let _ = writeln!(out, "{li}{d0_i32} = arith.index_cast {miv} : index to i32");
                let _ = writeln!(out, "{li}{t0} = arith.addi {t_first_i32}, {d0_i32} : i32");
                let m_row = emit_aligned_offset(out, &li, nssa, &t0, &c_tm, tm, "rg_mr");
                let lt = scratch.lhs_m_tail.as_ref().map(|(s, t)| (s.as_str(), t.as_str()));
                let rt = scratch.rhs_m_tail.as_ref().map(|(s, t)| (s.as_str(), t.as_str()));
                emit_dim_tail_branch(out, &li, nssa, &m_row, m_total, tm, |out, mi, m_ssa, m_eff, live_m| {
                    emit_bounded_2d_or_expert_dma(out, mi, m_ssa, (a_hbm, a_ty), (&scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1), &scratch.sync_sem, av.dtype, (None, m_eff, k_eff), (tm, tk), (live_m, live_k), lt, false)?;
                    emit_bounded_2d_or_expert_dma(out, mi, m_ssa, (b_hbm, b_ty), (&scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1), &scratch.sync_sem, bv.dtype, (None, m_eff, n_eff), (tm, tn), (live_m, live_n), rt, false)?;
                    Ok(())
                })?;
                emit_tgmm_slot(out, &li, nssa, 0, &m_row);
                let _ = writeln!(out, "{bi}}}");
            }
            let _ = writeln!(out, "{ind}}}");
            let (o1, o2, lr, lc) = if transpose_b {
                (n_eff, k_eff, live_n, live_k)
            } else {
                (k_eff, n_eff, live_k, live_n)
            };
            emit_cast_and_store_out(out, ind, nssa, &acc_sh, Some(e_i32), o1, o2, (lr, lc))?;
            emit_bounded_2d_or_expert_dma(
                out, ind, nssa, (o_hbm, o_ty), (&scratch.out_vmem.0, &scratch.out_vmem.1),
                &scratch.sync_sem, ov.dtype, (Some(e_i32), o1, o2), (acc_sh[0], acc_sh[1]), (lr, lc), None, true,
            )
        };

        emit_dim_tail_branch(out, indent, next_ssa, &k_off, k_total, tk, |out, ki, k_ssa, k_eff, live_k| {
            emit_dim_tail_branch(out, ki, k_ssa, &n_off, n_total, tn, |out, ni, n_ssa, n_eff, live_n| {
                emit_tgmm_k_n(out, ni, n_ssa, (k_eff, live_k), (n_eff, live_n))
            })
        })?;
        return Ok(());
    }

    // GMM: grid = [M_tiles, N_tiles, 1], 2D parallel across BOTH output M and N tiles!
    let k_total = av.shape[1];
    let n_total = o_global_shape[1];
    let full_k_tiles = k_total / tk;
    let rem_k = k_total % tk;
    let m_start = emit_aligned_offset(out, indent, next_ssa, &grid_coords[0], &c_tm, tm, "rg_mst");
    let m_end = next_ssa("rg_mend");
    let n_off = emit_aligned_offset(out, indent, next_ssa, &grid_coords[1], &c_tn, tn, "rg_noff");
    let c_e = next_ssa("rg_ce");
    let _ = writeln!(out, "{indent}{m_end} = arith.addi {m_start}, {c_tm} : i32");
    let _ = writeln!(out, "{indent}{c_e} = arith.constant {num_experts} : index");

    let lhs_vty = format_mlir_vector(&[tm, tk], av.dtype);
    let rhs_sh = if transpose_b { [tn, tk] } else { [tk, tn] };
    let rhs_vty = format_mlir_vector(&rhs_sh, bv.dtype);
    let acc_vty = format_mlir_vector(&[tm, tn], ScalarDType::F32);
    let a_sl_ty = format_tpu_memref_shape(&[tm, tk], av.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let b_3d_ty = format_tpu_memref_shape(&[1, rhs_sh[0], rhs_sh[1]], bv.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let b_2d_ty = format_tpu_memref_shape(&rhs_sh, bv.dtype, MemorySpace::Gmem, None)
        .map_err(TpuLowerError::Lower)?;
    let z_acc = next_ssa("rg_za");
    let _ = writeln!(out, "{indent}{z_acc} = arith.constant dense<0.0> : {acc_vty}");
    let _ = writeln!(out, "{indent}vector.store {z_acc}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);

    let emit_gmm_mma = |out: &mut String,
                        ind: &str,
                        nssa: &mut dyn FnMut(&str) -> String,
                        slot: usize,
                        is_partial: &str,
                        rel_lo: &str,
                        rel_hi: &str| {
        let _ = writeln!(out, "{ind}scf.if {is_partial} {{");
        let mi = format!("{ind}  ");
        emit_mask_row_range_2d(out, &mi, nssa, &scratch.lhs_slots[slot].0, &scratch.lhs_slots[slot].1, av.dtype, tm, tk, rel_lo, rel_hi);
        let _ = writeln!(out, "{ind}}}");
        emit_slot_matmul_accum(out, ind, nssa, scratch, slot, &lhs_vty, &rhs_vty, &acc_vty, false, false, transpose_b);
    };

    let emit_gmm_tile = |out: &mut String,
                         ind: &str,
                         nssa: &mut dyn FnMut(&str) -> String,
                         (m_eff, live_m): (&str, u64),
                         (n_eff, live_n): (&str, u64)|
     -> Result<(), TpuLowerError> {
        let (start_smem, start_smem_ty) = (&scratch.start_smem.0, &scratch.start_smem.1);
        let _ = writeln!(out, "{ind}memref.store %c0_i32, {start_smem}[%c0] : {start_smem_ty}");
        let eiv = nssa("rg_eiv");
        let _ = writeln!(out, "{ind}scf.for {eiv} = %c0 to {c_e} step %c1 {{");
        let ei = format!("{ind}  ");
        let e_i32 = nssa("rg_ei32");
        let start_e = nssa("rg_ste");
        let sz_e = nssa("rg_sze");
        let end_e = nssa("rg_ene");
        let ov_lo = nssa("rg_olo");
        let ov_hi = nssa("rg_ohi");
        let overlaps = nssa("rg_ov");
        let _ = writeln!(out, "{ei}{e_i32} = arith.index_cast {eiv} : index to i32");
        let _ = writeln!(out, "{ei}{start_e} = memref.load {start_smem}[%c0] : {start_smem_ty}");
        let _ = writeln!(out, "{ei}{sz_e} = memref.load {}[{eiv}] : {}", scratch.gs_smem.0, scratch.gs_smem.1);
        let _ = writeln!(out, "{ei}{end_e} = arith.addi {start_e}, {sz_e} : i32");
        let _ = writeln!(out, "{ei}memref.store {end_e}, {start_smem}[%c0] : {start_smem_ty}");
        let _ = writeln!(out, "{ei}{ov_lo} = arith.maxsi {start_e}, {m_start} : i32");
        let _ = writeln!(out, "{ei}{ov_hi} = arith.minsi {end_e}, {m_end} : i32");
        let _ = writeln!(out, "{ei}{overlaps} = arith.cmpi slt, {ov_lo}, {ov_hi} : i32");
        let _ = writeln!(out, "{ei}scf.if {overlaps} {{");
        let bi = format!("{ei}  ");
        let (rel_lo, rel_hi, is_partial) =
            emit_tile_overlap_rel(out, &bi, nssa, &start_e, &end_e, &m_start, &m_end, &c_tm);

        let full_tile = live_m == tm && live_n == tn;
        if full_tile {
            let even_k = (full_k_tiles / 2) * 2;
            if even_k > 0 {
                let c_ek = nssa("rg_ek");
                let c2 = nssa("rg_k2");
                let kiv = nssa("rg_kiv");
                let _ = writeln!(out, "{bi}{c_ek} = arith.constant {even_k} : index");
                let _ = writeln!(out, "{bi}{c2} = arith.constant 2 : index");
                let _ = writeln!(out, "{bi}scf.for {kiv} = %c0 to {c_ek} step {c2} {{");
                let ki = format!("{bi}  ");
                let k0_i32 = nssa("rg_k0");
                let c1_i32 = nssa("rg_k1i");
                let k1_i32 = nssa("rg_k1");
                let _ = writeln!(out, "{ki}{k0_i32} = arith.index_cast {kiv} : index to i32");
                let _ = writeln!(out, "{ki}{c1_i32} = arith.constant 1 : i32");
                let _ = writeln!(out, "{ki}{k1_i32} = arith.addi {k0_i32}, {c1_i32} : i32");
                let k0_off = emit_aligned_offset(out, &ki, nssa, &k0_i32, &c_tk, tk, "rg_ko0");
                let k1_off = emit_aligned_offset(out, &ki, nssa, &k1_i32, &c_tk, tk, "rg_ko1");
                let asl0 = nssa("rg_a0");
                let bsl0_3 = nssa("rg_b30");
                let bsl0 = nssa("rg_b0");
                let asl1 = nssa("rg_a1");
                let bsl1_3 = nssa("rg_b31");
                let bsl1 = nssa("rg_b1");
                let _ = writeln!(out, "{ki}{asl0} = tpu.memref_slice {a_hbm}[{m_eff}, {k0_off}] : {a_ty} -> {a_sl_ty}");
                let (b0a, b0b) = if transpose_b { (n_eff, k0_off.as_str()) } else { (k0_off.as_str(), n_eff) };
                let (b1a, b1b) = if transpose_b { (n_eff, k1_off.as_str()) } else { (k1_off.as_str(), n_eff) };
                let _ = writeln!(out, "{ki}{bsl0_3} = tpu.memref_slice {b_hbm}[{e_i32}, {b0a}, {b0b}] : {b_ty} -> {b_3d_ty}");
                let _ = writeln!(out, "{ki}{bsl0} = tpu.memref_squeeze {bsl0_3} : {b_3d_ty} -> {b_2d_ty}");
                let _ = writeln!(out, "{ki}{asl1} = tpu.memref_slice {a_hbm}[{m_eff}, {k1_off}] : {a_ty} -> {a_sl_ty}");
                let _ = writeln!(out, "{ki}{bsl1_3} = tpu.memref_slice {b_hbm}[{e_i32}, {b1a}, {b1b}] : {b_ty} -> {b_3d_ty}");
                let _ = writeln!(out, "{ki}{bsl1} = tpu.memref_squeeze {bsl1_3} : {b_3d_ty} -> {b_2d_ty}");
                emit_double_buf_dma_pair(
                    out, &ki, nssa, scratch,
                    [(&asl0, &a_sl_ty), (&asl1, &a_sl_ty)],
                    [(&bsl0, &b_2d_ty), (&bsl1, &b_2d_ty)],
                    |out, subi, s_ssa, s| emit_gmm_mma(out, subi, s_ssa, s, &is_partial, &rel_lo, &rel_hi),
                );
                let _ = writeln!(out, "{bi}}}");
            }
            if !full_k_tiles.is_multiple_of(2) {
                let ko = nssa("rg_kod");
                let _ = writeln!(out, "{bi}{ko} = arith.constant {} : i32", even_k * tk);
                let (ba, bb) = if transpose_b { (n_eff, ko.as_str()) } else { (ko.as_str(), n_eff) };
                emit_bounded_2d_or_expert_dma(out, &bi, nssa, (a_hbm, a_ty), (&scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1), &scratch.sync_sem, av.dtype, (None, m_eff, &ko), (tm, tk), (tm, tk), None, false)?;
                emit_bounded_2d_or_expert_dma(out, &bi, nssa, (b_hbm, b_ty), (&scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1), &scratch.sync_sem, bv.dtype, (Some(&e_i32), ba, bb), (rhs_sh[0], rhs_sh[1]), (rhs_sh[0], rhs_sh[1]), None, false)?;
                emit_gmm_mma(out, &bi, nssa, 0, &is_partial, &rel_lo, &rel_hi);
            }
        } else if full_k_tiles > 0 {
            let c_fk = nssa("rg_fk");
            let kiv = nssa("rg_kiv");
            let _ = writeln!(out, "{bi}{c_fk} = arith.constant {full_k_tiles} : index");
            let _ = writeln!(out, "{bi}scf.for {kiv} = %c0 to {c_fk} step %c1 {{");
            let ki = format!("{bi}  ");
            let k_i32 = nssa("rg_ki");
            let _ = writeln!(out, "{ki}{k_i32} = arith.index_cast {kiv} : index to i32");
            let k_off = emit_aligned_offset(out, &ki, nssa, &k_i32, &c_tk, tk, "rg_ko");
            let (ba, bb, br, bc) = if transpose_b { (n_eff, k_off.as_str(), live_n, tk) } else { (k_off.as_str(), n_eff, tk, live_n) };
            let lt = scratch.lhs_m_tail.as_ref().map(|(s, t)| (s.as_str(), t.as_str()));
            emit_bounded_2d_or_expert_dma(out, &ki, nssa, (a_hbm, a_ty), (&scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1), &scratch.sync_sem, av.dtype, (None, m_eff, &k_off), (tm, tk), (live_m, tk), lt, false)?;
            emit_bounded_2d_or_expert_dma(out, &ki, nssa, (b_hbm, b_ty), (&scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1), &scratch.sync_sem, bv.dtype, (Some(&e_i32), ba, bb), (rhs_sh[0], rhs_sh[1]), (br, bc), None, false)?;
            emit_gmm_mma(out, &ki, nssa, 0, &is_partial, &rel_lo, &rel_hi);
            let _ = writeln!(out, "{bi}}}");
        }
        if rem_k > 0 {
            let ko = nssa("rg_kr");
            let _ = writeln!(out, "{bi}{ko} = arith.constant {} : i32", full_k_tiles * tk);
            let (ba, bb, br, bc) = if transpose_b { (n_eff, ko.as_str(), live_n, rem_k) } else { (ko.as_str(), n_eff, rem_k, live_n) };
            let lt = scratch.lhs_m_tail.as_ref().map(|(s, t)| (s.as_str(), t.as_str()));
            emit_bounded_2d_or_expert_dma(out, &bi, nssa, (a_hbm, a_ty), (&scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1), &scratch.sync_sem, av.dtype, (None, m_eff, &ko), (tm, tk), (live_m, rem_k), lt, false)?;
            emit_bounded_2d_or_expert_dma(out, &bi, nssa, (b_hbm, b_ty), (&scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1), &scratch.sync_sem, bv.dtype, (Some(&e_i32), ba, bb), (rhs_sh[0], rhs_sh[1]), (br, bc), None, false)?;
            emit_gmm_mma(out, &bi, nssa, 0, &is_partial, &rel_lo, &rel_hi);
        }
        let _ = writeln!(out, "{ei}}}");
        let _ = writeln!(out, "{ind}}}");

        emit_cast_and_store_out(out, ind, nssa, &[tm, tn], None, m_eff, n_eff, (live_m, live_n))?;
        let ot = scratch.out_m_tail.as_ref().map(|(s, t)| (s.as_str(), t.as_str()));
        emit_bounded_2d_or_expert_dma(
            out, ind, nssa, (o_hbm, o_ty), (&scratch.out_vmem.0, &scratch.out_vmem.1),
            &scratch.sync_sem, ov.dtype, (None, m_eff, n_eff), (tm, tn), (live_m, live_n), ot, true,
        )
    };

    emit_dim_tail_branch(out, indent, next_ssa, &m_start, m_total, tm, |out, mi, m_ssa, m_eff, live_m| {
        emit_dim_tail_branch(out, mi, m_ssa, &n_off, n_total, tn, |out, ni, n_ssa, n_eff, live_n| {
            emit_gmm_tile(out, ni, n_ssa, (m_eff, live_m), (n_eff, live_n))
        })
    })
}
