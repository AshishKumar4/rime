//! Mosaic TPU MLIR emitter for dynamic ragged grouped MoE GEMM (`GMM` and `TGMM`) lowered from
//! [`rime_schedule::tile_graph::TileOpAttachment::RaggedGroupedGemm`].
//!
//! Uses M-tile-outer hardware-aligned HBM DMA (`tpu.assume_multiple` on every tiled row/column
//! offset so every HBM slice respects `(8, 128)` TPU sublane/lane tiling even for arbitrary
//! unaligned `group_sizes`), `<smem>` staging for `group_sizes [E]` prefix sums, skips non-overlapping
//! experts, masks only boundary tiles in pure 2D VPU (zero unaligned ragged DMA waterfalls, zero
//! cross-expert RMW races, zero NaN cross-expert contamination), overlaps HBM loads with MXU matmuls
//! via 2-stage VMEM double buffering, fuses transposes into `#tpu.dot_dimension_numbers`, and
//! evaluates optional canonical `hook_ir` epilogues directly on VMEM tiles before HBM store.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rime_schedule::ir::{BufferId, MemorySpace, ScalarDType, ScheduleOp, TensorView, TpuCapabilities};
use rime_schedule::tile_graph::{TileOpAttachment, TiledProgram};

use crate::hook_emit::emit_tpu_inline_f32_hook;
use crate::layout::{
    derive_tpu_tile_layout, format_mlir_vector, format_tpu_memref_shape, format_tpu_smem_scalar,
};
use crate::mlir::{TpuLowerError, repeated_tokens, scalar_cast_op};
use crate::recurrence_emit::emit_tpu_matmul_op;

const DMA_SEM_TY: &str = "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>";

/// Pre-allocated VMEM/SMEM scratch params and DMA semaphores for one `RaggedGroupedGemm` op.
pub(crate) struct RaggedGemmScratch {
    pub gs_smem: (String, String),
    pub cur_smem: (String, String),
    pub start_smem: (String, String),
    pub lhs_slots: [(String, String); 2],
    pub rhs_slots: [(String, String); 2],
    pub acc_vmem: (String, String),
    pub out_vmem: (String, String),
    pub dmas_lhs: [String; 2],
    pub dmas_rhs: [String; 2],
    pub sync_sem: String,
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
            ..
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
        let gs_ty = format!("memref<{}xi32, #tpu.memory_space<smem>>", gsv.shape[0]);
        let cur_ty = format_tpu_smem_scalar(ScalarDType::I32);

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
                dmas_lhs: [format!("%rg_dl0_{op_idx}"), format!("%rg_dl1_{op_idx}")],
                dmas_rhs: [format!("%rg_dr0_{op_idx}"), format!("%rg_dr1_{op_idx}")],
                sync_sem: format!("%rg_ssem_{op_idx}"),
            },
        );
    }
    Ok((scratches, extra_vmem))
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

/// Emits complete Mosaic TPU MLIR for one `TileOpAttachment::RaggedGroupedGemm` (`GMM` or `TGMM`).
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
    let (tm, tn, tk) = (u64::from(tile_m), u64::from(tile_n), u64::from(tile_k));
    let num_experts = gsv.shape[0];
    let m_total = av.shape[0];
    if !m_total.is_multiple_of(tm) {
        return Err(TpuLowerError::Lower(format!(
            "RaggedGroupedGemm requires total_tokens={m_total} divisible by tile_m={tm}"
        )));
    }

    // Stage group_sizes [E] ONCE from HBM -> TPU <smem>.
    emit_sync_dma_sem(out, indent, gs_hbm, gs_ty, &scratch.gs_smem.0, &scratch.gs_smem.1, &scratch.sync_sem);

    let emit_cast_and_store_out = |out: &mut String,
                                   ind: &str,
                                   nssa: &mut dyn FnMut(&str) -> String,
                                   acc_sh: &[u64]|
     -> Result<(), TpuLowerError> {
        let f32_vty = format_mlir_vector(acc_sh, ScalarDType::F32);
        let out_vty = format_mlir_vector(acc_sh, ov.dtype);
        let idxs = repeated_tokens("%c0", acc_sh.len());
        let mut val = nssa("rg_accl");
        let _ = writeln!(out, "{ind}{val} = vector.load {}[{idxs}] : {}, {f32_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
        if let Some(canon) = epilogue_hook {
            val = emit_tpu_inline_f32_hook(out, ind, nssa, val, acc_sh, canon)?;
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
        // TGMM: grid = [E, K_tiles, N_tiles], 100% aligned M-tile walk over [floor(start/tm)..ceil(end/tm)).
        let k_total = av.shape[1];
        let n_total = bv.shape[1];
        if !k_total.is_multiple_of(tk) || !n_total.is_multiple_of(tn) {
            return Err(TpuLowerError::Lower(format!(
                "RaggedGroupedGemm TGMM requires K={k_total} divisible by tile_k={tk} and N={n_total} divisible by tile_n={tn}"
            )));
        }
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

        let nonempty = next_ssa("rg_ne");
        let _ = writeln!(out, "{indent}{nonempty} = arith.cmpi sgt, {sz_e}, %c0_i32 : i32");
        let _ = writeln!(out, "{indent}scf.if {nonempty} {{");
        let bi = format!("{indent}  ");
        let tm_m1 = next_ssa("rg_tmm1");
        let t_first_i32 = next_ssa("rg_tf");
        let end_pad = next_ssa("rg_ep");
        let t_last_i32 = next_ssa("rg_tl");
        let t_cnt_i32 = next_ssa("rg_tc");
        let t_cnt = next_ssa("rg_tci");
        let c2_idx = next_ssa("rg_c2");
        let pair_cnt = next_ssa("rg_pc");
        let even_cnt = next_ssa("rg_ec");
        let _ = writeln!(out, "{bi}{tm_m1} = arith.constant {} : i32", tm - 1);
        let _ = writeln!(out, "{bi}{t_first_i32} = arith.divsi {start_e}, {c_tm} : i32");
        let _ = writeln!(out, "{bi}{end_pad} = arith.addi {end_e}, {tm_m1} : i32");
        let _ = writeln!(out, "{bi}{t_last_i32} = arith.divsi {end_pad}, {c_tm} : i32");
        let _ = writeln!(out, "{bi}{t_cnt_i32} = arith.subi {t_last_i32}, {t_first_i32} : i32");
        let _ = writeln!(out, "{bi}{t_cnt} = arith.index_cast {t_cnt_i32} : i32 to index");
        let _ = writeln!(out, "{bi}{c2_idx} = arith.constant 2 : index");
        let _ = writeln!(out, "{bi}{pair_cnt} = arith.divui {t_cnt}, {c2_idx} : index");
        let _ = writeln!(out, "{bi}{even_cnt} = arith.muli {pair_cnt}, {c2_idx} : index");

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
            let vl = nssa("rg_vl");
            let vr = nssa("rg_vr");
            let va = nssa("rg_va");
            let vo = nssa("rg_vo");
            let _ = writeln!(out, "{ind}{vl} = vector.load {}[%c0, %c0] : {}, {lhs_vty}", scratch.lhs_slots[slot].0, scratch.lhs_slots[slot].1);
            let _ = writeln!(out, "{ind}{vr} = vector.load {}[%c0, %c0] : {}, {rhs_vty}", scratch.rhs_slots[slot].0, scratch.rhs_slots[slot].1);
            let _ = writeln!(out, "{ind}{va} = vector.load {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
            if transpose_b {
                emit_tpu_matmul_op(out, ind, &vo, &vr, &vl, &va, &rhs_vty, &lhs_vty, &acc_vty, true, false);
            } else {
                emit_tpu_matmul_op(out, ind, &vo, &vl, &vr, &va, &lhs_vty, &rhs_vty, &acc_vty, true, false);
            }
            let _ = writeln!(out, "{ind}vector.store {vo}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
        };

        // 2-stage double-buffered steady-state aligned M-tile loop (step 2) + odd remainder.
        let miv = next_ssa("rg_miv");
        let _ = writeln!(out, "{bi}scf.for {miv} = %c0 to {even_cnt} step {c2_idx} {{");
        let li = format!("{bi}  ");
        let d0_i32 = next_ssa("rg_d0");
        let t0 = next_ssa("rg_t0");
        let t1 = next_ssa("rg_t1");
        let c1_i32 = next_ssa("rg_c1i");
        let _ = writeln!(out, "{li}{d0_i32} = arith.index_cast {miv} : index to i32");
        let _ = writeln!(out, "{li}{t0} = arith.addi {t_first_i32}, {d0_i32} : i32");
        let _ = writeln!(out, "{li}{c1_i32} = arith.constant 1 : i32");
        let _ = writeln!(out, "{li}{t1} = arith.addi {t0}, {c1_i32} : i32");
        let m0_row = emit_aligned_offset(out, &li, next_ssa, &t0, &c_tm, tm, "rg_mr0");
        let m1_row = emit_aligned_offset(out, &li, next_ssa, &t1, &c_tm, tm, "rg_mr1");
        let asl0 = next_ssa("rg_a0");
        let bsl0 = next_ssa("rg_b0");
        let asl1 = next_ssa("rg_a1");
        let bsl1 = next_ssa("rg_b1");
        let _ = writeln!(out, "{li}{asl0} = tpu.memref_slice {a_hbm}[{m0_row}, {k_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{li}{bsl0} = tpu.memref_slice {b_hbm}[{m0_row}, {n_off}] : {b_ty} -> {b_sl_ty}");
        let _ = writeln!(out, "{li}{asl1} = tpu.memref_slice {a_hbm}[{m1_row}, {k_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{li}{bsl1} = tpu.memref_slice {b_hbm}[{m1_row}, {n_off}] : {b_ty} -> {b_sl_ty}");
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({bsl0} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({bsl1} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        let _ = writeln!(out, "{li}tpu.wait_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{li}tpu.wait_dma source({bsl0} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        emit_tgmm_slot(out, &li, next_ssa, 0, &m0_row);
        let _ = writeln!(out, "{li}tpu.wait_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{li}tpu.wait_dma source({bsl1} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        emit_tgmm_slot(out, &li, next_ssa, 1, &m1_row);
        let _ = writeln!(out, "{bi}}}");

        let has_odd = next_ssa("rg_ho");
        let _ = writeln!(out, "{bi}{has_odd} = arith.cmpi ult, {even_cnt}, {t_cnt} : index");
        let _ = writeln!(out, "{bi}scf.if {has_odd} {{");
        let oi = format!("{bi}  ");
        let o_i32 = next_ssa("rg_oi");
        let t_o = next_ssa("rg_to");
        let _ = writeln!(out, "{oi}{o_i32} = arith.index_cast {even_cnt} : index to i32");
        let _ = writeln!(out, "{oi}{t_o} = arith.addi {t_first_i32}, {o_i32} : i32");
        let o_row = emit_aligned_offset(out, &oi, next_ssa, &t_o, &c_tm, tm, "rg_or");
        let o_asl = next_ssa("rg_oa");
        let o_bsl = next_ssa("rg_ob");
        let _ = writeln!(out, "{oi}{o_asl} = tpu.memref_slice {a_hbm}[{o_row}, {k_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{oi}{o_bsl} = tpu.memref_slice {b_hbm}[{o_row}, {n_off}] : {b_ty} -> {b_sl_ty}");
        emit_sync_dma_sem(out, &oi, &o_asl, &a_sl_ty, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1, &scratch.sync_sem);
        emit_sync_dma_sem(out, &oi, &o_bsl, &b_sl_ty, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1, &scratch.sync_sem);
        emit_tgmm_slot(out, &oi, next_ssa, 0, &o_row);
        let _ = writeln!(out, "{bi}}}");
        let _ = writeln!(out, "{indent}}}");

        // Store finished dB[e, k_off.., n_off..] once to HBM.
        emit_cast_and_store_out(out, indent, next_ssa, &acc_sh)?;
        let out_3d_ty = format_tpu_memref_shape(&[1, acc_sh[0], acc_sh[1]], ov.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let out_2d_ty = format_tpu_memref_shape(&acc_sh, ov.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let (o1, o2) = if transpose_b { (&n_off, &k_off) } else { (&k_off, &n_off) };
        let osl = next_ssa("rg_osl");
        let osq = next_ssa("rg_osq");
        let _ = writeln!(out, "{indent}{osl} = tpu.memref_slice {o_hbm}[{e_i32}, {o1}, {o2}] : {o_ty} -> {out_3d_ty}");
        let _ = writeln!(out, "{indent}{osq} = tpu.memref_squeeze {osl} : {out_3d_ty} -> {out_2d_ty}");
        emit_sync_dma_sem(out, indent, &scratch.out_vmem.0, &scratch.out_vmem.1, &osq, &out_2d_ty, &scratch.sync_sem);
        return Ok(());
    }

    // GMM: grid = [M_tiles, N_tiles, 1], 2D parallel across BOTH output M and N tiles!
    let k_total = av.shape[1];
    let n_total = o_global_shape[1];
    if !k_total.is_multiple_of(tk) || !n_total.is_multiple_of(tn) {
        return Err(TpuLowerError::Lower(format!(
            "RaggedGroupedGemm GMM requires K={k_total} divisible by tile_k={tk} and N={n_total} divisible by tile_n={tn}"
        )));
    }
    let k_tiles = k_total / tk;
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
    let c_sl_ty = format_tpu_memref_shape(&[tm, tn], ov.dtype, MemorySpace::Gmem, None)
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
        let vl = nssa("rg_vl");
        let vr = nssa("rg_vr");
        let va = nssa("rg_va");
        let vo = nssa("rg_vo");
        let _ = writeln!(out, "{ind}{vl} = vector.load {}[%c0, %c0] : {}, {lhs_vty}", scratch.lhs_slots[slot].0, scratch.lhs_slots[slot].1);
        let _ = writeln!(out, "{ind}{vr} = vector.load {}[%c0, %c0] : {}, {rhs_vty}", scratch.rhs_slots[slot].0, scratch.rhs_slots[slot].1);
        let _ = writeln!(out, "{ind}{va} = vector.load {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
        emit_tpu_matmul_op(out, ind, &vo, &vl, &vr, &va, &lhs_vty, &rhs_vty, &acc_vty, false, transpose_b);
        let _ = writeln!(out, "{ind}vector.store {vo}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
    };

    // Walk experts e = 0..E keeping running start_e in <smem>; accumulate every overlapping expert.
    let (start_smem, start_smem_ty) = (&scratch.start_smem.0, &scratch.start_smem.1);
    let _ = writeln!(out, "{indent}memref.store %c0_i32, {start_smem}[%c0] : {start_smem_ty}");

    let eiv = next_ssa("rg_eiv");
    let _ = writeln!(out, "{indent}scf.for {eiv} = %c0 to {c_e} step %c1 {{");
    let ei = format!("{indent}  ");
    let e_i32 = next_ssa("rg_ei32");
    let start_e = next_ssa("rg_ste");
    let sz_e = next_ssa("rg_sze");
    let end_e = next_ssa("rg_ene");
    let ov_lo = next_ssa("rg_olo");
    let ov_hi = next_ssa("rg_ohi");
    let overlaps = next_ssa("rg_ov");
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
        emit_tile_overlap_rel(out, &bi, next_ssa, &start_e, &end_e, &m_start, &m_end, &c_tm);

    // 2-stage double-buffered K-loop loading aligned A[m_start..m_end, k..] & B[e, k.., n_off..].
    let even_k = (k_tiles / 2) * 2;
    if even_k > 0 {
        let c_ek = next_ssa("rg_ek");
        let c2 = next_ssa("rg_k2");
        let kiv = next_ssa("rg_kiv");
        let _ = writeln!(out, "{bi}{c_ek} = arith.constant {even_k} : index");
        let _ = writeln!(out, "{bi}{c2} = arith.constant 2 : index");
        let _ = writeln!(out, "{bi}scf.for {kiv} = %c0 to {c_ek} step {c2} {{");
        let ki = format!("{bi}  ");
        let k0_i32 = next_ssa("rg_k0");
        let c1_i32 = next_ssa("rg_k1i");
        let k1_i32 = next_ssa("rg_k1");
        let _ = writeln!(out, "{ki}{k0_i32} = arith.index_cast {kiv} : index to i32");
        let _ = writeln!(out, "{ki}{c1_i32} = arith.constant 1 : i32");
        let _ = writeln!(out, "{ki}{k1_i32} = arith.addi {k0_i32}, {c1_i32} : i32");
        let k0_off = emit_aligned_offset(out, &ki, next_ssa, &k0_i32, &c_tk, tk, "rg_ko0");
        let k1_off = emit_aligned_offset(out, &ki, next_ssa, &k1_i32, &c_tk, tk, "rg_ko1");
        let asl0 = next_ssa("rg_a0");
        let bsl0_3 = next_ssa("rg_b30");
        let bsl0 = next_ssa("rg_b0");
        let asl1 = next_ssa("rg_a1");
        let bsl1_3 = next_ssa("rg_b31");
        let bsl1 = next_ssa("rg_b1");
        let _ = writeln!(out, "{ki}{asl0} = tpu.memref_slice {a_hbm}[{m_start}, {k0_off}] : {a_ty} -> {a_sl_ty}");
        let (b0a, b0b) = if transpose_b { (&n_off, &k0_off) } else { (&k0_off, &n_off) };
        let (b1a, b1b) = if transpose_b { (&n_off, &k1_off) } else { (&k1_off, &n_off) };
        let _ = writeln!(out, "{ki}{bsl0_3} = tpu.memref_slice {b_hbm}[{e_i32}, {b0a}, {b0b}] : {b_ty} -> {b_3d_ty}");
        let _ = writeln!(out, "{ki}{bsl0} = tpu.memref_squeeze {bsl0_3} : {b_3d_ty} -> {b_2d_ty}");
        let _ = writeln!(out, "{ki}{asl1} = tpu.memref_slice {a_hbm}[{m_start}, {k1_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{ki}{bsl1_3} = tpu.memref_slice {b_hbm}[{e_i32}, {b1a}, {b1b}] : {b_ty} -> {b_3d_ty}");
        let _ = writeln!(out, "{ki}{bsl1} = tpu.memref_squeeze {bsl1_3} : {b_3d_ty} -> {b_2d_ty}");
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({bsl0} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({bsl1} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({bsl0} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        emit_gmm_mma(out, &ki, next_ssa, 0, &is_partial, &rel_lo, &rel_hi);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({bsl1} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        emit_gmm_mma(out, &ki, next_ssa, 1, &is_partial, &rel_lo, &rel_hi);
        let _ = writeln!(out, "{bi}}}");
    }
    if !k_tiles.is_multiple_of(2) {
        let ko = next_ssa("rg_kod");
        let asl = next_ssa("rg_ao");
        let bsl3 = next_ssa("rg_b3o");
        let bsl = next_ssa("rg_bo");
        let _ = writeln!(out, "{bi}{ko} = arith.constant {} : i32", even_k * tk);
        let _ = writeln!(out, "{bi}{asl} = tpu.memref_slice {a_hbm}[{m_start}, {ko}] : {a_ty} -> {a_sl_ty}");
        let (ba, bb) = if transpose_b { (&n_off, &ko) } else { (&ko, &n_off) };
        let _ = writeln!(out, "{bi}{bsl3} = tpu.memref_slice {b_hbm}[{e_i32}, {ba}, {bb}] : {b_ty} -> {b_3d_ty}");
        let _ = writeln!(out, "{bi}{bsl} = tpu.memref_squeeze {bsl3} : {b_3d_ty} -> {b_2d_ty}");
        emit_sync_dma_sem(out, &bi, &asl, &a_sl_ty, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1, &scratch.sync_sem);
        emit_sync_dma_sem(out, &bi, &bsl, &b_2d_ty, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1, &scratch.sync_sem);
        emit_gmm_mma(out, &bi, next_ssa, 0, &is_partial, &rel_lo, &rel_hi);
    }
    let _ = writeln!(out, "{ei}}}");
    let _ = writeln!(out, "{indent}}}");

    // Apply optional hook epilogue, cast, and write aligned C[m_start..m_end, n_off..] ONCE to HBM.
    emit_cast_and_store_out(out, indent, next_ssa, &[tm, tn])?;
    let csl = next_ssa("rg_csl");
    let _ = writeln!(out, "{indent}{csl} = tpu.memref_slice {o_hbm}[{m_start}, {n_off}] : {o_ty} -> {c_sl_ty}");
    emit_sync_dma_sem(out, indent, &scratch.out_vmem.0, &scratch.out_vmem.1, &csl, &c_sl_ty, &scratch.sync_sem);
    Ok(())
}
