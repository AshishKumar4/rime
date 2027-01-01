//! Mosaic TPU MLIR emitter for dynamic ragged grouped MoE GEMM (`GMM` and `TGMM`) lowered from
//! [`rime_schedule::tile_graph::TileOpAttachment::RaggedGroupedGemm`].
//!
//! Uses TPU `<smem>` staging for `group_sizes [E]` prefix sums, skips zero-token experts, performs
//! exact power-of-two binary-decomposed ragged tail HBM DMA transfers (zero HBM OOB, zero
//! cross-expert clobbering, zero RMW races), overlaps HBM loads with MXU matmuls via 2-stage VMEM
//! double buffering, fuses transposes into `#tpu.dot_dimension_numbers`, and evaluates optional
//! canonical `hook_ir` epilogues directly on VMEM tiles before HBM store.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rime_schedule::hook_ir::Program as HookProgram;
use rime_schedule::ir::{BufferId, MemorySpace, ScalarDType, ScheduleOp, TensorView, TpuCapabilities};
use rime_schedule::tile_graph::{TileOpAttachment, TiledProgram};

use crate::layout::{
    derive_tpu_tile_layout, format_mlir_vector, format_tpu_memref_shape, format_tpu_smem_scalar,
    scalar_dtype_to_mlir, storage_dtype,
};
use crate::mlir::{TpuLowerError, repeated_tokens, scalar_cast_op};
use crate::recurrence_emit::emit_tpu_matmul_op;

const DMA_SEM_TY: &str = "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>";

/// Pre-allocated VMEM/SMEM scratch params for one `TileOpAttachment::RaggedGroupedGemm` op.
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
            },
        );
    }
    Ok((scratches, extra_vmem))
}

fn emit_sync_dma(
    out: &mut String,
    ind: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_ssa: &str,
    src_ty: &str,
    dst_ssa: &str,
    dst_ty: &str,
) {
    let sem = next_ssa("rg_sem");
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

/// Emits exact power-of-two binary-decomposed ragged row DMA (`1 <= rem < max_rows`) between
/// 2D HBM `[M_total, W]` at row `row_off`, col `col_off` (width `live_cols <= tile_cols`) and
/// 2D VMEM `[max_rows, tile_cols]` at `[0, 0]`, without touching any out-of-bounds or adjacent-expert
/// HBM row. Uses `<smem>` scalar `cur_smem` to advance the dynamic offset across `scf.if` steps.
#[allow(clippy::too_many_arguments)]
fn emit_ragged_rows_dma_2d(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    hbm_ssa: &str,
    hbm_ty: &str,
    vmem_ssa: &str,
    vmem_ty: &str,
    cur_smem: &(String, String),
    dtype: ScalarDType,
    max_rows: u64,
    live_cols: u64,
    row_off_i32: &str,
    col_off_i32: &str,
    rem_rows_i32: &str,
    is_store: bool,
) -> Result<(), TpuLowerError> {
    let _ = writeln!(out, "{indent}memref.store %c0_i32, {}[%c0] : {}", cur_smem.0, cur_smem.1);
    let mut chunk = max_rows.next_power_of_two() / 2;
    if chunk == 0 {
        chunk = 1;
    }
    while chunk >= 1 {
        let bit_c = next_ssa("rg_bc");
        let masked = next_ssa("rg_bm");
        let has_bit = next_ssa("rg_hb");
        let _ = writeln!(out, "{indent}{bit_c} = arith.constant {chunk} : i32");
        let _ = writeln!(out, "{indent}{masked} = arith.andi {rem_rows_i32}, {bit_c} : i32");
        let _ = writeln!(out, "{indent}{has_bit} = arith.cmpi ne, {masked}, %c0_i32 : i32");
        let _ = writeln!(out, "{indent}scf.if {has_bit} {{");
        let sub = format!("{indent}  ");
        let rel = next_ssa("rg_rel");
        let h_row = next_ssa("rg_hr");
        let next_rel = next_ssa("rg_nrel");
        let h_sl_ty = format_tpu_memref_shape(&[chunk, live_cols], dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let v_sl_ty = format_tpu_memref_shape(&[chunk, live_cols], dtype, MemorySpace::Vmem, None)
            .map_err(TpuLowerError::Lower)?;
        let h_sl = next_ssa("rg_hsl");
        let v_sl = next_ssa("rg_vsl");
        let _ = writeln!(out, "{sub}{rel} = memref.load {}[%c0] : {}", cur_smem.0, cur_smem.1);
        let _ = writeln!(out, "{sub}{h_row} = arith.addi {row_off_i32}, {rel} : i32");
        let _ = writeln!(out, "{sub}{h_sl} = tpu.memref_slice {hbm_ssa}[{h_row}, {col_off_i32}] : {hbm_ty} -> {h_sl_ty}");
        let _ = writeln!(out, "{sub}{v_sl} = tpu.memref_slice {vmem_ssa}[{rel}, %c0_i32] : {vmem_ty} -> {v_sl_ty}");
        if is_store {
            emit_sync_dma(out, &sub, next_ssa, &v_sl, &v_sl_ty, &h_sl, &h_sl_ty);
        } else {
            emit_sync_dma(out, &sub, next_ssa, &h_sl, &h_sl_ty, &v_sl, &v_sl_ty);
        }
        let _ = writeln!(out, "{sub}{next_rel} = arith.addi {rel}, {bit_c} : i32");
        let _ = writeln!(out, "{sub}memref.store {next_rel}, {}[%c0] : {}", cur_smem.0, cur_smem.1);
        let _ = writeln!(out, "{indent}}}");
        chunk /= 2;
    }
    Ok(())
}

/// Zeroes rows `r >= rem_rows` (and optionally cols `c >= live_cols`) of a 2D VMEM tile `[R, C]`
/// using pure 2D `i32` comparisons (no 1D `i1` reshape).
#[allow(clippy::too_many_arguments)]
fn emit_zero_ragged_tile_2d(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    vmem_ssa: &str,
    vmem_ty: &str,
    dtype: ScalarDType,
    rows: u64,
    cols: u64,
    rem_rows_i32: &str,
    live_cols: u64,
) {
    let vty = format_mlir_vector(&[rows, cols], dtype);
    let i32_r_vty = format!("vector<{rows}xi32>");
    let i32_r1_vty = format!("vector<{rows}x1xi32>");
    let i32_2d_vty = format!("vector<{rows}x{cols}xi32>");
    let i1_2d_vty = format!("vector<{rows}x{cols}xi1>");
    let raw = next_ssa("rg_zraw");
    let st = next_ssa("rg_zst");
    let st32 = next_ssa("rg_z32");
    let r1 = next_ssa("rg_zr1");
    let r2 = next_ssa("rg_zr2");
    let lim2 = next_ssa("rg_zlm");
    let mut ok = next_ssa("rg_zok");
    let _ = writeln!(out, "{indent}{raw} = vector.load {vmem_ssa}[%c0, %c0] : {vmem_ty}, {vty}");
    let _ = writeln!(out, "{indent}{st} = vector.step : vector<{rows}xindex>");
    let _ = writeln!(out, "{indent}{st32} = arith.index_cast {st} : vector<{rows}xindex> to {i32_r_vty}");
    let _ = writeln!(out, "{indent}{r1} = vector.shape_cast {st32} : {i32_r_vty} to {i32_r1_vty}");
    let _ = writeln!(out, "{indent}{r2} = vector.broadcast {r1} : {i32_r1_vty} to {i32_2d_vty}");
    let _ = writeln!(out, "{indent}{lim2} = vector.broadcast {rem_rows_i32} : i32 to {i32_2d_vty}");
    let _ = writeln!(out, "{indent}{ok} = arith.cmpi slt, {r2}, {lim2} : {i32_2d_vty}");
    if live_cols < cols {
        let cst = next_ssa("rg_cst");
        let c32 = next_ssa("rg_c32");
        let c2 = next_ssa("rg_c2");
        let clim = next_ssa("rg_clm");
        let cok = next_ssa("rg_cok");
        let both = next_ssa("rg_bth");
        let _ = writeln!(out, "{indent}{cst} = vector.step : vector<{cols}xindex>");
        let _ = writeln!(out, "{indent}{c32} = arith.index_cast {cst} : vector<{cols}xindex> to vector<{cols}xi32>");
        let _ = writeln!(out, "{indent}{c2} = vector.broadcast {c32} : vector<{cols}xi32> to {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{clim} = arith.constant dense<{live_cols}> : {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{cok} = arith.cmpi slt, {c2}, {clim} : {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{both} = arith.andi {ok}, {cok} : {i1_2d_vty}");
        ok = both;
    }
    let zero = next_ssa("rg_zv");
    let cln = next_ssa("rg_zcl");
    let _ = writeln!(out, "{indent}{zero} = arith.constant dense<0.0> : {vty}");
    let _ = writeln!(out, "{indent}{cln} = arith.select {ok}, {raw}, {zero} : {i1_2d_vty}, {vty}");
    let _ = writeln!(out, "{indent}vector.store {cln}, {vmem_ssa}[%c0, %c0] : {vmem_ty}, {vty}");
}

/// Evaluates an optional simple side-free canonical `HookProgram` (e.g. SiLU, GELU, ReLU², scale,
/// clamp) directly on an F32 accumulator vector before storing to HBM.
fn emit_optional_hook_f32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    acc_ssa: String,
    vty: &str,
    epilogue_hook: Option<&str>,
) -> Result<String, TpuLowerError> {
    let Some(canon) = epilogue_hook else {
        return Ok(acc_ssa);
    };
    let hprog = HookProgram::parse(canon)
        .map_err(|e| TpuLowerError::Lower(format!("invalid RaggedGroupedGemm epilogue hook: {e}")))?;
    if !hprog.sides().is_empty() || hprog.lanes() != 1 || hprog.outputs().len() != 1 {
        return Err(TpuLowerError::Lower(
            "RaggedGroupedGemm inline epilogue hook currently supports 1-lane side-free unary/binary activations".into(),
        ));
    }
    use rime_schedule::hook_ir::{Binary, Node, Unary};
    let mut vals: Vec<String> = Vec::with_capacity(hprog.nodes().len());
    for node in hprog.nodes() {
        let s = match *node {
            Node::Lane(0) => acc_ssa.clone(),
            Node::Const(bits) => {
                let cs = next_ssa("rgh_cs");
                let cv = next_ssa("rgh_cv");
                let _ = writeln!(out, "{indent}{cs} = arith.constant 0x{bits:08X} : f32");
                let _ = writeln!(out, "{indent}{cv} = vector.broadcast {cs} : f32 to {vty}");
                cv
            }
            Node::Unary(u, a) => {
                let va = &vals[a as usize];
                match u {
                    Unary::Neg => {
                        let r = next_ssa("rgh_u");
                        let _ = writeln!(out, "{indent}{r} = arith.negf {va} : {vty}");
                        r
                    }
                    Unary::Abs => {
                        let r = next_ssa("rgh_u");
                        let _ = writeln!(out, "{indent}{r} = math.absf {va} : {vty}");
                        r
                    }
                    Unary::Exp => {
                        let r = next_ssa("rgh_u");
                        let _ = writeln!(out, "{indent}{r} = math.exp {va} : {vty}");
                        r
                    }
                    Unary::Tanh => {
                        let r = next_ssa("rgh_u");
                        let _ = writeln!(out, "{indent}{r} = math.tanh {va} : {vty}");
                        r
                    }
                    Unary::Rsqrt => {
                        let r = next_ssa("rgh_u");
                        let _ = writeln!(out, "{indent}{r} = math.rsqrt {va} : {vty}");
                        r
                    }
                    Unary::Sqrt => {
                        let r = next_ssa("rgh_u");
                        let _ = writeln!(out, "{indent}{r} = math.sqrt {va} : {vty}");
                        r
                    }
                    Unary::Silu | Unary::Sigmoid => {
                        let ng = next_ssa("rgh_ng");
                        let ex = next_ssa("rgh_ex");
                        let o = next_ssa("rgh_1");
                        let dn = next_ssa("rgh_dn");
                        let sg = next_ssa("rgh_sg");
                        let _ = writeln!(out, "{indent}{ng} = arith.negf {va} : {vty}");
                        let _ = writeln!(out, "{indent}{ex} = math.exp {ng} : {vty}");
                        let _ = writeln!(out, "{indent}{o} = arith.constant dense<1.0> : {vty}");
                        let _ = writeln!(out, "{indent}{dn} = arith.addf {o}, {ex} : {vty}");
                        let _ = writeln!(out, "{indent}{sg} = arith.divf {o}, {dn} : {vty}");
                        if matches!(u, Unary::Silu) {
                            let sl = next_ssa("rgh_sl");
                            let _ = writeln!(out, "{indent}{sl} = arith.mulf {va}, {sg} : {vty}");
                            sl
                        } else {
                            sg
                        }
                    }
                    Unary::Relu => {
                        let z = next_ssa("rgh_z");
                        let r = next_ssa("rgh_rl");
                        let _ = writeln!(out, "{indent}{z} = arith.constant dense<0.0> : {vty}");
                        let _ = writeln!(out, "{indent}{r} = arith.maximumf {va}, {z} : {vty}");
                        r
                    }
                    other => {
                        return Err(TpuLowerError::Lower(format!(
                            "RaggedGroupedGemm epilogue hook unary op {other:?} not yet lowered"
                        )));
                    }
                }
            }
            Node::Binary(b, x, y) => {
                let (vx, vy) = (&vals[x as usize], &vals[y as usize]);
                let op = match b {
                    Binary::Add => "arith.addf",
                    Binary::Sub => "arith.subf",
                    Binary::Mul => "arith.mulf",
                    Binary::Div => "arith.divf",
                    Binary::Max => "arith.maximumf",
                    Binary::Min => "arith.minimumf",
                };
                let r = next_ssa("rgh_b");
                let _ = writeln!(out, "{indent}{r} = {op} {vx}, {vy} : {vty}");
                r
            }
            _ => {
                return Err(TpuLowerError::Lower(
                    "RaggedGroupedGemm epilogue hook node requires full Hook op".into(),
                ));
            }
        };
        vals.push(s);
    }
    Ok(vals[hprog.outputs()[0].value as usize].clone())
}

/// Emits complete Mosaic TPU MLIR for one `TileOpAttachment::RaggedGroupedGemm` (`GMM` or `TGMM`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_ragged_grouped_gemm(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    inputs: &[BufferId],
    output: BufferId,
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

    // Stage group_sizes [E] ONCE from HBM -> TPU <smem>.
    emit_sync_dma(out, indent, next_ssa, gs_hbm, gs_ty, &scratch.gs_smem.0, &scratch.gs_smem.1);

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
        val = emit_optional_hook_f32(out, ind, nssa, val, &f32_vty, epilogue_hook)?;
        if ov.dtype != ScalarDType::F32 {
            let cvt = scalar_cast_op(ScalarDType::F32, ov.dtype)?;
            let c = nssa("rg_ocvt");
            let _ = writeln!(out, "{ind}{c} = {cvt} {val} : {f32_vty} to {out_vty}");
            val = c;
        }
        let _ = writeln!(out, "{ind}vector.store {val}, {}[{idxs}] : {}, {out_vty}", scratch.out_vmem.0, scratch.out_vmem.1);
        Ok(())
    };

    if is_tgmm {
        // TGMM: grid = [E, K_tiles, N_tiles], 100% parallel across experts and weight tiles!
        let k_total = av.shape[1];
        let n_total = bv.shape[1];
        if !k_total.is_multiple_of(tk) || !n_total.is_multiple_of(tn) {
            return Err(TpuLowerError::Lower(format!(
                "RaggedGroupedGemm TGMM requires K={k_total} divisible by tile_k={tk} and N={n_total} divisible by tile_n={tn}"
            )));
        }
        let e_i32 = &grid_coords[0];
        let k_tile_i32 = &grid_coords[1];
        let n_tile_i32 = &grid_coords[2];
        let c_tk = next_ssa("rg_tk");
        let c_tn = next_ssa("rg_tn");
        let c_tm = next_ssa("rg_tm");
        let k_off = next_ssa("rg_koff");
        let n_off = next_ssa("rg_noff");
        let e_idx = next_ssa("rg_eidx");
        let _ = writeln!(out, "{indent}{c_tk} = arith.constant {tk} : i32");
        let _ = writeln!(out, "{indent}{c_tn} = arith.constant {tn} : i32");
        let _ = writeln!(out, "{indent}{c_tm} = arith.constant {tm} : i32");
        let _ = writeln!(out, "{indent}{k_off} = arith.muli {k_tile_i32}, {c_tk} : i32");
        let _ = writeln!(out, "{indent}{n_off} = arith.muli {n_tile_i32}, {c_tn} : i32");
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
        let acc_sh = if transpose_b { [tn, tk] } else { [tk, tn] };
        let acc_vty = format_mlir_vector(&acc_sh, ScalarDType::F32);
        let z_acc = next_ssa("rg_za");
        let _ = writeln!(out, "{indent}{start_e} = memref.load {}[%c0] : {}", scratch.cur_smem.0, scratch.cur_smem.1);
        let _ = writeln!(out, "{indent}{sz_e} = memref.load {}[{e_idx}] : {}", scratch.gs_smem.0, scratch.gs_smem.1);
        let _ = writeln!(out, "{indent}{z_acc} = arith.constant dense<0.0> : {acc_vty}");
        let _ = writeln!(out, "{indent}vector.store {z_acc}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);

        let nonempty = next_ssa("rg_ne");
        let _ = writeln!(out, "{indent}{nonempty} = arith.cmpi sgt, {sz_e}, %c0_i32 : i32");
        let _ = writeln!(out, "{indent}scf.if {nonempty} {{");
        let bi = format!("{indent}  ");
        let full_m = next_ssa("rg_fm");
        let full_idx = next_ssa("rg_fmi");
        let full_end_rows = next_ssa("rg_fer");
        let rem_rows = next_ssa("rg_rem");
        let _ = writeln!(out, "{bi}{full_m} = arith.divsi {sz_e}, {c_tm} : i32");
        let _ = writeln!(out, "{bi}{full_idx} = arith.index_cast {full_m} : i32 to index");
        let _ = writeln!(out, "{bi}{full_end_rows} = arith.muli {full_m}, {c_tm} : i32");
        let _ = writeln!(out, "{bi}{rem_rows} = arith.subi {sz_e}, {full_end_rows} : i32");

        // 2-stage double-buffered steady-state full-tile M loop (step 2) + odd full-tile epilogue.
        let c2_idx = next_ssa("rg_c2");
        let pair_cnt = next_ssa("rg_pc");
        let even_end = next_ssa("rg_ee");
        let _ = writeln!(out, "{bi}{c2_idx} = arith.constant 2 : index");
        let _ = writeln!(out, "{bi}{pair_cnt} = arith.divui {full_idx}, {c2_idx} : index");
        let _ = writeln!(out, "{bi}{even_end} = arith.muli {pair_cnt}, {c2_idx} : index");

        let lhs_vty = format_mlir_vector(&[tm, tk], av.dtype);
        let rhs_vty = format_mlir_vector(&[tm, tn], bv.dtype);
        let a_sl_ty = format_tpu_memref_shape(&[tm, tk], av.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;
        let b_sl_ty = format_tpu_memref_shape(&[tm, tn], bv.dtype, MemorySpace::Gmem, None)
            .map_err(TpuLowerError::Lower)?;

        let emit_tgmm_mma = |out: &mut String, ind: &str, nssa: &mut dyn FnMut(&str) -> String, slot: usize| {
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

        let miv = next_ssa("rg_miv");
        let _ = writeln!(out, "{bi}scf.for {miv} = %c0 to {even_end} step {c2_idx} {{");
        let li = format!("{bi}  ");
        let m0_i32 = next_ssa("rg_m0");
        let m0_off = next_ssa("rg_mo0");
        let m0_row = next_ssa("rg_mr0");
        let m1_row = next_ssa("rg_mr1");
        let asl0 = next_ssa("rg_a0");
        let bsl0 = next_ssa("rg_b0");
        let asl1 = next_ssa("rg_a1");
        let bsl1 = next_ssa("rg_b1");
        let _ = writeln!(out, "{li}{m0_i32} = arith.index_cast {miv} : index to i32");
        let _ = writeln!(out, "{li}{m0_off} = arith.muli {m0_i32}, {c_tm} : i32");
        let _ = writeln!(out, "{li}{m0_row} = arith.addi {start_e}, {m0_off} : i32");
        let _ = writeln!(out, "{li}{m1_row} = arith.addi {m0_row}, {c_tm} : i32");
        // Enqueue BOTH slot 0 and slot 1 DMAs in flight simultaneously!
        let _ = writeln!(out, "{li}{asl0} = tpu.memref_slice {a_hbm}[{m0_row}, {k_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{li}{bsl0} = tpu.memref_slice {b_hbm}[{m0_row}, {n_off}] : {b_ty} -> {b_sl_ty}");
        let _ = writeln!(out, "{li}{asl1} = tpu.memref_slice {a_hbm}[{m1_row}, {k_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{li}{bsl1} = tpu.memref_slice {b_hbm}[{m1_row}, {n_off}] : {b_ty} -> {b_sl_ty}");
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({bsl0} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{li}tpu.enqueue_dma source({bsl1} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        // Wait slot 0 -> compute MXU while slot 1 DMA finishes in parallel!
        let _ = writeln!(out, "{li}tpu.wait_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{li}tpu.wait_dma source({bsl0} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        emit_tgmm_mma(out, &li, next_ssa, 0);
        // Wait slot 1 -> compute MXU!
        let _ = writeln!(out, "{li}tpu.wait_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{li}tpu.wait_dma source({bsl1} : {b_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        emit_tgmm_mma(out, &li, next_ssa, 1);
        let _ = writeln!(out, "{bi}}}");

        // Odd full tile remainder
        let has_odd = next_ssa("rg_ho");
        let _ = writeln!(out, "{bi}{has_odd} = arith.cmpi ult, {even_end}, {full_idx} : index");
        let _ = writeln!(out, "{bi}scf.if {has_odd} {{");
        let oi = format!("{bi}  ");
        let o_i32 = next_ssa("rg_oi");
        let o_off = next_ssa("rg_oo");
        let o_row = next_ssa("rg_or");
        let o_asl = next_ssa("rg_oa");
        let o_bsl = next_ssa("rg_ob");
        let _ = writeln!(out, "{oi}{o_i32} = arith.index_cast {even_end} : index to i32");
        let _ = writeln!(out, "{oi}{o_off} = arith.muli {o_i32}, {c_tm} : i32");
        let _ = writeln!(out, "{oi}{o_row} = arith.addi {start_e}, {o_off} : i32");
        let _ = writeln!(out, "{oi}{o_asl} = tpu.memref_slice {a_hbm}[{o_row}, {k_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{oi}{o_bsl} = tpu.memref_slice {b_hbm}[{o_row}, {n_off}] : {b_ty} -> {b_sl_ty}");
        emit_sync_dma(out, &oi, next_ssa, &o_asl, &a_sl_ty, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1);
        emit_sync_dma(out, &oi, next_ssa, &o_bsl, &b_sl_ty, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1);
        emit_tgmm_mma(out, &oi, next_ssa, 0);
        let _ = writeln!(out, "{bi}}}");

        // Ragged tail rows (`0 < rem_rows < tm`): binary-decomposed DMA + zero inactive rows!
        let has_tail = next_ssa("rg_ht");
        let _ = writeln!(out, "{bi}{has_tail} = arith.cmpi sgt, {rem_rows}, %c0_i32 : i32");
        let _ = writeln!(out, "{bi}scf.if {has_tail} {{");
        let ti = format!("{bi}  ");
        let tail_row = next_ssa("rg_tr");
        let _ = writeln!(out, "{ti}{tail_row} = arith.addi {start_e}, {full_end_rows} : i32");
        emit_ragged_rows_dma_2d(
            out, &ti, next_ssa, a_hbm, a_ty, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1,
            &scratch.cur_smem, av.dtype, tm, tk, &tail_row, &k_off, &rem_rows, false,
        )?;
        emit_zero_ragged_tile_2d(out, &ti, next_ssa, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1, av.dtype, tm, tk, &rem_rows, tk);
        emit_ragged_rows_dma_2d(
            out, &ti, next_ssa, b_hbm, b_ty, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1,
            &scratch.cur_smem, bv.dtype, tm, tn, &tail_row, &n_off, &rem_rows, false,
        )?;
        emit_zero_ragged_tile_2d(out, &ti, next_ssa, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1, bv.dtype, tm, tn, &rem_rows, tn);
        emit_tgmm_mma(out, &ti, next_ssa, 0);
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
        emit_sync_dma(out, indent, next_ssa, &scratch.out_vmem.0, &scratch.out_vmem.1, &osq, &out_2d_ty);
        return Ok(());
    }

    // GMM: grid = [N_tiles, 1, 1], parallel across output N tiles!
    let k_total = av.shape[1];
    let n_total = ov.shape[1];
    if !k_total.is_multiple_of(tk) || !n_total.is_multiple_of(tn) {
        return Err(TpuLowerError::Lower(format!(
            "RaggedGroupedGemm GMM requires K={k_total} divisible by tile_k={tk} and N={n_total} divisible by tile_n={tn}"
        )));
    }
    let k_tiles = k_total / tk;
    let n_tile_i32 = &grid_coords[0];
    let c_tk = next_ssa("rg_tk");
    let c_tn = next_ssa("rg_tn");
    let c_tm = next_ssa("rg_tm");
    let c_e = next_ssa("rg_ce");
    let n_off = next_ssa("rg_noff");
    let _ = writeln!(out, "{indent}{c_tk} = arith.constant {tk} : i32");
    let _ = writeln!(out, "{indent}{c_tn} = arith.constant {tn} : i32");
    let _ = writeln!(out, "{indent}{c_tm} = arith.constant {tm} : i32");
    let _ = writeln!(out, "{indent}{c_e} = arith.constant {num_experts} : index");
    let _ = writeln!(out, "{indent}{n_off} = arith.muli {n_tile_i32}, {c_tn} : i32");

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

    let emit_gmm_mma = |out: &mut String, ind: &str, nssa: &mut dyn FnMut(&str) -> String, slot: usize| {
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

    // Walk experts e = 0..E keeping running start_e via scratch <smem> (separate from cur_smem).
    let (start_smem, start_smem_ty) = (&scratch.start_smem.0, &scratch.start_smem.1);
    let _ = writeln!(out, "{indent}memref.store %c0_i32, {start_smem}[%c0] : {start_smem_ty}");

    let eiv = next_ssa("rg_eiv");
    let _ = writeln!(out, "{indent}scf.for {eiv} = %c0 to {c_e} step %c1 {{");
    let ei = format!("{indent}  ");
    let e_i32 = next_ssa("rg_ei32");
    let start_e = next_ssa("rg_ste");
    let sz_e = next_ssa("rg_sze");
    let next_start = next_ssa("rg_nste");
    let nonempty = next_ssa("rg_ne");
    let _ = writeln!(out, "{ei}{e_i32} = arith.index_cast {eiv} : index to i32");
    let _ = writeln!(out, "{ei}{start_e} = memref.load {start_smem}[%c0] : {start_smem_ty}");
    let _ = writeln!(out, "{ei}{sz_e} = memref.load {}[{eiv}] : {}", scratch.gs_smem.0, scratch.gs_smem.1);
    let _ = writeln!(out, "{ei}{next_start} = arith.addi {start_e}, {sz_e} : i32");
    let _ = writeln!(out, "{ei}memref.store {next_start}, {start_smem}[%c0] : {start_smem_ty}");
    let _ = writeln!(out, "{ei}{nonempty} = arith.cmpi sgt, {sz_e}, %c0_i32 : i32");
    let _ = writeln!(out, "{ei}scf.if {nonempty} {{");
    let bi = format!("{ei}  ");
    let full_m = next_ssa("rg_fm");
    let full_idx = next_ssa("rg_fmi");
    let full_end_rows = next_ssa("rg_fer");
    let rem_rows = next_ssa("rg_rem");
    let _ = writeln!(out, "{bi}{full_m} = arith.divsi {sz_e}, {c_tm} : i32");
    let _ = writeln!(out, "{bi}{full_idx} = arith.index_cast {full_m} : i32 to index");
    let _ = writeln!(out, "{bi}{full_end_rows} = arith.muli {full_m}, {c_tm} : i32");
    let _ = writeln!(out, "{bi}{rem_rows} = arith.subi {sz_e}, {full_end_rows} : i32");

    // Full M tiles of expert e: 2-stage double-buffered K-loop!
    let miv = next_ssa("rg_miv");
    let _ = writeln!(out, "{bi}scf.for {miv} = %c0 to {full_idx} step %c1 {{");
    let mi = format!("{bi}  ");
    let mi32 = next_ssa("rg_mi32");
    let moff = next_ssa("rg_moff");
    let mrow = next_ssa("rg_mrow");
    let _ = writeln!(out, "{mi}{mi32} = arith.index_cast {miv} : index to i32");
    let _ = writeln!(out, "{mi}{moff} = arith.muli {mi32}, {c_tm} : i32");
    let _ = writeln!(out, "{mi}{mrow} = arith.addi {start_e}, {moff} : i32");
    let _ = writeln!(out, "{mi}vector.store {z_acc}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);

    let even_k = (k_tiles / 2) * 2;
    if even_k > 0 {
        let c_ek = next_ssa("rg_ek");
        let c2 = next_ssa("rg_k2");
        let kiv = next_ssa("rg_kiv");
        let _ = writeln!(out, "{mi}{c_ek} = arith.constant {even_k} : index");
        let _ = writeln!(out, "{mi}{c2} = arith.constant 2 : index");
        let _ = writeln!(out, "{mi}scf.for {kiv} = %c0 to {c_ek} step {c2} {{");
        let ki = format!("{mi}  ");
        let k0_i32 = next_ssa("rg_k0");
        let k0_off = next_ssa("rg_ko0");
        let k1_off = next_ssa("rg_ko1");
        let asl0 = next_ssa("rg_a0");
        let bsl0_3 = next_ssa("rg_b30");
        let bsl0 = next_ssa("rg_b0");
        let asl1 = next_ssa("rg_a1");
        let bsl1_3 = next_ssa("rg_b31");
        let bsl1 = next_ssa("rg_b1");
        let _ = writeln!(out, "{ki}{k0_i32} = arith.index_cast {kiv} : index to i32");
        let _ = writeln!(out, "{ki}{k0_off} = arith.muli {k0_i32}, {c_tk} : i32");
        let _ = writeln!(out, "{ki}{k1_off} = arith.addi {k0_off}, {c_tk} : i32");
        let _ = writeln!(out, "{ki}{asl0} = tpu.memref_slice {a_hbm}[{mrow}, {k0_off}] : {a_ty} -> {a_sl_ty}");
        let (b0a, b0b) = if transpose_b { (&n_off, &k0_off) } else { (&k0_off, &n_off) };
        let (b1a, b1b) = if transpose_b { (&n_off, &k1_off) } else { (&k1_off, &n_off) };
        let _ = writeln!(out, "{ki}{bsl0_3} = tpu.memref_slice {b_hbm}[{e_i32}, {b0a}, {b0b}] : {b_ty} -> {b_3d_ty}");
        let _ = writeln!(out, "{ki}{bsl0} = tpu.memref_squeeze {bsl0_3} : {b_3d_ty} -> {b_2d_ty}");
        let _ = writeln!(out, "{ki}{asl1} = tpu.memref_slice {a_hbm}[{mrow}, {k1_off}] : {a_ty} -> {a_sl_ty}");
        let _ = writeln!(out, "{ki}{bsl1_3} = tpu.memref_slice {b_hbm}[{e_i32}, {b1a}, {b1b}] : {b_ty} -> {b_3d_ty}");
        let _ = writeln!(out, "{ki}{bsl1} = tpu.memref_squeeze {bsl1_3} : {b_3d_ty} -> {b_2d_ty}");
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({bsl0} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{ki}tpu.enqueue_dma source({bsl1} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({asl0} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[0].0, scratch.lhs_slots[0].1, scratch.dmas_lhs[0]);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({bsl0} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[0].0, scratch.rhs_slots[0].1, scratch.dmas_rhs[0]);
        emit_gmm_mma(out, &ki, next_ssa, 0);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({asl1} : {a_sl_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.lhs_slots[1].0, scratch.lhs_slots[1].1, scratch.dmas_lhs[1]);
        let _ = writeln!(out, "{ki}tpu.wait_dma source({bsl1} : {b_2d_ty}) target({} : {}) target_semaphore({} : {DMA_SEM_TY}) <{{priority = 0 : i32, strict_ordering = false, wait_target = true}}>", scratch.rhs_slots[1].0, scratch.rhs_slots[1].1, scratch.dmas_rhs[1]);
        emit_gmm_mma(out, &ki, next_ssa, 1);
        let _ = writeln!(out, "{mi}}}");
    }
    if !k_tiles.is_multiple_of(2) {
        let ko = next_ssa("rg_kod");
        let asl = next_ssa("rg_ao");
        let bsl3 = next_ssa("rg_b3o");
        let bsl = next_ssa("rg_bo");
        let _ = writeln!(out, "{mi}{ko} = arith.constant {} : i32", even_k * tk);
        let _ = writeln!(out, "{mi}{asl} = tpu.memref_slice {a_hbm}[{mrow}, {ko}] : {a_ty} -> {a_sl_ty}");
        let (ba, bb) = if transpose_b { (&n_off, &ko) } else { (&ko, &n_off) };
        let _ = writeln!(out, "{mi}{bsl3} = tpu.memref_slice {b_hbm}[{e_i32}, {ba}, {bb}] : {b_ty} -> {b_3d_ty}");
        let _ = writeln!(out, "{mi}{bsl} = tpu.memref_squeeze {bsl3} : {b_3d_ty} -> {b_2d_ty}");
        emit_sync_dma(out, &mi, next_ssa, &asl, &a_sl_ty, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1);
        emit_sync_dma(out, &mi, next_ssa, &bsl, &b_2d_ty, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1);
        emit_gmm_mma(out, &mi, next_ssa, 0);
    }
    emit_cast_and_store_out(out, &mi, next_ssa, &[tm, tn])?;
    let csl = next_ssa("rg_csl");
    let _ = writeln!(out, "{mi}{csl} = tpu.memref_slice {o_hbm}[{mrow}, {n_off}] : {o_ty} -> {c_sl_ty}");
    emit_sync_dma(out, &mi, next_ssa, &scratch.out_vmem.0, &scratch.out_vmem.1, &csl, &c_sl_ty);
    let _ = writeln!(out, "{bi}}}");

    // Ragged tail rows of expert e (`0 < rem_rows < tm`): binary-decomposed exact load & store!
    let has_tail = next_ssa("rg_ht");
    let _ = writeln!(out, "{bi}{has_tail} = arith.cmpi sgt, {rem_rows}, %c0_i32 : i32");
    let _ = writeln!(out, "{bi}scf.if {has_tail} {{");
    let ti = format!("{bi}  ");
    let tail_row = next_ssa("rg_tr");
    let c_kt = next_ssa("rg_ckt");
    let kiv = next_ssa("rg_tkiv");
    let _ = writeln!(out, "{ti}{tail_row} = arith.addi {start_e}, {full_end_rows} : i32");
    let _ = writeln!(out, "{ti}vector.store {z_acc}, {}[%c0, %c0] : {}, {acc_vty}", scratch.acc_vmem.0, scratch.acc_vmem.1);
    let _ = writeln!(out, "{ti}{c_kt} = arith.constant {k_tiles} : index");
    let _ = writeln!(out, "{ti}scf.for {kiv} = %c0 to {c_kt} step %c1 {{");
    let tki = format!("{ti}  ");
    let ki32 = next_ssa("rg_tki");
    let koff = next_ssa("rg_tko");
    let bsl3 = next_ssa("rg_tb3");
    let bsl = next_ssa("rg_tb");
    let _ = writeln!(out, "{tki}{ki32} = arith.index_cast {kiv} : index to i32");
    let _ = writeln!(out, "{tki}{koff} = arith.muli {ki32}, {c_tk} : i32");
    emit_ragged_rows_dma_2d(
        out, &tki, next_ssa, a_hbm, a_ty, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1,
        &scratch.cur_smem, av.dtype, tm, tk, &tail_row, &koff, &rem_rows, false,
    )?;
    emit_zero_ragged_tile_2d(out, &tki, next_ssa, &scratch.lhs_slots[0].0, &scratch.lhs_slots[0].1, av.dtype, tm, tk, &rem_rows, tk);
    let (ba, bb) = if transpose_b { (&n_off, &koff) } else { (&koff, &n_off) };
    let _ = writeln!(out, "{tki}{bsl3} = tpu.memref_slice {b_hbm}[{e_i32}, {ba}, {bb}] : {b_ty} -> {b_3d_ty}");
    let _ = writeln!(out, "{tki}{bsl} = tpu.memref_squeeze {bsl3} : {b_3d_ty} -> {b_2d_ty}");
    emit_sync_dma(out, &tki, next_ssa, &bsl, &b_2d_ty, &scratch.rhs_slots[0].0, &scratch.rhs_slots[0].1);
    emit_gmm_mma(out, &tki, next_ssa, 0);
    let _ = writeln!(out, "{ti}}}");
    emit_cast_and_store_out(out, &ti, next_ssa, &[tm, tn])?;
    emit_ragged_rows_dma_2d(
        out, &ti, next_ssa, o_hbm, o_ty, &scratch.out_vmem.0, &scratch.out_vmem.1,
        &scratch.cur_smem, ov.dtype, tm, tn, &tail_row, &n_off, &rem_rows, true,
    )?;
    let _ = writeln!(out, "{bi}}}");
    let _ = writeln!(out, "{ei}}}");
    let _ = writeln!(out, "{indent}}}");
    let _ = scalar_dtype_to_mlir(storage_dtype(ov.dtype));
    Ok(())
}
