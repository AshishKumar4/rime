//! Mosaic TPU MLIR emitters for chunked GDN (`PerHead`), KDA (`PerKeyDim`), and SSD recurrences
//! (`ChunkCumsum`, `UnitLowerTriSolve`, `ChunkDecay` 1D/2D + `starts`, `PerKeyIntraScores`,
//! `PerKeyIntraGrad`, `RowDotSum`, `TerminalGradAccum`, `GatedRmsNorm`, `QkNormRope`), plus
//! hardware-native `#tpu.dot_dimension_numbers` transpose-fused `tpu.matmul` emission.
//!
//! All predicates are produced directly in 2D `[R, C]` vector layouts (avoiding 1D `i1` reshapes
//! and `(R, 1)` `i1` selects for OpenXLA Mosaic `tpu-apply-vector-layout`).

use std::fmt::Write as _;

use rime_schedule::ir::{ScalarDType, TensorView};
use rime_schedule::tile_graph::{ChunkDecayMode, GateActivation};

use crate::layout::format_mlir_vector;
use crate::mlir::{
    TpuLowerError, emit_tpu_load_f32_vec, emit_tpu_load_i32_vec, emit_tpu_store_f32_vec,
};

/// Emits a hardware-native `tpu.matmul` fusing optional `(transpose_lhs, transpose_rhs)` directly
/// into `#tpu.dot_dimension_numbers` (zero VPU `vector.transpose` overhead).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_matmul_op(
    out: &mut String,
    indent: &str,
    dst: &str,
    lhs: &str,
    rhs: &str,
    acc: &str,
    lhs_vty: &str,
    rhs_vty: &str,
    acc_vty: &str,
    transpose_lhs: bool,
    transpose_rhs: bool,
) {
    let dnums = match (transpose_lhs, transpose_rhs) {
        (false, false) => "[1], [0], [0], [1], [0, 0, 1, 1], [], []",
        (false, true) => "[1], [1], [0], [0], [0, 0, 1, 0], [], []",
        (true, false) => "[0], [0], [1], [1], [0, 1, 1, 1], [], []",
        (true, true) => "[0], [1], [1], [0], [0, 1, 1, 0], [], []",
    };
    let _ = writeln!(
        out,
        "{indent}{dst} = tpu.matmul {lhs}, {rhs}, {acc} <{{dimension_numbers = #tpu.dot_dimension_numbers<{dnums}>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false}}> : {lhs_vty}, {rhs_vty}, {acc_vty} -> {acc_vty}"
    );
}

/// Emits 2D `(row_idx, col_idx)` as `vector<m x n x i32>` without any 1D `i1` broadcast.
fn emit_2d_coords_i32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    m: u64,
    n: u64,
) -> (String, String) {
    let r_idx_vty = format!("vector<{m}xindex>");
    let c_idx_vty = format!("vector<{n}xindex>");
    let r_i32_vty = format!("vector<{m}xi32>");
    let r1_i32_vty = format!("vector<{m}x1xi32>");
    let c_i32_vty = format!("vector<{n}xi32>");
    let mn_i32_vty = format!("vector<{m}x{n}xi32>");
    let rs = next_ssa("rc_rs");
    let r32 = next_ssa("rc_r32");
    let r1 = next_ssa("rc_r1");
    let r2 = next_ssa("rc_r2");
    let _ = writeln!(out, "{indent}{rs} = vector.step : {r_idx_vty}");
    let _ = writeln!(out, "{indent}{r32} = arith.index_cast {rs} : {r_idx_vty} to {r_i32_vty}");
    let _ = writeln!(out, "{indent}{r1} = vector.shape_cast {r32} : {r_i32_vty} to {r1_i32_vty}");
    let _ = writeln!(out, "{indent}{r2} = vector.broadcast {r1} : {r1_i32_vty} to {mn_i32_vty}");
    let c2 = if m == n {
        let c = next_ssa("rc_c2");
        let _ = writeln!(out, "{indent}{c} = vector.broadcast {r32} : {c_i32_vty} to {mn_i32_vty}");
        c
    } else {
        let cs = next_ssa("rc_cs");
        let c32 = next_ssa("rc_c32");
        let c = next_ssa("rc_c2");
        let _ = writeln!(out, "{indent}{cs} = vector.step : {c_idx_vty}");
        let _ = writeln!(out, "{indent}{c32} = arith.index_cast {cs} : {c_idx_vty} to {c_i32_vty}");
        let _ = writeln!(out, "{indent}{c} = vector.broadcast {c32} : {c_i32_vty} to {mn_i32_vty}");
        c
    };
    (r2, c2)
}

/// Computes chunk-local `doc_id` (`vector<c x f32>`) from `starts [c]` (`I32`, nonzero = reset):
/// `doc_id[i] = sum_{j <= i} (starts[j] != 0 ? 1.0 : 0.0)`.
fn emit_chunk_doc_ids_f32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    starts_v: &TensorView,
    starts_loc: &(String, String),
    c: u64,
) -> String {
    let i32_c_vty = format!("vector<{c}xi32>");
    let cc_i32_vty = format!("vector<{c}x{c}xi32>");
    let cc_i1_vty = format!("vector<{c}x{c}xi1>");
    let cc_f32_vty = format!("vector<{c}x{c}xf32>");
    let c_f32_vty = format!("vector<{c}xf32>");

    let st = emit_tpu_load_i32_vec(out, indent, next_ssa, starts_v, starts_loc, c, "doc_st");
    let st_2d = next_ssa("doc_s2d");
    let z_i32_2d = next_ssa("doc_zi");
    let is_rst = next_ssa("doc_rst");
    let (r2, c2) = emit_2d_coords_i32(out, indent, next_ssa, c, c);
    let tril = next_ssa("doc_tr");
    let both = next_ssa("doc_bth");
    let one_2d = next_ssa("doc_1");
    let zero_2d = next_ssa("doc_0");
    let flg_2d = next_ssa("doc_f2");
    let z_c = next_ssa("doc_zc");
    let doc_id = next_ssa("doc_id");
    let _ = writeln!(out, "{indent}{st_2d} = vector.broadcast {st} : {i32_c_vty} to {cc_i32_vty}");
    let _ = writeln!(out, "{indent}{z_i32_2d} = arith.constant dense<0> : {cc_i32_vty}");
    let _ = writeln!(out, "{indent}{is_rst} = arith.cmpi ne, {st_2d}, {z_i32_2d} : {cc_i32_vty}");
    let _ = writeln!(out, "{indent}{tril} = arith.cmpi sle, {c2}, {r2} : {cc_i32_vty}");
    let _ = writeln!(out, "{indent}{both} = arith.andi {tril}, {is_rst} : {cc_i1_vty}");
    let _ = writeln!(out, "{indent}{one_2d} = arith.constant dense<1.0> : {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{zero_2d} = arith.constant dense<0.0> : {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{flg_2d} = arith.select {both}, {one_2d}, {zero_2d} : {cc_i1_vty}, {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{z_c} = arith.constant dense<0.0> : {c_f32_vty}");
    let _ = writeln!(out, "{indent}{doc_id} = vector.multi_reduction <add>, {flg_2d}, {z_c} [1] : {cc_f32_vty} to {c_f32_vty}");
    doc_id
}

/// Broadcasts 1D `vector<m x f32>` across columns to `vector<m x n x f32>`.
fn broadcast_row_to_2d_f32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    v: &str,
    m: u64,
    n: u64,
    tag: &str,
) -> String {
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let mn_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let v1 = next_ssa(&format!("{tag}_1"));
    let v2 = next_ssa(&format!("{tag}_2"));
    let _ = writeln!(out, "{indent}{v1} = vector.shape_cast {v} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{v2} = vector.broadcast {v1} : {m1_vty} to {mn_vty}");
    v2
}

/// Emits 2D `same_doc [c, c]` (`vector<c x c x i1>`) from `doc_id [c]` (`f32`).
fn emit_same_doc_2d(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    doc_id: &str,
    c: u64,
) -> String {
    let c_vty = format_mlir_vector(&[c], ScalarDType::F32);
    let cc_vty = format_mlir_vector(&[c, c], ScalarDType::F32);
    let di = broadcast_row_to_2d_f32(out, indent, next_ssa, doc_id, c, c, "sdi");
    let dj = next_ssa("sdj");
    let eq = next_ssa("sdeq");
    let _ = writeln!(out, "{indent}{dj} = vector.broadcast {doc_id} : {c_vty} to {cc_vty}");
    let _ = writeln!(out, "{indent}{eq} = arith.cmpf oeq, {di}, {dj} : {cc_vty}");
    eq
}

/// Emits `ReduceKind::ChunkCumsum`: inclusive prefix sum (`reverse = false`) or reverse suffix
/// sum (`reverse = true`) on 1D `[C]` or 2D `[C, D]`, with optional `starts` document reset and
/// optional `base2` (`log2(e)`) scaling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_chunk_cumsum(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    starts_arg: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    base2: bool,
    reverse: bool,
) -> Result<(), TpuLowerError> {
    let c = src_v.shape[0];
    let cc_i32_vty = format!("vector<{c}x{c}xi32>");
    let cc_i1_vty = format!("vector<{c}x{c}xi1>");
    let cc_f32_vty = format_mlir_vector(&[c, c], ScalarDType::F32);

    let mut x = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "cs_in")?;
    if base2 {
        let l2e_bits = std::f32::consts::LOG2_E.to_bits();
        let xvty = format_mlir_vector(&src_v.shape, ScalarDType::F32);
        let ls = next_ssa("cs_l2s");
        let lv = next_ssa("cs_l2v");
        let sx = next_ssa("cs_sc");
        let _ = writeln!(out, "{indent}{ls} = arith.constant 0x{l2e_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{lv} = vector.broadcast {ls} : f32 to {xvty}");
        let _ = writeln!(out, "{indent}{sx} = arith.mulf {x}, {lv} : {xvty}");
        x = sx;
    }

    let (r2, c2) = emit_2d_coords_i32(out, indent, next_ssa, c, c);
    let cmp = if reverse { "sge" } else { "sle" };
    let mut mask = next_ssa("cs_tri");
    let _ = writeln!(out, "{indent}{mask} = arith.cmpi {cmp}, {c2}, {r2} : {cc_i32_vty}");
    if let Some((stv, stloc)) = starts_arg {
        let doc_id = emit_chunk_doc_ids_f32(out, indent, next_ssa, stv, stloc, c);
        let sdoc = emit_same_doc_2d(out, indent, next_ssa, &doc_id, c);
        let m2 = next_ssa("cs_dm");
        let _ = writeln!(out, "{indent}{m2} = arith.andi {mask}, {sdoc} : {cc_i1_vty}");
        mask = m2;
    }
    let one_cc = next_ssa("cs_1");
    let zero_cc = next_ssa("cs_0");
    let tri_f = next_ssa("cs_tf");
    let _ = writeln!(out, "{indent}{one_cc} = arith.constant dense<1.0> : {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{zero_cc} = arith.constant dense<0.0> : {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{tri_f} = arith.select {mask}, {one_cc}, {zero_cc} : {cc_i1_vty}, {cc_f32_vty}");

    let res = if src_v.shape.len() == 1 {
        let c_f32_vty = format_mlir_vector(&[c], ScalarDType::F32);
        let x2d = next_ssa("cs_x2");
        let prod = next_ssa("cs_pr");
        let z_c = next_ssa("cs_zc");
        let sum = next_ssa("cs_sum");
        let _ = writeln!(out, "{indent}{x2d} = vector.broadcast {x} : {c_f32_vty} to {cc_f32_vty}");
        let _ = writeln!(out, "{indent}{prod} = arith.mulf {tri_f}, {x2d} : {cc_f32_vty}");
        let _ = writeln!(out, "{indent}{z_c} = arith.constant dense<0.0> : {c_f32_vty}");
        let _ = writeln!(out, "{indent}{sum} = vector.multi_reduction <add>, {prod}, {z_c} [1] : {cc_f32_vty} to {c_f32_vty}");
        sum
    } else {
        let d = src_v.shape[1];
        let cd_f32_vty = format_mlir_vector(&[c, d], ScalarDType::F32);
        let z_cd = next_ssa("cs_zcd");
        let mm = next_ssa("cs_mm");
        let _ = writeln!(out, "{indent}{z_cd} = arith.constant dense<0.0> : {cd_f32_vty}");
        emit_tpu_matmul_op(out, indent, &mm, &tri_f, &x, &z_cd, &cc_f32_vty, &cd_f32_vty, &cd_f32_vty, false, false);
        mm
    };
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, res, "cs_cvt")
}

/// Emits `ReduceKind::UnitLowerTriSolve`: exact `(I + strict_tril(A))^{-1}` on square power-of-two
/// `[C, C]` via unconditionally well-conditioned recursive block-Schur MXU doubling:
/// `T^{(2)} = I - L^{(1)}`, then for `s = 2, 4, ..., C/2`: `T^{(2s)} = T^{(s)} - (T^{(s)} @ L^{(s)}) @ T^{(s)}`.
pub(crate) fn emit_tpu_unit_lower_tri_solve(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    src_loc: &(String, String),
    dst_loc: &(String, String),
) -> Result<(), TpuLowerError> {
    let c = src_v.shape[0];
    let cc_i32_vty = format!("vector<{c}x{c}xi32>");
    let cc_i1_vty = format!("vector<{c}x{c}xi1>");
    let cc_f32_vty = format_mlir_vector(&[c, c], ScalarDType::F32);

    let a_raw = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "ts_a")?;
    let (r2, c2) = emit_2d_coords_i32(out, indent, next_ssa, c, c);
    let zero_cc = next_ssa("ts_z");
    let one_cc = next_ssa("ts_1");
    let strict = next_ssa("ts_sl");
    let a = next_ssa("ts_astr");
    let eq = next_ssa("ts_eq");
    let eye = next_ssa("ts_eye");
    let _ = writeln!(out, "{indent}{zero_cc} = arith.constant dense<0.0> : {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{one_cc} = arith.constant dense<1.0> : {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{strict} = arith.cmpi slt, {c2}, {r2} : {cc_i32_vty}");
    let _ = writeln!(out, "{indent}{a} = arith.select {strict}, {a_raw}, {zero_cc} : {cc_i1_vty}, {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{eq} = arith.cmpi eq, {r2}, {c2} : {cc_i32_vty}");
    let _ = writeln!(out, "{indent}{eye} = arith.select {eq}, {one_cc}, {zero_cc} : {cc_i1_vty}, {cc_f32_vty}");

    let emit_block_mask = |out: &mut String, next_ssa: &mut dyn FnMut(&str) -> String, shift: u32| -> String {
        let sh_p1 = shift + 1;
        let c_p1 = next_ssa("ts_sp1");
        let rb = next_ssa("ts_rb");
        let cb = next_ssa("ts_cb");
        let same_blk = next_ssa("ts_sb");
        let c_sh = next_ssa("ts_sh");
        let c_1i = next_ssa("ts_1i");
        let c_0i = next_ssa("ts_0i");
        let rh = next_ssa("ts_rh");
        let ch = next_ssa("ts_ch");
        let rbit = next_ssa("ts_rbt");
        let cbit = next_ssa("ts_cbt");
        let r_odd = next_ssa("ts_ro");
        let c_evn = next_ssa("ts_ce");
        let rc = next_ssa("ts_rc");
        let msk = next_ssa("ts_mk");
        let _ = writeln!(out, "{indent}{c_p1} = arith.constant dense<{sh_p1}> : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{rb} = arith.shrui {r2}, {c_p1} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{cb} = arith.shrui {c2}, {c_p1} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{same_blk} = arith.cmpi eq, {rb}, {cb} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{c_sh} = arith.constant dense<{shift}> : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{c_1i} = arith.constant dense<1> : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{c_0i} = arith.constant dense<0> : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{rh} = arith.shrui {r2}, {c_sh} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{ch} = arith.shrui {c2}, {c_sh} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{rbit} = arith.andi {rh}, {c_1i} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{cbit} = arith.andi {ch}, {c_1i} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{r_odd} = arith.cmpi eq, {rbit}, {c_1i} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{c_evn} = arith.cmpi eq, {cbit}, {c_0i} : {cc_i32_vty}");
        let _ = writeln!(out, "{indent}{rc} = arith.andi {r_odd}, {c_evn} : {cc_i1_vty}");
        let _ = writeln!(out, "{indent}{msk} = arith.andi {same_blk}, {rc} : {cc_i1_vty}");
        msk
    };

    // Base step s = 1 -> 2: T^(2) = I - L^(1) (0 matmuls).
    let m0 = emit_block_mask(out, next_ssa, 0);
    let l0 = next_ssa("ts_l0");
    let mut t_cur = next_ssa("ts_t2");
    let _ = writeln!(out, "{indent}{l0} = arith.select {m0}, {a}, {zero_cc} : {cc_i1_vty}, {cc_f32_vty}");
    let _ = writeln!(out, "{indent}{t_cur} = arith.subf {eye}, {l0} : {cc_f32_vty}");

    // Recursive Schur doubling s = 2, 4, ..., C/2: T^(2s) = T^(s) - (T^(s) @ L^(s)) @ T^(s).
    let mut shift = 1u32;
    while (1u64 << shift) < c {
        let ms = emit_block_mask(out, next_ssa, shift);
        let ls = next_ssa("ts_ls");
        let p = next_ssa("ts_p");
        let u = next_ssa("ts_u");
        let t_next = next_ssa("ts_tn");
        let _ = writeln!(out, "{indent}{ls} = arith.select {ms}, {a}, {zero_cc} : {cc_i1_vty}, {cc_f32_vty}");
        emit_tpu_matmul_op(out, indent, &p, &t_cur, &ls, &zero_cc, &cc_f32_vty, &cc_f32_vty, &cc_f32_vty, false, false);
        emit_tpu_matmul_op(out, indent, &u, &p, &t_cur, &zero_cc, &cc_f32_vty, &cc_f32_vty, &cc_f32_vty, false, false);
        let _ = writeln!(out, "{indent}{t_next} = arith.subf {t_cur}, {u} : {cc_f32_vty}");
        t_cur = t_next;
        shift += 1;
    }

    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, t_cur, "ts_cvt")
}

/// Emits `ReduceKind::ChunkDecay` supporting BOTH 1D `[C]` (`PerHead`) and 2D `[C, D]` (`PerKeyDim`),
/// all 6 [`ChunkDecayMode`] variants, `base2`, and optional packed-document `starts_view`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_chunk_decay(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    g_v: Option<(&TensorView, &(String, String))>,
    starts_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    scale_bits: u32,
    mode: ChunkDecayMode,
    base2: bool,
) -> Result<(), TpuLowerError> {
    let exp_op = if base2 { "math.exp2" } else { "math.exp" };
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let i1_mn_vty = format!("vector<{m}x{n}xi1>");

    let s_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "cd_s")?;
    let scaled = if scale_bits == 1.0f32.to_bits() {
        s_f32
    } else {
        let sc_s = next_ssa("cd_scs");
        let sc_v = next_ssa("cd_scv");
        let sc = next_ssa("cd_scaled");
        let _ = writeln!(out, "{indent}{sc_s} = arith.constant 0x{scale_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{sc_v} = vector.broadcast {sc_s} : f32 to {s_vty}");
        let _ = writeln!(out, "{indent}{sc} = arith.mulf {s_f32}, {sc_v} : {s_vty}");
        sc
    };
    let z2d = next_ssa("cd_z2d");
    let _ = writeln!(out, "{indent}{z2d} = arith.constant dense<0.0> : {s_vty}");

    let doc_id_opt = starts_v.map(|(stv, stloc)| {
        emit_chunk_doc_ids_f32(out, indent, next_ssa, stv, stloc, stv.shape[0])
    });

    let res = match mode {
        ChunkDecayMode::CausalIntra | ChunkDecayMode::StrictCausalIntra => {
            let cc_i32_vty = format!("vector<{m}x{m}xi32>");
            let (r2, c2) = emit_2d_coords_i32(out, indent, next_ssa, m, m);
            let cmp = if mode == ChunkDecayMode::StrictCausalIntra { "slt" } else { "sle" };
            let mut cmask = next_ssa("cd_cmsk");
            let _ = writeln!(out, "{indent}{cmask} = arith.cmpi {cmp}, {c2}, {r2} : {cc_i32_vty}");
            if let Some(ref doc_id) = doc_id_opt {
                let sdoc = emit_same_doc_2d(out, indent, next_ssa, doc_id, m);
                let both = next_ssa("cd_sdoc");
                let _ = writeln!(out, "{indent}{both} = arith.andi {cmask}, {sdoc} : {i1_mn_vty}");
                cmask = both;
            }
            if let Some((gv, gloc)) = g_v {
                let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let gi2 = broadcast_row_to_2d_f32(out, indent, next_ssa, &g_f32, m, m, "cd_gi");
                let gj2 = next_ssa("cd_gj2");
                let diff = next_ssa("cd_diff");
                let sdiff = next_ssa("cd_sdiff");
                let dec = next_ssa("cd_dec");
                let prod = next_ssa("cd_prod");
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{gj2} = vector.broadcast {g_f32} : {m_vty} to {s_vty}");
                let _ = writeln!(out, "{indent}{diff} = arith.subf {gi2}, {gj2} : {s_vty}");
                let _ = writeln!(out, "{indent}{sdiff} = arith.select {cmask}, {diff}, {z2d} : {i1_mn_vty}, {s_vty}");
                let _ = writeln!(out, "{indent}{dec} = {exp_op} {sdiff} : {s_vty}");
                let _ = writeln!(out, "{indent}{prod} = arith.mulf {scaled}, {dec} : {s_vty}");
                let _ = writeln!(out, "{indent}{out_v} = arith.select {cmask}, {prod}, {z2d} : {i1_mn_vty}, {s_vty}");
                out_v
            } else {
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{out_v} = arith.select {cmask}, {scaled}, {z2d} : {i1_mn_vty}, {s_vty}");
                out_v
            }
        }
        ChunkDecayMode::RowScale => {
            if let Some((gv, gloc)) = g_v {
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_b")?;
                let g2 = broadcast_row_to_2d_f32(out, indent, next_ssa, &g_f32, m, n, "cd_b2");
                let out_v = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{out_v} = arith.mulf {scaled}, {g2} : {s_vty}");
                out_v
            } else {
                scaled
            }
        }
        ChunkDecayMode::RowForward => {
            let mut cur = if let Some((gv, gloc)) = g_v {
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let eg2 = if gv.shape.len() == 1 {
                    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
                    let eg = next_ssa("cd_eg");
                    let _ = writeln!(out, "{indent}{eg} = {exp_op} {g_f32} : {m_vty}");
                    broadcast_row_to_2d_f32(out, indent, next_ssa, &eg, m, n, "cd_eg")
                } else {
                    let eg = next_ssa("cd_eg");
                    let _ = writeln!(out, "{indent}{eg} = {exp_op} {g_f32} : {s_vty}");
                    eg
                };
                let prod = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{prod} = arith.mulf {scaled}, {eg2} : {s_vty}");
                prod
            } else {
                scaled
            };
            if let Some(ref doc_id) = doc_id_opt {
                let d2 = broadcast_row_to_2d_f32(out, indent, next_ssa, doc_id, m, n, "cd_rf");
                let from_entry = next_ssa("cd_fe");
                let gated = next_ssa("cd_rfg");
                let _ = writeln!(out, "{indent}{from_entry} = arith.cmpf oeq, {d2}, {z2d} : {s_vty}");
                let _ = writeln!(out, "{indent}{gated} = arith.select {from_entry}, {cur}, {z2d} : {i1_mn_vty}, {s_vty}");
                cur = gated;
            }
            cur
        }
        ChunkDecayMode::RowToTerminal => {
            let mut cur = if let Some((gv, gloc)) = g_v {
                let c_last = gv.shape[0] - 1;
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let eg2 = if gv.shape.len() == 1 {
                    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
                    let glast_s = next_ssa("cd_gls");
                    let glast_v = next_ssa("cd_glv");
                    let diff = next_ssa("cd_diff");
                    let eg = next_ssa("cd_eg");
                    let _ = writeln!(out, "{indent}{glast_s} = vector.extract {g_f32}[{c_last}] : f32 from {m_vty}");
                    let _ = writeln!(out, "{indent}{glast_v} = vector.broadcast {glast_s} : f32 to {m_vty}");
                    let _ = writeln!(out, "{indent}{diff} = arith.subf {glast_v}, {g_f32} : {m_vty}");
                    let _ = writeln!(out, "{indent}{eg} = {exp_op} {diff} : {m_vty}");
                    broadcast_row_to_2d_f32(out, indent, next_ssa, &eg, m, n, "cd_eg")
                } else {
                    let row1_vty = format_mlir_vector(&[1, n], ScalarDType::F32);
                    let glast_1 = next_ssa("cd_gl1");
                    let glast_2 = next_ssa("cd_gl2");
                    let diff = next_ssa("cd_diff");
                    let eg = next_ssa("cd_eg");
                    let _ = writeln!(
                        out,
                        "{indent}{glast_1} = vector.extract_strided_slice {g_f32} {{offsets = [{c_last}, 0], sizes = [1, {n}], strides = [1, 1]}} : {s_vty} to {row1_vty}"
                    );
                    let _ = writeln!(out, "{indent}{glast_2} = vector.broadcast {glast_1} : {row1_vty} to {s_vty}");
                    let _ = writeln!(out, "{indent}{diff} = arith.subf {glast_2}, {g_f32} : {s_vty}");
                    let _ = writeln!(out, "{indent}{eg} = {exp_op} {diff} : {s_vty}");
                    eg
                };
                let prod = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{prod} = arith.mulf {scaled}, {eg2} : {s_vty}");
                prod
            } else {
                scaled
            };
            if let Some(ref doc_id) = doc_id_opt {
                let c_vty = format_mlir_vector(&[m], ScalarDType::F32);
                let c_last = m - 1;
                let d_last_s = next_ssa("cd_dls");
                let d_last_2 = next_ssa("cd_dl2");
                let d2 = broadcast_row_to_2d_f32(out, indent, next_ssa, doc_id, m, n, "cd_rt");
                let same_last = next_ssa("cd_sl");
                let gated = next_ssa("cd_rtg");
                let _ = writeln!(out, "{indent}{d_last_s} = vector.extract {doc_id}[{c_last}] : f32 from {c_vty}");
                let _ = writeln!(out, "{indent}{d_last_2} = vector.broadcast {d_last_s} : f32 to {s_vty}");
                let _ = writeln!(out, "{indent}{same_last} = arith.cmpf oeq, {d2}, {d_last_2} : {s_vty}");
                let _ = writeln!(out, "{indent}{gated} = arith.select {same_last}, {cur}, {z2d} : {i1_mn_vty}, {s_vty}");
                cur = gated;
            }
            cur
        }
        ChunkDecayMode::TileTerminal => {
            let mut cur = if let Some((gv, gloc)) = g_v {
                let c_len = gv.shape[0];
                let c_last = c_len - 1;
                let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gv, gloc, "cd_g")?;
                let eg2 = if gv.shape.len() == 1 {
                    let g_vty = format_mlir_vector(&[c_len], ScalarDType::F32);
                    let glast_s = next_ssa("cd_gls");
                    let eg_s = next_ssa("cd_egs");
                    let eg_2 = next_ssa("cd_eg2");
                    let _ = writeln!(out, "{indent}{glast_s} = vector.extract {g_f32}[{c_last}] : f32 from {g_vty}");
                    let _ = writeln!(out, "{indent}{eg_s} = {exp_op} {glast_s} : f32");
                    let _ = writeln!(out, "{indent}{eg_2} = vector.broadcast {eg_s} : f32 to {s_vty}");
                    eg_2
                } else {
                    let g_vty = format_mlir_vector(&[c_len, m], ScalarDType::F32);
                    let row1_vty = format_mlir_vector(&[1, m], ScalarDType::F32);
                    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
                    let glast_1 = next_ssa("cd_gl1");
                    let glast_c = next_ssa("cd_glc");
                    let eg_c = next_ssa("cd_egc");
                    let eg_2 = next_ssa("cd_eg2");
                    let _ = writeln!(
                        out,
                        "{indent}{glast_1} = vector.extract_strided_slice {g_f32} {{offsets = [{c_last}, 0], sizes = [1, {m}], strides = [1, 1]}} : {g_vty} to {row1_vty}"
                    );
                    let _ = writeln!(out, "{indent}{glast_c} = vector.shape_cast {glast_1} : {row1_vty} to {m1_vty}");
                    let _ = writeln!(out, "{indent}{eg_c} = {exp_op} {glast_c} : {m1_vty}");
                    let _ = writeln!(out, "{indent}{eg_2} = vector.broadcast {eg_c} : {m1_vty} to {s_vty}");
                    eg_2
                };
                let prod = next_ssa("cd_out");
                let _ = writeln!(out, "{indent}{prod} = arith.mulf {scaled}, {eg2} : {s_vty}");
                prod
            } else {
                scaled
            };
            if let Some(ref doc_id) = doc_id_opt {
                let c_len = starts_v.expect("starts").0.shape[0];
                let c_vty = format_mlir_vector(&[c_len], ScalarDType::F32);
                let d_last_s = next_ssa("cd_tls");
                let d_last_2 = next_ssa("cd_tl2");
                let no_rst = next_ssa("cd_nr");
                let gated = next_ssa("cd_ttg");
                let _ = writeln!(out, "{indent}{d_last_s} = vector.extract {doc_id}[{}] : f32 from {c_vty}", c_len - 1);
                let _ = writeln!(out, "{indent}{d_last_2} = vector.broadcast {d_last_s} : f32 to {s_vty}");
                let _ = writeln!(out, "{indent}{no_rst} = arith.cmpf oeq, {d_last_2}, {z2d} : {s_vty}");
                let _ = writeln!(out, "{indent}{gated} = arith.select {no_rst}, {cur}, {z2d} : {i1_mn_vty}, {s_vty}");
                cur = gated;
            }
            cur
        }
    };
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, res, "cd_cvt")
}

/// Emits `ReduceKind::PerKeyIntraScores`: exact KDA 2D-decay intra-chunk score matrix `[C, C]`
/// via overflow-safe sub-chunk anchored MXU matmuls on off-diagonal blocks (`a > b`, anchored at
/// `g[a*B, :]` so both `g_i - g_p <= 0` and `g_p - g_j <= 0`) plus exact row-anchored diagonal
/// `B×B` blocks (`B = min(16, C)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_per_key_intra_scores(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    k_v: &TensorView,
    g_v: &TensorView,
    beta_arg: Option<(&TensorView, &(String, String))>,
    starts_arg: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    k_loc: &(String, String),
    g_loc: &(String, String),
    scale_bits: u32,
    strict: bool,
    base2: bool,
) -> Result<(), TpuLowerError> {
    let exp_op = if base2 { "math.exp2" } else { "math.exp" };
    let (c, dk) = (src_v.shape[0], src_v.shape[1]);
    let b = if c.is_multiple_of(16) && c >= 16 { 16u64 } else { c };
    let nb = c / b;
    let cd_vty = format_mlir_vector(&[c, dk], ScalarDType::F32);
    let cc_vty = format_mlir_vector(&[c, c], ScalarDType::F32);
    let bd_vty = format_mlir_vector(&[b, dk], ScalarDType::F32);
    let bb_vty = format_mlir_vector(&[b, b], ScalarDType::F32);
    let row1_dk_vty = format_mlir_vector(&[1, dk], ScalarDType::F32);
    let b_f32_vty = format_mlir_vector(&[b], ScalarDType::F32);
    let row1_b_vty = format_mlir_vector(&[1, b], ScalarDType::F32);

    let mut q_all = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "pk_q")?;
    if scale_bits != 1.0f32.to_bits() {
        let scs = next_ssa("pk_scs");
        let scv = next_ssa("pk_scv");
        let qs = next_ssa("pk_qs");
        let _ = writeln!(out, "{indent}{scs} = arith.constant 0x{scale_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{scv} = vector.broadcast {scs} : f32 to {cd_vty}");
        let _ = writeln!(out, "{indent}{qs} = arith.mulf {q_all}, {scv} : {cd_vty}");
        q_all = qs;
    }
    if let Some((bv, bloc)) = beta_arg {
        let b_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, bv, bloc, "pk_b")?;
        let b2 = broadcast_row_to_2d_f32(out, indent, next_ssa, &b_f32, c, dk, "pk_b2");
        let qb = next_ssa("pk_qb");
        let _ = writeln!(out, "{indent}{qb} = arith.mulf {q_all}, {b2} : {cd_vty}");
        q_all = qb;
    }
    let k_all = emit_tpu_load_f32_vec(out, indent, next_ssa, k_v, k_loc, "pk_k")?;
    let g_all = emit_tpu_load_f32_vec(out, indent, next_ssa, g_v, g_loc, "pk_g")?;

    let mut acc_cc = next_ssa("pk_acc");
    let _ = writeln!(out, "{indent}{acc_cc} = arith.constant dense<0.0> : {cc_vty}");
    let z_bb = next_ssa("pk_zbb");
    let _ = writeln!(out, "{indent}{z_bb} = arith.constant dense<0.0> : {bb_vty}");
    let z_b = next_ssa("pk_zb");
    let _ = writeln!(out, "{indent}{z_b} = arith.constant dense<0.0> : {b_f32_vty}");

    // Extract per-block [B, Dk] slices once.
    let mut q_blks = Vec::with_capacity(nb as usize);
    let mut k_blks = Vec::with_capacity(nb as usize);
    let mut g_blks = Vec::with_capacity(nb as usize);
    for blk in 0..nb {
        let off = blk * b;
        if nb == 1 {
            q_blks.push(q_all.clone());
            k_blks.push(k_all.clone());
            g_blks.push(g_all.clone());
        } else {
            let qb = next_ssa("pk_qbl");
            let kb = next_ssa("pk_kbl");
            let gb = next_ssa("pk_gbl");
            let _ = writeln!(out, "{indent}{qb} = vector.extract_strided_slice {q_all} {{offsets = [{off}, 0], sizes = [{b}, {dk}], strides = [1, 1]}} : {cd_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{kb} = vector.extract_strided_slice {k_all} {{offsets = [{off}, 0], sizes = [{b}, {dk}], strides = [1, 1]}} : {cd_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{gb} = vector.extract_strided_slice {g_all} {{offsets = [{off}, 0], sizes = [{b}, {dk}], strides = [1, 1]}} : {cd_vty} to {bd_vty}");
            q_blks.push(qb);
            k_blks.push(kb);
            g_blks.push(gb);
        }
    }

    // 1. Off-diagonal strictly-lower blocks (a > b): anchored at g_p = g[a*B, :], 1 MXU matmul each.
    for a in 1..nb {
        let ga = &g_blks[a as usize];
        let gp1 = next_ssa("pk_gp1");
        let gp2 = next_ssa("pk_gp2");
        let dg_q = next_ssa("pk_dgq");
        let eg_q = next_ssa("pk_egq");
        let q_dec = next_ssa("pk_qdc");
        let _ = writeln!(out, "{indent}{gp1} = vector.extract_strided_slice {ga} {{offsets = [0, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}");
        let _ = writeln!(out, "{indent}{gp2} = vector.broadcast {gp1} : {row1_dk_vty} to {bd_vty}");
        let _ = writeln!(out, "{indent}{dg_q} = arith.subf {ga}, {gp2} : {bd_vty}");
        let _ = writeln!(out, "{indent}{eg_q} = {exp_op} {dg_q} : {bd_vty}");
        let _ = writeln!(out, "{indent}{q_dec} = arith.mulf {}, {eg_q} : {bd_vty}", q_blks[a as usize]);
        for j in 0..a {
            let dg_k = next_ssa("pk_dgk");
            let eg_k = next_ssa("pk_egk");
            let k_dec = next_ssa("pk_kdc");
            let blk_s = next_ssa("pk_bs");
            let ins = next_ssa("pk_ins");
            let _ = writeln!(out, "{indent}{dg_k} = arith.subf {gp2}, {} : {bd_vty}", g_blks[j as usize]);
            let _ = writeln!(out, "{indent}{eg_k} = {exp_op} {dg_k} : {bd_vty}");
            let _ = writeln!(out, "{indent}{k_dec} = arith.mulf {}, {eg_k} : {bd_vty}", k_blks[j as usize]);
            emit_tpu_matmul_op(out, indent, &blk_s, &q_dec, &k_dec, &z_bb, &bd_vty, &bd_vty, &bb_vty, false, true);
            let _ = writeln!(
                out,
                "{indent}{ins} = vector.insert_strided_slice {blk_s}, {acc_cc} {{offsets = [{}, {}], strides = [1, 1]}} : {bb_vty} into {cc_vty}",
                a * b,
                j * b
            );
            acc_cc = ins;
        }
    }

    // 2. Diagonal B×B blocks: exact row-anchored exp(g[r] - g[c]) masked BEFORE exp (zero overflow).
    let (dr2, _) = emit_2d_coords_i32(out, indent, next_ssa, b, dk);
    let bd_i32_vty = format!("vector<{b}x{dk}xi32>");
    let bd_i1_vty = format!("vector<{b}x{dk}xi1>");
    let z_bd = next_ssa("pk_zbd");
    let _ = writeln!(out, "{indent}{z_bd} = arith.constant dense<0.0> : {bd_vty}");
    let cmp_diag = if strict { "slt" } else { "sle" };
    for a in 0..nb {
        let mut diag_bb = z_bb.clone();
        let qa = &q_blks[a as usize];
        let ka = &k_blks[a as usize];
        let ga = &g_blks[a as usize];
        for r in 0..b {
            if strict && r == 0 {
                continue;
            }
            let qr1 = next_ssa("pk_qr1");
            let qr2 = next_ssa("pk_qr2");
            let gr1 = next_ssa("pk_gr1");
            let gr2 = next_ssa("pk_gr2");
            let r_const = next_ssa("pk_rc");
            let ok = next_ssa("pk_ok");
            let diff = next_ssa("pk_df");
            let sdiff = next_ssa("pk_sdf");
            let eg = next_ssa("pk_eg");
            let kg = next_ssa("pk_kg");
            let prod = next_ssa("pk_pr");
            let mprod = next_ssa("pk_mpr");
            let rsum = next_ssa("pk_rs");
            let rsum1 = next_ssa("pk_rs1");
            let ins_r = next_ssa("pk_ir");
            let _ = writeln!(out, "{indent}{qr1} = vector.extract_strided_slice {qa} {{offsets = [{r}, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}");
            let _ = writeln!(out, "{indent}{qr2} = vector.broadcast {qr1} : {row1_dk_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{gr1} = vector.extract_strided_slice {ga} {{offsets = [{r}, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}");
            let _ = writeln!(out, "{indent}{gr2} = vector.broadcast {gr1} : {row1_dk_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{r_const} = arith.constant dense<{r}> : {bd_i32_vty}");
            let _ = writeln!(out, "{indent}{ok} = arith.cmpi {cmp_diag}, {dr2}, {r_const} : {bd_i32_vty}");
            let _ = writeln!(out, "{indent}{diff} = arith.subf {gr2}, {ga} : {bd_vty}");
            let _ = writeln!(out, "{indent}{sdiff} = arith.select {ok}, {diff}, {z_bd} : {bd_i1_vty}, {bd_vty}");
            let _ = writeln!(out, "{indent}{eg} = {exp_op} {sdiff} : {bd_vty}");
            let _ = writeln!(out, "{indent}{kg} = arith.mulf {ka}, {eg} : {bd_vty}");
            let _ = writeln!(out, "{indent}{prod} = arith.mulf {qr2}, {kg} : {bd_vty}");
            let _ = writeln!(out, "{indent}{mprod} = arith.select {ok}, {prod}, {z_bd} : {bd_i1_vty}, {bd_vty}");
            let _ = writeln!(out, "{indent}{rsum} = vector.multi_reduction <add>, {mprod}, {z_b} [1] : {bd_vty} to {b_f32_vty}");
            let _ = writeln!(out, "{indent}{rsum1} = vector.shape_cast {rsum} : {b_f32_vty} to {row1_b_vty}");
            let _ = writeln!(out, "{indent}{ins_r} = vector.insert_strided_slice {rsum1}, {diag_bb} {{offsets = [{r}, 0], strides = [1, 1]}} : {row1_b_vty} into {bb_vty}");
            diag_bb = ins_r;
        }
        if nb == 1 {
            acc_cc = diag_bb;
        } else {
            let ins_d = next_ssa("pk_id");
            let _ = writeln!(
                out,
                "{indent}{ins_d} = vector.insert_strided_slice {diag_bb}, {acc_cc} {{offsets = [{}, {}], strides = [1, 1]}} : {bb_vty} into {cc_vty}",
                a * b,
                a * b
            );
            acc_cc = ins_d;
        }
    }

    if let Some((stv, stloc)) = starts_arg {
        let cc_i1_vty = format!("vector<{c}x{c}xi1>");
        let doc_id = emit_chunk_doc_ids_f32(out, indent, next_ssa, stv, stloc, c);
        let sdoc = emit_same_doc_2d(out, indent, next_ssa, &doc_id, c);
        let z_cc = next_ssa("pk_zcc");
        let gated = next_ssa("pk_sg");
        let _ = writeln!(out, "{indent}{z_cc} = arith.constant dense<0.0> : {cc_vty}");
        let _ = writeln!(out, "{indent}{gated} = arith.select {sdoc}, {acc_cc}, {z_cc} : {cc_i1_vty}, {cc_vty}");
        acc_cc = gated;
    }

    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, acc_cc, "pk_cvt")
}

/// Emits `ReduceKind::PerKeyIntraGrad`: exact reverse-mode adjoint of [`emit_tpu_per_key_intra_scores`],
/// computing `dQ_intra [C, Dk]` and `dK_intra [C, Dk]` from `dS_raw [C, C]` using the same
/// overflow-safe sub-chunk anchored MXU blocks + exact diagonal blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_per_key_intra_grad(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ds_v: &TensorView,
    dq_v: &TensorView,
    dk_v: &TensorView,
    q_v: &TensorView,
    k_v: &TensorView,
    g_v: &TensorView,
    beta_arg: Option<(&TensorView, &(String, String))>,
    starts_arg: Option<(&TensorView, &(String, String))>,
    ds_loc: &(String, String),
    dq_loc: &(String, String),
    dk_loc: &(String, String),
    q_loc: &(String, String),
    k_loc: &(String, String),
    g_loc: &(String, String),
    scale_bits: u32,
    strict: bool,
    base2: bool,
) -> Result<(), TpuLowerError> {
    let exp_op = if base2 { "math.exp2" } else { "math.exp" };
    let (c, dk) = (dq_v.shape[0], dq_v.shape[1]);
    let b = if c.is_multiple_of(16) && c >= 16 { 16u64 } else { c };
    let nb = c / b;
    let cd_vty = format_mlir_vector(&[c, dk], ScalarDType::F32);
    let cc_vty = format_mlir_vector(&[c, c], ScalarDType::F32);
    let bd_vty = format_mlir_vector(&[b, dk], ScalarDType::F32);
    let bb_vty = format_mlir_vector(&[b, b], ScalarDType::F32);
    let row1_dk_vty = format_mlir_vector(&[1, dk], ScalarDType::F32);
    let dk_f32_vty = format_mlir_vector(&[dk], ScalarDType::F32);

    let mut ds_all = emit_tpu_load_f32_vec(out, indent, next_ssa, ds_v, ds_loc, "pkg_ds")?;
    if scale_bits != 1.0f32.to_bits() {
        let scs = next_ssa("pkg_scs");
        let scv = next_ssa("pkg_scv");
        let dss = next_ssa("pkg_dss");
        let _ = writeln!(out, "{indent}{scs} = arith.constant 0x{scale_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{scv} = vector.broadcast {scs} : f32 to {cc_vty}");
        let _ = writeln!(out, "{indent}{dss} = arith.mulf {ds_all}, {scv} : {cc_vty}");
        ds_all = dss;
    }
    if let Some((bv, bloc)) = beta_arg {
        let b_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, bv, bloc, "pkg_b")?;
        let b2 = broadcast_row_to_2d_f32(out, indent, next_ssa, &b_f32, c, c, "pkg_b2");
        let dsb = next_ssa("pkg_dsb");
        let _ = writeln!(out, "{indent}{dsb} = arith.mulf {ds_all}, {b2} : {cc_vty}");
        ds_all = dsb;
    }
    if let Some((stv, stloc)) = starts_arg {
        let cc_i1_vty = format!("vector<{c}x{c}xi1>");
        let doc_id = emit_chunk_doc_ids_f32(out, indent, next_ssa, stv, stloc, c);
        let sdoc = emit_same_doc_2d(out, indent, next_ssa, &doc_id, c);
        let z_cc = next_ssa("pkg_zcc");
        let gated = next_ssa("pkg_sg");
        let _ = writeln!(out, "{indent}{z_cc} = arith.constant dense<0.0> : {cc_vty}");
        let _ = writeln!(out, "{indent}{gated} = arith.select {sdoc}, {ds_all}, {z_cc} : {cc_i1_vty}, {cc_vty}");
        ds_all = gated;
    }
    let q_all = emit_tpu_load_f32_vec(out, indent, next_ssa, q_v, q_loc, "pkg_q")?;
    let k_all = emit_tpu_load_f32_vec(out, indent, next_ssa, k_v, k_loc, "pkg_k")?;
    let g_all = emit_tpu_load_f32_vec(out, indent, next_ssa, g_v, g_loc, "pkg_g")?;

    let z_bd = next_ssa("pkg_zbd");
    let _ = writeln!(out, "{indent}{z_bd} = arith.constant dense<0.0> : {bd_vty}");
    let z_dk = next_ssa("pkg_zdk");
    let _ = writeln!(out, "{indent}{z_dk} = arith.constant dense<0.0> : {dk_f32_vty}");

    let mut q_blks = Vec::with_capacity(nb as usize);
    let mut k_blks = Vec::with_capacity(nb as usize);
    let mut g_blks = Vec::with_capacity(nb as usize);
    let mut dq_blks = vec![z_bd.clone(); nb as usize];
    let mut dk_blks = vec![z_bd.clone(); nb as usize];
    for blk in 0..nb {
        let off = blk * b;
        if nb == 1 {
            q_blks.push(q_all.clone());
            k_blks.push(k_all.clone());
            g_blks.push(g_all.clone());
        } else {
            let qb = next_ssa("pkg_qbl");
            let kb = next_ssa("pkg_kbl");
            let gb = next_ssa("pkg_gbl");
            let _ = writeln!(out, "{indent}{qb} = vector.extract_strided_slice {q_all} {{offsets = [{off}, 0], sizes = [{b}, {dk}], strides = [1, 1]}} : {cd_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{kb} = vector.extract_strided_slice {k_all} {{offsets = [{off}, 0], sizes = [{b}, {dk}], strides = [1, 1]}} : {cd_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{gb} = vector.extract_strided_slice {g_all} {{offsets = [{off}, 0], sizes = [{b}, {dk}], strides = [1, 1]}} : {cd_vty} to {bd_vty}");
            q_blks.push(qb);
            k_blks.push(kb);
            g_blks.push(gb);
        }
    }

    // 1. Off-diagonal strictly-lower blocks (a > j): 2 MXU matmuls each.
    for a in 1..nb {
        let ga = &g_blks[a as usize];
        let gp1 = next_ssa("pkg_gp1");
        let gp2 = next_ssa("pkg_gp2");
        let dg_q = next_ssa("pkg_dgq");
        let eg_q = next_ssa("pkg_egq");
        let q_dec = next_ssa("pkg_qdc");
        let _ = writeln!(out, "{indent}{gp1} = vector.extract_strided_slice {ga} {{offsets = [0, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}");
        let _ = writeln!(out, "{indent}{gp2} = vector.broadcast {gp1} : {row1_dk_vty} to {bd_vty}");
        let _ = writeln!(out, "{indent}{dg_q} = arith.subf {ga}, {gp2} : {bd_vty}");
        let _ = writeln!(out, "{indent}{eg_q} = {exp_op} {dg_q} : {bd_vty}");
        let _ = writeln!(out, "{indent}{q_dec} = arith.mulf {}, {eg_q} : {bd_vty}", q_blks[a as usize]);
        for j in 0..a {
            let ds_ab = next_ssa("pkg_dsb");
            let dg_k = next_ssa("pkg_dgk");
            let eg_k = next_ssa("pkg_egk");
            let k_dec = next_ssa("pkg_kdc");
            let dqa_raw = next_ssa("pkg_dqr");
            let dqa_sc = next_ssa("pkg_dqs");
            let dqa_sum = next_ssa("pkg_dqa");
            let dkj_raw = next_ssa("pkg_dkr");
            let dkj_sc = next_ssa("pkg_dks");
            let dkj_sum = next_ssa("pkg_dkj");
            let _ = writeln!(
                out,
                "{indent}{ds_ab} = vector.extract_strided_slice {ds_all} {{offsets = [{}, {}], sizes = [{b}, {b}], strides = [1, 1]}} : {cc_vty} to {bb_vty}",
                a * b,
                j * b
            );
            let _ = writeln!(out, "{indent}{dg_k} = arith.subf {gp2}, {} : {bd_vty}", g_blks[j as usize]);
            let _ = writeln!(out, "{indent}{eg_k} = {exp_op} {dg_k} : {bd_vty}");
            let _ = writeln!(out, "{indent}{k_dec} = arith.mulf {}, {eg_k} : {bd_vty}", k_blks[j as usize]);
            emit_tpu_matmul_op(out, indent, &dqa_raw, &ds_ab, &k_dec, &z_bd, &bb_vty, &bd_vty, &bd_vty, false, false);
            let _ = writeln!(out, "{indent}{dqa_sc} = arith.mulf {dqa_raw}, {eg_q} : {bd_vty}");
            let _ = writeln!(out, "{indent}{dqa_sum} = arith.addf {}, {dqa_sc} : {bd_vty}", dq_blks[a as usize]);
            dq_blks[a as usize] = dqa_sum;

            emit_tpu_matmul_op(out, indent, &dkj_raw, &ds_ab, &q_dec, &z_bd, &bb_vty, &bd_vty, &bd_vty, true, false);
            let _ = writeln!(out, "{indent}{dkj_sc} = arith.mulf {dkj_raw}, {eg_k} : {bd_vty}");
            let _ = writeln!(out, "{indent}{dkj_sum} = arith.addf {}, {dkj_sc} : {bd_vty}", dk_blks[j as usize]);
            dk_blks[j as usize] = dkj_sum;
        }
    }

    // 2. Diagonal B×B blocks: exact row-anchored exp(g[r] - g[c]) masked BEFORE exp.
    let (dr2, _) = emit_2d_coords_i32(out, indent, next_ssa, b, dk);
    let bd_i32_vty = format!("vector<{b}x{dk}xi32>");
    let bd_i1_vty = format!("vector<{b}x{dk}xi1>");
    let row1_b_vty = format_mlir_vector(&[1, b], ScalarDType::F32);
    let b1_vty = format_mlir_vector(&[b, 1], ScalarDType::F32);
    let cmp_diag = if strict { "slt" } else { "sle" };
    for a in 0..nb {
        let qa = &q_blks[a as usize];
        let ka = &k_blks[a as usize];
        let ga = &g_blks[a as usize];
        let ds_aa = if nb == 1 {
            ds_all.clone()
        } else {
            let s = next_ssa("pkg_daa");
            let _ = writeln!(
                out,
                "{indent}{s} = vector.extract_strided_slice {ds_all} {{offsets = [{}, {}], sizes = [{b}, {b}], strides = [1, 1]}} : {cc_vty} to {bb_vty}",
                a * b,
                a * b
            );
            s
        };
        for r in 0..b {
            if strict && r == 0 {
                continue;
            }
            let dsr1 = next_ssa("pkg_dr1");
            let dsr_c = next_ssa("pkg_drc");
            let dsr_2 = next_ssa("pkg_dr2");
            let qr1 = next_ssa("pkg_qr1");
            let qr2 = next_ssa("pkg_qr2");
            let gr1 = next_ssa("pkg_gr1");
            let gr2 = next_ssa("pkg_gr2");
            let r_const = next_ssa("pkg_rc");
            let ok = next_ssa("pkg_ok");
            let diff = next_ssa("pkg_df");
            let sdiff = next_ssa("pkg_sdf");
            let eg = next_ssa("pkg_eg");
            let w_bd = next_ssa("pkg_wbd");
            let w_m = next_ssa("pkg_wm");
            let dq_terms = next_ssa("pkg_dqt");
            let dq_r = next_ssa("pkg_dqr");
            let dq_r1 = next_ssa("pkg_dqr1");
            let dq_old1 = next_ssa("pkg_dqo1");
            let dq_new1 = next_ssa("pkg_dqn1");
            let dq_ins = next_ssa("pkg_dqi");
            let dk_inc = next_ssa("pkg_dki");
            let dk_sum = next_ssa("pkg_dks");
            let _ = writeln!(out, "{indent}{dsr1} = vector.extract_strided_slice {ds_aa} {{offsets = [{r}, 0], sizes = [1, {b}], strides = [1, 1]}} : {bb_vty} to {row1_b_vty}");
            let _ = writeln!(out, "{indent}{dsr_c} = vector.shape_cast {dsr1} : {row1_b_vty} to {b1_vty}");
            let _ = writeln!(out, "{indent}{dsr_2} = vector.broadcast {dsr_c} : {b1_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{qr1} = vector.extract_strided_slice {qa} {{offsets = [{r}, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}");
            let _ = writeln!(out, "{indent}{qr2} = vector.broadcast {qr1} : {row1_dk_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{gr1} = vector.extract_strided_slice {ga} {{offsets = [{r}, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}");
            let _ = writeln!(out, "{indent}{gr2} = vector.broadcast {gr1} : {row1_dk_vty} to {bd_vty}");
            let _ = writeln!(out, "{indent}{r_const} = arith.constant dense<{r}> : {bd_i32_vty}");
            let _ = writeln!(out, "{indent}{ok} = arith.cmpi {cmp_diag}, {dr2}, {r_const} : {bd_i32_vty}");
            let _ = writeln!(out, "{indent}{diff} = arith.subf {gr2}, {ga} : {bd_vty}");
            let _ = writeln!(out, "{indent}{sdiff} = arith.select {ok}, {diff}, {z_bd} : {bd_i1_vty}, {bd_vty}");
            let _ = writeln!(out, "{indent}{eg} = {exp_op} {sdiff} : {bd_vty}");
            let _ = writeln!(out, "{indent}{w_bd} = arith.mulf {dsr_2}, {eg} : {bd_vty}");
            let _ = writeln!(out, "{indent}{w_m} = arith.select {ok}, {w_bd}, {z_bd} : {bd_i1_vty}, {bd_vty}");
            let _ = writeln!(out, "{indent}{dq_terms} = arith.mulf {w_m}, {ka} : {bd_vty}");
            let _ = writeln!(out, "{indent}{dq_r} = vector.multi_reduction <add>, {dq_terms}, {z_dk} [0] : {bd_vty} to {dk_f32_vty}");
            let _ = writeln!(out, "{indent}{dq_r1} = vector.shape_cast {dq_r} : {dk_f32_vty} to {row1_dk_vty}");
            let _ = writeln!(out, "{indent}{dq_old1} = vector.extract_strided_slice {} {{offsets = [{r}, 0], sizes = [1, {dk}], strides = [1, 1]}} : {bd_vty} to {row1_dk_vty}", dq_blks[a as usize]);
            let _ = writeln!(out, "{indent}{dq_new1} = arith.addf {dq_old1}, {dq_r1} : {row1_dk_vty}");
            let _ = writeln!(out, "{indent}{dq_ins} = vector.insert_strided_slice {dq_new1}, {} {{offsets = [{r}, 0], strides = [1, 1]}} : {row1_dk_vty} into {bd_vty}", dq_blks[a as usize]);
            dq_blks[a as usize] = dq_ins;

            let _ = writeln!(out, "{indent}{dk_inc} = arith.mulf {w_m}, {qr2} : {bd_vty}");
            let _ = writeln!(out, "{indent}{dk_sum} = arith.addf {}, {dk_inc} : {bd_vty}", dk_blks[a as usize]);
            dk_blks[a as usize] = dk_sum;
        }
    }

    let (dq_out, dk_out) = if nb == 1 {
        (dq_blks.pop().expect("dq"), dk_blks.pop().expect("dk"))
    } else {
        let mut dq_acc = next_ssa("pkg_dqo");
        let mut dk_acc = next_ssa("pkg_dko");
        let _ = writeln!(out, "{indent}{dq_acc} = arith.constant dense<0.0> : {cd_vty}");
        let _ = writeln!(out, "{indent}{dk_acc} = arith.constant dense<0.0> : {cd_vty}");
        for blk in 0..nb {
            let off = blk * b;
            let nq = next_ssa("pkg_iq");
            let nk = next_ssa("pkg_ik");
            let _ = writeln!(out, "{indent}{nq} = vector.insert_strided_slice {}, {dq_acc} {{offsets = [{off}, 0], strides = [1, 1]}} : {bd_vty} into {cd_vty}", dq_blks[blk as usize]);
            let _ = writeln!(out, "{indent}{nk} = vector.insert_strided_slice {}, {dk_acc} {{offsets = [{off}, 0], strides = [1, 1]}} : {bd_vty} into {cd_vty}", dk_blks[blk as usize]);
            dq_acc = nq;
            dk_acc = nk;
        }
        (dq_acc, dk_acc)
    };
    emit_tpu_store_f32_vec(out, indent, next_ssa, dq_v, dq_loc, dq_out, "pkg_dqc")?;
    emit_tpu_store_f32_vec(out, indent, next_ssa, dk_v, dk_loc, dk_out, "pkg_dkc")
}

/// Emits `ReduceKind::RowDotSum`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_row_dot_sum(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    rhs_v: &TensorView,
    dst_v: &TensorView,
    src_loc: &(String, String),
    rhs_loc: &(String, String),
    dst_loc: &(String, String),
    scale_bits: u32,
    add_to_dst: bool,
    per_col: bool,
) -> Result<(), TpuLowerError> {
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let mn_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let a = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "rd_a")?;
    let b = emit_tpu_load_f32_vec(out, indent, next_ssa, rhs_v, rhs_loc, "rd_b")?;
    let mut prod = next_ssa("rd_p");
    let _ = writeln!(out, "{indent}{prod} = arith.mulf {a}, {b} : {mn_vty}");
    if scale_bits != 1.0f32.to_bits() {
        let scs = next_ssa("rd_ss");
        let scv = next_ssa("rd_sv");
        let sp = next_ssa("rd_sp");
        let _ = writeln!(out, "{indent}{scs} = arith.constant 0x{scale_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{scv} = vector.broadcast {scs} : f32 to {mn_vty}");
        let _ = writeln!(out, "{indent}{sp} = arith.mulf {prod}, {scv} : {mn_vty}");
        prod = sp;
    }
    let mut val = if per_col {
        prod
    } else {
        let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
        let zm = next_ssa("rd_zm");
        let sum = next_ssa("rd_sum");
        let _ = writeln!(out, "{indent}{zm} = arith.constant dense<0.0> : {m_vty}");
        let _ = writeln!(out, "{indent}{sum} = vector.multi_reduction <add>, {prod}, {zm} [1] : {mn_vty} to {m_vty}");
        sum
    };
    if add_to_dst {
        let dst_vty = format_mlir_vector(&dst_v.shape, ScalarDType::F32);
        let prev = emit_tpu_load_f32_vec(out, indent, next_ssa, dst_v, dst_loc, "rd_prev")?;
        let sum = next_ssa("rd_add");
        let _ = writeln!(out, "{indent}{sum} = arith.addf {prev}, {val} : {dst_vty}");
        val = sum;
    }
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, val, "rd_cvt")
}

/// Emits `ReduceKind::TerminalGradAccum`: adds `+ sum_{i} (K * dK_inter) + sum_{dv} (H_dec * dH_next)`
/// strictly onto the terminal row `C - 1` of `dg [C]` or `dg [C, Dk]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_terminal_grad_accum(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    k_v: &TensorView,
    dk_v: &TensorView,
    h_v: &TensorView,
    dh_v: &TensorView,
    starts_arg: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    k_loc: &(String, String),
    dk_loc: &(String, String),
    h_loc: &(String, String),
    dh_loc: &(String, String),
) -> Result<(), TpuLowerError> {
    let (c, dk) = (k_v.shape[0], k_v.shape[1]);
    let dv = h_v.shape[1];
    let cd_vty = format_mlir_vector(&[c, dk], ScalarDType::F32);
    let hd_vty = format_mlir_vector(&[dk, dv], ScalarDType::F32);
    let dk_vty = format_mlir_vector(&[dk], ScalarDType::F32);

    let dg_in = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "tg_in")?;
    let k = emit_tpu_load_f32_vec(out, indent, next_ssa, k_v, k_loc, "tg_k")?;
    let dk_i = emit_tpu_load_f32_vec(out, indent, next_ssa, dk_v, dk_loc, "tg_dk")?;
    let h_dec = emit_tpu_load_f32_vec(out, indent, next_ssa, h_v, h_loc, "tg_h")?;
    let dh_n = emit_tpu_load_f32_vec(out, indent, next_ssa, dh_v, dh_loc, "tg_dh")?;

    let kd = next_ssa("tg_kd");
    let z_dk = next_ssa("tg_zdk");
    let kd_col = next_ssa("tg_kdc");
    let hh = next_ssa("tg_hh");
    let hh_col = next_ssa("tg_hhc");
    let _ = writeln!(out, "{indent}{kd} = arith.mulf {k}, {dk_i} : {cd_vty}");
    let _ = writeln!(out, "{indent}{z_dk} = arith.constant dense<0.0> : {dk_vty}");
    let _ = writeln!(out, "{indent}{kd_col} = vector.multi_reduction <add>, {kd}, {z_dk} [0] : {cd_vty} to {dk_vty}");
    let _ = writeln!(out, "{indent}{hh} = arith.mulf {h_dec}, {dh_n} : {hd_vty}");
    let _ = writeln!(out, "{indent}{hh_col} = vector.multi_reduction <add>, {hh}, {z_dk} [1] : {hd_vty} to {dk_vty}");
    let term_dk = if let Some((stv, stloc)) = starts_arg {
        let c_vty = format_mlir_vector(&[c], ScalarDType::F32);
        let doc_id = emit_chunk_doc_ids_f32(out, indent, next_ssa, stv, stloc, c);
        let dl = next_ssa("tg_dl");
        let z0 = next_ssa("tg_z0");
        let no_rst = next_ssa("tg_nr");
        let hh_m = next_ssa("tg_hhm");
        let tot = next_ssa("tg_tot");
        let _ = writeln!(out, "{indent}{dl} = vector.extract {doc_id}[{}] : f32 from {c_vty}", c - 1);
        let _ = writeln!(out, "{indent}{z0} = arith.constant 0.0 : f32");
        let _ = writeln!(out, "{indent}{no_rst} = arith.cmpf oeq, {dl}, {z0} : f32");
        let _ = writeln!(out, "{indent}{hh_m} = arith.select {no_rst}, {hh_col}, {z_dk} : {dk_vty}");
        let _ = writeln!(out, "{indent}{tot} = arith.addf {kd_col}, {hh_m} : {dk_vty}");
        tot
    } else {
        let tot = next_ssa("tg_tot");
        let _ = writeln!(out, "{indent}{tot} = arith.addf {kd_col}, {hh_col} : {dk_vty}");
        tot
    };

    let c_last = c - 1;
    let out_val = if src_v.shape.len() == 1 {
        let c_vty = format_mlir_vector(&[c], ScalarDType::F32);
        let row1_dk_vty = format_mlir_vector(&[1, dk], ScalarDType::F32);
        let v1_vty = format_mlir_vector(&[1], ScalarDType::F32);
        let c_idx_vty = format!("vector<{c}xindex>");
        let c_i32_vty = format!("vector<{c}xi32>");
        let c_i1_vty = format!("vector<{c}xi1>");
        let t2 = next_ssa("tg_t2");
        let z1 = next_ssa("tg_z1");
        let r1 = next_ssa("tg_r1");
        let t_s = next_ssa("tg_ts");
        let t_v = next_ssa("tg_tv");
        let zc = next_ssa("tg_zc");
        let st = next_ssa("tg_st");
        let st32 = next_ssa("tg_s32");
        let cl = next_ssa("tg_cl");
        let is_last = next_ssa("tg_il");
        let delta = next_ssa("tg_dl");
        let out_v = next_ssa("tg_out");
        let _ = writeln!(out, "{indent}{t2} = vector.shape_cast {term_dk} : {dk_vty} to {row1_dk_vty}");
        let _ = writeln!(out, "{indent}{z1} = arith.constant dense<0.0> : {v1_vty}");
        let _ = writeln!(out, "{indent}{r1} = vector.multi_reduction <add>, {t2}, {z1} [1] : {row1_dk_vty} to {v1_vty}");
        let _ = writeln!(out, "{indent}{t_s} = vector.extract {r1}[0] : f32 from {v1_vty}");
        let _ = writeln!(out, "{indent}{t_v} = vector.broadcast {t_s} : f32 to {c_vty}");
        let _ = writeln!(out, "{indent}{zc} = arith.constant dense<0.0> : {c_vty}");
        let _ = writeln!(out, "{indent}{st} = vector.step : {c_idx_vty}");
        let _ = writeln!(out, "{indent}{st32} = arith.index_cast {st} : {c_idx_vty} to {c_i32_vty}");
        let _ = writeln!(out, "{indent}{cl} = arith.constant dense<{c_last}> : {c_i32_vty}");
        let _ = writeln!(out, "{indent}{is_last} = arith.cmpi eq, {st32}, {cl} : {c_i32_vty}");
        let _ = writeln!(out, "{indent}{delta} = arith.select {is_last}, {t_v}, {zc} : {c_i1_vty}, {c_vty}");
        let _ = writeln!(out, "{indent}{out_v} = arith.addf {dg_in}, {delta} : {c_vty}");
        out_v
    } else {
        let row1_vty = format_mlir_vector(&[1, dk], ScalarDType::F32);
        let t_1 = next_ssa("tg_t1");
        let old_1 = next_ssa("tg_o1");
        let new_1 = next_ssa("tg_n1");
        let ins = next_ssa("tg_ins");
        let _ = writeln!(out, "{indent}{t_1} = vector.shape_cast {term_dk} : {dk_vty} to {row1_vty}");
        let _ = writeln!(out, "{indent}{old_1} = vector.extract_strided_slice {dg_in} {{offsets = [{c_last}, 0], sizes = [1, {dk}], strides = [1, 1]}} : {cd_vty} to {row1_vty}");
        let _ = writeln!(out, "{indent}{new_1} = arith.addf {old_1}, {t_1} : {row1_vty}");
        let _ = writeln!(out, "{indent}{ins} = vector.insert_strided_slice {new_1}, {dg_in} {{offsets = [{c_last}, 0], strides = [1, 1]}} : {row1_vty} into {cd_vty}");
        ins
    };
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, out_val, "tg_cvt")
}

/// Emits `ReduceKind::GatedRmsNorm`: `Y = (X * rsqrt(mean(X^2) + eps) * weight?) * act(gate)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_gated_rms_norm(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    gate_v: &TensorView,
    weight_v: Option<(&TensorView, &(String, String))>,
    inv_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    gate_loc: &(String, String),
    eps_bits: u32,
    activation: GateActivation,
) -> Result<(), TpuLowerError> {
    let (m, k) = (src_v.shape[0], src_v.shape[1]);
    let x_vty = format_mlir_vector(&[m, k], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let k_vty = format_mlir_vector(&[k], ScalarDType::F32);

    let x_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "grn_x")?;
    let g_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, gate_v, gate_loc, "grn_g")?;
    let x2 = next_ssa("grn_x2");
    let z_m = next_ssa("grn_zm");
    let sum = next_ssa("grn_sum");
    let inv_k_bits = (1.0f32 / (k as f32)).to_bits();
    let iks = next_ssa("grn_iks");
    let ikv = next_ssa("grn_ikv");
    let msq = next_ssa("grn_msq");
    let eps_s = next_ssa("grn_es");
    let eps_v = next_ssa("grn_ev");
    let msq_e = next_ssa("grn_me");
    let inv = next_ssa("grn_inv");
    let _ = writeln!(out, "{indent}{x2} = arith.mulf {x_f32}, {x_f32} : {x_vty}");
    let _ = writeln!(out, "{indent}{z_m} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{sum} = vector.multi_reduction <add>, {x2}, {z_m} [1] : {x_vty} to {m_vty}");
    let _ = writeln!(out, "{indent}{iks} = arith.constant 0x{inv_k_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{ikv} = vector.broadcast {iks} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{msq} = arith.mulf {sum}, {ikv} : {m_vty}");
    let _ = writeln!(out, "{indent}{eps_s} = arith.constant 0x{eps_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{eps_v} = vector.broadcast {eps_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{msq_e} = arith.addf {msq}, {eps_v} : {m_vty}");
    let _ = writeln!(out, "{indent}{inv} = math.rsqrt {msq_e} : {m_vty}");
    if let Some((iv, iloc)) = inv_v {
        emit_tpu_store_f32_vec(out, indent, next_ssa, iv, iloc, inv.clone(), "grn_ic")?;
    }
    let inv2d = broadcast_row_to_2d_f32(out, indent, next_ssa, &inv, m, k, "grn_i");
    let mut y = next_ssa("grn_y");
    let _ = writeln!(out, "{indent}{y} = arith.mulf {x_f32}, {inv2d} : {x_vty}");
    if let Some((wv, wloc)) = weight_v {
        let w_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, wv, wloc, "grn_w")?;
        let w2d = next_ssa("grn_w2");
        let yw = next_ssa("grn_yw");
        let _ = writeln!(out, "{indent}{w2d} = vector.broadcast {w_f32} : {k_vty} to {x_vty}");
        let _ = writeln!(out, "{indent}{yw} = arith.mulf {y}, {w2d} : {x_vty}");
        y = yw;
    }
    // Gate activation: sigmoid(g) = 1 / (1 + exp(-g)), silu(g) = g * sigmoid(g)
    let ng = next_ssa("grn_ng");
    let ex = next_ssa("grn_ex");
    let one = next_ssa("grn_1");
    let den = next_ssa("grn_dn");
    let sig = next_ssa("grn_sg");
    let _ = writeln!(out, "{indent}{ng} = arith.negf {g_f32} : {x_vty}");
    let _ = writeln!(out, "{indent}{ex} = math.exp {ng} : {x_vty}");
    let _ = writeln!(out, "{indent}{one} = arith.constant dense<1.0> : {x_vty}");
    let _ = writeln!(out, "{indent}{den} = arith.addf {one}, {ex} : {x_vty}");
    let _ = writeln!(out, "{indent}{sig} = arith.divf {one}, {den} : {x_vty}");
    let act = match activation {
        GateActivation::Sigmoid => sig,
        GateActivation::Silu => {
            let sl = next_ssa("grn_sl");
            let _ = writeln!(out, "{indent}{sl} = arith.mulf {g_f32}, {sig} : {x_vty}");
            sl
        }
    };
    let out_v = next_ssa("grn_out");
    let _ = writeln!(out, "{indent}{out_v} = arith.mulf {y}, {act} : {x_vty}");
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, out_v, "grn_cvt")
}

/// Emits `ReduceKind::QkNormRope`: fused L2-norm (`rsqrt(sum(x^2) + eps)`) or RMSNorm
/// (`rsqrt(mean(x^2) + eps)`) + optional NeoX half-split RoPE rotation `(cos, sin)` on `[C, D]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_qk_norm_rope(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    src_v: &TensorView,
    dst_v: &TensorView,
    cos_v: Option<(&TensorView, &(String, String))>,
    sin_v: Option<(&TensorView, &(String, String))>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    eps_bits: u32,
    l2_norm: bool,
) -> Result<(), TpuLowerError> {
    let (c, d) = (src_v.shape[0], src_v.shape[1]);
    let cd_vty = format_mlir_vector(&[c, d], ScalarDType::F32);
    let c_vty = format_mlir_vector(&[c], ScalarDType::F32);

    let x = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "qkr_x")?;
    let x2 = next_ssa("qkr_x2");
    let zc = next_ssa("qkr_zc");
    let mut stat = next_ssa("qkr_sum");
    let _ = writeln!(out, "{indent}{x2} = arith.mulf {x}, {x} : {cd_vty}");
    let _ = writeln!(out, "{indent}{zc} = arith.constant dense<0.0> : {c_vty}");
    let _ = writeln!(out, "{indent}{stat} = vector.multi_reduction <add>, {x2}, {zc} [1] : {cd_vty} to {c_vty}");
    if !l2_norm {
        let inv_d_bits = (1.0f32 / (d as f32)).to_bits();
        let ids = next_ssa("qkr_ids");
        let idv = next_ssa("qkr_idv");
        let mean = next_ssa("qkr_mn");
        let _ = writeln!(out, "{indent}{ids} = arith.constant 0x{inv_d_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{idv} = vector.broadcast {ids} : f32 to {c_vty}");
        let _ = writeln!(out, "{indent}{mean} = arith.mulf {stat}, {idv} : {c_vty}");
        stat = mean;
    }
    let eps_s = next_ssa("qkr_es");
    let eps_v = next_ssa("qkr_ev");
    let st_e = next_ssa("qkr_se");
    let inv = next_ssa("qkr_inv");
    let _ = writeln!(out, "{indent}{eps_s} = arith.constant 0x{eps_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{eps_v} = vector.broadcast {eps_s} : f32 to {c_vty}");
    let _ = writeln!(out, "{indent}{st_e} = arith.addf {stat}, {eps_v} : {c_vty}");
    let _ = writeln!(out, "{indent}{inv} = math.rsqrt {st_e} : {c_vty}");
    let inv2d = broadcast_row_to_2d_f32(out, indent, next_ssa, &inv, c, d, "qkr_i");
    let mut y = next_ssa("qkr_nrm");
    let _ = writeln!(out, "{indent}{y} = arith.mulf {x}, {inv2d} : {cd_vty}");

    if let (Some((cv, cloc)), Some((sv, sloc))) = (cos_v, sin_v) {
        let half = d / 2;
        let ch_vty = format_mlir_vector(&[c, half], ScalarDType::F32);
        let cos_f = emit_tpu_load_f32_vec(out, indent, next_ssa, cv, cloc, "qkr_cs")?;
        let sin_f = emit_tpu_load_f32_vec(out, indent, next_ssa, sv, sloc, "qkr_sn")?;
        let x0 = next_ssa("qkr_x0");
        let x1 = next_ssa("qkr_x1");
        let a0 = next_ssa("qkr_a0");
        let b0 = next_ssa("qkr_b0");
        let r0 = next_ssa("qkr_r0");
        let a1 = next_ssa("qkr_a1");
        let b1 = next_ssa("qkr_b1");
        let r1 = next_ssa("qkr_r1");
        let p0 = next_ssa("qkr_p0");
        let p1 = next_ssa("qkr_p1");
        let _ = writeln!(out, "{indent}{x0} = vector.extract_strided_slice {y} {{offsets = [0, 0], sizes = [{c}, {half}], strides = [1, 1]}} : {cd_vty} to {ch_vty}");
        let _ = writeln!(out, "{indent}{x1} = vector.extract_strided_slice {y} {{offsets = [0, {half}], sizes = [{c}, {half}], strides = [1, 1]}} : {cd_vty} to {ch_vty}");
        let _ = writeln!(out, "{indent}{a0} = arith.mulf {x0}, {cos_f} : {ch_vty}");
        let _ = writeln!(out, "{indent}{b0} = arith.mulf {x1}, {sin_f} : {ch_vty}");
        let _ = writeln!(out, "{indent}{r0} = arith.subf {a0}, {b0} : {ch_vty}");
        let _ = writeln!(out, "{indent}{a1} = arith.mulf {x1}, {cos_f} : {ch_vty}");
        let _ = writeln!(out, "{indent}{b1} = arith.mulf {x0}, {sin_f} : {ch_vty}");
        let _ = writeln!(out, "{indent}{r1} = arith.addf {a1}, {b1} : {ch_vty}");
        let _ = writeln!(out, "{indent}{p0} = vector.insert_strided_slice {r0}, {y} {{offsets = [0, 0], strides = [1, 1]}} : {ch_vty} into {cd_vty}");
        let _ = writeln!(out, "{indent}{p1} = vector.insert_strided_slice {r1}, {p0} {{offsets = [0, {half}], strides = [1, 1]}} : {ch_vty} into {cd_vty}");
        y = p1;
    }
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, y, "qkr_cvt")
}
