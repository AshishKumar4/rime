//! Mosaic TPU MLIR emitters for 12-point BHSD FlashAttention forward & backward reductions
//! (`OnlineSoftmax`, `PullbackOutput::Dot`, `PullbackOutput::Gradient`, `FlashSoftmaxFinalize`,
//! `SinkPullback`), sharing ONE logit/mask/softcap/causal/window/segment-id builder.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use rime_schedule::ir::{BufferId, ScalarDType, TensorView};
use rime_schedule::tile_graph::{AttentionScoreConfig, TiledProgramReport, ViewTileMap};

use crate::layout::format_mlir_vector;
use crate::mlir::{
    TpuLowerError, emit_tpu_axis_offset, emit_tpu_load_f32_vec, emit_tpu_load_i32_vec,
    emit_tpu_store_f32_vec, is_smem_scalar_view,
};

pub(crate) struct TpuCoordCtx<'a> {
    pub tile_map_by_id: &'a BTreeMap<BufferId, &'a ViewTileMap>,
    pub tiled_report: &'a TiledProgramReport,
    pub grid_coords: &'a [String; 3],
    pub loop_ivs: &'a [(String, u64)],
}

pub(crate) struct TpuScoreInputs<'a> {
    pub mask_v: Option<(&'a TensorView, &'a (String, String))>,
    pub bias_v: Option<(&'a TensorView, &'a (String, String))>,
    pub q_seg_v: Option<(&'a TensorView, &'a (String, String))>,
    pub kv_seg_v: Option<(&'a TensorView, &'a (String, String))>,
    pub q_start_v: Option<(&'a TensorView, &'a (String, String))>,
    pub scale_bits: u32,
    pub kv_bounds_from: Option<(BufferId, usize)>,
    pub score_cfg: AttentionScoreConfig,
}

pub(crate) struct TpuGradientViews<'a> {
    pub d: (&'a TensorView, &'a (String, String)),
    pub p: (&'a TensorView, &'a (String, String)),
    pub d_out: Option<(&'a TensorView, &'a (String, String))>,
    pub dbias: Option<(&'a TensorView, &'a (String, String))>,
}

/// Emits N-D (`1D` or `2D`) global tile coordinates `origin + iota(iota_dim)` as `vector<...xi32>`
/// via hardware-native `tpu.iota` (2D) or inline constant (1D), returning `(coords_i32, global_dim)`.
#[allow(clippy::too_many_arguments)]
fn emit_global_axis_coords_nd_i32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    vid: BufferId,
    axis: usize,
    shape: &[u64],
    iota_dim: usize,
) -> Result<(String, u64), TpuLowerError> {
    let origin_i32 = if let Some(&tm) = ctx.tile_map_by_id.get(&vid) {
        emit_tpu_axis_offset(out, indent, next_ssa, vid, tm, axis, ctx.grid_coords, ctx.loop_ivs)?
    } else {
        "%c0_i32".to_string()
    };
    let gdim = ctx
        .tiled_report
        .global_shapes
        .get(&vid)
        .and_then(|s| s.get(axis).copied())
        .unwrap_or(shape[iota_dim]);
    let vty = format_mlir_vector(shape, ScalarDType::I32);
    let iota = crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, shape, iota_dim, "cgio");
    let coords = if origin_i32 == "%c0_i32" {
        iota
    } else {
        let orig_v = next_ssa("cgorig");
        let sum = next_ssa("cgpos");
        let _ = writeln!(out, "{indent}{orig_v} = vector.broadcast {origin_i32} : i32 to {vty}");
        let _ = writeln!(out, "{indent}{sum} = arith.addi {orig_v}, {iota} : {vty}");
        sum
    };
    Ok((coords, gdim))
}

/// Emits a 1D `vector<len x i32>` containing global coordinates `origin + [0, 1, ..., len - 1]`.
fn emit_global_axis_coords_i32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    vid: BufferId,
    axis: usize,
    len: u64,
) -> Result<(String, u64), TpuLowerError> {
    emit_global_axis_coords_nd_i32(out, indent, next_ssa, ctx, vid, axis, &[len], 0)
}

/// Emits 2D global tile coordinates `origin + iota(dim)` directly as `vector<m x n x i32>`.
#[allow(clippy::too_many_arguments)]
fn emit_global_axis_coords_2d_i32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    vid: BufferId,
    axis: usize,
    (m, n): (u64, u64),
    dim: usize,
) -> Result<(String, u64), TpuLowerError> {
    emit_global_axis_coords_nd_i32(out, indent, next_ssa, ctx, vid, axis, &[m, n], dim)
}

/// Emits 1D `vector<m x i1>` in-bounds mask `q_global < Sq` when `q_bounds_from` has a ragged tail.
fn emit_q_in_bounds_1d(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    q_bounds_from: Option<(BufferId, usize)>,
    m: u64,
) -> Result<Option<String>, TpuLowerError> {
    let Some((qv, qa)) = q_bounds_from else {
        return Ok(None);
    };
    let gdim = ctx
        .tiled_report
        .global_shapes
        .get(&qv)
        .and_then(|s| s.get(qa).copied())
        .unwrap_or(m);
    if gdim >= m && gdim.is_multiple_of(m) {
        return Ok(None);
    }
    let (q_pos, _) = emit_global_axis_coords_i32(out, indent, next_ssa, ctx, qv, qa, m)?;
    let lim_i32 = i32::try_from(gdim)
        .map_err(|_| TpuLowerError::Lower(format!("q global dim {gdim} exceeds i32")))?;
    let i32_vty = format!("vector<{m}xi32>");
    let lim_v = next_ssa("qlim");
    let ok = next_ssa("qok");
    let _ = writeln!(out, "{indent}{lim_v} = arith.constant dense<{lim_i32}> : {i32_vty}");
    let _ = writeln!(out, "{indent}{ok} = arith.cmpi slt, {q_pos}, {lim_v} : {i32_vty}");
    Ok(Some(ok))
}

/// Loads a `[1]` SMEM scalar or `[m]` VMEM vector of F32 values and returns a `vector<m x f32>`.
fn emit_load_row_or_scalar_f32(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    v: &TensorView,
    loc: &(String, String),
    m: u64,
    tag: &str,
) -> Result<String, TpuLowerError> {
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    if is_smem_scalar_view(v) {
        let s = next_ssa(tag);
        let b = next_ssa("sk_bc");
        let _ = writeln!(out, "{indent}{s} = memref.load {}[%c0] : {}", loc.0, loc.1);
        let _ = writeln!(out, "{indent}{b} = vector.broadcast {s} : f32 to {m_vty}");
        Ok(b)
    } else {
        emit_tpu_load_f32_vec(out, indent, next_ssa, v, loc, tag)
    }
}

struct EvaluatedScores {
    logits: String,
    valid: String,
    tanh_val: Option<String>,
    sc_v: String,
    ninf_2d: String,
    zero_2d: String,
}

/// Shared score evaluation for `OnlineSoftmax`, `PullbackOutput::Dot`, and `PullbackOutput::Gradient`:
/// 1. `s_scaled = S * scale`
/// 2. Optional softcap: `t = tanh(s_scaled / cap); s_cap = cap * t` (applied BEFORE bias & mask)
/// 3. Optional additive bias: `logits = s_cap + bias`
/// 4. Exact visibility mask `valid`: `(logits > -inf)` AND optional dense mask (`Bool`/`I8`/`F32`)
///    AND optional ragged `q < Sq` / `k < Skv` AND optional causal (`k <= q_start + q`) AND
///    optional sliding window (`window_left`, `window_right`) AND optional segment IDs
///    (`q_seg != 0 && q_seg == kv_seg`, excluding doc-0 queries completely).
#[allow(clippy::too_many_arguments)]
fn emit_tpu_attention_logits_and_valid(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    s_f32: &str,
    m: u64,
    n: u64,
    inputs: &TpuScoreInputs<'_>,
) -> Result<EvaluatedScores, TpuLowerError> {
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let mask_vty = format!("vector<{m}x{n}xi1>");
    let i32_m_vty = format!("vector<{m}xi32>");
    let i32_m1_vty = format!("vector<{m}x1xi32>");
    let i32_n_vty = format!("vector<{n}xi32>");
    let i32_2d_vty = format!("vector<{m}x{n}xi32>");

    let sc_s = next_ssa("sc_s");
    let sc_v = next_ssa("sc_v");
    let mut logits = next_ssa("s_sc");
    let _ = writeln!(out, "{indent}{sc_s} = arith.constant 0x{:08X} : f32", inputs.scale_bits);
    let _ = writeln!(out, "{indent}{sc_v} = vector.broadcast {sc_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{logits} = arith.mulf {s_f32}, {sc_v} : {s_vty}");

    let tanh_val = if inputs.score_cfg.softcap_bits != 0 {
        let cap = f32::from_bits(inputs.score_cfg.softcap_bits);
        let inv_cap_bits = (1.0f32 / cap).to_bits();
        let ic_s = next_ssa("cap_is");
        let ic_v = next_ssa("cap_iv");
        let cap_s = next_ssa("cap_s");
        let cap_v = next_ssa("cap_v");
        let arg = next_ssa("cap_arg");
        let th = next_ssa("cap_th");
        let capped = next_ssa("s_cap");
        let _ = writeln!(out, "{indent}{ic_s} = arith.constant 0x{inv_cap_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{ic_v} = vector.broadcast {ic_s} : f32 to {s_vty}");
        let _ = writeln!(out, "{indent}{arg} = arith.mulf {logits}, {ic_v} : {s_vty}");
        let _ = writeln!(out, "{indent}{th} = math.tanh {arg} : {s_vty}");
        let _ = writeln!(out, "{indent}{cap_s} = arith.constant 0x{:08X} : f32", inputs.score_cfg.softcap_bits);
        let _ = writeln!(out, "{indent}{cap_v} = vector.broadcast {cap_s} : f32 to {s_vty}");
        let _ = writeln!(out, "{indent}{capped} = arith.mulf {th}, {cap_v} : {s_vty}");
        logits = capped;
        Some(th)
    } else {
        None
    };

    if let Some((bv, bloc)) = inputs.bias_v {
        let b_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, bv, bloc, "at_bias")?;
        let added = next_ssa("s_logb");
        let _ = writeln!(out, "{indent}{added} = arith.addf {logits}, {b_f32} : {s_vty}");
        logits = added;
    }

    let ninf_s = next_ssa("ninf_s");
    let ninf_2d = next_ssa("ninf_2d");
    let zero_2d = next_ssa("zero_2d");
    let mut valid = next_ssa("at_vld");
    let _ = writeln!(out, "{indent}{ninf_s} = arith.constant 0xFF800000 : f32");
    let _ = writeln!(out, "{indent}{ninf_2d} = vector.broadcast {ninf_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{zero_2d} = arith.constant dense<0.0> : {s_vty}");
    let _ = writeln!(out, "{indent}{valid} = arith.cmpf ogt, {logits}, {ninf_2d} : {s_vty}");

    let mut and_mask = |out: &mut String, next_ssa: &mut dyn FnMut(&str) -> String, cond: &str| {
        let next = next_ssa("at_vld");
        let _ = writeln!(out, "{indent}{next} = arith.andi {valid}, {cond} : {mask_vty}");
        valid = next;
    };

    if let Some((mv, mloc)) = inputs.mask_v {
        match mv.dtype {
            ScalarDType::I8 => {
                let m_vty = format_mlir_vector(&[m, n], ScalarDType::I8);
                let raw = next_ssa("at_m8");
                let z8 = next_ssa("at_z8");
                let ok = next_ssa("at_mok");
                let _ = writeln!(out, "{indent}{raw} = vector.load {}[%c0, %c0] : {}, {m_vty}", mloc.0, mloc.1);
                let _ = writeln!(out, "{indent}{z8} = arith.constant dense<0> : {m_vty}");
                let _ = writeln!(out, "{indent}{ok} = arith.cmpi ne, {raw}, {z8} : {m_vty}");
                and_mask(out, next_ssa, &ok);
            }
            ScalarDType::Bool | ScalarDType::I32 | ScalarDType::U32 => {
                let m_vty = format_mlir_vector(&[m, n], ScalarDType::I32);
                let raw = next_ssa("at_m32");
                let z32 = next_ssa("at_z32");
                let ok = next_ssa("at_mok");
                let _ = writeln!(out, "{indent}{raw} = vector.load {}[%c0, %c0] : {}, {m_vty}", mloc.0, mloc.1);
                let _ = writeln!(out, "{indent}{z32} = arith.constant dense<0> : {m_vty}");
                let _ = writeln!(out, "{indent}{ok} = arith.cmpi ne, {raw}, {z32} : {m_vty}");
                and_mask(out, next_ssa, &ok);
            }
            _ => {
                let m_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, mv, mloc, "at_msk")?;
                let ok = next_ssa("at_mok");
                let _ = writeln!(out, "{indent}{ok} = arith.cmpf ogt, {m_f32}, {zero_2d} : {s_vty}");
                and_mask(out, next_ssa, &ok);
            }
        }
    }

    let need_pos = inputs.score_cfg.causal
        || inputs.score_cfg.window_left.is_some()
        || inputs.score_cfg.window_right.is_some();

    let mut q_coords_2d: Option<(String, u64)> = None;
    if let Some((qv, qa)) = inputs.score_cfg.q_bounds_from {
        let gdim = ctx
            .tiled_report
            .global_shapes
            .get(&qv)
            .and_then(|s| s.get(qa).copied())
            .unwrap_or(m);
        if need_pos || gdim < m || !gdim.is_multiple_of(m) {
            let (q2, gd) = emit_global_axis_coords_2d_i32(out, indent, next_ssa, ctx, qv, qa, (m, n), 0)?;
            if gd < m || !gd.is_multiple_of(m) {
                let lim = i32::try_from(gd)
                    .map_err(|_| TpuLowerError::Lower(format!("Sq {gd} exceeds i32")))?;
                let lim_v = next_ssa("qlim");
                let ok2 = next_ssa("qok2");
                let _ = writeln!(out, "{indent}{lim_v} = arith.constant dense<{lim}> : {i32_2d_vty}");
                let _ = writeln!(out, "{indent}{ok2} = arith.cmpi slt, {q2}, {lim_v} : {i32_2d_vty}");
                and_mask(out, next_ssa, &ok2);
            }
            q_coords_2d = Some((q2, gd));
        }
    }

    let mut k_coords_2d: Option<(String, u64)> = None;
    if let Some((kv, ka)) = inputs.kv_bounds_from {
        let gdim = ctx
            .tiled_report
            .global_shapes
            .get(&kv)
            .and_then(|s| s.get(ka).copied())
            .unwrap_or(n);
        if need_pos || gdim < n || !gdim.is_multiple_of(n) {
            let (k2, gd) = emit_global_axis_coords_2d_i32(out, indent, next_ssa, ctx, kv, ka, (m, n), 1)?;
            if gd < n || !gd.is_multiple_of(n) {
                let lim = i32::try_from(gd)
                    .map_err(|_| TpuLowerError::Lower(format!("Skv {gd} exceeds i32")))?;
                let lim_v = next_ssa("klim");
                let ok2 = next_ssa("kok2");
                let _ = writeln!(out, "{indent}{lim_v} = arith.constant dense<{lim}> : {i32_2d_vty}");
                let _ = writeln!(out, "{indent}{ok2} = arith.cmpi slt, {k2}, {lim_v} : {i32_2d_vty}");
                and_mask(out, next_ssa, &ok2);
            }
            k_coords_2d = Some((k2, gd));
        }
    }

    if need_pos {
        let mut q2d = match q_coords_2d {
            Some((q2, _)) => q2,
            None => crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, &[m, n], 0, "qio2"),
        };
        if let Some((qsv, qsloc)) = inputs.q_start_v {
            let qoff = emit_tpu_load_i32_vec(out, indent, next_ssa, qsv, qsloc, m, "qs_v");
            let qoff1 = next_ssa("qso1");
            let qoff2 = next_ssa("qso2");
            let shifted = next_ssa("qpos2");
            let _ = writeln!(out, "{indent}{qoff1} = vector.shape_cast {qoff} : {i32_m_vty} to {i32_m1_vty}");
            let _ = writeln!(out, "{indent}{qoff2} = vector.broadcast {qoff1} : {i32_m1_vty} to {i32_2d_vty}");
            let _ = writeln!(out, "{indent}{shifted} = arith.addi {q2d}, {qoff2} : {i32_2d_vty}");
            q2d = shifted;
        }
        let k2d = match k_coords_2d {
            Some((k2, _)) => k2,
            None => crate::layout::emit_tpu_iota_i32(out, indent, next_ssa, &[m, n], 1, "kio2"),
        };

        if inputs.score_cfg.causal {
            let cm = next_ssa("c_ok");
            let _ = writeln!(out, "{indent}{cm} = arith.cmpi sle, {k2d}, {q2d} : {i32_2d_vty}");
            and_mask(out, next_ssa, &cm);
        }
        if let Some(wl) = inputs.score_cfg.window_left {
            let wv = next_ssa("wl_v");
            let lo = next_ssa("wl_lo");
            let wm = next_ssa("wl_ok");
            let _ = writeln!(out, "{indent}{wv} = arith.constant dense<{wl}> : {i32_2d_vty}");
            let _ = writeln!(out, "{indent}{lo} = arith.subi {q2d}, {wv} : {i32_2d_vty}");
            let _ = writeln!(out, "{indent}{wm} = arith.cmpi sge, {k2d}, {lo} : {i32_2d_vty}");
            and_mask(out, next_ssa, &wm);
        }
        if let Some(wr) = inputs.score_cfg.window_right {
            let wv = next_ssa("wr_v");
            let hi = next_ssa("wr_hi");
            let wm = next_ssa("wr_ok");
            let _ = writeln!(out, "{indent}{wv} = arith.constant dense<{wr}> : {i32_2d_vty}");
            let _ = writeln!(out, "{indent}{hi} = arith.addi {q2d}, {wv} : {i32_2d_vty}");
            let _ = writeln!(out, "{indent}{wm} = arith.cmpi sle, {k2d}, {hi} : {i32_2d_vty}");
            and_mask(out, next_ssa, &wm);
        }
    }

    if let (Some((qsv, qsloc)), Some((kvsv, kvsloc))) = (inputs.q_seg_v, inputs.kv_seg_v) {
        let qs = emit_tpu_load_i32_vec(out, indent, next_ssa, qsv, qsloc, m, "qseg");
        let kvs = emit_tpu_load_i32_vec(out, indent, next_ssa, kvsv, kvsloc, n, "kvseg");
        let qs1 = next_ssa("qseg1");
        let qs2 = next_ssa("qseg2");
        let kvs2 = next_ssa("kvseg2");
        let z2 = next_ssa("seg_z");
        let qnz = next_ssa("qseg_nz");
        let eq = next_ssa("seg_eq");
        let dok = next_ssa("doc_ok");
        let _ = writeln!(out, "{indent}{qs1} = vector.shape_cast {qs} : {i32_m_vty} to {i32_m1_vty}");
        let _ = writeln!(out, "{indent}{qs2} = vector.broadcast {qs1} : {i32_m1_vty} to {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{kvs2} = vector.broadcast {kvs} : {i32_n_vty} to {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{z2} = arith.constant dense<0> : {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{qnz} = arith.cmpi ne, {qs2}, {z2} : {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{eq} = arith.cmpi eq, {qs2}, {kvs2} : {i32_2d_vty}");
        let _ = writeln!(out, "{indent}{dok} = arith.andi {qnz}, {eq} : {mask_vty}");
        and_mask(out, next_ssa, &dok);
    }

    Ok(EvaluatedScores { logits, valid, tanh_val, sc_v, ninf_2d, zero_2d })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_online_softmax(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    src_v: &TensorView,
    dst_v: &TensorView,
    p_v: &TensorView,
    l_v: &TensorView,
    acc_v: Option<&TensorView>,
    score_inputs: &TpuScoreInputs<'_>,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    p_loc: &(String, String),
    l_loc: &(String, String),
    acc_loc: Option<&(String, String)>,
    active_iv: Option<&str>,
) -> Result<(), TpuLowerError> {
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let m_i1_vty = format!("vector<{m}xi1>");
    let mask_vty = format!("vector<{m}x{n}xi1>");
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();

    let s_val = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "sm_s")?;
    let ev = emit_tpu_attention_logits_and_valid(out, indent, next_ssa, ctx, &s_val, m, n, score_inputs)?;

    let ninf_s = next_ssa("ninf_ms");
    let ninf_m = next_ssa("ninf_m");
    let zero_m = next_ssa("zero_m");
    let l2e_s = next_ssa("l2e_s");
    let l2e_m = next_ssa("l2e_m");
    let l2e_2d = next_ssa("l2e_2d");
    let _ = writeln!(out, "{indent}{ninf_s} = arith.constant 0xFF800000 : f32");
    let _ = writeln!(out, "{indent}{ninf_m} = vector.broadcast {ninf_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{zero_m} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{l2e_m} = vector.broadcast {l2e_s} : f32 to {m_vty}");
    let _ = writeln!(out, "{indent}{l2e_2d} = vector.broadcast {l2e_s} : f32 to {s_vty}");

    let s_for_max = next_ssa("s_mskd");
    let m_tile = next_ssa("m_tile");
    let _ = writeln!(
        out,
        "{indent}{s_for_max} = arith.select {}, {}, {} : {mask_vty}, {s_vty}",
        ev.valid, ev.logits, ev.ninf_2d
    );
    let _ = writeln!(
        out,
        "{indent}{m_tile} = vector.multi_reduction <maximumf>, {s_for_max}, {ninf_m} [1] : {s_vty} to {m_vty}"
    );

    let (is_first_opt, m_prev, l_prev) = if let Some(iv) = active_iv {
        let is_first = next_ssa("is_first");
        let _ = writeln!(out, "{indent}{is_first} = arith.cmpi eq, {iv}, %c0 : index");
        let m_old = emit_tpu_load_f32_vec(out, indent, next_ssa, dst_v, dst_loc, "m_old")?;
        let l_old = emit_tpu_load_f32_vec(out, indent, next_ssa, l_v, l_loc, "l_old")?;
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
        let a_next = if let Some(ref is_first) = is_first_opt {
            let a_old = emit_tpu_load_f32_vec(out, indent, next_ssa, av, aloc, "a_old")?;
            let a1 = next_ssa("al1");
            let a2d = next_ssa("al2d");
            let a_sc = next_ssa("a_sc");
            let a_sel = next_ssa("a_sel");
            let _ = writeln!(out, "{indent}{a1} = vector.shape_cast {alpha} : {m_vty} to {m1_vty}");
            let _ = writeln!(out, "{indent}{a2d} = vector.broadcast {a1} : {m1_vty} to {acc_f32_vty}");
            let _ = writeln!(out, "{indent}{a_sc} = arith.mulf {a_old}, {a2d} : {acc_f32_vty}");
            let _ = writeln!(out, "{indent}{a_sel} = arith.select {is_first}, {a_zero}, {a_sc} : {acc_f32_vty}");
            a_sel
        } else {
            a_zero
        };
        emit_tpu_store_f32_vec(out, indent, next_ssa, av, aloc, a_next, "a_cvt")?;
    }

    let m1 = next_ssa("m1");
    let m2d = next_ssa("m2d");
    let p_sub = next_ssa("p_sub");
    let p_sdiff = next_ssa("p_sdiff");
    let p_l2 = next_ssa("p_l2");
    let p_raw = next_ssa("p_raw");
    let p_val = next_ssa("p_val");
    let l_new = next_ssa("l_new");
    let _ = writeln!(out, "{indent}{m1} = vector.shape_cast {m_new} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{m2d} = vector.broadcast {m1} : {m1_vty} to {s_vty}");
    let _ = writeln!(out, "{indent}{p_sub} = arith.subf {}, {m2d} : {s_vty}", ev.logits);
    let _ = writeln!(out, "{indent}{p_sdiff} = arith.select {}, {p_sub}, {} : {mask_vty}, {s_vty}", ev.valid, ev.zero_2d);
    let _ = writeln!(out, "{indent}{p_l2} = arith.mulf {p_sdiff}, {l2e_2d} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_raw} = math.exp2 {p_l2} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_val} = arith.select {}, {p_raw}, {} : {mask_vty}, {s_vty}", ev.valid, ev.zero_2d);
    let _ = writeln!(
        out,
        "{indent}{l_new} = vector.multi_reduction <add>, {p_val}, {l_scaled} [1] : {s_vty} to {m_vty}"
    );

    emit_tpu_store_f32_vec(out, indent, next_ssa, p_v, p_loc, p_val, "p_cvt")?;
    emit_tpu_store_f32_vec(out, indent, next_ssa, dst_v, dst_loc, m_new, "m_cvt")?;
    emit_tpu_store_f32_vec(out, indent, next_ssa, l_v, l_loc, l_new, "l_cvt")?;
    Ok(())
}

/// Post-KV-loop FlashAttention forward finalization: folds optional finite `sinks` strictly on
/// rows that saw at least one key (`l_keys > 0`), normalizes `O = acc * (alpha_k / l_final)`,
/// writes `LSE = m_final + log2(l_final) * ln(2)`, and forces `O = 0, LSE = -inf` on empty,
/// doc-0, or out-of-bounds rows with zero NaNs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_flash_softmax_finalize(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    acc_v: &TensorView,
    o_v: &TensorView,
    m_v: &TensorView,
    l_v: &TensorView,
    lse_v: &TensorView,
    sinks_v: Option<(&TensorView, &(String, String))>,
    q_bounds_from: Option<(BufferId, usize)>,
    lse_log2: bool,
    acc_loc: &(String, String),
    o_loc: &(String, String),
    m_loc: &(String, String),
    l_loc: &(String, String),
    lse_loc: &(String, String),
    tail: Option<(&TensorView, &(String, String))>,
) -> Result<(), TpuLowerError> {
    let (m, d) = (acc_v.shape[0], acc_v.shape[1]);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let o_f32_vty = format_mlir_vector(&[m, d], ScalarDType::F32);
    let m_i1_vty = format!("vector<{m}xi1>");
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
    let ln2_bits = std::f32::consts::LN_2.to_bits();

    let acc_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, acc_v, acc_loc, "fn_acc")?;
    let m_keys = emit_tpu_load_f32_vec(out, indent, next_ssa, m_v, m_loc, "fn_m")?;
    let l_keys = emit_tpu_load_f32_vec(out, indent, next_ssa, l_v, l_loc, "fn_l")?;

    let z_m = next_ssa("fn_zm");
    let one_m = next_ssa("fn_1m");
    let ninf_s = next_ssa("fn_nis");
    let ninf_m = next_ssa("fn_nim");
    let _ = writeln!(out, "{indent}{z_m} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{one_m} = arith.constant dense<1.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{ninf_s} = arith.constant 0xFF800000 : f32");
    let _ = writeln!(out, "{indent}{ninf_m} = vector.broadcast {ninf_s} : f32 to {m_vty}");

    let mut has_key = next_ssa("fn_hk");
    let _ = writeln!(out, "{indent}{has_key} = arith.cmpf ogt, {l_keys}, {z_m} : {m_vty}");
    if let Some(qok) = emit_q_in_bounds_1d(out, indent, next_ssa, ctx, q_bounds_from, m)? {
        let hk2 = next_ssa("fn_hkq");
        let _ = writeln!(out, "{indent}{hk2} = arith.andi {has_key}, {qok} : {m_i1_vty}");
        has_key = hk2;
    }

    let (m_final, alpha_k, l_final) = if let Some((sv, sloc)) = sinks_v {
        let sk_v = emit_load_row_or_scalar_f32(out, indent, next_ssa, sv, sloc, m, "fn_sk")?;
        let pinf_s = next_ssa("fn_pis");
        let pinf_m = next_ssa("fn_pim");
        let sk_abs = next_ssa("fn_ska");
        let sk_fin = next_ssa("fn_skf");
        let use_sk = next_ssa("fn_usk");
        let sk_safe = next_ssa("fn_sks");
        let m_mx = next_ssa("fn_mmx");
        let m_fin = next_ssa("fn_mf");
        let l2e_s = next_ssa("fn_l2s");
        let l2e_m = next_ssa("fn_l2m");
        let eq_k = next_ssa("fn_eqk");
        let dk = next_ssa("fn_dk");
        let dk_s = next_ssa("fn_dks");
        let dk_l2 = next_ssa("fn_dkl2");
        let ak_raw = next_ssa("fn_akr");
        let ak = next_ssa("fn_ak");
        let eq_s = next_ssa("fn_eqs");
        let ds = next_ssa("fn_ds");
        let ds_s = next_ssa("fn_dss");
        let ds_l2 = next_ssa("fn_dsl2");
        let as_raw = next_ssa("fn_asr");
        let as_v = next_ssa("fn_as");
        let lk_sc = next_ssa("fn_lksc");
        let l_sum = next_ssa("fn_lsum");
        let l_fin = next_ssa("fn_lf");
        let _ = writeln!(out, "{indent}{pinf_s} = arith.constant 0x7F800000 : f32");
        let _ = writeln!(out, "{indent}{pinf_m} = vector.broadcast {pinf_s} : f32 to {m_vty}");
        let _ = writeln!(out, "{indent}{sk_abs} = math.absf {sk_v} : {m_vty}");
        let _ = writeln!(out, "{indent}{sk_fin} = arith.cmpf olt, {sk_abs}, {pinf_m} : {m_vty}");
        let _ = writeln!(out, "{indent}{use_sk} = arith.andi {has_key}, {sk_fin} : {m_i1_vty}");
        let _ = writeln!(out, "{indent}{sk_safe} = arith.select {use_sk}, {sk_v}, {ninf_m} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{m_mx} = arith.maximumf {m_keys}, {sk_safe} : {m_vty}");
        let _ = writeln!(out, "{indent}{m_fin} = arith.select {use_sk}, {m_mx}, {m_keys} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{l2e_m} = vector.broadcast {l2e_s} : f32 to {m_vty}");
        let _ = writeln!(out, "{indent}{eq_k} = arith.cmpf oeq, {m_keys}, {m_fin} : {m_vty}");
        let _ = writeln!(out, "{indent}{dk} = arith.subf {m_keys}, {m_fin} : {m_vty}");
        let _ = writeln!(out, "{indent}{dk_s} = arith.select {eq_k}, {z_m}, {dk} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{dk_l2} = arith.mulf {dk_s}, {l2e_m} : {m_vty}");
        let _ = writeln!(out, "{indent}{ak_raw} = math.exp2 {dk_l2} : {m_vty}");
        let _ = writeln!(out, "{indent}{ak} = arith.select {use_sk}, {ak_raw}, {one_m} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{eq_s} = arith.cmpf oeq, {sk_safe}, {m_fin} : {m_vty}");
        let _ = writeln!(out, "{indent}{ds} = arith.subf {sk_safe}, {m_fin} : {m_vty}");
        let _ = writeln!(out, "{indent}{ds_s} = arith.select {eq_s}, {z_m}, {ds} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{ds_l2} = arith.mulf {ds_s}, {l2e_m} : {m_vty}");
        let _ = writeln!(out, "{indent}{as_raw} = math.exp2 {ds_l2} : {m_vty}");
        let _ = writeln!(out, "{indent}{as_v} = arith.select {use_sk}, {as_raw}, {z_m} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{lk_sc} = arith.mulf {l_keys}, {ak} : {m_vty}");
        let _ = writeln!(out, "{indent}{l_sum} = arith.addf {lk_sc}, {as_v} : {m_vty}");
        let _ = writeln!(out, "{indent}{l_fin} = arith.select {use_sk}, {l_sum}, {l_keys} : {m_i1_vty}, {m_vty}");
        (m_fin, ak, l_fin)
    } else {
        (m_keys, one_m.clone(), l_keys)
    };

    let l_safe = next_ssa("fn_ls");
    let scale_raw = next_ssa("fn_sr");
    let scale_o = next_ssa("fn_so");
    let scale1 = next_ssa("fn_s1");
    let scale2d = next_ssa("fn_s2d");
    let o_val = next_ssa("fn_o");
    let log2_l = next_ssa("fn_lg2");
    let ln2_s = next_ssa("fn_ln2s");
    let ln2_m = next_ssa("fn_ln2m");
    let ln_l = next_ssa("fn_lnl");
    let lse_raw = next_ssa("fn_lser");
    let lse_val = next_ssa("fn_lse");
    let _ = writeln!(out, "{indent}{l_safe} = arith.select {has_key}, {l_final}, {one_m} : {m_i1_vty}, {m_vty}");
    let _ = writeln!(out, "{indent}{scale_raw} = arith.divf {alpha_k}, {l_safe} : {m_vty}");
    let _ = writeln!(out, "{indent}{scale_o} = arith.select {has_key}, {scale_raw}, {z_m} : {m_i1_vty}, {m_vty}");
    let _ = writeln!(out, "{indent}{scale1} = vector.shape_cast {scale_o} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{scale2d} = vector.broadcast {scale1} : {m1_vty} to {o_f32_vty}");
    let _ = writeln!(out, "{indent}{o_val} = arith.mulf {acc_f32}, {scale2d} : {o_f32_vty}");
    let _ = writeln!(out, "{indent}{log2_l} = math.log2 {l_safe} : {m_vty}");
    let m_l2 = next_ssa("fn_ml2");
    if lse_log2 {
        let l2e_s = next_ssa("fn_fl2s");
        let l2e_m = next_ssa("fn_fl2m");
        let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{l2e_m} = vector.broadcast {l2e_s} : f32 to {m_vty}");
        let _ = writeln!(out, "{indent}{m_l2} = arith.mulf {m_final}, {l2e_m} : {m_vty}");
        let _ = writeln!(out, "{indent}{lse_raw} = arith.addf {m_l2}, {log2_l} : {m_vty}");
    } else {
        let _ = writeln!(out, "{indent}{ln2_s} = arith.constant 0x{ln2_bits:08X} : f32");
        let _ = writeln!(out, "{indent}{ln2_m} = vector.broadcast {ln2_s} : f32 to {m_vty}");
        let _ = writeln!(out, "{indent}{ln_l} = arith.mulf {log2_l}, {ln2_m} : {m_vty}");
        let _ = writeln!(out, "{indent}{lse_raw} = arith.addf {m_final}, {ln_l} : {m_vty}");
    }
    let _ = writeln!(out, "{indent}{lse_val} = arith.select {has_key}, {lse_raw}, {ninf_m} : {m_i1_vty}, {m_vty}");

    emit_tpu_store_f32_vec(out, indent, next_ssa, o_v, o_loc, o_val, "fn_ocvt")?;
    emit_tpu_store_f32_vec(out, indent, next_ssa, lse_v, lse_loc, lse_val, "fn_lcvt")?;
    if let Some((view, loc)) = tail {
        let (a, b) = if lse_log2 { (&m_l2, &log2_l) } else { (&m_final, &ln_l) };
        let mut sub = |x: &str, y: &str| {
            let r = next_ssa("fn_error");
            let _ = writeln!(out, "{indent}{r} = arith.subf {x}, {y} : {m_vty}");
            r
        };
        let bv = sub(&lse_raw, a);
        let av = sub(&lse_raw, &bv);
        let da = sub(a, &av);
        let db = sub(b, &bv);
        let lo = next_ssa("fn_lo");
        let valid_lo = next_ssa("fn_valid_lo");
        let _ = writeln!(out, "{indent}{lo} = arith.addf {da}, {db} : {m_vty}");
        let _ = writeln!(out, "{indent}{valid_lo} = arith.select {has_key}, {lo}, {z_m} : {m_i1_vty}, {m_vty}");
        emit_tpu_store_f32_vec(out, indent, next_ssa, view, loc, valid_lo, "fn_tail")?;
    }
    Ok(())
}

/// Between Pass 1 and Pass 2 in FlashAttention backward: folds finite `sinks` into
/// `vis_total = vis_keys + sink_ok` (preventing 1 key + 1 sink from triggering the singleton
/// zero-gradient shortcut) and emits `dSinks = -P_sink * D` (strictly `0.0` on empty/doc-0/OOB
/// rows and non-finite sinks; reduced into `[1]` SMEM for per-head sinks or `[M]` VMEM for
/// per-query sinks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_flash_softmax_sink_bwd(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    d_v: &TensorView,
    vis_total_v: &TensorView,
    lse_v: &TensorView,
    vis_keys_v: &TensorView,
    sinks_v: Option<(&TensorView, &(String, String))>,
    dsinks_v: Option<(&TensorView, &(String, String))>,
    q_bounds_from: Option<(BufferId, usize)>,
    lse_log2: bool,
    d_loc: &(String, String),
    vis_total_loc: &(String, String),
    lse_loc: &(String, String),
    vis_keys_loc: &(String, String),
) -> Result<(), TpuLowerError> {
    let m = d_v.shape[0];
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m_i1_vty = format!("vector<{m}xi1>");
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();

    let d_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, d_v, d_loc, "skb_d")?;
    let lse_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, lse_v, lse_loc, "skb_lse")?;
    let vis_keys = emit_tpu_load_f32_vec(out, indent, next_ssa, vis_keys_v, vis_keys_loc, "skb_vk")?;

    let z_m = next_ssa("skb_zm");
    let one_m = next_ssa("skb_1m");
    let pinf_s = next_ssa("skb_pis");
    let pinf_m = next_ssa("skb_pim");
    let _ = writeln!(out, "{indent}{z_m} = arith.constant dense<0.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{one_m} = arith.constant dense<1.0> : {m_vty}");
    let _ = writeln!(out, "{indent}{pinf_s} = arith.constant 0x7F800000 : f32");
    let _ = writeln!(out, "{indent}{pinf_m} = vector.broadcast {pinf_s} : f32 to {m_vty}");

    let lse_abs = next_ssa("skb_la");
    let lse_fin = next_ssa("skb_lf");
    let vk_pos = next_ssa("skb_vkp");
    let mut has_key = next_ssa("skb_hk");
    let _ = writeln!(out, "{indent}{lse_abs} = math.absf {lse_f32} : {m_vty}");
    let _ = writeln!(out, "{indent}{lse_fin} = arith.cmpf olt, {lse_abs}, {pinf_m} : {m_vty}");
    let _ = writeln!(out, "{indent}{vk_pos} = arith.cmpf ogt, {vis_keys}, {z_m} : {m_vty}");
    let _ = writeln!(out, "{indent}{has_key} = arith.andi {lse_fin}, {vk_pos} : {m_i1_vty}");
    if let Some(qok) = emit_q_in_bounds_1d(out, indent, next_ssa, ctx, q_bounds_from, m)? {
        let hk2 = next_ssa("skb_hkq");
        let _ = writeln!(out, "{indent}{hk2} = arith.andi {has_key}, {qok} : {m_i1_vty}");
        has_key = hk2;
    }

    let vis_total = if let Some((sv, sloc)) = sinks_v {
        let sk_v = emit_load_row_or_scalar_f32(out, indent, next_ssa, sv, sloc, m, "skb_sk")?;
        let sk_abs = next_ssa("skb_ska");
        let sk_fin = next_ssa("skb_skf");
        let sk_ok = next_ssa("skb_ok");
        let add1 = next_ssa("skb_a1");
        let vt = next_ssa("skb_vt");
        let _ = writeln!(out, "{indent}{sk_abs} = math.absf {sk_v} : {m_vty}");
        let _ = writeln!(out, "{indent}{sk_fin} = arith.cmpf olt, {sk_abs}, {pinf_m} : {m_vty}");
        let _ = writeln!(out, "{indent}{sk_ok} = arith.andi {has_key}, {sk_fin} : {m_i1_vty}");
        let _ = writeln!(out, "{indent}{add1} = arith.select {sk_ok}, {one_m}, {z_m} : {m_i1_vty}, {m_vty}");
        let _ = writeln!(out, "{indent}{vt} = arith.addf {vis_keys}, {add1} : {m_vty}");

        if let Some((dsv, dsloc)) = dsinks_v {
            let l2e_s = next_ssa("skb_l2s");
            let l2e_m = next_ssa("skb_l2m");
            let diff = next_ssa("skb_df");
            let sdiff = next_ssa("skb_sdf");
            let dl2 = next_ssa("skb_dl2");
            let praw = next_ssa("skb_pr");
            let psk = next_ssa("skb_p");
            let neg_d = next_ssa("skb_nd");
            let prod = next_ssa("skb_prd");
            let dsk_row = next_ssa("skb_dsk");
            let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
            let _ = writeln!(out, "{indent}{l2e_m} = vector.broadcast {l2e_s} : f32 to {m_vty}");
            if lse_log2 {
                let sk_l2 = next_ssa("skb_skl2");
                let _ = writeln!(out, "{indent}{sk_l2} = arith.mulf {sk_v}, {l2e_m} : {m_vty}");
                let _ = writeln!(out, "{indent}{diff} = arith.subf {sk_l2}, {lse_f32} : {m_vty}");
                let _ = writeln!(out, "{indent}{dl2} = arith.select {sk_ok}, {diff}, {z_m} : {m_i1_vty}, {m_vty}");
            } else {
                let _ = writeln!(out, "{indent}{diff} = arith.subf {sk_v}, {lse_f32} : {m_vty}");
                let _ = writeln!(out, "{indent}{sdiff} = arith.select {sk_ok}, {diff}, {z_m} : {m_i1_vty}, {m_vty}");
                let _ = writeln!(out, "{indent}{dl2} = arith.mulf {sdiff}, {l2e_m} : {m_vty}");
            }
            let _ = writeln!(out, "{indent}{praw} = math.exp2 {dl2} : {m_vty}");
            let _ = writeln!(out, "{indent}{psk} = arith.select {sk_ok}, {praw}, {z_m} : {m_i1_vty}, {m_vty}");
            let _ = writeln!(out, "{indent}{neg_d} = arith.negf {d_f32} : {m_vty}");
            let _ = writeln!(out, "{indent}{prod} = arith.mulf {psk}, {neg_d} : {m_vty}");
            let _ = writeln!(out, "{indent}{dsk_row} = arith.select {sk_ok}, {prod}, {z_m} : {m_i1_vty}, {m_vty}");
            if is_smem_scalar_view(dsv) {
                let sum_s = next_ssa("skb_sum");
                let _ = writeln!(out, "{indent}{sum_s} = vector.reduction <add>, {dsk_row} : {m_vty} into f32");
                let _ = writeln!(out, "{indent}memref.store {sum_s}, {}[%c0] : {}", dsloc.0, dsloc.1);
            } else {
                emit_tpu_store_f32_vec(out, indent, next_ssa, dsv, dsloc, dsk_row, "skb_cvt")?;
            }
        }
        vt
    } else {
        vis_keys
    };

    emit_tpu_store_f32_vec(out, indent, next_ssa, vis_total_v, vis_total_loc, vis_total, "skb_vcvt")?;
    Ok(())
}

/// Emits exact FP32 FlashAttention backward score kernel (`PullbackOutput::Dot` Pass 1 or
/// `PullbackOutput::Gradient` Pass 2) in OpenXLA Mosaic TPU MLIR: computes `D = sum_k P * dP` directly in
/// FP32, applies softcap derivative `(1 - tanh^2)` strictly to `d(QK^T)` (never `dBias`), emits
/// optional `dBias`, and guards non-finite LSE / masked / OOB / doc-0 entries so every gradient
/// stays strictly finite with bit-exact zero `dQ` on single-key rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tpu_softmax_bwd(
    out: &mut String,
    indent: &str,
    next_ssa: &mut dyn FnMut(&str) -> String,
    ctx: &TpuCoordCtx<'_>,
    src_v: &TensorView,
    dst_v: &TensorView,
    dp_v: &TensorView,
    lse_v: &TensorView,
    score_inputs: &TpuScoreInputs<'_>,
    vis_v: Option<(&TensorView, &(String, String))>,
    grad_views: Option<TpuGradientViews<'_>>,
    lse_log2: bool,
    src_loc: &(String, String),
    dst_loc: &(String, String),
    dp_loc: &(String, String),
    lse_loc: &(String, String),
    tail: Option<(&TensorView, &(String, String))>,
) -> Result<(), TpuLowerError> {
    let (m, n) = (src_v.shape[0], src_v.shape[1]);
    let s_vty = format_mlir_vector(&[m, n], ScalarDType::F32);
    let m_vty = format_mlir_vector(&[m], ScalarDType::F32);
    let m1_vty = format_mlir_vector(&[m, 1], ScalarDType::F32);
    let mask_vty = format!("vector<{m}x{n}xi1>");

    let s_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, src_v, src_loc, "sb_s")?;
    let dp_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, dp_v, dp_loc, "sb_dp")?;
    let lse_f32 = emit_tpu_load_f32_vec(out, indent, next_ssa, lse_v, lse_loc, "sb_lse")?;

    let ev = emit_tpu_attention_logits_and_valid(out, indent, next_ssa, ctx, &s_f32, m, n, score_inputs)?;
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
    let l2e_s = next_ssa("sb_l2e_s");
    let l2e_v = next_ssa("sb_l2e");
    let lse_1 = next_ssa("sb_lse1");
    let lse_2d = next_ssa("sb_lse2d");
    let lse_abs = next_ssa("sb_labs");
    let pinf_s = next_ssa("sb_pinf_s");
    let pinf_v = next_ssa("sb_pinf");
    let lse_fin = next_ssa("sb_lfin");
    let valid = next_ssa("sb_vld");
    let _ = writeln!(out, "{indent}{l2e_s} = arith.constant 0x{log2e_bits:08X} : f32");
    let _ = writeln!(out, "{indent}{l2e_v} = vector.broadcast {l2e_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{lse_1} = vector.shape_cast {lse_f32} : {m_vty} to {m1_vty}");
    let _ = writeln!(out, "{indent}{lse_2d} = vector.broadcast {lse_1} : {m1_vty} to {s_vty}");
    let _ = writeln!(out, "{indent}{lse_abs} = math.absf {lse_2d} : {s_vty}");
    let _ = writeln!(out, "{indent}{pinf_s} = arith.constant 0x7F800000 : f32");
    let _ = writeln!(out, "{indent}{pinf_v} = vector.broadcast {pinf_s} : f32 to {s_vty}");
    let _ = writeln!(out, "{indent}{lse_fin} = arith.cmpf olt, {lse_abs}, {pinf_v} : {s_vty}");
    let _ = writeln!(out, "{indent}{valid} = arith.andi {lse_fin}, {} : {mask_vty}", ev.valid);

    let diff = next_ssa("sb_diff");
    let safe_diff = next_ssa("sb_sdiff");
    let diff_l2 = next_ssa("sb_dl2");
    let raw_p = next_ssa("sb_rawp");
    let mut p_f32 = next_ssa("sb_p");
    let safe_dp = next_ssa("sb_sdp");
    if lse_log2 {
        let log_l2 = next_ssa("sb_ll2");
        let _ = writeln!(out, "{indent}{log_l2} = arith.mulf {}, {l2e_v} : {s_vty}", ev.logits);
        let _ = writeln!(out, "{indent}{diff} = arith.subf {log_l2}, {lse_2d} : {s_vty}");
        let _ = writeln!(out, "{indent}{diff_l2} = arith.select {valid}, {diff}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
    } else {
        let _ = writeln!(out, "{indent}{diff} = arith.subf {}, {lse_2d} : {s_vty}", ev.logits);
        let _ = writeln!(out, "{indent}{safe_diff} = arith.select {valid}, {diff}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
        let _ = writeln!(out, "{indent}{diff_l2} = arith.mulf {safe_diff}, {l2e_v} : {s_vty}");
    }
    let diff_l2 = if let Some((view, loc)) = tail {
        let residual = emit_tpu_load_f32_vec(out, indent, next_ssa, view, loc, "sb_tail")?;
        let col = next_ssa("sb_tailcol");
        let matrix = next_ssa("sb_tailmat");
        let corrected = next_ssa("sb_corrected");
        let _ = writeln!(out, "{indent}{col} = vector.shape_cast {residual} : {m_vty} to {m1_vty}");
        let _ = writeln!(out, "{indent}{matrix} = vector.broadcast {col} : {m1_vty} to {s_vty}");
        let adjustment = if lse_log2 { matrix } else {
            let scaled = next_ssa("sb_tailscaled");
            let _ = writeln!(out, "{indent}{scaled} = arith.mulf {matrix}, {l2e_v} : {s_vty}");
            scaled
        };
        let _ = writeln!(out, "{indent}{corrected} = arith.subf {diff_l2}, {adjustment} : {s_vty}");
        corrected
    } else { diff_l2 };
    let _ = writeln!(out, "{indent}{raw_p} = math.exp2 {diff_l2} : {s_vty}");
    let _ = writeln!(out, "{indent}{p_f32} = arith.select {valid}, {raw_p}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
    let _ = writeln!(out, "{indent}{safe_dp} = arith.select {valid}, {dp_f32}, {} : {mask_vty}, {s_vty}", ev.zero_2d);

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
            let _ = writeln!(out, "{indent}{p_one} = arith.select {valid}, {one2d}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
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
        let mut dlogits = next_ssa("sb_dlog");
        let _ = writeln!(out, "{indent}{d1} = vector.shape_cast {d_f32} : {m_vty} to {m1_vty}");
        let _ = writeln!(out, "{indent}{d2d} = vector.broadcast {d1} : {m1_vty} to {s_vty}");
        let _ = writeln!(out, "{indent}{dp_sub_d} = arith.subf {safe_dp}, {d2d} : {s_vty}");
        let _ = writeln!(out, "{indent}{pdpd} = arith.mulf {p_f32}, {dp_sub_d} : {s_vty}");
        let _ = writeln!(out, "{indent}{dlogits} = arith.select {valid}, {pdpd}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
        if let Some(ref is_sgl) = singleton_2d {
            let dl_adj = next_ssa("sb_dlz");
            let _ = writeln!(out, "{indent}{dl_adj} = arith.select {is_sgl}, {}, {dlogits} : {mask_vty}, {s_vty}", ev.zero_2d);
            dlogits = dl_adj;
        }
        if let Some((dbv, dbloc)) = grad.dbias {
            emit_tpu_store_f32_vec(out, indent, next_ssa, dbv, dbloc, dlogits.clone(), "sb_dbcvt")?;
        }
        let mut ds_pre_scale = dlogits;
        if let Some(th) = ev.tanh_val {
            let one2d = next_ssa("sb_c1");
            let t2 = next_ssa("sb_t2");
            let dt = next_ssa("sb_dt");
            let cap_g = next_ssa("sb_cg");
            let _ = writeln!(out, "{indent}{one2d} = arith.constant dense<1.0> : {s_vty}");
            let _ = writeln!(out, "{indent}{t2} = arith.mulf {th}, {th} : {s_vty}");
            let _ = writeln!(out, "{indent}{dt} = arith.subf {one2d}, {t2} : {s_vty}");
            let _ = writeln!(out, "{indent}{cap_g} = arith.mulf {ds_pre_scale}, {dt} : {s_vty}");
            ds_pre_scale = cap_g;
        }
        let ds_raw = next_ssa("sb_dsr");
        let mut ds_f32 = next_ssa("sb_ds");
        let _ = writeln!(out, "{indent}{ds_raw} = arith.mulf {ds_pre_scale}, {} : {s_vty}", ev.sc_v);
        let _ = writeln!(out, "{indent}{ds_f32} = arith.select {valid}, {ds_raw}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
        if let Some(is_sgl) = singleton_2d {
            let ds_adj = next_ssa("sb_dsz");
            let _ = writeln!(out, "{indent}{ds_adj} = arith.select {is_sgl}, {}, {ds_f32} : {mask_vty}, {s_vty}", ev.zero_2d);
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
            let _ = writeln!(out, "{indent}{v_sel} = arith.select {valid}, {one2d}, {} : {mask_vty}, {s_vty}", ev.zero_2d);
            let _ = writeln!(out, "{indent}{v_cnt} = vector.multi_reduction <add>, {v_sel}, {z1d} [1] : {s_vty} to {m_vty}");
            emit_tpu_store_f32_vec(out, indent, next_ssa, vv, vloc, v_cnt, "sb_vcvt")?;
        }
    }
    Ok(())
}
