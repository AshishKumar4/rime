//! A cache of codes (`surface::Codes`): its keys' and values' bytes land in a staging area of each stage past every
//! stage's tiles, with their scales, and the loader takes them into a stage's tiles in the queries' type, as a gather
//! would have laid them: each code times its scale in `f32`, rounded once (Dew's `KVFormat.decode`). The products, the
//! softmax and everything past them read the tiles as ever.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use super::surface::{self, CodeKind, CodeScales, Codes};
use rime_cute::ComposedLayout;

use super::{AttentionCodegenSpec, AttentionLayout, cute_row_layout, emit_composed_place};
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType};
use crate::codegen::legalize::dtype_supported_on;
use rime_facts::TargetSm;

/// Where one stage of a cache of codes lands in its staging area: each key's row of codes, its value's unless the keys
/// hold the values, then the keys' scales and the values'. An area is `stride` bytes, `block_kv *
/// AttentionSurface::staged_key_bytes` aligned to 1024, and the areas (`plan::code_areas` of them) lie one after another
/// from `start`, past the `key_tile_sets` sets of tiles, as the planner counts them.
#[derive(Debug, Clone, Copy)]
pub(super) struct CodeStage {
    pub codes: Codes,
    /// Bytes from the shared memory's start to the first area, and from one area to the next.
    pub start: u32,
    pub stride: u32,
    alternating: bool,
    /// Bytes from an area's start to the keys' codes, the values' (`None` in the keys), and the two scales.
    pub keys: u32,
    pub values: Option<u32>,
    pub key_scales: u32,
    pub value_scales: u32,
    /// Bytes of a key's scales and of a value's: `f32`, or an `e8m0` byte of each 32 columns.
    pub key_scale_bytes: u32,
    pub value_scale_bytes: u32,
}

impl CodeStage {
    /// The staging of `spec`'s cache of codes, its areas from `start`; `None` without codes.
    pub(super) fn of(spec: &AttentionCodegenSpec, start: u32) -> Option<Self> {
        let codes = spec.surface.codes()?;
        let (rows, hd, dv) = (spec.block_kv, spec.head_dim, spec.value_dim);
        let values = (!spec.surface.values_in_key).then_some(rows * hd);
        let key_scales = rows * hd + values.map_or(0, |_| rows * dv);
        let (key_scale_bytes, value_scale_bytes) = match codes.scales {
            CodeScales::Token => (4, 4),
            CodeScales::Block32 => (hd / 32, dv / 32),
        };
        let stride = (rows * spec.surface.staged_key_bytes(hd, dv)).next_multiple_of(1024);
        let value_scales = key_scales + rows * key_scale_bytes;
        let alternating = spec.walked_tiles() > 1;
        Some(Self { codes, start, stride, alternating, keys: 0, values, key_scales, value_scales, key_scale_bytes, value_scale_bytes })
    }

    /// Emits `dst =` the shared address of the area that a loader which takes stages into their tiles itself (`plan::code_areas`,
    /// two areas) lands its `load`-th stage (a register) in, from the shared memory's `smem`: the stages alternate, so
    /// that each gather overwrites the area the loader last read, right after the wait for the tiles that reading wrote,
    /// and waits for nothing it does not need.
    pub(super) fn emit_area(&self, body: &mut Vec<String>, dst: &str, load: &str, smem: &str) {
        if !self.alternating {
            body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(smem), imm(self.start as u64)]));
            return;
        }
        body.emit(Line::scalar(Alu::AndB32, dst, [vreg_op(load), imm(1)]));
        body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op(dst), imm(self.stride as u64), vreg_op(smem)]));
        body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), imm(self.start as u64)]));
    }
}

/// The registers the gather and the conversion of a cache of codes take beyond a forward's.
pub(super) fn code_registers() -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_cc", "%p_cc_in", "%p_cc_lo", "%p_cc_hi", "%p_cc_al_k", "%p_cc_al_v", "%p_cc_pending", "%p_cc_pend_refill"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_cc", "%r_cc_row", "%r_cc_col", "%r_cc_tmp", "%r_cc_dst", "%r_cc_e", "%r_cc_b", "%r_cc_x", "%r_cc_stage"],
        ),
        PtxRegDecl::named(PtxType::U32, &["%r_cc_smem", "%r_cc_area", "%r_cc_pend_area", "%r_cc_pend_k", "%r_cc_pend_v", "%r_cc_pend_bar", "%r_cc_pend_ebar", "%r_cc_pend_epar"]),
        PtxRegDecl::bank(PtxType::B32, "%r_cv", 4),
        PtxRegDecl::bank(PtxType::B32, "%r_co", 8),
        // An `f16x2` pair, which `cvt` takes in a `.b32` register.
        PtxRegDecl::named(PtxType::B32, &["%b_cc_h2"]),
        PtxRegDecl::named(PtxType::B16, &["%h_cc0", "%h_cc1", "%h_cc2", "%h_cc3"]),
        PtxRegDecl::named(PtxType::F32, &["%f_cc0", "%f_cc1", "%f_cc2", "%f_cc_s"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_cc", "%rd_cc_scales", "%rd_cc_vscales"]),
    ]
}

/// Emits the gather of a stage of codes into `stage` (`CodeStage`) from register `base`, the stage's start: `rows` rows of
/// keys' (and values') codes from key `kv` on, 16 bytes at a time, as one `cp.async` group, then each row's scales, a
/// row a thread, by plain loads (`0` past the keys) that the conversion reads once the group has landed. The `lanes`
/// threads that `lane` numbers each take their part.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_code_gather(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    stage: &CodeStage,
    base: &str,
    (kv, rows): (&str, u32),
    (lane, lanes): (&str, u32),
    tag: &str,
) {
    let (hd, dv) = (spec.head_dim, spec.value_dim);
    body.emit(Line::scalar(Alu::AddU32, "%r_cc_stage", [vreg_op(&base), imm(stage.keys.into())]));
    super::emit_key_gather(body, spec, ("%r_cc_stage", "%rd_k".into(), hd), &cute_row_layout(hd, rows), (kv, rows), (lane, lanes), &format!("{tag}_CK"));
    if let Some(values) = stage.values {
        body.emit(Line::scalar(Alu::AddU32, "%r_cc_stage", [vreg_op(&base), imm(values.into())]));
        super::emit_key_gather(body, spec, ("%r_cc_stage", "%rd_v".into(), dv), &cute_row_layout(dv, rows), (kv, rows), (lane, lanes), &format!("{tag}_CV"));
    }
    // Fused K+V scale gather: shares `emit_key_place` (halving paged table loads) and the 64-bit token index
    // across keys and values, with CTA-uniform base-alignment checks preserving 1-byte ABI starts for `Block32`.
    let block32_vec_align = |at: u32, bytes: u32, row_bytes: u32| -> u32 {
        for align in [8u32, 4, 2] {
            if at.is_multiple_of(align) && bytes.is_multiple_of(align) && row_bytes.is_multiple_of(align) {
                return align;
            }
        }
        1
    };
    let k_row_bytes = match stage.codes.scales {
        CodeScales::Token => 4,
        CodeScales::Block32 => hd / 32,
    };
    let v_row_bytes = match stage.codes.scales {
        CodeScales::Token => 4,
        CodeScales::Block32 => (if spec.surface.values_in_key { hd } else { dv }) / 32,
    };
    let k_align = if stage.codes.scales == CodeScales::Block32 {
        block32_vec_align(stage.key_scales, stage.key_scale_bytes, k_row_bytes)
    } else {
        4
    };
    let v_align = if stage.codes.scales == CodeScales::Block32 {
        block32_vec_align(stage.value_scales, stage.value_scale_bytes, v_row_bytes)
    } else {
        4
    };
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_cc_scales".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_key_code_scales".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_cc_scales", [vreg_op("%rd_cc_scales")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_cc_vscales".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_value_code_scales".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_cc_vscales", [vreg_op("%rd_cc_vscales")]));
    if stage.codes.scales == CodeScales::Block32 {
        for (base_reg, align, pred) in [("%rd_cc_scales", k_align, "%p_cc_al_k"), ("%rd_cc_vscales", v_align, "%p_cc_al_v")] {
            if align > 1 {
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_cc_tmp", [vreg_op(base_reg)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_tmp", [vreg_op("%r_cc_tmp"), imm((align - 1) as u64)]));
                body.emit(Line::scalar(Alu::SetpEqU32, pred, [vreg_op("%r_cc_tmp"), imm(0)]));
            }
        }
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_cc", [vreg_op(&lane)]));
    body.emit(Line::Label(format!("L_CS_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_cc", [vreg_op("%r_cc"), imm(rows as u64)]));
    body.emit(Line::guarded("%p_cc", false, Typed::Bra { target: format!("L_CS_DONE_{tag}") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_cc_row", [vreg_op(&kv), vreg_op("%r_cc")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_cc_in", [vreg_op("%r_cc_row"), vreg_op("%r_seq_kv")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_cc_row", [vreg_op("%r_cc_row"), imm(0), vreg_op("%p_cc_in")]));
    surface::emit_key_place(body, spec, "%r_cc_row");
    if spec.surface.cache.is_some_and(|cache| cache.pages.is_some()) {
        // A page outside the pool reads nothing.
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_cc_lo", [vreg_op("%r_kv_page"), vreg_op("%r_pool_pages")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_cc_in", [vreg_op("%p_cc_in"), vreg_op("%p_cc_lo")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_kv_page", [vreg_op("%r_kv_page"), imm(0), vreg_op("%p_cc_in")]));
    }
    emit_scale_token_index(body, spec, "%rd_cc", "%r_cc_row");
    for (base_reg, at, bytes, row_bytes, align, align_pred, what) in [
        ("%rd_cc_scales", stage.key_scales, stage.key_scale_bytes, k_row_bytes, k_align, "%p_cc_al_k", "K"),
        ("%rd_cc_vscales", stage.value_scales, stage.value_scale_bytes, v_row_bytes, v_align, "%p_cc_al_v", "V"),
    ] {
        if row_bytes == 1 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_cc"), vreg_op(base_reg)]));
        } else if row_bytes.is_power_of_two() {
            body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_cc"), imm(row_bytes.trailing_zeros() as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op(base_reg)]));
        } else {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_cc"), imm(row_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op(base_reg)]));
        }
        body.emit(Line::scalar(Alu::MadLoU32, "%r_cc_dst", [vreg_op("%r_cc"), imm(bytes as u64), vreg_op(base)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cc_dst", [vreg_op("%r_cc_dst"), imm(at as u64)]));
        match stage.codes.scales {
            CodeScales::Token => body.emit_all([
                Line::scalar(Alu::MovB32, "%r_cc_x", [imm(0)]),
                Line::guarded("%p_cc_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_cc_x".into()], addr: ins::Addr::from("%rd_sf") }),
                Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_cc_x")], addr: ins::Addr::from("%r_cc_dst") }),
            ]),
            CodeScales::Block32 => {
                // An exponent of 127 (`0x7F`) is scale 1: rows past the keys read as codes of 0 at scale 1.
                let emit_bytes = |body: &mut Vec<String>| {
                    for j in 0..bytes {
                        body.emit(Line::scalar(Alu::MovB32, "%r_cc_x", [imm(127)]));
                        body.emit(Line::guarded("%p_cc_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_cc_x".into()], addr: ins::Addr { base: vreg_op("%rd_sf"), offset: (j) as i64 } }));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![vreg_op("%r_cc_x")], addr: ins::Addr { base: vreg_op("%r_cc_dst"), offset: (j) as i64 } }));
                    }
                };
                if align == 1 {
                    emit_bytes(body);
                } else {
                    let (unal, done) = (format!("L_CS_UNAL_{tag}_{what}"), format!("L_CS_ALDONE_{tag}_{what}"));
                    body.emit(Line::guarded(align_pred, true, Typed::Bra { target: unal.to_string() }));
                    match align {
                        8 => {
                            for off in (0..bytes).step_by(8) {
                                body.emit(Line::scalar(Alu::MovB32, "%r_cv0", [ins::Operand::Imm(ins::Imm::Hex(0x7F7F7F7F))]));
                                body.emit(Line::scalar(Alu::MovB32, "%r_cv1", [ins::Operand::Imm(ins::Imm::Hex(0x7F7F7F7F))]));
                                body.emit(Line::guarded("%p_cc_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_cv0".into(), "%r_cv1".into()], addr: ins::Addr { base: vreg_op("%rd_sf"), offset: off as i64 } }));
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_cv0"), vreg_op("%r_cv1")], addr: ins::Addr { base: vreg_op("%r_cc_dst"), offset: off as i64 } }));
                            }
                        }
                        4 => {
                            for off in (0..bytes).step_by(4) {
                                body.emit(Line::scalar(Alu::MovB32, "%r_cc_x", [ins::Operand::Imm(ins::Imm::Hex(0x7F7F7F7F))]));
                                body.emit(Line::guarded("%p_cc_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_cc_x".into()], addr: ins::Addr { base: vreg_op("%rd_sf"), offset: off as i64 } }));
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_cc_x")], addr: ins::Addr { base: vreg_op("%r_cc_dst"), offset: off as i64 } }));
                            }
                        }
                        2 => {
                            for off in (0..bytes).step_by(2) {
                                body.emit(Line::scalar(Alu::MovB16, "%h_cc0", [ins::Operand::Imm(ins::Imm::Hex(0x7F7F))]));
                                body.emit(Line::guarded("%p_cc_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B16, dst: vec!["%h_cc0".into()], addr: ins::Addr { base: vreg_op("%rd_sf"), offset: off as i64 } }));
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h_cc0")], addr: ins::Addr { base: vreg_op("%r_cc_dst"), offset: off as i64 } }));
                            }
                        }
                        _ => unreachable!("handled above"),
                    }
                    body.emit(Line::instruction(Typed::Bra { target: done.to_string() }));
                    body.emit(Line::Label(unal.to_string()));
                    emit_bytes(body);
                    body.emit(Line::Label(done.to_string()));
                }
            }
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_cc", [vreg_op("%r_cc"), imm(lanes as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_CS_{tag}") }));
    body.emit(Line::Label(format!("L_CS_DONE_{tag}")));
}

/// Emits `dst =` the flat 64-bit token index of key `kv` in a cache's scale operand, head-major:
/// `[Hkv, P, size]` of a pool (its page and offset as `emit_key_place` found them, run first), `[R, Hkv, Skv]` of rows.
fn emit_scale_token_index(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, kv: &str) {
    match spec.surface.cache.and_then(|cache| cache.pages) {
        Some(pages) => {
            body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op("%r_kv_head"), vreg_op("%r_pool_pages")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_page")]));
            body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            if pages.size == 1 {
                // `page_size == 1`: `%r_kv_in == 0`, so token index is already `kv_head * pool_pages + kv_page`.
            } else if pages.size.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShlB64, dst, [vreg_op(dst), imm(pages.size.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_in")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            } else {
                body.emit(Line::scalar(Alu::MulLoU64, &dst, [vreg_op(&dst), imm(pages.size.into())]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_in")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            }
        }
        None => {
            // The key head's row of the cache the batch row reads: its own (`%r_bid_kv`), or of the row `sources` names
            // (`%r_kv_batch`, which in `[BH, S, D]` is the key head's already).
            let row = match (spec.surface.cache.is_some_and(|cache| cache.sources), spec.surface.layout) {
                (false, _) => "%r_bid_kv",
                (true, AttentionLayout::Bhsd) => "%r_kv_batch",
                (true, AttentionLayout::Bshd) => {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_cc_x", [vreg_op("%r_kv_batch"), imm((spec.kv_heads()) as u64), vreg_op("%r_kv_head")]));
                    "%r_cc_x"
                }
            };
            body.emit(Line::scalar(Alu::MulWideU32, &dst, [vreg_op(&row), vreg_op(&super::surface::key_extent(spec))]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op(kv)]));
            body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
        }
    }
}

/// Whether `composed` places the second 16-byte half of every 32-byte-aligned column pair (`col * 32 + 16`)
/// at `(first_half_addr) ^ 16` (true when every swizzle source bit is `>= 5` and tile bases are 32B-aligned).
fn can_xor16_second_half(composed: &ComposedLayout) -> bool {
    let Ok(flat) = composed.layout.flatten() else { return false };
    let swz = composed.swizzle;
    let swz_ok = swz.bits() == 0 || (swz.base() >= 4 && swz.shift() >= 1);
    if !swz_ok {
        return false;
    }
    if flat.modes.len() == 3 {
        let atom_bytes = flat.modes[0].shape as u32;
        let atom_stride = flat.modes[1].stride as u32;
        atom_bytes >= 32 && atom_bytes.is_multiple_of(32) && atom_stride.is_multiple_of(32)
    } else {
        let row_bytes = flat.modes[0].shape as u32;
        row_bytes.is_multiple_of(32)
    }
}

/// Emits the conversion of a stage of codes that has landed (its group done and the converting threads met) into the
/// stage's tiles: the keys' `rows` rows into `keys` as `key_layout` lays them, the values' into `values` as
/// `value_layout` does (from the keys' codes where they hold the values, their leading columns), each code times its
/// scale in `f32`, rounded once to the queries' type: of the values, the CTA's part of the columns (`value_parts`, from
/// `%r_vpart_col` on). The `lanes` threads that `lane` numbers each take 16 codes a step.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_code_convert(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    stage: &CodeStage,
    base: &str,
    (keys, key_layout): (&str, &ComposedLayout),
    (values, value_layout): (&str, &ComposedLayout),
    rows: u32,
    (lane, lanes): (&str, u32),
    tag: &str,
) {
    let (hd, dv) = (spec.head_dim, spec.value_dim);
    let (values_at, values_pitch) = match stage.values {
        Some(at) => (at, dv),
        None => (stage.keys, hd),
    };
    let parted = spec.value_parts() > 1;
    for (codes_at, pitch, width, scales_at, scale_bytes, dst, layout, what) in [
        (stage.keys, hd, hd, stage.key_scales, stage.key_scale_bytes, keys, key_layout, "K"),
        (values_at, values_pitch, spec.value_part(), stage.value_scales, stage.value_scale_bytes, values, value_layout, "V"),
    ] {
        // The part's columns of each row of value codes, and of its scales of each 32.
        let part_codes = parted && what == "V";
        let chunks = width / 16;
        body.emit(Line::scalar(Alu::MovU32, "%r_cc", [vreg_op(lane)]));
        body.emit(Line::Label(format!("L_CC_{tag}_{what}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_cc", [vreg_op("%r_cc"), imm((rows * chunks) as u64)]));
        body.emit(Line::guarded("%p_cc", false, Typed::Bra { target: format!("L_CC_DONE_{tag}_{what}") }));
        surface::emit_div_rem_const(body, ("%r_cc_row", "%r_cc_col"), "%r_cc", chunks);
        // The 16 codes.
        body.emit(Line::scalar(Alu::MadLoU32, "%r_cc_x", [vreg_op("%r_cc_row"), imm(pitch as u64), vreg_op(base)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cc_x", [vreg_op("%r_cc_x"), imm(codes_at.into())]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_cc_tmp", [vreg_op("%r_cc_col"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cc_x", [vreg_op("%r_cc_x"), vreg_op("%r_cc_tmp")]));
        if part_codes {
            body.emit(Line::scalar(Alu::AddU32, "%r_cc_x", [vreg_op("%r_cc_x"), vreg_op("%r_vpart_col")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_cv0".into(), "%r_cv1".into(), "%r_cv2".into(), "%r_cv3".into()], addr: ins::Addr::from("%r_cc_x") }));
        // Their scale: the row's, or the exponent of their 32 columns.
        body.emit(Line::scalar(Alu::MadLoU32, "%r_cc_x", [vreg_op("%r_cc_row"), imm(scale_bytes as u64), vreg_op(base)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cc_x", [vreg_op("%r_cc_x"), imm(scales_at.into())]));
        match stage.codes.scales {
            CodeScales::Token => body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_cc_s".into()], addr: ins::Addr::from("%r_cc_x") })),
            CodeScales::Block32 => {
                // The block of 32 of the 16 codes' first column, past the part's first (a multiple of 16 too).
                if part_codes {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_cc_tmp", [vreg_op("%r_cc_col"), imm(4)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_cc_tmp", [vreg_op("%r_cc_tmp"), vreg_op("%r_vpart_col")]));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_cc_tmp", [vreg_op("%r_cc_tmp"), imm(5)]));
                } else {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_cc_tmp", [vreg_op("%r_cc_col"), imm(1)]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_cc_x", [vreg_op("%r_cc_x"), vreg_op("%r_cc_tmp")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_cc_e".into()], addr: ins::Addr::from("%r_cc_x") }));
                // `2^(e - 127)`: the exponent field, but the smallest (a subnormal's) and NaN at 0xFF.
                body.emit(Line::scalar(Alu::ShlB32, "%r_cc_x", [vreg_op("%r_cc_e"), imm(23)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_cc_lo", [vreg_op("%r_cc_e"), imm(0)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_cc_hi", [vreg_op("%r_cc_e"), imm(255)]));
                body.emit(Line::scalar(Alu::SelpB32, "%r_cc_x", [ins::Operand::Imm(ins::Imm::Hex(0x00400000)), vreg_op("%r_cc_x"), vreg_op("%p_cc_lo")]));
                body.emit(Line::scalar(Alu::SelpB32, "%r_cc_x", [ins::Operand::Imm(ins::Imm::Hex(0x7FC00000)), vreg_op("%r_cc_x"), vreg_op("%p_cc_hi")]));
                body.emit(Line::scalar(Alu::MovB32, "%f_cc_s", [vreg_op("%r_cc_x")]));
            }
        }
        let hw_fp8 = matches!(stage.codes.kind, CodeKind::E4m3 | CodeKind::E5m2) && fp8_converts(spec.target_sm);
        for word in 0..4 {
            if hw_fp8 {
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_cc0".into(), "%h_cc1".into()], src: format!("%r_cv{word}").into() }));
            }
            for pair in 0..2 {
                emit_code_pair(body, spec, stage.codes.kind, (word, pair));
                body.emit(Line::scalar(Alu::MulF32, "%f_cc0", [vreg_op("%f_cc0"), vreg_op("%f_cc_s")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_cc1", [vreg_op("%f_cc1"), vreg_op("%f_cc_s")]));
                let pack = if spec.dtype == MmaDType::F16 { Alu::CvtF16x2F32 } else { Alu::CvtBf16x2F32 };
                body.emit(Line::scalar(pack, &format!("%r_co{}", word * 2 + pair), [vreg_op("%f_cc1"), vreg_op("%f_cc0")]));
            }
        }
        // The 32 bytes they take in the tile, where a gather of the queries' type would have put them.
        if can_xor16_second_half(layout) {
            body.emit(Line::scalar(Alu::ShlB32, "%r_cc_tmp", [vreg_op("%r_cc_col"), imm(5)]));
            emit_composed_place(body, layout, ("%r_cc_dst", dst), ("%r_cc_row", "%r_cc_tmp", "%r_cc_x"));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_co0"), vreg_op("%r_co1"), vreg_op("%r_co2"), vreg_op("%r_co3")], addr: ins::Addr::from("%r_cc_dst") }));
            body.emit(Line::scalar(Alu::XorB32, "%r_cc_dst", [vreg_op("%r_cc_dst"), imm(16)]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_co4"), vreg_op("%r_co5"), vreg_op("%r_co6"), vreg_op("%r_co7")], addr: ins::Addr::from("%r_cc_dst") }));
        } else {
            for half in 0..2u32 {
                body.emit(Line::scalar(Alu::ShlB32, "%r_cc_tmp", [vreg_op("%r_cc_col"), imm(5)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_cc_tmp", [vreg_op("%r_cc_tmp"), imm((half * 16) as u64)]));
                emit_composed_place(body, layout, ("%r_cc_dst", dst), ("%r_cc_row", "%r_cc_tmp", "%r_cc_x"));
                let w = half * 4;
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op(&format!("%r_co{w}")), vreg_op(&format!("%r_co{}", w + 1)), vreg_op(&format!("%r_co{}", w + 2)), vreg_op(&format!("%r_co{}", w + 3))], addr: ins::Addr::from("%r_cc_dst") }));
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_cc", [vreg_op("%r_cc"), imm(lanes as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_CC_{tag}_{what}") }));
        body.emit(Line::Label(format!("L_CC_DONE_{tag}_{what}")));
    }
}

/// Emits codes `2 * pair` and `2 * pair + 1` of word `word` (`%r_cv{word}`, low byte first) as `f32` in `%f_cc0` and
/// `%f_cc1`, exactly: an `int8`'s value, or an `e4m3`'s or `e5m2`'s (the hardware's conversion from `sm_89` on, else its
/// fields; an `e5m2` is the high byte of its `f16`).
fn emit_code_pair(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kind: CodeKind, (word, pair): (u32, u32)) {
    let src = format!("%r_cv{word}");
    match kind {
        CodeKind::S8 => {
            for (i, dst) in [(2 * pair, "%f_cc0"), (2 * pair + 1, "%f_cc1")] {
                body.emit(Line::scalar(Alu::ShlB32, "%r_cc_x", [vreg_op(&src), imm((24 - 8 * i) as u64)]));
                body.emit(Line::scalar(Alu::ShrS32, "%r_cc_x", [vreg_op("%r_cc_x"), imm(24)]));
                body.emit(Line::scalar(Alu::CvtF32S32, dst, [vreg_op("%r_cc_x")]));
            }
        }
        CodeKind::E4m3 | CodeKind::E5m2 if fp8_converts(spec.target_sm) => {
            let fp8 = if kind == CodeKind::E4m3 { Alu::CvtF16x2E4m3x2 } else { Alu::CvtF16x2E5m2x2 };
            body.emit(Line::scalar(fp8, "%b_cc_h2", [vreg_op(&format!("%h_cc{pair}"))]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_cc2".into(), "%h_cc3".into()], src: "%b_cc_h2".into() }));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_cc0", [vreg_op("%h_cc2")]));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_cc1", [vreg_op("%h_cc3")]));
        }
        CodeKind::E4m3 => {
            for (i, dst) in [(2 * pair, "%f_cc0"), (2 * pair + 1, "%f_cc1")] {
                // The byte, its sign to bit 31, and its exponent and mantissa where `f32`'s go, rebiased by 120.
                body.emit(Line::scalar(Alu::ShrU32, "%r_cc_b", [vreg_op(&src), imm((8 * i) as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_b", [vreg_op("%r_cc_b"), imm(255)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_cc_tmp", [vreg_op("%r_cc_b"), imm(24)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_tmp", [vreg_op("%r_cc_tmp"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_x", [vreg_op("%r_cc_b"), imm(127)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_cc_x", [vreg_op("%r_cc_x"), imm(20)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_cc_x", [vreg_op("%r_cc_x"), ins::Operand::Imm(ins::Imm::Hex(0x3C000000))]));
                body.emit(Line::scalar(Alu::OrB32, "%r_cc_x", [vreg_op("%r_cc_x"), vreg_op("%r_cc_tmp")]));
                body.emit(Line::scalar(Alu::MovB32, &dst, [vreg_op("%r_cc_x")]));
                // A subnormal (no exponent) is its mantissa times 2^-9, signed; 0x7F and 0xFF are NaN.
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_x", [vreg_op("%r_cc_b"), imm(120)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_cc_lo", [vreg_op("%r_cc_x"), imm(0)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_x", [vreg_op("%r_cc_b"), imm(7)]));
                body.emit(Line::scalar(Alu::CvtF32U32, "%f_cc2", [vreg_op("%r_cc_x")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_cc2", [vreg_op("%f_cc2"), ins::Operand::Imm(ins::Imm::F32(0x3B000000))]));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_cc_hi", [vreg_op("%r_cc_tmp"), imm(0)]));
                body.emit(Line::guarded("%p_cc_hi", false, Typed::Scalar { op: Alu::NegF32, dst: "%f_cc2".into(), srcs: vec![vreg_op("%f_cc2")] }));
                body.emit(Line::guarded("%p_cc_lo", false, Typed::Scalar { op: Alu::MovF32, dst: dst.to_string().into(), srcs: vec![vreg_op("%f_cc2")] }));
                body.emit(Line::scalar(Alu::AndB32, "%r_cc_x", [vreg_op("%r_cc_b"), imm(127)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_cc_hi", [vreg_op("%r_cc_x"), imm(127)]));
                body.emit(Line::guarded("%p_cc_hi", false, Typed::Scalar { op: Alu::MovB32, dst: dst.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::Hex(0x7FC00000))] }));
            }
        }
        CodeKind::E5m2 => {
            // The pair's bytes as the high bytes of an `f16` pair.
            body.emit(Line::scalar(Alu::ShrU32, "%r_cc_x", [vreg_op(&src), imm((16 * pair) as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_cc_b", [vreg_op("%r_cc_x"), imm(255)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_cc_b", [vreg_op("%r_cc_b"), imm(8)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_cc_tmp", [vreg_op("%r_cc_x"), ins::Operand::Imm(ins::Imm::Hex(0xFF00))]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_cc_tmp", [vreg_op("%r_cc_tmp"), imm(16)]));
            body.emit(Line::scalar(Alu::OrB32, "%b_cc_h2", [vreg_op("%r_cc_b"), vreg_op("%r_cc_tmp")]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_cc2".into(), "%h_cc3".into()], src: "%b_cc_h2".into() }));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_cc0", [vreg_op("%h_cc2")]));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_cc1", [vreg_op("%h_cc3")]));
        }
    }
}

/// Whether `target` converts `e4m3` or `e5m2` pairs to `f16` pairs by one instruction (`cvt.rn.f16x2.e4m3x2`,
/// `cvt.rn.f16x2.e5m2x2`): where its tensor cores take `fp8` (`legalize::dtype_supported_on`).
const fn fp8_converts(target: TargetSm) -> bool {
    dtype_supported_on(target, MmaDType::F8E4M3)
}
