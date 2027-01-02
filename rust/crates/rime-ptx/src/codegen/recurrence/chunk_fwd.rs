//! Chunked recurrent state and output projections, with shared WY factorization.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_cute::SmemStorage;

use crate::codegen::abi::{
    FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalTmaExpectation, GridDimRule,
    ScalarParamRule, dtype_bit, mma_dtype_to_tma_dtype,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxParam, PtxRegDecl, PtxType, SwizzleMode, align_up, checked_align_up,
};
use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};
use crate::codegen::prefetch::{Copies, StepRing, emit_shared_ring, with_ring_registers};
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::chunk_bwd::{
    Access, Carry, Contribution, ChunkRecurrenceBwdSpec, ChunkSlots, RightOperand, SLICE, STAGE_F32, THREADS,
    SmemAccumMode, Staged, Tail, decay_tag,
    ChunkReadout, chunk_base_registers, emit_chunk_smem_setup, emit_chunk_tid_prologue,
    emit_copy_rows, emit_g_tma_tail_fixup, emit_mbar_init, emit_mbar_wait,
    emit_query_exponent, emit_stage_chunk_head_vec, emit_stage_tile, emit_tma_4d_load,
    emit_tma_4d_phase, emit_drain_tc_to_smem_f32, emit_load_global_ptr, emit_non_bw_lane_setup,
    emit_pack_f32_to_16, emit_pack_quad, MatrixResult, accurate_reg_decls, decay_columns,
    emit_exp2_f32, emit_chunk_product, emit_tile_addr, emit_unpack_16_to_f32,
    product_columns, push_head_tma, slice_acc_prefix, slice_byte_offset,
    tmap_param, uses_chunk_tma,
};
use crate::codegen::recurrence::heads::{
    CHUNK, chunk_grid, chunk_states, decay_operand,
    documents_within, emit_block_element, emit_chunk_span, emit_chunk_starts,
    emit_document_first_row, emit_each_element, emit_each_quad, emit_first_document,
    emit_fork_entry, emit_heads, emit_wide_index_bytes, fork_words,
    emit_entry_block,
    emit_entry_element, emit_last_document, emit_launch_chunk, emit_load_chunk, emit_one_document_throughout,
    emit_row_address, emit_slot_block, emit_slot_element, head_keys, head_state,
    leading_operand, pointer, push_chunk_table,
    push_reads, scalar, slot_states, state_head_bytes, table_tag, token_operand, token_output, token_stride, token_vector, value_head_rows,
};
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, RecurrenceKernelKind, RecurrenceLaunchPlan, RecurrencePlanError,
    RecurrencePlanRequest, carry_register_bytes, chunk_elem_bytes, gate_columns,
};
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, emit_load_global_ptrs, emit_pdl_exit,
    finalize_planned_recurrence_kernel, gram, inverse,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::io_to_buffer_dtype;
use crate::codegen::tma::{TmaDataType, emit_elected_tma_issue};

/// Loads per-head decay row (`%rd_ptr`) into `[%r_saddr]`: under `step_exponents`, zeroes tail
/// tokens and scales natural-log steps by `1 / ln 2`; otherwise stores cumulative base-2 `g` and
/// its `2^g` table at `[%r_saddr + exp2_off]`.
fn emit_load_head_g_and_exp2(
    body: &mut Vec<Line>,
    step_exponents: bool,
    ex2: Alu,
    exp2_off: u32,
) {
    if step_exponents {
        body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(ex2, "%f_tmp", [vreg_op("%f_tmp")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (exp2_off) as i64 } }));
    }
}

/// Computes per-head write-decay factor `2^(g_last - g_r)` (or `2^(suffix_r)` under
/// `step_exponents`) into `%f_dg` for row `%r_lr`.
fn emit_head_write_decay(body: &mut Vec<Line>, decays: bool, step_exponents: bool, accurate: bool) {
    if decays {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_g_addr")]));
        if step_exponents {
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_saddr", super::chunk_bwd::STEP_SUFFIX_OFF), &["%f_dg"])));
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_gend"), vreg_op("%f_gi")]));
        }
        emit_exp2_f32(body, "%f_dg", "%f_dg", accurate);
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_dg", [ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
    }
}

/// Loads 8 consecutive per-key-dim exponents (`g[row, col..col+8]`) into `gates[0..8]`.
pub(super) fn emit_load_g_pair(
    body: &mut Vec<Line>,
    readout: ChunkReadout,
    row: ins::Operand,
    col: &str,
    dk: u32,
    tma_g: bool,
    gates: &[&str],
) {
    let (lo, hi) = gates.split_at(4);
    emit_query_exponent(body, readout, row.clone(), Some((col, dk, tma_g)), lo, "%r_saddr");
    body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op(col), imm(4)]));
    emit_query_exponent(body, readout, row, Some(("%r_dc", dk, tma_g)), hi, "%r_saddr");
}

/// Traverses `[CHUNK, dk / 8]` in 8-key `v4` steps with terminal `g[CHUNK - 1]` in `STAGE_F32[0..8]`
/// (hoisted before the loop when `threads % (dk / 8) == 0`) and row `g[%r_lr]` in `STAGE_F32[8..16]`.
pub(super) fn emit_each_key_v4_g(
    body: &mut Vec<Line>,
    dk: u32,
    threads: u32,
    tma_g: bool,
    col_reg: &str,
    tag: &str,
    emit: impl Fn(&mut Vec<Line>),
) {
    let hoist_end = threads.is_multiple_of(dk / 8);
    if hoist_end {
        body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_tid"), imm((dk / 8) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, col_reg, [vreg_op("%r_lc"), imm(3)]));
        emit_load_g_pair(
            body, ChunkReadout::After, imm((CHUNK - 1).into()), col_reg, dk, tma_g,
            &STAGE_F32[0..8],
        );
    }
    emit_each_element(body, CHUNK, dk / 8, threads, tag, |body| {
        body.emit(Line::scalar(Alu::ShlB32, col_reg, [vreg_op("%r_lc"), imm(3)]));
        if !hoist_end {
            emit_load_g_pair(
                body, ChunkReadout::After, imm((CHUNK - 1).into()), col_reg, dk, tma_g,
                &STAGE_F32[0..8],
            );
        }
        emit_load_g_pair(body, ChunkReadout::After, vreg_op("%r_lr"), col_reg, dk, tma_g, &STAGE_F32[8..16]);
        emit(body);
    });
}

/// Unpacks `%r_pk0..3` (8 16-bit elements), multiplies element `k` by `scale_reg(k)`, and
/// repacks into `%r_pk0..3`.
pub(super) fn emit_scale_v4_packed(
    body: &mut Vec<Line>,
    dtype: MmaDType,
    scale_reg: impl Fn(usize) -> &'static str,
) {
    let pack = Alu::pack_16x2(dtype != MmaDType::F16);
    for p in 0..4usize {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{p}").into() }));
        emit_unpack_16_to_f32(body, "%f_tmp", dtype);
        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op(scale_reg(2 * p))]));
        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
        emit_unpack_16_to_f32(body, "%f_old", dtype);
        body.emit(Line::scalar(Alu::MulF32, "%f_old", [vreg_op("%f_old"), vreg_op(scale_reg(2 * p + 1))]));
        body.emit(Line::scalar(pack, &format!("%r_pk{p}"), [vreg_op("%f_old"), vreg_op("%f_tmp")]));
    }
}

/// The fp32 registers a state's four values move through (`emit_each_quad`): the staging's first load's
/// (`chunk_bwd::STAGE_F32`), which no state loop holds while a tile is staged.
const QUAD: [&str; 4] = [STAGE_F32[0], STAGE_F32[1], STAGE_F32[2], STAGE_F32[3]];

/// Four values at the first column of this lane's quad, in the layout
/// the tensor cores read. A sector swizzle leaves all four together.
fn store_quad(body: &mut Vec<Line>, matrix: bool, base: &str, pitch: u32, dtype: MmaDType) {
    if dtype == MmaDType::Tf32 {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(2)]));
        emit_tile_addr(body, matrix, base, "%r_lr", "%r_lcb", CHUNK, pitch);
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &QUAD)));
        return;
    }
    emit_pack_quad(body, QUAD, dtype);
    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(1)]));
    emit_tile_addr(body, matrix, base, "%r_lr", "%r_lcb", CHUNK, pitch);
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
}

/// Current quad in a row-major fp32 workspace.
fn product_quad(body: &mut Vec<Line>, base: &str) {
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(base), vreg_op("%r_soff")]));
}

/// The strict lower triangle in a row's own document, for the solve
/// and its transpose. Apply the mask before exponentiating differences.
fn lower_quad(body: &mut Vec<Line>, documents: bool, exponent: impl Fn(&mut Vec<Line>, usize, &str)) {
    if documents {
        emit_document_first_row(body, "%r_dfirst", "%r_lr");
    }
    for (i, value) in QUAD.iter().enumerate() {
        body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_lc"), imm(i as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_dc"), vreg_op("%r_lr")]));
        if documents {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_dc"), vreg_op("%r_dfirst")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
        }
        body.emit(Line::scalar(Alu::SelpF32, value, [vreg_op(value), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
        exponent(body, i, value);
    }
}

/// Scale the chunk's keys or values in the solve, or form the decay-weighted
/// read tile for its transpose. Each row shares one head gate across its
/// columns. Keywise scales retain the bank layout of the Gram's exponents.
struct WyTile {
    matrix: bool,
    dtype: MmaDType,
    source: &'static str,
    pitch: u32,
}

impl WyTile {
    fn load(&self, body: &mut Vec<Line>) {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(1)]));
        emit_tile_addr(body, self.matrix, self.source, "%r_lr", "%r_lcb", CHUNK, self.pitch);
        gram::load_quad(body, QUAD, self.dtype);
    }

    fn scale(&self, body: &mut Vec<Line>, decay: DecayKind, width: u32, tma_g: bool, beta: bool, mask: bool) {
        let gates = &STAGE_F32[4..8];
        if beta {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
        }
        match decay {
            DecayKind::PerHead => {
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_addr"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dg".into()], addr: ins::Addr::from("%r_saddr") }));
            }
            DecayKind::PerKeyDim => {
                body.emit(Line::scalar(Alu::MinU32, "%r_dc", [vreg_op("%r_lc"), imm((width - 4) as u64)]));
                emit_query_exponent(body, ChunkReadout::After, vreg_op("%r_lr"), Some(("%r_dc", width, tma_g)), gates, "%r_saddr");
            }
            DecayKind::None => {}
        }
        for (value, gate) in QUAD.iter().zip(gates) {
            if beta {
                body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op("%f_tmp")]));
            }
            match decay {
                DecayKind::None => {}
                DecayKind::PerKeyDim => {
                    body.emit(Line::scalar(Alu::Ex2FtzF32, gate, [vreg_op(gate)]));
                    body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op(gate)]));
                }
                DecayKind::PerHead => body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op("%f_dg")])),
            }
            if mask {
                body.emit(Line::scalar(Alu::SelpF32, value, [vreg_op(value), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
            }
        }
    }
}

/// The tensor-memory columns of one product's slice (`chunk_bwd::SLICE`, at most 64 columns).
const SLICE_COLUMNS: u32 = 64;

/// Shared memory of a chunk's WY launch (`emit_recurrence_chunk_fwd_wu_ptx`), each piece 1024-byte aligned after a
/// header holding the tensor-core barrier and the tensor-memory address: the chunk's exponents (`F32 [C]`, a key
/// dimension's `[C, Dk]`) and write gates (`F32 [C]`), its keys (`[C, Dk_pad]`, the tensor cores' layout) and values
/// (`[C, Dv]`), the Gram matrix and its inverse in place (`F32 [C, C]`), the inverse in the tokens' dtype (`[C, C]`),
/// which the products read, and a correction's reads of its own (`[C, Dk_pad]`, `ChunkRecurrenceBwdSpec::reads`;
/// none of the keys' own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkFwdWuLayout {
    pub g_off: u32,
    pub beta_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub a_off: u32,
    pub t_off: u32,
    pub r_off: u32,
    pub total_bytes: u32,
}

/// A 128-byte swizzle repeats every eight rows. Reserve the first
/// period for barriers and other launch state.
const TILE_ALIGNMENT: u32 = 8 * SwizzleMode::B128.bytes();

fn chunk_storage(key_dim: u32) -> Result<(SmemStorage, u32), RecurrencePlanError> {
    let dk = checked_align_up(key_dim, CHUNK).ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let mut storage = SmemStorage::new(TILE_ALIGNMENT)?;
    storage.tile(1, TILE_ALIGNMENT, 1)?;
    Ok((storage, dk))
}

/// The layout of a chunk's WY launch of `decay` over keys of `key_dim` and values of `value_dim`, with `reads` of
/// its own or not.
pub fn derive_chunk_fwd_wu_layout(
    decay: DecayKind,
    key_dim: u32,
    value_dim: u32,
    reads: bool,
) -> Result<ChunkFwdWuLayout, RecurrencePlanError> {
    let (mut tiles, dk) = chunk_storage(key_dim)?;
    let g_off = tiles.tile(CHUNK, gate_columns(decay, key_dim, 2), 4)?;
    let beta_off = tiles.tile(CHUNK, 1, 4)?;
    let k_off = tiles.tile(CHUNK, dk, 2)?;
    let v_off = tiles.tile(CHUNK, value_dim, 2)?;
    let a_off = tiles.tile(CHUNK, CHUNK, 4)?;
    let t_off = tiles.tile(CHUNK, CHUNK, 2)?;
    let r_off = tiles.tile(CHUNK, if reads { dk } else { 0 }, 2)?;
    let total_bytes = tiles.bytes();
    Ok(ChunkFwdWuLayout { g_off, beta_off, k_off, v_off, a_off, t_off, r_off, total_bytes })
}

fn push_wy_tma_extras(
    tma_params: &mut Vec<(&'static str, u32, TmaDataType, u32)>,
    spec: ChunkRecurrenceBwdSpec,
    dk_pad: u32,
    tok_dt: TmaDataType,
) {
    if matches!(spec.req.decay, DecayKind::PerKeyDim) {
        tma_params.push(("p_g", spec.req.key_dim, TmaDataType::Float32, 4));
    }
    if spec.reads {
        tma_params.push(("p_r", dk_pad, tok_dt, 2));
    }
}

fn derive_chunk_fwd_wu_layout_for(
    facts: NvidiaTargetFacts,
    spec: ChunkRecurrenceBwdSpec,
) -> Result<(ChunkFwdWuLayout, bool), RecurrencePlanError> {
    let req = spec.req;
    let uses_tma = uses_chunk_tma(facts.family, spec);
    let core_matrix = super::chunk_bwd::chunk_uses_core_matrix(facts.family, spec);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);
    let dk_pad = checked_align_up(req.key_dim, CHUNK).ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    // When `V` (`<= 16 KiB`, `<= dk_pad`) overlaps the retired FP32 inverse workspace `A` (`16 KiB`)
    // and PerHead `g` (`512 B`) + `beta` (`256 B`) pack inside the `1,024 B` TMA header, `cfwd_wu`
    // drops from `60,416 B` (3 CTAs/SM) to `41,984 B` (5 CTAs/SM on B300/B200/H100), overlapping
    // `V` TMA 100% behind `KS` + `W = T @ K`.
    let v_overlaps_a = uses_tma
        && core_matrix
        && !by_key
        && !spec.reads
        && !spec.key_tape
        && req.value_dim <= 128
        && req.value_dim <= dk_pad
        && req.key_dim.is_multiple_of(CHUNK)
        && req.value_dim.is_multiple_of(CHUNK);
    if !v_overlaps_a {
        return Ok((derive_chunk_fwd_wu_layout(req.decay, req.key_dim, req.value_dim, spec.reads)?, false));
    }
    let (mut tiles, dk) = chunk_storage(req.key_dim)?;
    let g_off = if matches!(req.decay, DecayKind::PerHead) { 256 } else { 0 };
    let beta_off = 768;
    let k_off = tiles.tile(CHUNK, dk, 2)?;
    let t_off = tiles.tile(CHUNK, CHUNK, 2)?;
    let a_off = tiles.tile(CHUNK, CHUNK, 4)?;
    let v_off = a_off;
    let total_bytes = tiles.bytes();
    Ok((ChunkFwdWuLayout { g_off, beta_off, k_off, v_off, a_off, t_off, r_off: 0, total_bytes }, true))
}

/// Plans a chunk's WY launch of `spec` (`ChunkStage::Wu`) against `facts`: a CTA a chunk of a head, its values whole.
fn plan_chunk_fwd_wu_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdWuLayout, bool), RecurrencePlanError> {
    let facts = super::chunk_facts(facts)?;
    check_chunk_request(spec, facts, ChunkStage::Wu)?;
    let req = spec.req;
    let (layout, v_overlaps_a) = derive_chunk_fwd_wu_layout_for(facts, spec)?;
    if layout.total_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let (c, dk, dv, hv) = (CHUNK, req.key_dim, req.value_dim, req.num_heads);
    let dk_pad = align_up(dk, CHUNK);
    let io = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let mut params = ["p_k", "p_v", "p_beta"].map(pointer).to_vec();
    let mut arg_specs = vec![leading_operand(io, spec.key_heads(), dk), token_operand(io, hv, dv), token_vector(hv)];
    if let Some(g) = decay_operand(req.decay, hv, dk) {
        params.push(pointer("p_g"));
        arg_specs.push(g);
    }
    push_reads(spec, &mut params, &mut arg_specs);
    push_chunk_table(spec, &mut params, &mut arg_specs);
    params.extend(["p_w", "p_u", "p_a"].map(pointer));
    let mut ret_specs = vec![token_operand(io, hv, dk), token_operand(io, hv, dv), token_operand(io, hv, c)];
    if spec.key_tape {
        params.push(pointer("p_kg"));
        ret_specs.push(token_operand(io, hv, dk));
    }
    let mut tma_params = Vec::new();
    if uses_chunk_tma(facts.family, spec) {
        let tok_dt = mma_dtype_to_tma_dtype(req.dtype);
        tma_params.extend([("p_k", dk_pad, tok_dt, 2), ("p_v", dv, tok_dt, 2)]);
        push_wy_tma_extras(&mut tma_params, spec, dk_pad, tok_dt);
    }
    let shape = format!(
        "{}{}",
        if spec.key_tape { "_kg" } else { "" },
        if v_overlaps_a { "_va" } else { "" },
    );
    let launch = ChunkLaunch::single_stage(
        spec,
        facts,
        shape,
        params,
        arg_specs,
        ret_specs,
        tma_params,
        layout.total_bytes,
        dk_pad.max(dv),
    );
    Ok((planned_chunk_launch(spec, facts, ChunkStage::Wu, launch)?, layout, v_overlaps_a))
}

/// Plans a chunk's WY launch under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_fwd_wu_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_fwd_wu_internal(spec, facts).map(|(planned, _, _)| planned)
}

/// Emits a chunk's WY launch for `spec`'s target.
pub fn emit_recurrence_chunk_fwd_wu_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_fwd_wu_ptx_with_facts(spec, facts)
}

/// The chunk stages' launches, each a CTA of `THREADS` threads over chunks of `CHUNK` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkStage {
    /// A chunk's WY form (`emit_recurrence_chunk_fwd_wu_ptx`).
    Wu,
    /// The states over the chunks (`emit_recurrence_chunk_fwd_h_ptx`).
    H,
    /// A chunk's output (`emit_recurrence_chunk_fwd_o_ptx`).
    O,
    /// A chunk's WY backward (`emit_recurrence_chunk_wu_bwd_ptx`).
    WuBwd,
}

impl ChunkStage {
    /// The delta rule's request kind the stage plans.
    const fn kind(self) -> RecurrenceKernelKind {
        match self {
            Self::Wu | Self::WuBwd => RecurrenceKernelKind::ChunkIntra,
            Self::H => RecurrenceKernelKind::ChunkState,
            Self::O => RecurrenceKernelKind::ChunkOutput,
        }
    }

    /// The stem of its kernels' names.
    const fn stem(self) -> &'static str {
        match self {
            Self::Wu => "cfwd_wu",
            Self::H => "cfwd_h",
            Self::O => "cfwd_o",
            Self::WuBwd => "cwu_bwd",
        }
    }

    /// Whether its CTAs take a block of a head's values (`value_block`), else the values whole.
    const fn blocks_values(self) -> bool {
        matches!(self, Self::H | Self::O)
    }
}

/// Required alignment quantum for chunked recurrence key/value dimensions (`16..=256`, multiple of 16).
pub const CHUNK_DIM_QUANTUM: u32 = 16;

/// `spec` checked against `stage` and `facts`, once for every chunk stage: the delta rule's kind `stage` plans; none
/// of a step's convolution, skip, SiLU or bias; a state in or out only the states' launch holds; reads of the correction's own only the WY launch and its backward
/// read (the others read `W`); every product reading
/// its fp32 operands in the tokens' dtype, as the template's do, so no `accurate` launch; tokens of the tensor
/// cores' 16-bit dtypes; keys and values of 16 to 256 a multiple of 16; a batch and heads, the keys' dividing the
/// values' (each key head `Hv / Hk` value heads'); chunks of `CHUNK` tokens; the rows' heads and a sequence's chunks
/// within the grid (the states' launch a CTA a head along x, the others a
/// chunk along x and a head along y); a block of values asked for one the stage lays: the values whole where its
/// CTAs hold them, else a multiple of 16 dividing them.
fn check_chunk_request(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
    stage: ChunkStage,
) -> Result<(), RecurrencePlanError> {
    let req = spec.req;
    if req.conv_width != 0 {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if facts.target_sm != spec.target_sm
        || req.kind != stage.kind()
        || (!req.delta_rule && matches!(stage, ChunkStage::Wu | ChunkStage::WuBwd))
        || (stage != ChunkStage::H && (req.has_state_in || req.has_state_out))
        || req.has_skip
        || req.has_silu
        || req.has_bias
        || !spec.options_taken()
        || (spec.key_tape && stage == ChunkStage::WuBwd)
        || (spec.step_decay && stage != ChunkStage::WuBwd)
        || (spec.step_exponents && stage == ChunkStage::WuBwd && !spec.step_decay)
        || (req.accurate
            && !(matches!(stage, ChunkStage::H | ChunkStage::O)
                && matches!(req.dtype, MmaDType::Tf32)
                && !matches!(req.decay, DecayKind::PerKeyDim)))
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let tf32_ok = matches!(stage, ChunkStage::H | ChunkStage::O) && !matches!(req.decay, DecayKind::PerKeyDim);
    let dtype_ok = matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16)
        || (tf32_ok && matches!(req.dtype, MmaDType::Tf32));
    if !dtype_ok || !spec.dtype_pair_ok() {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !matches!(req.requested_chunk_size, 0 | CHUNK) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let width = |dim: u32| (CHUNK_DIM_QUANTUM..=256).contains(&dim) && dim.is_multiple_of(CHUNK_DIM_QUANTUM);
    let rows = u64::from(req.batch) * u64::from(req.num_heads);
    let gridded = match stage {
        ChunkStage::H if !spec.slots.independent => rows <= u64::from(CUDA_MAX_GRID_X),
        _ => spec.chunks() <= CUDA_MAX_GRID_X && rows <= u64::from(CUDA_MAX_GRID_YZ),
    };
    if rows == 0 || req.seq_len == 0 || !width(req.key_dim) || !width(req.value_dim) || !spec.grouped()
        || !spec.chunks_cover() || !gridded
        || THREADS > facts.max_threads_per_block
    {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let block = req.requested_value_block;
    let laid = if stage.blocks_values() {
        block.is_multiple_of(16) && req.value_dim.is_multiple_of(block.max(1))
    } else {
        block == 0 || block == req.value_dim
    };
    if !laid {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    Ok(())
}

/// A CTA covers complete 16-column tiles. A requested width fixes the partition of the head.
pub(super) fn value_blocks(req: RecurrencePlanRequest) -> impl Iterator<Item = u32> {
    (1..=req.value_dim / 16).rev().map(|n| n * 16).filter(move |&bv| {
        (req.requested_value_block == 0 || req.requested_value_block == bv) && req.value_dim.is_multiple_of(bv)
    })
}

/// A chunk stage's launch: its name's shape, its pointers (operands then results), operands and results, grid, block
/// of a head's values, stages, shared memory and tensor cores' tile width.
struct ChunkLaunch {
    shape: String,
    params: Vec<PtxParam>,
    arg_specs: Vec<FormalBufferSpec>,
    ret_specs: Vec<FormalBufferSpec>,
    tma_params: Vec<(&'static str, u32, TmaDataType, u32)>,
    grid_rules: [GridDimRule; 3],
    value_block: u32,
    stages: u32,
    smem_bytes: u32,
    tile_n: u32,
}

impl ChunkLaunch {
    #[allow(clippy::too_many_arguments)]
    fn single_stage(
        spec: ChunkRecurrenceBwdSpec,
        facts: NvidiaTargetFacts,
        shape: String,
        params: Vec<PtxParam>,
        arg_specs: Vec<FormalBufferSpec>,
        ret_specs: Vec<FormalBufferSpec>,
        tma_params: Vec<(&'static str, u32, TmaDataType, u32)>,
        smem_bytes: u32,
        columns: u32,
    ) -> Self {
        let req = spec.req;
        Self {
            shape,
            params,
            arg_specs,
            ret_specs,
            tma_params,
            grid_rules: [chunk_grid(spec), value_head_rows(req.num_heads), GridDimRule::Fixed(1)],
            value_block: req.value_dim,
            stages: 1,
            smem_bytes,
            tile_n: product_columns(facts.family, req.dtype, columns),
        }
    }
}

/// `launch` of `stage` planned for `spec` on `facts`: its ABI, every pointer an operand or result and the batch and
/// tokens (`p_batch`, `p_seq`) its scalars, legalized at a 64-row tile.
fn planned_chunk_launch(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
    stage: ChunkStage,
    launch: ChunkLaunch,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    let req = spec.req;
    let ChunkLaunch { shape, mut params, arg_specs, ret_specs, tma_params, grid_rules, value_block, stages, smem_bytes, tile_n } =
        launch;
    // A chunked launch's products accumulate in registers on every family (`chunk_facts`), no tensor memory.
    let (family, tmem_columns) = (facts.family, 0);
    let plan = RecurrenceLaunchPlan {
        family,
        chunk_size: CHUNK,
        key_dim: req.key_dim,
        value_block,
        conv_width: 0,
        stages,
        threads_per_block: THREADS,
        smem_bytes,
        tmem_columns,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    };
    let arch = spec.target_sm;
    let (table, readout) = (table_tag(spec), spec.readout.tag());
    let tape = spec.tape_tag();
    let spec_key = format!(
        "rime_rec_{}_{}_{}{}_c{CHUNK}_h{}k{}_dk{}_dv{}{shape}{table}{readout}{tape}{}{}{}{}{}{}{}_{arch}",
        stage.stem(),
        spec.io_dtype.tag(),
        decay_tag(req.decay),
        match (req.delta_rule, spec.gated) {
            (true, _) => "",
            (false, false) => "_lin",
            (false, true) => "_lin_g",
        },
        req.num_heads,
        spec.key_heads(),
        req.key_dim,
        req.value_dim,
        if spec.mixed_whole() { "_whole" } else { "" },
        if req.has_state_in { "_h0" } else { "" },
        if req.has_state_out { "_hf" } else { "" },
        if spec.step_decay { "_sd" } else { "" },
        if spec.step_exponents { "_se" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_{}_{}", stage.stem(), spec.io_dtype.tag()),
        &spec_key,
    );
    params.extend(["p_batch", "p_seq"].map(scalar));
    let (args, rets) = (arg_specs.len() as u8, ret_specs.len() as u8);
    let mut param_roles: Vec<FormalParamRole> = (0..args).map(FormalParamRole::DeviceArg).collect();
    let mut tma_expectations: Vec<FormalTmaExpectation> = Vec::with_capacity(tma_params.len());
    for (name, smem_cols, dt, elem_bytes) in tma_params {
        if let Some(idx) = params[..usize::from(args)].iter().position(|p| p.name == name) {
            params[idx] = tmap_param(name);
            param_roles[idx] = FormalParamRole::TmaInput(idx as u8);
            push_head_tma(&mut tma_expectations, idx as u8, CHUNK, smem_cols, dt, elem_bytes)?;
        }
    }
    let uses_tma = !tma_expectations.is_empty();
    param_roles.extend((0..rets).map(FormalParamRole::DeviceRet));
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    let mut scalar_rules = vec![ScalarParamRule::Any; usize::from(args) + usize::from(rets)];
    scalar_rules.extend([ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDim { arg: 0, dim: 1 }]);
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [THREADS, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules,
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations,
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    super::chunk_bwd::finalize_chunk_plan(
        spec,
        plan,
        facts,
        (tile_n, stages, smem_bytes, tmem_columns, THREADS, uses_tma),
        (kernel_name, params, formal_abi),
    )
}

/// Token matrices for the first tensor products can arrive together.
/// An operand replacing one of them is loaded in independent register
/// vectors. It cannot overwrite the shared bytes until the first read.
fn stage_tokens(
    body: &mut Vec<Line>, core: bool, spec: ChunkRecurrenceBwdSpec, (src, dst): (&str, &str), (cols, pitch): (u32, u32), stride: u64, tag: &str,
) {
    let io_eb = spec.io_dtype.element_bytes();
    chunk_start(body, src, stride * u64::from(io_eb));
    if spec.mixed_whole() {
        emit_stage_tile(
            body, Staged::Widened(spec.io_dtype), "%rd_src", dst, (CHUNK, vreg_op("%r_valid")), (cols, pitch), stride, false,
            THREADS, tag,
        );
    } else {
        let eb = chunk_elem_bytes(spec.req.dtype);
        emit_copy_rows(body, "%rd_src", dst, CHUNK, cols * eb, pitch * eb, stride * u64::from(eb), core,
                       Tail::Zeros("%r_valid"), THREADS, tag);
    }
}

fn replace_tokens(
    body: &mut Vec<Line>, core: bool, spec: ChunkRecurrenceBwdSpec, (src, dst): (&str, &str), cols: u32, stride: u64, tag: &str,
) {
    let io_eb = spec.io_dtype.element_bytes();
    chunk_start(body, src, stride * u64::from(io_eb));
    emit_stage_tile(body, Staged::spec_tokens(spec), "%rd_src", dst, (CHUNK, vreg_op("%r_valid")), (cols, cols), stride, core, THREADS, tag);
}

fn chunk_start(body: &mut Vec<Line>, src: &str, stride_bytes: u64) {
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_src", [vreg_op("%rd_row"), imm(stride_bytes)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_src", [vreg_op("%rd_src"), vreg_op(src)]));
}

fn stage_exponents(body: &mut Vec<Line>, dk: u32, hv: u32) {
    let bytes = token_stride(hv, dk) * 4;
    chunk_start(body, "%rd_g", bytes);
    emit_copy_rows(body, "%rd_src", "%r_g_addr", CHUNK, dk * 4, dk * 4, bytes,
                   false, Tail::Last("%r_last"), THREADS, "GK");
}

/// The entire first stage is one group, including the key exponents.
/// A wait orders this lane's writes before the other warps consume them.
fn publish_copies(body: &mut Vec<Line>, core: bool) {
    crate::codegen::cute::emit_cp_async_commit(body);
    crate::codegen::cute::emit_cp_async_wait(body, 0);
    publish_tiles(body, core);
}

use crate::codegen::cute::sync::emit_slot_release as publish_tiles;

impl Carry {
    /// In shared memory a lane moves aligned quads. In a register
    /// tile it already owns pairs in the order of the tensor product.
    pub(super) fn state(
        &self, body: &mut Vec<Line>, tag: &str, access: Access,
        visit: impl Fn(&mut Vec<Line>, &[&str], bool),
    ) {
        if self.registers {
            self.fragments(body, |body, a, b, first| visit(body, &[a, b], first));
            return;
        }
        emit_each_quad(body, self.padded, self.values, THREADS, tag, |body| {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_dha", [vreg_op("%r_i"), imm(16), vreg_op("%r_carry_addr")]));
            if access != Access::Write {
                body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_dha", &QUAD)));
            }
            visit(body, &QUAD, true);
            if access != Access::Read {
                body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_dha", &QUAD)));
            }
        });
    }

    /// Store the unscaled state (or its adjoint) and the narrow operand
    /// that the next product reads, then scale that same fragment. A row
    /// held in registers reads its terminal exponent just once.
    ///
    /// When `preloaded_total` is true (`PerHead` dense `step_exponents` warp-scan path),
    /// `%f_gend` already holds the chunk's total base-2 exponent in registers.
    pub(super) fn publish(
        &self,
        body: &mut Vec<Line>,
        spec: ChunkRecurrenceBwdSpec,
        preloaded_total: bool,
    ) {
        let req = spec.req;
        let (dk, dv, dtype) = (req.key_dim, req.value_dim, req.dtype);
        let reverse = matches!(req.kind, RecurrenceKernelKind::ChunkBwdDqDh);
        let (target, shared) = if reverse { ("%rd_dhc_c", "%r_dh16_addr") } else { ("%rd_hc_c", "%r_h16_addr") };
        let eb = chunk_elem_bytes(dtype);
        let matrix = self.core_matrix;
        let packed = spec.tape_dtype() != ReductionIoDType::F32;
        let tape_bytes = spec.tape_dtype().element_bytes();
        let stage = req.delta_rule || reverse;
        let pack = Alu::pack_16x2(dtype != MmaDType::F16);
        let decays = req.decay != DecayKind::None;
        let documents = documents_within(spec);
        let padding = documents && !reverse;
        let by_key = matches!(req.decay, DecayKind::PerKeyDim);
        let tma_g = self.core_matrix && uses_chunk_tma(self.family, spec);
        let decay_state = |body: &mut Vec<Line>| {
            if by_key {
                body.emit(Line::scalar(Alu::MinU32, "%r_idx", [vreg_op("%r_lr"), imm((dk - 1) as u64)]));
                if spec.terminal_gate() {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_g_addr")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gend".into()], addr: ins::Addr::from("%r_saddr") }));
                } else {
                    emit_query_exponent(body, ChunkReadout::After, imm((CHUNK - 1).into()),
                                        Some(("%r_idx", dk, tma_g)), &["%f_gend"], "%r_saddr");
                }
            } else if decays && !preloaded_total {
                let off = if spec.step_exponents { super::chunk_bwd::STEP_TOTAL_OFF } else { (CHUNK - 1) * 4 };
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gend".into()], addr: ins::Addr { base: vreg_op("%r_g_addr"), offset: off as i64 } }));
            }
            if decays {
                emit_exp2_f32(body, "%f_dg", "%f_gend", req.accurate);
            } else {
                body.emit(Line::scalar(Alu::MovF32, "%f_dg", [ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
            }
            if documents {
                emit_one_document_throughout(body, "%p_doc");
                body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_dg".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
            }
        };
        let scaled = decays || documents;
        if scaled && !by_key {
            decay_state(body);
        }
        let access = if scaled { Access::Update } else { Access::Read };
        let coalesce_tape = self.coalesces_tape(spec);
        self.state(body, "STATE_TAPE", access, |body, values, first| {
            let n = values.len();
            // Padding publishes zero rows without replacing any live
            // state that a caller will take as this walk's final state.
            let tape = if padding {
                let copy = &STAGE_F32[QUAD.len()..QUAD.len() + n];
                for (out, value) in copy.iter().zip(values) {
                    body.emit(Line::scalar(Alu::SelpF32, out, [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(value), vreg_op("%p_oob")]));
                }
                copy
            } else {
                values
            };
            if !coalesce_tape {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(dk as u64)]));
                emit_block_element(body, target, dv, tape_bytes);
                if !packed {
                    body.emit(Line::guarded("%p_in", false, Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", tape)));
                }
            }
            if stage || packed {
                if eb == 4 {
                    if stage {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(2)]));
                        emit_tile_addr(body, matrix, shared, "%r_lr", "%r_lcb", self.padded, self.values * 4);
                        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", tape)));
                    }
                } else {
                    // A readout-only tape and a shared operand take the
                    // same rounded pairs. The live carry stays in fp32.
                    let words: &[&str] = if let &[a, b, c, d] = tape {
                        emit_pack_quad(body, [a, b, c, d], dtype);
                        &["%r_pk0", "%r_pk1"]
                    } else {
                        body.emit(Line::scalar(pack, "%r_pk0", [vreg_op(tape[1]), vreg_op(tape[0])]));
                        &["%r_pk0"]
                    };
                    if packed && !coalesce_tape {
                        body.emit(Line::guarded("%p_in", false, Typed::write(ins::Space::Global, PtxTy::B32, "%rd_ptr", words)));
                    }
                    if stage {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(1)]));
                        emit_tile_addr(body, matrix, shared, "%r_lr", "%r_lcb", self.padded, self.values * 2);
                        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::B32, "%r_saddr", words)));
                    }
                }
            }
            if scaled {
                if by_key && first {
                    decay_state(body);
                }
                let active = padding.then(|| ins::Guard { pred: "%p_oob".into(), negated: true });
                for value in values {
                    body.emit(Line::Op { guard: active.clone(), inst: Typed::Scalar { op: Alu::MulF32, dst: ins::Reg::from(&value[..]), srcs: vec![vreg_op(value), vreg_op("%f_dg")] } });
                }
            }
        });
    }

    /// Whether this carry stages a 16-bit chunk state tape into SMEM and drains it via coalesced
    /// 16B `st.global.v4.b32` stores in [`Self::store_tape_coalesced`] instead of per-element
    /// global stores inside [`Self::publish`].
    pub(super) const fn coalesces_tape(&self, spec: ChunkRecurrenceBwdSpec) -> bool {
        let stage = spec.req.delta_rule || matches!(spec.req.kind, RecurrenceKernelKind::ChunkBwdDqDh);
        let packed = !matches!(spec.tape_dtype(), ReductionIoDType::F32);
        self.registers && packed && stage && self.values.is_multiple_of(8)
    }

    /// Coalesced 16B `st.global.v4.b32` writeback of the 16-bit chunk state tape from `shared`
    /// (`h16`/`dh16`) after the publish barrier, replacing scattered 4B stores from register carry
    /// with zero extra barriers.
    pub(super) fn store_tape_coalesced(
        &self,
        body: &mut Vec<Line>,
        spec: ChunkRecurrenceBwdSpec,
        target: &str,
        shared: &str,
        threads: u32,
        tag: &str,
    ) {
        if !self.coalesces_tape(spec) {
            return;
        }
        let req = spec.req;
        let matrix = self.core_matrix;
        let (dk, dv) = (req.key_dim, req.value_dim);
        emit_each_element(body, dk, self.values / 8, threads, tag, |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
            emit_tile_addr(body, matrix, shared, "%r_lr", "%r_lcb", self.padded, self.values * 2);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_row_address(body, target, "%r_lr", u64::from(dv) * 2, "%r_lc", 16);
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
        });
    }

    /// Publish a held slot or the caller's final state, omitting
    /// the extra physical rows of a partial tensor-core tile.
    pub(super) fn store_state(&self, body: &mut Vec<Line>, (dk, dv): (u32, u32), target: &str, tag: &str) {
        self.state(body, tag, Access::Read, |body, values, _| {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(dk as u64)]));
            emit_block_element(body, target, dv, 4);
            body.emit(Line::guarded("%p_in", false, Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", values)));
        });
    }
}

/// Bind the two staged operands of a scheduled product to a panel in
/// the current CTA. A transposed right operand slices rows, while a
/// non-transposed one advances through the swizzled column atoms.
fn emit_staged_term(
    body: &mut Vec<Line>, (family, core_matrix, dtype, accurate): (ProductPath, bool, MmaDType, bool),
    term: rime_schedule::tile_graph::ProductTile, (offset, columns, full_n): (u32, u32, u32),
    [lhs, rhs]: [&str; 2], (follows, continues): (bool, bool),
) {
    let eb = chunk_elem_bytes(dtype);
    let a_mn = term.options.transpose_lhs;
    let b_mn = !term.options.transpose_rhs;
    let (a_rows, a_stride) = if a_mn { (term.k, term.m * eb) } else { (term.m, term.k * eb) };
    let (b_rows, b_stride) = if b_mn { (term.k, full_n * eb) } else { (full_n, term.k * eb) };
    let start = slice_byte_offset(offset, b_rows, b_stride, b_mn, core_matrix, eb);
    emit_chunk_product(
        body, (family, core_matrix), SLICE, dtype, accurate, columns, term.k,
        lhs, 0, a_rows, a_stride, a_mn, rhs, start, b_rows, b_stride,
        if b_mn { RightOperand::NMajor } else { RightOperand::KMajor }, follows, continues,
    );
}

/// The projection or its negated pullback, rounded only as it leaves
/// the tensor cores. The output projection may instead be read in fp32.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ProductOutput {
    Narrow,
    Negated,
    Wide,
}

/// Stores a finished `64 x n` product (`%f_c`'s) to the rows of `width`
/// columns, `stride` apart, at `%rd_dst` from column `col_off`: rows past the chunk's tokens (`%r_valid`) and columns
/// past `width` none.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_store_product(
    body: &mut Vec<Line>,
    family: ProductPath,
    (dtype, io_dtype): (MmaDType, ReductionIoDType),
    n: u32,
    col_off: u32,
    width: u32,
    stride: u64,
    output: ProductOutput,
    scratch: Option<(&str, &str, bool)>,
) {
    let acc = slice_acc_prefix(family, dtype, n);
    let wide = output == ProductOutput::Wide || io_dtype == ReductionIoDType::F32;
    let pair = |body: &mut Vec<Line>, word: u32, first: u32| {
        let pack = Alu::pack_16x2(io_dtype.to_mma_dtype() != MmaDType::F16);
        body.emit(Line::scalar(pack, &format!("%r_pk{word}"), [vreg_op(&format!("{acc}{}", first + 1)), vreg_op(&format!("{acc}{first}"))]));
        if output == ProductOutput::Negated {
            body.emit(Line::scalar(Alu::XorB32, &format!("%r_pk{word}"), [vreg_op(&format!("%r_pk{word}")), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
        }
    };
    if let Some((scratch_addr, tag, pre_sync)) = scratch
        && !wide
        && n.is_multiple_of(8)
        && width.is_multiple_of(8)
        && col_off < width
    {
        if pre_sync {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        for g in 0..(n / 8) {
            if col_off + g * 8 >= width {
                continue;
            }
            for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                let f = g * 4 + ri * 2;
                pair(body, 0, f);
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                emit_tile_addr(body, false, scratch_addr, row, "%r_lcb", CHUNK, n * 2);
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
            }
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        let cols = (width - col_off).min(n);
        emit_each_element(body, CHUNK, cols / 8, THREADS, tag, |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
            emit_tile_addr(body, false, scratch_addr, "%r_lr", "%r_lcb", CHUNK, n * 2);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
            let col_reg = if col_off > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_lc"), imm((col_off / 8) as u64)]));
                "%r_dc"
            } else {
                "%r_lc"
            };
            emit_row_address(body, "%rd_dst", "%r_lr", stride * 2, col_reg, 16);
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
            body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
        });
        return;
    }
    let bytes = if wide { 4 } else { 2 };
    for g in 0..(n / 8) {
        if col_off + g * 8 >= width {
            continue;
        }
        for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
            let f = g * 4 + ri * 2;
            if !wide {
                pair(body, 0, f);
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((col_off + g * 8) as u64)]));
            emit_row_address(body, "%rd_dst", row, stride * bytes, "%r_dc", bytes as u32);
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op(row), vreg_op("%r_valid")]));
            if wide {
                if output == ProductOutput::Negated {
                    body.emit(Line::scalar(Alu::NegF32, &format!("{acc}{f}"), [vreg_op(&format!("{acc}{f}"))]));
                    body.emit(Line::scalar(Alu::NegF32, &format!("{acc}{}", f + 1), [vreg_op(&format!("{acc}{}", f + 1))]));
                }
                body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("{acc}{f}")), vreg_op(&format!("{acc}{}", f + 1))], addr: ins::Addr::from("%rd_ptr") }));
            } else {
                body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%rd_ptr") }));
            }
        }
    }
}

fn emit_step_exponents_warp_scan(
    body: &mut Vec<Line>,
    src: (&str, u32),
    documents: bool,
    done_label: &str,
    emit_store: impl FnOnce(&mut Vec<Line>),
) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(32)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: done_label.to_string() }));
    super::lanes::emit_warp_load_steps_64_f32(body, src, documents, "%f_dg", "%f_old");
    super::lanes::emit_warp_scan_64_f32(
        body,
        super::lanes::ScanDir::ForwardIncl,
        "%f_dg",
        "%f_old",
        "%f_gi",
    );
    emit_store(body);
    body.emit(Line::Label(done_label.to_string()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
}

/// Emits a chunk's WY launch (`ChunkIntra` of the delta rule) under explicit [`NvidiaTargetFacts`]: a CTA a chunk of a
/// value head (`ctaid.x` the chunk, `ctaid.y` the batch's row of value heads), its keys `[B, T, Hk, Dk]` (a value
/// head's key head's), values `[B, T, Hv, Dv]`, write gates `F32 [B, T, Hv]` and, with a decay, each chunk's
/// cumulative base-2 log decays (`F32 [B, T, Hv]`, a key dimension's `[B, T, Hv, Dk]`); its results `W [B, T, Hv,
/// Dk]`, `U [B, T, Hv, Dv]` and each chunk's inverse `T = (I + A)^-1`, its rows the chunk's tokens' (`[B, T, Hv, C]`,
/// which the backward reads), in the tokens' dtype.
fn emit_wy_coordinates(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, c: u32) {
    emit_chunk_tid_prologue(body, spec, c);
    body.emit(Line::scalar(Alu::MovU32, "%r_cidx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bh", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_bh"), vreg_op("%r_BH")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_cidx"), vreg_op("%r_NC")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
}

pub fn emit_recurrence_chunk_fwd_wu_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout, v_overlaps_a) = plan_chunk_fwd_wu_internal(spec, facts)?;
    let ChunkFwdVars { req, family, dtype, core_matrix, async_mma, c, dk, dv, hv, hk, .. } =
        ChunkFwdVars::from(spec, &planned)?;
    let dk_pad = align_up(dk, 64);
    let ex2 = Alu::Ex2FtzF32;
    let decays = !matches!(req.decay, DecayKind::None);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);
    let uses_tma = uses_chunk_tma(family, spec);
    // The Gram's rows and `W`'s keys: a correction's reads of its own (`spec.reads`), else the keys.
    let rows_addr = if spec.reads { "%r_r_addr" } else { "%r_k_addr" };

    let mut body = Vec::<Line>::with_capacity(1024);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if !uses_tma {
        emit_load_global_ptrs(&mut body, &[("%rd_k", "p_k"), ("%rd_v", "p_v")]);
        if spec.reads {
            emit_load_global_ptr(&mut body, "%rd_r", "p_r");
        }
    }
    emit_load_global_ptrs(&mut body, &[("%rd_beta", "p_beta"), ("%rd_w", "p_w"), ("%rd_u", "p_u"), ("%rd_a", "p_a")]);
    if spec.key_tape {
        emit_load_global_ptr(&mut body, "%rd_kg", "p_kg");
    }
    if matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_key) {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
    }
    emit_wy_coordinates(&mut body, spec, c);
    let g_bytes = if by_key { u64::from(dk) * 4 } else { 4 };
    let (dk_b, dv_b) = (u64::from(dk) * 2, u64::from(dv) * 2);
    let mut columns = vec![("%rd_beta", "%r_h", 4u64), ("%rd_w", "%r_h", dk_b), ("%rd_u", "%r_h", dv_b), ("%rd_a", "%r_h", u64::from(c) * 2)];
    if spec.key_tape {
        columns.push(("%rd_kg", "%r_h", dk_b));
    }
    if !uses_tma {
        columns.extend([("%rd_k", "%r_hk", dk_b), ("%rd_v", "%r_h", dv_b)]);
        if spec.reads {
            columns.push(("%rd_r", "%r_hk", dk_b));
        }
    }
    if matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_key) {
        columns.push(("%rd_g", "%r_h", g_bytes));
    }
    emit_heads(&mut body, spec, &columns);
    emit_launch_chunk(&mut body, spec, c, "%rd_row");
    emit_chunk_smem_setup(
        &mut body,
        "smem_cfwd",
        &[
            ("%r_g_addr", layout.g_off),
            ("%r_b_addr", layout.beta_off),
            ("%r_k_addr", layout.k_off),
            ("%r_v_addr", layout.v_off),
            ("%r_a_addr", layout.a_off),
            ("%r_t_addr", layout.t_off),
            ("%r_r_addr", layout.r_off),
        ],
    );
    emit_non_bw_lane_setup(&mut body);

    if uses_tma {
        body.emit(Line::scalar(Alu::MovU32, "%r_bars", [vreg_op("%r_smem_base")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tma_row0", [vreg_op("%r_cidx"), imm(6)]));
        emit_mbar_init(&mut body, "%r_bars", if v_overlaps_a { 2 } else { 1 });
        let mut init_tma = vec![("p_k", "%r_k_addr", dtype, dk_pad, None, "%r_hk")];
        if spec.reads {
            init_tma.push(("p_r", "%r_r_addr", dtype, dk_pad, None, "%r_hk"));
        }
        if !v_overlaps_a {
            init_tma.push(("p_v", "%r_v_addr", dtype, dv, None, "%r_h"));
        }
        if by_key {
            init_tma.push(("p_g", "%r_g_addr", MmaDType::Tf32, dk, None, "%r_h"));
        }
        emit_tma_4d_phase(&mut body, "%r_bars", &init_tma, "L_WU_TMA");
    } else {
        stage_tokens(&mut body, core_matrix, spec, ("%rd_k", "%r_k_addr"), (dk, dk_pad), token_stride(hk, dk), "K");
        if spec.reads {
            stage_tokens(&mut body, core_matrix, spec, ("%rd_r", "%r_r_addr"), (dk, dk_pad), token_stride(hk, dk), "R");
        }
        stage_tokens(&mut body, core_matrix, spec, ("%rd_v", "%r_v_addr"), (dv, dv), token_stride(hv, dv), "V");
        if by_key {
            stage_exponents(&mut body, dk, hv);
        }
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(c as u64)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_GB_DONE".into() }));
    body.emit(Line::scalar(Alu::MinU32, "%r_lr", [vreg_op("%r_tid"), vreg_op("%r_last")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_lr")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_tok", [vreg_op("%rd_row"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_tok"), imm(u64::from(hv) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
    body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
    if matches!(req.decay, DecayKind::PerHead) {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_addr"), vreg_op("%r_soff")]));
        emit_load_head_g_and_exp2(&mut body, spec.step_exponents, ex2, c * 4);
    }
    body.emit(Line::Label("L_GB_DONE".into()));
    if uses_tma {
        emit_mbar_wait(&mut body, "%r_bars", crate::codegen::inst::immediate(0), "L_WU_TMAW");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        if by_key {
            emit_g_tma_tail_fixup(&mut body, dk, THREADS, async_mma, "CFW");
        }
    } else {
        publish_copies(&mut body, async_mma);
    }
    if spec.step_exponents {
        emit_step_exponents_warp_scan(
            &mut body,
            ("%r_g_addr", 0),
            documents_within(spec),
            "L_WU_SE_DONE",
            |body| {
                body.emit(Line::scalar(ex2, "%f_dg", [vreg_op("%f_dg")]));
                body.emit(Line::scalar(ex2, "%f_old", [vreg_op("%f_old")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dg")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (c * 4) as i64 } }));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_old")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (c * 4 + 128) as i64 } }));
            },
        );
    }

    // 2. The Gram matrix `A[i, j] = beta_i sum_d R[i, d] K[j, d] 2^(g[i, d] - g[j, d])` (`R` the reads, else the keys)
    //    below the diagonal. A head-wide gate scales the completed product. Per-key gates factor
    //    at each 16-token boundary and use relative exponents inside the diagonal blocks.
    if by_key {
        gram::emit(&mut body, spec, dk_pad, core_matrix, uses_tma, THREADS, gram::Product::Solve);
    } else {
        emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, false, c, dk_pad, rows_addr, 0, c, dk_pad * 2, false, "%r_k_addr", 0, c, dk_pad * 2, RightOperand::KMajor, false, false);
        // Fuse `AS` directly in registers on `mma.sync` (zero drain->bar->re-read round-trip,
        // skips upper triangle `ex2` completely, row-hoisted `beta` & `g` once per row).
        let documents = documents_within(spec);
        let groups: Vec<u32> = if spec.step_exponents { (0..c / 8).rev().collect() } else { (0..c / 8).collect() };
        for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op(row), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr::from("%r_saddr") }));
            if decays && !spec.step_exponents {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_addr"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
            }
            if spec.step_exponents {
                body.emit(Line::scalar(Alu::MovF32, "%f_qv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            if documents {
                emit_document_first_row(&mut body, "%r_dfirst", row);
            }
            for &g in &groups {
                let f0 = g * 4 + ri * 2;
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
                if decays {
                    if spec.step_exponents {
                        super::lanes::emit_span_group_4_f32(
                            &mut body, "%r_g_addr", row, "%r_dc", "%f_qv", "%f_sg0", "%f_sg1", "%f_kv", g > 0,
                        );
                    } else {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_dc"), imm(4), vreg_op("%r_g_addr")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sg0".into(), "%f_sg1".into()], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
                for (ci, gcol) in [(0u32, "%f_sg0"), (1u32, "%f_sg1")] {
                    let f = f0 + ci;
                    if ci == 0 {
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_dc"), vreg_op(row)]));
                        if documents {
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_dc"), vreg_op("%r_dfirst")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
                        }
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_dc"), imm(1)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_idx"), vreg_op(row)]));
                        if documents {
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_idx"), vreg_op("%r_dfirst")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
                        }
                    }
                    body.emit(Line::scalar(Alu::SelpF32, &format!("%f_c{f}"), [vreg_op(&format!("%f_c{f}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_c{f}"), [vreg_op(&format!("%f_c{f}")), vreg_op("%f_old")]));
                    if decays {
                        if spec.step_exponents {
                            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op(gcol), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op("%p_in")]));
                        } else {
                            body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_gi"), vreg_op(gcol)]));
                            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
                        }
                        body.emit(Line::scalar(ex2, "%f_dg", [vreg_op("%f_dg")]));
                        body.emit(Line::scalar(Alu::MulF32, &format!("%f_c{f}"), [vreg_op(&format!("%f_c{f}")), vreg_op("%f_dg")]));
                    }
                }
                body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op(row), imm(c as u64), vreg_op("%r_dc")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_a_addr")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_c{f0}")), vreg_op(&format!("%f_c{}", f0 + 1))], addr: ins::Addr::from("%r_saddr") }));
            }
        }
    }
    // 3. The complete inverse in place, ready for both products.
    inverse::emit(&mut body, c, "%r_a_addr", "%r_tid", &Typed::BarSync { id: 0, threads: None, aligned: true });

    // 4. `T` in the tokens' dtype, its diagonal ones and above it zeros, to the tensor cores and the chunk's rows of
    //    `p_a` (a tail's rows none); the keys scaled in place to `beta_i K[i, d] 2^g[i(, d)]` and the values to
    //    `beta_i V[i, e]`. A packed chunk's keys past its first document zero: the entering state meets its first
    //    document's rows alone, `T` each document's block, so `W`'s rows past it zero.
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_row"), imm(token_stride(hv, c) * 2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_a")]));
    emit_each_element(&mut body, c, c / 8, THREADS, "TP", |body| {
        let pack = Alu::pack_16x2(dtype != MmaDType::F16);
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(5)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_a_addr"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &STAGE_F32[0..4])));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_saddr", 16), &STAGE_F32[4..8])));
        for p in 0..4usize {
            body.emit(Line::scalar(pack, &format!("%r_pk{p}"), [vreg_op(STAGE_F32[2 * p + 1]), vreg_op(STAGE_F32[2 * p])]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
        emit_tile_addr(body, core_matrix, "%r_t_addr", "%r_lr", "%r_lcb", c, c * 2);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
        emit_row_address(body, "%rd_dst", "%r_lr", token_stride(hv, c) * 2, "%r_lc", 16);
        body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
    });
    let fused_kg_ks = spec.key_tape && !spec.reads && by_key && dk.is_multiple_of(8);
    let pack = Alu::pack_16x2(dtype != MmaDType::F16);
    let emit_ks_v4_pair = |body: &mut Vec<Line>, p: usize, dst_reg: &str, docs: bool, doc_pred: &str| {
        body.emit(Line::scalar(ex2, "%f_dg", [vreg_op(STAGE_F32[8 + 2 * p])]));
        body.emit(Line::scalar(Alu::MulF32, "%f_qv", [vreg_op("%f_tmp"), vreg_op("%f_gi")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_qv", [vreg_op("%f_qv"), vreg_op("%f_dg")]));
        body.emit(Line::scalar(ex2, "%f_dg", [vreg_op(STAGE_F32[8 + 2 * p + 1])]));
        body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_old"), vreg_op("%f_gi")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_dg")]));
        body.emit(Line::scalar(pack, dst_reg, [vreg_op("%f_kv"), vreg_op("%f_qv")]));
        if docs {
            body.emit(Line::scalar(Alu::SelpB32, dst_reg, [vreg_op(dst_reg), imm(0), vreg_op(doc_pred)]));
        }
    };
    if spec.key_tape {
        // Emit pre-scaled `kg = K * 2^(g_last - g)` (masked to the chunk's last document) directly
        // from the already-resident SMEM tiles; when `!spec.reads`, fuse in-place `KS = beta * K * 2^g`
        // into the same 8-element `v4.b32` pass (zero second K/g SMEM pass and zero barrier between).
        let docs = documents_within(spec);
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_row"), imm(token_stride(hv, dk) * 2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_kg")]));
        emit_each_key_v4_g(&mut body, dk, THREADS, uses_tma, "%r_d", "KG", |body| {
            if fused_kg_ks {
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
            emit_tile_addr(body, core_matrix, "%r_k_addr", "%r_lr", "%r_lcb", c, dk_pad * 2);
            if fused_kg_ks {
                body.emit(Line::scalar(Alu::MovU32, "%r_aptr", [vreg_op("%r_saddr")]));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
            if docs {
                emit_last_document(body, "%p_doc", "%r_lr");
                if fused_kg_ks {
                    emit_first_document(body, "%p_in", "%r_lr");
                }
            }
            for p in 0..4usize {
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{p}").into() }));
                emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
                emit_unpack_16_to_f32(body, "%f_old", dtype);
                body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(STAGE_F32[2 * p]), vreg_op(STAGE_F32[8 + 2 * p])]));
                body.emit(Line::scalar(ex2, "%f_dg", [vreg_op("%f_dg")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_qv", [vreg_op("%f_tmp"), vreg_op("%f_dg")]));
                body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(STAGE_F32[2 * p + 1]), vreg_op(STAGE_F32[8 + 2 * p + 1])]));
                body.emit(Line::scalar(ex2, "%f_dg", [vreg_op("%f_dg")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_old"), vreg_op("%f_dg")]));
                body.emit(Line::scalar(pack, &format!("%r_pk{p}"), [vreg_op("%f_kv"), vreg_op("%f_qv")]));
                if docs {
                    body.emit(Line::scalar(Alu::SelpB32, &format!("%r_pk{p}"), [vreg_op(&format!("%r_pk{p}")), imm(0), vreg_op("%p_doc")]));
                }
                if fused_kg_ks {
                    emit_ks_v4_pair(body, p, &format!("%b_ks{p}"), docs, "%p_in");
                }
            }
            emit_row_address(body, "%rd_dst", "%r_lr", token_stride(hv, dk) * 2, "%r_lc", 16);
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
            body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
            if fused_kg_ks {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%b_ks0"), vreg_op("%b_ks1"), vreg_op("%b_ks2"), vreg_op("%b_ks3")], addr: ins::Addr::from("%r_aptr") }));
            }
        });
        if !fused_kg_ks {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
    }
    if req.decay == DecayKind::PerHead {
        // The second vector in the aligned exponent piece holds 2^g.
        body.emit(Line::scalar(Alu::AddU32, "%r_g_addr", [vreg_op("%r_g_addr"), imm((c * 4) as u64)]));
    }
    let emit_scale_tile = |body: &mut Vec<Line>, source: &'static str, width: u32, pitch: u32, decay: DecayKind, mask: bool, tag: &str| {
        if !matches!(decay, DecayKind::PerKeyDim) && width.is_multiple_of(16) && c == 64 {
            body.emit(Line::scalar(Alu::AndB32, "%r_lr", [vreg_op("%r_tid"), imm(63)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_lc", [vreg_op("%r_tid"), imm(6)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_lc", [vreg_op("%r_lc"), imm((width / 2) as u64)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dg".into()], addr: ins::Addr::from("%r_saddr") }));
            if matches!(decay, DecayKind::PerHead) {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_addr"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), vreg_op("%f_tmp")]));
            }
            if mask {
                emit_first_document(body, "%p_doc", "%r_lr");
                body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
            }
            super::chunk_bwd::emit_row_scale_v4_16b(
                body, core_matrix, dtype, source, width, pitch, "%f_qv", "%f_kv", "%f_dg",
            );
        } else if matches!(decay, DecayKind::PerKeyDim) && width.is_multiple_of(8) {
            emit_each_element(body, c, width / 8, THREADS, tag, |body| {
                body.emit(Line::scalar(Alu::ShlB32, "%r_d", [vreg_op("%r_lc"), imm(3)]));
                emit_load_g_pair(
                    body, ChunkReadout::After, vreg_op("%r_lr"), "%r_d", dk, uses_tma,
                    &STAGE_F32[8..16],
                );
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                emit_tile_addr(body, core_matrix, source, "%r_lr", "%r_lcb", c, pitch);
                body.emit(Line::scalar(Alu::MovU32, "%r_aptr", [vreg_op("%r_saddr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_aptr") }));
                if mask {
                    emit_first_document(body, "%p_doc", "%r_lr");
                }
                for p in 0..4usize {
                    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{p}").into() }));
                    emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                    body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
                    emit_unpack_16_to_f32(body, "%f_old", dtype);
                    emit_ks_v4_pair(body, p, &format!("%r_pk{p}"), mask, "%p_doc");
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_aptr") }));
            });
        } else {
            let tile = WyTile { matrix: core_matrix, dtype, source, pitch };
            emit_each_quad(body, c, width, THREADS, tag, |body| {
                if mask {
                    emit_first_document(body, "%p_doc", "%r_lr");
                }
                tile.load(body);
                body.emit(Line::scalar(Alu::MovU32, "%r_aptr", [vreg_op("%r_saddr")]));
                tile.scale(body, decay, width, uses_tma, true, mask);
                emit_pack_quad(body, QUAD, dtype);
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_aptr") }));
            });
        }
    };

    // 5. `W = T (beta K 2^g)` and `U = T (beta V)` stored as each product finishes.
    let mut slice_widths = Vec::new();
    let mut used_a_scratch = false;
    let mut emit_wy_product = |body: &mut Vec<Line>, (dst, src, base, name): (&str, &str, &str, &str), (width, padded): (u32, u32), k_scratch_pre: Option<bool>| {
        body.emit(Line::scalar(Alu::MulLoU64, src, [vreg_op("%rd_row"), imm(token_stride(hv, width) * 2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op(src), vreg_op(dst)]));
        let mut off = 0;
        while off < padded {
            let n = product_columns(family, dtype, padded - off);
            slice_widths.push(n);
            let slice = slice_byte_offset(off, c, padded * 2, true, core_matrix, 2);
            emit_chunk_product(body, (family, core_matrix), SLICE, dtype, false, n, c, "%r_t_addr", 0, c, c * 2, false, base, slice, c, padded * 2, RightOperand::NMajor, false, false);
            let tag = format!("{name}_V4_{off}");
            let scratch = if let Some(pre) = k_scratch_pre {
                let sc_reg = if off == 0 {
                    "%r_k_addr"
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_aptr", [vreg_op("%r_k_addr"), imm((off * 128) as u64)]));
                    "%r_aptr"
                };
                Some((sc_reg, tag.as_str(), pre))
            } else if n <= 128 {
                let pre = used_a_scratch;
                used_a_scratch = true;
                Some(("%r_a_addr", tag.as_str(), pre))
            } else if off == 0 && n == padded {
                Some((base, tag.as_str(), true))
            } else {
                None
            };
            emit_store_product(body, family, (dtype, spec.io_dtype), n, off, width, token_stride(hv, width), ProductOutput::Narrow, scratch);
            off += n;
        }
    };
    if v_overlaps_a {
        publish_tiles(&mut body, true);
        body.emit(Line::scalar(Alu::AddU32, "%r_fbar", [vreg_op("%r_bars"), imm(8)]));
        emit_tma_4d_phase(&mut body, "%r_fbar", &[("p_v", "%r_v_addr", dtype, dv, None, "%r_h")], "L_WU_TMA_V");
        emit_scale_tile(&mut body, rows_addr, dk, dk_pad * 2, req.decay, documents_within(spec), "KS");
        publish_tiles(&mut body, async_mma);
        emit_wy_product(&mut body, ("%rd_w", "%rd_wc", "%r_k_addr", "W"), (dk, dk_pad), Some(true));
        emit_mbar_wait(&mut body, "%r_fbar", crate::codegen::inst::immediate(0), "L_WU_TMAW_V");
        emit_scale_tile(&mut body, "%r_v_addr", dv, dv * 2, DecayKind::None, false, "VS");
        publish_tiles(&mut body, async_mma);
        emit_wy_product(&mut body, ("%rd_u", "%rd_uc", "%r_v_addr", "U"), (dv, dv), Some(false));
    } else {
        if !fused_kg_ks {
            emit_scale_tile(&mut body, rows_addr, dk, dk_pad * 2, req.decay, documents_within(spec), "KS");
        }
        emit_scale_tile(&mut body, "%r_v_addr", dv, dv * 2, DecayKind::None, false, "VS");
        publish_tiles(&mut body, async_mma);
        emit_wy_product(&mut body, ("%rd_w", "%rd_wc", rows_addr, "W"), (dk, dk_pad), None);
        emit_wy_product(&mut body, ("%rd_u", "%rd_uc", "%r_v_addr", "U"), (dv, dv), None);
    }
    emit_pdl_exit(&mut body, req.uses_pdl);

    let mut reg_decls = chunk_base_registers(
        &[],
        &[
            "%r_cidx", "%r_b_addr", "%r_k_addr", "%r_v_addr", "%r_a_addr", "%r_t_addr", "%r_r_addr",
            "%r_fbar", "%r_d", "%r_dcb", "%r_aptr", "%r_row",
        ],
        &[
            "%rd_k", "%rd_v", "%rd_beta", "%rd_g", "%rd_r", "%rd_w", "%rd_u", "%rd_a", "%rd_kg",
            "%rd_row", "%rd_tok", "%rd_src", "%rd_dst", "%rd_wc", "%rd_uc",
        ],
        &["%f_sum", "%f_qv", "%f_kv", "%f_gj"],
        (family, dtype),
        slice_widths,
    );
    if fused_kg_ks {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_ks0", "%b_ks1", "%b_ks2", "%b_ks3"]));
    }
    if by_key {
        reg_decls.extend(gram::registers(0));
    } else if spec.step_exponents {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]));
    }
    reg_decls.extend(inverse::registers(c));
    finalize_planned_recurrence_kernel(
        Emitter::ChunkForwardWeighted,
        facts,
        planned,
        1,
        Some("smem_cfwd".into()),
        reg_decls,
        body,
    )
}

/// Shared memory of the delta rule's state launch (`emit_recurrence_chunk_fwd_h_ptx`): after the header, the state's
/// block `F32 [Dk_pad, Bv]` and, under the delta rule, its copy in the tokens' dtype (the tensor cores' layout, `W H`'s
/// operand; the linear rule reads none, its region empty), then `stages` stages of a
/// chunk's operands, each the chunk's exponents (`F32 [C]`, a key dimension's `[C, Dk]`), keys and `W` (`[C,
/// Dk_pad]`) and `U`'s block (`[C, Bv]`, replaced by `V_new`'s once formed), offsets from the stage's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkFwdHLayout {
    pub h32_off: u32,
    pub h16_off: u32,
    pub ring_off: u32,
    pub g_off: u32,
    pub b_off: u32,
    pub k_off: u32,
    pub w_off: u32,
    pub u_off: u32,
    pub stage_bytes: u32,
    pub total_bytes: u32,
}

/// The layout of the state launch of `decay` over keys of `key_dim`, a block of `value_block` values, `stages` stages:
/// the delta rule's (`delta_rule`) its WY form's `W` beside the keys, the linear rule's none, and its write gate's
/// row a stage where it has one (`gated`).
pub fn derive_chunk_fwd_h_layout(
    decay: DecayKind,
    delta_rule: bool,
    gated: bool,
    key_dim: u32,
    value_block: u32,
    stages: u32,
) -> Result<ChunkFwdHLayout, RecurrencePlanError> {
    derive_chunk_fwd_h_layout_bytes(decay, delta_rule, gated, key_dim, value_block, stages, 2, false)
}

#[allow(clippy::too_many_arguments)]
fn derive_chunk_fwd_h_layout_bytes(
    decay: DecayKind,
    delta_rule: bool,
    gated: bool,
    key_dim: u32,
    value_block: u32,
    stages: u32,
    elem_bytes: u32,
    terminal_gate: bool,
) -> Result<ChunkFwdHLayout, RecurrencePlanError> {
    let (mut tiles, dk) = chunk_storage(key_dim)?;
    let h32_off = tiles.tile(dk, value_block, 4)?;
    let h16_off = tiles.tile(dk, if delta_rule { value_block } else { 0 }, elem_bytes)?;

    let mut stage = SmemStorage::new(TILE_ALIGNMENT)?;
    let g_off = if terminal_gate {
        stage.tile(1, key_dim, 4)?
    } else {
        stage.tile(CHUNK, gate_columns(decay, key_dim, 1), 4)?
    };
    let b_off = stage.tile(CHUNK, u32::from(gated), 4)?;
    let k_off = stage.tile(CHUNK, dk, elem_bytes)?;
    let w_off = stage.tile(CHUNK, if delta_rule { dk } else { 0 }, elem_bytes)?;
    let u_off = stage.tile(CHUNK, value_block, elem_bytes)?;
    let stage_bytes = stage.bytes();
    let ring_off = tiles.tile(stages, stage_bytes, 1)?;
    let total_bytes = tiles.bytes();
    Ok(ChunkFwdHLayout { h32_off, h16_off, ring_off, g_off, b_off, k_off, w_off, u_off, stage_bytes, total_bytes })
}

/// The state walk serializes the chunks of a head, but its value columns are independent. Count
/// sequential product slices across waves of resident CTAs. Splitting a head helps where it fills
/// idle SMs or lets more warpgroups share an SM. Account for both buffers whenever a second
/// stage fits, so the multiplier never has to wait for a serial refill. For equal numbers of
/// slices, expose more independent warpgroups and balance the longest
/// walk against the cost of reloading K and W in each CTA.
fn plan_chunk_fwd_h_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdHLayout, u32), RecurrencePlanError> {
    let facts = super::chunk_facts(facts)?;
    check_chunk_request(spec, facts, ChunkStage::H)?;
    let req = spec.req;
    let (dk, dv, hv) = (req.key_dim, req.value_dim, req.num_heads);
    let walks = if spec.slots.independent { spec.requested_chunks } else { 1 };
    let heads = u64::from(req.batch) * u64::from(hv) * u64::from(walks);
    let base_buffers = spec.stages(2);
    let eb = chunk_elem_bytes(req.dtype);
    let terminal_g = spec.terminal_gate();
    let min_stacked = if super::chunk_bwd::chunk_uses_async_mma(facts.family, spec) {
        SLICE_COLUMNS
    } else {
        32
    };
    let build_layout = |bv: u32, stages: u32| -> Option<ChunkFwdHLayout> {
        let mut layout = derive_chunk_fwd_h_layout_bytes(
            req.decay, req.delta_rule, spec.gated, dk, bv, stages, eb, terminal_g,
        ).ok()?;
        if !spec.slots.forked() || layout.total_bytes > facts.max_smem_bytes {
            let bytes = carry_register_bytes(facts, req.decay, layout.h16_off - layout.h32_off, 0);
            layout.h16_off -= bytes;
            layout.ring_off -= bytes;
            layout.total_bytes -= bytes;
        }
        (layout.total_bytes <= facts.max_smem_bytes).then_some(layout)
    };
    let (bv, mut stages, mut layout, _, base_grid) = value_blocks(req)
        .filter_map(|bv| {
            let (stages, layout) = (1..=base_buffers)
                .rev()
                .find_map(|s| build_layout(bv, s).map(|l| (s, l)))?;
            let blocks = heads * u64::from(dv / bv);
            let grid = super::state_grid(facts, THREADS, layout.total_bytes, 0, blocks, (dk, bv, min_stacked))?;
            let slices = grid.waves * u64::from(bv.div_ceil(SLICE_COLUMNS));
            Some((bv, stages, layout, slices, grid))
        })
        .min_by_key(|(bv, _, _, slices, grid)| {
            (*slices, std::cmp::Reverse(grid.active), grid.work, std::cmp::Reverse(*bv))
        })
        .ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let smem_cta_tier = |bytes| facts.shared_residency(THREADS, bytes);
    let blocks = heads * u64::from(dv / bv);
    let base_tier = smem_cta_tier(layout.total_bytes);
    // On TMA walks the extra groups are independent. Where the whole grid
    // fits a single wave, prefetch can use SMEM that no sibling CTA needs.
    let needed_tier = if facts.supports_tma && !spec.key_tape
        && !super::chunk_bwd::chunk_uses_async_mma(facts.family, spec)
    {
        base_tier.min(blocks.div_ceil(u64::from(facts.multiprocessors)).max(1) as u32)
    } else {
        base_tier
    };
    let max_buffers = spec.stages(4);
    if stages == 2 && max_buffers > 2 {
        for cand_s in (3..=max_buffers).rev() {
            if let Some(cand_layout) = build_layout(bv, cand_s)
                && smem_cta_tier(cand_layout.total_bytes) >= needed_tier
                && let Some(cand_grid) =
                    super::state_grid(facts, THREADS, cand_layout.total_bytes, 0, blocks, (dk, bv, min_stacked))
                && cand_grid.waves <= base_grid.waves
                && cand_grid.work <= base_grid.work
            {
                stages = cand_s;
                layout = cand_layout;
                break;
            }
        }
    }
    // Dedicated unscaled `V_new` writeback scratch outside the ring (`c * bv * 2` bytes) for
    // coalesced delta-rule `on_values` walks when it preserves per-SM CTA capacity and waves:
    // eliminates the pre-`dual_vn` barrier and lets `VN_V4` + `H_V4` stores overlap next-chunk TMA.
    let vn_scratch_eligible = req.delta_rule
        && stages >= 2
        && eb == 2
        && bv.is_multiple_of(8)
        && bv <= 64
        && !terminal_g
        && !matches!(req.decay, DecayKind::PerKeyDim)
        && (!matches!(req.decay, DecayKind::None) || spec.gated || spec.requested_chunks > 0);
    let mut vn_off = 0u32;
    if vn_scratch_eligible {
        let cand_off = layout.total_bytes;
        let vn_bytes = align_up(CHUNK * bv * 2, TILE_ALIGNMENT);
        let cand_total = cand_off.saturating_add(vn_bytes);
        if cand_total <= facts.max_smem_bytes
            && smem_cta_tier(cand_total) >= needed_tier
            && let Some(cand_grid) =
                super::state_grid(facts, THREADS, cand_total, 0, blocks, (dk, bv, min_stacked))
            && cand_grid.waves <= base_grid.waves
            && cand_grid.work <= base_grid.work
        {
            vn_off = cand_off;
            layout.total_bytes = cand_total;
        }
    }
    let io = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    // The delta rule's `W` beside its keys and `U` (the WY launch's); the linear rule's values alone, its update
    // theirs as they come (`V_new = U`).
    let mut params = vec![pointer("p_k")];
    let mut arg_specs = vec![leading_operand(io, spec.key_heads(), dk)];
    if req.delta_rule {
        params.push(pointer("p_w"));
        arg_specs.push(token_operand(io, hv, dk));
    }
    params.push(pointer("p_u"));
    arg_specs.push(token_operand(io, hv, dv));
    // The linear rule's write gate, which scales its decayed keys (`ChunkRecurrenceBwdSpec::gated`).
    if spec.gated {
        params.push(pointer("p_beta"));
        arg_specs.push(token_vector(hv));
    }
    if let Some(g) = decay_operand(req.decay, hv, dk) {
        params.push(pointer("p_g"));
        arg_specs.push(g);
    }
    let state = head_state(hv, dk, dv);
    let ChunkSlots { given, held, entries, independent, .. } = spec.slots;
    if req.has_state_in {
        // A forked call's given memories in the entering state's place (`ChunkSlots`).
        params.push(pointer("p_h0"));
        arg_specs.push(if spec.slots.forked() { slot_states(hv, dk, dv, given) } else { state });
    }
    push_chunk_table(spec, &mut params, &mut arg_specs);
    if entries > 0 {
        // Each document's entry write, added to the memory it enters (`ChunkSlots::entries`).
        params.push(pointer("p_entries"));
        arg_specs.push(slot_states(hv, dk, dv, entries));
    }
    let mut ret_specs = vec![chunk_states(spec, dv)];
    params.push(pointer("p_h_chunks"));
    if req.delta_rule {
        params.push(pointer("p_v_new"));
        ret_specs.push(token_operand(io, hv, dv));
    }
    if req.has_state_out {
        params.push(pointer("p_h_final"));
        ret_specs.push(state);
    }
    if held > 0 {
        params.push(pointer("p_held"));
        ret_specs.push(slot_states(hv, dk, dv, held));
    }
    let v_fastest = !independent && u64::from(req.batch) * u64::from(hv) <= u64::from(CUDA_MAX_GRID_YZ);
    let mut tma_params = Vec::new();
    if uses_chunk_tma(facts.family, spec) {
        let dk_pad = align_up(dk, CHUNK);
        let tok_dt = mma_dtype_to_tma_dtype(req.dtype);
        tma_params.push(("p_k", dk_pad, tok_dt, 2));
        if req.delta_rule {
            tma_params.push(("p_w", dk_pad, tok_dt, 2));
        }
        tma_params.push(("p_u", bv, tok_dt, 2));
        if matches!(req.decay, DecayKind::PerKeyDim) && !terminal_g {
            tma_params.push(("p_g", dk, TmaDataType::Float32, 4));
        }
    }
    let launch = ChunkLaunch {
        shape: format!(
            "_bv{bv}_s{stages}{}{}",
            if terminal_g { "_kg" } else { "" },
            if vn_off > 0 { "_vn" } else { "" },
        ),
        params,
        arg_specs,
        ret_specs,
        tma_params,
        grid_rules: if independent {
            [chunk_grid(spec), value_head_rows(hv), GridDimRule::Fixed(dv / bv)]
        } else if v_fastest {
            [GridDimRule::Fixed(dv / bv), value_head_rows(hv), GridDimRule::Fixed(1)]
        } else {
            [value_head_rows(hv), GridDimRule::Fixed(dv / bv), GridDimRule::Fixed(1)]
        },
        value_block: bv,
        stages,
        smem_bytes: layout.total_bytes,
        tile_n: bv.min(SLICE_COLUMNS),
    };
    Ok((planned_chunk_launch(spec, facts, ChunkStage::H, launch)?, layout, vn_off))
}

/// Plans the delta rule's state launch under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_fwd_h_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_fwd_h_internal(spec, facts).map(|(planned, _, _)| planned)
}

/// Emits the delta rule's state launch for `spec`'s target.
pub fn emit_recurrence_chunk_fwd_h_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_fwd_h_ptx_with_facts(spec, facts)
}

struct ChunkFwdVars {
    plan: RecurrenceLaunchPlan,
    req: RecurrencePlanRequest,
    family: ProductPath,
    dtype: MmaDType,
    eb: u32,
    eb_shift: u32,
    core_matrix: bool,
    async_mma: bool,
    c: u32,
    dk: u32,
    dv: u32,
    bv: u32,
    hv: u32,
    hk: u32,
}

impl ChunkFwdVars {
    fn from(spec: ChunkRecurrenceBwdSpec, planned: &PlannedRecurrenceKernel) -> Result<Self, RecurrencePlanError> {
        let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
        let (req, family) = (spec.req, plan.family);
        let (eb, eb_shift, core_matrix) = super::chunk_bwd::chunk_layout_elem(family, spec);
        Ok(Self {
            plan,
            req,
            family,
            dtype: req.dtype,
            eb,
            eb_shift,
            core_matrix,
            async_mma: super::chunk_bwd::chunk_uses_async_mma(family, spec),
            c: CHUNK,
            dk: req.key_dim,
            dv: req.value_dim,
            bv: plan.value_block,
            hv: req.num_heads,
            hk: spec.key_heads(),
        })
    }
}

/// Emits the delta rule's state launch (`ChunkState` of the delta rule) under explicit [`NvidiaTargetFacts`]: a CTA a
/// value head's block of values (`ctaid.x` the batch's row of value heads, `ctaid.y` the block), its keys `[B, T,
/// Hk, Dk]`, `W [B, T, Hv, Dk]` and `U [B, T, Hv, Dv]` (the chunked WY launch's; the linear rule's, `delta_rule`
/// false, its values `U` alone, its update theirs as they come and no `V_new`), each chunk's cumulative base-2 log
/// decays with a decay and the entering state `F32 [B, Hv, Dk, Dv]` with `has_state_in`; its results each chunk's
/// entering state `F32 [B, Hv, NC, Dk, Dv]`, `V_new [B, T, Hv, Dv]` in the tokens' dtype and, with
/// `has_state_out`, the final state `F32 [B, Hv, Dk, Dv]`. A forked call (`ChunkSlots`) gives its memories in the
/// entering state's place, `F32 [B, S', Hv, Dk, Dv]`, and its forks table after its chunk table: each document
/// enters the table slot its first chunk names, and a storing one leaves its final in its held slot, `F32 [B, H, Hv,
/// Dk, Dv]` after the final state, which only a later document of the row enters (every slot zero until stored).
pub fn emit_recurrence_chunk_fwd_h_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout, vn_off) = plan_chunk_fwd_h_internal(spec, facts)?;
    let ChunkFwdVars { plan, req, family, dtype, eb, eb_shift, core_matrix, async_mma, c, dk, dv, bv, hv, hk } =
        ChunkFwdVars::from(spec, &planned)?;
    // The bytes between a value head's tokens' rows of `V_new`, every value head's between them.
    let io_eb = spec.io_dtype.element_bytes();
    let value_rows = token_stride(hv, dv) * u64::from(io_eb);
    let dk_pad = align_up(dk, 64);
    let carry = Carry { family, core_matrix, padded: dk_pad, values: bv, registers: layout.h32_off == layout.h16_off };
    let decays = !matches!(req.decay, DecayKind::None);
    let pack = Alu::pack_16x2(dtype != MmaDType::F16);
    let slots = [
        ("%r_g_addr", layout.g_off),
        ("%r_b_addr", layout.b_off),
        ("%r_k_addr", layout.k_off),
        ("%r_w_addr", layout.w_off),
        ("%r_u_addr", layout.u_off),
    ];

    let mut body = Vec::<Line>::with_capacity(1024);
    // The delta rule's `W` and `V_new`; the linear rule's update its values as they come (`V_new = U`).
    let delta = req.delta_rule;
    let uses_tma = uses_chunk_tma(family, spec);
    let by_key_h = matches!(req.decay, DecayKind::PerKeyDim);
    let terminal_g = spec.terminal_gate();
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    let gated = spec.gated;
    let (forked, given, held) = (spec.slots.forked(), spec.slots.given, spec.slots.held);
    let independent = spec.slots.independent;
    let v_fastest = !independent && matches!(planned.formal_abi.grid_rules[0], GridDimRule::Fixed(_));
    let axes = if independent { [ins::Axis::Y, ins::Axis::Z] } else if v_fastest { [ins::Axis::Y, ins::Axis::X] } else { [ins::Axis::X, ins::Axis::Y] };
    let slot_tables = ("%rd_h0", if held > 0 { "%rd_held" } else { "%rd_h0" });
    let entered = spec.slots.entries > 0;
    if !uses_tma {
        emit_load_global_ptrs(&mut body, &[("%rd_k", "p_k"), ("%rd_u", "p_u")]);
        if delta {
            emit_load_global_ptr(&mut body, "%rd_w", "p_w");
        }
    }
    emit_load_global_ptr(&mut body, "%rd_hc", "p_h_chunks");
    for (flag, reg, param) in [
        (delta, "%rd_vn", "p_v_new"),
        (gated, "%rd_beta", "p_beta"),
        (matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_key_h) || terminal_g, "%rd_g", "p_g"),
        (req.has_state_in, "%rd_h0", "p_h0"),
        (req.has_state_out, "%rd_hf", "p_h_final"),
        (held > 0, "%rd_held", "p_held"),
        (entered, "%rd_entries", "p_entries"),
    ] {
        if flag {
            emit_load_global_ptr(&mut body, reg, param);
        }
    }
    emit_chunk_tid_prologue(&mut body, spec, c);
    super::emit_value_stripe(&mut body, axes, bv);
    let mut columns: Vec<(&str, &str, u64)> = Vec::new();
    let (dk_b, dv_b) = (u64::from(dk) * u64::from(io_eb), u64::from(dv) * u64::from(io_eb));
    if !uses_tma {
        columns.extend([("%rd_k", "%r_hk", dk_b), ("%rd_u", "%r_h", dv_b)]);
        if delta {
            columns.push(("%rd_w", "%r_h", dk_b));
        }
    }
    if delta {
        columns.push(("%rd_vn", "%r_h", dv_b));
    }
    if gated {
        columns.push(("%rd_beta", "%r_h", 4));
    }
    if matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_key_h) || terminal_g {
        columns.push(("%rd_g", "%r_h", if by_key_h { u64::from(dk) * 4 } else { 4 }));
    }
    emit_heads(&mut body, spec, &columns);
    emit_chunk_smem_setup(
        &mut body,
        "smem_cfwd",
        &[
            ("%r_ring", layout.ring_off),
            ("%r_carry_addr", layout.h32_off),
            ("%r_h16_addr", layout.h16_off),
        ],
    );
    if vn_off > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_vn_addr", [vreg_op("%r_smem_base"), imm(vn_off as u64)]));
    }
    // The head's state block and the values' block of the head's tokens.
    emit_wide_index_bytes(&mut body, "%rd_h_bh", "%r_bh", state_head_bytes(dk, dv, 4));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_voff4", [vreg_op("%r_voff"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_h_bh", [vreg_op("%rd_h_bh"), vreg_op("%rd_voff4")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_voff"), imm(io_eb as u64)]));
    if !uses_tma {
        body.emit(Line::scalar(Alu::AddU64, "%rd_u_v", [vreg_op("%rd_u"), vreg_op("%rd_tmp")]));
    }
    if uses_tma {
        body.emit(Line::scalar(Alu::MovU32, "%r_bars", [vreg_op("%r_smem_base")]));
        emit_mbar_init(&mut body, "%r_bars", plan.stages);
    }
    if delta {
        body.emit(Line::scalar(Alu::AddU64, "%rd_vn_v", [vreg_op("%rd_vn"), vreg_op("%rd_tmp")]));
    }
    let tape_bytes = spec.tape_dtype().element_bytes();
    let offset = if spec.tape_dtype() != ReductionIoDType::F32 { "%rd_tmp" } else { "%rd_voff4" };
    body.emit(Line::scalar(Alu::AddU64, "%rd_hc", [vreg_op("%rd_hc"), vreg_op(offset)]));
    // A document's first chunk owns the whole interval up to the next load. A chunk
    // with no store clears only its own unused slot. No CTA reads another CTA's output.
    let clear_slot = |body: &mut Vec<Line>| {
        for value in QUAD {
            body.emit(Line::scalar(Alu::MovF32, value, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        emit_each_quad(body, dk, bv, THREADS, "HZ", |body| {
            emit_slot_element(body, dv);
            body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", &QUAD)));
        });
    };
    if independent {
        body.emit(Line::scalar(Alu::MovU32, "%r_begin", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::AddU32, "%r_stop", [vreg_op("%r_begin"), imm(1)]));
        emit_fork_entry(&mut body, spec, "%r_begin");
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_left", [vreg_op("%r_fstore"), imm(0)]));
        body.emit(Line::guarded("%p_left", false, Typed::Bra { target: "L_SLOT_OWNED".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_fheld", [vreg_op("%r_stop"), imm(given as u64)]));
        emit_slot_block(&mut body, spec, (hv, dk, dv), "%r_fheld", slot_tables, "%rd_voff4");
        clear_slot(&mut body);
        body.emit(Line::Label("L_SLOT_OWNED".into()));
        // Chunk zero also owns a prefix with no entering slot. Padding at the end
        // belongs to the last walk, which keeps its final and zeros the unused tape.
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_begin"), imm(0)]));
        body.emit(Line::scalar(Alu::OrPred, "%p_enter", [vreg_op("%p_enter"), vreg_op("%p_done")]));
        body.emit(Line::guarded("%p_enter", true, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::Label("L_OWNER".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_stop"), vreg_op("%r_NC")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_INTERVAL".into() }));
        let bytes = fork_words(spec.slots) * 4;
        body.emit(Line::scalar(Alu::AddU64, "%rd_ft", [vreg_op("%rd_ft"), imm(bytes as u64)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%r_fload".into()], addr: ins::Addr::from("%rd_ft") }));
        body.emit(Line::scalar(Alu::SetpGeS32, "%p_enter", [vreg_op("%r_fload"), imm(0)]));
        body.emit(Line::guarded("%p_enter", false, Typed::Bra { target: "L_INTERVAL".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_stop", [vreg_op("%r_stop"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_OWNER".into() }));
        body.emit(Line::Label("L_INTERVAL".into()));
        body.emit(Line::scalar(Alu::SubU32, "%r_steps", [vreg_op("%r_stop"), vreg_op("%r_begin")]));
    }
    emit_non_bw_lane_setup(&mut body);

    // The state's block, `[Dk_pad, Bv]`: the entering state's or zeros, the rows past the keys zero (a forked call's
    // first document enters its own slot).
    let enter = |body: &mut Vec<Line>, tag: &str, source: Option<&str>, add_entry: bool| {
        carry.state(body, tag, Access::Write, |body, values, _| {
            let n = values.len();
            for value in values {
                body.emit(Line::scalar(Alu::MovF32, value, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            if let Some(base) = source {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(dk as u64)]));
                if forked {
                    body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_reset")]));
                }
                emit_block_element(body, base, dv, 4);
                body.emit(Line::guarded("%p_in", false, Typed::read(ins::Space::Global, PtxTy::F32, "%rd_ptr", values)));
                if spec.slots.turns > 0 {
                    super::heads::emit_slot_turn(body, spec.slots.turns, values, false, |body, peer| {
                        body.emit(Line::scalar(Alu::XorB32, "%r_lr", [vreg_op("%r_lr"), imm(1)]));
                        emit_slot_element(body, dv);
                        body.emit(Line::guarded("%p_turn", false, Typed::read(ins::Space::Global, PtxTy::F32, "%rd_ptr", peer)));
                        body.emit(Line::scalar(Alu::XorB32, "%r_lr", [vreg_op("%r_lr"), imm(1)]));
                    });
                }
            }
            if add_entry {
                emit_entry_element(body, (dk, dv));
                let extra = &STAGE_F32[4..4 + n];
                body.emit(Line::guarded("%p_entered", false, Typed::read(ins::Space::Global, PtxTy::F32, "%rd_ptr", extra)));
                for (value, term) in values.iter().zip(extra) {
                    body.emit(Line::guarded("%p_entered", false, Typed::Scalar { op: Alu::AddF32, dst: ins::Reg::from(&value[..]), srcs: vec![vreg_op(value), vreg_op(term)] }));
                }
            }
        });
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    };
    let initial = req.has_state_in && !forked;
    if initial {
        body.emit(Line::scalar(Alu::AddU64, "%rd_h0", [vreg_op("%rd_h0"), vreg_op("%rd_h_bh")]));
    }
    enter(&mut body, "H0", initial.then_some("%rd_h0"), false);
    if held > 0 && !independent {
        // Each held slot's block zero until a document stores it.
        body.emit(Line::scalar(Alu::MovU32, "%r_fstore", [imm(0)]));
        body.emit(Line::Label("L_HELD_ZERO".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_fstore"), imm(held as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_HELD_ZEROED".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_fload", [vreg_op("%r_fstore"), imm((given + 1) as u64)]));
        emit_slot_block(&mut body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff4");
        clear_slot(&mut body);
        body.emit(Line::scalar(Alu::AddU32, "%r_fstore", [vreg_op("%r_fstore"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_HELD_ZERO".into() }));
        body.emit(Line::Label("L_HELD_ZEROED".into()));
    }

    // The prefetch ring advances within this walk. The operand tables and state tape
    // always use the absolute chunk number within the batch row.
    fn chunk_at<'a>(body: &mut Vec<Line>, step: &'a str, independent: bool) -> &'a str {
        if independent {
            body.emit(Line::scalar(Alu::AddU32, "%r_chunk", [vreg_op("%r_begin"), vreg_op(step)]));
            "%r_chunk"
        } else {
            step
        }
    }
    // Copies a chunk's operands (`emit_load_chunk`): its exponents and write gate (a tail's past its last token its
    // last one's), keys, `W` and `U`'s block (a tail's rows zero).
    let needs_scalar_async = matches!(req.decay, DecayKind::PerHead) || gated || terminal_g;
    let async_scalar = !spec.step_exponents;
    let sync_ring = !uses_tma && spec.mixed_whole() && plan.stages == 1;
    let copies = if sync_ring {
        Copies::Sync
    } else if !uses_tma {
        Copies::CpAsync { tensor_cores: core_matrix }
    } else if needs_scalar_async {
        Copies::TmaWithScalar { bars: "%r_bars", bar: "%r_fbar", async_scalar }
    } else {
        Copies::Tma { bars: "%r_bars", bar: "%r_fbar" }
    };
    let defer_stores = matches!(copies, Copies::TmaWithScalar { .. })
        && spec.requested_chunks == 0
        && delta
        && vn_off > 0
        && carry.coalesces_tape(spec);
    let load = |body: &mut Vec<Line>, step: &str, suffix: &str| {
        let chunk = chunk_at(body, step, independent);
        // A value head's scalar a token, `F32 [B, T, Hv]` at `src`, to its row of the stage at `off`.
        let emit_scalar_rows = |body: &mut Vec<Line>, async_copy: bool| {
            let stride_bytes = u64::from(hv) * 4;
            if terminal_g {
                body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(layout.g_off as u64)]));
                super::chunk_bwd::emit_terminal_g_row(body, dk, hv, async_copy, suffix);
            } else if matches!(req.decay, DecayKind::PerHead) {
                super::chunk_bwd::emit_ring_scalar_row(
                    body, c, "%rd_g", layout.g_off, stride_bytes, "GPH", suffix, spec.step_exponents, async_copy,
                );
            }
            if gated {
                super::chunk_bwd::emit_ring_scalar_row(
                    body, c, "%rd_beta", layout.b_off, stride_bytes, "GB", suffix, false, async_copy,
                );
            }
        };
        if uses_tma {
            if needs_scalar_async {
                emit_load_chunk(body, spec, c, chunk, "%rd_load");
                emit_scalar_rows(body, async_scalar);
            }
            let issue_tma = |body: &mut Vec<Line>| {
                body.emit(Line::scalar(Alu::ShlB32, "%r_tma_row0", [vreg_op(chunk), imm(6)]));
                let tx_bytes = c * (if by_key_h && !terminal_g { dk * 4 } else { 0 }
                    + dk_pad * 2
                    + if delta { dk_pad * 2 } else { 0 }
                    + bv * 2);
                super::chunk_bwd::emit_mbar_expect_tx(body, "%r_fbar", tx_bytes);
                if by_key_h && !terminal_g {
                    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(layout.g_off as u64)]));
                    emit_tma_4d_load(body, MmaDType::Tf32, dk, "%r_load_dst", "p_g", None, "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(layout.k_off as u64)]));
                emit_tma_4d_load(body, dtype, dk_pad, "%r_load_dst", "p_k", None, "%r_hk", "%r_tma_row0", "%r_b", "%r_fbar");
                if delta {
                    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(layout.w_off as u64)]));
                    emit_tma_4d_load(body, dtype, dk_pad, "%r_load_dst", "p_w", None, "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(layout.u_off as u64)]));
                emit_tma_4d_load(body, dtype, bv, "%r_load_dst", "p_u", Some("%r_voff"), "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
            };
            if needs_scalar_async {
                emit_elected_tma_issue(body, "%p_tma", &format!("L_TMA_LD_{suffix}"), false, issue_tma);
            } else {
                issue_tma(body);
            }
            return;
        }
        emit_load_chunk(body, spec, c, chunk, "%rd_load");
        emit_scalar_rows(body, !sync_ring);
        if matches!(req.decay, DecayKind::PerKeyDim) && !terminal_g {
            let stride_bytes = u64::from(hv) * u64::from(dk) * 4;
            body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(layout.g_off as u64)]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load"), imm(stride_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op("%rd_g")]));
            emit_copy_rows(
                body, "%rd_load_src", "%r_load_dst", c, dk * 4, dk * 4, stride_bytes,
                false, Tail::Last("%r_last_ld"), THREADS, &format!("G_{suffix}"),
            );
        }
        super::chunk_bwd::emit_ring_load_tokens(body, spec, core_matrix, "%rd_k", layout.k_off, dk, dk_pad, token_stride(hk, dk), THREADS, &format!("K_{suffix}"));
        if delta {
            super::chunk_bwd::emit_ring_load_tokens(body, spec, core_matrix, "%rd_w", layout.w_off, dk, dk_pad, token_stride(hv, dk), THREADS, &format!("W_{suffix}"));
        }
        super::chunk_bwd::emit_ring_load_tokens(body, spec, core_matrix, "%rd_u_v", layout.u_off, bv, bv, token_stride(hv, dv), THREADS, &format!("U_{suffix}"));
    };
    let step = |body: &mut Vec<Line>| {
        for (slot, off) in slots {
            body.emit(Line::scalar(Alu::AddU32, slot, [vreg_op("%r_sbase"), imm(off as u64)]));
        }
        let chunk = chunk_at(body, "%r_kidx", independent);
        emit_chunk_span(body, spec, c, chunk, "%r_valid", "%rd_cidx");
        if uses_tma && by_key_h && !terminal_g {
            emit_g_tma_tail_fixup(body, dk, THREADS, async_mma, "CFH");
        }
        if delta {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_cidx"), imm(value_rows)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_vn_v")]));
        }
        if spec.requested_chunks > 0 {
            // A table's chunk of no tokens (past its row's last) leaves the state as it is, its entering state on the
            // tape zero (step 1); one starting a document enters it as zero, the row's state before it another
            // document's; a forked call's document the table slot its first chunk names (`emit_fork_entry`), a
            // given memory, one an earlier document of the row left, or zero. The documents starting past its
            // first row (`emit_chunk_starts`) the state's update reads (step 3).
            emit_chunk_starts(body, spec, chunk);
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_valid"), imm(0)]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_CHUNK_KEPT".into() }));
            if forked {
                emit_fork_entry(body, spec, chunk);
                body.emit(Line::guarded("%p_enter", true, Typed::Bra { target: "L_CHUNK_KEPT".into() }));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_reset", [vreg_op("%r_fload"), imm(0)]));
                body.emit(Line::guarded("%p_reset", true, Typed::Bra { target: "L_SLOT_TAKEN".into() }));
                emit_slot_block(body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff4");
                body.emit(Line::Label("L_SLOT_TAKEN".into()));
                if entered {
                    // The document's entry write, added to the memory it enters.
                    emit_entry_block(body, spec, (hv, dk, dv), "%rd_voff4");
                }
            } else {
                body.emit(Line::guarded("%p_reset", true, Typed::Bra { target: "L_CHUNK_KEPT".into() }));
            }
            enter(body, "HR", forked.then_some("%rd_slot"), entered);
            body.emit(Line::Label("L_CHUNK_KEPT".into()));
        }

        // 1. The chunk's entering state to `p_h_chunks[bh, chunk, :, v_off..]` and its copy in the tokens' dtype.
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_hc_c", [vreg_op("%r_bh"), vreg_op("%r_NC")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(chunk)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hc_c", [vreg_op("%rd_hc_c"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_hc_c", [vreg_op("%rd_hc_c"), imm(state_head_bytes(dk, dv, tape_bytes))]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hc_c", [vreg_op("%rd_hc_c"), vreg_op("%rd_hc")]));
        // Empty chunks publish zeros and leave the live state intact.
        let documents = documents_within(spec);
        let by_key = matches!(req.decay, DecayKind::PerKeyDim);
        // Zero-barrier in-register warp scan for dense per-head `step_exponents`: eliminates
        // `emit_prepare_step_exponents`'s CTA `bar.sync 0` every chunk and feeds `%f_gend` +
        // `%f_rs0/%f_rs1` directly in registers.
        let reg_step_exp = spec.step_exponents && !documents && delta && matches!(req.decay, DecayKind::PerHead);
        if reg_step_exp {
            super::lanes::emit_warp_load_steps_64_f32(
                body, ("%r_g_addr", 0), false, STAGE_F32[10], STAGE_F32[11],
            );
            body.emit(Line::scalar(Alu::MovF32, STAGE_F32[9], [vreg_op(STAGE_F32[10])]));
            super::lanes::emit_warp_scan_64_f32(
                body, super::lanes::ScanDir::ReverseExcl, STAGE_F32[10], STAGE_F32[11], STAGE_F32[8],
            );
            // Whole-chunk total `sum_{u=0..64} s[u] = s[0] + suffix_excl[0]` at lane 0, broadcast.
            body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(STAGE_F32[9]), vreg_op(STAGE_F32[10])]));
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_tmp")]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, "%f_gend", [vreg_op("%b_shfl_out")]));
            super::lanes::emit_warp_lookup_64_f32(body, "%r_row0", STAGE_F32[10], STAGE_F32[11], "%f_rs0");
            super::lanes::emit_warp_lookup_64_f32(body, "%r_row1", STAGE_F32[10], STAGE_F32[11], "%f_rs1");
            emit_exp2_f32(body, "%f_rs0", "%f_rs0", req.accurate);
            emit_exp2_f32(body, "%f_rs1", "%f_rs1", req.accurate);
        } else {
            super::chunk_bwd::emit_prepare_step_exponents(body, spec, false, true);
        }
        carry.publish(body, spec, reg_step_exp);
        publish_tiles(body, async_mma && delta);
        if !defer_stores {
            carry.store_tape_coalesced(body, spec, "%rd_hc_c", "%r_h16_addr", THREADS, "H_V4");
        }
        if spec.requested_chunks > 0 {
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_CHUNK_SKIP".into() }));
        }

        // A key's write into the leaving state is scaled by the decay since it, the linear rule's gate and its
        // document's reaching the chunk's end. The delta rule's scale of a head is its row's, so it scales `V_new`
        // as it narrows (step 2) in place of the keys; the linear rule's gate rounds with the keys it scales
        // (`ChunkRecurrenceBwdSpec::gated`), as a key's decay does (step 3).
        let scales_write = !terminal_g && (decays || gated || documents);
        let on_values = scales_write && delta && !by_key;
        if delta {
            // 2. (The delta rule's.) `V_new = U - W H_c` a slice of values at a time, to `p_v_new` (a tail's rows none) and in place of
            //    `U`'s slice, which the state's update reads.
            let coalesced_vn = eb == 2 && bv.is_multiple_of(8);
            if on_values && !reg_step_exp {
                super::chunk_bwd::emit_write_scales(body, spec);
            }
            let mut off = 0;
            while off < bv {
                let n = (bv - off).min(64);
                let acc = slice_acc_prefix(family, dtype, n);
                let slice = slice_byte_offset(off, dk_pad, bv * eb, true, core_matrix, eb);
                emit_chunk_product(body, (family, core_matrix), SLICE, dtype, req.accurate, n, dk_pad, "%r_w_addr", 0, c, dk_pad * eb, false, "%r_h16_addr", slice, dk_pad, bv * eb, RightOperand::NMajor, false, false);
                // On the final slice (`off + n == bv`, 100% of slices for `bv <= 64`) of a coalesced
                // `on_values` launch, store scaled `V_new` straight into `%r_u_addr` and unscaled
                // `V_new` into dedicated `%r_vn_addr` (zero pre-barrier!) or dead `%r_w_addr`.
                let dedicated_vn = vn_off > 0 && off == 0 && n == bv;
                let dual_vn = coalesced_vn && on_values && off + n == bv && (dedicated_vn || dk_pad >= n);
                let vn_buf = if dedicated_vn { "%r_vn_addr" } else { "%r_w_addr" };
                if dual_vn && !dedicated_vn {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                for g in 0..(n / 8) {
                    for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                        let f = g * 4 + ri * 2;
                        body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((off + g * 8) as u64)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(eb_shift as u64)]));
                        emit_tile_addr(body, core_matrix, "%r_u_addr", row, "%r_lcb", c, bv * eb);
                        if eb == 4 {
                            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into(), "%f_old".into()], addr: ins::Addr::from("%r_saddr") }));
                            body.emit(Line::scalar(Alu::SubF32, &format!("{acc}{f}"), [vreg_op("%f_tmp"), vreg_op(&format!("{acc}{f}"))]));
                            body.emit(Line::scalar(Alu::SubF32, &format!("{acc}{}", f + 1), [vreg_op("%f_old"), vreg_op(&format!("{acc}{}", f + 1))]));
                            if io_eb == 4 {
                                emit_row_address(body, "%rd_dst", row, value_rows, "%r_dc", 4);
                                body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op(row), vreg_op("%r_valid")]));
                                body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("{acc}{f}")), vreg_op(&format!("{acc}{}", f + 1))], addr: ins::Addr::from("%rd_ptr") }));
                            } else {
                                let io_pack = Alu::pack_16x2(spec.io_dtype.to_mma_dtype() != MmaDType::F16);
                                body.emit(Line::scalar(io_pack, "%r_pk0", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                                emit_row_address(body, "%rd_dst", row, value_rows, "%r_dc", 2);
                                body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op(row), vreg_op("%r_valid")]));
                                body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%rd_ptr") }));
                            }
                            if on_values {
                                for value in [f, f + 1] {
                                    body.emit(Line::scalar(Alu::MulF32, &format!("{acc}{value}"), [vreg_op(&format!("{acc}{value}")), vreg_op(&format!("%f_rs{ri}"))]));
                                }
                            }
                            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("{acc}{f}")), vreg_op(&format!("{acc}{}", f + 1))], addr: ins::Addr::from("%r_saddr") }));
                        } else {
                            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into()], addr: ins::Addr::from("%r_saddr") }));
                            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%r_pk0".into() }));
                            emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                            body.emit(Line::scalar(Alu::SubF32, &format!("{acc}{f}"), [vreg_op("%f_tmp"), vreg_op(&format!("{acc}{f}"))]));
                            body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
                            emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                            body.emit(Line::scalar(Alu::SubF32, &format!("{acc}{}", f + 1), [vreg_op("%f_tmp"), vreg_op(&format!("{acc}{}", f + 1))]));
                            body.emit(Line::scalar(pack, "%r_pk0", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                            if dual_vn {
                                for value in [f, f + 1] {
                                    body.emit(Line::scalar(Alu::MulF32, &format!("{acc}{value}"), [vreg_op(&format!("{acc}{value}")), vreg_op(&format!("%f_rs{ri}"))]));
                                }
                                body.emit(Line::scalar(pack, "%r_pk1", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
                                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
                                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                                emit_tile_addr(body, false, vn_buf, row, "%r_lcb", c, n * 2);
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
                            } else {
                                if !coalesced_vn {
                                    emit_row_address(body, "%rd_dst", row, value_rows, "%r_dc", 2);
                                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op(row), vreg_op("%r_valid")]));
                                    body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%rd_ptr") }));
                                    if on_values {
                                        for value in [f, f + 1] {
                                            body.emit(Line::scalar(Alu::MulF32, &format!("{acc}{value}"), [vreg_op(&format!("{acc}{value}")), vreg_op(&format!("%f_rs{ri}"))]));
                                        }
                                        body.emit(Line::scalar(pack, "%r_pk0", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                                    }
                                }
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
                            }
                        }
                    }
                }
                let final_u_write = off + n == bv && (!coalesced_vn || !on_values || dual_vn);
                publish_tiles(body, async_mma && final_u_write);
                if coalesced_vn && !(defer_stores && dedicated_vn) {
                    // Coalesced 16B `st.global.v4.b32` writeback of unscaled `V_new` from `vn_buf`
                    // (`dual_vn`) or `%r_u_addr` (followed when `on_values && !dual_vn` by scaling
                    // the still-live FP32 residual `{acc}*` once).
                    let off_q = off / 8;
                    let tag = format!("VN_V4_{off}");
                    emit_each_element(body, c, n / 8, THREADS, &tag, |body| {
                        let (src_base, src_core, src_pitch) = if dual_vn {
                            (vn_buf, false, n * 2)
                        } else {
                            if off_q > 0 {
                                body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), imm(off_q as u64)]));
                            }
                            ("%r_u_addr", core_matrix, bv * 2)
                        };
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                        emit_tile_addr(body, src_core, src_base, "%r_lr", "%r_lcb", c, src_pitch);
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                        if dual_vn && off_q > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), imm(off_q as u64)]));
                        }
                        emit_row_address(body, "%rd_dst", "%r_lr", value_rows, "%r_lc", 16);
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
                        body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
                    });
                    if on_values && !dual_vn {
                        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                        for g in 0..(n / 8) {
                            for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                                let f = g * 4 + ri * 2;
                                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((off + g * 8) as u64)]));
                                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                                emit_tile_addr(body, core_matrix, "%r_u_addr", row, "%r_lcb", c, bv * 2);
                                for value in [f, f + 1] {
                                    body.emit(Line::scalar(Alu::MulF32, &format!("{acc}{value}"), [vreg_op(&format!("{acc}{value}")), vreg_op(&format!("%f_rs{ri}"))]));
                                }
                                body.emit(Line::scalar(pack, "%r_pk0", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
                            }
                        }
                        publish_tiles(body, async_mma && off + n == bv);
                    }
                }
                off += n;
            }
        }

        // 3. Scale the last document's keys by the decay since their
        // write and the linear rule's optional gate, rounded once.
        if scales_write && !on_values {
            if decays && !by_key && !spec.step_exponents {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gend".into()], addr: ins::Addr { base: vreg_op("%r_g_addr"), offset: ((c - 1) * 4) as i64 } }));
            }
            if !by_key && dk.is_multiple_of(16) && c == 64 {
                body.emit(Line::scalar(Alu::AndB32, "%r_lr", [vreg_op("%r_tid"), imm(63)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_lc", [vreg_op("%r_tid"), imm(6)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_lc", [vreg_op("%r_lc"), imm((dk / 2) as u64)]));
                emit_head_write_decay(body, decays, spec.step_exponents, req.accurate);
                if gated {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
                    body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), vreg_op("%f_gi")]));
                }
                if documents {
                    emit_last_document(body, "%p_doc", "%r_lr");
                    body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
                }
                super::chunk_bwd::emit_row_scale_v4_16b(
                    body, core_matrix, dtype, "%r_k_addr", dk, dk_pad * eb, "%f_tmp", "%f_old", "%f_dg",
                );
            } else if by_key && eb == 2 && dk.is_multiple_of(8) {
                // Vectorized 16B `v4.b32` keywise scaling via shared `emit_each_key_v4_g`, with
                // exact packed zeroing after scaling so masked keys produce `+0` even on negative/NaN inputs.
                emit_each_key_v4_g(body, dk, THREADS, uses_tma, "%r_lcb", "KD_V4", |body| {
                    if gated {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
                    }
                    if documents {
                        emit_last_document(body, "%p_doc", "%r_lr");
                    }
                    for k in 0..8usize {
                        let r = STAGE_F32[8 + k];
                        body.emit(Line::scalar(Alu::SubF32, r, [vreg_op(STAGE_F32[k]), vreg_op(r)]));
                        emit_exp2_f32(body, r, r, req.accurate);
                        if gated {
                            body.emit(Line::scalar(Alu::MulF32, r, [vreg_op(r), vreg_op("%f_gi")]));
                        }
                    }
                    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                    emit_tile_addr(body, core_matrix, "%r_k_addr", "%r_lr", "%r_lcb", c, dk_pad * 2);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                    emit_scale_v4_packed(body, dtype, |k| STAGE_F32[8 + k]);
                    if documents {
                        for p in 0..4usize {
                            body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovB32, dst: format!("%r_pk{p}").into(), srcs: vec![imm(0)] }));
                        }
                    }
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
                });
            } else {
                let hoist_end = by_key && THREADS.is_multiple_of(dk / 4);
                if hoist_end {
                    body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_tid"), imm((dk / 4) as u64)]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(2)]));
                    emit_query_exponent(
                        body, ChunkReadout::After, imm((c - 1).into()), Some(("%r_lc", dk, uses_tma)), &STAGE_F32[4..8], "%r_saddr",
                    );
                }
                emit_each_quad(body, c, dk, THREADS, "KD", |body| {
                    // A head's keys share one scale. Per-key decay uses aligned quads of both
                    // cumulative exponents, with the same relative exponent as the scalar product.
                    let scales = if by_key {
                        let ends = &STAGE_F32[4..8];
                        let rows = &STAGE_F32[8..12];
                        let columns = Some(("%r_lc", dk, uses_tma));
                        if !hoist_end {
                            emit_query_exponent(body, ChunkReadout::After, imm((c - 1).into()), columns, ends, "%r_saddr");
                        }
                        emit_query_exponent(body, ChunkReadout::After, vreg_op("%r_lr"), columns, rows, "%r_saddr");
                        for (end, row) in ends.iter().zip(rows) {
                            body.emit(Line::scalar(Alu::SubF32, row, [vreg_op(end), vreg_op(row)]));
                            emit_exp2_f32(body, row, row, req.accurate);
                        }
                        rows
                    } else {
                        emit_head_write_decay(body, decays, spec.step_exponents, req.accurate);
                        &["%f_dg"][..]
                    };
                    if gated {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_b_addr"), vreg_op("%r_soff")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
                    }
                    if documents {
                        emit_last_document(body, "%p_doc", "%r_lr");
                    }
                    for scale in scales {
                        if gated {
                            body.emit(Line::scalar(Alu::MulF32, scale, [vreg_op(scale), vreg_op("%f_gi")]));
                        }
                        if documents {
                            body.emit(Line::scalar(Alu::SelpF32, scale, [vreg_op(scale), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op("%p_doc")]));
                        }
                    }
                    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(eb_shift as u64)]));
                    emit_tile_addr(body, core_matrix, "%r_k_addr", "%r_lr", "%r_lcb", c, dk_pad * eb);
                    gram::load_quad(body, QUAD, dtype);
                    for (value, scale) in QUAD.into_iter().zip(scales.iter().cycle()) {
                        body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op(scale)]));
                    }
                    if eb == 4 {
                        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &QUAD)));
                    } else {
                        emit_pack_quad(body, QUAD, dtype);
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
                    }
                });
            }
            publish_tiles(body, async_mma);
        }

        // 4. The state and its adjoint have the same fragment layout. Nothing in the step rewrites the keys or
        //    `V_new` the products read: the ring's release of the slot orders them before its refill.
        let stripes: Vec<_> = (0..dk_pad)
            .step_by(CHUNK as usize)
            .map(|row| (row, ("%r_k_addr", slice_byte_offset(row, c, dk_pad * eb, true, core_matrix, eb), dk_pad * eb), "%r_u_addr"))
            .collect();
        carry.update(body, spec, &stripes, Contribution::Write);
        if held > 0 {
            // 5. A storing document's last chunk leaves its final in its held slot (`%r_fstore`, read at the chunk's
            //    start), which a later document of the row enters.
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_left", [vreg_op("%r_fstore"), imm(0)]));
            body.emit(Line::guarded("%p_left", true, Typed::Bra { target: "L_SLOT_LEFT".into() }));
            if independent {
                body.emit(Line::scalar(Alu::AddU32, "%r_fheld", [vreg_op(chunk), imm((given + 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_fheld", [vreg_op("%r_fstore"), imm(given as u64)]));
            }
            emit_slot_block(body, spec, (hv, dk, dv), "%r_fheld", slot_tables, "%rd_voff4");
            carry.store_state(body, (dk, dv), "%rd_slot", "HW");
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::Label("L_SLOT_LEFT".into()));
        }
        if spec.requested_chunks > 0 {
            body.emit(Line::Label("L_CHUNK_SKIP".into()));
        }
    };
    let ring = StepRing {
        stages: plan.stages, stage_stride: layout.stage_bytes,
        steps: if independent { "%r_steps" } else { "%r_NC" }, smem: "%r_ring",
        refills: spec.refills(plan.stages),
    };
    let store_h_vn = |body: &mut Vec<Line>| {
        if defer_stores {
            carry.store_tape_coalesced(body, spec, "%rd_hc_c", "%r_h16_addr", THREADS, "H_V4");
            emit_each_element(body, c, bv / 8, THREADS, "VN_V4_0", |body| {
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                emit_tile_addr(body, false, "%r_vn_addr", "%r_lr", "%r_lcb", c, bv * 2);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                emit_row_address(body, "%rd_dst", "%r_lr", value_rows, "%r_lc", 16);
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
                body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
            });
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_CHUNK_END", &load, &step, &store_h_vn);
    body.emit(Line::Label("L_CHUNK_END".into()));
    if req.has_state_out {
        if independent {
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_stop"), vreg_op("%r_NC")]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_EXIT".into() }));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_hf", [vreg_op("%rd_hf"), vreg_op("%rd_h_bh")]));
        carry.store_state(&mut body, (dk, dv), "%rd_hf", "HF");
    }
    emit_pdl_exit(&mut body, req.uses_pdl);

    let mut reg_decls = with_ring_registers(chunk_base_registers(
        &["%p_kdone", "%p_wrap"],
        &[
            "%r_begin", "%r_stop", "%r_steps", "%r_chunk", "%r_voff", "%r_valid_ld", "%r_last_ld",
            "%r_k_addr", "%r_w_addr", "%r_u_addr", "%r_fbar", "%r_boff", "%r_carry_addr", "%r_dha",
            "%r_h16_addr", "%r_vn_addr", "%r_b_addr", "%r_load_dst", "%r_ring", "%r_kidx",
            "%r_par", "%r_stage", "%r_sbase",
        ],
        &[
            "%rd_k", "%rd_w", "%rd_u", "%rd_g", "%rd_beta", "%rd_h0", "%rd_hf", "%rd_hc", "%rd_vn",
            "%rd_h_bh", "%rd_voff4", "%rd_u_v", "%rd_vn_v", "%rd_load", "%rd_load_src", "%rd_cidx",
            "%rd_dst", "%rd_hc_c",
        ],
        &["%f_gend", "%f_rs0", "%f_rs1"],
        (family, dtype),
        (0..bv).step_by(64).map(|off| (bv - off).min(64)),
    ));
    if carry.registers {
        reg_decls.push(PtxRegDecl::Named { ty: PtxType::F32, names: carry.names().collect() });
    }
    if spec.mixed_whole() {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_t"]));
    }
    if spec.step_exponents {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]));
    }
    reg_decls.extend(accurate_reg_decls(req, eb));
    finalize_planned_recurrence_kernel(
        Emitter::ChunkForwardState,
        facts,
        planned,
        1,
        Some("smem_cfwd".into()),
        reg_decls,
        body,
    )
}

/// Shared memory of a chunk's output launch (`emit_recurrence_chunk_fwd_o_ptx`), after the header: the chunk's
/// exponents (`F32 [C]`, a key dimension's `[C, Dk]`), queries and keys (`[C, Dk_pad]`), `V_new`'s block (`[C,
/// Bv]`), the entering state's block in the tokens' dtype (`[Dk_pad, Bv]`), and the decayed causal scores (`[C,
/// C]`), each in the tensor cores' layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkFwdOLayout {
    pub g_off: u32,
    pub beta_off: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub vn_off: u32,
    pub h_off: u32,
    pub s_off: u32,
    pub total_bytes: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkFwdOOverlay {
    Overlaid,
    DisjointH,
    DisjointVH,
}

/// The layout of a chunk's output launch of `decay` over keys of `key_dim` and a block of `value_block` values.
pub fn derive_chunk_fwd_o_layout(
    decay: DecayKind,
    key_dim: u32,
    value_block: u32,
) -> Result<ChunkFwdOLayout, RecurrencePlanError> {
    let dk_pad = checked_align_up(key_dim, CHUNK).ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    derive_chunk_fwd_o_layout_with(decay, (false, false, ChunkFwdOOverlay::Overlaid), (key_dim, value_block, 2, dk_pad))
}

fn derive_chunk_fwd_o_layout_with(
    decay: DecayKind,
    (gated, tapes_only, overlay): (bool, bool, ChunkFwdOOverlay),
    (key_dim, value_block, elem_bytes, dk_tile): (u32, u32, u32, u32),
) -> Result<ChunkFwdOLayout, RecurrencePlanError> {
    let (mut tiles, dk) = chunk_storage(key_dim)?;
    let streamed = dk_tile < dk;
    let by_key = matches!(decay, DecayKind::PerKeyDim);
    let q_off = tiles.tile(CHUNK, dk_tile, elem_bytes)?;
    let s_off = tiles.tile(CHUNK, CHUNK, elem_bytes)?;
    // PerHead `g` (`256 B`, or `512 B` with `step_exponents` raw+prefix) and `beta` (`256 B`)
    // pack inside the `1,024 B` header (`256..768` and `768..1024`) beside the 16 B mbarrier pair.
    let header_scalars = !streamed && !by_key;
    let g_off = if streamed {
        tiles.tile(CHUNK, gate_columns(decay, key_dim, 1), 4)?
    } else if header_scalars {
        if matches!(decay, DecayKind::PerHead) { 256 } else { 0 }
    } else {
        0
    };

    // - `DisjointVH`: `K`, `V_new`, and `H_c` all disjoint (both prefetch at entry when in same SMEM tier).
    // - `DisjointH`: `V_new` overlays dead `K` (early TMA overlapped with `Q *= 2^g`) while `H_c`
    //   stays disjoint (prefetched at entry), fitting `Dk=Dv=128, bv=128` in `74,752 B` (3 CTAs/SM on B300/H100).
    // - `Overlaid`: both `V_new` and `H_c` overlay `K`.
    let mut output = tiles;
    let k_off = tiles.tile(CHUNK, dk_tile, elem_bytes)?;
    let g_off = if streamed || header_scalars {
        g_off
    } else {
        tiles.tile(CHUNK, gate_columns(decay, key_dim, 1), 4)?
    };
    let beta_off = if !gated {
        0
    } else if header_scalars {
        768
    } else {
        tiles.tile(CHUNK, 1, 4)?
    };
    let (vn_off, h_off) = if tapes_only {
        (0, 0)
    } else {
        match overlay {
            ChunkFwdOOverlay::DisjointVH => {
                let vn_off = tiles.tile(CHUNK, value_block, elem_bytes)?;
                let h_off = tiles.tile(dk_tile, value_block, elem_bytes)?;
                (vn_off, h_off)
            }
            ChunkFwdOOverlay::DisjointH => {
                let vn_off = k_off;
                let h_off = tiles.tile(dk_tile, value_block, elem_bytes)?;
                (vn_off, h_off)
            }
            ChunkFwdOOverlay::Overlaid => {
                let vn_off = output.tile(CHUNK, value_block, elem_bytes)?;
                let h_off = output.tile(dk_tile, value_block, elem_bytes)?;
                tiles.overlay(output)?;
                (vn_off, h_off)
            }
        }
    };
    let total_bytes = tiles.bytes();
    Ok(ChunkFwdOLayout { g_off, beta_off, q_off, k_off, vn_off, h_off, s_off, total_bytes })
}

/// Plans a chunk's output launch of `spec` (`ChunkStage::O`) against `facts`: a CTA a chunk of a head's block of
/// values, the widest block that fits.
fn plan_chunk_fwd_o_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdOLayout, u32, ChunkFwdOOverlay), RecurrencePlanError> {
    let facts = super::chunk_facts(facts)?;
    check_chunk_request(spec, facts, ChunkStage::O)?;
    let req = spec.req;
    let eb = chunk_elem_bytes(req.dtype);
    let dk_pad = align_up(req.key_dim, CHUNK);
    let smem_cta_tier = |bytes| facts.shared_residency(THREADS, bytes);
    let find_tile = |dk_tile: u32| {
        if spec.tapes_only {
            let layout = derive_chunk_fwd_o_layout_with(
                req.decay, (false, true, ChunkFwdOOverlay::Overlaid), (req.key_dim, req.value_dim, eb, dk_tile),
            ).ok()?;
            return (layout.total_bytes <= facts.max_smem_bytes)
                .then_some((req.value_dim, layout, dk_tile, ChunkFwdOOverlay::Overlaid));
        }
        value_blocks(req).find_map(|bv| {
            let overlaid = derive_chunk_fwd_o_layout_with(
                req.decay, (spec.gated, false, ChunkFwdOOverlay::Overlaid), (req.key_dim, bv, eb, dk_tile),
            ).ok()?;
            if overlaid.total_bytes > facts.max_smem_bytes {
                return None;
            }
            let base_tier = smem_cta_tier(overlaid.total_bytes);
            if dk_tile == dk_pad {
                if let Ok(disjoint) = derive_chunk_fwd_o_layout_with(
                    req.decay, (spec.gated, false, ChunkFwdOOverlay::DisjointVH), (req.key_dim, bv, eb, dk_tile),
                )
                    && disjoint.total_bytes <= facts.max_smem_bytes
                    && smem_cta_tier(disjoint.total_bytes) >= base_tier
                {
                    return Some((bv, disjoint, dk_tile, ChunkFwdOOverlay::DisjointVH));
                }
                if bv <= dk_tile
                    && let Ok(disjoint_h) = derive_chunk_fwd_o_layout_with(
                        req.decay, (spec.gated, false, ChunkFwdOOverlay::DisjointH), (req.key_dim, bv, eb, dk_tile),
                    )
                    && disjoint_h.total_bytes <= facts.max_smem_bytes
                    && smem_cta_tier(disjoint_h.total_bytes) >= base_tier
                {
                    return Some((bv, disjoint_h, dk_tile, ChunkFwdOOverlay::DisjointH));
                }
            }
            Some((bv, overlaid, dk_tile, ChunkFwdOOverlay::Overlaid))
        })
    };
    let (bv, layout, dk_tile, overlay) = find_tile(dk_pad)
        .or_else(|| {
            (!matches!(req.decay, DecayKind::PerKeyDim) && !spec.own && dk_pad > CHUNK)
                .then(|| find_tile(CHUNK))
                .flatten()
        })
        .ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let (dk, dv, hv, hk) = (req.key_dim, req.value_dim, req.num_heads, spec.key_heads());
    let io = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let mut params = vec![pointer("p_q"), pointer("p_k")];
    let mut arg_specs = vec![
        leading_operand(io, hk, dk),
        token_operand(io, hk, dk),
    ];
    if !spec.tapes_only {
        params.extend([pointer("p_v_new"), pointer("p_h_chunks")]);
        arg_specs.extend([token_operand(io, hv, dv), chunk_states(spec, dv)]);
    }
    if spec.gated {
        params.push(pointer("p_beta"));
        arg_specs.push(token_vector(hv));
    }
    if let Some(g) = decay_operand(req.decay, hv, dk) {
        params.push(pointer("p_g"));
        arg_specs.push(g);
    }
    if spec.own {
        params.push(pointer("p_own"));
        arg_specs.push(head_keys(hv, dk));
    }
    push_chunk_table(spec, &mut params, &mut arg_specs);
    let mut ret_specs = Vec::with_capacity(3);
    if !spec.tapes_only {
        params.push(pointer("p_out"));
        ret_specs.push(token_output(io, hv, dv, spec.wide));
    }
    let mut shape = if spec.tapes_only {
        format!(
            "_tapes{}",
            if dk_tile < dk_pad { format!("_dk{dk_tile}") } else { String::new() },
        )
    } else {
        format!(
            "_bv{bv}{}{}{}{}",
            if dk_tile < dk_pad { format!("_dk{dk_tile}") } else { String::new() },
            match overlay {
                ChunkFwdOOverlay::DisjointVH => "_ov",
                ChunkFwdOOverlay::DisjointH => "_oh",
                ChunkFwdOOverlay::Overlaid => "",
            },
            if spec.wide { "_wide" } else { "" },
            if spec.own { "_own" } else { "" },
        )
    };
    if spec.score_tape {
        params.push(pointer("p_scores"));
        ret_specs.push(token_output(io, hv, CHUNK, spec.mixed_whole()));
        shape.push_str("_scores");
    }
    if spec.query_tape {
        params.push(pointer("p_qg"));
        ret_specs.push(token_operand(io, hv, dk));
        shape.push_str("_qg");
    }
    let mut tma_params = Vec::new();
    if dk_tile == dk_pad && uses_chunk_tma(facts.family, spec) {
        let tok_dt = mma_dtype_to_tma_dtype(req.dtype);
        tma_params.extend([("p_q", dk_pad, tok_dt, 2), ("p_k", dk_pad, tok_dt, 2)]);
        if !spec.tapes_only {
            tma_params.push(("p_v_new", bv, tok_dt, 2));
        }
        if matches!(req.decay, DecayKind::PerKeyDim) {
            tma_params.push(("p_g", dk, TmaDataType::Float32, 4));
        }
    }
    let launch = ChunkLaunch {
        shape,
        params,
        arg_specs,
        ret_specs,
        tma_params,
        grid_rules: [
            chunk_grid(spec),
            value_head_rows(hv),
            GridDimRule::Fixed(if spec.tapes_only { 1 } else { dv / bv }),
        ],
        value_block: bv,
        stages: 1,
        smem_bytes: layout.total_bytes,
        // A per-key score is computed on the threads. Otherwise the score product spans the whole chunk.
        tile_n: product_columns(
            facts.family,
            req.dtype,
            if spec.tapes_only {
                if req.decay == DecayKind::PerKeyDim { 16 } else { CHUNK }
            } else if req.decay == DecayKind::PerKeyDim {
                bv
            } else {
                bv.max(CHUNK)
            },
        ),
    };
    Ok((planned_chunk_launch(spec, facts, ChunkStage::O, launch)?, layout, dk_tile, overlay))
}

/// Plans a chunk's output launch under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_fwd_o_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_fwd_o_internal(spec, facts).map(|(planned, _, _, _)| planned)
}

/// Emits a chunk's output launch for `spec`'s target.
pub fn emit_recurrence_chunk_fwd_o_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_fwd_o_ptx_with_facts(spec, facts)
}

/// Emits a chunk's output launch (`ChunkOutput` of the delta rule) under explicit [`NvidiaTargetFacts`]: a CTA a chunk
/// of a value head's block of values (`ctaid.x` the chunk, `ctaid.y` the batch's row of value heads, `ctaid.z` the
/// block), its queries (scaled as the layer reads them) and keys `[B, T, Hk, Dk]`, `V_new [B, T, Hv, Dv]` and each
/// chunk's entering state `F32 [B, Hv, NC, Dk, Dv]` (the state launch's) and, with a decay, each chunk's cumulative
/// base-2 log decays; its result `O = (Q 2^g) H_c + (Q K^T 2^(g_i - g_j), causal) V_new`, `[B, T, Hv, Dv]` in the
/// tokens' dtype: its query's exponent and its scores' mask the readout's (`ChunkReadout`), `g_{i-1}` and `j < i`
/// before the update, where its own write's weight (`own`, `ChunkRecurrenceBwdSpec::own`) fills the diagonal.
pub fn emit_recurrence_chunk_fwd_o_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout, dk_tile, overlay) = plan_chunk_fwd_o_internal(spec, facts)?;
    let disjoint_vh = overlay == ChunkFwdOOverlay::DisjointVH;
    let disjoint_h = matches!(overlay, ChunkFwdOOverlay::DisjointVH | ChunkFwdOOverlay::DisjointH);
    let ChunkFwdVars { plan: _, req, family, dtype, eb, eb_shift, core_matrix, async_mma, c, dk, dv, bv, hv, hk } =
        ChunkFwdVars::from(spec, &planned)?;
    let dk_pad = align_up(dk, 64);
    let streamed_dk = dk_tile < dk_pad;
    let decays = !matches!(req.decay, DecayKind::None);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);
    let uses_tma = !streamed_dk && uses_chunk_tma(family, spec);
    let core_matrix = core_matrix && (!streamed_dk || family == ProductPath::Wgmma);
    let products = (family, core_matrix, dtype, req.accurate);
    // An entering state may have to stream in K stripes. In that case
    // consume the token product first, before reusing its stage.
    let readout = if spec.tapes_only {
        None
    } else {
        let mut terms = vec![(dk_tile, [false, false]); dk_pad.div_ceil(dk_tile) as usize];
        if streamed_dk { terms.insert(0, (c, [false, false])); }
        else { terms.push((c, [false, false])); }
        Some(crate::codegen::cute::schedule::StagedSum::plan(
            "readout", [c, bv], product_columns(family, dtype, bv), &terms, dtype, THREADS,
        ).map_err(|e| EmitError::Internal(e.to_string()))?)
    };

    let mut body = Vec::<Line>::with_capacity(1024);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if !uses_tma {
        emit_load_global_ptrs(&mut body, &[("%rd_q", "p_q"), ("%rd_k", "p_k")]);
        if !spec.tapes_only {
            emit_load_global_ptr(&mut body, "%rd_vn", "p_v_new");
        }
    }
    if !spec.tapes_only {
        emit_load_global_ptrs(&mut body, &[("%rd_hc", "p_h_chunks"), ("%rd_out", "p_out")]);
    }
    for (flag, reg, param) in [
        (spec.gated, "%rd_beta", "p_beta"),
        (matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_key), "%rd_g", "p_g"),
        (spec.own, "%rd_own", "p_own"),
    ] {
        if flag {
            emit_load_global_ptr(&mut body, reg, param);
        }
    }
    emit_chunk_tid_prologue(&mut body, spec, c);
    body.emit(Line::scalar(Alu::MovU32, "%r_cidx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    super::emit_value_stripe(&mut body, [ins::Axis::Y, ins::Axis::Z], bv);
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_cidx"), vreg_op("%r_NC")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    let io_eb = spec.io_dtype.element_bytes();
    let out_bytes: u32 = if spec.wide || io_eb == 4 { 4 } else { 2 };
    let (dk_b, dv_b) = (u64::from(dk) * u64::from(io_eb), u64::from(dv) * u64::from(io_eb));
    let mut columns = Vec::new();
    if !spec.tapes_only {
        columns.push(("%rd_out", "%r_h", u64::from(dv) * u64::from(out_bytes)));
    }
    if !uses_tma {
        columns.extend([("%rd_q", "%r_hk", dk_b), ("%rd_k", "%r_hk", dk_b)]);
        if !spec.tapes_only {
            columns.push(("%rd_vn", "%r_h", dv_b));
        }
    }
    if spec.score_tape {
        emit_load_global_ptr(&mut body, "%rd_scores", "p_scores");
        columns.push(("%rd_scores", "%r_h", u64::from(c) * u64::from(eb)));
    }
    if spec.query_tape {
        emit_load_global_ptr(&mut body, "%rd_qg", "p_qg");
        columns.push(("%rd_qg", "%r_h", u64::from(dk) * u64::from(eb)));
    }
    if spec.gated {
        columns.push(("%rd_beta", "%r_h", 4));
    }
    if matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_key) {
        columns.push(("%rd_g", "%r_h", if by_key { u64::from(dk) * 4 } else { 4 }));
    }
    if spec.own {
        columns.push(("%rd_own", "%r_h", u64::from(dk) * 4));
    }
    emit_heads(&mut body, spec, &columns);
    emit_launch_chunk(&mut body, spec, c, "%rd_row");
    emit_chunk_smem_setup(
        &mut body,
        "smem_cfwd",
        &[
            ("%r_g_addr", layout.g_off),
            ("%r_beta_addr", layout.beta_off),
            ("%r_q_addr", layout.q_off),
            ("%r_k_addr", layout.k_off),
            ("%r_vn_addr", layout.vn_off),
            ("%r_h16_addr", layout.h_off),
            ("%r_s_addr", layout.s_off),
        ],
    );
    emit_non_bw_lane_setup(&mut body);

    // The exponent tile and (when keys fit resident) the score operands arrive together; when
    // `disjoint_vh`, also launch `V_new` TMA and async `H_c` `cp.async` at entry so their HBM reads
    // overlap 100% with `Q @ K^T` + `MatrixResult::Output` + `Q *= 2^g`.
    let state_origin = |body: &mut Vec<Line>, bytes: u32| {
        use crate::codegen::inst::{EmitPtx, PtxStmt as Stmt, ScalarOp as S, immediate as n, register as r};
        body.emit_all([
            Stmt::scalar(S::MulWideU32, "%rd_tmp", [r("%r_bh"), r("%r_NC")]),
            Stmt::scalar(S::CvtU64U32, "%rd_off", [r("%r_cidx")]),
            Stmt::scalar(S::AddU64, "%rd_tmp", [r("%rd_tmp"), r("%rd_off")]),
            Stmt::scalar(S::MulLoU64, "%rd_src", [r("%rd_tmp"), n(state_head_bytes(dk, dv, bytes))]),
            Stmt::scalar(S::AddU64, "%rd_src", [r("%rd_src"), r("%rd_hc")]),
            Stmt::scalar(S::MulWideU32, "%rd_tmp", [r("%r_voff"), n(bytes.into())]),
            Stmt::scalar(S::AddU64, "%rd_src", [r("%rd_src"), r("%rd_tmp")]),
        ]);
    };
    let prefetch_vh = disjoint_vh && uses_tma && !spec.tapes_only;
    let async_h = disjoint_h && uses_tma && !spec.tapes_only && spec.token_tape && eb == 2 && dk == dk_pad && bv.is_multiple_of(8);
    if uses_tma {
        body.emit(Line::scalar(Alu::MovU32, "%r_bars", [vreg_op("%r_smem_base")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tma_row0", [vreg_op("%r_cidx"), imm(6)]));
        emit_mbar_init(&mut body, "%r_bars", if spec.tapes_only { 1 } else { 2 });
        if prefetch_vh {
            body.emit(Line::scalar(Alu::AddU32, "%r_fbar", [vreg_op("%r_bars"), imm(8)]));
        }
        let tx_bytes = c * (2 * dk_pad * 2 + if by_key { dk * 4 } else { 0 });
        emit_elected_tma_issue(&mut body, "%p_tma", "L_O_TMA0", false, |body| {
            super::chunk_bwd::emit_mbar_expect_tx(body, "%r_bars", tx_bytes);
            emit_tma_4d_load(body, dtype, dk_pad, "%r_q_addr", "p_q", None, "%r_hk", "%r_tma_row0", "%r_b", "%r_bars");
            emit_tma_4d_load(body, dtype, dk_pad, "%r_k_addr", "p_k", None, "%r_hk", "%r_tma_row0", "%r_b", "%r_bars");
            if by_key {
                emit_tma_4d_load(body, MmaDType::Tf32, dk, "%r_g_addr", "p_g", None, "%r_h", "%r_tma_row0", "%r_b", "%r_bars");
            }
            if prefetch_vh {
                super::chunk_bwd::emit_mbar_expect_tx(body, "%r_fbar", c * bv * 2);
                emit_tma_4d_load(body, dtype, bv, "%r_vn_addr", "p_v_new", Some("%r_voff"), "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
            }
        });
        if async_h {
            state_origin(&mut body, spec.tape_dtype().element_bytes());
            emit_copy_rows(
                &mut body, "%rd_src", "%r_h16_addr", dk_pad, bv * 2, bv * 2, u64::from(dv) * 2,
                core_matrix, Tail::None, THREADS, "H_ASYNC",
            );
            crate::codegen::cute::emit_cp_async_commit(&mut body);
        }
    } else if !streamed_dk {
        stage_tokens(&mut body, core_matrix, spec, ("%rd_q", "%r_q_addr"), (dk, dk_pad), token_stride(hk, dk), "Q");
        stage_tokens(&mut body, core_matrix, spec, ("%rd_k", "%r_k_addr"), (dk, dk_pad), token_stride(hk, dk), "K");
        if by_key {
            stage_exponents(&mut body, dk, hv);
        }
    }
    if matches!(req.decay, DecayKind::PerHead) {
        emit_stage_chunk_head_vec(
            &mut body,
            ("%rd_g", Some("%rd_row"), "%r_g_addr"),
            (hv, !spec.step_exponents, spec.step_exponents),
            "L_G_DONE",
        );
    }
    if spec.gated {
        emit_stage_chunk_head_vec(&mut body, ("%rd_beta", Some("%rd_row"), "%r_beta_addr"), (hv, false, false), "L_BETA_DONE");
    }
    if !spec.tapes_only {
        if !uses_tma {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_voff"), imm(io_eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_vn_v", [vreg_op("%rd_vn"), vreg_op("%rd_tmp")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_voff"), imm(out_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_out_v", [vreg_op("%rd_out"), vreg_op("%rd_tmp")]));
    }
    if uses_tma {
        emit_mbar_wait(&mut body, "%r_bars", crate::codegen::inst::immediate(0), "L_O_TMA0W");
        if matches!(req.decay, DecayKind::PerHead) || spec.gated {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        if by_key {
            emit_g_tma_tail_fixup(&mut body, dk, THREADS, async_mma, "CFO");
        }
    } else if streamed_dk || spec.mixed_whole() {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    } else {
        publish_copies(&mut body, async_mma);
    }
    super::chunk_bwd::emit_prepare_step_exponents(&mut body, spec, true, false);

    let documents = documents_within(spec);
    let scale_q_o = |body: &mut Vec<Line>, width: u32, pitch: u32| {
        super::chunk_bwd::emit_scale_query_tile(body, spec, core_matrix, width, pitch, "%f_tmp", "%f_old");
    };
    let load_key_stripe = |body: &mut Vec<Line>, src: &str, dst: &str, d0: u32, cols: u32, tag: &str| {
        chunk_start(body, src, token_stride(hk, dk) * u64::from(io_eb));
        if d0 != 0 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_src", [vreg_op("%rd_src"), imm((d0 * io_eb) as u64)]));
        }
        emit_stage_tile(
            body, Staged::spec_tokens(spec), "%rd_src", dst, (c, vreg_op("%r_valid")), (cols, dk_tile),
            token_stride(hk, dk), core_matrix, THREADS, tag,
        );
    };

    // 2. The causal scores `S[i, j] = sum_d Q[i, d] K[j, d] 2^(g[i(, d)] - g[j(, d)])`, `j <= i`, in the tokens'
    //    dtype: a head's decay (or none) a factor of the tensor cores' product, a key dimension's by the threads; a
    //    pair of two of a packed chunk's documents none (`first`, the register holding the first row of `row`'s
    //    document, `emit_document_first_row`).
    if streamed_dk {
        for d0 in (0..dk_pad).step_by(dk_tile as usize) {
            let cols = (dk - d0).min(dk_tile);
            load_key_stripe(&mut body, "%rd_q", "%r_q_addr", d0, cols, &format!("QS_{d0}"));
            load_key_stripe(&mut body, "%rd_k", "%r_k_addr", d0, cols, &format!("KS_{d0}"));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            emit_chunk_product(
                &mut body, (family, core_matrix), SLICE, dtype, req.accurate, c, dk_tile,
                "%r_q_addr", 0, c, dk_tile * eb, false,
                "%r_k_addr", 0, c, dk_tile * eb, RightOperand::KMajor,
                d0 > 0, false,
            );
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        MatrixResult::Output.emit(&mut body, core_matrix, spec);
    } else if by_key {
        gram::emit(&mut body, spec, dk_pad, core_matrix, uses_tma, THREADS, gram::Product::Readout);
    } else {
        emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, req.accurate, c, dk_pad, "%r_q_addr", 0, c, dk_pad * eb, false, "%r_k_addr", 0, c, dk_pad * eb, RightOperand::KMajor, false, false);
        MatrixResult::Output.emit(&mut body, core_matrix, spec);
    }
    let export_tile_v4 = |body: &mut Vec<Line>, dst_ptr: &str, smem_addr: &str, width: u32, pitch: u32, tag: &str| {
        if bv != dv {
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_in", [vreg_op("%r_voff"), imm(0)]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_DONE") }));
        }
        let stride = token_stride(hv, width) * u64::from(eb);
        chunk_start(body, dst_ptr, stride);
        emit_each_element(body, c, width * eb / 16, THREADS, tag, |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
            emit_tile_addr(body, core_matrix, smem_addr, "%r_lr", "%r_lcb", c, pitch);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_row_address(body, "%rd_src", "%r_lr", stride, "%r_lc", 16);
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
            body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
        });
        if bv != dv {
            body.emit(Line::Label(format!("L_{tag}_DONE")));
        }
    };
    if spec.score_tape {
        // Each score is independent of the block of values. Only block
        // zero writes the shared result. The own-write term has its own
        // adjoint, so save the coefficients before filling the diagonal.
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        export_tile_v4(&mut body, "%rd_scores", "%r_s_addr", c, c * eb, "SCORES");
    }
    // Before the update the diagonal is empty. RWKV6 fills it with
    // Q diag(own) K^T. Assign each row a whole group of adjacent quads.
    if spec.own {
        let lanes = (1 << (dk / 4).trailing_zeros()).min(32);
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        emit_each_element(&mut body, c, lanes, THREADS, "OWN", |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_d", [vreg_op("%r_lc"), imm(2)]));
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::Label("L_OWN_D".into()));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_own"), vreg_op("%rd_off")]));
            let own = &STAGE_F32[8..12];
            body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::F32, "%rd_ptr", own)));
            body.emit(Line::scalar(Alu::ShlB32, "%r_dcb", [vreg_op("%r_d"), imm(eb_shift as u64)]));
            let keys = [STAGE_F32[4], STAGE_F32[5], STAGE_F32[6], STAGE_F32[7]];
            for (base, values) in [("%r_q_addr", QUAD), ("%r_k_addr", keys)] {
                emit_tile_addr(body, core_matrix, base, "%r_lr", "%r_dcb", c, dk_pad * eb);
                gram::load_quad(body, values, dtype);
            }
            for ((q, k), weight) in QUAD.into_iter().zip(keys).zip(own) {
                body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(q), vreg_op(weight)]));
                body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op("%f_tmp"), vreg_op(k), vreg_op("%f_sum")]));
            }
            if 4 * lanes < dk {
                body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm((4 * lanes) as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_ddone", [vreg_op("%r_d"), imm(dk as u64)]));
                body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: "L_OWN_D".into() }));
            }
            super::lanes::emit_lane_sum(body, "%f_sum", "%f_tmp", lanes);
            if spec.gated {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_beta_addr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dg".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::MulF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_dg")]));
            }
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_lc"), imm(0)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lr"), imm(eb_shift as u64)]));
            emit_tile_addr(body, core_matrix, "%r_s_addr", "%r_lr", "%r_lcb", c, c * eb);
            if eb == 4 {
                body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%r_saddr") }));
            } else {
                emit_pack_f32_to_16(body, "%f_sum", dtype);
                body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr::from("%r_saddr") }));
            }
        });
    }
    let bytes = spec.tape_dtype().element_bytes();
    if let Some(sum) = &readout && streamed_dk {
        // Streamed keys (`Dk = 256` on 99 KiB GPUs): load `V_new`, compute `S @ V_new`, then stream
        // `(Q_tile * 2^g) @ H_tile` across `d0 = 0, dk_tile, ...` into `%f_c` before storing `O`.
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        replace_tokens(&mut body, core_matrix, spec, ("%rd_vn_v", "%r_vn_addr"), bv, token_stride(hv, dv), "VN");
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_bh"), vreg_op("%r_NC")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_cidx")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_tmp"), imm(state_head_bytes(dk, dv, bytes))]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hc", [vreg_op("%rd_hc"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_voff"), imm(bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hc", [vreg_op("%rd_hc"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_row"), imm(token_stride(hv, dv) * u64::from(out_bytes))]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_out_v")]));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        for (off, n) in sum.panels() {
            let panel = (off, n, bv);
            emit_staged_term(&mut body, products, sum.products[0], panel, ["%r_s_addr", "%r_vn_addr"], (false, false));
            let mut d0 = 0;
            for &term in &sum.products[1..] {
                let dk_tile = term.k;
                let cols = (dk - d0).min(dk_tile);
                load_key_stripe(&mut body, "%rd_q", "%r_q_addr", d0, cols, &format!("QO_{off}_{d0}"));
                body.emit(Line::scalar(Alu::AddU64, "%rd_src", [vreg_op("%rd_hc"), imm(u64::from(d0) * u64::from(dv) * u64::from(bytes))]));
                emit_stage_tile(
                    &mut body, Staged::state(dtype, spec.token_tape),
                    "%rd_src", "%r_h16_addr", (dk_tile, imm(cols.into())), (bv, bv),
                    u64::from(dv), core_matrix, THREADS, &format!("H_{off}_{d0}"),
                );
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                if decays || documents {
                    scale_q_o(&mut body, dk_tile, dk_tile * eb);
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                emit_staged_term(&mut body, products, term, panel, ["%r_q_addr", "%r_h16_addr"], (true, false));
                d0 += dk_tile;
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            emit_store_product(&mut body, family, (dtype, spec.io_dtype), n, off, dv, token_stride(hv, dv), if spec.wide || io_eb == 4 { ProductOutput::Wide } else { ProductOutput::Narrow }, None);
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
    } else if !spec.tapes_only || spec.query_tape {
        // 3. The queries in place to `Q[i] 2^g[i(, d)]` (the readout's exponent), which meet the entering state, once
        //    every warp has read them for the scores: a packed chunk's past its first document zero, the entering
        //    state its first document's. When `vn_off` stays disjoint from `g_off` (`bv <= dk_pad`), launch `V_new`
        //    TMA immediately after retiring `K` so its HBM transfer overlaps both `Q *= 2^g` (and fused `p_qg`
        //    export) and `H` staging.
        let g_bytes = match req.decay {
            DecayKind::None => 0,
            DecayKind::PerHead => if spec.step_exponents { c * 8 } else { c * 4 },
            DecayKind::PerKeyDim => c * dk * 4,
        };
        let vn_disjoint_g = g_bytes == 0
            || layout.vn_off + c * bv * eb <= layout.g_off
            || layout.g_off + g_bytes <= layout.vn_off;
        let early_vn_tma = !prefetch_vh && !spec.tapes_only && uses_tma && vn_disjoint_g;
        let fused_q_v4 = by_key && eb == 2 && dk.is_multiple_of(8);
        let issue_vn_tma = |body: &mut Vec<Line>| {
            body.emit(Line::scalar(Alu::AddU32, "%r_fbar", [vreg_op("%r_bars"), imm(8)]));
            emit_tma_4d_phase(
                body, "%r_fbar", &[("p_v_new", "%r_vn_addr", dtype, bv, Some("%r_voff"), "%r_h")], "L_O_TMA1",
            );
        };
        if early_vn_tma {
            // `V_new` TMA overwrites retired `K`, so generic-proxy reads must be fenced before TMA.
            publish_tiles(&mut body, true);
            issue_vn_tma(&mut body);
        } else {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        if fused_q_v4 {
            let pack = Alu::pack_16x2(dtype != MmaDType::F16);
            if spec.query_tape {
                chunk_start(&mut body, "%rd_qg", token_stride(hv, dk) * u64::from(eb));
                if bv != dv {
                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_ddone", [vreg_op("%r_voff"), imm(0)]));
                }
            }
            emit_each_element(&mut body, c, dk / 8, THREADS, "QD8", |body| {
                body.emit(Line::scalar(Alu::ShlB32, "%r_d", [vreg_op("%r_lc"), imm(3)]));
                emit_load_g_pair(
                    body, spec.readout, vreg_op("%r_lr"), "%r_d", dk, uses_tma,
                    &STAGE_F32[0..8],
                );
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                emit_tile_addr(body, core_matrix, "%r_q_addr", "%r_lr", "%r_lcb", c, dk_pad * eb);
                body.emit(Line::scalar(Alu::MovU32, "%r_aptr", [vreg_op("%r_saddr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_aptr") }));
                if documents {
                    emit_first_document(body, "%p_doc", "%r_lr");
                }
                for p in 0..4usize {
                    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{p}").into() }));
                    emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                    body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
                    emit_unpack_16_to_f32(body, "%f_old", dtype);
                    let (g0, g1) = (STAGE_F32[2 * p], STAGE_F32[2 * p + 1]);
                    if documents {
                        body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: g0.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                        body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: g1.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                    }
                    emit_exp2_f32(body, "%f_dg", g0, req.accurate);
                    body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_dg")]));
                    emit_exp2_f32(body, "%f_dg", g1, req.accurate);
                    body.emit(Line::scalar(Alu::MulF32, "%f_old", [vreg_op("%f_old"), vreg_op("%f_dg")]));
                    body.emit(Line::scalar(pack, &format!("%r_pk{p}"), [vreg_op("%f_old"), vreg_op("%f_tmp")]));
                    if documents {
                        body.emit(Line::scalar(Alu::SelpB32, &format!("%r_pk{p}"), [vreg_op(&format!("%r_pk{p}")), imm(0), vreg_op("%p_doc")]));
                    }
                }
                if !spec.tapes_only {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_aptr") }));
                }
                if spec.query_tape {
                    emit_row_address(body, "%rd_src", "%r_lr", token_stride(hv, dk) * u64::from(eb), "%r_lc", 16);
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
                    if bv != dv {
                        body.emit(Line::scalar(Alu::AndPred, "%p_rowok", [vreg_op("%p_rowok"), vreg_op("%p_ddone")]));
                    }
                    body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
                }
            });
        } else if decays || documents {
            if !by_key && dk.is_multiple_of(16) && c == 64 {
                scale_q_o(&mut body, dk, dk_pad * eb);
            } else {
                emit_each_quad(&mut body, c, dk, THREADS, "QD", |body| {
                    decay_columns(body, spec, core_matrix, true);
                });
            }
        }
        if spec.tapes_only {
            if spec.query_tape && !fused_q_v4 {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                export_tile_v4(&mut body, "%rd_qg", "%r_q_addr", dk, dk_pad * eb, "QG");
            }
        } else if let Some(sum) = &readout {
            if prefetch_vh || early_vn_tma {
                if !async_h {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
            } else {
                // `V_new` TMA (when overlaid on `K`) needs a proxy fence; non-TMA only needs `async_mma`.
                publish_tiles(&mut body, uses_tma || async_mma);
                if uses_tma {
                    issue_vn_tma(&mut body);
                } else {
                    replace_tokens(&mut body, core_matrix, spec, ("%rd_vn_v", "%r_vn_addr"), bv, token_stride(hv, dv), "VN");
                }
            }
            if spec.query_tape && !fused_q_v4 {
                // Export pre-scaled `qg = Q * 2^g_q` (masked to the chunk's first document) from block 0
                // while `V_new` TMA is in flight.
                if async_h {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                export_tile_v4(&mut body, "%rd_qg", "%r_q_addr", dk, dk_pad * eb, "QG");
            }
            if async_h {
                crate::codegen::cute::emit_cp_async_wait(&mut body, 0);
            } else {
                state_origin(&mut body, bytes);
                emit_stage_tile(
                    &mut body, Staged::state(dtype, spec.token_tape),
                    "%rd_src", "%r_h16_addr", (dk_pad, imm(dk.into())), (bv, bv),
                    u64::from(dv), core_matrix, THREADS, "H",
                );
            }
            if uses_tma {
                emit_mbar_wait(&mut body, "%r_fbar", crate::codegen::inst::immediate(0), "L_O_TMA1W");
            }
            publish_tiles(&mut body, async_mma);

            // 4. `O = (Q 2^g) H_c + S V_new` a slice of values at a time, both products accumulating together.
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_row"), imm(token_stride(hv, dv) * u64::from(out_bytes))]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_out_v")]));
            for (off, n) in sum.panels() {
                for (i, &term) in sum.products.iter().enumerate() {
                    let bases = if i == 0 { ["%r_q_addr", "%r_h16_addr"] } else { ["%r_s_addr", "%r_vn_addr"] };
                    emit_staged_term(&mut body, products, term, (off, n, bv), bases, (i > 0, i + 1 < sum.products.len()));
                }
                let tag = format!("O_V4_{off}");
                let scratch = if !spec.wide && io_eb == 2 {
                    if disjoint_vh && n <= dk_pad {
                        Some(("%r_k_addr", tag.as_str(), off > 0))
                    } else if off + n == bv {
                        Some(("%r_vn_addr", tag.as_str(), true))
                    } else if core_matrix && n == 64 && dk_pad >= 64 && off == 0 {
                        // Under core_matrix B128, `H[:, 0..64]` occupies `[0..dk_pad*128)` while
                        // later slices read `[dk_pad*128..)`, so `H[0..8 KiB]` is dead scratch.
                        Some(("%r_h16_addr", tag.as_str(), true))
                    } else {
                        None
                    }
                } else {
                    None
                };
                emit_store_product(&mut body, family, (dtype, spec.io_dtype), n, off, dv, token_stride(hv, dv), if spec.wide || io_eb == 4 { ProductOutput::Wide } else { ProductOutput::Narrow }, scratch);
                if off + n < bv && scratch.is_none() {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
            }
        }
    }
    emit_pdl_exit(&mut body, req.uses_pdl);

    let o_slice_widths = readout.iter().flat_map(|sum| sum.panels().map(|(_, n)| n));
    let mut reg_decls = chunk_base_registers(
        &["%p_ddone"],
        &[
            "%r_cidx", "%r_voff", "%r_beta_addr", "%r_q_addr", "%r_k_addr", "%r_vn_addr",
            "%r_h16_addr", "%r_s_addr", "%r_fbar", "%r_d", "%r_dcb", "%r_aptr",
        ],
        &[
            "%rd_q", "%rd_k", "%rd_vn", "%rd_hc", "%rd_out", "%rd_g", "%rd_beta", "%rd_row",
            "%rd_src", "%rd_dst", "%rd_vn_v", "%rd_out_v", "%rd_own", "%rd_scores", "%rd_qg",
        ],
        &["%f_sum"],
        (family, dtype),
        o_slice_widths,
    );
    if by_key {
        reg_decls.extend(gram::registers(0));
    } else if spec.own || spec.step_exponents {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]));
    }
    if spec.mixed_whole() {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_t"]));
    }
    reg_decls.extend(accurate_reg_decls(req, eb));
    finalize_planned_recurrence_kernel(
        Emitter::ChunkForwardOutput,
        facts,
        planned,
        1,
        Some("smem_cfwd".into()),
        reg_decls,
        body,
    )
}

/// Shared memory of a chunk's WY backward (`emit_recurrence_chunk_wu_bwd_ptx`), after the header: the chunk's
/// exponents, write gates and the write gates' and exponents' gradients (`F32 [C]` each, one piece), a key
/// dimension's exponents (`F32 [C, Dk]`, a decay a key dimension's, else none), a correction's reads of its own
/// (`[C, Dk_pad]`, `ChunkRecurrenceBwdSpec::reads`, else none), its keys and keys `K 2^g` (`[C, Dk_pad]`), values
/// (`[C, Dv]`), `dW` (`[C, Dk_pad]`) and `dU` (`[C, Dv]`), its inverse `T`, `T`'s columns scaled, `dT` then `X = dT
/// T^T`, and the scores' gradient `dS` (`[C, C]` each, the tensor cores' layout), and two `F32 [C, C]` products.
/// The scaled keys retire after `dW (K 2^g)^T`. Their storage then holds `T` beside `dT` and later `dS`.
/// The values retire after `dU V^T`. Their space holds `X`, the Gram matrix or the scaled inverse.
/// Keywise exponents use both value tiles before the values arrive and again after the value gradient leaves.
/// Without those exponents, a separate read operand lets K defer its load until dU has retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkWuBwdLayout {
    pub vecs_off: u32,
    pub gk_off: u32,
    pub r_off: u32,
    pub k_off: u32,
    pub kg_off: u32,
    pub v_off: u32,
    pub dw_off: u32,
    pub du_off: u32,
    pub t_off: u32,
    pub ts_off: u32,
    pub d16_off: u32,
    pub s16_off: u32,
    pub f1_off: u32,
    pub f2_off: u32,
    pub col_off: u32,
    pub total_bytes: u32,
}

/// The layout of a chunk's WY backward of `decay` over keys of `key_dim` and values of `value_dim`, with `reads` of
/// its own or not.
pub fn derive_chunk_wu_bwd_layout(
    decay: DecayKind,
    key_dim: u32,
    value_dim: u32,
    reads: bool,
) -> Result<ChunkWuBwdLayout, RecurrencePlanError> {
    let (mut tiles, dk) = chunk_storage(key_dim)?;
    let vecs_off = tiles.tile(CHUNK, 4, 4)?;
    let by_key = matches!(decay, DecayKind::PerKeyDim);
    let r_off = if reads { tiles.tile(CHUNK, dk, 2)? } else { 0 };
    // Only the erase vector is needed before dV. For keywise decay the
    // later value space belongs to exponents, so reserve K from the start.
    let early_k = if reads && !by_key { None } else { Some(tiles.tile(CHUNK, dk, 2)?) };

    // The scaled keys retire before the two inverse-sized matrices.
    let mut inverse = tiles;
    let kg_off = tiles.tile(CHUNK, dk, 2)?;
    let d16_off = inverse.tile(CHUNK, CHUNK, 2)?;
    let s16_off = d16_off;
    let t_off = inverse.tile(CHUNK, CHUNK, 2)?;
    tiles.overlay(inverse)?;
    let dw_off = tiles.tile(CHUNK, dk, 2)?;

    // The value tile later holds an fp32 Gram. The exponent tile
    // appears before V and again after dU has retired.
    let mut gates = tiles;
    let mut gram = tiles;
    let v_off = tiles.tile(CHUNK, value_dim, 2)?;
    let f2_off = gram.tile(CHUNK, CHUNK, 4)?;
    tiles.overlay(gram)?;
    let mut keys = tiles;
    let du_off = tiles.tile(CHUNK, value_dim, 2)?;
    let k_off = match early_k {
        Some(k) => k,
        None => {
            let k = keys.tile(CHUNK, dk, 2)?;
            tiles.overlay(keys)?;
            k
        }
    };
    let gk_off = if by_key { gates.tile(CHUNK, key_dim, 4)? } else { 0 };
    tiles.overlay(gates)?;
    let ts_off = if decay == DecayKind::PerHead { f2_off } else { t_off };
    let f1_off = tiles.tile(CHUNK, CHUNK, 4)?;
    let total_bytes = tiles.bytes();
    Ok(ChunkWuBwdLayout {
        vecs_off, gk_off, r_off, k_off, kg_off, v_off, dw_off, du_off, t_off, ts_off, d16_off, s16_off, f1_off,
        f2_off, col_off: 0, total_bytes,
    })
}

/// Derives the WY backward layout for `facts` and `dtype`, appending a 12 KiB `[48, 64]` FP32
/// column-partial tile (`col_off`) on BF16 keywise launches where it fits in SMEM without reducing
/// CTA/SM occupancy so off-diagonal `gram::pull` runs on tensor cores (`wgmma.m64n16k16` on Hopper,
/// `ldmatrix.x4` + `mma.sync.m16n8k16` on Blackwell/Ampere/Ada) while preserving 2 CTAs/SM at
/// `Dk = Dv = 128` (`112,640 B <= 115,200 B` on B200/B300 and `<= 115,712 B` on H100).
fn derive_chunk_wu_bwd_layout_for(
    facts: NvidiaTargetFacts,
    spec: ChunkRecurrenceBwdSpec,
) -> Result<ChunkWuBwdLayout, RecurrencePlanError> {
    let req = spec.req;
    let (dtype, decay, key_dim, value_dim, reads) =
        (req.dtype, req.decay, req.key_dim, req.value_dim, spec.reads);
    let mut layout = derive_chunk_wu_bwd_layout(decay, key_dim, value_dim, reads)?;
    let smem_cta_tier = |bytes| facts.shared_residency(THREADS, bytes);
    let col_bytes = 48 * CHUNK * 4;
    let half_smem = (facts.smem_per_sm / 2).saturating_sub(facts.reserved_smem_per_cta);
    let next_bytes = layout.total_bytes.saturating_add(col_bytes);
    let keeps_occ = layout.total_bytes > half_smem || next_bytes <= half_smem;
    if dtype == MmaDType::Bf16
        && decay == DecayKind::PerKeyDim
        && key_dim >= CHUNK
        && next_bytes <= facts.max_smem_bytes
        && keeps_occ
    {
        layout.col_off = layout.total_bytes;
        layout.total_bytes = next_bytes;
    }
    // On TMA launches where keeping `T` (`p_a`, 8 KiB) disjoint from `kg_off` fits in the exact
    // same per-SM CTA occupancy tier (e.g. B300/B200/H100 `PerHead` `Dk=Dv=128`: `100,352 -> 108,544 B`,
    // still 2 CTAs/SM), load `T` inside `INIT` TMA phase 0 and eliminate the blocking mid-kernel `T` TMA stall.
    let dk_pad = align_up(key_dim, CHUNK);
    let t_bytes = CHUNK * CHUNK * 2;
    if uses_chunk_tma(facts.family, spec)
        && decay != DecayKind::PerKeyDim
        && layout.t_off < layout.kg_off + CHUNK * dk_pad * 2
    {
        let with_t = layout.total_bytes.saturating_add(t_bytes);
        if with_t <= facts.max_smem_bytes && smem_cta_tier(with_t) >= smem_cta_tier(layout.total_bytes) {
            layout.t_off = layout.total_bytes;
            if decay != DecayKind::PerHead {
                layout.ts_off = layout.t_off;
            }
            layout.total_bytes = with_t;
        }
    }
    Ok(layout)
}

/// A keywise pullback drains its partial product through the retired
/// chunk matrix. The other key gradients go straight to their tokens.
fn wy_gradient_columns(req: RecurrencePlanRequest) -> u32 {
    let keys = if req.decay == DecayKind::PerKeyDim { CHUNK } else { align_up(req.key_dim, CHUNK) };
    keys.max(req.value_dim)
}

/// Plans a chunk's WY backward of `spec` (`ChunkStage::WuBwd`) against `facts`.
fn plan_chunk_wu_bwd_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkWuBwdLayout), RecurrencePlanError> {
    let facts = super::chunk_facts(facts)?;
    check_chunk_request(spec, facts, ChunkStage::WuBwd)?;
    let req = spec.req;
    let layout = derive_chunk_wu_bwd_layout_for(facts, spec)?;
    if layout.total_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let (c, dk, dv, hv) = (CHUNK, req.key_dim, req.value_dim, req.num_heads);
    let io = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let mut params = ["p_k", "p_v", "p_beta"].map(pointer).to_vec();
    let mut arg_specs = vec![leading_operand(io, spec.key_heads(), dk), token_operand(io, hv, dv), token_vector(hv)];
    let decay = decay_operand(req.decay, hv, dk);
    if let Some(g) = decay {
        params.push(pointer("p_g"));
        arg_specs.push(g);
    }
    push_reads(spec, &mut params, &mut arg_specs);
    params.extend(["p_a", "p_dw", "p_du"].map(pointer));
    arg_specs.extend([token_operand(io, hv, c), token_operand(io, hv, dk), token_operand(io, hv, dv)]);
    push_chunk_table(spec, &mut params, &mut arg_specs);
    // The keys' gradient a value head's, `[B, T, Hv, Dk]`: a key head's is the sum of its value heads'.
    let mut ret_specs = vec![token_operand(io, hv, dk), token_operand(io, hv, dv), token_vector(hv)];
    params.extend(["p_dk", "p_dv", "p_dbeta"].map(pointer));
    if let Some(g) = decay {
        params.push(pointer("p_dg"));
        ret_specs.push(g);
    }
    // The reads' gradient a value head's, as the keys'.
    if spec.reads {
        params.push(pointer("p_dr"));
        ret_specs.push(token_operand(io, hv, dk));
    }
    let mut tma_params = Vec::new();
    if uses_chunk_tma(facts.family, spec) {
        let dk_pad = align_up(dk, CHUNK);
        let tok_dt = mma_dtype_to_tma_dtype(req.dtype);
        tma_params.extend([
            ("p_k", dk_pad, tok_dt, 2),
            ("p_v", dv, tok_dt, 2),
            ("p_a", c, tok_dt, 2),
            ("p_dw", dk_pad, tok_dt, 2),
            ("p_du", dv, tok_dt, 2),
        ]);
        if spec.reads {
            tma_params.push(("p_r", dk_pad, tok_dt, 2));
        }
    }
    let launch = ChunkLaunch::single_stage(
        spec,
        facts,
        String::new(),
        params,
        arg_specs,
        ret_specs,
        tma_params,
        layout.total_bytes,
        wy_gradient_columns(req),
    );
    Ok((planned_chunk_launch(spec, facts, ChunkStage::WuBwd, launch)?, layout))
}

/// Plans a chunk's WY backward under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_wu_bwd_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_wu_bwd_internal(spec, facts).map(|(planned, _)| planned)
}

/// Emits a chunk's WY backward for `spec`'s target.
pub fn emit_recurrence_chunk_wu_bwd_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_wu_bwd_ptx_with_facts(spec, facts)
}

/// Emits a chunk's WY backward (the WY launch's transpose, fla's `prepare_wy_repr_bwd`) under explicit
/// [`NvidiaTargetFacts`]: a CTA a chunk of a value head, its keys `[B, T, Hk, Dk]`, values `[B, T, Hv, Dv]`, write
/// gates and, with a decay, each chunk's cumulative base-2 log decays (`F32 [B, T, Hv]` a head's, `[B, T, Hv, Dk]`
/// a key dimension's), each chunk's inverse `T` (`[B, T, Hv, C]`, the WY launch's) and the gradients of `W` and
/// `U`; its results the keys' gradient of the WY form a value head's (`[B, T, Hv, Dk]`, a key head's the sum of its
/// value heads'), the values', the write gates' and, with a decay, the cumulative exponents' (the decay's shape).
/// A keywise gate factors across a 16-token boundary as in the forward solve. The gradients of both
/// operands use relative exponents inside their documents. The contribution through `KB` meets each
/// key dimension’s `2^g` after the tensor cores’ `(T diag(beta))^T dW`.
/// With reads of the correction's own (`spec.reads`, `R`, else the keys), `RB = diag(beta) R 2^g`, `VB = diag(beta)
/// V`, `T = (I + M)^-1`, `M[i, j] = beta_i R_i.K_j 2^(g_i - g_j)` (`j < i`): `dT = (dW (R 2^g)^T + dU V^T)
/// diag(beta)`, the write gates' and exponents' gradients through `RB` and `VB` columns of `T .* dT'` summed, `dM =
/// -tril(T^T dT T^T, -1)`, `dR = (T diag(beta 2^g))^T dW + dS K` and `dK = dS^T R` (their sum the keys' where the
/// reads are the keys) with `dS = dM .* beta_i 2^(g_i - g_j)`, `dV = (T diag(beta))^T dU`: no `[C, D]` gradient
/// held apart. The reads' gradient is a value head's, `[B, T, Hv, Dk]`, as the keys'.
pub fn emit_recurrence_chunk_wu_bwd_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = plan_chunk_wu_bwd_internal(spec, facts)?;
    let ChunkFwdVars { req, family, dtype, core_matrix, async_mma, c, dk, dv, hv, hk, .. } =
        ChunkFwdVars::from(spec, &planned)?;
    let dk_pad = align_up(dk, 64);
    let ex2 = Alu::Ex2FtzF32;
    let by_head = matches!(req.decay, DecayKind::PerHead);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);
    let decays = by_head || by_key;
    let uses_tma = uses_chunk_tma(family, spec);
    // The Gram's rows and `W`'s keys: a correction's reads of its own (`spec.reads`), else the keys; their tile and
    // its offset.
    let (rows_addr, rows_off) =
        if spec.reads { ("%r_r_addr", layout.r_off) } else { ("%r_k_addr", layout.k_off) };
    // `ln 2`, the exponents' base-2 chain.
    let (g_vec, b_vec, db_vec, dg_vec) = (0, c * 4, 2 * c * 4, 3 * c * 4);

    let mut body = Vec::<Line>::with_capacity(1400);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if !uses_tma {
        emit_load_global_ptrs(&mut body, &[
            ("%rd_k", "p_k"), ("%rd_v", "p_v"), ("%rd_a", "p_a"), ("%rd_dw", "p_dw"), ("%rd_du", "p_du"),
        ]);
        if spec.reads {
            emit_load_global_ptr(&mut body, "%rd_r", "p_r");
        }
    }
    emit_load_global_ptrs(&mut body, &[
        ("%rd_beta", "p_beta"), ("%rd_dk", "p_dk"), ("%rd_dv", "p_dv"), ("%rd_dbeta", "p_dbeta"),
    ]);
    if decays {
        emit_load_global_ptrs(&mut body, &[("%rd_g", "p_g"), ("%rd_dg", "p_dg")]);
    }
    if spec.reads {
        emit_load_global_ptr(&mut body, "%rd_dr", "p_dr");
    }
    emit_wy_coordinates(&mut body, spec, c);
    let (dk_b, dv_b) = (u64::from(dk) * 2, u64::from(dv) * 2);
    let mut columns = vec![("%rd_beta", "%r_h", 4u64), ("%rd_dk", "%r_h", dk_b), ("%rd_dv", "%r_h", dv_b), ("%rd_dbeta", "%r_h", 4)];
    if !uses_tma {
        columns.extend([
            ("%rd_k", "%r_hk", dk_b), ("%rd_v", "%r_h", dv_b), ("%rd_a", "%r_h", u64::from(c) * 2),
            ("%rd_dw", "%r_h", dk_b), ("%rd_du", "%r_h", dv_b),
        ]);
        if spec.reads {
            columns.push(("%rd_r", "%r_hk", dk_b));
        }
    }
    if decays {
        let g_bytes = if by_key { u64::from(dk) * 4 } else { 4 };
        columns.push(("%rd_g", "%r_h", g_bytes));
        columns.push(("%rd_dg", "%r_h", g_bytes));
    }
    if spec.reads {
        columns.push(("%rd_dr", "%r_h", dk_b));
    }
    emit_heads(&mut body, spec, &columns);
    emit_launch_chunk(&mut body, spec, c, "%rd_row");
    emit_chunk_smem_setup(
        &mut body,
        "smem_cfwd",
        &[
            ("%r_vec_addr", layout.vecs_off), ("%r_k_addr", layout.k_off), ("%r_kg_addr", layout.kg_off),
            ("%r_v_addr", layout.v_off), ("%r_dw_addr", layout.dw_off), ("%r_du_addr", layout.du_off),
            ("%r_t_addr", layout.t_off), ("%r_ts_addr", layout.ts_off), ("%r_d16_addr", layout.d16_off),
            ("%r_s16_addr", layout.s16_off), ("%r_f1_addr", layout.f1_off), ("%r_f2_addr", layout.f2_off),
            ("%r_g_addr", layout.gk_off), ("%r_r_addr", layout.r_off),
        ],
    );
    emit_non_bw_lane_setup(&mut body);
    let vec_at = |body: &mut Vec<Line>, off: u32, token: &str| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op(token), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_vec_addr"), vreg_op("%r_soff")]));
        if off > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(off as u64)]));
        }
    };

    let values = [("%rd_v", "%r_v_addr", "V"), ("%rd_du", "%r_du_addr", "DU")];
    let keys = |body: &mut Vec<Line>| {
        stage_tokens(body, core_matrix, spec, ("%rd_k", "%r_k_addr"), (dk, dk_pad), token_stride(hk, dk), "K");
    };
    let keys_after_du = layout.k_off == layout.du_off;
    let early_t = layout.t_off >= layout.kg_off + c * dk_pad * 2;
    let load_exponents = |body: &mut Vec<Line>, tag: &str| {
        let stride = token_stride(hv, dk);
        chunk_start(body, "%rd_g", stride * 4);
        emit_stage_tile(
            body, Staged::Exponents, "%rd_src", "%r_g_addr", (c, vreg_op("%r_last")), (dk, dk),
            stride, false, THREADS, tag,
        );
    };
    let tma_phase = |body: &mut Vec<Line>, slot: u32, entries: &[(&str, &str, MmaDType, u32, &str)], tag: &str| {
        body.emit(Line::scalar(Alu::AddU32, "%r_fbar", [vreg_op("%r_bars"), imm((slot * 8) as u64)]));
        let wrapped: Vec<_> = entries.iter().map(|&(p, d, dt, cols, h)| (p, d, dt, cols, None, h)).collect();
        emit_tma_4d_phase(body, "%r_fbar", &wrapped, &format!("L_WUB_TMA_{tag}"));
    };
    if uses_tma {
        body.emit(Line::scalar(Alu::MovU32, "%r_bars", [vreg_op("%r_smem_base")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tma_row0", [vreg_op("%r_cidx"), imm(6)]));
        emit_mbar_init(&mut body, "%r_bars", 4);
        let mut init = Vec::new();
        if !keys_after_du {
            init.push(("p_k", "%r_k_addr", dtype, dk_pad, "%r_hk"));
        }
        if spec.reads {
            init.push(("p_r", "%r_r_addr", dtype, dk_pad, "%r_hk"));
        }
        init.push(("p_dw", "%r_dw_addr", dtype, dk_pad, "%r_h"));
        if early_t {
            init.push(("p_a", "%r_t_addr", dtype, c, "%r_h"));
        }
        if !by_key {
            init.push(("p_v", "%r_v_addr", dtype, dv, "%r_h"));
            init.push(("p_du", "%r_du_addr", dtype, dv, "%r_h"));
        }
        tma_phase(&mut body, 0, &init, "INIT");
        if by_key {
            // Overlap bank-XORed `G` staging (no TMA swizzle needed; keeps `cwu_bwd` at 98 KiB =
            // 2 CTAs/SM on H100 and avoids serial TMA reloads to the overlaid `V`/`dU` tile).
            load_exponents(&mut body, "GK0");
        }
    } else {
        if !keys_after_du {
            keys(&mut body);
        }
        if spec.reads {
            stage_tokens(&mut body, core_matrix, spec, ("%rd_r", "%r_r_addr"), (dk, dk_pad), token_stride(hk, dk), "R");
        }
        stage_tokens(&mut body, core_matrix, spec, ("%rd_dw", "%r_dw_addr"), (dk, dk_pad), token_stride(hv, dk), "DW");
        if by_key {
            stage_exponents(&mut body, dk, hv);
        } else {
            for (src, dst, tag) in values {
                stage_tokens(&mut body, core_matrix, spec, (src, dst), (dv, dv), token_stride(hv, dv), tag);
            }
        }
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(c as u64)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_VEC_DONE".into() }));
    body.emit(Line::scalar(Alu::MinU32, "%r_lr", [vreg_op("%r_tid"), vreg_op("%r_last")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_lr")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_row"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(u64::from(hv) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
    body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
    vec_at(&mut body, b_vec, "%r_tid");
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
    if by_head {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g"), vreg_op("%rd_off")]));
        vec_at(&mut body, g_vec, "%r_tid");
        emit_load_head_g_and_exp2(&mut body, spec.step_exponents, ex2, db_vec);
    }
    body.emit(Line::Label("L_VEC_DONE".into()));
    if by_head {
        body.emit(Line::scalar(Alu::AddU32, "%r_g_addr", [vreg_op("%r_vec_addr"), imm(db_vec as u64)]));
    }
    if uses_tma {
        emit_mbar_wait(&mut body, "%r_fbar", crate::codegen::inst::immediate(0), "L_WUB_TMAW_INIT");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    } else {
        publish_copies(&mut body, false);
    }
    let documents = documents_within(spec);
    if spec.step_exponents {
        emit_step_exponents_warp_scan(
            &mut body,
            ("%r_vec_addr", g_vec),
            documents,
            "L_WUB_SE_DONE",
            |body| {
                body.emit(Line::scalar(ex2, "%f_dg", [vreg_op("%f_dg")]));
                body.emit(Line::scalar(ex2, "%f_old", [vreg_op("%f_old")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dg")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (db_vec) as i64 } }));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_old")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (db_vec + 128) as i64 } }));
            },
        );
    }
    emit_each_element(&mut body, c, dk_pad / 8, THREADS, "KG", |body| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
        if documents {
            // Only the chunk's first document reads its entering state.
            emit_first_document(body, "%p_doc", "%r_lr");
            emit_tile_addr(body, core_matrix, "%r_dw_addr", "%r_lr", "%r_lcb", c, dk_pad * 2);
            body.emit(Line::scalar(Alu::MovB32, "%r_pk0", [imm(0)]));
            body.emit(Line::guarded("%p_doc", true, Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk0"), vreg_op("%r_pk0"), vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
        }
        match req.decay {
            DecayKind::PerKeyDim => {
                body.emit(Line::scalar(Alu::ShlB32, "%r_d", [vreg_op("%r_lc"), imm(3)]));
                body.emit(Line::scalar(Alu::MinU32, "%r_d", [vreg_op("%r_d"), imm((dk - 8) as u64)]));
                emit_load_g_pair(
                    body, ChunkReadout::After, vreg_op("%r_lr"), "%r_d", dk, false,
                    &STAGE_F32[0..8],
                );
                for gate in &STAGE_F32[..8] {
                    body.emit(Line::scalar(ex2, gate, [vreg_op(gate)]));
                }
            }
            DecayKind::PerHead => {
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lr"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_addr"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dg".into()], addr: ins::Addr::from("%r_saddr") }));
            }
            DecayKind::None => {}
        }
        emit_tile_addr(body, core_matrix, rows_addr, "%r_lr", "%r_lcb", c, dk_pad * 2);
        body.emit(Line::scalar(Alu::SubU32, "%r_aptr", [vreg_op("%r_saddr"), imm(rows_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_aptr", [vreg_op("%r_aptr"), imm(layout.kg_off as u64)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
        match req.decay {
            DecayKind::PerKeyDim => emit_scale_v4_packed(body, dtype, |k| STAGE_F32[k]),
            DecayKind::PerHead => emit_scale_v4_packed(body, dtype, |_| "%f_dg"),
            DecayKind::None => {}
        }
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_aptr") }));
    });
    // Key scaling has consumed the exponents. On Hopper TMA (`overlap_vdu`), publish `K 2^g`
    // and launch `V`/`dU` TMA immediately so their 32 KiB HBM transfer overlaps `dW (K 2^g)^T`.
    let overlap_vdu = uses_tma && by_key;
    if overlap_vdu {
        publish_tiles(&mut body, true);
        tma_phase(
            &mut body,
            1,
            &[("p_v", "%r_v_addr", dtype, dv, "%r_h"), ("p_du", "%r_du_addr", dtype, dv, "%r_h")],
            "VDU",
        );
    } else if by_key {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        for (src, dst, tag) in values {
            replace_tokens(&mut body, core_matrix, spec, (src, dst), dv, token_stride(hv, dv), tag);
        }
        publish_tiles(&mut body, async_mma);
    } else {
        publish_tiles(&mut body, async_mma);
    }

    // One warp owns 16 columns. Each lane folds eight rows of four
    // adjacent columns, then exchanges sums with the other seven owners.
    // The inverse is lower triangular. The last fold reads the strict
    // document-local lower triangle masked when P was formed.
    enum Columns {
        Key,
        Write,
        Later,
    }
    let inverse = WyTile { matrix: core_matrix, dtype, source: "%r_t_addr", pitch: c * 2 };
    let fold = |body: &mut Vec<Line>, part: Columns| {
        let (tag, dst) = match part {
            Columns::Key => ("DGK", dg_vec),
            Columns::Write => ("DB", db_vec),
            Columns::Later => ("DGM", dg_vec),
        };
        let product = &STAGE_F32[4..8];
        let beta = &STAGE_F32[8..12];
        let sums = &STAGE_F32[12..16];
        let rows = THREADS / (c / 4);
        let columns = 32 / rows;
        body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_lane"), imm((columns - 1) as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_lc", [vreg_op("%r_warp"), imm(columns as u64), vreg_op("%r_lc")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(2)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_lane"), imm(columns.trailing_zeros() as u64)]));
        if !matches!(part, Columns::Later) {
            vec_at(body, b_vec, "%r_lc");
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", beta)));
        }
        for sum in sums {
            body.emit(Line::scalar(Alu::MovF32, sum, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::Label(format!("L_CS_{tag}")));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_lr"), imm(c as u64), vreg_op("%r_lc")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_f1_addr")]));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", product)));
        if matches!(part, Columns::Later) {
            vec_at(body, b_vec, "%r_lr");
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr::from("%r_saddr") }));
        } else {
            inverse.load(body);
        }
        for ((sum, p), t) in sums.iter().zip(product).zip(QUAD) {
            let scale = if matches!(part, Columns::Later) { "%f_old" } else { t };
            body.emit(Line::scalar(Alu::FmaF32, sum, [vreg_op(p), vreg_op(scale), vreg_op(sum)]));
        }
        if matches!(part, Columns::Write) {
            // dT = tril(F1 diag(beta), -1). Narrow each group in its
            // owning lane while both the product and beta are live.
            for (value, p) in QUAD.iter().zip(product) {
                body.emit(Line::scalar(Alu::MovF32, value, [vreg_op(p)]));
            }
            lower_quad(body, documents, |body, index, value| {
                body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op(beta[index])]));
            });
            store_quad(body, core_matrix, "%r_d16_addr", c * 2, dtype);
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(rows as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(c as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_CS_{tag}") }));
        for sum in sums {
            super::lanes::emit_strided_lane_sum(body, sum, "%f_tmp", rows, columns);
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lane"), imm(columns as u64)]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_CSE_{tag}") }));
        vec_at(body, dst, "%r_lc");
        if matches!(part, Columns::Later) {
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &QUAD)));
        }
        for ((sum, b), old) in sums.iter().zip(beta).zip(QUAD) {
            match part {
                Columns::Key => {
                    body.emit(Line::scalar(Alu::MulF32, sum, [vreg_op(sum), vreg_op(b)]));
                    if !spec.step_decay {
                        body.emit(Line::scalar(Alu::MulF32, sum, [vreg_op(sum), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LN_2.to_bits()))]));
                    }
                }
                Columns::Later => {
                    body.emit(Line::scalar(Alu::MulF32, sum, [vreg_op(sum), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LN_2.to_bits()))]));
                    body.emit(Line::scalar(Alu::SubF32, sum, [vreg_op(old), vreg_op(sum)]));
                }
                Columns::Write => {}
            }
        }
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", sums)));
        body.emit(Line::Label(format!("L_CSE_{tag}")));
    };

    // 2. Only head decay needs dW (K 2^g)^T by itself. Otherwise
    // accumulate both outer products in the same tensor-core fragments.
    let adjoint = crate::codegen::cute::schedule::StagedSum::plan(
        "adjoint", [c, c], c, &[(dk_pad, [false, true]), (dv, [false, true])], dtype, THREADS,
    ).map_err(|e| EmitError::Internal(e.to_string()))?;
    let products = (family, core_matrix, dtype, false);
    emit_staged_term(&mut body, products, adjoint.products[0], (0, c, c), ["%r_dw_addr", "%r_kg_addr"], (false, !by_head));
    let stage_inverse = |body: &mut Vec<Line>| {
        // K 2^g has retired. Its tile holds T and dT side by side (except when `t_off` sits
        // past `kg_off` and `early_t` already overlapped `p_a` inside `INIT`).
        if uses_tma && early_t {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            return;
        }
        if uses_tma {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            tma_phase(body, 2, &[("p_a", "%r_t_addr", dtype, c, "%r_h")], "T");
            emit_mbar_wait(body, "%r_fbar", crate::codegen::inst::immediate(0), "L_WUB_TMAW_T");
        } else {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            replace_tokens(body, core_matrix, spec, ("%rd_a", "%r_t_addr"), c, token_stride(hv, c), "T");
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
    };
    if by_head {
        emit_drain_tc_to_smem_f32(&mut body, family, dtype, c, "%r_f1_addr", 0, 0, c, None, false);
        stage_inverse(&mut body);
        fold(&mut body, Columns::Key);
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    // 3. F1 = dW (K 2^g)^T + dU V^T. Fold T .* F1 into the write
    // gates' gradient and leave dT in the next product's input layout.
    if overlap_vdu {
        emit_mbar_wait(&mut body, "%r_fbar", crate::codegen::inst::immediate(0), "L_WUB_TMAW_VDU");
    }
    emit_staged_term(&mut body, products, adjoint.products[1], (0, c, c), ["%r_du_addr", "%r_v_addr"], (!by_head, false));
    emit_drain_tc_to_smem_f32(&mut body, family, dtype, c, "%r_f1_addr", 0, 0, c, by_head.then_some(SmemAccumMode::Add), false);
    if by_head {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    } else {
        stage_inverse(&mut body);
    }
    fold(&mut body, Columns::Write);
    publish_tiles(&mut body, async_mma);
    // `T`'s columns scaled by `beta_c 2^g_c` (`decayed`) or `beta_c`, in the tokens' dtype.
    let scaled_t = |body: &mut Vec<Line>, decayed: bool, dst: &str, tag: &str| {
        // Each thread owns fixed 8 columns across all 4 row iterations (`THREADS % (c / 8) == 0`),
        // hoisting `beta` (or pre-multiplied `beta * 2^g`) once before the `v4.b32` tile loop.
        let factors = &STAGE_F32[8..16];
        body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_tid"), imm((c / 8) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_dc", [vreg_op("%r_lc"), imm(3)]));
        vec_at(body, b_vec, "%r_dc");
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &factors[0..4])));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_saddr", 16), &factors[4..8])));
        if decayed {
            if spec.step_exponents {
                // `P[0..64]` sits in the upper half of `%r_f2_addr` (`+8192`), completely disjoint
                // from the 8 KiB scaled inverse `%r_ts_addr` written to `[%r_f2_addr + 0..8192)`.
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_dc"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_f2_addr"), vreg_op("%r_soff")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(8192)]));
            } else {
                vec_at(body, g_vec, "%r_dc");
            }
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &STAGE_F32[0..4])));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_saddr", 16), &STAGE_F32[4..8])));
            for (g, f) in STAGE_F32[..8].iter().zip(factors) {
                body.emit(Line::scalar(ex2, g, [vreg_op(g)]));
                body.emit(Line::scalar(Alu::MulF32, f, [vreg_op(f), vreg_op(g)]));
            }
        }
        emit_each_element(body, c, c / 8, THREADS, tag, |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
            emit_tile_addr(body, core_matrix, "%r_t_addr", "%r_lr", "%r_lcb", c, c * 2);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_scale_v4_packed(body, dtype, |k| factors[k]);
            emit_tile_addr(body, core_matrix, dst, "%r_lr", "%r_lcb", c, c * 2);
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
        });
        publish_tiles(body, async_mma);
    };
    // The value adjoint uses the same scaled inverse as the key adjoint unless a head
    // decay enters the latter. With keywise decay, finish dV before storing exponents again.
    let mut slice_widths = Vec::new();
    let mut value_gradient = |body: &mut Vec<Line>, tile: &str| {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_row"), imm(token_stride(hv, dv) * 2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_dv")]));
        let mut off = 0;
        while off < dv {
            let n = product_columns(family, dtype, dv - off);
            slice_widths.push(n);
            let values = slice_byte_offset(off, c, dv * 2, true, core_matrix, 2);
            emit_chunk_product(body, (family, core_matrix), SLICE, dtype, false, n, c, tile, 0, c, c * 2, true, "%r_du_addr", values, c, dv * 2, RightOperand::NMajor, false, false);
            let tag = format!("DV_V4_{off}");
            // Final slice drains coalesced via retired `%r_du_addr`; earlier `n <= 64` slices
            // drain coalesced via the dead upper 8 KiB of `%r_f2_addr` (`[8192..16384)`).
            let uses_f2_hi = off + n < dv && n <= 64;
            let scratch = if off + n == dv {
                Some(("%r_du_addr", tag.as_str(), true))
            } else if uses_f2_hi {
                body.emit(Line::scalar(Alu::AddU32, "%r_aptr", [vreg_op("%r_f2_addr"), imm(8192)]));
                Some(("%r_aptr", tag.as_str(), false))
            } else {
                None
            };
            emit_store_product(body, family, (dtype, spec.io_dtype), n, off, dv, token_stride(hv, dv), ProductOutput::Narrow, scratch);
            if (off + n < dv && (!uses_f2_hi || off + n + product_columns(family, dtype, dv - (off + n)) < dv))
                || (off + n == dv && (keys_after_du || by_key))
            {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            off += n;
        }
    };
    // 4. X = dT T^T. Drain directly into the retired value tile,
    // disjoint from the dT rows that ldmatrix reads across lanes.
    emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, false, c, c, "%r_d16_addr", 0, c, c * 2, false, "%r_t_addr", 0, c, c * 2, RightOperand::KMajor, false, false);
    MatrixResult::Inverse.emit(&mut body, core_matrix, spec);
    publish_tiles(&mut body, async_mma);

    // 5. `F1 = T^T X` (`dM` its negated strict lower part) and `F2 = K K^T`, the keys' Gram matrix: a key
    //    dimension's decay each pair's own inside the keys' sum, `F2[i, j] = sum_d K[i, d] K[j, d] 2^(g[i, d] -
    //    g[j, d])` below the diagonal (`j < i`, the exponent's difference at most zero), on the threads.
    emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, false, c, c, "%r_t_addr", 0, c, c * 2, true, "%r_f2_addr", 0, c, c * 2, RightOperand::NMajor, false, false);
    emit_drain_tc_to_smem_f32(&mut body, family, dtype, c, "%r_f1_addr", 0, 0, c, None, false);
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // T has retired. Scale it in place for both gradients unless the
    // key gradient has its own head decay. In that case keep T and use
    // the vacated X tile until the Gram product needs it.
    scaled_t(&mut body, false, "%r_ts_addr", "TSV");
    value_gradient(&mut body, "%r_ts_addr");
    if keys_after_du {
        if uses_tma {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            tma_phase(&mut body, 3, &[("p_k", "%r_k_addr", dtype, dk_pad, "%r_hk")], "K");
            emit_mbar_wait(&mut body, "%r_fbar", crate::codegen::inst::immediate(0), "L_WUB_TMAW_K");
        } else {
            keys(&mut body);
            publish_copies(&mut body, async_mma);
        }
    }
    if by_key {
        // dV has retired. Reload the cumulative exponents into the retired value tiles (L2-hot).
        load_exponents(&mut body, "GK_GRAM");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        gram::emit(&mut body, spec, dk_pad, core_matrix, false, THREADS, gram::Product::Pullback { beta: b_vec });
    } else {
        emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, false, c, dk_pad, rows_addr, 0, c, dk_pad * 2, false, "%r_k_addr", 0, c, dk_pad * 2, RightOperand::KMajor, false, false);
        emit_drain_tc_to_smem_f32(&mut body, family, dtype, c, "%r_f2_addr", 0, 0, c, None, false);
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // 6. Sixteen lanes own each row. In the head-wide case, form each
    // P = dM .* G .* 2^(g_i - g_j) only once, reusing its fp32 workspace
    // for the column reduction. The keywise Gram already left P and dS.
    emit_each_quad(&mut body, c, c, THREADS, "ROW", |body| {
        product_quad(body, "%r_f1_addr");
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &QUAD)));
        let products = &STAGE_F32[4..8];
        if !by_key {
            product_quad(body, "%r_f2_addr");
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", products)));
            vec_at(body, b_vec, "%r_lr");
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr::from("%r_saddr") }));
            let cols = &STAGE_F32[8..12];
            if by_head {
                if spec.step_exponents {
                    super::lanes::emit_span_quad_16_f32(
                        body, "%r_vec_addr", "%r_lr", "%r_lc", [cols[0], cols[1], cols[2], cols[3]], STAGE_F32[12],
                    );
                } else {
                    vec_at(body, g_vec, "%r_lr");
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
                    vec_at(body, g_vec, "%r_lc");
                    body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", cols)));
                }
            }
            lower_quad(body, documents, |body, i, value| {
                let p = products[i];
                body.emit(Line::scalar(Alu::NegF32, value, [vreg_op(value)]));
                body.emit(Line::scalar(Alu::MulF32, p, [vreg_op(p), vreg_op(value)]));
                body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op("%f_old")]));
                if by_head {
                    if spec.step_exponents {
                        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op(cols[i]), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
                    } else {
                        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_gi"), vreg_op(cols[i])]));
                        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
                    }
                    body.emit(Line::scalar(ex2, "%f_dg", [vreg_op("%f_dg")]));
                    body.emit(Line::scalar(Alu::MulF32, p, [vreg_op(p), vreg_op("%f_dg")]));
                    body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op("%f_dg")]));
                }
            });
            store_quad(body, core_matrix, "%r_s16_addr", c * 2, dtype);
            if by_head {
                product_quad(body, "%r_f1_addr");
                body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", products)));
            }
        }
        let terms = if by_key { &QUAD[..] } else { products };
        body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op(terms[0]), vreg_op(terms[1])]));
        body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(terms[2]), vreg_op(terms[3])]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_tmp")]));
        super::lanes::emit_lane_sum(body, "%f_sum", "%f_tmp", c / 4);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_lc"), imm(0)]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_ROW_DONE".into() }));
        vec_at(body, db_vec, "%r_lr");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_sum")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        if by_head && !spec.step_decay {
            vec_at(body, dg_vec, "%r_lr");
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_old")]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_tmp", [vreg_op("%f_sum"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LN_2.to_bits())), vreg_op("%f_tmp")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        }
        body.emit(Line::Label("L_ROW_DONE".into()));
    });
    // Head decay publishes dS with its scaled inverse. Keywise decay
    // reads dS on the lanes. Without decay, dS goes straight to MMA.
    publish_tiles(&mut body, async_mma && req.decay == DecayKind::None);
    // 7. Finalize head-wide decay gradient (direct zero-cancellation step decay when `step_decay`,
    //    otherwise cumulative-exponent subtraction for callers that reverse-cumsum downstream).
    if by_head {
        if spec.step_decay {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(32)]));
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_WUSD_DG_DONE".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_vec_addr"), imm(dg_vec.into())]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gj".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
            super::lanes::emit_warp_scan_64_f32(&mut body, super::lanes::ScanDir::ReverseIncl, "%f_gi", "%f_gj", "%f_sum");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_gi")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_gj")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
            body.emit(Line::Label("L_WUSD_DG_DONE".into()));
            // 4 warps × 16 rows: zero-subtraction 32-lane row prefix scan of `beta[i] * P[i, j]`
            // (`j < i` strictly in `%r_f1_addr`), accumulated across rows into `%r_f2_addr[4, 64]`.
            body.emit(Line::scalar(Alu::MovF32, "%f_qv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovF32, "%f_kv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lane"), imm(1)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_warp")]));
            body.emit(Line::Label("L_WUSD_ROW".into()));
            vec_at(&mut body, b_vec, "%r_lr");
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_s".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_lr"), imm(64), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_f1_addr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gj".into(), "%f_dg".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_gj", [vreg_op("%f_gj"), vreg_op("%f_s")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), vreg_op("%f_s")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_gj"), vreg_op("%f_dg")]));
            super::lanes::emit_warp_scan_up_f32(&mut body, "%f_sum", "%f_tmp", "%r_lane", 16);
            super::lanes::emit_warp_shift_up1_f32(&mut body, "%f_sum", "%f_old", "%r_lane");
            body.emit(Line::scalar(Alu::AddF32, "%f_gj", [vreg_op("%f_old"), vreg_op("%f_gj")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_dg", [vreg_op("%f_gj"), vreg_op("%f_dg")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lc"), vreg_op("%r_lr")]));
            body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_qv".into(), srcs: vec![vreg_op("%f_qv"), vreg_op("%f_gj")] }));
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_lc"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_dc"), vreg_op("%r_lr")]));
            body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_kv".into(), srcs: vec![vreg_op("%f_kv"), vreg_op("%f_dg")] }));
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(4)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(c as u64)]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_WUSD_ROW".into() }));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_warp"), imm(64), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_f2_addr")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_qv"), vreg_op("%f_kv")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            super::lanes::emit_sum_4warps_shifted_64(&mut body, "%r_f2_addr", "%f_sum");
            vec_at(&mut body, dg_vec, "%r_tid");
            body.emit(Line::scalar(Alu::MovF32, "%f_gi", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_gi")]));
            body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        } else {
            fold(&mut body, Columns::Later);
        }
        if spec.step_exponents {
            emit_step_exponents_warp_scan(
                &mut body,
                ("%r_vec_addr", g_vec),
                false,
                "L_WUB_SE2_DONE",
                |body| {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_f2_addr"), vreg_op("%r_soff")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dg")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 8192 } }));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_old")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 8320 } }));
                },
            );
        }
        scaled_t(&mut body, true, "%r_ts_addr", "TSK");
    }

    // 8. `dK = (T diag(beta 2^g))^T dW + dS K + dS^T K` a slice of keys at a time, the three products together; a key
    //    dimension's decay `(T diag(beta))^T dW` on the tensor cores and the rest on the threads
    //    (`gram::pull`), with the exponents' gradient.
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_dst", [vreg_op("%rd_row"), imm(token_stride(hv, dk) * 2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dst", [vreg_op("%rd_dst"), vreg_op("%rd_dk")]));
    if by_key {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_gdst", [vreg_op("%rd_row"), imm(token_stride(hv, dk) * 4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_gdst", [vreg_op("%rd_gdst"), vreg_op("%rd_dg")]));
    }
    if spec.reads {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_rdst", [vreg_op("%rd_row"), imm(token_stride(hv, dk) * 2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_rdst", [vreg_op("%rd_rdst"), vreg_op("%rd_dr")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_kdst", [vreg_op("%rd_dst")]));
    }
    let mut off = 0;
    while off < dk_pad {
        let n = if by_key { (dk_pad - off).min(c) } else { product_columns(family, dtype, dk_pad - off) };
        slice_widths.push(n);
        let keys = slice_byte_offset(off, c, dk_pad * 2, true, core_matrix, 2);
        if by_key {
            // `F1 = (T diag(beta))^T dW` over the slice's keys, `[C, n]`, from zero.
            emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, false, n, c, "%r_ts_addr", 0, c, c * 2, true, "%r_dw_addr", keys, c, dk_pad * 2, RightOperand::NMajor, false, false);
            emit_drain_tc_to_smem_f32(&mut body, family, dtype, n, "%r_f1_addr", 0, 0, n, None, false);
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            let keys = gram::Gradient::Solve { offset: off, stripe: n, pitch: dk_pad };
            // On Hopper (`core_matrix`), atom 0 of `dw_off` (`[0..8192)`) is contiguous `[64, 64]`;
            // on non-core row-major layouts (`Sm80..Sm120a`), `emit_row_bank_swizzle` preserves
            // 128-byte boundaries (`mask = 0x70 < 128`), so consumed cols `0..64` at stride
            // `dk_pad` are completely disjoint from untouched cols `64..dk_pad`.
            let offdiag_tc = (layout.col_off > 0).then_some(gram::OffDiagTc {
                family,
                ds16_off: layout.s16_off,
                scratch_off: layout.dw_off,
                scratch_pitch: if core_matrix { CHUNK } else { dk_pad },
                col_off: layout.col_off,
            });
            gram::pull(&mut body, spec, core_matrix, THREADS, keys, offdiag_tc);
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            off += n;
            continue;
        }
        // The reads' side `(T diag(beta 2^g))^T dW + dS K` and the keys' `dS^T R`: one product where the reads are
        // the keys, else each its own, stored to the reads' gradient and the keys'.
        let products: &[(&str, bool, &str, bool, bool, &str)] = &[
            ("%r_ts_addr", true, "%r_dw_addr", false, true, "W"),
            ("%r_s16_addr", false, "%r_k_addr", true, !spec.reads, "S"),
            ("%r_s16_addr", true, rows_addr, !spec.reads, false, "ST"),
        ];
        let mut used_f1_scratch = false;
        let mut store_dk = |body: &mut Vec<Line>, tag: &str| {
            let scratch = if n <= 64 && !spec.reads && off == 64 && dk_pad == 128 {
                // Slice 0 drained into `%r_f1_addr + [0..8192)`, so slice 1 (`off == 64`) drains
                // into disjoint `[8192..16384)` with zero pre-barrier.
                body.emit(Line::scalar(Alu::AddU32, "%r_aptr", [vreg_op("%r_f1_addr"), imm(8192)]));
                Some(("%r_aptr", tag, false))
            } else if n <= 128 {
                let pre = used_f1_scratch || off > 0;
                used_f1_scratch = true;
                Some(("%r_f1_addr", tag, pre))
            } else if off == 0 && n == dk_pad {
                Some(("%r_dw_addr", tag, true))
            } else {
                None
            };
            emit_store_product(body, family, (dtype, spec.io_dtype), n, off, dk, token_stride(hv, dk), ProductOutput::Narrow, scratch);
            if scratch.is_none() && off + n < dk_pad {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
        };
        for &(a, a_mn, b, accumulate, continues, part) in products {
            emit_chunk_product(&mut body, (family, core_matrix), SLICE, dtype, false, n, c, a, 0, c, c * 2, a_mn, b, keys, c, dk_pad * 2, RightOperand::NMajor, accumulate, continues);
            if spec.reads && part != "W" {
                let dst = if part == "S" { "%rd_rdst" } else { "%rd_kdst" };
                body.emit(Line::scalar(Alu::MovU64, "%rd_dst", [vreg_op(dst)]));
                store_dk(&mut body, &format!("DK_V4_{part}_{off}"));
            }
        }
        if !spec.reads {
            store_dk(&mut body, &format!("DK_V4_{off}"));
        }
        off += n;
    }

    // 9. The write gates' and exponents' gradients of the chunk's tokens.
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
    body.emit(Line::guarded("%p_rowok", true, Typed::Bra { target: "L_VOUT_DONE".into() }));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_row"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(u64::from(hv) * 4)]));
    // A key dimension's exponents' gradient stored with its keys' (step 8).
    let outputs: &[(u32, &str)] = if by_head { &[(db_vec, "%rd_dbeta"), (dg_vec, "%rd_dg")] } else { &[(db_vec, "%rd_dbeta")] };
    for &(off, dst) in outputs {
        vec_at(&mut body, off, "%r_tid");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(dst), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::Label("L_VOUT_DONE".into()));
    emit_pdl_exit(&mut body, req.uses_pdl);

    let mut reg_decls = chunk_base_registers(
        &["%p_ddone"],
        &[
            "%r_cidx", "%r_vec_addr", "%r_k_addr", "%r_kg_addr", "%r_v_addr", "%r_dw_addr",
            "%r_du_addr", "%r_t_addr", "%r_ts_addr", "%r_d16_addr", "%r_s16_addr", "%r_f1_addr",
            "%r_f2_addr", "%r_fbar", "%r_d", "%r_aptr", "%r_r_addr", "%r_j", "%r_dcb",
        ],
        &[
            "%rd_k", "%rd_v", "%rd_beta", "%rd_g", "%rd_a", "%rd_dw", "%rd_du", "%rd_dk", "%rd_dv",
            "%rd_dbeta", "%rd_dg", "%rd_row", "%rd_src", "%rd_dst", "%rd_gdst", "%rd_r", "%rd_dr",
            "%rd_rdst", "%rd_kdst",
        ],
        &["%f_sum", "%f_qv", "%f_kv", "%f_gj", "%f_s"],
        (family, dtype),
        slice_widths,
    );
    if by_key {
        let acc_regs = if layout.col_off > 0 {
            gram::OffDiagTc { family, ds16_off: 0, scratch_off: 0, scratch_pitch: CHUNK, col_off: 0 }.acc_regs()
        } else {
            0
        };
        reg_decls.extend(gram::registers(acc_regs));
    } else {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]));
    }
    finalize_planned_recurrence_kernel(
        Emitter::ChunkBackwardWeighted,
        facts,
        planned,
        1,
        Some("smem_cfwd".into()),
        reg_decls,
        body,
    )
}

#[cfg(test)]
mod tests {
    use rime_facts::TargetSm;

    use super::*;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, bind_head_tma_params, f16_to_f32, f32_bytes,
        f32_to_bf16, f32_to_f16, read_bf16s, read_f32s, run_ptx_grid, run_ptx_grid_3d,
    };
    use crate::codegen::recurrence::chunk_bwd::{
        emit_recurrence_chunk_bwd_dq_dh_ptx, emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts,
        emit_recurrence_chunk_bwd_wy_key_ptx, plan_recurrence_chunk_bwd_dq_dh_with_facts,
        plan_recurrence_chunk_bwd_wy_key_with_facts,
    };
    use crate::codegen::reduction::ReductionIoDType;

    /// The tests' batch, value heads and key heads: two batch rows of two value heads, one key head serving both (a
    /// group of two); `ROWS` the batch's rows of value heads.
    const BATCH: usize = 2;
    const HEADS: usize = 2;
    const KEY_HEADS: usize = 1;
    const ROWS: usize = BATCH * HEADS;

    /// `x`, its rows' `[t, width]` each (row `b heads + h`), laid `[B, t, heads, width]` as the launches read it.
    fn tokens(x: &[f32], heads: usize, t: usize, width: usize) -> Vec<f32> {
        let mut laid = vec![0.0; x.len()];
        for (row, held) in x.chunks(t * width).enumerate() {
            let (b, h) = (row / heads, row % heads);
            for (i, token) in held.chunks(width).enumerate() {
                laid[((b * t + i) * heads + h) * width..][..width].copy_from_slice(token);
            }
        }
        laid
    }

    /// `tokens`' inverse: a `[B, t, heads, width]` result's rows, `[t, width]` each.
    fn head_rows(x: &[f32], heads: usize, t: usize, width: usize) -> Vec<f32> {
        let mut rows = vec![0.0; x.len()];
        for (at, token) in x.chunks(width).enumerate() {
            let (b, i, h) = (at / (t * heads), at / heads % t, at % heads);
            rows[((b * heads + h) * t + i) * width..][..width].copy_from_slice(token);
        }
        rows
    }

    /// Each value row's keys (`[ROWS, t, dk]`) from the key heads' (`[BATCH KEY_HEADS, t, dk]`): row `b HEADS + h`
    /// reads its batch row's key head `h / (HEADS / KEY_HEADS)`.
    fn value_rows(keys: &[f32], t: usize, dk: usize) -> Vec<f32> {
        (0..ROWS)
            .flat_map(|row| {
                let key = row / HEADS * KEY_HEADS + row % HEADS / (HEADS / KEY_HEADS);
                keys[key * t * dk..][..t * dk].to_vec()
            })
            .collect()
    }

    /// Unit keys (or queries) of the key heads, `[BATCH KEY_HEADS, t, dk]`, each token's in bf16.
    fn unit_keys(draw: &mut dyn FnMut() -> f64, t: usize, dk: usize) -> Vec<f32> {
        let mut keys: Vec<f32> = (0..BATCH * KEY_HEADS * t * dk).map(|_| (draw() - 0.5) as f32).collect();
        for row in keys.chunks_mut(dk) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x = bf16(f64::from(*x / norm)) as f32);
        }
        keys
    }

    fn run_chunk_test_kernel(
        kern: &GeneratedKernel,
        grid: [u32; 3],
        batch: u32,
        seq: usize,
        names: &[&str],
        bufs: Vec<Vec<u8>>,
    ) -> Vec<Vec<u8>> {
        let mut raw: Vec<(&str, ParamVal)> =
            names.iter().enumerate().map(|(i, &n)| (n, ParamVal::Buf(i))).collect();
        raw.extend([("p_batch", ParamVal::U32(batch)), ("p_seq", ParamVal::U32(seq as u32))]);
        let bound = bind_head_tma_params(kern, &raw);
        run_ptx_grid_3d(&kern.ptx_text, grid, kern.threads_per_block, kern.smem_bytes, &bound, bufs).buffers
    }

    fn wu_spec(sm: TargetSm, decay: DecayKind, seq_len: u32, key_dim: u32, value_dim: u32) -> ChunkRecurrenceBwdSpec {
        let req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::ChunkIntra,
            dtype: MmaDType::Bf16,
            decay,
            delta_rule: true,
            batch: BATCH as u32,
            seq_len,
            num_heads: HEADS as u32,
            key_dim,
            value_dim,
            conv_width: 0,
            has_skip: false,
            has_state_in: false,
            has_state_out: false,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: false,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        ChunkRecurrenceBwdSpec {
            requested_key_heads: KEY_HEADS as u32,
            ..ChunkRecurrenceBwdSpec::plain(sm, ReductionIoDType::Bf16, req)
        }
    }

    /// `x` rounded to bf16 (to nearest, ties to even, as the tensor cores' operands are), through fp32.
    fn bf16(x: f64) -> f64 {
        let bits = (x as f32).to_bits();
        f64::from(f32::from_bits(bits.wrapping_add(((bits >> 16) & 1) + 0x7FFF) & 0xFFFF_0000))
    }

    /// A row's chunks of its tokens in turn, `(first token, tokens)`: `CHUNK` each, the last a tail.
    fn dense_spans(t: usize) -> Vec<(usize, usize)> {
        let c = CHUNK as usize;
        (0..t).step_by(c).map(|start| (start, c.min(t - start))).collect()
    }

    /// The documents the tests pack into a row of 100 tokens in turn: starting at tokens 10 and 23 (within the first
    /// chunk, whose middle document neither reads its entering state nor writes its leaving one) and 77 (within the
    /// second, which enters the first's last document's state), the row's first token continuing the entering
    /// state.
    const DOCUMENTS: [usize; 3] = [10, 23, 77];

    /// One head forgets eleven bits per token. A ratio across a reset would overflow,
    /// although every relative decay its document actually reads is at most one.
    fn packed_decay(g: &mut [f32], tokens: usize, width: usize) {
        let mut exponent = 0.0;
        for i in 0..tokens {
            if i.is_multiple_of(CHUNK as usize) || DOCUMENTS.contains(&i) {
                exponent = 0.0;
            }
            exponent -= 11.0;
            g[i * width..(i + 1) * width].fill(exponent);
        }
    }

    /// A row's chunk table of its `t` tokens in turn whose documents start at `starts` (`heads::TABLE_WORDS`): each
    /// chunk's first token, tokens and the mask of the documents starting at its rows, its two words; and each
    /// chunk's mask.
    fn documents_table(t: usize, starts: &[usize]) -> (Vec<i32>, Vec<u64>) {
        let c = CHUNK as usize;
        let masks: Vec<u64> = (0..t.div_ceil(c))
            .map(|chunk| starts.iter().filter(|&&s| s / c == chunk).fold(0, |mask, &s| mask | 1 << (s % c)))
            .collect();
        let words = masks
            .iter()
            .enumerate()
            .flat_map(|(chunk, &mask)| {
                [(chunk * c) as i32, c.min(t - chunk * c) as i32, mask as u32 as i32, (mask >> 32) as u32 as i32]
            })
            .collect();
        (words, masks)
    }

    /// A layout's table bytes over the batch's rows, and each of its chunks' masks (none starting a document
    /// without one): packed, its chunks then an entry past the row's last of no tokens (`[T, 0, 0, 0]`), so a
    /// walk's ring refills a stage.
    fn layout_table(t: usize, packed: bool) -> (Vec<u8>, Vec<u64>) {
        if !packed {
            return (Vec::new(), vec![0; t.div_ceil(CHUNK as usize)]);
        }
        let (mut words, mut masks) = documents_table(t, &DOCUMENTS);
        words.extend([t as i32, 0, 0, 0]);
        masks.push(0);
        let bytes = (0..BATCH).flat_map(|_| words.iter().flat_map(|x| x.to_le_bytes())).collect();
        (bytes, masks)
    }

    /// Each row's document within a chunk whose documents start at `mask`'s rows: the starts past its first row up to
    /// it, so two rows lie in one document where theirs are equal, the first document zero.
    fn row_documents(mask: u64) -> Vec<u32> {
        (0..CHUNK).map(|r| (mask & !1 & (u64::MAX >> (63 - r))).count_ones()).collect()
    }

    /// Each chunk's `W` and `U` in float64 from the operands as the launch reads them (`bf16` keys and values), the
    /// inverse and the scaled keys and values rounded to bf16 where the launch's tensor cores read them, over each
    /// row's chunks `spans` (`dense_spans`, or a packed row's), each holding the documents its mask starts
    /// (`row_documents`): a pair of two documents' none of the Gram, `W`'s keys past the first document zero.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        k: &[f32], r: &[f32], v: &[f32], beta: &[f32], g: &[f32], decay: DecayKind, heads: usize, t: usize, dk: usize,
        dv: usize, spans: &[(usize, usize)], masks: &[u64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let c = CHUNK as usize;
        let (mut w, mut u, mut inverse) = (vec![0.0; heads * t * dk], vec![0.0; heads * t * dv], vec![0.0; heads * t * c]);
        for h in 0..heads {
            for (&(start, n), &mask) in spans.iter().zip(masks) {
                let document = row_documents(mask);
                let row = |i: usize| h * t + start + i;
                let exponent = |i: usize, d: usize| match decay {
                    DecayKind::None => 0.0,
                    DecayKind::PerHead => f64::from(g[row(i)]),
                    DecayKind::PerKeyDim => f64::from(g[row(i) * dk + d]),
                };
                let mut a = vec![vec![0.0f64; n]; n];
                for i in 0..n {
                    for j in (0..i).filter(|&j| document[j] == document[i]) {
                        let sum: f64 = (0..dk)
                            .map(|d| {
                                f64::from(r[row(i) * dk + d]) * f64::from(k[row(j) * dk + d])
                                    * (exponent(i, d) - exponent(j, d)).exp2()
                            })
                            .sum();
                        a[i][j] = f64::from(beta[row(i)]) * sum;
                    }
                }
                let mut inv = vec![vec![0.0f64; n]; n];
                for i in 0..n {
                    inv[i][i] = 1.0;
                    for j in 0..i {
                        inv[i][j] = -(a[i][j] + (j + 1..i).map(|m| a[i][m] * inv[m][j]).sum::<f64>());
                    }
                }
                for i in 0..n {
                    for j in 0..=i {
                        inverse[row(i) * c + j] = bf16(inv[i][j]);
                    }
                    for d in 0..dk {
                        w[row(i) * dk + d] = (0..=i)
                            .filter(|&j| document[j] == 0)
                            .map(|j| {
                                bf16(inv[i][j])
                                    * bf16(f64::from(beta[row(j)]) * f64::from(r[row(j) * dk + d]) * exponent(j, d).exp2())
                            })
                            .sum();
                    }
                    for e in 0..dv {
                        u[row(i) * dv + e] = (0..=i)
                            .map(|j| bf16(inv[i][j]) * bf16(f64::from(beta[row(j)]) * f64::from(v[row(j) * dv + e])))
                            .sum();
                    }
                }
            }
        }
        (w, u, inverse)
    }

    #[test]
    fn every_chunk_stage_plans_the_tiling_and_state_it_lays_and_refuses_the_rest() {
        // Values of 128 on B300: a block of 64 asked of a stage whose CTAs hold the values whole is refused and the
        // values whole planned; the blocking stages lay the block asked for and refuse one not dividing the values;
        // only the states' launch takes a state in or out, and only the WY launch and its backward reads of their
        // own; no stage plans an empty batch or an `accurate` launch.
        type Planned = Result<PlannedRecurrenceKernel, RecurrencePlanError>;
        type Plan = fn(ChunkRecurrenceBwdSpec, NvidiaTargetFacts) -> Planned;
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let stages: [(RecurrenceKernelKind, Plan, bool); 4] = [
            (RecurrenceKernelKind::ChunkIntra, plan_recurrence_chunk_fwd_wu_with_facts, false),
            (RecurrenceKernelKind::ChunkState, plan_recurrence_chunk_fwd_h_with_facts, true),
            (RecurrenceKernelKind::ChunkOutput, plan_recurrence_chunk_fwd_o_with_facts, true),
            (RecurrenceKernelKind::ChunkIntra, plan_recurrence_chunk_wu_bwd_with_facts, false),
        ];
        for (kind, plan, blocks) in stages {
            let block = |edit: fn(&mut RecurrencePlanRequest)| {
                let mut spec = wu_spec(TargetSm::Sm103a, DecayKind::PerHead, 256, 64, 128);
                spec.req.kind = kind;
                edit(&mut spec.req);
                plan(spec, facts).map(|planned| planned.launch_plan.unwrap().value_block)
            };
            let refused = Err(RecurrencePlanError::TileUnsupportedOnFamily);
            assert_eq!(block(|req| req.requested_value_block = 64), if blocks { Ok(64) } else { refused }, "{kind:?}");
            assert_eq!(block(|req| req.requested_value_block = 128), Ok(128), "{kind:?}");
            assert_eq!(block(|req| req.requested_value_block = 48), refused, "{kind:?}");
            let stated = if kind == RecurrenceKernelKind::ChunkState { block(|_| {}) } else { refused };
            assert_eq!(block(|req| req.has_state_in = true), stated, "{kind:?}");
            assert_eq!(block(|req| req.has_state_out = true), stated, "{kind:?}");
            assert_eq!(block(|req| req.batch = 0), Err(RecurrencePlanError::InvalidDimensions), "{kind:?}");
            assert_eq!(block(|req| req.accurate = true), refused, "{kind:?}");
            // Accurate mode on F32 (`MmaDType::Tf32`, IEEE FP32 contractions + accurate `exp2`):
            // admitted for `ChunkState`/`ChunkOutput` under `PerHead`/`None`, refused for WY and `PerKeyDim`.
            let f32_acc = |decay: DecayKind| {
                let mut spec = wu_spec(TargetSm::Sm103a, decay, 256, 64, 128);
                spec.io_dtype = ReductionIoDType::F32;
                spec.req.kind = kind;
                spec.req.dtype = MmaDType::Tf32;
                spec.req.delta_rule = matches!(kind, RecurrenceKernelKind::ChunkIntra);
                spec.req.accurate = true;
                plan(spec, facts)
            };
            let acc_ok = matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkOutput);
            assert_eq!(f32_acc(DecayKind::PerHead).is_ok(), acc_ok, "{kind:?} f32 accurate per_head");
            assert_eq!(f32_acc(DecayKind::None).is_ok(), acc_ok, "{kind:?} f32 accurate none");
            assert!(f32_acc(DecayKind::PerKeyDim).is_err(), "{kind:?} f32 accurate per_key_dim");
            let mut read = wu_spec(TargetSm::Sm103a, DecayKind::PerHead, 256, 64, 128);
            read.req.kind = kind;
            read.reads = true;
            let wy = matches!(kind, RecurrenceKernelKind::ChunkIntra);
            assert_eq!(plan(read, facts).is_ok(), wy, "{kind:?} reads");
        }
    }

    /// A chunk's WY launch on every family's tensor cores against float64: two heads over 100 tokens, a whole chunk
    /// and a tail of 36, unit keys of 32 (padded to 64 for the tensor cores), write gates in (0, 1) and each
    /// chunk's cumulative decays a head's, a key dimension's or none; values of 48, a slice narrower than 64; the
    /// correction reading the keys or reads of its own (unit, of the keys' heads); its tokens in turn, then packed
    /// documents starting within its chunks (`DOCUMENTS`), each chunk's Gram one document's blocks and `W` its first
    /// document's.
    #[test]
    fn a_chunks_wy_form_matches_float64_on_every_family() {
        let (heads, t, dk, dv) = (ROWS, 100usize, 32usize, 48usize);
        let mut state = 0x9e37_79b9u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let keys = unit_keys(&mut draw, t, dk);
        let k = value_rows(&keys, t, dk);
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        let read_heads = unit_keys(&mut draw, t, dk);
        let r = value_rows(&read_heads, t, dk);
        let decays = [(DecayKind::None, 0), (DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)];
        for ((decay, per_token), reads) in decays.into_iter().flat_map(|decay| [(decay, false), (decay, true)]) {
            // Each chunk's cumulative base-2 log decays, from its first token.
            let mut g = vec![0.0f32; heads * t * per_token];
            for h in 0..heads {
                for d in 0..per_token {
                    let mut sum = 0.0f32;
                    for i in 0..t {
                        if i % CHUNK as usize == 0 {
                            sum = 0.0;
                        }
                        sum -= (0.02 + 0.1 * draw()) as f32;
                        g[(h * t + i) * per_token + d] = sum;
                    }
                }
            }
            let rows = if reads { &r } else { &k };
            for (packed, sm) in [false, true].into_iter().flat_map(|packed| {
                [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a].map(|sm| (packed, sm))
            }) {
                let (table, masks) = layout_table(t, packed);
                let chunks = masks.len();
                let (want_w, want_u, want_a) =
                    reference(&k, rows, &v, &beta, &g, decay, heads, t, dk, dv, &dense_spans(t), &masks);
                let mut spec = wu_spec(sm, decay, t as u32, dk as u32, dv as u32);
                spec.reads = reads;
                if packed {
                    spec.requested_chunks = chunks as u32;
                }
                let kernel = emit_recurrence_chunk_fwd_wu_ptx(spec).unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_v", ParamVal::Buf(1)), ("p_beta", ParamVal::Buf(2))];
                let mut buffers = vec![
                    bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)),
                    bf16_bytes(&tokens(&v, HEADS, t, dv)),
                    f32_bytes(&tokens(&beta, HEADS, t, 1)),
                ];
                if per_token > 0 {
                    params.push(("p_g", ParamVal::Buf(buffers.len())));
                    buffers.push(f32_bytes(&tokens(&g, HEADS, t, per_token)));
                }
                if reads {
                    params.push(("p_r", ParamVal::Buf(buffers.len())));
                    buffers.push(bf16_bytes(&tokens(&read_heads, KEY_HEADS, t, dk)));
                }
                if packed {
                    params.push(("p_chunks", ParamVal::Buf(buffers.len())));
                    buffers.push(table.clone());
                }
                let at = buffers.len();
                params.extend([
                    ("p_w", ParamVal::Buf(at)),
                    ("p_u", ParamVal::Buf(at + 1)),
                    ("p_a", ParamVal::Buf(at + 2)),
                    ("p_batch", ParamVal::U32(BATCH as u32)),
                    ("p_seq", ParamVal::U32(t as u32)),
                ]);
                buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * CHUNK as usize * 2]]);
                let ran = run_ptx_grid(
                    &kernel.ptx_text,
                    [chunks as u32, heads as u32],
                    kernel.threads_per_block,
                    kernel.smem_bytes,
                    &bind_head_tma_params(&kernel, &params),
                    buffers,
                );
                let c = CHUNK as usize;
                for (name, got, want) in [
                    ("W", head_rows(&read_bf16s(&ran.buffers[at]), HEADS, t, dk), &want_w),
                    ("U", head_rows(&read_bf16s(&ran.buffers[at + 1]), HEADS, t, dv), &want_u),
                    ("T", head_rows(&read_bf16s(&ran.buffers[at + 2]), HEADS, t, c), &want_a),
                ] {
                    for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                            "{sm:?} {decay:?} reads {reads} packed {packed} {name}[{index}] = {got}, float64 {want}"
                        );
                    }
                }
            }
        }
    }

    fn h_spec(sm: TargetSm, decay: DecayKind, seq_len: u32, key_dim: u32, value_dim: u32) -> ChunkRecurrenceBwdSpec {
        let mut spec = wu_spec(sm, decay, seq_len, key_dim, value_dim);
        spec.req.kind = RecurrenceKernelKind::ChunkState;
        spec.req.has_state_in = true;
        spec.req.has_state_out = true;
        spec
    }

    /// The linear rule's states launch holds no copy of its state in the tokens' dtype (`W H`'s operand, the delta
    /// rule's alone): an sm86's 99 KiB hold a gated, head-decayed call's whole block of 128 values over keys of 128 in
    /// one stage, its header, state, exponents, gates, keys and values (1 + 64 + 1 + 1 + 16 + 16 KiB), which that copy
    /// (32 KiB more) would cut to 64 values.
    #[test]
    fn a_linear_rules_states_take_a_whole_value_block_without_the_delta_rules_state_copy() {
        let mut linear = h_spec(TargetSm::Sm86, DecayKind::PerHead, 256, 128, 128);
        linear.req.delta_rule = false;
        linear.gated = true;
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        // With register carry, automatic selection fits 2 stages and 2 CTAs/SM at `bv=32`.
        linear.req.batch = facts.multiprocessors;
        let (auto_planned, auto_layout, _) = plan_chunk_fwd_h_internal(linear, facts).unwrap();
        let auto_plan = auto_planned.launch_plan.unwrap();
        assert_eq!((auto_plan.value_block, auto_plan.stages, auto_layout.total_bytes), (32, 2, 45 * 1024));
        // Requesting the whole 128-value block still fits in 99 KiB without the delta rule's `h16` copy
        // (whereas delta rule at `bv=128` exceeds 99 KiB).
        linear.req.requested_value_block = 128;
        let (planned, layout, _) = plan_chunk_fwd_h_internal(linear, facts).unwrap();
        let plan = planned.launch_plan.unwrap();
        assert_eq!((plan.value_block, plan.stages, layout.total_bytes), (128, 1, 99 * 1024));
        let mut delta = linear;
        delta.req.delta_rule = true;
        delta.gated = false;
        assert!(matches!(plan_chunk_fwd_h_internal(delta, facts), Err(RecurrencePlanError::SmemBudgetExceeded)));
    }

    /// The linear rule's gate scales the keys it writes before they round (`ChunkRecurrenceBwdSpec::gated`), never
    /// its values: two writes to one key and value, `(k, v, beta)` of `(0.75, 256, 0.1)` and `(-0.5, 77, 0.5)`,
    /// cancel as `round(k beta) v` (19.25 - 19.25), where `k round(v beta)` leaves -0.03125.
    #[test]
    fn a_linear_rules_gate_rounds_with_the_keys_it_scales() {
        let (t, dk, dv) = (2usize, 16usize, 16usize);
        let mut spec = h_spec(TargetSm::Sm103a, DecayKind::None, t as u32, dk as u32, dv as u32);
        spec.req.delta_rule = false;
        spec.gated = true;
        let kernel = emit_recurrence_chunk_fwd_h_ptx(spec).unwrap();
        let mut keys = vec![0.0f32; BATCH * KEY_HEADS * t * dk];
        for row in keys.chunks_mut(t * dk) {
            (row[0], row[dk]) = (0.75, -0.5);
        }
        let mut values = vec![0.0f32; ROWS * t * dv];
        for row in values.chunks_mut(t * dv) {
            (row[0], row[dv]) = (256.0, 77.0);
        }
        let beta: Vec<f32> = (0..ROWS).flat_map(|_| [0.1, 0.5]).collect();
        let params = [
            ("p_k", ParamVal::Buf(0)),
            ("p_u", ParamVal::Buf(1)),
            ("p_beta", ParamVal::Buf(2)),
            ("p_h0", ParamVal::Buf(3)),
            ("p_h_chunks", ParamVal::Buf(4)),
            ("p_h_final", ParamVal::Buf(5)),
            ("p_batch", ParamVal::U32(BATCH as u32)),
            ("p_seq", ParamVal::U32(t as u32)),
        ];
        let buffers = vec![
            bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)),
            bf16_bytes(&tokens(&values, HEADS, t, dv)),
            f32_bytes(&tokens(&beta, HEADS, t, 1)),
            f32_bytes(&vec![0.0; ROWS * dk * dv]),
            vec![0u8; ROWS * dk * dv * 4],
            vec![0u8; ROWS * dk * dv * 4],
        ];
        let (_, grid) = state_blocks_and_grid(&kernel, ROWS as u32);
        let ran = run_ptx_grid(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes,
                               &bind_head_tma_params(&kernel, &params), buffers);
        assert!(read_f32s(&ran.buffers[5]).iter().all(|&state| state == 0.0), "{:?}", &read_f32s(&ran.buffers[5])[..4]);
    }

    fn state_blocks_and_grid(kernel: &GeneratedKernel, rows: u32) -> (u32, [u32; 2]) {
        match (kernel.formal_abi.grid_rules[0], kernel.formal_abi.grid_rules[1]) {
            (GridDimRule::Fixed(blocks), _) => (blocks, [blocks, rows]),
            (_, GridDimRule::Fixed(blocks)) => (blocks, [rows, blocks]),
            other => panic!("expected state grid rules with fixed value blocks, got {other:?}"),
        }
    }

    #[test]
    fn the_state_grid_overlaps_heads_or_prefetches_the_next_chunk() {
        let mut spec = h_spec(TargetSm::Sm90a, DecayKind::PerHead, 256, 128, 128);
        spec.req.num_heads = 32;
        spec.requested_key_heads = 16;
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let run = |batch, multiprocessors| {
            let mut request = spec;
            request.req.batch = batch;
            let device = NvidiaTargetFacts { multiprocessors, ..facts };
            let emitted = emit_recurrence_chunk_fwd_h_ptx_with_facts(request, device).unwrap();
            let (blocks, _) = state_blocks_and_grid(&emitted, batch * spec.req.num_heads);
            (blocks, facts.max_smem_bytes / emitted.smem_bytes)
        };
        // Thirty-two walks fill four stripes on Hopper. With register carry,
        // `bv=64` also keeps two warpgroups per SM and halves waves on busier grids.
        assert_eq!(run(1, facts.multiprocessors), (4, 2));
        assert_eq!(run(16, facts.multiprocessors), (2, 2));
        assert_eq!(run(1, 32), (2, 2));
        let mut reverse = spec;
        reverse.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        reverse.req.has_state_in = false;
        reverse.req.batch = 1;
        let stripes = |request| {
            let emitted = emit_recurrence_chunk_bwd_dq_dh_ptx(request).unwrap();
            let (blocks, _) = state_blocks_and_grid(&emitted, request.req.batch * request.req.num_heads);
            blocks
        };
        assert_eq!(stripes(reverse), 4);
        reverse.req.batch = 16;
        assert_eq!(stripes(reverse), 1);
        reverse.req.requested_value_block = 64;
        assert_eq!(stripes(reverse), 2);
        // The widest feasible divisor need not be a power of two.
        reverse.req.requested_value_block = 0;
        reverse.req.batch = 8;
        reverse.req.key_dim = 64;
        reverse.req.value_dim = 160;
        assert_eq!(stripes(reverse), 2);
        // On a tcgen05 part the walk holds its state in registers, on warp tensor cores (`chunk_facts`), and the
        // output its products alike: neither takes tensor memory.
        let mut narrow = spec;
        narrow.target_sm = TargetSm::Sm103a;
        narrow.req.requested_value_block = 32;
        let state = emit_recurrence_chunk_fwd_h_ptx(narrow).unwrap();
        assert_eq!(state.tmem_columns, 0);
        narrow.req.kind = RecurrenceKernelKind::ChunkOutput;
        narrow.req.has_state_in = false;
        narrow.req.has_state_out = false;
        narrow.req.decay = DecayKind::PerKeyDim;
        let output = emit_recurrence_chunk_fwd_o_ptx(narrow).unwrap();
        assert_eq!(output.tmem_columns, 0);
        // A single entry in a packed table fixes the number of steps even though the token
        // count is a launch parameter. Only the current chunk will occupy the ring.
        spec.req.seq_len = 40;
        spec.requested_chunks = 1;
        spec.req.requested_value_block = 64;
        let emitted = emit_recurrence_chunk_fwd_h_ptx_with_facts(spec, facts).unwrap();
        let current = derive_chunk_fwd_h_layout(spec.req.decay, true, false, 128, 64, 1).unwrap();
        assert_eq!(emitted.smem_bytes, current.total_bytes - (current.h16_off - current.h32_off));

        spec.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        spec.req.has_state_in = false;
        let reverse = emit_recurrence_chunk_bwd_dq_dh_ptx(spec).unwrap();
        let current = crate::codegen::recurrence::derive_chunk_bwd_smem_layout(
            false, spec.req.decay, true, CHUNK, spec.req.key_dim, spec.req.requested_value_block,
        ).unwrap();
        // On Blackwell (`Sm103a`, 148 SMs), register carry + wave-gated header-packed per-head `g`
        // + residency-safe `split_tiles` auto-select `bv=32` (256 CTAs, 2 CTAs/SM) on `B=2, Hv=32`
        // for both `cfwd_h` (84,992 B) and `cbwd_dqdh` (115,712 B == 2-CTA cap), while `B=1`
        // (already 1 wave) retains `split_tiles` with standard `g` placement (125,952 B, 1 wave).
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut b300_h = h_spec(TargetSm::Sm103a, DecayKind::PerHead, 32768, 128, 128);
        b300_h.req.batch = 2;
        b300_h.req.num_heads = 32;
        b300_h.requested_key_heads = 16;
        let b300_h_k = emit_recurrence_chunk_fwd_h_ptx_with_facts(b300_h, sm103).unwrap();
        let (h_stripes, _) = state_blocks_and_grid(&b300_h_k, 64);
        assert_eq!((h_stripes, b300_h_k.smem_bytes), (4, 89_088));
        assert!(
            sm103.smem_per_sm / (b300_h_k.smem_bytes + sm103.reserved_smem_per_cta) >= 2,
            "B=2 cfwd_h with dedicated vn_off scratch must still fit 2 CTAs/SM on B300"
        );

        let mut b300_bwd = b300_h;
        b300_bwd.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        b300_bwd.req.has_state_in = false;
        let b300_bwd_k = emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(b300_bwd, sm103).unwrap();
        let (bwd_stripes, _) = state_blocks_and_grid(&b300_bwd_k, 64);
        assert_eq!((bwd_stripes, b300_bwd_k.smem_bytes), (4, 115_712));
        assert!(
            sm103.smem_per_sm / (b300_bwd_k.smem_bytes + sm103.reserved_smem_per_cta) >= 2,
            "B=2 cbwd_dqdh must fit 2 CTAs/SM on B300"
        );
        let mut b300_b1 = b300_bwd;
        b300_b1.req.batch = 1;
        let b300_b1_k = emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(b300_b1, sm103).unwrap();
        assert_eq!(b300_b1_k.smem_bytes, 180_224);

        // TF32 (`Sm89` native F32 and mixed-IO `whole` F16 accurate) drops the unused 1024 B
        // mbarrier header and lays `Q` right after 256 B `PerHead` `g`, preserving 2 CTAs/SM on
        // tight `Sm89` shapes and zero idle SMEM bytes under `live-buffers`.
        let sm89 = NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap();
        let mut sm89_f32 = h_spec(TargetSm::Sm89, DecayKind::PerHead, 64, 64, 32);
        sm89_f32.io_dtype = ReductionIoDType::F32;
        sm89_f32.req.dtype = MmaDType::Tf32;
        sm89_f32.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        sm89_f32.req.delta_rule = false;
        sm89_f32.req.has_state_in = false;
        sm89_f32.req.requested_value_block = 32;
        sm89_f32.requested_chunks = 1;
        let sm89_f32_k = emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(sm89_f32, sm89).unwrap();
        assert!(
            sm89.smem_per_sm / (sm89_f32_k.smem_bytes + sm89.reserved_smem_per_cta) >= 2,
            "compact TF32 PerHead cbwd_dqdh must fit 2 CTAs/SM on Sm89 (got {} B)",
            sm89_f32_k.smem_bytes
        );
        for sm in [TargetSm::Sm89, TargetSm::Sm90a] {
            let f = NvidiaTargetFacts::for_sm(sm).unwrap();
            let mut whole_f16 = h_spec(sm, DecayKind::PerHead, 128, 64, 64);
            whole_f16.io_dtype = ReductionIoDType::F16;
            whole_f16.req.dtype = MmaDType::Tf32;
            whole_f16.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
            whole_f16.req.delta_rule = false;
            whole_f16.req.has_state_in = false;
            whole_f16.req.has_state_out = false;
            whole_f16.req.accurate = true;
            let k = emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(whole_f16, f).unwrap();
            assert!(k.smem_bytes <= f.max_smem_bytes);
        }

        // The reverse walk keeps the fp32 state in the registers of its products (leaving
        // `g_in_header` compaction off when it does not improve CTA/SM residency).
        assert_eq!(reverse.smem_bytes, current.total_bytes - (current.dh_16_off - current.dh_f32_off));
    }

    /// The delta rule's state launch on every family against float64 over the WY launch's own `W` and `U`: two heads
    /// over 100 tokens (a chunk and a tail of 36), an entering state, keys of 32 and values of 48, each chunk's
    /// cumulative decays a head's, a key dimension's or none. Its entering states, `V_new` and final state each
    /// within the bf16 rounding the launch's tensor cores read (`H_c`, `V_new`, the decayed keys). Then the linear
    /// rule's (`delta_rule` false) over the values as they come, `H_{c+1} = 2^g_last H_c + K_dec^T V`: its entering
    /// states and final state, its launch reading no `W` and writing no `V_new`. Each over its tokens in turn, then
    /// packed documents starting within its chunks (`DOCUMENTS`): a chunk's leaving state its last document's.
    #[test]
    fn the_delta_rules_chunked_states_match_float64_on_every_family() {
        let (heads, t, dk, dv) = (ROWS, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let nc = t.div_ceil(c);
        let mut state = 0x2545_f491u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let keys = unit_keys(&mut draw, t, dk);
        let k = value_rows(&keys, t, dk);
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        let h0: Vec<f32> = (0..heads * dk * dv).map(|_| (draw() - 0.5) as f32).collect();
        for (decay, per_token) in [(DecayKind::None, 0), (DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)] {
            let mut g = vec![0.0f32; heads * t * per_token];
            for h in 0..heads {
                for d in 0..per_token {
                    let mut sum = 0.0f32;
                    for i in 0..t {
                        if i % c == 0 {
                            sum = 0.0;
                        }
                        sum -= (0.02 + 0.1 * draw()) as f32;
                        g[(h * t + i) * per_token + d] = sum;
                    }
                }
            }
            // Its tokens in turn, then packed documents starting within its chunks (`DOCUMENTS`).
            for packed in [false, true] {
                let (table, masks) = layout_table(t, packed);
                let chunks = masks.len();
                // A launch's spec over the layout's table, and its parameters and buffers with it.
                let tabled = |mut spec: ChunkRecurrenceBwdSpec| {
                    if packed {
                        spec.requested_chunks = chunks as u32;
                    }
                    spec
                };
                let with_table = |params: &mut Vec<(&'static str, ParamVal)>, buffers: &mut Vec<Vec<u8>>| {
                    if packed {
                        params.push(("p_chunks", ParamVal::Buf(buffers.len())));
                        buffers.push(table.clone());
                    }
                };
                // `W` and `U` from the WY launch, as the state launch reads them.
                let wu_of = tabled(wu_spec(TargetSm::Sm80, decay, t as u32, dk as u32, dv as u32));
                let wu = emit_recurrence_chunk_fwd_wu_ptx(wu_of).unwrap();
                let laid_g = if per_token > 0 { f32_bytes(&tokens(&g, HEADS, t, per_token)) } else { Vec::new() };
                let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_v", ParamVal::Buf(1)), ("p_beta", ParamVal::Buf(2))];
                let mut buffers = vec![
                    bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)),
                    bf16_bytes(&tokens(&v, HEADS, t, dv)),
                    f32_bytes(&tokens(&beta, HEADS, t, 1)),
                ];
                if per_token > 0 {
                    params.push(("p_g", ParamVal::Buf(3)));
                    buffers.push(laid_g.clone());
                }
                with_table(&mut params, &mut buffers);
                let at = buffers.len();
                params.extend([
                    ("p_w", ParamVal::Buf(at)),
                    ("p_u", ParamVal::Buf(at + 1)),
                    ("p_a", ParamVal::Buf(at + 2)),
                    ("p_batch", ParamVal::U32(BATCH as u32)),
                    ("p_seq", ParamVal::U32(t as u32)),
                ]);
                buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
                let ran = run_ptx_grid(&wu.ptx_text, [chunks as u32, heads as u32], wu.threads_per_block, wu.smem_bytes, &bind_head_tma_params(&wu, &params), buffers);
                let (w_laid, u_laid) = (ran.buffers[at].clone(), ran.buffers[at + 1].clone());
                let (w, u) = (head_rows(&read_bf16s(&w_laid), HEADS, t, dk), head_rows(&read_bf16s(&u_laid), HEADS, t, dv));

                // Float64 over the same `W` and `U`, each chunk's leaving state its last document's: the state it
                // entered (zero where it starts a document) decayed through it where it is one document throughout,
                // and its last document's rows' writes.
                let exponent = |h: usize, i: usize, d: usize| match decay {
                    DecayKind::None => 0.0,
                    DecayKind::PerHead => f64::from(g[h * t + i]),
                    DecayKind::PerKeyDim => f64::from(g[(h * t + i) * dk + d]),
                };
                // The entering state reaching a chunk's end, and whether its row `i` (of `n`) writes the leaving one.
                let carried = |chunk: usize| if masks[chunk] & !1 == 0 { 1.0 } else { 0.0 };
                let writes = |chunk: usize, i: usize, n: usize| {
                    let document = row_documents(masks[chunk]);
                    document[i] == document[n - 1]
                };
                let (mut want_hc, mut want_vn, mut want_hf) = (vec![0.0f64; heads * chunks * dk * dv], vec![0.0f64; heads * t * dv], vec![0.0f64; heads * dk * dv]);
                for h in 0..heads {
                    let mut hs: Vec<f64> = h0[h * dk * dv..(h + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
                    for chunk in 0..nc {
                        let start = chunk * c;
                        let n = c.min(t - start);
                        if masks[chunk] & 1 == 1 {
                            hs.iter_mut().for_each(|x| *x = 0.0);
                        }
                        want_hc[(h * chunks + chunk) * dk * dv..][..dk * dv].copy_from_slice(&hs);
                        // `V_new` before it rounds: the launch returns it rounded, and its write into the state scales
                        // it by a head's decay (none, one) before it rounds, or the keys by a key's.
                        let mut raw = vec![0.0f64; n * dv];
                        for i in 0..n {
                            for e in 0..dv {
                                let wh: f64 = (0..dk).map(|d| f64::from(w[(h * t + start + i) * dk + d]) * bf16(hs[d * dv + e])).sum();
                                raw[i * dv + e] = f64::from(u[(h * t + start + i) * dv + e]) - wh;
                                want_vn[(h * t + start + i) * dv + e] = bf16(raw[i * dv + e]);
                            }
                        }
                        let last = start + n - 1;
                        for d in 0..dk {
                            let fall = exponent(h, last, d);
                            for e in 0..dv {
                                let update: f64 = (0..n)
                                    .filter(|&i| writes(chunk, i, n))
                                    .map(|i| {
                                        let key = f64::from(k[(h * t + start + i) * dk + d]);
                                        let kept = (fall - exponent(h, start + i, d)).exp2();
                                        let value = raw[i * dv + e];
                                        if decay == DecayKind::PerKeyDim { bf16(key * kept) * bf16(value) } else { key * bf16(value * kept) }
                                    })
                                    .sum();
                                hs[d * dv + e] = hs[d * dv + e] * fall.exp2() * carried(chunk) + update;
                            }
                        }
                    }
                    want_hf[h * dk * dv..][..dk * dv].copy_from_slice(&hs);
                }
                // The linear rule's over the values as they come, or written at their gate (`gated`: the decayed keys
                // times it before they round).
                let linear_walk = |gated: bool| {
                    let (mut lin_hc, mut lin_hf) = (vec![0.0f64; heads * chunks * dk * dv], vec![0.0f64; heads * dk * dv]);
                    for h in 0..heads {
                        let mut hs: Vec<f64> = h0[h * dk * dv..(h + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
                        for chunk in 0..nc {
                            let start = chunk * c;
                            let n = c.min(t - start);
                            if masks[chunk] & 1 == 1 {
                                hs.iter_mut().for_each(|x| *x = 0.0);
                            }
                            lin_hc[(h * chunks + chunk) * dk * dv..][..dk * dv].copy_from_slice(&hs);
                            let last = start + n - 1;
                            for d in 0..dk {
                                let fall = exponent(h, last, d);
                                for e in 0..dv {
                                    let update: f64 = (0..n)
                                        .filter(|&i| writes(chunk, i, n))
                                        .map(|i| {
                                            let gate = if gated { f64::from(beta[h * t + start + i]) } else { 1.0 };
                                            let kept = (fall - exponent(h, start + i, d)).exp2() * gate;
                                            bf16(f64::from(k[(h * t + start + i) * dk + d]) * kept)
                                                * f64::from(v[(h * t + start + i) * dv + e])
                                        })
                                        .sum();
                                    hs[d * dv + e] = hs[d * dv + e] * fall.exp2() * carried(chunk) + update;
                                }
                            }
                        }
                        lin_hf[h * dk * dv..][..dk * dv].copy_from_slice(&hs);
                    }
                    (lin_hc, lin_hf)
                };

                for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                    for gated in [false, true] {
                        let (lin_hc, lin_hf) = linear_walk(gated);
                        let mut linear = tabled(h_spec(sm, decay, t as u32, dk as u32, dv as u32));
                        linear.req.delta_rule = false;
                        linear.gated = gated;
                        let kernel =
                            emit_recurrence_chunk_fwd_h_ptx(linear).unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                        let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_u", ParamVal::Buf(1))];
                        let mut buffers =
                            vec![bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)), bf16_bytes(&tokens(&v, HEADS, t, dv))];
                        if gated {
                            params.push(("p_beta", ParamVal::Buf(buffers.len())));
                            buffers.push(f32_bytes(&tokens(&beta, HEADS, t, 1)));
                        }
                        if per_token > 0 {
                            params.push(("p_g", ParamVal::Buf(buffers.len())));
                            buffers.push(laid_g.clone());
                        }
                        params.push(("p_h0", ParamVal::Buf(buffers.len())));
                        buffers.push(f32_bytes(&h0));
                        with_table(&mut params, &mut buffers);
                        let at = buffers.len();
                        params.extend([
                            ("p_h_chunks", ParamVal::Buf(at)),
                            ("p_h_final", ParamVal::Buf(at + 1)),
                            ("p_batch", ParamVal::U32(BATCH as u32)),
                            ("p_seq", ParamVal::U32(t as u32)),
                        ]);
                        buffers.extend([vec![0u8; heads * chunks * dk * dv * 4], vec![0u8; heads * dk * dv * 4]]);
                        let (_, grid) = state_blocks_and_grid(&kernel, heads as u32);
                        let (threads, smem) = (kernel.threads_per_block, kernel.smem_bytes);
                        let ran = run_ptx_grid(&kernel.ptx_text, grid, threads, smem, &bind_head_tma_params(&kernel, &params), buffers);
                        let linear_checks = [
                            ("H_c", read_f32s(&ran.buffers[at]), &lin_hc),
                            ("H_final", read_f32s(&ran.buffers[at + 1]), &lin_hf),
                        ];
                        for (name, got, want) in linear_checks {
                            for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                                assert!(
                                    (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                                    "{sm:?} {decay:?} packed {packed} linear (gated {gated}) {name}[{index}] = {got}, \
                                     float64 {want}"
                                );
                            }
                        }
                    }

                    let spec = tabled(h_spec(sm, decay, t as u32, dk as u32, dv as u32));
                    let kernel = emit_recurrence_chunk_fwd_h_ptx(spec)
                        .unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                    let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_w", ParamVal::Buf(1)), ("p_u", ParamVal::Buf(2))];
                    let mut buffers = vec![bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)), w_laid.clone(), u_laid.clone()];
                    if per_token > 0 {
                        params.push(("p_g", ParamVal::Buf(buffers.len())));
                        buffers.push(laid_g.clone());
                    }
                    params.push(("p_h0", ParamVal::Buf(buffers.len())));
                    buffers.push(f32_bytes(&h0));
                    with_table(&mut params, &mut buffers);
                    let at = buffers.len();
                    params.extend([
                        ("p_h_chunks", ParamVal::Buf(at)),
                        ("p_v_new", ParamVal::Buf(at + 1)),
                        ("p_h_final", ParamVal::Buf(at + 2)),
                        ("p_batch", ParamVal::U32(BATCH as u32)),
                        ("p_seq", ParamVal::U32(t as u32)),
                    ]);
                    buffers.extend([vec![0u8; heads * chunks * dk * dv * 4], vec![0u8; heads * t * dv * 2], vec![0u8; heads * dk * dv * 4]]);
                    let (_, grid) = state_blocks_and_grid(&kernel, heads as u32);
                    let run = |kernel: &GeneratedKernel, inputs| run_ptx_grid(
                        &kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes,
                        &bind_head_tma_params(kernel, &params), inputs,
                    );
                    let ran = run(&kernel, buffers.clone());
                    let states = read_f32s(&ran.buffers[at]);
                    if decay == DecayKind::PerHead {
                        let compact = emit_recurrence_chunk_fwd_h_ptx(ChunkRecurrenceBwdSpec {
                            token_tape: true, ..spec
                        }).unwrap();
                        buffers[at] = vec![0xff; states.len() * 2];
                        let reading = run(&compact, buffers);
                        assert_eq!(reading.buffers[at], bf16_bytes(&states));
                        // Only the readout's copy rounds. Neither V_new nor the fp32 exit changes.
                        assert_eq!(reading.buffers[at + 1..], ran.buffers[at + 1..]);
                    }
                    for (name, got, want) in [
                        ("H_c", states, &want_hc),
                        ("V_new", head_rows(&read_bf16s(&ran.buffers[at + 1]), HEADS, t, dv), &want_vn),
                        ("H_final", read_f32s(&ran.buffers[at + 2]), &want_hf),
                    ] {
                        for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                            assert!(
                                (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                                "{sm:?} {decay:?} packed {packed} {name}[{index}] = {got}, float64 {want}"
                            );
                        }
                    }
                }
            }
        }

        // Single-round FP32 residual witness for `cfwd_h` `on_values` coalesced `V_new`:
        // BF16 `U=1`, `W·H = -1/256` (so FP32 residual = `257/256`, rounds to `1.0` in BF16),
        // `g_last - g_i = log2(0.75)`, `K_i = 1` into a zero state entry:
        // - `p_v_new` must store unscaled `1.0` (`bf16(257/256)`),
        // - `H_final` must accumulate single-rounded `bf16((257/256) * 0.75) = 0.75390625`, NOT
        //   double-rounded `bf16(bf16(257/256) * 0.75) = 0.75`.
        {
            let (t1, d1, v1) = (64usize, 16usize, 16usize);
            let mut k_in = vec![0.0f32; t1 * d1];
            let mut w_in = vec![0.0f32; t1 * d1];
            let mut u_in = vec![0.0f32; t1 * v1];
            let mut g_in = vec![0.0f32; t1];
            let mut h0_in = vec![0.0f32; d1 * v1];
            k_in[0] = 1.0;
            w_in[1] = -1.0 / 256.0;
            h0_in[v1] = 1.0;
            u_in[0] = 1.0;
            g_in[0] = -(0.75f32).log2();
            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                let mut sp = h_spec(sm, DecayKind::PerHead, t1 as u32, d1 as u32, v1 as u32);
                sp.req.num_heads = 1;
                sp.requested_key_heads = 1;
                let kernel = emit_recurrence_chunk_fwd_h_ptx(sp).unwrap();
                let (_, [gx, gy]) = state_blocks_and_grid(&kernel, 1);
                let params = vec![
                    ("p_k", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_u", ParamVal::Buf(2)),
                    ("p_g", ParamVal::Buf(3)),
                    ("p_h0", ParamVal::Buf(4)),
                    ("p_h_chunks", ParamVal::Buf(5)),
                    ("p_v_new", ParamVal::Buf(6)),
                    ("p_h_final", ParamVal::Buf(7)),
                    ("p_batch", ParamVal::U32(1)),
                    ("p_seq", ParamVal::U32(t1 as u32)),
                ];
                let buffers = vec![
                    bf16_bytes(&k_in),
                    bf16_bytes(&w_in),
                    bf16_bytes(&u_in),
                    f32_bytes(&g_in),
                    f32_bytes(&h0_in),
                    f32_bytes(&vec![0.0; d1 * v1]),
                    vec![0u8; t1 * v1 * 2],
                    f32_bytes(&vec![0.0; d1 * v1]),
                ];
                let out = run_ptx_grid(
                    &kernel.ptx_text, [gx, gy], kernel.threads_per_block, kernel.smem_bytes,
                    &bind_head_tma_params(&kernel, &params), buffers,
                )
                .buffers;
                let vn0 = read_bf16s(&out[6])[0];
                let hf0 = read_f32s(&out[7])[0];
                assert_eq!(vn0, 1.0, "{sm:?}: unscaled V_new tape must store bf16(257/256) = 1.0");
                assert!(
                    (hf0 - 0.75390625).abs() < 1e-4,
                    "{sm:?}: H_final[0,0] must equal single-rounded bf16((257/256)*0.75)=0.75390625, got {hf0}"
                );
            }
        }
    }

    /// A packed row's documents through the WY and state launches of a chunk table on every family, against float64
    /// of each document alone. Two rows of 214 tokens continue their entering states, start a three-chunk
    /// document at token 40 (refilling a two-stage ring from a nonzero offset), then another at token 194.
    /// The table includes an extra chunk of no tokens at the row's end
    /// (`[T, 0, 0, 0]`), its entering state on the tape zero; each chunk's decays a head's, cumulative from its first
    /// token. `W` and `U` are each chunk's own, each chunk's entering state the one
    /// its document leaves before it (a document's first chunk's zero), `V_new` and the final state the last
    /// document's, within the bf16 rounding the launches' tensor cores read. Then the documents forked
    /// (`ChunkSlots`, two given memories and two held, each row's own forks): each enters the slot its first chunk
    /// names (a given memory, an earlier document's final, or zero) and a storing one leaves its final in its held
    /// slot, the held slots the walk's result over a sentinel; then each document also adding its entry write to the
    /// memory it enters (`ChunkSlots::entries`, its first chunk's third forks word). A 128-column state
    /// spans multiple value blocks, so each slot is read and written at a nonzero column offset too.
    #[test]
    fn a_packed_rows_documents_each_walk_their_own_chunks() {
        let (heads, t, dk, dv) = (ROWS, 214usize, 32usize, 128usize);
        let spans = [(0usize, 40usize), (40, 64), (104, 64), (168, 26), (194, 20)];
        let starts_document = [false, true, false, false, true];
        let table_chunks = spans.len() + 1;
        let mut table = Vec::new();
        for _ in 0..BATCH {
            // Each chunk's documents' mask its first row's bit alone, each document a chunk of its own.
            for (&(first, n), &reset) in spans.iter().zip(&starts_document) {
                table.extend([first as i32, n as i32, i32::from(reset), 0]);
            }
            table.extend([t as i32, 0, 0, 0]);
        }
        let mut state = 0x9e37_79b9u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let keys = unit_keys(&mut draw, t, dk);
        let k = value_rows(&keys, t, dk);
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        let h0: Vec<f32> = (0..heads * dk * dv).map(|_| (draw() - 0.5) as f32).collect();
        let mut g = vec![0.0f32; heads * t];
        for h in 0..heads {
            for &(first, n) in &spans {
                let mut sum = 0.0f32;
                for i in first..first + n {
                    sum -= (0.02 + 0.1 * draw()) as f32;
                    g[h * t + i] = sum;
                }
            }
        }
        let decay = DecayKind::PerHead;
        let masks = starts_document.map(u64::from);
        let (want_w, want_u, _) = reference(&k, &k, &v, &beta, &g, decay, heads, t, dk, dv, &spans, &masks);
        let tabled = |mut spec: ChunkRecurrenceBwdSpec| {
            spec.requested_chunks = table_chunks as u32;
            spec
        };
        let table_bytes: Vec<u8> = table.iter().flat_map(|x| x.to_le_bytes()).collect();
        for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
            let wu = emit_recurrence_chunk_fwd_wu_ptx(tabled(wu_spec(sm, decay, t as u32, dk as u32, dv as u32)))
                .unwrap_or_else(|e| panic!("{sm:?} WY: {e:?}"));
            let buffers = vec![
                bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)),
                bf16_bytes(&tokens(&v, HEADS, t, dv)),
                f32_bytes(&tokens(&beta, HEADS, t, 1)),
                f32_bytes(&tokens(&g, HEADS, t, 1)),
                table_bytes.clone(),
                vec![0u8; heads * t * dk * 2],
                vec![0u8; heads * t * dv * 2],
                vec![0u8; heads * t * CHUNK as usize * 2],
            ];
            let names = ["p_k", "p_v", "p_beta", "p_g", "p_chunks", "p_w", "p_u", "p_a"];
            let ran = launch(&wu, [table_chunks as u32, heads as u32, 1], &names, buffers, t);
            let (w_laid, u_laid) = (ran[5].clone(), ran[6].clone());
            let (w, u) = (head_rows(&read_bf16s(&w_laid), HEADS, t, dk), head_rows(&read_bf16s(&u_laid), HEADS, t, dv));
            for (name, got, want) in [("W", &w, &want_w), ("U", &u, &want_u)] {
                for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                    assert!(
                        (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                        "{sm:?} {name}[{index}] = {got}, float64 {want}"
                    );
                }
            }

            // Each row's forks (`ChunkSlots`): each chunk's slot entered and held slot left, over two given memories
            // and two held. The first row's first document enters the second given and leaves its final in the
            // first held, which its second and third enter; its second leaves its final in the second held, which
            // none enters. The second row's first enters the first given, its second a zero memory, and its third
            // the second's final.
            let given = 2usize;
            let ordered = [
                [(2, 1), (3, 0), (-1, 0), (-1, 2), (3, 0), (-1, 0)],
                [(1, 1), (0, 0), (-1, 0), (-1, 2), (4, 0), (-1, 0)],
            ];
            let given_states: Vec<f32> = (0..BATCH * given * HEADS * dk * dv).map(|_| (draw() - 0.5) as f32).collect();
            let slot_at =
                |b: usize, slot: usize, slots: usize, head: usize| ((b * slots + slot) * HEADS + head) * dk * dv;
            // Each row's documents' entry writes, a document each chunk entering a slot, in turn.
            let documents = 3usize;
            let entries: Vec<f32> = (0..BATCH * documents * HEADS * dk * dv).map(|_| (draw() - 0.5) as f32).collect();
            for (forked, entered, independent) in [
                (false, false, false), (true, false, false), (true, true, false),
                (true, false, true), (true, true, true),
            ] {
                // An independent prompt may span chunks. Its terminal chunk stores the
                // result, and every other slot (including padding) must be zero.
                let held = if independent { table_chunks } else { 2 };
                let frames = super::super::heads::SlotFrames::new(heads * table_chunks, if entered { dk } else { 0 });
                let row_forks = if independent {
                    [
                        [(2, 1), (1, 0), (-1, 0), (-1, 4), (0, 5), (-1, 0)],
                        [(1, 1), (0, 0), (-1, 0), (-1, 4), (2, 5), (-1, 0)],
                    ]
                } else {
                    ordered
                };
                let layout = match (forked, entered, independent) {
                    (false, _, _) => "packed",
                    (_, false, false) => "forked",
                    (_, true, false) => "forked with entries",
                    (_, false, true) => "independent",
                    (_, true, true) => "independent with entries",
                };
                let document_of = |b: usize, chunk: usize| -> i32 {
                    let entered = row_forks[b][..=chunk].iter().filter(|&&(load, _)| load >= 0).count();
                    if row_forks[b][chunk].0 >= 0 { entered as i32 - 1 } else { -1 }
                };
                // Float64 of each document alone over the launch's own `W` and `U`.
                let mut want_hc = vec![0.0f64; heads * table_chunks * dk * dv];
                let (mut want_vn, mut want_hf) = (vec![0.0f64; heads * t * dv], vec![0.0f64; heads * dk * dv]);
                let mut want_held = vec![0.0f64; BATCH * held * HEADS * dk * dv];
                for h in 0..heads {
                    let (b, head) = (h / HEADS, h % HEADS);
                    let mut hs: Vec<f64> = h0[h * dk * dv..(h + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
                    for (chunk, (&(start, n), &reset)) in spans.iter().zip(&starts_document).enumerate() {
                        let (load, _) = row_forks[b][chunk];
                        if forked && load >= 0 {
                            let load = load as usize;
                            hs = match load {
                                0 => vec![0.0; dk * dv],
                                _ if load <= given => given_states[slot_at(b, load - 1, given, head)..][..dk * dv]
                                    .iter()
                                    .map(|&x| f64::from(x))
                                    .collect(),
                                _ => want_held[slot_at(b, load - 1 - given, held, head)..][..dk * dv].to_vec(),
                            };
                            if entered {
                                frames.apply((b * table_chunks + chunk) * HEADS + head, &mut hs, dv, false);
                                let at = slot_at(b, document_of(b, chunk) as usize, documents, head);
                                hs.iter_mut().zip(&entries[at..at + dk * dv]).for_each(|(x, &e)| *x += f64::from(e));
                            }
                        } else if !forked && reset {
                            hs.iter_mut().for_each(|x| *x = 0.0);
                        }
                        want_hc[(h * table_chunks + chunk) * dk * dv..][..dk * dv].copy_from_slice(&hs);
                        // `V_new` before it rounds: returned rounded, and written into the state scaled by the head's
                        // decay before it rounds.
                        let mut raw = vec![0.0f64; n * dv];
                        let token = |i: usize| h * t + start + i;
                        for i in 0..n {
                            for e in 0..dv {
                                let wh: f64 =
                                    (0..dk).map(|d| f64::from(w[token(i) * dk + d]) * bf16(hs[d * dv + e])).sum();
                                raw[i * dv + e] = f64::from(u[token(i) * dv + e]) - wh;
                                want_vn[token(i) * dv + e] = bf16(raw[i * dv + e]);
                            }
                        }
                        let fall = f64::from(g[token(n - 1)]);
                        for d in 0..dk {
                            for e in 0..dv {
                                let update: f64 = (0..n)
                                    .map(|i| {
                                        let kept = (fall - f64::from(g[token(i)])).exp2();
                                        f64::from(k[token(i) * dk + d]) * bf16(raw[i * dv + e] * kept)
                                    })
                                    .sum();
                                hs[d * dv + e] = hs[d * dv + e] * fall.exp2() + update;
                            }
                        }
                        let (_, store) = row_forks[b][chunk];
                        if forked && store > 0 {
                            want_held[slot_at(b, store as usize - 1, held, head)..][..dk * dv].copy_from_slice(&hs);
                        }
                    }
                    want_hf[h * dk * dv..][..dk * dv].copy_from_slice(&hs);
                }
                let mut spec = tabled(h_spec(sm, decay, t as u32, dk as u32, dv as u32));
                if forked {
                    spec.slots = ChunkSlots { entries: if entered { documents as u32 } else { 0 },
                                              turns: frames.pairs as u32,
                                              independent,
                                              ..ChunkSlots::of(given as u32, held as u32) };
                }
                let kernel = emit_recurrence_chunk_fwd_h_ptx(spec).unwrap_or_else(|e| panic!("{sm:?} states: {e:?}"));
                let mut names =
                    vec!["p_k", "p_w", "p_u", "p_g", "p_h0", "p_chunks", "p_h_chunks", "p_v_new", "p_h_final"];
                let mut buffers = vec![
                    bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)),
                    w_laid.clone(),
                    u_laid.clone(),
                    f32_bytes(&tokens(&g, HEADS, t, 1)),
                    f32_bytes(if forked { &given_states } else { &h0 }),
                    table_bytes.clone(),
                    f32_bytes(&vec![SENTINEL; heads * table_chunks * dk * dv]),
                    bf16_bytes(&vec![SENTINEL; heads * t * dv]),
                    f32_bytes(&vec![SENTINEL; heads * dk * dv]),
                ];
                if forked {
                    let mut forks = Vec::new();
                    for (b, row) in row_forks.iter().enumerate() {
                        for (chunk, &(load, store)) in row.iter().enumerate() {
                            forks.extend([load, store]);
                            if entered {
                                forks.push(document_of(b, chunk));
                            }
                        }
                    }
                    let forks: Vec<u8> = forks.into_iter().flat_map(i32::to_le_bytes).collect();
                    names.extend(["p_forks", "p_held"]);
                    buffers.extend([forks, f32_bytes(&vec![SENTINEL; BATCH * held * HEADS * dk * dv])]);
                    if entered {
                        names.push("p_turns");
                        buffers.push(f32_bytes(&frames.data));
                        names.push("p_entries");
                        buffers.push(f32_bytes(&entries));
                    }
                }
                let grid = if independent {
                    let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[2] else {
                        panic!("a head's value blocks")
                    };
                    [table_chunks as u32, heads as u32, blocks]
                } else {
                    let (_, [gx, gy]) = state_blocks_and_grid(&kernel, heads as u32);
                    [gx, gy, 1]
                };
                let ran = launch(&kernel, grid, &names, buffers, t);
                let got_hc = read_f32s(&ran[6]);
                let mut checked = vec![
                    ("V_new", head_rows(&read_bf16s(&ran[7]), HEADS, t, dv), &want_vn),
                    ("H_final", read_f32s(&ran[8]), &want_hf),
                ];
                if forked {
                    checked.push(("H_held", read_f32s(&ran[10]), &want_held));
                }
                for (name, got, want) in checked {
                    assert_eq!(got.len(), want.len(), "{sm:?} {layout} {name}");
                    for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                            "{sm:?} {layout} {name}[{index}] = {got}, float64 {want}"
                        );
                    }
                }
                // The entering states of the row's chunks, the table's entry past them zero over its sentinel.
                for h in 0..heads {
                    for chunk in 0..table_chunks {
                        let at = (h * table_chunks + chunk) * dk * dv;
                        let (got, want) = (&got_hc[at..at + dk * dv], &want_hc[at..at + dk * dv]);
                        for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
                            assert!(
                                (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                                "{sm:?} {layout} H_c[{h}, {chunk}][{index}] = {got}, float64 {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// What a launch's outputs hold before it runs, so a slot it leaves unwritten reads as neither zero nor a value.
    const SENTINEL: f32 = 7.0;

    /// Each chunk reads the first key of its exiting gradient and subtracts it at the two
    /// coordinates W selects, one in a partial key stripe. dO updates a third coordinate
    /// independently. Exercise the same carry in one block and split over two or four.
    #[test]
    fn the_carry_reuses_retired_tiles_for_every_value_slice() {
        for (sm, dk, decay, bv) in [
            (TargetSm::Sm90a, 80, DecayKind::PerKeyDim, 128),
            (TargetSm::Sm86, 128, DecayKind::PerKeyDim, 32),
            (TargetSm::Sm86, 128, DecayKind::PerKeyDim, 64),
            (TargetSm::Sm86, 128, DecayKind::PerHead, 64),
        ] {
            carry_slices(sm, dk, decay, bv);
        }
    }

    fn carry_slices(sm: TargetSm, dk: usize, decay: DecayKind, bv: u32) {
        let (t, dv) = (70usize, 128usize);
        // A scale halfway between adjacent bf16 values. The state read
        // preserves it, while the score applied to the write rounds to 1/2.
        let scaled = decay == DecayKind::PerHead;
        let scale = if scaled { 0.5 + 1.0 / 512.0 } else { 1.0 };
        let mut k = vec![0.0; BATCH * KEY_HEADS * t * dk];
        let mut q = vec![0.0; k.len()];
        let mut dout = vec![0.0; ROWS * t * dv];
        let mut w = vec![0.0; ROWS * t * dk];
        for token in [0, t - 1] {
            for row in k.chunks_mut(t * dk) {
                row[token * dk] = 1.0;
            }
            for row in q.chunks_mut(t * dk) {
                row[token * dk + 2] = 1.0;
                if scaled && token == 0 {
                    row[0] = 1.0;
                }
            }
            for row in dout.chunks_mut(t * dv) {
                row[token * dv..][..dv].fill(if token == 0 { 1.0 } else { 2.0 });
            }
            for row in w.chunks_mut(t * dk) {
                row[token * dk + 1] = 1.0;
                row[token * dk + dk - 1] = -0.5;
            }
        }
        let mut exit = vec![0.0; ROWS * dk * dv];
        for (h, head) in exit.chunks_mut(dk * dv).enumerate() {
            for (j, x) in head[..dv].iter_mut().enumerate() {
                *x = (1 + h + j % 7) as f32;
            }
        }
        let width = if decay == DecayKind::PerHead { 1 } else { dk };
        // In the forward direction the first key predicts and writes.
        // With a half decay the next state there is U - H/2. Check the
        // state tape as well as the state after the six-token tail.
        let mut forward = h_spec(sm, decay, t as u32, dk as u32, dv as u32);
        forward.req.requested_value_block = bv;
        forward.requested_chunks = 3;
        let table: Vec<u8> = [0i32, 64, 0, 0, 64, 6, 0, 0, t as i32, 0, 0, 0]
            .repeat(BATCH).into_iter().flat_map(i32::to_le_bytes).collect();
        let fwd = emit_recurrence_chunk_fwd_h_ptx(forward).unwrap();
        let seed = f32_bytes(&exit);
        let (_, [gx, gy]) = state_blocks_and_grid(&fwd, ROWS as u32);
        let grid = [gx, gy, 1];
        let args = ["p_k", "p_w", "p_u", "p_g", "p_h0", "p_chunks", "p_h_chunks", "p_v_new", "p_h_final"];
        let inputs = vec![
            bf16_bytes(&tokens(&k, KEY_HEADS, t, dk)), bf16_bytes(&tokens(&value_rows(&k, t, dk), HEADS, t, dk)),
            bf16_bytes(&tokens(&dout, HEADS, t, dv)), f32_bytes(&vec![-1.0; ROWS * t * width]), seed.clone(),
            table, vec![0xff; exit.len() * 12], vec![0xff; ROWS * t * dv * 2], vec![0xff; exit.len() * 4],
        ];
        let read = launch(&fwd, grid, &args, inputs.clone(), t);
        let mut expected = exit.clone();
        let mut tape = Vec::new();
        for head in expected.chunks_mut(dk * dv) {
            for u in [1.0, 2.0] {
                tape.extend_from_slice(head);
                for x in &mut head[..dv] {
                    *x = u - *x / 2.0;
                }
            }
            // A padding chunk records zero but leaves the last state live.
            tape.resize(tape.len() + head.len(), 0.0);
        }
        assert_eq!(read_f32s(&read[6]), tape);
        assert_eq!(read_f32s(&read[8]), expected);
        // A column stripe can live in register pairs or shared quads.
        // Both layouts write through nonzero stripe offsets and a padded slot.
        forward.token_tape = true;
        let compact = emit_recurrence_chunk_fwd_h_ptx(forward).unwrap();
        let mut inputs = inputs;
        inputs[6] = vec![0xff; tape.len() * 2];
        let narrow = launch(&compact, grid, &args, inputs, t);
        assert_eq!(narrow[6], bf16_bytes(&tape));
        assert_eq!(narrow[7..], read[7..]);

        let names = ["p_q", "p_k", "p_do", "p_w", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"];
        for head in exit.chunks_mut(dk * dv) {
            for j in 0..dv {
                let written = 2.0 * head[j] + if scaled { 0.5 } else { 0.0 };
                head[dv + j] = -written;
                head[2 * dv + j] = 3.0 * scale;
                head[(dk - 1) * dv + j] = written * 0.5;
                if scaled {
                    head[j] += scale;
                }
            }
        }
        let mut spec = wu_spec(sm, decay, t as u32, dk as u32, dv as u32);
        spec.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        spec.req.has_state_out = true;
        spec.req.requested_value_block = bv;
        let buffers = vec![
            bf16_bytes(&tokens(&q, KEY_HEADS, t, dk)), bf16_bytes(&tokens(&k, KEY_HEADS, t, dk)),
            bf16_bytes(&tokens(&dout, HEADS, t, dv)), bf16_bytes(&tokens(&w, HEADS, t, dk)),
            vec![0; ROWS * t * width * 4], seed,
            vec![0; exit.len() * 8], vec![0; exit.len() * 4], vec![0; ROWS * t * dv * 2],
        ];
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let kernel = crate::codegen::recurrence::chunk_bwd::emit_scaled_query_adjoint(spec, facts, scale).unwrap();
        let (_, [bgx, bgy]) = state_blocks_and_grid(&kernel, ROWS as u32);
        let walked = launch(&kernel, [bgx, bgy, 1], &names, buffers, t);
        assert_eq!(read_f32s(&walked[7]), exit, "{sm:?} {decay:?}");
    }

    /// Two grouped value heads, a chunk and a tail. The A10 must carry the score gradient across
    /// key stripes, with the same reductions as a whole head at the same value block on Hopper.
    #[test]
    fn a_wide_heads_key_stripes_keep_the_whole_chunk_gradient() {
        use RecurrenceKernelKind::{ChunkBwdDqDh, ChunkBwdWyKey, ChunkIntra, ChunkOutput, ChunkState};
        let (t, d) = (70, 128);
        let tokens = ROWS * t;
        let chunks = t.div_ceil(CHUNK as usize);
        let draw = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * seed + 11) % 127) as f32 - 63.0) / 512.0).collect()
        };
        let narrow = |n, seed| bf16_bytes(&draw(n, seed));
        let state = |width, seed| f32_bytes(&draw(ROWS * chunks * width * d, seed));
        let key = |width, seed| narrow(BATCH * KEY_HEADS * t * width, seed);
        let value = |seed| narrow(tokens * d, seed);
        let names = ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g",
                     "p_dq", "p_dk", "p_dw", "p_dg"];
        for decay in [DecayKind::PerHead, DecayKind::PerKeyDim] {
            let mut spec = wu_spec(TargetSm::Sm86, decay, t as u32, d as u32, d as u32);
            // All six training launches must fit together at this shape.
            let stage = |kind| ChunkRecurrenceBwdSpec { req: RecurrencePlanRequest { kind, ..spec.req }, ..spec };
            let wy = stage(ChunkIntra);
            emit_recurrence_chunk_fwd_wu_ptx(wy).unwrap();
            emit_recurrence_chunk_wu_bwd_ptx(wy).unwrap();
            if decay == DecayKind::PerHead {
                // At 128 columns the independent erase reads fill the
                // A10 tile. K has to wait for dU before it can arrive.
                let untied = ChunkRecurrenceBwdSpec { reads: true, ..wy };
                emit_recurrence_chunk_fwd_wu_ptx(untied).unwrap();
                emit_recurrence_chunk_wu_bwd_ptx(untied).unwrap();
            }
            emit_recurrence_chunk_fwd_h_ptx(stage(ChunkState)).unwrap();
            let output = stage(ChunkOutput);
            emit_recurrence_chunk_bwd_dq_dh_ptx(stage(ChunkBwdDqDh)).unwrap();
            spec.req.kind = ChunkBwdWyKey;
            let gates = |width| if decay == DecayKind::PerHead { 1 } else { width };
            if decay == DecayKind::PerKeyDim {
                spec.req.requested_value_block = 64;
            }
            let exponents = |width| {
                let n = gates(width);
                f32_bytes(&(0..tokens * n).map(|i| {
                    let row = i / n / HEADS % t % CHUNK as usize;
                    -(((row + 1) * (1 + i % n % 7)) as f32) / 128.0
                }).collect::<Vec<_>>())
            };
            // A single score tile serves both value slices on the A10. Compare with issuing a
            // separate block per slice to exercise the offsets after reusing K and the exponents.
            let read = |block: u32| {
                let mut case = output;
                case.req.requested_value_block = block;
                let kernel = emit_recurrence_chunk_fwd_o_ptx(case).unwrap();
                let args = ["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g", "p_out"];
                let data = vec![key(d, 11), key(d, 13), value(17), state(d, 23), exponents(d), vec![0xff; tokens * d * 2]];
                let grid = [chunks as u32, ROWS as u32, d as u32 / block];
                read_bf16s(&launch(&kernel, grid, &args, data, t)[5])
            };
            assert_eq!(read(d as u32), read(CHUNK));
            // Include a last partial warp of keys beyond the first 128.
            // Its per-key sums and its contribution to the head sum use
            // the same grouping on both architectures.
            for width in [d, d + 16] {
                spec.req.key_dim = width as u32;
                let run = |sm| {
                    let case = ChunkRecurrenceBwdSpec { target_sm: sm, ..spec };
                    let kernel = emit_recurrence_chunk_bwd_wy_key_ptx(case).unwrap();
                    let values = vec![
                        key(width, 11), key(width, 13), value(17), value(19),
                        state(width, 23), state(width, 29), value(31), exponents(width),
                        vec![0xff; tokens * width * 2], vec![0xff; tokens * width * 2], vec![0xff; tokens * width * 2],
                        vec![0xff; tokens * gates(width) * 4],
                    ];
                    launch(&kernel, [chunks as u32, ROWS as u32, 1], &names, values, t).split_off(8)
                };
                let whole = run(TargetSm::Sm90a);
                let compare = |sm| {
                    for ((actual, expected), name) in run(sm).iter().zip(&whole).zip(&names[8..]) {
                        let read = if *name == "p_dg" { read_f32s } else { read_bf16s };
                        let first = read(actual).into_iter().zip(read(expected)).position(|(a, b)| !a.is_finite() || a != b);
                        assert_eq!(first, None, "{sm:?} {decay:?} {width} {name} first different or unwritten element");
                    }
                };
                compare(TargetSm::Sm86);
                if decay == DecayKind::PerHead {
                    // Blackwell reads the first slice of dH from the future
                    // dK tile and all following slices from packed lanes.
                    compare(TargetSm::Sm100a);
                }
            }
        }
    }

    /// Runs `kernel` over `grid` with `params` naming `buffers` in order and the batch and token counts, returning its
    /// buffers.
    fn launch(kernel: &GeneratedKernel, grid: [u32; 3], names: &[&str], buffers: Vec<Vec<u8>>, t: usize)
              -> Vec<Vec<u8>> {
        let mut params: Vec<(&str, ParamVal)> = names.iter().enumerate().map(|(index, &name)| (name, ParamVal::Buf(index))).collect();
        params.extend([("p_batch", ParamVal::U32(BATCH as u32)), ("p_seq", ParamVal::U32(t as u32))]);
        let bound = bind_head_tma_params(kernel, &params);
        run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &bound, buffers).buffers
    }

    /// The readout score dO.V is 65536, while its products with the
    /// query and key fit in f16. A reset before the query removes both.
    #[test]
    fn keywise_readout_keeps_the_score_range_until_its_contractions() {
        use crate::codegen::machine::launch::{f16_to_f32, f32_to_f16};
        use crate::codegen::recurrence::RecurrenceKernelKind::ChunkBwdWyKey;

        let (t, dk, dv) = (17, 16, 128);
        let mut spec = wu_spec(TargetSm::Sm86, DecayKind::PerKeyDim, t as u32, dk as u32, dv as u32);
        spec.req.kind = ChunkBwdWyKey;
        spec.req.dtype = MmaDType::F16;
        spec.io_dtype = ReductionIoDType::F16;
        spec.requested_chunks = 1;
        let kernel = emit_recurrence_chunk_bwd_wy_key_ptx(spec).unwrap();
        let tokens = |heads: usize, width: usize, at: usize, n: usize, value: f32| {
            (0..BATCH * t * heads * width).flat_map(|i| {
                let take = i / width / heads % t == at && i % width < n;
                f32_to_f16(if take { value } else { 0.0 }).to_le_bytes()
            }).collect::<Vec<_>>()
        };
        let chunks = [documents_table(t, &[]).0, documents_table(t, &[16]).0]
            .into_iter().flatten().flat_map(i32::to_le_bytes).collect();
        let state = vec![0; ROWS * dk * dv * 4];
        let words = ROWS * t * dk;
        let buffers = vec![
            tokens(KEY_HEADS, dk, 16, 1, 0.0625), tokens(KEY_HEADS, dk, 0, 1, 0.125),
            tokens(HEADS, dv, 0, dv, 16.0), tokens(HEADS, dv, 16, dv, 32.0),
            state.clone(), state, vec![0; ROWS * t * dv * 2], vec![0; words * 4], chunks,
            vec![0xff; words * 2], vec![0xff; words * 2], vec![0xff; words * 2], vec![0xff; words * 4],
        ];
        let names = ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g", "p_chunks",
                     "p_dq", "p_dk", "p_dw", "p_dg"];
        let grads = launch(&kernel, [1, ROWS as u32, 1], &names, buffers, t);
        for (which, at, value) in [(9, 16, 8192.0), (10, 0, 4096.0)] {
            for (i, &bits) in grads[which].as_chunks::<2>().0.iter().enumerate() {
                let live = i / dk / HEADS == at && i % dk == 0;
                let expected = if live { value } else { 0.0 };
                assert_eq!(f16_to_f32(u16::from_le_bytes(bits)), expected, "{}[{i}]", names[which]);
            }
        }
    }

    /// Each token's cumulative decay within its chunk of `c`, `per_token` a token of each head, by `draw`.
    fn chunk_decays(
        heads: usize,
        t: usize,
        c: usize,
        per_token: usize,
        draw: &mut impl FnMut() -> f64,
    ) -> Vec<f32> {
        let mut g = vec![0.0f32; heads * t * per_token];
        for h in 0..heads {
            for d in 0..per_token {
                let mut sum = 0.0f32;
                for i in 0..t {
                    if i % c == 0 {
                        sum = 0.0;
                    }
                    sum -= (0.02 + 0.1 * draw()) as f32;
                    g[(h * t + i) * per_token + d] = sum;
                }
            }
        }
        g
    }

    /// A chunk's output launch on every family against float64 over the state launch's own entering states and
    /// `V_new` (the WY and state launches chained before it): two heads over 100 tokens, queries and keys of 32, values
    /// of 48, each chunk's cumulative decays a head's, a key dimension's or none, read after each token's update,
    /// before it (`ChunkReadout::Before`: the scores before the diagonal, each query decayed to its token's before;
    /// with each token's own write weighed in the diagonal, `ChunkRecurrenceBwdSpec::own`, RWKV6's bonus) and apart
    /// from each group of two tokens' writes; within the bf16 rounding its tensor cores read (the entering
    /// state, the decayed queries, the scores). Each over its tokens in turn, then packed documents starting within
    /// its chunks (`DOCUMENTS`): a query reading its document's writes alone and the entering state only in its
    /// chunk's first document.
    #[test]
    fn a_chunks_output_matches_float64_on_every_family() {
        let (heads, t, dk, dv) = (ROWS, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let mut state = 0x6a09_e667u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let (query_heads, keys) = (unit_keys(&mut draw, t, dk), unit_keys(&mut draw, t, dk));
        let (q, k) = (value_rows(&query_heads, t, dk), value_rows(&keys, t, dk));
        let laid_q = bf16_bytes(&tokens(&query_heads, KEY_HEADS, t, dk));
        let laid_k = bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk));
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        // Each value head's weight of its own write (`ChunkRecurrenceBwdSpec::own`, RWKV6's bonus), `[Hv, Dk]`.
        let own: Vec<f32> = (0..HEADS * dk).map(|_| (0.5 + draw()) as f32).collect();
        let laid_own = f32_bytes(&own);
        let families: Vec<_> = [(DecayKind::None, 0), (DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)]
            .into_iter()
            .map(|(decay, per_token)| (decay, per_token, chunk_decays(heads, t, c, per_token, &mut draw)))
            .collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (decay, per_token, base_g) in &families {
                let (decay, per_token) = (*decay, *per_token);
                let (q, k, v, beta, own) = (&q, &k, &v, &beta, &own);
                let (laid_q, laid_k, laid_own) = (&laid_q, &laid_k, &laid_own);
                for packed in [false, true] {
                    let mut g = base_g.clone();
                    if packed && decay == DecayKind::PerKeyDim {
                        packed_decay(&mut g, t, per_token);
                    }
                    handles.push(scope.spawn(move || {
                        let named = |names: &[&'static str]| -> Vec<&'static str> {
                            let mut all = names.to_vec();
                            if per_token > 0 {
                                all.push("p_g");
                            }
                            all
                        };
                        let (table, masks) = layout_table(t, packed);
                        let chunks = masks.len();
                        let gates: Vec<_> = (per_token > 0).then(|| f32_bytes(&tokens(&g, HEADS, t, per_token)))
                            .into_iter().collect();
                        // A launch's table (its name and buffer after its decays') where the layout has one.
                        let tabled = |names: &mut Vec<&'static str>, buffers: &mut Vec<Vec<u8>>| {
                            if packed {
                                names.push("p_chunks");
                                buffers.push(table.clone());
                            }
                        };
                        let spec = |kind: RecurrenceKernelKind| {
                            let mut spec = wu_spec(TargetSm::Sm80, decay, t as u32, dk as u32, dv as u32);
                            spec.req.kind = kind;
                            if packed {
                                spec.requested_chunks = chunks as u32;
                            }
                            spec
                        };
                        let wu = emit_recurrence_chunk_fwd_wu_ptx(spec(RecurrenceKernelKind::ChunkIntra)).unwrap();
                        let (laid_v, laid_beta) = (bf16_bytes(&tokens(v, HEADS, t, dv)), f32_bytes(&tokens(beta, HEADS, t, 1)));
                        let mut buffers = vec![laid_k.clone(), laid_v, laid_beta];
                        buffers.extend(gates.clone());
                        let mut names = named(&["p_k", "p_v", "p_beta"]);
                        tabled(&mut names, &mut buffers);
                        buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
                        names.extend(["p_w", "p_u", "p_a"]);
                        let ran = launch(&wu, [chunks as u32, heads as u32, 1], &names, buffers, t);
                        let (w, u) = (ran[ran.len() - 3].clone(), ran[ran.len() - 2].clone());
                        let states = emit_recurrence_chunk_fwd_h_ptx(spec(RecurrenceKernelKind::ChunkState)).unwrap();
                        let (_, [gx, gy]) = state_blocks_and_grid(&states, heads as u32);
                        let mut buffers = vec![laid_k.clone(), w, u];
                        buffers.extend(gates.clone());
                        let mut names = named(&["p_k", "p_w", "p_u"]);
                        tabled(&mut names, &mut buffers);
                        buffers.extend([vec![0u8; heads * chunks * dk * dv * 4], vec![0u8; heads * t * dv * 2]]);
                        names.extend(["p_h_chunks", "p_v_new"]);
                        let ran = launch(&states, [gx, gy, 1], &names, buffers, t);
                        let (hc_bytes, vn_bytes) = (ran[ran.len() - 2].clone(), ran[ran.len() - 1].clone());
                        let (hc, vn) = (read_f32s(&hc_bytes), head_rows(&read_bf16s(&vn_bytes), HEADS, t, dv));

                        let exponent = |h: usize, i: usize, d: usize| match decay {
                            DecayKind::None => 0.0,
                            DecayKind::PerHead => f64::from(g[h * t + i]),
                            DecayKind::PerKeyDim => f64::from(g[(h * t + i) * dk + d]),
                        };
                        for readout in [ChunkReadout::After, ChunkReadout::Before, ChunkReadout::Apart { ranks: 2 }] {
                            // Token `i`'s query's exponent and the chunk's tokens its scores read, `[start, start + limit)`.
                            let query = |h: usize, i: usize, d: usize| match readout {
                                ChunkReadout::Before if i.is_multiple_of(c) => 0.0,
                                ChunkReadout::Before => exponent(h, i - 1, d),
                                _ => exponent(h, i, d),
                            };
                            let limit = |a: usize| match readout {
                                ChunkReadout::After => a + 1,
                                ChunkReadout::Before => a,
                                ChunkReadout::Apart { ranks } => a / ranks as usize * ranks as usize,
                            };
                            // A query reads its document's writes alone, the entering state its chunk's first document's.
                            let mut want = vec![0.0f64; heads * t * dv];
                            for h in 0..heads {
                                for i in 0..t {
                                    let (chunk, start) = (i / c, i / c * c);
                                    let document = row_documents(masks[chunk]);
                                    let read: Vec<usize> = (start..start + limit(i - start))
                                        .filter(|&j| document[j - start] == document[i - start])
                                        .collect();
                                    let entered = if document[i - start] == 0 { 1.0 } else { 0.0 };
                                    let scores: Vec<f64> = read
                                        .iter()
                                        .map(|&j| {
                                            bf16((0..dk)
                                                .map(|d| f64::from(q[(h * t + i) * dk + d]) * f64::from(k[(h * t + j) * dk + d]) * (query(h, i, d) - exponent(h, j, d)).exp2())
                                                .sum())
                                        })
                                        .collect();
                                    for e in 0..dv {
                                        let inter: f64 = (0..dk)
                                            .map(|d| bf16(f64::from(q[(h * t + i) * dk + d]) * query(h, i, d).exp2() * entered) * bf16(f64::from(hc[((h * chunks + chunk) * dk + d) * dv + e])))
                                            .sum();
                                        let intra: f64 = read.iter().zip(&scores).map(|(&j, score)| score * f64::from(vn[(h * t + j) * dv + e])).sum();
                                        want[(h * t + i) * dv + e] = inter + intra;
                                    }
                                }
                            }
                            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                                // The output in the tokens' dtype, or in fp32 (`wide`), the same accumulators unrounded; each
                                // token's own write weighed where `owned`.
                                let run = |wide: bool, owned: bool, token_tape: bool| {
                                    let mut output = spec(RecurrenceKernelKind::ChunkOutput);
                                    output.token_tape = token_tape;
                                    output.target_sm = sm;
                                    output.readout = readout;
                                    output.wide = wide;
                                    output.own = owned;
                                    let kernel = emit_recurrence_chunk_fwd_o_ptx(output).unwrap_or_else(|e| {
                                        panic!("{sm:?} {decay:?} {readout:?} wide {wide} own {owned}: {e:?}")
                                    });
                                    let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[2] else {
                                        panic!("a head's value blocks")
                                    };
                                    let tape = if token_tape { bf16_bytes(&hc) } else { hc_bytes.clone() };
                                    let mut buffers = vec![laid_q.clone(), laid_k.clone(), vn_bytes.clone(), tape];
                                    buffers.extend(gates.clone());
                                    let mut names = named(&["p_q", "p_k", "p_v_new", "p_h_chunks"]);
                                    if owned {
                                        names.push("p_own");
                                        buffers.push(laid_own.clone());
                                    }
                                    tabled(&mut names, &mut buffers);
                                    buffers.push(vec![0u8; heads * t * dv * if wide { 4 } else { 2 }]);
                                    names.push("p_out");
                                    let ran = launch(&kernel, [chunks as u32, heads as u32, blocks], &names, buffers, t);
                                    let out = &ran[ran.len() - 1];
                                    head_rows(&if wide { read_f32s(out) } else { read_bf16s(out) }, HEADS, t, dv)
                                };
                                let out = run(false, false, false);
                                for (index, (&got, &want)) in out.iter().zip(want.iter()).enumerate() {
                                    assert!(
                                        (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                                        "{sm:?} {decay:?} {readout:?} packed {packed} O[{index}] = {got}, float64 {want}"
                                    );
                                }
                                // Its fp32 output, whose rounding to bf16 is the narrow one's every element.
                                if matches!(readout, ChunkReadout::After) {
                                    let wide = run(true, false, false);
                                    assert_eq!(run(true, false, true), wide, "{sm:?} {decay:?} H tape");
                                    for (index, (&got, &narrow)) in wide.iter().zip(out.iter()).enumerate() {
                                        assert_eq!(bf16(f64::from(got)) as f32, narrow, "{sm:?} {decay:?} wide O[{index}]");
                                    }
                                }
                                // Before the update, each token's own write weighed in the diagonal it leaves empty,
                                // `(q_i^T diag(own) k_i) v_i`, undecayed, the score rounded to bf16 as every other.
                                if matches!(readout, ChunkReadout::Before) {
                                    let owned = run(false, true, false);
                                    for (index, &got) in owned.iter().enumerate() {
                                        let (h, i) = (index / dv / t, index / dv % t);
                                        let diagonal = bf16((0..dk)
                                            .map(|d| {
                                                f64::from(q[(h * t + i) * dk + d])
                                                    * f64::from(own[h % HEADS * dk + d])
                                                    * f64::from(k[(h * t + i) * dk + d])
                                            })
                                            .sum());
                                        let expected = want[index] + diagonal * f64::from(vn[index]);
                                        assert!(
                                            (f64::from(got) - expected).abs() <= 2e-2 * expected.abs().max(1.0),
                                            "{sm:?} {decay:?} packed {packed} own O[{index}] = {got}, float64 {expected}"
                                        );
                                    }
                                }
                            }
                        }
                    }));
                }
            }
            for h in handles {
                h.join().expect("a_chunks_output worker panicked");
            }
        });
    }

    /// The output's two backward launches (`ChunkBwdDqDh`, `ChunkBwdWyKey`) of the linear rule under each readout
    /// (`ChunkReadout`: after each token's update, before it, apart from each group of two tokens' writes) on every
    /// family against float64's pullback over the state launch's own entering states: two heads over 100 tokens (a
    /// chunk and a tail), queries and keys of 32, values of 48, each chunk's cumulative decays a head's or a key
    /// dimension's, the final state's gradient given; each chunk's exiting state's gradient and the entering one's,
    /// `dV`, `dQ`, `dK` and the decays' gradient (before the update a query's term its token's before's) within the
    /// bf16 rounding their tensor cores read. Each over its tokens in turn, then packed documents starting within its
    /// chunks (`DOCUMENTS`), each pullback its document's.
    #[test]
    fn a_chunks_readouts_pull_back_as_float64_on_every_family() {
        let (heads, t, dk, dv) = (ROWS, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let nc = t.div_ceil(c);
        let mut state = 0x3c6e_f372u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let (query_heads, keys) = (unit_keys(&mut draw, t, dk), unit_keys(&mut draw, t, dk));
        let (q, k) = (value_rows(&query_heads, t, dk), value_rows(&keys, t, dk));
        let laid_q = bf16_bytes(&tokens(&query_heads, KEY_HEADS, t, dk));
        let laid_k = bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk));
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let dout: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let dfinal: Vec<f32> = (0..heads * dk * dv).map(|_| (draw() - 0.5) as f32).collect();
        let (laid_v, laid_do) = (bf16_bytes(&tokens(&v, HEADS, t, dv)), bf16_bytes(&tokens(&dout, HEADS, t, dv)));
        let ln2 = std::f64::consts::LN_2;
        let families: Vec<_> = [(DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)]
            .into_iter()
            .map(|(decay, per_token)| {
                let g = chunk_decays(heads, t, c, per_token, &mut draw);
                let laid_g = f32_bytes(&tokens(&g, HEADS, t, per_token));
                (decay, per_token, g, laid_g)
            })
            .collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (decay, per_token, g, laid_g) in &families {
                let (decay, per_token) = (*decay, *per_token);
                let (q, k, v, dout, dfinal) = (&q, &k, &v, &dout, &dfinal);
                let (laid_q, laid_k, laid_v, laid_do) = (&laid_q, &laid_k, &laid_v, &laid_do);
                for packed in [false, true] {
                    handles.push(scope.spawn(move || {
                        let (table, masks) = layout_table(t, packed);
                        let chunks = masks.len();
                        // A launch's names and buffers with the layout's table where it has one.
                        let tabled = |names: &[&'static str], mut buffers: Vec<Vec<u8>>| {
                            let mut names = names.to_vec();
                            if packed {
                                names.push("p_chunks");
                                buffers.push(table.clone());
                            }
                            (names, buffers)
                        };
                        let spec = |kind: RecurrenceKernelKind, readout: ChunkReadout| {
                            let mut spec = wu_spec(TargetSm::Sm80, decay, t as u32, dk as u32, dv as u32);
                            spec.req.kind = kind;
                            spec.req.delta_rule = false;
                            spec.readout = readout;
                            if packed {
                                spec.requested_chunks = chunks as u32;
                            }
                            spec
                        };
                        // The linear rule's chunks' entering states, its values as they come.
                        let states = emit_recurrence_chunk_fwd_h_ptx(spec(RecurrenceKernelKind::ChunkState, ChunkReadout::After))
                            .unwrap();
                        let (_, [gx, gy]) = state_blocks_and_grid(&states, heads as u32);
                        let (mut names, mut buffers) =
                            tabled(&["p_k", "p_u", "p_g"], vec![laid_k.clone(), laid_v.clone(), laid_g.clone()]);
                        names.push("p_h_chunks");
                        buffers.push(vec![0u8; heads * chunks * dk * dv * 4]);
                        let ran = launch(&states, [gx, gy, 1], &names, buffers, t);
                        let hc_bytes = ran[ran.len() - 1].clone();
                        let hc = read_f32s(&hc_bytes);

                        let exponent = |h: usize, i: usize, d: usize| f64::from(g[(h * t + i) * per_token + d % per_token]);
                        for readout in [ChunkReadout::After, ChunkReadout::Before, ChunkReadout::Apart { ranks: 2 }] {
                            let before = matches!(readout, ChunkReadout::Before);
                            let query = |h: usize, i: usize, d: usize| match readout {
                                ChunkReadout::Before if i.is_multiple_of(c) => 0.0,
                                ChunkReadout::Before => exponent(h, i - 1, d),
                                _ => exponent(h, i, d),
                            };
                            // Whether local token `a`'s query reads local token `b`'s write.
                            let reads = |a: usize, b: usize| match readout {
                                ChunkReadout::After => b <= a,
                                ChunkReadout::Before => b < a,
                                ChunkReadout::Apart { ranks } => b / (ranks as usize) < a / (ranks as usize),
                            };
                            let at = |h: usize, i: usize, w: usize, x: usize| (h * t + i) * w + x;
                            let mut want_dhc = vec![0.0f64; heads * chunks * dk * dv];
                            let mut want_dh0 = vec![0.0f64; heads * dk * dv];
                            let mut want_dv = vec![0.0f64; heads * t * dv];
                            let [mut want_dq, mut want_dk] = [(); 2].map(|()| vec![0.0f64; heads * t * dk]);
                            let mut want_dg = vec![0.0f64; heads * t * per_token];
                            for h in 0..heads {
                                let mut exit: Vec<f64> = dfinal[h * dk * dv..][..dk * dv].iter().map(|&x| f64::from(x)).collect();
                                for ch in (0..nc).rev() {
                                    let (start, n) = (ch * c, (t - ch * c).min(c));
                                    // The chunk's documents: a pair of two none, the entering state its first's, the leaving
                                    // one its last's.
                                    let document = row_documents(masks[ch]);
                                    let (first, last) = (|a: usize| document[a] == 0, |a: usize| document[a] == document[n - 1]);
                                    let carried = if masks[ch] & !1 == 0 { 1.0 } else { 0.0 };
                                    want_dhc[(h * chunks + ch) * dk * dv..][..dk * dv].copy_from_slice(&exit);
                                    let entry = |d: usize, e: usize| f64::from(hc[((h * chunks + ch) * dk + d) * dv + e]);
                                    let end = |d: usize| exponent(h, start + n - 1, d);
                                    let (qv, kv) = (|i: usize, d: usize| f64::from(q[at(h, i, dk, d)]),
                                                    |i: usize, d: usize| f64::from(k[at(h, i, dk, d)]));
                                    let (vv, ov) = (|i: usize, e: usize| f64::from(v[at(h, i, dv, e)]),
                                                    |i: usize, e: usize| f64::from(dout[at(h, i, dv, e)]));
                                    let decayed =
                                        |a: usize, b: usize, d: usize| (query(h, start + a, d) - exponent(h, start + b, d)).exp2();
                                    let pairs = |a: usize, b: usize| {
                                        (reads(a, b) && document[a] == document[b]).then_some((start + a, start + b))
                                    };
                                    for b in 0..n {
                                        let j = start + b;
                                        for e in 0..dv {
                                            let score = |a: usize, i: usize| {
                                                (0..dk).map(|d| qv(i, d) * kv(j, d) * decayed(a, b, d)).sum::<f64>()
                                            };
                                            let within: f64 = (0..n)
                                                .filter_map(|a| pairs(a, b).map(|(i, _)| (a, i)))
                                                .map(|(a, i)| score(a, i) * ov(i, e))
                                                .sum();
                                            let through: f64 = if last(b) {
                                                (0..dk)
                                                    .map(|d| kv(j, d) * (end(d) - exponent(h, j, d)).exp2() * exit[d * dv + e])
                                                    .sum()
                                            } else {
                                                0.0
                                            };
                                            want_dv[at(h, j, dv, e)] = within + through;
                                        }
                                    }
                                    let ds = |a: usize, b: usize| (0..dv).map(|e| ov(start + a, e) * vv(start + b, e)).sum::<f64>();
                                    let mut inter_k = vec![0.0f64; n * dk];
                                    for a in 0..n {
                                        let i = start + a;
                                        for d in 0..dk {
                                            let state_q: f64 = if first(a) {
                                                (0..dv).map(|e| ov(i, e) * entry(d, e)).sum::<f64>() * query(h, i, d).exp2()
                                            } else {
                                                0.0
                                            };
                                            let intra_q: f64 = (0..n)
                                                .filter(|&b| pairs(a, b).is_some())
                                                .map(|b| ds(a, b) * kv(start + b, d) * decayed(a, b, d))
                                                .sum();
                                            want_dq[at(h, i, dk, d)] = state_q + intra_q;
                                            let kept = if last(a) { (end(d) - exponent(h, i, d)).exp2() } else { 0.0 };
                                            inter_k[a * dk + d] = (0..dv).map(|e| vv(i, e) * exit[d * dv + e]).sum::<f64>() * kept;
                                            let intra_k: f64 = (0..n)
                                                .filter(|&r| pairs(r, a).is_some())
                                                .map(|r| ds(r, a) * qv(start + r, d) * decayed(r, a, d))
                                                .sum();
                                            want_dk[at(h, i, dk, d)] = inter_k[a * dk + d] + intra_k;
                                        }
                                    }
                                    // Each token's exponent's gradient: its query's term (before the update the next token's), less
                                    // its key's, the chunk's last the state's decay's too.
                                    let end_term = |d: usize| {
                                        (0..dv).map(|e| entry(d, e) * exit[d * dv + e]).sum::<f64>() * end(d).exp2() * carried
                                            + (0..n).map(|r| kv(start + r, d) * inter_k[r * dk + d]).sum::<f64>()
                                    };
                                    let term = |a: usize, d: usize| {
                                        let query_row = if before { (a + 1 < n).then_some(a + 1) } else { Some(a) };
                                        let query_term =
                                            query_row.map_or(0.0, |r| qv(start + r, d) * want_dq[at(h, start + r, dk, d)]);
                                        query_term - kv(start + a, d) * want_dk[at(h, start + a, dk, d)]
                                            + if a + 1 == n { end_term(d) } else { 0.0 }
                                    };
                                    for a in 0..n {
                                        if per_token == 1 {
                                            want_dg[at(h, start + a, 1, 0)] = ln2 * (0..dk).map(|d| term(a, d)).sum::<f64>();
                                        } else {
                                            for d in 0..dk {
                                                want_dg[at(h, start + a, dk, d)] = ln2 * term(a, d);
                                            }
                                        }
                                    }
                                    // The entering state's adjoint: its first document's reads, and the leaving one's where it
                                    // reaches it; none where the chunk starts a document.
                                    let reset = if masks[ch] & 1 == 1 { 0.0 } else { 1.0 };
                                    exit = (0..dk * dv)
                                        .map(|x| {
                                            let (d, e) = (x / dv, x % dv);
                                            let read =
                                                |a: usize| qv(start + a, d) * query(h, start + a, d).exp2() * ov(start + a, e);
                                            (exit[x] * end(d).exp2() * carried + (0..n).filter(|&a| first(a)).map(read).sum::<f64>())
                                                * reset
                                        })
                                        .collect();
                                }
                                want_dh0[h * dk * dv..][..dk * dv].copy_from_slice(&exit);
                            }

                            let near = |what: &str, got: &[f32], want: &[f64], bound: f64| {
                                assert_eq!(got.len(), want.len(), "{what}");
                                for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
                                    assert!(
                                        (f64::from(got) - want).abs() <= bound * want.abs().max(1.0),
                                        "{what}[{index}] = {got}, float64 {want}"
                                    );
                                }
                            };
                            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                                let label = format!("{sm:?} {decay:?} {readout:?} packed {packed}");
                                let mut walk = spec(RecurrenceKernelKind::ChunkBwdDqDh, readout);
                                (walk.target_sm, walk.req.has_state_out) = (sm, true);
                                let kernel = emit_recurrence_chunk_bwd_dq_dh_ptx(walk).unwrap_or_else(|e| panic!("{label}: {e:?}"));
                                let (_, [gx, gy]) = state_blocks_and_grid(&kernel, heads as u32);
                                let names = ["p_q", "p_k", "p_do", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"];
                                let buffers = vec![
                                    laid_q.clone(),
                                    laid_k.clone(),
                                    laid_do.clone(),
                                    laid_g.clone(),
                                    f32_bytes(dfinal),
                                    f32_bytes(&vec![SENTINEL; heads * chunks * dk * dv]),
                                    f32_bytes(&vec![SENTINEL; heads * dk * dv]),
                                    vec![0u8; heads * t * dv * 2],
                                ];
                                let (names, buffers) = tabled(&names, buffers);
                                let walked = launch(&kernel, [gx, gy, 1], &names, buffers, t);
                                near(&format!("{label} dH_c"), &read_f32s(&walked[5]), &want_dhc, 2e-2);
                                near(&format!("{label} dH0"), &read_f32s(&walked[6]), &want_dh0, 2e-2);
                                let narrow_dv = head_rows(&read_bf16s(&walked[7]), HEADS, t, dv);
                                near(&format!("{label} dV"), &narrow_dv, &want_dv, 2e-2);
                                // Wide `p_dv_new` (`F32`): exact unrounded tensor-core accumulators
                                // whose bf16 rounding matches narrow `dV` bit-for-bit, with identical `dH`.
                                if matches!(readout, ChunkReadout::After) {
                                    let mut wide_walk = walk;
                                    wide_walk.wide = true;
                                    let wide_kernel = emit_recurrence_chunk_bwd_dq_dh_ptx(wide_walk)
                                        .unwrap_or_else(|e| panic!("{label} wide: {e:?}"));
                                    let (_, [wgx, wgy]) = state_blocks_and_grid(&wide_kernel, heads as u32);
                                    let mut wide_bufs = walked.clone();
                                    wide_bufs[5].fill(0xff);
                                    wide_bufs[6].fill(0xff);
                                    wide_bufs[7] = vec![0u8; heads * t * dv * 4];
                                    let wide_out = launch(&wide_kernel, [wgx, wgy, 1], &names, wide_bufs, t);
                                    assert_eq!(wide_out[5], walked[5], "{label} wide dH_c");
                                    assert_eq!(wide_out[6], walked[6], "{label} wide dH0");
                                    let wide_dv = head_rows(&read_f32s(&wide_out[7]), HEADS, t, dv);
                                    near(&format!("{label} wide dV"), &wide_dv, &want_dv, 2e-2);
                                    let mut any_sub_bf16 = false;
                                    for (index, (&got, &narrow)) in wide_dv.iter().zip(narrow_dv.iter()).enumerate() {
                                        assert_eq!(bf16(f64::from(got)) as f32, narrow, "{label} wide dV[{index}]");
                                        if got.to_bits() != narrow.to_bits() {
                                            any_sub_bf16 = true;
                                        }
                                    }
                                    assert!(any_sub_bf16, "{label} wide dV lost fp32 precision");
                                }

                                // Split the values over three stripes and use the
                                // scores published by the first output CTA. A
                                // partial last chunk has no rows beyond its tokens.
                                let mut output = spec(RecurrenceKernelKind::ChunkOutput, readout);
                                output.target_sm = sm;
                                output.score_tape = true;
                                output.req.requested_value_block = 16;
                                let product = emit_recurrence_chunk_fwd_o_ptx(output).unwrap();
                                let (mut given, mut inputs) = tabled(
                                    &["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"],
                                    vec![laid_q.clone(), laid_k.clone(), laid_v.clone(), hc_bytes.clone(), laid_g.clone()],
                                );
                                given.extend(["p_out", "p_scores"]);
                                inputs.extend([vec![0; heads * t * dv * 2], vec![0xff; heads * t * c * 2]]);
                                let mut projected = launch(&product, [chunks as u32, heads as u32, 3], &given, inputs, t);
                                walk.score_tape = true;
                                walk.req.requested_value_block = 16;
                                let shared = emit_recurrence_chunk_bwd_dq_dh_ptx(walk).unwrap();
                                let mut placed = names;
                                placed.push("p_scores");
                                let mut operands = walked.clone();
                                for bytes in &mut operands[5..8] {
                                    bytes.fill(0xff);
                                }
                                operands.push(projected.pop().unwrap());
                                let (_, [sgx, sgy]) = state_blocks_and_grid(&shared, heads as u32);
                                let reused = launch(&shared, [sgx, sgy, 1], &placed, operands, t);
                                near(&format!("{label} shared dH_c"), &read_f32s(&reused[5]), &want_dhc, 2e-2);
                                near(&format!("{label} shared dH0"), &read_f32s(&reused[6]), &want_dh0, 2e-2);
                                near(&format!("{label} shared dV"), &head_rows(&read_bf16s(&reused[7]), HEADS, t, dv), &want_dv, 2e-2);

                                let mut keyed = spec(RecurrenceKernelKind::ChunkBwdWyKey, readout);
                                keyed.target_sm = sm;
                                let kernel =
                                    emit_recurrence_chunk_bwd_wy_key_ptx(keyed).unwrap_or_else(|e| panic!("{label}: {e:?}"));
                                let names =
                                    ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g", "p_dq", "p_dk", "p_dg"];
                                let buffers = vec![
                                    laid_q.clone(),
                                    laid_k.clone(),
                                    laid_v.clone(),
                                    laid_do.clone(),
                                    hc_bytes.clone(),
                                    walked[5].clone(),
                                    laid_g.clone(),
                                    vec![0u8; heads * t * dk * 2],
                                    vec![0u8; heads * t * dk * 2],
                                    vec![0u8; heads * t * per_token * 4],
                                ];
                                let (names, buffers) = tabled(&names, buffers);
                                let pulled = launch(&kernel, [chunks as u32, heads as u32, 1], &names, buffers, t);
                                near(&format!("{label} dQ"), &head_rows(&read_bf16s(&pulled[7]), HEADS, t, dk), &want_dq, 2e-2);
                                near(&format!("{label} dK"), &head_rows(&read_bf16s(&pulled[8]), HEADS, t, dk), &want_dk, 2e-2);
                                let dg = head_rows(&read_f32s(&pulled[9]), HEADS, t, per_token);
                                near(&format!("{label} dG"), &dg, &want_dg, 3e-2);
                            }
                        }
                    }));
                }
            }
            for h in handles {
                h.join().expect("a_chunks_readouts worker panicked");
            }
        });
    }

    /// Token `a`'s cumulative exponent of key dimension `d` of `g`, `[n, gw]`: a head's (`gw` one) or the dimension's
    /// own.
    fn exponent(g: &[f64], gw: usize, a: usize, d: usize) -> f64 {
        g[a * gw + if gw == 1 { 0 } else { d }]
    }

    /// A chunk's WY form in float64 (`W = T diag(beta) R 2^g`, `U = T diag(beta) V`, `T = (I + M)^-1`, `M[i, j] =
    /// beta_i sum_d R[i, d] K[j, d] 2^(g[i, d] - g[j, d])`, `R` the correction's reads, the keys where it reads
    /// them), a chunk at a time of `n` tokens of one head, the decays `[n, gw]` a head's (`gw` one) or a key
    /// dimension's: `(w [n, dk], u [n, dv], T)`.
    #[allow(clippy::too_many_arguments)]
    fn wy64(
        k: &[f64], r: &[f64], v: &[f64], beta: &[f64], g: &[f64], gw: usize, n: usize, dk: usize, dv: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let e = |a: usize, d: usize| exponent(g, gw, a, d);
        let mut inv = vec![0.0f64; n * n];
        for i in 0..n {
            inv[i * n + i] = 1.0;
            for j in 0..i {
                let m = |a: usize, b: usize| {
                    beta[a] * (0..dk).map(|d| r[a * dk + d] * k[b * dk + d] * (e(a, d) - e(b, d)).exp2()).sum::<f64>()
                };
                inv[i * n + j] = -(m(i, j) + (j + 1..i).map(|l| m(i, l) * inv[l * n + j]).sum::<f64>());
            }
        }
        let mut w = vec![0.0f64; n * dk];
        let mut u = vec![0.0f64; n * dv];
        for i in 0..n {
            for j in 0..=i {
                let t = inv[i * n + j];
                for d in 0..dk {
                    w[i * dk + d] += t * beta[j] * r[j * dk + d] * e(j, d).exp2();
                }
                for e in 0..dv {
                    u[i * dv + e] += t * beta[j] * v[j * dv + e];
                }
            }
        }
        (w, u, inv)
    }

    /// A chunk's WY gradients in float64: `(dk, dr, dv, dbeta, dg [n, gw])`.
    type WyGrads = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

    /// The WY form's gradients in float64 of `<dW, W> + <dU, U>` over one chunk, the decays `[n, gw]` and the reads
    /// `r` (`wy64`): `(dk, dr, dv, dbeta, dg [n, gw])`, the keys' through `M`'s columns alone (the keys' whole the sum
    /// of both where the reads are the keys).
    #[allow(clippy::too_many_arguments)]
    fn wy64_grad(
        k: &[f64], r: &[f64], v: &[f64], beta: &[f64], g: &[f64], gw: usize, dw: &[f64], du: &[f64], n: usize,
        dk: usize, dv: usize,
    ) -> WyGrads {
        let (_, _, t) = wy64(k, r, v, beta, g, gw, n, dk, dv);
        let e = |a: usize, d: usize| exponent(g, gw, a, d);
        // A token's exponent's gradient's place, its key dimension's or the head's.
        let at = |a: usize, d: usize| a * gw + if gw == 1 { 0 } else { d };
        let kb = |j: usize, d: usize| beta[j] * r[j * dk + d] * e(j, d).exp2();
        let vb = |j: usize, e: usize| beta[j] * v[j * dv + e];
        let (mut gk, mut gr, mut gv, mut gb, mut gg) =
            (vec![0.0; n * dk], vec![0.0; n * dk], vec![0.0; n * dv], vec![0.0; n], vec![0.0; n * gw]);
        // Through `RB` and `VB`: `dRB = T^T dW`, `dVB = T^T dU`.
        for j in 0..n {
            for d in 0..dk {
                let dkb: f64 = (j..n).map(|i| t[i * n + j] * dw[i * dk + d]).sum();
                gr[j * dk + d] += dkb * beta[j] * e(j, d).exp2();
                gb[j] += dkb * r[j * dk + d] * e(j, d).exp2();
                gg[at(j, d)] += dkb * kb(j, d) * std::f64::consts::LN_2;
            }
            for e in 0..dv {
                let dvb: f64 = (j..n).map(|i| t[i * n + j] * du[i * dv + e]).sum();
                gv[j * dv + e] += dvb * beta[j];
                gb[j] += dvb * v[j * dv + e];
            }
        }
        // Through `T`: `dT = dW KB^T + dU VB^T`, `dM = -T^T dT T^T` below the diagonal.
        let mut dt = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                dt[a * n + b] = (0..dk).map(|d| dw[a * dk + d] * kb(b, d)).sum::<f64>()
                    + (0..dv).map(|e| du[a * dv + e] * vb(b, e)).sum::<f64>();
            }
        }
        let mut x = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                x[a * n + b] = (0..n).map(|l| dt[a * n + l] * t[b * n + l]).sum();
            }
        }
        for i in 0..n {
            for j in 0..i {
                let dm = -(0..n).map(|l| t[l * n + i] * x[l * n + j]).sum::<f64>();
                for d in 0..dk {
                    let fall = (e(i, d) - e(j, d)).exp2();
                    let term = r[i * dk + d] * k[j * dk + d] * fall;
                    gb[i] += dm * term;
                    gg[at(i, d)] += dm * beta[i] * term * std::f64::consts::LN_2;
                    gg[at(j, d)] -= dm * beta[i] * term * std::f64::consts::LN_2;
                    gr[i * dk + d] += dm * beta[i] * fall * k[j * dk + d];
                    gk[j * dk + d] += dm * beta[i] * fall * r[i * dk + d];
                }
            }
        }
        (gk, gr, gv, gb, gg)
    }

    /// The float64 WY gradient checked against central differences of `<dW, W> + <dU, U>` at a few coordinates,
    /// then a chunk's WY backward on every family against it: two heads over 100 tokens (a chunk and a tail of 36),
    /// keys of 32, values of 48, each chunk's cumulative decays a head's, a key dimension's or none, the correction
    /// reading the keys or reads of its own, `T` the WY launch's own; each gradient within the bf16 rounding the
    /// launch's tensor cores read, relative to its largest entry. Each over its tokens in turn, then packed documents
    /// starting within its chunks (`DOCUMENTS`): each document its own WY form, `W`'s gradient past a chunk's first
    /// document reaching nothing.
    #[test]
    fn a_chunks_wy_backward_matches_float64_on_every_family() {
        let (heads, t, dk, dv) = (ROWS, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let nc = t.div_ceil(c);
        let mut state = 0xbb67_ae85u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let keys = unit_keys(&mut draw, t, dk);
        let k = value_rows(&keys, t, dk);
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        let dw: Vec<f32> = (0..heads * t * dk).map(|_| bf16(draw() - 0.5) as f32).collect();
        let du: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() - 0.5) as f32).collect();
        let read_heads = unit_keys(&mut draw, t, dk);
        let r = value_rows(&read_heads, t, dk);
        let kinds = [(DecayKind::None, 0), (DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)];
        for ((decay, per_token), reads) in kinds.into_iter().flat_map(|kind| [(kind, false), (kind, true)]) {
            let decays = per_token > 0;
            // The reference's exponents a token, `[t, gw]`: none of a decay of none.
            let gw = per_token.max(1);
            let mut g = vec![0.0f32; heads * t * gw];
            for h in 0..heads {
                for d in 0..per_token {
                    let mut sum = 0.0f32;
                    for i in 0..t {
                        if i % c == 0 {
                            sum = 0.0;
                        }
                        sum -= (0.02 + 0.1 * draw()) as f32;
                        g[(h * t + i) * gw + d] = sum;
                    }
                }
            }
            // Its tokens in turn, then packed documents starting within its chunks (`DOCUMENTS`).
            for packed in [false, true] {
                let (table, masks) = layout_table(t, packed);
                let chunks = masks.len();
                if packed {
                    packed_decay(&mut g, t, per_token);
                }
                // Float64 gradients a chunk's document at a time (each its own WY form, `W` past the chunk's first
                // zero, so its gradient none), the first checked against central differences.
                let wide = |x: &[f32]| x.iter().map(|&y| f64::from(y)).collect::<Vec<f64>>();
                let (k64, v64, b64, g64, dw64, du64) = (wide(&k), wide(&v), wide(&beta), wide(&g), wide(&dw), wide(&du));
                let r64 = wide(if reads { &r } else { &k });
                let (mut want_dk, mut want_dr, mut want_dv, mut want_db, mut want_dg) = (
                    vec![0.0; heads * t * dk],
                    vec![0.0; heads * t * dk],
                    vec![0.0; heads * t * dv],
                    vec![0.0; heads * t],
                    vec![0.0; heads * t * gw],
                );
                for h in 0..heads {
                    // Each chunk's documents in turn, from each one's first row.
                    let pieces = (0..nc).flat_map(|chunk| {
                        let (rows, document) = (c.min(t - chunk * c), row_documents(masks[chunk]));
                        (0..rows).filter(|&r| r == 0 || document[r] != document[r - 1]).map(|r| {
                            let n = (r..rows).find(|&s| document[s] != document[r]).unwrap_or(rows) - r;
                            (chunk, r, n, document[r] == 0)
                        }).collect::<Vec<_>>()
                    });
                    for (chunk, row, n, first) in pieces {
                        let start = h * t + chunk * c + row;
                        let span = |x: &[f64], width: usize| x[start * width..(start + n) * width].to_vec();
                        let (kc, vc, bc, gc, duc) = (span(&k64, dk), span(&v64, dv), span(&b64, 1), span(&g64, gw), span(&du64, dv));
                        let dwc = if first { span(&dw64, dk) } else { vec![0.0; n * dk] };
                        let rc = span(&r64, dk);
                        let (gk, gr, gv, gb, gg) = wy64_grad(&kc, &rc, &vc, &bc, &gc, gw, &dwc, &duc, n, dk, dv);
                        // The keys' gradient whole where the reads are the keys, else the keys' and the reads' apart.
                        let keys: Vec<f64> = if reads { gk } else { gk.iter().zip(&gr).map(|(a, b)| a + b).collect() };
                        if !packed && h == 0 && chunk == 0 {
                            // Perturbing the keys perturbs the reads too where they are the keys.
                            let loss = |kc: &[f64], vc: &[f64], bc: &[f64], gc: &[f64], rc: &[f64]| {
                                let (w, u, _) = wy64(kc, if reads { rc } else { kc }, vc, bc, gc, gw, n, dk, dv);
                                w.iter().zip(&dwc).map(|(a, b)| a * b).sum::<f64>() + u.iter().zip(&duc).map(|(a, b)| a * b).sum::<f64>()
                            };
                            let step = 1e-6;
                            let central = |which: usize, at: usize| {
                                let mut parts = [kc.clone(), vc.clone(), bc.clone(), gc.clone(), rc.clone()];
                                parts[which][at] += step;
                                let up = loss(&parts[0], &parts[1], &parts[2], &parts[3], &parts[4]);
                                parts[which][at] -= 2.0 * step;
                                let down = loss(&parts[0], &parts[1], &parts[2], &parts[3], &parts[4]);
                                (up - down) / (2.0 * step)
                            };
                            for (which, at, analytic) in [(0, 7, keys[7]), (0, 40 * dk + 3, keys[40 * dk + 3]), (1, 11, gv[11]), (2, 5, gb[5]), (2, 50, gb[50]), (3, 9, gg[9]), (3, 60, gg[60]), (4, 7, gr[7]), (4, 40 * dk + 3, gr[40 * dk + 3])] {
                                if (which == 3 && !decays) || (which == 4 && !reads) {
                                    continue;
                                }
                                let numeric = central(which, at);
                                assert!((numeric - analytic).abs() <= 1e-5 * numeric.abs().max(1.0), "{decay:?} part {which}[{at}]: {analytic} vs {numeric}");
                            }
                        }
                        want_dk[start * dk..][..n * dk].copy_from_slice(&keys);
                        want_dr[start * dk..][..n * dk].copy_from_slice(&gr);
                        want_dv[start * dv..][..n * dv].copy_from_slice(&gv);
                        want_db[start..][..n].copy_from_slice(&gb);
                        want_dg[start * gw..][..n * gw].copy_from_slice(&gg);
                    }
                }

                let gates: Vec<Vec<u8>> = if decays { vec![f32_bytes(&tokens(&g, HEADS, t, gw))] } else { Vec::new() };
                let operands = vec![
                    bf16_bytes(&tokens(&keys, KEY_HEADS, t, dk)),
                    bf16_bytes(&tokens(&v, HEADS, t, dv)),
                    f32_bytes(&tokens(&beta, HEADS, t, 1)),
                ];
                let spec = |kind: RecurrenceKernelKind, sm: TargetSm| {
                    let mut spec = wu_spec(sm, decay, t as u32, dk as u32, dv as u32);
                    spec.req.kind = kind;
                    spec.reads = reads;
                    if packed {
                        spec.requested_chunks = chunks as u32;
                    }
                    spec
                };
                // The layout's table, after the launches' operands where it has one.
                let tables: Vec<Vec<u8>> = if packed { vec![table.clone()] } else { Vec::new() };
                let read_operand: Vec<Vec<u8>> =
                    if reads { vec![bf16_bytes(&tokens(&read_heads, KEY_HEADS, t, dk))] } else { Vec::new() };
                let wu = emit_recurrence_chunk_fwd_wu_ptx(spec(RecurrenceKernelKind::ChunkIntra, TargetSm::Sm80)).unwrap();
                let mut buffers = operands.clone();
                buffers.extend(gates.clone());
                buffers.extend(read_operand.clone());
                buffers.extend(tables.clone());
                buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
                let mut names = vec!["p_k", "p_v", "p_beta"];
                if decays {
                    names.push("p_g");
                }
                if reads {
                    names.push("p_r");
                }
                if packed {
                    names.push("p_chunks");
                }
                names.extend(["p_w", "p_u", "p_a"]);
                let ran = launch(&wu, [chunks as u32, heads as u32, 1], &names, buffers, t);
                let a = ran[ran.len() - 1].clone();
                for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                    let kernel = emit_recurrence_chunk_wu_bwd_ptx(spec(RecurrenceKernelKind::ChunkIntra, sm))
                        .unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                    let mut buffers = operands.clone();
                    buffers.extend(gates.clone());
                    buffers.extend(read_operand.clone());
                    let laid_dw = bf16_bytes(&tokens(&dw, HEADS, t, dk));
                    let laid_du = bf16_bytes(&tokens(&du, HEADS, t, dv));
                    buffers.extend([a.clone(), laid_dw, laid_du]);
                    buffers.extend(tables.clone());
                    buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * 4]]);
                    let mut names = vec!["p_k", "p_v", "p_beta"];
                    if decays {
                        names.push("p_g");
                    }
                    if reads {
                        names.push("p_r");
                    }
                    names.extend(["p_a", "p_dw", "p_du"]);
                    if packed {
                        names.push("p_chunks");
                    }
                    names.extend(["p_dk", "p_dv", "p_dbeta"]);
                    if decays {
                        names.push("p_dg");
                        buffers.push(vec![0u8; heads * t * gw * 4]);
                    }
                    if reads {
                        names.push("p_dr");
                        buffers.push(vec![0u8; heads * t * dk * 2]);
                    }
                    let ran = launch(&kernel, [chunks as u32, heads as u32, 1], &names, buffers, t);
                    let at = names.iter().position(|&name| name == "p_dk").unwrap();
                    // The keys' gradient a value head's, as the reference forms it from each value row's keys.
                    let mut results = vec![
                        ("dK", head_rows(&read_bf16s(&ran[at]), HEADS, t, dk), &want_dk),
                        ("dV", head_rows(&read_bf16s(&ran[at + 1]), HEADS, t, dv), &want_dv),
                        ("dbeta", head_rows(&read_f32s(&ran[at + 2]), HEADS, t, 1), &want_db),
                    ];
                    if decays {
                        results.push(("dg", head_rows(&read_f32s(&ran[at + 3]), HEADS, t, gw), &want_dg));
                    }
                    if reads {
                        let read = names.iter().position(|&name| name == "p_dr").unwrap();
                        results.push(("dR", head_rows(&read_bf16s(&ran[read]), HEADS, t, dk), &want_dr));
                    }
                    for (name, got, want) in results {
                        let scale = want.iter().fold(1.0f64, |m, x| m.max(x.abs()));
                        for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                            assert!(
                                (f64::from(got) - want).abs() <= 3e-2 * scale,
                                "{sm:?} {decay:?} reads {reads} packed {packed} {name}[{index}] = {got}, float64 {want} \
                                 (largest {scale})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// FP32 (TF32 default via `mma.sync.m16n8k8`) chunked linear recurrence across every NVIDIA SM
    /// (`sm_80..sm_120a`), including 99 KiB SMEM key-streamed `Dk=256` on `sm_86`/`sm_89`/`sm_120a`:
    /// admits all 12 production SSD `(Dv, Dk, Hk, Hv)` geometries with zero declines and matches
    /// float64 end-to-end across `ChunkFwdH`, `ChunkFwdO`, `ChunkBwdDqDh`, and `ChunkBwdWyKey`.
    #[test]
    fn fp32_linear_chunks_match_float64_and_admit_all_ssd_shapes() {
        let all_sms = [
            TargetSm::Sm80,
            TargetSm::Sm86,
            TargetSm::Sm89,
            TargetSm::Sm90a,
            TargetSm::Sm100a,
            TargetSm::Sm103a,
            TargetSm::Sm120a,
        ];
        // All 12 `(value_dim, key_dim, key_heads, value_heads)` geometries from the SSD planner sweep.
        let shapes = [
            (64u32, 128u32, 1u32, 24u32),
            (64, 128, 1, 64),
            (64, 64, 1, 32),
            (64, 128, 8, 64),
            (64, 256, 1, 128),
            (128, 128, 4, 32),
            (80, 128, 1, 16),
            (32, 16, 1, 8),
            (16, 16, 1, 2),
            (128, 256, 1, 8),
            (256, 64, 1, 8),
            (96, 48, 2, 12),
        ];
        for sm in all_sms {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for (dv, dk, hk, hv) in shapes {
                for (packed, wide) in [(false, false), (true, true)] {
                    let mk = |kind| {
                        let mut s = wu_spec(sm, DecayKind::PerHead, 100, dk, dv);
                        s.io_dtype = ReductionIoDType::F32;
                        s.requested_key_heads = hk;
                        s.requested_chunks = if packed { 2 } else { 0 };
                        s.gated = matches!(kind, RecurrenceKernelKind::ChunkState);
                        s.wide = matches!(
                            kind,
                            RecurrenceKernelKind::ChunkOutput | RecurrenceKernelKind::ChunkBwdDqDh
                        ) && wide;
                        s.req = RecurrencePlanRequest {
                            kind,
                            dtype: MmaDType::Tf32,
                            delta_rule: false,
                            batch: 2,
                            num_heads: hv,
                            has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                            has_state_out: matches!(
                                kind,
                                RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh
                            ),
                            ..s.req
                        };
                        s
                    };
                    plan_recurrence_chunk_fwd_h_with_facts(mk(RecurrenceKernelKind::ChunkState), facts)
                        .unwrap_or_else(|e| panic!("H declined {sm:?} dk={dk} dv={dv} packed={packed}: {e:?}"));
                    plan_recurrence_chunk_fwd_o_with_facts(mk(RecurrenceKernelKind::ChunkOutput), facts)
                        .unwrap_or_else(|e| panic!("O declined {sm:?} dk={dk} dv={dv} packed={packed}: {e:?}"));
                    plan_recurrence_chunk_bwd_dq_dh_with_facts(mk(RecurrenceKernelKind::ChunkBwdDqDh), facts)
                        .unwrap_or_else(|e| panic!("DqDh declined {sm:?} dk={dk} dv={dv} packed={packed}: {e:?}"));
                    plan_recurrence_chunk_bwd_wy_key_with_facts(mk(RecurrenceKernelKind::ChunkBwdWyKey), facts)
                        .unwrap_or_else(|e| panic!("WyKey declined {sm:?} dk={dk} dv={dv} packed={packed}: {e:?}"));
                }
            }
        }

        // Derived resource-selection contracts on Hopper `sm_90a`:
        // 1. TF32 `ChunkBwdWyKey` `Dk=128, Dv=32` keeps whole keys (`key_dim == 128`, 16 held words <= budget).
        // 2. Invalid/unsupported `ChunkBwdWyKey` requests return their real error, never `SmemBudgetExceeded`.
        // 3. Non-striped TF32 `ChunkBwdDqDh` admits pinned `requested_value_block = 128` at `Dk=64, Dv=128`.
        {
            let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
            let base_req = |kind, dtype, decay, dk, dv, vb| RecurrencePlanRequest {
                kind,
                dtype,
                delta_rule: false,
                batch: 1,
                num_heads: 4,
                requested_value_block: vb,
                ..wu_spec(TargetSm::Sm90a, decay, 128, dk, dv).req
            };
            let whole_wy = super::super::select_recurrence_tile(
                base_req(RecurrenceKernelKind::ChunkBwdWyKey, MmaDType::Tf32, DecayKind::PerHead, 128, 32, 0),
                h100,
            ).unwrap();
            assert_eq!((whole_wy.key_dim, whole_wy.value_block), (128, 32));
            assert_eq!(
                super::super::select_recurrence_tile(
                    base_req(RecurrenceKernelKind::ChunkBwdWyKey, MmaDType::Tf32, DecayKind::PerKeyDim, 128, 64, 0),
                    h100,
                ).unwrap_err(),
                RecurrencePlanError::UnsupportedDTypeOnTarget,
            );
            assert_eq!(
                super::super::select_recurrence_tile(
                    base_req(RecurrenceKernelKind::ChunkBwdWyKey, MmaDType::F8E4M3, DecayKind::PerHead, 128, 64, 0),
                    h100,
                ).unwrap_err(),
                RecurrencePlanError::UnsupportedDTypeOnTarget,
            );
            let mut zero_heads = base_req(RecurrenceKernelKind::ChunkBwdWyKey, MmaDType::Tf32, DecayKind::PerHead, 128, 64, 0);
            zero_heads.num_heads = 0;
            assert_eq!(super::super::select_recurrence_tile(zero_heads, h100).unwrap_err(), RecurrencePlanError::InvalidDimensions);
            let bv128 = super::super::select_recurrence_tile(
                base_req(RecurrenceKernelKind::ChunkBwdDqDh, MmaDType::Tf32, DecayKind::PerHead, 64, 128, 128),
                h100,
            ).unwrap();
            assert_eq!((bv128.key_dim, bv128.value_block), (64, 128));
        }

        // End-to-end executed float64 numerical verification across normal (`Dk=48, Dv=32`),
        // Hopper `sm_90a`, Blackwell `sm_103a`, 99 KiB SMEM key-streamed `Dk=256, Dv=64` on `sm_89`,
        // and Hopper `sm_90a` striped shared-memory carry (`Dk=256, Dv=64, bv=64`).
        let mut seed = 0x51a7_9b23u32;
        let mut draw = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f64::from(seed) / f64::from(u32::MAX)
        };
        let c = CHUNK as usize;
        let ln2 = std::f64::consts::LN_2;
        for &(sm, dk, dv, t, packed, gated, bwd_vb, accurate) in &[
            (TargetSm::Sm80, 48usize, 32usize, 100usize, false, true, 0u32, false),
            (TargetSm::Sm80, 48, 32, 100, false, true, 0, true),
            (TargetSm::Sm90a, 32, 48, 100, true, false, 0, false),
            (TargetSm::Sm90a, 32, 48, 100, true, false, 0, true),
            (TargetSm::Sm103a, 64, 64, 80, false, true, 0, false),
            (TargetSm::Sm103a, 64, 64, 80, false, true, 0, true),
            (TargetSm::Sm89, 256, 64, 72, false, false, 0, false),
            (TargetSm::Sm89, 256, 64, 72, false, false, 0, true),
            (TargetSm::Sm90a, 256, 64, 72, false, false, 64, false),
            (TargetSm::Sm90a, 256, 64, 72, false, false, 64, true),
        ] {
            let (heads, key_heads) = (ROWS, BATCH * KEY_HEADS);
            let (table, masks) = layout_table(t, packed);
            let chunks = masks.len();
            let nc = t.div_ceil(c);
            let q_k: Vec<f32> = (0..key_heads * t * dk).map(|_| ((draw() - 0.5) * 0.5) as f32).collect();
            let k_k: Vec<f32> = (0..key_heads * t * dk).map(|_| ((draw() - 0.5) * 0.5) as f32).collect();
            let (q, k) = (value_rows(&q_k, t, dk), value_rows(&k_k, t, dk));
            let v: Vec<f32> = (0..heads * t * dv).map(|_| ((draw() - 0.5) * 0.5) as f32).collect();
            let dout: Vec<f32> = (0..heads * t * dv).map(|_| ((draw() - 0.5) * 0.5) as f32).collect();
            let g = chunk_decays(heads, t, c, 1, &mut draw);
            let beta: Vec<f32> = (0..heads * t).map(|_| (0.2 + 0.6 * draw()) as f32).collect();
            let h0: Vec<f32> = (0..heads * dk * dv).map(|_| ((draw() - 0.5) * 0.25) as f32).collect();
            let dfinal: Vec<f32> = (0..heads * dk * dv).map(|_| ((draw() - 0.5) * 0.25) as f32).collect();

            let laid_q = f32_bytes(&tokens(&q_k, KEY_HEADS, t, dk));
            let laid_k = f32_bytes(&tokens(&k_k, KEY_HEADS, t, dk));
            let laid_v = f32_bytes(&tokens(&v, HEADS, t, dv));
            let laid_do = f32_bytes(&tokens(&dout, HEADS, t, dv));
            let laid_g = f32_bytes(&tokens(&g, HEADS, t, 1));
            let laid_beta = f32_bytes(&tokens(&beta, HEADS, t, 1));
            let mk_spec = |kind: RecurrenceKernelKind| {
                let mut s = wu_spec(sm, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
                s.io_dtype = ReductionIoDType::F32;
                s.requested_key_heads = KEY_HEADS as u32;
                s.requested_chunks = if packed { chunks as u32 } else { 0 };
                s.gated = matches!(kind, RecurrenceKernelKind::ChunkState) && gated;
                s.req = RecurrencePlanRequest {
                    kind,
                    dtype: MmaDType::Tf32,
                    delta_rule: false,
                    has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                    has_state_out: matches!(
                        kind,
                        RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh
                    ),
                    accurate,
                    requested_value_block: if matches!(kind, RecurrenceKernelKind::ChunkBwdDqDh) { bwd_vb } else { 0 },
                    ..s.req
                };
                s
            };
            let tabled = |names: &[&'static str], mut buffers: Vec<Vec<u8>>| {
                let mut names = names.to_vec();
                if packed {
                    names.push("p_chunks");
                    buffers.push(table.clone());
                }
                (names, buffers)
            };

            // 1. ChunkFwdH
            let h_kern = emit_recurrence_chunk_fwd_h_ptx(mk_spec(RecurrenceKernelKind::ChunkState)).unwrap();
            let (_, [gx, gy]) = state_blocks_and_grid(&h_kern, heads as u32);
            let mut h_names = vec!["p_k", "p_u"];
            let mut h_bufs = vec![laid_k.clone(), laid_v.clone()];
            if gated {
                h_names.push("p_beta");
                h_bufs.push(laid_beta.clone());
            }
            h_names.extend(["p_g", "p_h0"]);
            h_bufs.extend([laid_g.clone(), f32_bytes(&h0)]);
            let (mut h_names, mut h_bufs) = tabled(&h_names, h_bufs);
            let hc_idx = h_names.len();
            h_names.extend(["p_h_chunks", "p_h_final"]);
            h_bufs.extend([vec![0u8; heads * chunks * dk * dv * 4], vec![0u8; heads * dk * dv * 4]]);
            let h_ran = launch(&h_kern, [gx, gy, 1], &h_names, h_bufs, t);
            let hc_bytes = h_ran[hc_idx].clone();
            let got_hc = read_f32s(&hc_bytes);
            let got_hf = read_f32s(&h_ran[hc_idx + 1]);

            // Float64 reference for ChunkFwdH + ChunkFwdO (using scaled v_eff = v * beta when gated).
            let v_eff: Vec<f32> = (0..heads * t * dv)
                .map(|idx| {
                    let tok = idx / dv;
                    if gated { v[idx] * beta[tok] } else { v[idx] }
                })
                .collect();
            let laid_veff = f32_bytes(&tokens(&v_eff, HEADS, t, dv));
            let mut want_hc = vec![0.0f64; heads * chunks * dk * dv];
            let mut want_hf = vec![0.0f64; heads * dk * dv];
            let mut want_o = vec![0.0f64; heads * t * dv];
            for h in 0..heads {
                let mut hs: Vec<f64> = h0[h * dk * dv..(h + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
                for ch in 0..nc {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    if masks[ch] & 1 != 0 {
                        hs.fill(0.0);
                    }
                    want_hc[(h * chunks + ch) * dk * dv..][..dk * dv].copy_from_slice(&hs);
                    let document = row_documents(masks[ch]);
                    let end = f64::from(g[h * t + start + n - 1]);
                    for a in 0..n {
                        let i = start + a;
                        let gi = f64::from(g[h * t + i]);
                        let entered = if document[a] == 0 { 1.0 } else { 0.0 };
                        for e in 0..dv {
                            let inter: f64 = (0..dk)
                                .map(|d| f64::from(q[(h * t + i) * dk + d]) * gi.exp2() * entered * hs[d * dv + e])
                                .sum();
                            let intra: f64 = (0..=a)
                                .filter(|&b| document[b] == document[a])
                                .map(|b| {
                                    let j = start + b;
                                    let gj = f64::from(g[h * t + j]);
                                    let dot: f64 = (0..dk)
                                        .map(|d| f64::from(q[(h * t + i) * dk + d]) * f64::from(k[(h * t + j) * dk + d]))
                                        .sum();
                                    dot * (gi - gj).exp2() * f64::from(v_eff[(h * t + j) * dv + e])
                                })
                                .sum();
                            want_o[(h * t + i) * dv + e] = inter + intra;
                        }
                    }
                    let carried = if masks[ch] & !1 == 0 { end.exp2() } else { 0.0 };
                    for d in 0..dk {
                        for e in 0..dv {
                            let mut acc = carried * hs[d * dv + e];
                            for a in 0..n {
                                if document[a] == document[n - 1] {
                                    let i = start + a;
                                    let gi = f64::from(g[h * t + i]);
                                    let w = (end - gi).exp2() * if gated { f64::from(beta[h * t + i]) } else { 1.0 };
                                    acc += f64::from(k[(h * t + i) * dk + d]) * w * f64::from(v[(h * t + i) * dv + e]);
                                }
                            }
                            hs[d * dv + e] = acc;
                        }
                    }
                }
                want_hf[h * dk * dv..(h + 1) * dk * dv].copy_from_slice(&hs);
            }

            // 2. ChunkFwdO
            let o_kern = emit_recurrence_chunk_fwd_o_ptx(mk_spec(RecurrenceKernelKind::ChunkOutput)).unwrap();
            let o_bv = o_kern.formal_abi.grid_rules[2];
            let GridDimRule::Fixed(o_vblocks) = o_bv else { panic!("expected fixed vblocks") };
            let (mut o_names, mut o_bufs) = tabled(
                &["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"],
                vec![laid_q.clone(), laid_k.clone(), laid_veff.clone(), hc_bytes.clone(), laid_g.clone()],
            );
            let o_idx = o_names.len();
            o_names.push("p_out");
            o_bufs.push(vec![0u8; heads * t * dv * 4]);
            let o_ran = launch(&o_kern, [chunks as u32, heads as u32, o_vblocks], &o_names, o_bufs, t);
            let got_o = head_rows(&read_f32s(&o_ran[o_idx]), HEADS, t, dv);

            // 3. ChunkBwdDqDh + ChunkBwdWyKey (over `v_eff`)
            let dqdh_spec = mk_spec(RecurrenceKernelKind::ChunkBwdDqDh);
            let dqdh_kern = emit_recurrence_chunk_bwd_dq_dh_ptx(dqdh_spec).unwrap();
            let (_, [bgx, bgy]) = state_blocks_and_grid(&dqdh_kern, heads as u32);
            if bwd_vb == 64 && dk == 256 {
                let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
                assert_eq!(
                    super::super::plan::plan_chunk_bwd_dq_dh(dqdh_spec.req, facts, false).unwrap_err(),
                    RecurrencePlanError::SmemBudgetExceeded,
                    "expected Sm90a Dk=256 bv=64 to force striped key mode"
                );
                let lay = super::super::plan::resident_backward_tiles_mode(
                    dqdh_spec.req, facts, false, CHUNK, bwd_vb, true,
                ).unwrap();
                assert!(lay.dh_f32_off < lay.dh_16_off, "expected shared-memory carry at Dk=256 bv=64");
                // Pinned shared-carry witness: Q=dO=0, K=dH_final=1, g=0 => dV = Dk (256.0)
                // across all 4 stripes without Carry::update clobbering K·dH.
                let pin_bufs = vec![
                    vec![0u8; key_heads * t * dk * 4],
                    f32_bytes(&vec![1.0f32; key_heads * t * dk]),
                    vec![0u8; heads * t * dv * 4],
                    vec![0u8; heads * t * 4],
                    f32_bytes(&vec![1.0f32; heads * dk * dv]),
                    vec![0u8; heads * chunks * dk * dv * 4],
                    vec![0u8; heads * dk * dv * 4],
                    vec![0u8; heads * t * dv * 4],
                ];
                let pin_ran = launch(
                    &dqdh_kern, [bgx, bgy, 1],
                    &["p_q", "p_k", "p_do", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"],
                    pin_bufs, t,
                );
                for (idx, val) in read_f32s(&pin_ran[7]).into_iter().enumerate() {
                    assert!(
                        (val - dk as f32).abs() <= 1e-3,
                        "shared-carry striped K·dH witness dV[{idx}] = {val}, expected {dk}"
                    );
                }
            }
            let (mut d_names, mut d_bufs) = tabled(
                &["p_q", "p_k", "p_do", "p_g", "p_dh_final"],
                vec![laid_q.clone(), laid_k.clone(), laid_do.clone(), laid_g.clone(), f32_bytes(&dfinal)],
            );
            let dhc_idx = d_names.len();
            d_names.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
            d_bufs.extend([
                vec![0u8; heads * chunks * dk * dv * 4],
                vec![0u8; heads * dk * dv * 4],
                vec![0u8; heads * t * dv * 4],
            ]);
            let d_ran = launch(&dqdh_kern, [bgx, bgy, 1], &d_names, d_bufs, t);
            let dhc_bytes = d_ran[dhc_idx].clone();
            let got_dhc = read_f32s(&dhc_bytes);
            let got_dh0 = read_f32s(&d_ran[dhc_idx + 1]);
            let got_dv = head_rows(&read_f32s(&d_ran[dhc_idx + 2]), HEADS, t, dv);

            let wy_kern = emit_recurrence_chunk_bwd_wy_key_ptx(mk_spec(RecurrenceKernelKind::ChunkBwdWyKey)).unwrap();
            let (mut w_names, mut w_bufs) = tabled(
                &["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g"],
                vec![laid_q, laid_k, laid_veff, laid_do, hc_bytes, dhc_bytes, laid_g],
            );
            let dq_idx = w_names.len();
            w_names.extend(["p_dq", "p_dk", "p_dg"]);
            w_bufs.extend([vec![0u8; heads * t * dk * 4], vec![0u8; heads * t * dk * 4], vec![0u8; heads * t * 4]]);
            let w_ran = launch(&wy_kern, [chunks as u32, heads as u32, 1], &w_names, w_bufs, t);
            let got_dq = head_rows(&read_f32s(&w_ran[dq_idx]), HEADS, t, dk);
            let got_dk = head_rows(&read_f32s(&w_ran[dq_idx + 1]), HEADS, t, dk);
            let got_dg = head_rows(&read_f32s(&w_ran[dq_idx + 2]), HEADS, t, 1);

            // Float64 backward reference
            let mut want_dhc = vec![0.0f64; heads * chunks * dk * dv];
            let mut want_dh0 = vec![0.0f64; heads * dk * dv];
            let mut want_dv = vec![0.0f64; heads * t * dv];
            let mut want_dq = vec![0.0f64; heads * t * dk];
            let mut want_dk = vec![0.0f64; heads * t * dk];
            let mut want_dg = vec![0.0f64; heads * t];
            for h in 0..heads {
                let mut exit: Vec<f64> = dfinal[h * dk * dv..][..dk * dv].iter().map(|&x| f64::from(x)).collect();
                for ch in (0..nc).rev() {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let document = row_documents(masks[ch]);
                    let carried = if masks[ch] & !1 == 0 { 1.0 } else { 0.0 };
                    want_dhc[(h * chunks + ch) * dk * dv..][..dk * dv].copy_from_slice(&exit);
                    let end = f64::from(g[h * t + start + n - 1]);
                    let entry = |d: usize, e: usize| f64::from(got_hc[((h * chunks + ch) * dk + d) * dv + e]);
                    for b in 0..n {
                        let j = start + b;
                        let gj = f64::from(g[h * t + j]);
                        for e in 0..dv {
                            let within: f64 = (b..n)
                                .filter(|&a| document[a] == document[b])
                                .map(|a| {
                                    let i = start + a;
                                    let gi = f64::from(g[h * t + i]);
                                    let s: f64 = (0..dk)
                                        .map(|d| f64::from(q[(h * t + i) * dk + d]) * f64::from(k[(h * t + j) * dk + d]))
                                        .sum();
                                    s * (gi - gj).exp2() * f64::from(dout[(h * t + i) * dv + e])
                                })
                                .sum();
                            let through: f64 = if document[b] == document[n - 1] {
                                (0..dk)
                                    .map(|d| f64::from(k[(h * t + j) * dk + d]) * (end - gj).exp2() * exit[d * dv + e])
                                    .sum()
                            } else {
                                0.0
                            };
                            want_dv[(h * t + j) * dv + e] = within + through;
                        }
                    }
                    let mut inter_k = vec![0.0f64; n * dk];
                    for a in 0..n {
                        let i = start + a;
                        let gi = f64::from(g[h * t + i]);
                        let entered = if document[a] == 0 { 1.0 } else { 0.0 };
                        let kept = if document[a] == document[n - 1] { (end - gi).exp2() } else { 0.0 };
                        for d in 0..dk {
                            let iq: f64 = (0..dv)
                                .map(|e| f64::from(dout[(h * t + i) * dv + e]) * entry(d, e))
                                .sum::<f64>() * gi.exp2() * entered;
                            let ik: f64 = (0..dv)
                                .map(|e| f64::from(v_eff[(h * t + i) * dv + e]) * exit[d * dv + e])
                                .sum::<f64>() * kept;
                            inter_k[a * dk + d] = ik;
                            let aq: f64 = (0..=a)
                                .filter(|&b| document[b] == document[a])
                                .map(|b| {
                                    let j = start + b;
                                    let ds: f64 = (0..dv)
                                        .map(|e| f64::from(dout[(h * t + i) * dv + e]) * f64::from(v_eff[(h * t + j) * dv + e]))
                                        .sum();
                                    ds * (gi - f64::from(g[h * t + j])).exp2() * f64::from(k[(h * t + j) * dk + d])
                                })
                                .sum();
                            let ak: f64 = (a..n)
                                .filter(|&b| document[b] == document[a])
                                .map(|b| {
                                    let j = start + b;
                                    let ds: f64 = (0..dv)
                                        .map(|e| f64::from(dout[(h * t + j) * dv + e]) * f64::from(v_eff[(h * t + i) * dv + e]))
                                        .sum();
                                    ds * (f64::from(g[h * t + j]) - gi).exp2() * f64::from(q[(h * t + j) * dk + d])
                                })
                                .sum();
                            want_dq[(h * t + i) * dk + d] = iq + aq;
                            want_dk[(h * t + i) * dk + d] = ik + ak;
                        }
                    }
                    let mut end_term = 0.0f64;
                    for d in 0..dk {
                        let s_term: f64 = (0..dv).map(|e| entry(d, e) * exit[d * dv + e]).sum::<f64>() * end.exp2() * carried;
                        let k_term: f64 = (0..n).map(|a| f64::from(k[(h * t + start + a) * dk + d]) * inter_k[a * dk + d]).sum();
                        end_term += s_term + k_term;
                    }
                    for a in 0..n {
                        let i = start + a;
                        let mut acc = 0.0f64;
                        for d in 0..dk {
                            acc += f64::from(q[(h * t + i) * dk + d]) * want_dq[(h * t + i) * dk + d]
                                - f64::from(k[(h * t + i) * dk + d]) * want_dk[(h * t + i) * dk + d];
                        }
                        if a == n - 1 {
                            acc += end_term;
                        }
                        want_dg[h * t + i] = acc * ln2;
                    }
                    let mut next = vec![0.0f64; dk * dv];
                    for d in 0..dk {
                        for e in 0..dv {
                            let mut acc = exit[d * dv + e] * end.exp2() * carried;
                            for (a, &doc) in document.iter().enumerate().take(n) {
                                if doc == 0 {
                                    let i = start + a;
                                    acc += f64::from(q[(h * t + i) * dk + d]) * f64::from(g[h * t + i]).exp2()
                                        * f64::from(dout[(h * t + i) * dv + e]);
                                }
                            }
                            next[d * dv + e] = acc;
                        }
                    }
                    if masks[ch] & 1 != 0 {
                        next.fill(0.0);
                    }
                    exit = next;
                }
                want_dh0[h * dk * dv..(h + 1) * dk * dv].copy_from_slice(&exit);
            }

            let tol = if accurate { 2e-5 } else { 5e-3 };
            for (name, got, want) in [
                ("Hc", &got_hc, &want_hc),
                ("Hf", &got_hf, &want_hf),
                ("O", &got_o, &want_o),
                ("dHc", &got_dhc, &want_dhc),
                ("dH0", &got_dh0, &want_dh0),
                ("dV", &got_dv, &want_dv),
                ("dQ", &got_dq, &want_dq),
                ("dK", &got_dk, &want_dk),
                ("dG", &got_dg, &want_dg),
            ] {
                let scale = want.iter().fold(1.0f64, |m, x| m.max(x.abs()));
                for (index, (&gval, &wval)) in got.iter().zip(want.iter()).enumerate() {
                    assert!(
                        (f64::from(gval) - wval).abs() <= tol * scale,
                        "F32(accurate={accurate}) {sm:?} dk={dk} dv={dv} packed={packed} gated={gated} {name}[{index}] = {gval}, float64 {wval} (scale {scale}, tol {tol})"
                    );
                }
            }
        }

        // Direct separation witness: TF32 truncates 2^-14 in Q (yielding exact 0.0 dot product),
        // whereas `accurate=true` keeps exact 24-bit IEEE FP32 FMA (`uses_mma == false`) with
        // distinct symbols across all 4 chunked launches.
        {
            let (dk, dv, t) = (16usize, 16usize, 64usize);
            let make_spec = |kind: RecurrenceKernelKind, accurate: bool| {
                let mut s = wu_spec(TargetSm::Sm103a, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
                s.io_dtype = ReductionIoDType::F32;
                s.requested_key_heads = 1;
                s.req = RecurrencePlanRequest {
                    kind,
                    dtype: MmaDType::Tf32,
                    delta_rule: false,
                    batch: 1,
                    num_heads: 1,
                    has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                    has_state_out: matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh),
                    accurate,
                    ..s.req
                };
                s
            };
            let run_o_sep = |accurate: bool| {
                let k = emit_recurrence_chunk_fwd_o_ptx(make_spec(RecurrenceKernelKind::ChunkOutput, accurate)).unwrap();
                let q: Vec<f32> = (0..t * dk).map(|i| if (i % dk) % 2 == 0 { 1.0 + 2.0f32.powi(-14) } else { 1.0 }).collect();
                let kk: Vec<f32> = (0..t * dk).map(|i| if (i % dk) % 2 == 0 { 1.0 } else { -1.0 }).collect();
                let mut vn = vec![0.0f32; t * dv];
                vn[0] = 1.0;
                let hc = vec![0.0f32; dk * dv];
                let g = vec![0.0f32; t];
                let mut params: Vec<(&str, ParamVal)> = ["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g", "p_out"]
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| (n, ParamVal::Buf(i)))
                    .collect();
                params.extend([("p_batch", ParamVal::U32(1)), ("p_seq", ParamVal::U32(t as u32))]);
                let bound = bind_head_tma_params(&k, &params);
                let out = run_ptx_grid_3d(
                    &k.ptx_text, [1, 1, 1], k.threads_per_block, k.smem_bytes, &bound,
                    vec![f32_bytes(&q), f32_bytes(&kk), f32_bytes(&vn), f32_bytes(&hc), f32_bytes(&g), vec![0u8; t * dv * 4]],
                ).buffers;
                (k.module.kernels[0].name.clone(), read_f32s(&out[5])[0])
            };
            let (sym_tf32_o, o_tf32) = run_o_sep(false);
            let (sym_acc_o, o_acc) = run_o_sep(true);
            assert_ne!(sym_tf32_o, sym_acc_o, "accurate ChunkFwdO must get a distinct symbol");
            let want_dot = 2.0f32.powi(-11);
            assert!((o_tf32 - want_dot).abs() > 1e-4, "expected TF32 to truncate 2^-14 perturbation, got {o_tf32}");
            assert!((o_acc - want_dot).abs() < 1e-7, "expected accurate IEEE FP32 exact {want_dot}, got {o_acc}");

            assert_ne!(
                emit_recurrence_chunk_fwd_h_ptx(make_spec(RecurrenceKernelKind::ChunkState, false)).unwrap().module.kernels[0].name,
                emit_recurrence_chunk_fwd_h_ptx(make_spec(RecurrenceKernelKind::ChunkState, true)).unwrap().module.kernels[0].name,
            );
            assert_ne!(
                emit_recurrence_chunk_bwd_dq_dh_ptx(make_spec(RecurrenceKernelKind::ChunkBwdDqDh, false)).unwrap().module.kernels[0].name,
                emit_recurrence_chunk_bwd_dq_dh_ptx(make_spec(RecurrenceKernelKind::ChunkBwdDqDh, true)).unwrap().module.kernels[0].name,
            );
            assert_ne!(
                emit_recurrence_chunk_bwd_wy_key_ptx(make_spec(RecurrenceKernelKind::ChunkBwdWyKey, false)).unwrap().module.kernels[0].name,
                emit_recurrence_chunk_bwd_wy_key_ptx(make_spec(RecurrenceKernelKind::ChunkBwdWyKey, true)).unwrap().module.kernels[0].name,
            );
        }
    }

    #[test]
    fn kda_prescaled_key_query_score_tapes_match_untaped_and_shrink_smem() {
        // 1. SMEM reduction check at KDA production shape (Dk=Dv=128, H=32, BF16 on H100 & B300):
        //    `key_tape` eliminates the 32 KiB per-stage `g` tile from `ChunkFwdH` (<=104 KiB so
        //    2 CTAs/SM fit on 228 KiB H100/B300) and `score_tape+key_tape+query_tape` drops
        //    `ChunkBwdDqDh` below 152 KiB (fitting 164 KiB A100 too).
        for sm in [TargetSm::Sm90a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let mut h_req = h_spec(sm, DecayKind::PerKeyDim, 4096, 128, 128);
            h_req.req.batch = 1;
            h_req.req.num_heads = 32;
            h_req.requested_key_heads = 32;
            h_req.token_tape = true;
            let raw_h = plan_recurrence_chunk_fwd_h_with_facts(h_req, facts).unwrap();
            let taped_h = plan_recurrence_chunk_fwd_h_with_facts(
                ChunkRecurrenceBwdSpec { key_tape: true, ..h_req },
                facts,
            )
            .unwrap();
            assert!(
                taped_h.formal_abi.smem_bytes + 40_000 < raw_h.formal_abi.smem_bytes,
                "{sm:?} key_tape H SMEM {} should drop sharply vs raw {}",
                taped_h.formal_abi.smem_bytes, raw_h.formal_abi.smem_bytes
            );
            assert!(
                taped_h.formal_abi.smem_bytes * 2 <= facts.max_smem_bytes,
                "{sm:?} key_tape H SMEM {} should fit 2 CTAs/SM on {}",
                taped_h.formal_abi.smem_bytes, facts.max_smem_bytes
            );

            let dq_req = ChunkRecurrenceBwdSpec {
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkBwdDqDh,
                    has_state_in: false,
                    has_state_out: true,
                    ..h_req.req
                },
                ..h_req
            };
            let raw_dq = plan_recurrence_chunk_bwd_dq_dh_with_facts(dq_req, facts).unwrap();
            let taped_dq = plan_recurrence_chunk_bwd_dq_dh_with_facts(
                ChunkRecurrenceBwdSpec { score_tape: true, key_tape: true, query_tape: true, ..dq_req },
                facts,
            )
            .unwrap();
            assert!(
                taped_dq.formal_abi.smem_bytes + 30_000 < raw_dq.formal_abi.smem_bytes,
                "{sm:?} taped DqDh SMEM {} should drop sharply vs raw {}",
                taped_dq.formal_abi.smem_bytes, raw_dq.formal_abi.smem_bytes
            );
            // Keywise `ChunkWuBwd` at Dk=Dv=128 preserves 2 CTAs/SM occupancy on 228 KiB Hopper/Blackwell.
            let mut wub_req = wu_spec(sm, DecayKind::PerKeyDim, 4096, 128, 128);
            wub_req.req.batch = 1;
            wub_req.req.num_heads = 32;
            wub_req.requested_key_heads = 32;
            let wub_plan = plan_recurrence_chunk_wu_bwd_with_facts(wub_req, facts).unwrap();
            assert!(
                wub_plan.formal_abi.smem_bytes * 2 <= facts.max_smem_bytes,
                "{sm:?} KDA cwu_bwd SMEM {} must preserve 2 CTAs/SM on {}",
                wub_plan.formal_abi.smem_bytes, facts.max_smem_bytes
            );
            // Keywise `ChunkBwdWyKey` at Dk=Dv=128 stripes to `bk=64` on Hopper (`96 KiB <= half_smem`,
            // 2 CTAs/SM + zero-extra-SMEM `wgmma.m64n16k16` off-diagonal `gram::pull`).
            let mut wy_req = wub_req;
            wy_req.req.kind = RecurrenceKernelKind::ChunkBwdWyKey;
            let wy_plan = plan_recurrence_chunk_bwd_wy_key_with_facts(wy_req, facts).unwrap();
            let half_smem = (facts.smem_per_sm / 2).saturating_sub(facts.reserved_smem_per_cta);
            if sm == TargetSm::Sm90a {
                assert_eq!(wy_plan.launch_plan.unwrap().key_dim, CHUNK);
                assert!(
                    wy_plan.formal_abi.smem_bytes <= half_smem,
                    "Sm90a KDA cbwd_wykey SMEM {} must fit 2 CTAs/SM ({half_smem})",
                    wy_plan.formal_abi.smem_bytes
                );
            }
        }

        // 2. Full emulated execution parity on Hopper (4D TMA + wgmma) and Ampere/Blackwell
        //    (cp.async + mma.sync), dense AND packed multi-document with tail T=74 (NC=2):
        //    `Wu(key_tape) -> H(key_tape) -> O(score_tape, query_tape) -> BwdDqDh(all 3 tapes)`
        //    must match the untaped pipeline closely across H_c, V_new, H_final, O, dH_c, dH0, dV_new.
        let (t, c, dk, dv) = (74usize, CHUNK as usize, 32usize, 32usize);
        let nc = t.div_ceil(c);
        let mut seed = 0x51a7_9e37_79b9_7f4au64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f64) / ((1u64 << 24) as f64)
        };
        let q = unit_keys(&mut draw, t, dk);
        let k = unit_keys(&mut draw, t, dk);
        let v: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16((draw() - 0.5) * 0.6) as f32).collect();
        let dout: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16((draw() - 0.5) * 0.6) as f32).collect();
        let beta: Vec<f32> = (0..ROWS * t).map(|_| (0.15 + 0.55 * draw()) as f32).collect();
        let h0: Vec<f32> = (0..ROWS * dk * dv).map(|_| (draw() - 0.5) as f32 * 0.25).collect();
        let dhf: Vec<f32> = (0..ROWS * dk * dv).map(|_| (draw() - 0.5) as f32 * 0.25).collect();

        let launch = |kernel: &GeneratedKernel, grid: [u32; 3], names: &[&str], bufs: Vec<Vec<u8>>| {
            run_chunk_test_kernel(kernel, grid, BATCH as u32, t, names, bufs)
        };
        let assert_close = |label: &str, got: &[f32], want: &[f32], tol: f32| {
            assert_eq!(got.len(), want.len(), "{label} length");
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= tol * w.abs().max(1.0),
                    "{label}[{i}] = {g}, untaped {w}"
                );
            }
        };

        for (sm, packed) in [(TargetSm::Sm90a, false), (TargetSm::Sm103a, false), (TargetSm::Sm80, true)] {
            let masks: [u64; 2] = if packed { [1 | (1u64 << 21), 1u64 << 5] } else { [0, 0] };
            let chunks_n = if packed { nc + 1 } else { nc };
            let mut g = vec![0.0f32; ROWS * t * dk];
            for row in 0..ROWS {
                for (ch, &m) in masks.iter().enumerate().take(nc) {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let doc = row_documents(m);
                    let mut run = vec![0.0f64; dk];
                    for a in 0..n {
                        if a == 0 || doc[a] != doc[a - 1] {
                            run.fill(0.0);
                        }
                        for d in 0..dk {
                            run[d] -= 0.01 + 0.03 * draw();
                            g[(row * t + start + a) * dk + d] = run[d] as f32;
                        }
                    }
                }
            }
            let laid_q = bf16_bytes(&tokens(&q, KEY_HEADS, t, dk));
            let laid_k = bf16_bytes(&tokens(&k, KEY_HEADS, t, dk));
            let laid_v = bf16_bytes(&tokens(&v, HEADS, t, dv));
            let laid_do = bf16_bytes(&tokens(&dout, HEADS, t, dv));
            let laid_beta = f32_bytes(&tokens(&beta, HEADS, t, 1));
            let laid_g = f32_bytes(&tokens(&g, HEADS, t, dk));
            let mut table_bytes = Vec::new();
            for _ in 0..BATCH {
                for (ch, &m) in masks.iter().enumerate().take(nc) {
                    let (start, n) = ((ch * c) as i32, (t - ch * c).min(c) as i32);
                    for w in [start, n, m as i32, (m >> 32) as i32] {
                        table_bytes.extend_from_slice(&w.to_le_bytes());
                    }
                }
                if packed {
                    for w in [t as i32, 0i32, 0i32, 0i32] {
                        table_bytes.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            let with_table = |names: &[&'static str], mut bufs: Vec<Vec<u8>>| -> (Vec<&'static str>, Vec<Vec<u8>>) {
                let mut n: Vec<&'static str> = names.to_vec();
                if packed {
                    n.push("p_chunks");
                    bufs.push(table_bytes.clone());
                }
                (n, bufs)
            };
            let req_chunks = if packed { chunks_n as u32 } else { 0 };
            let mk_wu = |key_tape| ChunkRecurrenceBwdSpec {
                requested_chunks: req_chunks,
                key_tape,
                ..wu_spec(sm, DecayKind::PerKeyDim, t as u32, dk as u32, dv as u32)
            };

            // Wu untaped vs Wu(key_tape=true): W, U, and inverse must match bit-for-bit.
            let run_wu = |key_tape: bool| {
                let wu_k = emit_recurrence_chunk_fwd_wu_ptx(mk_wu(key_tape)).unwrap();
                let (mut n, mut b) = with_table(
                    &["p_k", "p_v", "p_beta", "p_g"],
                    vec![laid_k.clone(), laid_v.clone(), laid_beta.clone(), laid_g.clone()],
                );
                let out = n.len();
                n.extend(["p_w", "p_u", "p_a"]);
                b.extend([
                    vec![0u8; ROWS * t * dk * 2],
                    vec![0u8; ROWS * t * dv * 2],
                    vec![0u8; ROWS * t * c * 2],
                ]);
                if key_tape {
                    n.push("p_kg");
                    b.push(vec![0u8; ROWS * t * dk * 2]);
                }
                let res = launch(&wu_k, [chunks_n as u32, ROWS as u32, 1], &n, b);
                (out, res)
            };
            let (wu_raw_at, wu_raw) = run_wu(false);
            let (wu_out, wu_res) = run_wu(true);
            assert_eq!(wu_res[wu_out], wu_raw[wu_raw_at], "{sm:?} p={packed} Wu(key_tape) W drift");
            assert_eq!(wu_res[wu_out + 1], wu_raw[wu_raw_at + 1], "{sm:?} p={packed} Wu(key_tape) U drift");
            assert_eq!(wu_res[wu_out + 2], wu_raw[wu_raw_at + 2], "{sm:?} p={packed} Wu(key_tape) A drift");
            let (w_raw, u_raw) = (wu_raw[wu_raw_at].clone(), wu_raw[wu_raw_at + 1].clone());
            let (w_bytes, u_bytes, kg_bytes) =
                (wu_res[wu_out].clone(), wu_res[wu_out + 1].clone(), wu_res[wu_out + 3].clone());

            // H untaped (using untaped Wu's W/U) vs H taped (consuming kg with terminal g_last only)
            let run_h = |key_tape: bool, k_in: Vec<u8>, w_in: Vec<u8>, u_in: Vec<u8>| {
                let mut s = h_spec(sm, DecayKind::PerKeyDim, t as u32, dk as u32, dv as u32);
                s.requested_chunks = req_chunks;
                s.key_tape = key_tape;
                if key_tape {
                    s.requested_key_heads = HEADS as u32;
                }
                let kern = emit_recurrence_chunk_fwd_h_ptx(s).unwrap();
                let (_, [gx, gy]) = state_blocks_and_grid(&kern, ROWS as u32);
                let (mut n, mut b) = with_table(
                    &["p_k", "p_w", "p_u", "p_g", "p_h0"],
                    vec![k_in, w_in, u_in, laid_g.clone(), f32_bytes(&h0)],
                );
                let at = n.len();
                n.extend(["p_h_chunks", "p_v_new", "p_h_final"]);
                b.extend([
                    vec![0u8; ROWS * chunks_n * dk * dv * 4],
                    vec![0u8; ROWS * t * dv * 2],
                    vec![0u8; ROWS * dk * dv * 4],
                ]);
                let out = launch(&kern, [gx, gy, 1], &n, b);
                (out[at].clone(), out[at + 1].clone(), out[at + 2].clone())
            };
            let (hc_raw, vn_raw, hf_raw) = run_h(false, laid_k.clone(), w_raw, u_raw);
            let (hc_kg, vn_kg, hf_kg) = run_h(true, kg_bytes.clone(), w_bytes.clone(), u_bytes.clone());
            assert_close(&format!("{sm:?} p={packed} H_c"), &read_f32s(&hc_kg), &read_f32s(&hc_raw), 2e-3);
            assert_close(&format!("{sm:?} p={packed} V_new"), &read_bf16s(&vn_kg), &read_bf16s(&vn_raw), 2e-3);
            assert_close(&format!("{sm:?} p={packed} H_final"), &read_f32s(&hf_kg), &read_f32s(&hf_raw), 2e-3);

            // O untaped on (hc_raw, vn_raw) vs O(score_tape, query_tape) on (hc_kg, vn_kg), plus
            // pinned bv < dv (grid.z = 2) query-only O(score_tape=false, query_tape=true).
            let run_o = |score_tape: bool, query_tape: bool, req_bv: u32, vn_in: Vec<u8>, hc_in: Vec<u8>| {
                let o_spec = ChunkRecurrenceBwdSpec {
                    score_tape,
                    query_tape,
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkOutput,
                        requested_value_block: req_bv,
                        ..mk_wu(false).req
                    },
                    ..mk_wu(false)
                };
                let o_k = emit_recurrence_chunk_fwd_o_ptx(o_spec).unwrap();
                let gz = (dv as u32).checked_div(req_bv).unwrap_or(1);
                let (mut n, mut b) = with_table(
                    &["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"],
                    vec![laid_q.clone(), laid_k.clone(), vn_in, hc_in, laid_g.clone()],
                );
                let at = n.len();
                n.push("p_out");
                b.push(vec![0u8; ROWS * t * dv * 2]);
                if score_tape {
                    n.push("p_scores");
                    b.push(vec![0u8; ROWS * t * c * 2]);
                }
                if query_tape {
                    n.push("p_qg");
                    b.push(vec![0u8; ROWS * t * dk * 2]);
                }
                let res = launch(&o_k, [chunks_n as u32, ROWS as u32, gz], &n, b);
                (at, res)
            };
            let (o_raw_at, o_raw) = run_o(false, false, 0, vn_raw.clone(), hc_raw.clone());
            let (o_at, o_res) = run_o(true, true, 0, vn_kg.clone(), hc_kg.clone());
            assert_close(
                &format!("{sm:?} p={packed} O"),
                &read_bf16s(&o_res[o_at]),
                &read_bf16s(&o_raw[o_raw_at]),
                3e-3,
            );
            let (scores_bytes, qg_bytes) = (o_res[o_at + 1].clone(), o_res[o_at + 2].clone());
            let (o_qonly_at, o_qonly) = run_o(false, true, 16, vn_raw.clone(), hc_raw.clone());
            assert_close(
                &format!("{sm:?} p={packed} O(bv=16,qg)"),
                &read_bf16s(&o_qonly[o_qonly_at]),
                &read_bf16s(&o_raw[o_raw_at]),
                3e-3,
            );
            assert_eq!(
                o_qonly[o_qonly_at + 1], qg_bytes,
                "{sm:?} p={packed} O(bv=16, query_tape only) p_qg slot 1 mismatch"
            );
            // `tapes_only=true` omits `p_v_new`, `p_h_chunks`, `p_out`, and value-stripe
            // splits while producing bit-exact `(p_scores, p_qg)` matching full `ChunkFwdO`.
            let o_tapes_spec = ChunkRecurrenceBwdSpec {
                score_tape: true,
                query_tape: true,
                tapes_only: true,
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkOutput,
                    ..mk_wu(false).req
                },
                ..mk_wu(false)
            };
            let o_tapes_k = emit_recurrence_chunk_fwd_o_ptx(o_tapes_spec).unwrap();
            assert_eq!(o_tapes_k.formal_abi.arg_specs.len(), if packed { 4 } else { 3 });
            assert_eq!(o_tapes_k.formal_abi.ret_specs.len(), 2);
            assert_eq!(o_tapes_k.formal_abi.grid_rules[2], GridDimRule::Fixed(1));
            let (mut ot_n, mut ot_b) = with_table(&["p_q", "p_k", "p_g"], vec![laid_q.clone(), laid_k.clone(), laid_g.clone()]);
            let ot_at = ot_n.len();
            ot_n.extend(["p_scores", "p_qg"]);
            ot_b.extend([vec![0u8; ROWS * t * 64 * 2], vec![0u8; ROWS * t * dk * 2]]);
            let ot_res = launch(&o_tapes_k, [chunks_n as u32, ROWS as u32, 1], &ot_n, ot_b);
            assert_eq!(ot_res[ot_at], scores_bytes, "{sm:?} p={packed} tapes_only p_scores must be bit-exact");
            assert_eq!(ot_res[ot_at + 1], qg_bytes, "{sm:?} p={packed} tapes_only p_qg must be bit-exact");
            // Invalid `tapes_only` combinations are rejected at plan time.
            assert!(emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec { score_tape: false, ..o_tapes_spec }).is_err());
            assert!(emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec { wide: true, ..o_tapes_spec }).is_err());
            assert!(emit_recurrence_chunk_fwd_o_ptx(ChunkRecurrenceBwdSpec { token_tape: true, ..o_tapes_spec }).is_err());
            // Forced-striped `streamed_dk` (`Sm86` 99 KiB, TF32, `Dk=256`, `PerHead`): both full
            // and `tapes_only=true` stream `dk_tile=64` and produce bit-exact `p_scores`.
            if !packed && sm == TargetSm::Sm90a {
                let s_req = RecurrencePlanRequest {
                    dtype: MmaDType::Tf32,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    batch: 1,
                    seq_len: 64,
                    num_heads: 1,
                    key_dim: 256,
                    value_dim: 64,
                    ..o_tapes_spec.req
                };
                let s_full_spec = ChunkRecurrenceBwdSpec {
                    score_tape: true,
                    ..ChunkRecurrenceBwdSpec::plain(TargetSm::Sm86, ReductionIoDType::F32, s_req)
                };
                let s_tapes_spec = ChunkRecurrenceBwdSpec { tapes_only: true, ..s_full_spec };
                let sm86_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
                assert_eq!(
                    plan_chunk_fwd_o_internal(s_tapes_spec, sm86_facts).unwrap().2,
                    CHUNK,
                    "Sm86 TF32 Dk=256 tapes_only must stream dk_tile=64"
                );
                let s_full_k = emit_recurrence_chunk_fwd_o_ptx(s_full_spec).unwrap();
                let s_tapes_k = emit_recurrence_chunk_fwd_o_ptx(s_tapes_spec).unwrap();
                let sq_f: Vec<f32> = (0..64 * 256).map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.0625).collect();
                let sk_f: Vec<f32> = (0..64 * 256).map(|i| (((i * 7 + 5) % 13) as f32 - 6.0) * 0.0625).collect();
                let sg_f: Vec<f32> = (0..64).map(|i| -(i as f32) * 0.05).collect();
                let s_full_res = run_ptx_grid(
                    &s_full_k.ptx_text,
                    [1, 1],
                    s_full_k.threads_per_block,
                    s_full_k.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)), ("p_k", ParamVal::Buf(1)),
                        ("p_v_new", ParamVal::Buf(2)), ("p_h_chunks", ParamVal::Buf(3)),
                        ("p_g", ParamVal::Buf(4)), ("p_out", ParamVal::Buf(5)),
                        ("p_scores", ParamVal::Buf(6)), ("p_batch", ParamVal::U32(1)), ("p_seq", ParamVal::U32(64)),
                    ],
                    vec![
                        f32_bytes(&sq_f), f32_bytes(&sk_f),
                        vec![0u8; 64 * 64 * 4], vec![0u8; 256 * 64 * 4],
                        f32_bytes(&sg_f), vec![0u8; 64 * 64 * 4], vec![0u8; 64 * 64 * 4],
                    ],
                );
                let s_tapes_res = run_ptx_grid(
                    &s_tapes_k.ptx_text,
                    [1, 1],
                    s_tapes_k.threads_per_block,
                    s_tapes_k.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)), ("p_k", ParamVal::Buf(1)),
                        ("p_g", ParamVal::Buf(2)), ("p_scores", ParamVal::Buf(3)),
                        ("p_batch", ParamVal::U32(1)), ("p_seq", ParamVal::U32(64)),
                    ],
                    vec![f32_bytes(&sq_f), f32_bytes(&sk_f), f32_bytes(&sg_f), vec![0u8; 64 * 64 * 4]],
                );
                assert_eq!(s_tapes_res.buffers[3], s_full_res.buffers[6], "forced-striped Sm86 TF32 Dk=256 tapes_only p_scores mismatch");
            }
            // `ChunkReadout::Before` + `query_tape=true` exercises `QD8` with `Before` shift and
            // packed-document masking; `Wu(reads=true, key_tape=true)` exercises standalone `v4` KS.
            let mut o_bef_spec = ChunkRecurrenceBwdSpec {
                readout: ChunkReadout::Before,
                query_tape: true,
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkOutput,
                    ..mk_wu(false).req
                },
                ..mk_wu(false)
            };
            let o_bef_k = emit_recurrence_chunk_fwd_o_ptx(o_bef_spec).unwrap();
            let (mut ob_n, mut ob_b) = with_table(
                &["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"],
                vec![laid_q.clone(), laid_k.clone(), vn_raw.clone(), hc_raw.clone(), laid_g.clone()],
            );
            let ob_at = ob_n.len();
            ob_n.extend(["p_out", "p_qg"]);
            ob_b.extend([vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * t * dk * 2]]);
            let ob_res = launch(&o_bef_k, [chunks_n as u32, ROWS as u32, 1], &ob_n, ob_b);
            o_bef_spec.query_tape = false;
            let o_bef_raw_k = emit_recurrence_chunk_fwd_o_ptx(o_bef_spec).unwrap();
            let (mut obr_n, mut obr_b) = with_table(
                &["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"],
                vec![laid_q.clone(), laid_k.clone(), vn_raw.clone(), hc_raw.clone(), laid_g.clone()],
            );
            let obr_at = obr_n.len();
            obr_n.push("p_out");
            obr_b.push(vec![0u8; ROWS * t * dv * 2]);
            let obr_res = launch(&o_bef_raw_k, [chunks_n as u32, ROWS as u32, 1], &obr_n, obr_b);
            assert_eq!(ob_res[ob_at], obr_res[obr_at], "{sm:?} p={packed} O(Before, query_tape) O drift");
            // Row 0 of every chunk uses exponent 0 under `Before`, so `qg[0] == q[0]` bit-for-bit.
            let qg_bef = read_bf16s(&ob_res[ob_at + 1]);
            let q_toks = read_bf16s(&laid_q);
            for h in 0..HEADS {
                let kh = h / (HEADS / KEY_HEADS);
                assert_eq!(
                    &qg_bef[h * dk..(h + 1) * dk],
                    &q_toks[kh * dk..(kh + 1) * dk],
                    "{sm:?} p={packed} O(Before) chunk-0 row-0 qg must equal unscaled q"
                );
            }
            if !packed && sm == TargetSm::Sm90a {
                let mut wu_r_spec = mk_wu(true);
                wu_r_spec.reads = true;
                let wu_rk = emit_recurrence_chunk_fwd_wu_ptx(wu_r_spec).unwrap();
                let mut wu_r_raw = wu_r_spec;
                wu_r_raw.key_tape = false;
                let wu_rrk = emit_recurrence_chunk_fwd_wu_ptx(wu_r_raw).unwrap();
                let run_wur = |k: &GeneratedKernel, kt: bool| {
                    let mut n = vec!["p_k", "p_v", "p_beta", "p_g", "p_r", "p_w", "p_u", "p_a"];
                    let mut b = vec![
                        laid_k.clone(), laid_v.clone(), laid_beta.clone(), laid_g.clone(), laid_q.clone(),
                        vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * t * c * 2],
                    ];
                    if kt {
                        n.push("p_kg");
                        b.push(vec![0u8; ROWS * t * dk * 2]);
                    }
                    launch(k, [chunks_n as u32, ROWS as u32, 1], &n, b)
                };
                let (r_kt, r_raw) = (run_wur(&wu_rk, true), run_wur(&wu_rrk, false));
                assert_eq!(r_kt[5], r_raw[5], "Sm90a Wu(reads=true, key_tape) W drift");
                assert_eq!(r_kt[6], r_raw[6], "Sm90a Wu(reads=true, key_tape) U drift");
                assert_eq!(r_kt[7], r_raw[7], "Sm90a Wu(reads=true, key_tape) A drift");
                assert_eq!(r_kt[8], kg_bytes, "Sm90a Wu(reads=true, key_tape) kg must match reads=false kg");

                // Production `Dk=Dv=128` `cfwd_o(query_tape=true)`: exercises `early_vn_tma` +
                // `QD8` on `Sm90a` (`n=128==bv`) and multi-slice final-slice `O_V4` (`off=64, n=64,
                // bv=128`) on `Sm103a` with bit-exact `qg` and matching `O`.
                let o128_spec = |target_sm: TargetSm| ChunkRecurrenceBwdSpec {
                    query_tape: true,
                    requested_key_heads: 1,
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkOutput,
                        batch: 1,
                        num_heads: 1,
                        ..wu_spec(target_sm, DecayKind::PerKeyDim, c as u32, 128, 128).req
                    },
                    ..wu_spec(target_sm, DecayKind::PerKeyDim, c as u32, 128, 128)
                };
                let (ko90, ko103) = (
                    emit_recurrence_chunk_fwd_o_ptx(o128_spec(TargetSm::Sm90a)).unwrap(),
                    emit_recurrence_chunk_fwd_o_ptx(o128_spec(TargetSm::Sm103a)).unwrap(),
                );
                assert!(!ko103.formal_abi.tma_expectations.is_empty(), "Sm103a dense cfwd_o must bind 4D TMA");
                assert_eq!(
                    ko103.formal_abi.tma_expectations, ko90.formal_abi.tma_expectations,
                    "Sm103a dense cfwd_o TMA expectations must match Sm90a"
                );
                // Constrained-SMEM Blackwell BF16 `ChunkFwdO` genuinely streams `dk_tile = 64 < 256`
                // and must stay non-TMA, as must real `Sm120a` (99 KiB) TF32 `Dk = 256` `ChunkFwdO`
                // and `ChunkBwdDqDh`.
                let o256_bf16_spec = ChunkRecurrenceBwdSpec {
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkOutput,
                        key_dim: 256,
                        value_dim: 128,
                        ..wu_spec(TargetSm::Sm120a, DecayKind::PerHead, c as u32, 256, 128).req
                    },
                    ..wu_spec(TargetSm::Sm120a, DecayKind::PerHead, c as u32, 256, 128)
                };
                let tight_sm120 = NvidiaTargetFacts {
                    max_smem_bytes: 64 * 1024,
                    ..NvidiaTargetFacts::for_sm(TargetSm::Sm120a).unwrap()
                };
                let (_, _, o256_dk_tile, _) = plan_chunk_fwd_o_internal(o256_bf16_spec, tight_sm120).unwrap();
                assert_eq!(o256_dk_tile, CHUNK, "tight Sm120a BF16 Dk=256 cfwd_o must stream dk_tile=64");
                let o256_tight = emit_recurrence_chunk_fwd_o_ptx_with_facts(o256_bf16_spec, tight_sm120).unwrap();
                assert!(o256_tight.formal_abi.tma_expectations.is_empty(), "streamed-dk BF16 cfwd_o must stay non-TMA");
                let tf32_256_base = ChunkRecurrenceBwdSpec {
                    io_dtype: ReductionIoDType::F32,
                    req: RecurrencePlanRequest {
                        dtype: MmaDType::Tf32,
                        key_dim: 256,
                        value_dim: 128,
                        ..wu_spec(TargetSm::Sm120a, DecayKind::PerHead, c as u32, 256, 128).req
                    },
                    ..wu_spec(TargetSm::Sm120a, DecayKind::PerHead, c as u32, 256, 128)
                };
                let dqdh_tf32 = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                    req: RecurrencePlanRequest { kind: RecurrenceKernelKind::ChunkBwdDqDh, ..tf32_256_base.req },
                    ..tf32_256_base
                })
                .unwrap();
                assert!(dqdh_tf32.formal_abi.tma_expectations.is_empty(), "Sm120a TF32 striped cbwd_dqdh must stay non-TMA");
                // Shared-carry delayed-TMA overwrite certification (`audit_protocol` via `certify_kernel`):
                // (1) `Sm103a BF16 PerKeyDim delta Dk=192, bv=Dv=96` (repeat delayed `W` stripes),
                // (2) `Sm103a BF16 PerHead delta Dk=256, bv=Dv=96, score_tape=true` (delayed `SCORES` over `Q`).
                for (tag, decay, dk_c, score_tape) in [
                    ("sm103_pkd_192x96_delayed_w", DecayKind::PerKeyDim, 192u32, false),
                    ("sm103_phd_256x96_delayed_scores", DecayKind::PerHead, 256u32, true),
                ] {
                    let base = wu_spec(TargetSm::Sm103a, decay, c as u32, dk_c, 96);
                    let k = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
                        score_tape,
                        req: RecurrencePlanRequest {
                            kind: RecurrenceKernelKind::ChunkBwdDqDh,
                            requested_value_block: 96,
                            ..base.req
                        },
                        ..base
                    })
                    .unwrap_or_else(|e| panic!("{tag}: {e}"));
                    assert!(!k.formal_abi.tma_expectations.is_empty(), "{tag}: must bind 4D TMA");
                }
                let d128_draw = |n: usize, off: usize| -> Vec<f32> {
                    (0..n).map(|i| ((((i * 19 + off * 7) % 29) as f32) - 14.0) * 0.04).collect()
                };
                let (q128, k128, v128, h128) = (
                    bf16_bytes(&d128_draw(c * 128, 1)), bf16_bytes(&d128_draw(c * 128, 2)),
                    bf16_bytes(&d128_draw(c * 128, 3)), f32_bytes(&d128_draw(128 * 128, 4)),
                );
                let g128 = f32_bytes(&(0..c * 128).map(|i| -(((i / 128 + 1) * (1 + i % 11)) as f32) / 128.0).collect::<Vec<_>>());
                let run_o128 = |kern: &GeneratedKernel| {
                    let n = ["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g", "p_out", "p_qg"];
                    let b = vec![
                        q128.clone(), k128.clone(), v128.clone(), h128.clone(), g128.clone(),
                        vec![0u8; c * 128 * 2], vec![0u8; c * 128 * 2],
                    ];
                    run_chunk_test_kernel(kern, [1, 1, 1], 1, c, &n, b)
                };
                let (out90, out103) = (run_o128(&ko90), run_o128(&ko103));
                assert_close("Dk=Dv=128 Sm103a vs Sm90a cfwd_o O", &read_bf16s(&out103[5]), &read_bf16s(&out90[5]), 6e-3);
                assert_eq!(out103[6], out90[6], "Dk=Dv=128 Sm103a vs Sm90a cfwd_o qg must match bit-for-bit");
            }

            // BwdDqDh untaped vs BwdDqDh taped (consuming qg, kg, scores, and terminal g_last only)
            let run_dqdh = |taped: bool| {
                let mut s = ChunkRecurrenceBwdSpec {
                    score_tape: taped,
                    key_tape: taped,
                    query_tape: taped,
                    req: RecurrencePlanRequest {
                        kind: RecurrenceKernelKind::ChunkBwdDqDh,
                        has_state_out: true,
                        ..mk_wu(false).req
                    },
                    ..mk_wu(false)
                };
                if taped {
                    s.requested_key_heads = HEADS as u32;
                }
                let kern = emit_recurrence_chunk_bwd_dq_dh_ptx(s).unwrap();
                let (_, [gx, gy]) = state_blocks_and_grid(&kern, ROWS as u32);
                let mut names = vec!["p_q", "p_k", "p_do", "p_w", "p_g", "p_dh_final"];
                let mut bufs = vec![
                    if taped { qg_bytes.clone() } else { laid_q.clone() },
                    if taped { kg_bytes.clone() } else { laid_k.clone() },
                    laid_do.clone(),
                    w_bytes.clone(),
                    laid_g.clone(),
                    f32_bytes(&dhf),
                ];
                if taped {
                    names.push("p_scores");
                    bufs.push(scores_bytes.clone());
                }
                let (mut n, mut b) = with_table(&names, bufs);
                let at = n.len();
                n.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
                b.extend([
                    vec![0u8; ROWS * chunks_n * dk * dv * 4],
                    vec![0u8; ROWS * dk * dv * 4],
                    vec![0u8; ROWS * t * dv * 2],
                ]);
                let out = launch(&kern, [gx, gy, 1], &n, b);
                (out[at].clone(), out[at + 1].clone(), out[at + 2].clone())
            };
            let (dhc_raw, dh0_raw, dvn_raw) = run_dqdh(false);
            let (dhc_tp, dh0_tp, dvn_tp) = run_dqdh(true);
            assert_close(&format!("{sm:?} p={packed} dH_c"), &read_f32s(&dhc_tp), &read_f32s(&dhc_raw), 5e-3);
            assert_close(&format!("{sm:?} p={packed} dH0"), &read_f32s(&dh0_tp), &read_f32s(&dh0_raw), 5e-3);
            assert_close(&format!("{sm:?} p={packed} dV_new"), &read_bf16s(&dvn_tp), &read_bf16s(&dvn_raw), 5e-3);
        }

        // 3. Hopper `wgmma.m64n16k16` off-diagonal `gram::pull` parity at production `Dk=Dv=128`
        //    (`ChunkBwdWyKey` dense `After` + packed `Before`, and `ChunkWuBwd` dense `reads=false`
        //    + packed `reads=true`) against Blackwell `mma.sync` (`block.product`).
        let (ht, hd) = (70usize, 128usize);
        let hnc = ht.div_ceil(c);
        let hdraw = |n: usize, mul: usize| -> Vec<f32> {
            (0..n).map(|i| bf16((((i * mul + 17) % 127) as f64 - 63.0) / 256.0) as f32).collect()
        };
        let hrun = |kern: &GeneratedKernel, names: &[&str], bufs: Vec<Vec<u8>>| {
            let mut raw: Vec<(&str, ParamVal)> =
                names.iter().enumerate().map(|(i, &name)| (name, ParamVal::Buf(i))).collect();
            raw.extend([("p_batch", ParamVal::U32(1)), ("p_seq", ParamVal::U32(ht as u32))]);
            let params = bind_head_tma_params(kern, &raw);
            run_ptx_grid_3d(&kern.ptx_text, [hnc as u32, 1, 1], kern.threads_per_block, kern.smem_bytes, &params, bufs).buffers
        };
        let hq = bf16_bytes(&hdraw(ht * hd, 11));
        let hk = bf16_bytes(&hdraw(ht * hd, 13));
        let hv = bf16_bytes(&hdraw(ht * hd, 17));
        let hdo = bf16_bytes(&hdraw(ht * hd, 19));
        let hdv = bf16_bytes(&hdraw(ht * hd, 23));
        let hdw = bf16_bytes(&hdraw(ht * hd, 29));
        let ha = bf16_bytes(&hdraw(ht * c, 31));
        let hbeta = f32_bytes(&(0..ht).map(|i| 0.2 + 0.05 * ((i % 7) as f32)).collect::<Vec<_>>());
        let hst = f32_bytes(&hdraw(hnc * hd * hd, 37));
        let hdh = f32_bytes(&hdraw(hnc * hd * hd, 41));
        let hmasks: [u64; 2] = [1 | (1u64 << 21) | (1u64 << 40), 1u64 << 3];
        let htable: Vec<u8> = (0..hnc)
            .flat_map(|ch| {
                let (s, n, m) = ((ch * c) as i32, (ht - ch * c).min(c) as i32, hmasks[ch]);
                [s, n, m as i32, (m >> 32) as i32].into_iter().flat_map(i32::to_le_bytes)
            })
            .collect();
        for (packed, readout, reads) in [
            (false, ChunkReadout::After, false),
            (true, ChunkReadout::Before, true),
        ] {
            let hg = f32_bytes(&(0..ht * hd)
                .map(|i| {
                    let (r, d) = (i / hd, i % hd);
                    let row_in_chunk = r % c;
                    let m = if packed { hmasks[r / c] } else { 0 };
                    let doc = row_documents(m);
                    let seg = row_in_chunk - doc.iter().position(|&x| x == doc[row_in_chunk]).unwrap_or(0);
                    -(((seg + 1) * (1 + d % 9)) as f32) / 96.0
                })
                .collect::<Vec<_>>());
            let mk_h = |sm, kind, ro, rds| {
                let mut s = wu_spec(sm, DecayKind::PerKeyDim, ht as u32, hd as u32, hd as u32);
                s.req.batch = 1;
                s.req.num_heads = 1;
                s.req.kind = kind;
                s.requested_key_heads = 1;
                s.requested_chunks = if packed { hnc as u32 } else { 0 };
                s.readout = ro;
                s.reads = rds;
                s
            };
            // `ChunkBwdWyKey` (`Sm90a` wgmma off-diag vs `Sm103a` unstriped `block.product`)
            let has_wgmma_16 = |k: &GeneratedKernel| {
                k.module.kernels[0].body.stmts().unwrap().iter().any(|stmt| {
                    matches!(
                        stmt,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::WgmmaMma { n: 16, k: 16, .. },
                            ..
                        }
                    )
                })
            };
            let has_g16_mma_sync = |k: &GeneratedKernel| {
                k.module.kernels[0].body.stmts().unwrap().iter().any(|stmt| {
                    matches!(
                        stmt,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::MmaSync { d, .. },
                            ..
                        } if d.first().is_some_and(|r| r.as_str() == "%f_g16_0")
                    )
                })
            };
            let wy_sm90 = emit_recurrence_chunk_bwd_wy_key_ptx(mk_h(TargetSm::Sm90a, RecurrenceKernelKind::ChunkBwdWyKey, readout, false)).unwrap();
            assert!(
                has_wgmma_16(&wy_sm90),
                "Sm90a KDA cbwd_wykey must emit pipelined wgmma m64n16k16 off-diagonal gram::pull"
            );
            let wy_ref = emit_recurrence_chunk_bwd_wy_key_ptx(mk_h(TargetSm::Sm103a, RecurrenceKernelKind::ChunkBwdWyKey, readout, false)).unwrap();
            let run_wy = |k: &GeneratedKernel| {
                let mut n = vec!["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g"];
                let mut b = vec![hq.clone(), hk.clone(), hv.clone(), hdo.clone(), hst.clone(), hdh.clone(), hdv.clone(), hg.clone()];
                if packed { n.push("p_chunks"); b.push(htable.clone()); }
                let at = n.len();
                n.extend(["p_dq", "p_dk", "p_dw", "p_dg"]);
                b.extend([vec![0u8; ht * hd * 2], vec![0u8; ht * hd * 2], vec![0u8; ht * hd * 2], vec![0u8; ht * hd * 4]]);
                hrun(k, &n, b).split_off(at)
            };
            let (wy90, wy103) = (run_wy(&wy_sm90), run_wy(&wy_ref));
            for (idx, lbl) in [(0, "wy.dq"), (1, "wy.dk"), (2, "wy.dw"), (3, "wy.dg")] {
                let (g, w) = if idx == 3 { (read_f32s(&wy90[idx]), read_f32s(&wy103[idx])) } else { (read_bf16s(&wy90[idx]), read_bf16s(&wy103[idx])) };
                assert_close(&format!("p={packed} {lbl}"), &g, &w, 8e-3);
            }
            // `ChunkWuBwd`: verify `Sm90a` (`wgmma`) and `Sm103a` (`ldmatrix.x4` + `mma.sync`
            // off-diagonal, staying 2 CTAs/SM at `Dk=Dv=128`) against independent `Sm86` `block.product`.
            let wub_sm90 = emit_recurrence_chunk_wu_bwd_ptx(mk_h(TargetSm::Sm90a, RecurrenceKernelKind::ChunkIntra, ChunkReadout::After, reads)).unwrap();
            assert!(
                has_wgmma_16(&wub_sm90),
                "Sm90a KDA cwu_bwd must emit pipelined wgmma m64n16k16 off-diagonal gram::pull"
            );
            let wub_sm103 = emit_recurrence_chunk_wu_bwd_ptx(mk_h(TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, ChunkReadout::After, reads)).unwrap();
            assert_eq!(
                wub_sm103.formal_abi.tma_expectations, wub_sm90.formal_abi.tma_expectations,
                "Sm103a cwu_bwd (packed={packed}) TMA expectations must match Sm90a"
            );
            assert_eq!(!wub_sm103.formal_abi.tma_expectations.is_empty(), !packed);
            let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let base_wub = derive_chunk_wu_bwd_layout(DecayKind::PerKeyDim, hd as u32, hd as u32, reads).unwrap();
            let b300_half = (b300.smem_per_sm / 2).saturating_sub(b300.reserved_smem_per_cta);
            if base_wub.total_bytes <= b300_half {
                assert!(
                    wub_sm103.smem_bytes <= b300_half,
                    "Sm103a KDA cwu_bwd (reads={reads}) must keep 2 CTAs/SM: {} > {b300_half}",
                    wub_sm103.smem_bytes
                );
            }
            assert!(
                has_g16_mma_sync(&wub_sm103),
                "Sm103a KDA cwu_bwd must emit ldmatrix.x4 + mma.sync off-diagonal gram::pull"
            );
            let oracle_facts = NvidiaTargetFacts { max_smem_bytes: base_wub.total_bytes, ..b300 };
            let wub_ref = emit_recurrence_chunk_wu_bwd_ptx_with_facts(
                mk_h(TargetSm::Sm103a, RecurrenceKernelKind::ChunkIntra, ChunkReadout::After, reads),
                oracle_facts,
            )
            .unwrap();
            assert!(
                !has_g16_mma_sync(&wub_ref),
                "base-SMEM oracle cwu_bwd must stay on block.product (no col_off)"
            );
            let run_wub = |k: &GeneratedKernel| {
                let mut n = vec!["p_k", "p_v", "p_beta", "p_g"];
                let mut b = vec![hk.clone(), hv.clone(), hbeta.clone(), hg.clone()];
                if reads { n.push("p_r"); b.push(hq.clone()); }
                n.extend(["p_a", "p_dw", "p_du"]);
                b.extend([ha.clone(), hdw.clone(), hdv.clone()]);
                if packed { n.push("p_chunks"); b.push(htable.clone()); }
                let at = n.len();
                n.extend(["p_dk", "p_dv", "p_dbeta", "p_dg"]);
                b.extend([vec![0u8; ht * hd * 2], vec![0u8; ht * hd * 2], vec![0u8; ht * 4], vec![0u8; ht * hd * 4]]);
                if reads { n.push("p_dr"); b.push(vec![0u8; ht * hd * 2]); }
                hrun(k, &n, b).split_off(at)
            };
            let (wu90, wu103, wu86) = (run_wub(&wub_sm90), run_wub(&wub_sm103), run_wub(&wub_ref));
            for (tag_sm, got) in [("sm90", &wu90), ("sm103", &wu103)] {
                for (idx, lbl, wide) in [(0, "wub.dk", false), (1, "wub.dv", false), (2, "wub.dbeta", true), (3, "wub.dg", true)] {
                    let (g, w) = if wide { (read_f32s(&got[idx]), read_f32s(&wu86[idx])) } else { (read_bf16s(&got[idx]), read_bf16s(&wu86[idx])) };
                    assert_close(&format!("{tag_sm} p={packed} r={reads} {lbl}"), &g, &w, 8e-3);
                }
                if reads {
                    assert_close(&format!("{tag_sm} p={packed} wub.dr"), &read_bf16s(&got[4]), &read_bf16s(&wu86[4]), 8e-3);
                }
            }
            // Verify `ChunkBwdWyKey` `mma.sync` off-diagonal on both `Sm103a` (`Dk=64, Dv=128`,
            // `core=true`, `!prefetch`) and `Sm86` (`Dk=128, Dv=64`, `core=false`, striped `prefetch`),
            // plus `Sm86` `ChunkWuBwd` (`Dk=64, Dv=64`, `core=false`, single-stripe `dw_off` reuse).
            if !packed {
                let mut s_wy64 = mk_h(TargetSm::Sm103a, RecurrenceKernelKind::ChunkBwdWyKey, readout, false);
                s_wy64.req.key_dim = 64;
                let k_wy64_103 = emit_recurrence_chunk_bwd_wy_key_ptx(s_wy64).unwrap();
                assert!(has_g16_mma_sync(&k_wy64_103), "Sm103a Dk=64 Dv=128 cbwd_wykey must emit mma.sync off-diag");
                let k_wy64_90 = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { target_sm: TargetSm::Sm90a, ..s_wy64 }).unwrap();
                let (hq64, hk64, hdv64, hst64, hdh64) = (
                    bf16_bytes(&hdraw(ht * 64, 11)), bf16_bytes(&hdraw(ht * 64, 13)),
                    bf16_bytes(&hdraw(ht * 64, 23)), f32_bytes(&hdraw(hnc * 64 * 128, 37)),
                    f32_bytes(&hdraw(hnc * 64 * 128, 41)),
                );
                let hg64 = f32_bytes(&(0..ht * 64).map(|i| -(((i / 64 % c + 1) * (1 + i % 64 % 9)) as f32) / 96.0).collect::<Vec<_>>());
                let run_wy_dim = |k: &GeneratedKernel, kd: usize, inputs: [&[u8]; 8]| {
                    let n = ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g", "p_dq", "p_dk", "p_dw", "p_dg"];
                    let mut b: Vec<Vec<u8>> = inputs.into_iter().map(ToOwned::to_owned).collect();
                    b.extend([vec![0u8; ht * kd * 2], vec![0u8; ht * kd * 2], vec![0u8; ht * kd * 2], vec![0u8; ht * kd * 4]]);
                    hrun(k, &n, b).split_off(8)
                };
                let (o103, o90) = (
                    run_wy_dim(&k_wy64_103, 64, [&hq64, &hk64, &hv, &hdo, &hst64, &hdh64, &hdv, &hg64]),
                    run_wy_dim(&k_wy64_90, 64, [&hq64, &hk64, &hv, &hdo, &hst64, &hdh64, &hdv, &hg64]),
                );
                for (idx, lbl) in [(0, "wy64.dq"), (1, "wy64.dk"), (3, "wy64.dg")] {
                    let (g, w) = if idx == 3 { (read_f32s(&o103[idx]), read_f32s(&o90[idx])) } else { (read_bf16s(&o103[idx]), read_bf16s(&o90[idx])) };
                    assert_close(lbl, &g, &w, 8e-3);
                }
                let mut s_wy86 = mk_h(TargetSm::Sm86, RecurrenceKernelKind::ChunkBwdWyKey, readout, false);
                s_wy86.req.value_dim = 16;
                let k_wy86 = emit_recurrence_chunk_bwd_wy_key_ptx(s_wy86).unwrap();
                assert!(has_g16_mma_sync(&k_wy86), "Sm86 striped Dk=128 Dv=16 cbwd_wykey must emit mma.sync off-diag");
                let k_wy86_ref = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { target_sm: TargetSm::Sm90a, ..s_wy86 }).unwrap();
                let (hv16, hdo16, hdv16, hst16, hdh16) = (
                    bf16_bytes(&hdraw(ht * 16, 17)), bf16_bytes(&hdraw(ht * 16, 19)),
                    bf16_bytes(&hdraw(ht * 16, 23)), f32_bytes(&hdraw(hnc * 128 * 16, 37)),
                    f32_bytes(&hdraw(hnc * 128 * 16, 41)),
                );
                let (o86, o90s) = (
                    run_wy_dim(&k_wy86, 128, [&hq, &hk, &hv16, &hdo16, &hst16, &hdh16, &hdv16, &hg]),
                    run_wy_dim(&k_wy86_ref, 128, [&hq, &hk, &hv16, &hdo16, &hst16, &hdh16, &hdv16, &hg]),
                );
                for (idx, lbl) in [(0, "wy86s.dq"), (1, "wy86s.dk"), (3, "wy86s.dg")] {
                    let (g, w) = if idx == 3 { (read_f32s(&o86[idx]), read_f32s(&o90s[idx])) } else { (read_bf16s(&o86[idx]), read_bf16s(&o90s[idx])) };
                    assert_close(lbl, &g, &w, 8e-3);
                }
                // Striped non-delta BF16 KDA (`Sm86 Dk=128 Dv=16`): verify actual striping
                // (`L_KEY_STRIPE:`) AND preserved KDA off-diagonal TC (`mma.sync` on `sa_off`/`sb_off`,
                // `hoist_v` yields `sa_off` cleanly) with exact `dQ`/`dK`/`dG` parity vs `Sm90a`.
                let mut s_hv = mk_h(TargetSm::Sm86, RecurrenceKernelKind::ChunkBwdWyKey, readout, false);
                s_hv.req.value_dim = 16;
                s_hv.req.delta_rule = false;
                let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
                let hv_plan = plan_recurrence_chunk_bwd_wy_key_with_facts(s_hv, sm86).unwrap();
                assert!(hv_plan.launch_plan.unwrap().key_dim < 128, "Sm86 Dk=128 Dv=16 KDA non-delta must be striped");
                let k_hv86 = emit_recurrence_chunk_bwd_wy_key_ptx(s_hv).unwrap();
                assert!(has_g16_mma_sync(&k_hv86), "Sm86 Dk=128 Dv=16 KDA non-delta must preserve offdiag TC");
                let k_hv90 = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec { target_sm: TargetSm::Sm90a, ..s_hv }).unwrap();
                let run_wy_lin16 = |k: &GeneratedKernel| {
                    let n = ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g", "p_dq", "p_dk", "p_dg"];
                    let b = vec![
                        hq.clone(), hk.clone(), hv16.clone(), hdo16.clone(),
                        hst16.clone(), hdh16.clone(), hg.clone(),
                        vec![0u8; ht * 128 * 2], vec![0u8; ht * 128 * 2], vec![0u8; ht * 128 * 4],
                    ];
                    hrun(k, &n, b).split_off(7)
                };
                let (ohv86, ohv90) = (run_wy_lin16(&k_hv86), run_wy_lin16(&k_hv90));
                for (idx, lbl) in [(0, "wy_hv86.dq"), (1, "wy_hv86.dk"), (2, "wy_hv86.dg")] {
                    let (g, w) = if idx == 2 { (read_f32s(&ohv86[idx]), read_f32s(&ohv90[idx])) } else { (read_bf16s(&ohv86[idx]), read_bf16s(&ohv90[idx])) };
                    assert_close(lbl, &g, &w, 8e-3);
                }
                let (hv64, hdw64) = (bf16_bytes(&hdraw(ht * 64, 17)), bf16_bytes(&hdraw(ht * 64, 29)));
                let mut s_wu86 = mk_h(TargetSm::Sm86, RecurrenceKernelKind::ChunkIntra, ChunkReadout::After, false);
                s_wu86.req.key_dim = 64;
                s_wu86.req.value_dim = 64;
                let k_wu86 = emit_recurrence_chunk_wu_bwd_ptx(s_wu86).unwrap();
                assert!(has_g16_mma_sync(&k_wu86), "Sm86 Dk=64 Dv=64 cwu_bwd must emit mma.sync off-diag");
                let k_wu90 = emit_recurrence_chunk_wu_bwd_ptx(ChunkRecurrenceBwdSpec { target_sm: TargetSm::Sm90a, ..s_wu86 }).unwrap();
                let run_wu64 = |k: &GeneratedKernel| {
                    let n = ["p_k", "p_v", "p_beta", "p_g", "p_a", "p_dw", "p_du", "p_dk", "p_dv", "p_dbeta", "p_dg"];
                    let b = vec![
                        hk64.clone(), hv64.clone(), hbeta.clone(), hg64.clone(), ha.clone(), hdw64.clone(), hdv64.clone(),
                        vec![0u8; ht * 64 * 2], vec![0u8; ht * 64 * 2], vec![0u8; ht * 4], vec![0u8; ht * 64 * 4],
                    ];
                    hrun(k, &n, b).split_off(7)
                };
                let (w86, w90) = (run_wu64(&k_wu86), run_wu64(&k_wu90));
                for (idx, lbl, wide) in [(0, "wu64.dk", false), (3, "wu64.dg", true)] {
                    let (g, w) = if wide { (read_f32s(&w86[idx]), read_f32s(&w90[idx])) } else { (read_bf16s(&w86[idx]), read_bf16s(&w90[idx])) };
                    assert_close(lbl, &g, &w, 8e-3);
                }
            }
        }
    }

    /// Behavioral witness for direct zero-cancellation step-decay gradients (`step_decay=true`)
    /// across stressed rated-scan regimes (`decays near zero`, `saturated gates`, `steep then mild`,
    /// `the decay bound`, `spread gates`, `aligned keys`, `resets on chunk edges`), `Before`/`Apart`
    /// readouts, striped `Dk=256`, `BF16`/`F16`/`F32` (TF32 & `accurate=true`), and delta-rule
    /// `ChunkBwdWyKey + ChunkWuBwd`, held to exact float64 token-by-token differentiation.
    #[test]
    fn step_decay_eliminates_cancellation_across_stressed_rated_and_delta_regimes() {
        let c = CHUNK as usize;
        let ln2 = std::f64::consts::LN_2;
        let rcp_ln2 = 1.0 / ln2;

        let f16_bits = |x: f32| -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = ((b >> 23) & 0xff) as i32 - 127;
            let frac = b & 0x7fffff;
            if exp < -14 {
                sign
            } else {
                sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
            }
        };
        let encode_io = |vals: &[f32], io: ReductionIoDType| -> Vec<u8> {
            match io {
                ReductionIoDType::F32 => f32_bytes(vals),
                ReductionIoDType::Bf16 => bf16_bytes(vals),
                ReductionIoDType::F16 => vals.iter().flat_map(|&x| f16_bits(x).to_le_bytes()).collect(),
            }
        };
        let quantize_io = |x: f32, io: ReductionIoDType| -> f64 {
            match io {
                ReductionIoDType::F32 => f64::from(x),
                ReductionIoDType::Bf16 => bf16(f64::from(x)),
                ReductionIoDType::F16 => {
                    let h = f16_bits(x);
                    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
                    let e = ((h >> 10) & 0x1f) as i32;
                    let m = (h & 0x3ff) as f64;
                    if e == 0 { 0.0 } else { sign * (1.0 + m / 1024.0) * 2.0f64.powi(e - 15) }
                }
            }
        };

        let mut seed = 0x2133_5bad_c0de_1234u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f64) / ((1u64 << 24) as f64)
        };

        #[derive(Clone, Copy)]
        enum Regime {
            DecaysNearZero,
            SaturatedGates,
            SteepThenMild,
            DecayBound,
            SpreadGates,
            AlignedKeys,
            ResetsOnEdges,
        }

        let run_kernel = run_chunk_test_kernel;

        let cases = [
            ("sm86_f32_decays_near_zero", TargetSm::Sm86, ReductionIoDType::F32, 16usize, 16usize, 70usize, Regime::DecaysNearZero, ChunkReadout::After, false, true),
            ("sm86_f32_saturated_gates", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::SaturatedGates, ChunkReadout::After, false, false),
            ("sm86_f32_steep_then_mild", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::SteepThenMild, ChunkReadout::After, false, true),
            ("sm86_f32_decay_bound", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::DecayBound, ChunkReadout::After, false, false),
            ("sm86_f32_spread_gates", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::SpreadGates, ChunkReadout::After, false, false),
            ("sm86_f32_acc_spread_gates", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::SpreadGates, ChunkReadout::After, true, false),
            ("sm86_f32_aligned_keys", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::AlignedKeys, ChunkReadout::After, false, false),
            ("sm86_f32_resets_on_edges", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::ResetsOnEdges, ChunkReadout::After, false, false),
            ("sm86_f32_acc_decays_near_zero", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 64, Regime::DecaysNearZero, ChunkReadout::After, true, false),
            ("sm86_f32_striped_dk256", TargetSm::Sm86, ReductionIoDType::F32, 256, 16, 64, Regime::DecaysNearZero, ChunkReadout::After, false, false),
            ("sm90a_bf16_decays_near_zero", TargetSm::Sm90a, ReductionIoDType::Bf16, 32, 32, 70, Regime::DecaysNearZero, ChunkReadout::After, false, false),
            ("sm90a_bf16_before", TargetSm::Sm90a, ReductionIoDType::Bf16, 32, 32, 70, Regime::DecayBound, ChunkReadout::Before, false, false),
            ("sm90a_bf16_apart4", TargetSm::Sm90a, ReductionIoDType::Bf16, 32, 32, 70, Regime::DecayBound, ChunkReadout::Apart { ranks: 4 }, false, false),
            ("sm103a_f16_decays_near_zero", TargetSm::Sm103a, ReductionIoDType::F16, 32, 32, 64, Regime::DecaysNearZero, ChunkReadout::After, false, false),
            ("sm86_f32_before", TargetSm::Sm86, ReductionIoDType::F32, 16, 16, 70, Regime::DecayBound, ChunkReadout::Before, false, false),
        ];

        for (label, sm, io, dk, dv, t, regime, readout, accurate, check_legacy_fails) in cases {
            let nc = t.div_ceil(c);
            let packed = matches!(regime, Regime::ResetsOnEdges);
            let starts: Vec<bool> = (0..t).map(|i| packed && (i % c == 0 || i % c == c - 1)).collect();
            let rate = -1.0f64;
            let mut a_step = vec![0.0f64; t];
            let mut beta = vec![1.0f32; t];
            for i in 0..t {
                let (a_val, b_val) = match regime {
                    Regime::DecaysNearZero => (-30.0 + 5.0 * (2.0 * draw() - 1.0), 30.0f64),
                    Regime::SaturatedGates => (-30.0, 30.0),
                    Regime::SteepThenMild => if i % 8 == 0 { (-1000.0, 1000.0) } else { (-0.02 + 0.01 * (2.0 * draw() - 1.0), 0.02) },
                    Regime::DecayBound => (-5.0, 5.0),
                    Regime::SpreadGates => {
                        let raw = 40.0 * draw() - 20.0;
                        let sp = if raw > 20.0 { raw } else { (1.0 + raw.exp()).ln() };
                        (rate * sp, sp)
                    }
                    Regime::AlignedKeys | Regime::ResetsOnEdges => (-0.5 - 0.5 * draw(), 0.5 + 0.5 * draw()),
                };
                a_step[i] = if starts[i] { 0.0 } else { a_val };
                beta[i] = b_val as f32;
            }
            let base_k: Vec<f32> = (0..dk).map(|_| (draw() - 0.5) as f32).collect();
            let q: Vec<f32> = (0..t * dk).map(|_| (draw() - 0.5) as f32).collect();
            let k: Vec<f32> = (0..t * dk)
                .map(|idx| {
                    if matches!(regime, Regime::AlignedKeys) {
                        base_k[idx % dk] + 1e-3 * (draw() - 0.5) as f32
                    } else {
                        (draw() - 0.5) as f32
                    }
                })
                .collect();
            let v: Vec<f32> = (0..t * dv).map(|_| (draw() - 0.5) as f32).collect();
            let v_eff: Vec<f32> = (0..t * dv).map(|idx| v[idx] * beta[idx / dv]).collect();
            let dout: Vec<f32> = (0..t * dv).map(|_| (draw() - 0.5) as f32).collect();
            let h0: Vec<f32> = (0..dk * dv).map(|_| (draw() - 0.5) as f32 * 0.25).collect();
            let dfinal: Vec<f32> = (0..dk * dv).map(|_| (draw() - 0.5) as f32 * 0.25).collect();

            let mut g_b2 = vec![0.0f32; t];
            let mut table_bytes = Vec::new();
            for ch in 0..nc {
                let (start, n) = (ch * c, (t - ch * c).min(c));
                let mut m = 0u64;
                let mut acc = 0.0f64;
                for a in 0..n {
                    let step = start + a;
                    if starts[step] {
                        m |= 1u64 << a;
                        acc = 0.0;
                    } else {
                        acc += a_step[step] * rcp_ln2;
                    }
                    g_b2[step] = acc as f32;
                }
                for w in [start as i32, n as i32, m as i32, (m >> 32) as i32] {
                    table_bytes.extend_from_slice(&w.to_le_bytes());
                }
            }

            let mk_spec = |kind: RecurrenceKernelKind, step_decay: bool| {
                let base = wu_spec(sm, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
                ChunkRecurrenceBwdSpec {
                    requested_key_heads: 1,
                    requested_chunks: if packed { nc as u32 } else { 0 },
                    gated: matches!(kind, RecurrenceKernelKind::ChunkState),
                    readout: if matches!(kind, RecurrenceKernelKind::ChunkState) { ChunkReadout::After } else { readout },
                    step_decay,
                    ..ChunkRecurrenceBwdSpec::plain(
                        sm,
                        io,
                        RecurrencePlanRequest {
                            kind,
                            dtype: io.to_mma_dtype(),
                            delta_rule: false,
                            batch: 1,
                            num_heads: 1,
                            has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                            has_state_out: matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh),
                            accurate,
                            ..base.req
                        },
                    )
                }
            };
            let with_table = |names: &[&'static str], mut bufs: Vec<Vec<u8>>| {
                let mut n = names.to_vec();
                if packed { n.push("p_chunks"); bufs.push(table_bytes.clone()); }
                (n, bufs)
            };

            let q_b = encode_io(&q, io);
            let k_b = encode_io(&k, io);
            let v_b = encode_io(&v, io);
            let veff_b = encode_io(&v_eff, io);
            let do_b = encode_io(&dout, io);
            let g_b = f32_bytes(&g_b2);
            let eb = io.element_bytes() as usize;

            let h_kern = emit_recurrence_chunk_fwd_h_ptx(mk_spec(RecurrenceKernelKind::ChunkState, false)).unwrap();
            let (_, [hx, hy]) = state_blocks_and_grid(&h_kern, 1);
            let (mut hn, mut hb) = with_table(
                &["p_k", "p_u", "p_beta", "p_g", "p_h0"],
                vec![k_b.clone(), v_b, f32_bytes(&beta), g_b.clone(), f32_bytes(&h0)],
            );
            let hc_at = hn.len();
            hn.extend(["p_h_chunks", "p_h_final"]);
            hb.extend([vec![0u8; nc * dk * dv * 4], vec![0u8; dk * dv * 4]]);
            let hc_bytes = run_kernel(&h_kern, [hx, hy, 1], 1, t, &hn, hb)[hc_at].clone();

            let dq_kern = emit_recurrence_chunk_bwd_dq_dh_ptx(mk_spec(RecurrenceKernelKind::ChunkBwdDqDh, false)).unwrap();
            let (_, [dx, dy]) = state_blocks_and_grid(&dq_kern, 1);
            let (mut dn, mut db) = with_table(
                &["p_q", "p_k", "p_do", "p_g", "p_dh_final"],
                vec![q_b.clone(), k_b.clone(), do_b.clone(), g_b.clone(), f32_bytes(&dfinal)],
            );
            let dhc_at = dn.len();
            dn.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
            db.extend([vec![0u8; nc * dk * dv * 4], vec![0u8; dk * dv * 4], vec![0u8; t * dv * eb]]);
            let dhc_bytes = run_kernel(&dq_kern, [dx, dy, 1], 1, t, &dn, db)[dhc_at].clone();

            let run_wy = |step_decay: bool| -> Vec<f32> {
                let wy_kern = emit_recurrence_chunk_bwd_wy_key_ptx(mk_spec(RecurrenceKernelKind::ChunkBwdWyKey, step_decay)).unwrap();
                let (mut wn, mut wb) = with_table(
                    &["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g"],
                    vec![q_b.clone(), k_b.clone(), veff_b.clone(), do_b.clone(), hc_bytes.clone(), dhc_bytes.clone(), g_b.clone()],
                );
                let out_at = wn.len();
                wn.extend(["p_dq", "p_dk", "p_dg"]);
                wb.extend([vec![0u8; t * dk * eb], vec![0u8; t * dk * eb], vec![0u8; t * 4]]);
                read_f32s(&run_kernel(&wy_kern, [nc as u32, 1, 1], 1, t, &wn, wb)[out_at + 2])
            };

            let got_dg = run_wy(true);
            let q64: Vec<f64> = q.iter().map(|&x| quantize_io(x, io)).collect();
            let k64: Vec<f64> = k.iter().map(|&x| quantize_io(x, io)).collect();
            let veff64: Vec<f64> = v_eff.iter().map(|&x| quantize_io(x, io)).collect();
            let do64: Vec<f64> = dout.iter().map(|&x| quantize_io(x, io)).collect();
            let h0_64: Vec<f64> = h0.iter().map(|&x| f64::from(x)).collect();
            let df_64: Vec<f64> = dfinal.iter().map(|&x| f64::from(x)).collect();
            // Differentiate the exact per-step exponents encoded in the FP32 `g_b2` input passed to the
            // kernels, isolating kernel accuracy from FP32 cumulative-sum rounding across 64 steep steps.
            let a_ref: Vec<f64> = (0..t)
                .map(|i| {
                    if starts[i] {
                        0.0
                    } else if i % c == 0 {
                        f64::from(g_b2[i]) * ln2
                    } else {
                        (f64::from(g_b2[i]) - f64::from(g_b2[i - 1])) * ln2
                    }
                })
                .collect();
            let (_, _, want_dg) = linear_f64_forward_and_step_dg(&LinearF64Input {
                t, dk, dv, c, q: &q64, k: &k64, v_eff: &veff64, dout: &do64,
                a_step: &a_ref, h0: &h0_64, dfinal: &df_64, starts: &starts, readout,
            });

            let want_rate: f64 = want_dg.iter().zip(&beta).map(|(&dg, &b)| dg * f64::from(b)).sum();
            let rate_l1: f64 = want_dg.iter().zip(&beta).map(|(&dg, &b)| (dg * f64::from(b)).abs()).sum();
            let got_rate: f64 = got_dg.iter().zip(&beta).map(|(&dg, &b)| f64::from(dg) * f64::from(b)).sum();
            let tol = match (io, accurate) {
                (ReductionIoDType::F32, true) => 5e-5,
                (ReductionIoDType::F32, false) => 5e-3,
                _ => 2.5e-2,
            };
            // Normalize `d_rate` error by `rate_l1 = sum |dg_i * beta_i|` (the dot product's true
            // condition scale) so random-sign cancellation across 64..70 tokens does not amplify a
            // 1-ULP mantissa error while keeping full sensitivity to steep-decay cancellation (where
            // `rate_l1` itself is `~1e-9..1e-13`).
            let rate_err = (got_rate - want_rate).abs() / rate_l1.max(1e-30);
            assert!(
                rate_err <= tol,
                "{label}: step_decay d_rate = {got_rate:e}, float64 = {want_rate:e}, l1 = {rate_l1:e}, rel_err = {rate_err:e} > {tol:e}"
            );
            let dg_scale = want_dg.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
            for (i, (&gval, &wval)) in got_dg.iter().zip(&want_dg).enumerate() {
                assert!(
                    (f64::from(gval) - wval).abs() <= tol * dg_scale,
                    "{label}: step_decay dg[{i}] = {gval:e}, float64 = {wval:e}, scale = {dg_scale:e}"
                );
                if matches!(regime, Regime::SteepThenMild) && i > 0 && i % 8 == 0 {
                    assert_eq!(gval, 0.0, "{label}: steep token {i} must have exact 0.0 dg, got {gval:e}");
                }
                if starts[i] {
                    assert_eq!(gval, 0.0, "{label}: reset token {i} must have exact 0.0 dg, got {gval:e}");
                }
            }

            if check_legacy_fails {
                // Prove the unfixed `step_decay=false` + reverse-cumsum path reproduces the exact catastrophe!
                let legacy_raw = run_wy(false);
                let mut legacy_dg = vec![0.0f32; t];
                for ch in 0..nc {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let mut run_sum = 0.0f32;
                    for a in (0..n).rev() {
                        run_sum += legacy_raw[start + a] * (rcp_ln2 as f32);
                        legacy_dg[start + a] = run_sum;
                    }
                }
                let legacy_rate: f64 = legacy_dg.iter().zip(&beta).map(|(&dg, &b)| f64::from(dg) * f64::from(b)).sum();
                let legacy_err = (legacy_rate - want_rate).abs() / want_rate.abs().max(1e-30);
                assert!(
                    legacy_err > 100.0 * tol,
                    "{label}: expected legacy step_decay=false to exhibit cancellation failure, got rel_err={legacy_err:e}"
                );
            }
        }

        // Pinned striped F16 steep-decay witness across all striped `ChunkBwdWyKey` staging modes:
        // `Sm86 F16 Dk=256`, `Dv={16,64,128}` x `delta_rule={false,true}` (`Dv=16`: 2-stage `(Q,K)`
        // ring + hoisted `dO` + hoisted `V_new` on `!delta_rule`; `Dv=64`: 1-stage + hoisted `dO`;
        // `Dv=128` pinned `requested_value_block=64`: true multi-V-block `!single` without hoisting).
        // Uses stripe-distinct `Q`/`K` weights, nonzero `h_chunks`/`dh_chunks`, and a partial final
        // token chunk (`T=70` -> chunk 0 full 64 tokens + chunk 1 partial 6 tokens) verifying later-
        // stripe `dQ`/`dK` from the QK ring, hoisted `V_new` preservation across `pairs.finish`,
        // `dG` steep-decay accuracy, and `dW` parity against unstriped `Sm103a`.
        let read_f16s = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect()
        };
        let check_near = |lbl: &str, got: &[f32], want: &[f32], tol: f32| {
            assert_eq!(got.len(), want.len(), "{lbl} len mismatch");
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(
                    g.is_finite() && (g - w).abs() <= tol,
                    "{lbl}[{i}] mismatch: got={g} want={w} (tol={tol})"
                );
            }
        };
        for (dv, req_vb, expect_stages) in [(16usize, 0u32, 2u32), (64usize, 0u32, 1u32), (128usize, 64u32, 1u32)] {
            for delta_rule in [false, true] {
                let (dk, t, nc) = (256usize, 70usize, 2usize);
                let vc = dv - 1;
                let mut q = vec![0.0f32; t * dk];
                let mut k = vec![0.0f32; t * dk];
                let mut v = vec![0.0f32; t * dv];
                let mut dout = vec![0.0f32; t * dv];
                let mut dv_new = vec![0.0f32; t * dv];
                let mut h_chunks = vec![0.0f32; nc * dk * dv];
                let mut dh_chunks = vec![0.0f32; nc * dk * dv];
                // Chunk 0: exact steep-decay probe at tokens 0..1 with stripe-distinct Q/K scales
                // (stripe s = d/64 carries distinct weights so mixing Q/K stages fails `dQ`/`dK`!).
                for d in 0..dk {
                    let stripe_scale = match d / 64 {
                        0 => 0.25f32,
                        1 => 0.75f32,
                        2 => 1.25f32,
                        _ => 1.75f32,
                    };
                    q[dk + d] = stripe_scale;
                    k[d] = 1.0;
                    // Partial final chunk (chunk 1, tokens 64..70): active tokens 64..66 with
                    // nonzero entering/leaving state so `pairs.finish` & hoisted `V_new` interact.
                    q[65 * dk + d] = 0.5 * stripe_scale;
                    k[64 * dk + d] = 0.5;
                    h_chunks[dk * dv + d * dv + vc] = 0.25 * stripe_scale;
                    dh_chunks[dk * dv + d * dv + vc] = 0.5 * stripe_scale;
                }
                v[vc] = 1.0;
                v[64 * dv + vc] = 0.75;
                dout[dv + vc] = 1.0;
                dout[65 * dv + vc] = 0.5;
                if delta_rule {
                    dv_new[vc] = 1.0;
                    dv_new[64 * dv + vc] = 0.5;
                }
                let mut g_b2 = vec![-26.0f32; t];
                g_b2[0] = 0.0;
                for (i, slot) in g_b2[64..t].iter_mut().enumerate() {
                    *slot = -0.25 * (i as f32);
                }
                let base = wu_spec(TargetSm::Sm86, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
                let spec = ChunkRecurrenceBwdSpec {
                    requested_key_heads: 1,
                    step_decay: true,
                    ..ChunkRecurrenceBwdSpec::plain(
                        TargetSm::Sm86,
                        ReductionIoDType::F16,
                        RecurrencePlanRequest {
                            kind: RecurrenceKernelKind::ChunkBwdWyKey,
                            dtype: MmaDType::F16,
                            delta_rule,
                            batch: 1,
                            num_heads: 1,
                            requested_value_block: req_vb,
                            ..base.req
                        },
                    )
                };
                let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
                let wy_plan = plan_recurrence_chunk_bwd_wy_key_with_facts(spec, sm86).unwrap();
                let lp = wy_plan.launch_plan.unwrap();
                assert_eq!(lp.stages, expect_stages, "Sm86 F16 Dk=256 Dv={dv} delta={delta_rule} stages");
                assert!(lp.key_dim < dk as u32, "Sm86 F16 Dk=256 Dv={dv} must stripe key_dim");
                if req_vb > 0 {
                    assert_eq!(lp.value_block, req_vb, "Dv=128 witness must execute multi-V-block vb={req_vb}");
                }
                let wy_k = emit_recurrence_chunk_bwd_wy_key_ptx(spec).unwrap();
                let ref_spec = ChunkRecurrenceBwdSpec {
                    target_sm: TargetSm::Sm90a,
                    req: RecurrencePlanRequest { requested_value_block: 0, ..spec.req },
                    ..spec
                };
                let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
                let ref_plan = plan_recurrence_chunk_bwd_wy_key_with_facts(ref_spec, sm90).unwrap();
                assert_eq!(ref_plan.launch_plan.unwrap().key_dim, dk as u32, "Sm90a reference must be unstriped");
                let ref_k = emit_recurrence_chunk_bwd_wy_key_ptx(ref_spec).unwrap();
                let run_striped_case = |kern: &GeneratedKernel| {
                    let mut names = vec!["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks"];
                    let mut bufs = vec![
                        encode_io(&q, ReductionIoDType::F16),
                        encode_io(&k, ReductionIoDType::F16),
                        encode_io(&v, ReductionIoDType::F16),
                        encode_io(&dout, ReductionIoDType::F16),
                        f32_bytes(&h_chunks),
                        f32_bytes(&dh_chunks),
                    ];
                    if delta_rule {
                        names.push("p_dv_new");
                        bufs.push(encode_io(&dv_new, ReductionIoDType::F16));
                    }
                    names.extend(["p_g", "p_dq", "p_dk"]);
                    bufs.extend([f32_bytes(&g_b2), vec![0u8; t * dk * 2], vec![0u8; t * dk * 2]]);
                    let dq_slot = bufs.len() - 2;
                    let dk_slot = bufs.len() - 1;
                    let dw_slot = if delta_rule {
                        let s = bufs.len();
                        names.push("p_dw");
                        bufs.push(vec![0u8; t * dk * 2]);
                        Some(s)
                    } else {
                        None
                    };
                    let dg_slot = bufs.len();
                    names.push("p_dg");
                    bufs.push(vec![0u8; t * 4]);
                    let out = run_kernel(kern, [nc as u32, 1, 1], 1, t, &names, bufs);
                    (out, dq_slot, dk_slot, dw_slot, dg_slot)
                };
                let (wy_out, dq_slot, dk_slot, dw_slot, dg_slot) = run_striped_case(&wy_k);
                let (ref_out, _, _, _, _) = run_striped_case(&ref_k);
                // Verify later-stripe dQ and dK (stripes 1..3 + partial final chunk 1) match reference!
                check_near(
                    &format!("striped_f16_dv{dv}_d{delta_rule}.dq"),
                    &read_f16s(&wy_out[dq_slot]),
                    &read_f16s(&ref_out[dq_slot]),
                    2e-2,
                );
                check_near(
                    &format!("striped_f16_dv{dv}_d{delta_rule}.dk"),
                    &read_f16s(&wy_out[dk_slot]),
                    &read_f16s(&ref_out[dk_slot]),
                    2e-2,
                );
                let dg = read_f32s(&wy_out[dg_slot]);
                let dg_ref = read_f32s(&ref_out[dg_slot]);
                check_near(
                    &format!("striped_f16_dv{dv}_d{delta_rule}.dg"),
                    &dg,
                    &dg_ref,
                    2e-2,
                );
                // Chunk 0 has zero H/dH and mean stripe_scale = 1.0 => Q[1]·K[0] = 256 -> d_a1 = 2^-18.
                let want_dg1 = 2.0f32.powi(-18);
                assert!(
                    (dg[1] - want_dg1).abs() <= 2e-2 * want_dg1,
                    "striped F16 Dv={dv} delta={delta_rule} steep decay underflowed: dg[1] = {:e}, want {:e}",
                    dg[1], want_dg1
                );
                if let Some(s) = dw_slot {
                    check_near(
                        &format!("striped_f16_dv{dv}_d{delta_rule}.dw"),
                        &read_f16s(&wy_out[s]),
                        &read_f16s(&ref_out[s]),
                        2e-2,
                    );
                }
            }
        }

        // Delta-rule (`ChunkBwdWyKey(step_decay=true)` + `ChunkWuBwd(step_decay=true)`) on `PerHead`
        // (dense moderate, packed with tail `T=70`, and dense steep `-20.0` where `dg ~ 1e-9`),
        // held to independent float64 token-by-token truth with true relative scale (no `1.0` floor).
        for (packed, steep) in [(false, false), (true, false), (false, true)] {
            let (dk, dv, t) = (32usize, 32usize, 70usize);
            let nc = t.div_ceil(c);
            let masks: [u64; 2] = if packed { [1u64 | (1u64 << 23), 1u64 << 3] } else { [0, 0] };
            let mut table_bytes = Vec::new();
            for (ch, &m) in masks.iter().enumerate() {
                let (start, n) = ((ch * c) as i32, (t - ch * c).min(c) as i32);
                for w in [start, n, m as i32, (m >> 32) as i32] {
                    table_bytes.extend_from_slice(&w.to_le_bytes());
                }
            }
            let q = unit_keys(&mut draw, t, dk);
            let k = unit_keys(&mut draw, t, dk);
            let v: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16((draw() - 0.5) * 0.6) as f32).collect();
            let dout: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16((draw() - 0.5) * 0.6) as f32).collect();
            let beta: Vec<f32> = (0..ROWS * t).map(|_| (0.15 + 0.55 * draw()) as f32).collect();
            let h0: Vec<f32> = (0..ROWS * dk * dv).map(|_| (draw() - 0.5) as f32 * 0.2).collect();
            let dhf: Vec<f32> = (0..ROWS * dk * dv).map(|_| (draw() - 0.5) as f32 * 0.2).collect();
            let mut a_step = vec![0.0f64; ROWS * t];
            let mut g = vec![0.0f32; ROWS * t];
            let mut starts_row = vec![false; t];
            for row in 0..ROWS {
                for (ch, &m) in masks.iter().enumerate() {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let doc = row_documents(m);
                    let mut run = 0.0f64;
                    for a in 0..n {
                        let idx = row * t + start + a;
                        let is_reset = (a == 0 && (m & 1 != 0)) || (a > 0 && doc[a] != doc[a - 1]);
                        if row == 0 { starts_row[start + a] = is_reset; }
                        if is_reset {
                            run = 0.0;
                            a_step[idx] = 0.0;
                        } else {
                            let step_a = if steep { -20.0 + 2.0 * (2.0 * draw() - 1.0) } else { -0.35 - 0.45 * draw() };
                            a_step[idx] = step_a;
                            run += step_a * rcp_ln2;
                        }
                        g[idx] = run as f32;
                    }
                }
            }
            let laid_q = bf16_bytes(&tokens(&q, KEY_HEADS, t, dk));
            let laid_k = bf16_bytes(&tokens(&k, KEY_HEADS, t, dk));
            let laid_v = bf16_bytes(&tokens(&v, HEADS, t, dv));
            let laid_do = bf16_bytes(&tokens(&dout, HEADS, t, dv));
            let laid_beta = f32_bytes(&tokens(&beta, HEADS, t, 1));
            let laid_g = f32_bytes(&tokens(&g, HEADS, t, 1));
            let mut tbl_all = Vec::new();
            for _ in 0..BATCH { tbl_all.extend_from_slice(&table_bytes); }
            let with_table = |names: &[&'static str], mut bufs: Vec<Vec<u8>>| {
                let mut n = names.to_vec();
                if packed { n.push("p_chunks"); bufs.push(tbl_all.clone()); }
                (n, bufs)
            };
            let req_chunks = if packed { nc as u32 } else { 0 };
            let mk = |kind: RecurrenceKernelKind, step_decay: bool| ChunkRecurrenceBwdSpec {
                requested_chunks: req_chunks,
                step_decay,
                req: RecurrencePlanRequest {
                    kind,
                    has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                    has_state_out: matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh),
                    ..wu_spec(TargetSm::Sm90a, DecayKind::PerHead, t as u32, dk as u32, dv as u32).req
                },
                ..wu_spec(TargetSm::Sm90a, DecayKind::PerHead, t as u32, dk as u32, dv as u32)
            };

            let wu_k = emit_recurrence_chunk_fwd_wu_ptx(mk(RecurrenceKernelKind::ChunkIntra, false)).unwrap();
            let (mut n, mut b) = with_table(&["p_k", "p_v", "p_beta", "p_g"], vec![laid_k.clone(), laid_v.clone(), laid_beta.clone(), laid_g.clone()]);
            let at = n.len();
            n.extend(["p_w", "p_u", "p_a"]);
            b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * t * c * 2]]);
            let wu_out = run_kernel(&wu_k, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
            let (w_b, u_b, a_b) = (wu_out[at].clone(), wu_out[at + 1].clone(), wu_out[at + 2].clone());

            let h_k = emit_recurrence_chunk_fwd_h_ptx(mk(RecurrenceKernelKind::ChunkState, false)).unwrap();
            let (_, [hx, hy]) = state_blocks_and_grid(&h_k, ROWS as u32);
            let (mut n, mut b) = with_table(&["p_k", "p_w", "p_u", "p_g", "p_h0"], vec![laid_k.clone(), w_b.clone(), u_b, laid_g.clone(), f32_bytes(&h0)]);
            let at = n.len();
            n.extend(["p_h_chunks", "p_v_new", "p_h_final"]);
            b.extend([vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * dk * dv * 4]]);
            let h_out = run_kernel(&h_k, [hx, hy, 1], BATCH as u32, t, &n, b);
            let (hc_b, vn_b) = (h_out[at].clone(), h_out[at + 1].clone());

            let dq_k = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh, false)).unwrap();
            let (_, [dx, dy]) = state_blocks_and_grid(&dq_k, ROWS as u32);
            let (mut n, mut b) = with_table(&["p_q", "p_k", "p_do", "p_w", "p_g", "p_dh_final"], vec![laid_q.clone(), laid_k.clone(), laid_do.clone(), w_b, laid_g.clone(), f32_bytes(&dhf)]);
            let at = n.len();
            n.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
            b.extend([vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4], vec![0u8; ROWS * t * dv * 2]]);
            let dq_out = run_kernel(&dq_k, [dx, dy, 1], BATCH as u32, t, &n, b);
            let (dhc_b, dvn_b) = (dq_out[at].clone(), dq_out[at + 2].clone());

            let wy_k = emit_recurrence_chunk_bwd_wy_key_ptx(mk(RecurrenceKernelKind::ChunkBwdWyKey, true)).unwrap();
            let (mut n, mut b) = with_table(&["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g"], vec![laid_q, laid_k.clone(), vn_b, laid_do, hc_b, dhc_b, dvn_b.clone(), laid_g.clone()]);
            let at = n.len();
            n.extend(["p_dq", "p_dk", "p_dw", "p_dg"]);
            b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * 4]]);
            let wy_out = run_kernel(&wy_k, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
            let (dw_b, sd_wy) = (wy_out[at + 2].clone(), head_rows(&read_f32s(&wy_out[at + 3]), HEADS, t, 1));

            let wub_k = emit_recurrence_chunk_wu_bwd_ptx(mk(RecurrenceKernelKind::ChunkIntra, true)).unwrap();
            let (mut n, mut b) = with_table(&["p_k", "p_v", "p_beta", "p_g", "p_a", "p_dw", "p_du"], vec![laid_k, laid_v, laid_beta, laid_g, a_b, dw_b, dvn_b]);
            let at = n.len();
            n.extend(["p_dk", "p_dv", "p_dbeta", "p_dg"]);
            b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * t * 4], vec![0u8; ROWS * t * 4]]);
            let wub_out = run_kernel(&wub_k, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
            let sd_wu = head_rows(&read_f32s(&wub_out[at + 3]), HEADS, t, 1);

            for row in 0..ROWS {
                let (_, want) = delta_row_bf16_f64_truth(row, t, dk, dv, &q, &k, &v, &beta, &dout, &a_step, &h0, &dhf, &starts_row);
                let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                assert!(scale > 0.0, "delta packed={packed} steep={steep} row={row} must have nonzero truth");
                for step in 0..t {
                    let idx = row * t + step;
                    if starts_row[step] {
                        assert_eq!(sd_wy[idx], 0.0, "packed={packed} reset wy[{idx}] must be 0");
                        assert_eq!(sd_wu[idx], 0.0, "packed={packed} reset wu[{idx}] must be 0");
                    } else {
                        let got = f64::from(sd_wy[idx] + sd_wu[idx]);
                        assert!(
                            got.is_finite() && (got - want[step]).abs() <= 3e-2 * scale,
                            "delta packed={packed} steep={steep} row={row} t={step} got={got:e} want={:e} scale={scale:e}",
                            want[step]
                        );
                    }
                }
            }
        }
    }

    struct LinearF64Input<'a> {
        t: usize,
        dk: usize,
        dv: usize,
        c: usize,
        q: &'a [f64],
        k: &'a [f64],
        v_eff: &'a [f64],
        dout: &'a [f64],
        a_step: &'a [f64],
        h0: &'a [f64],
        dfinal: &'a [f64],
        starts: &'a [bool],
        readout: ChunkReadout,
    }

    /// Independent float64 forward output, final state, and per-step natural-log decay gradient
    /// for the linear rule with arbitrary `readout` and mid-sequence document resets.
    fn linear_f64_forward_and_step_dg(inp: &LinearF64Input<'_>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (t, dk, dv, c) = (inp.t, inp.dk, inp.dv, inp.c);
        let mut h_pre = vec![0.0f64; t * dk * dv];
        let mut out = vec![0.0f64; t * dv];
        let mut state = inp.h0.to_vec();
        let apart = match inp.readout {
            ChunkReadout::Apart { ranks } => Some(ranks as usize),
            _ => None,
        };
        let mut group_state = vec![0.0f64; dk * dv];
        for step in 0..t {
            if inp.starts[step] {
                state.fill(0.0);
                group_state.fill(0.0);
            }
            if let Some(r) = apart && step % r == 0 {
                group_state.copy_from_slice(&state);
            }
            h_pre[step * dk * dv..(step + 1) * dk * dv].copy_from_slice(&state);
            let dec = inp.a_step[step].exp();
            if apart.is_some() {
                for x in &mut group_state {
                    *x *= dec;
                }
            }
            if inp.readout == ChunkReadout::Before {
                for e in 0..dv {
                    out[step * dv + e] = (0..dk).map(|d| inp.q[step * dk + d] * state[d * dv + e]).sum();
                }
            }
            for d in 0..dk {
                for e in 0..dv {
                    state[d * dv + e] = state[d * dv + e] * dec + inp.k[step * dk + d] * inp.v_eff[step * dv + e];
                }
            }
            if inp.readout == ChunkReadout::After {
                for e in 0..dv {
                    out[step * dv + e] = (0..dk).map(|d| inp.q[step * dk + d] * state[d * dv + e]).sum();
                }
            } else if apart.is_some() {
                for e in 0..dv {
                    out[step * dv + e] = (0..dk).map(|d| inp.q[step * dk + d] * group_state[d * dv + e]).sum();
                }
            }
        }
        let h_final = state;
        let mut d_a = vec![0.0f64; t];
        match inp.readout {
            ChunkReadout::After | ChunkReadout::Before => {
                let mut dh = inp.dfinal.to_vec();
                for step in (0..t).rev() {
                    if inp.readout == ChunkReadout::After {
                        for d in 0..dk {
                            for e in 0..dv {
                                dh[d * dv + e] += inp.q[step * dk + d] * inp.dout[step * dv + e];
                            }
                        }
                    }
                    let dec = inp.a_step[step].exp();
                    let mut da = 0.0f64;
                    let mut prev = vec![0.0f64; dk * dv];
                    for d in 0..dk {
                        for e in 0..dv {
                            let hp = h_pre[step * dk * dv + d * dv + e];
                            da += dh[d * dv + e] * hp * dec;
                            prev[d * dv + e] = dh[d * dv + e] * dec;
                        }
                    }
                    d_a[step] = da;
                    if inp.readout == ChunkReadout::Before {
                        for d in 0..dk {
                            for e in 0..dv {
                                prev[d * dv + e] += inp.q[step * dk + d] * inp.dout[step * dv + e];
                            }
                        }
                    }
                    if inp.starts[step] {
                        prev.fill(0.0);
                    }
                    dh = prev;
                }
            }
            ChunkReadout::Apart { ranks } => {
                let r = ranks as usize;
                let nc = t.div_ceil(c);
                let mut dh_exit = inp.dfinal.to_vec();
                for ch in (0..nc).rev() {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let mut doc = vec![0usize; n];
                    let mut cur = 0usize;
                    for a in 0..n {
                        if a > 0 && inp.starts[start + a] { cur += 1; }
                        doc[a] = cur;
                    }
                    let last_doc = doc[n - 1];
                    let one_doc = last_doc == 0;
                    let span_sum = |lo_excl: usize, hi_incl: usize| -> f64 {
                        (lo_excl + 1..=hi_incl).map(|u| inp.a_step[start + u]).sum()
                    };
                    let prefix_sum = |hi_incl: usize| -> f64 {
                        (0..=hi_incl).map(|u| inp.a_step[start + u]).sum()
                    };
                    let h_in = &h_pre[start * dk * dv..(start + 1) * dk * dv];
                    if one_doc {
                        let tot_dec = prefix_sum(n - 1).exp();
                        let dtot: f64 = (0..dk * dv).map(|idx| h_in[idx] * dh_exit[idx] * tot_dec).sum();
                        for x in &mut d_a[start..start + n] { *x += dtot; }
                    }
                    for i in 0..n {
                        if doc[i] == 0 {
                            let dec = prefix_sum(i).exp();
                            let mut dot = 0.0f64;
                            for d in 0..dk {
                                for e in 0..dv {
                                    dot += inp.q[(start + i) * dk + d] * h_in[d * dv + e] * inp.dout[(start + i) * dv + e] * dec;
                                }
                            }
                            for x in &mut d_a[start..=start + i] { *x += dot; }
                        }
                        if doc[i] == last_doc {
                            let dec = span_sum(i, n - 1).exp();
                            let mut dot = 0.0f64;
                            for d in 0..dk {
                                for e in 0..dv {
                                    dot += inp.k[(start + i) * dk + d] * inp.v_eff[(start + i) * dv + e] * dh_exit[d * dv + e] * dec;
                                }
                            }
                            for x in &mut d_a[start + i + 1..start + n] { *x += dot; }
                        }
                        let lim = (i / r) * r;
                        for j in 0..lim {
                            if doc[j] == doc[i] {
                                let dec = span_sum(j, i).exp();
                                let qk: f64 = (0..dk).map(|d| inp.q[(start + i) * dk + d] * inp.k[(start + j) * dk + d]).sum();
                                let dov: f64 = (0..dv).map(|e| inp.dout[(start + i) * dv + e] * inp.v_eff[(start + j) * dv + e]).sum();
                                let term = qk * dov * dec;
                                for x in &mut d_a[start + j + 1..=start + i] { *x += term; }
                            }
                        }
                    }
                    let mut dh_prev = vec![0.0f64; dk * dv];
                    if one_doc {
                        let tot_dec = prefix_sum(n - 1).exp();
                        for (dst, &src) in dh_prev.iter_mut().zip(&dh_exit) { *dst = src * tot_dec; }
                    }
                    for i in 0..n {
                        if doc[i] == 0 {
                            let dec = prefix_sum(i).exp();
                            for d in 0..dk {
                                for e in 0..dv {
                                    dh_prev[d * dv + e] += inp.q[(start + i) * dk + d] * inp.dout[(start + i) * dv + e] * dec;
                                }
                            }
                        }
                    }
                    if inp.starts[start] { dh_prev.fill(0.0); }
                    dh_exit = dh_prev;
                }
            }
        }
        (out, h_final, d_a)
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_row_bf16_f64_truth(
        row: usize, t: usize, dk: usize, dv: usize,
        q: &[f32], k: &[f32], v: &[f32], beta: &[f32], dout: &[f32],
        a_step: &[f64], h0: &[f32], dhf: &[f32], starts_row: &[bool],
    ) -> (Vec<f64>, Vec<f64>) {
        let kh = (row / HEADS) * KEY_HEADS + (row % HEADS) / (HEADS / KEY_HEADS);
        let q64: Vec<f64> = q[kh * t * dk..(kh + 1) * t * dk].iter().map(|&x| bf16(f64::from(x))).collect();
        let k64: Vec<f64> = k[kh * t * dk..(kh + 1) * t * dk].iter().map(|&x| bf16(f64::from(x))).collect();
        let v64: Vec<f64> = v[row * t * dv..(row + 1) * t * dv].iter().map(|&x| bf16(f64::from(x))).collect();
        let do64: Vec<f64> = dout[row * t * dv..(row + 1) * t * dv].iter().map(|&x| bf16(f64::from(x))).collect();
        let b64: Vec<f64> = beta[row * t..(row + 1) * t].iter().map(|&x| f64::from(x)).collect();
        let h0_64: Vec<f64> = h0[row * dk * dv..(row + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
        let df_64: Vec<f64> = dhf[row * dk * dv..(row + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
        delta_f64_forward_and_step_dg(&DeltaF64Input {
            t, dk, dv, q: &q64, k: &k64, v: &v64, beta: &b64, dout: &do64,
            a_step: &a_step[row * t..(row + 1) * t], h0: &h0_64, dfinal: &df_64, starts: starts_row,
        })
    }

    struct DeltaF64Input<'a> {
        t: usize,
        dk: usize,
        dv: usize,
        q: &'a [f64],
        k: &'a [f64],
        v: &'a [f64],
        beta: &'a [f64],
        dout: &'a [f64],
        a_step: &'a [f64],
        h0: &'a [f64],
        dfinal: &'a [f64],
        starts: &'a [bool],
    }

    /// Independent float64 token-by-token forward output and per-step natural-log decay gradient
    /// for the delta rule: `S_t = (I - beta_t k_t k_t^T) exp(a_t) S_{t-1} + beta_t k_t v_t^T`,
    /// `o_t = q_t^T S_t`.
    fn delta_f64_forward_and_step_dg(inp: &DeltaF64Input<'_>) -> (Vec<f64>, Vec<f64>) {
        let (t, dk, dv) = (inp.t, inp.dk, inp.dv);
        let mut h_pre = vec![0.0f64; t * dk * dv];
        let mut out = vec![0.0f64; t * dv];
        let mut state = inp.h0.to_vec();
        for step in 0..t {
            if inp.starts[step] {
                state.fill(0.0);
            }
            h_pre[step * dk * dv..(step + 1) * dk * dv].copy_from_slice(&state);
            let dec = inp.a_step[step].exp();
            let b = inp.beta[step];
            let dec_s: Vec<f64> = state.iter().map(|&x| x * dec).collect();
            let mut kv = vec![0.0f64; dv];
            for e in 0..dv {
                kv[e] = (0..dk).map(|d| inp.k[step * dk + d] * dec_s[d * dv + e]).sum();
            }
            for d in 0..dk {
                for e in 0..dv {
                    state[d * dv + e] =
                        dec_s[d * dv + e] + b * inp.k[step * dk + d] * (inp.v[step * dv + e] - kv[e]);
                }
            }
            for e in 0..dv {
                out[step * dv + e] = (0..dk).map(|d| inp.q[step * dk + d] * state[d * dv + e]).sum();
            }
        }
        let mut d_a = vec![0.0f64; t];
        let mut dh = inp.dfinal.to_vec();
        for step in (0..t).rev() {
            for d in 0..dk {
                for e in 0..dv {
                    dh[d * dv + e] += inp.q[step * dk + d] * inp.dout[step * dv + e];
                }
            }
            let b = inp.beta[step];
            let mut k_dh = vec![0.0f64; dv];
            for e in 0..dv {
                k_dh[e] = (0..dk).map(|d| inp.k[step * dk + d] * dh[d * dv + e]).sum();
            }
            let dec = inp.a_step[step].exp();
            let mut da = 0.0f64;
            let mut prev = vec![0.0f64; dk * dv];
            for d in 0..dk {
                for e in 0..dv {
                    let d_dec_s = dh[d * dv + e] - b * inp.k[step * dk + d] * k_dh[e];
                    da += d_dec_s * h_pre[step * dk * dv + d * dv + e] * dec;
                    prev[d * dv + e] = d_dec_s * dec;
                }
            }
            d_a[step] = da;
            if inp.starts[step] {
                prev.fill(0.0);
            }
            dh = prev;
        }
        (out, d_a)
    }

    /// Native mixed-IO `whole` mode (`io_dtype ∈ {Bf16, F16}`, `req.dtype == MmaDType::Tf32`)
    /// widens 16-bit global tokens into FP32 SMEM, keeps state/score tapes and contractions in
    /// FP32 (`accurate=false` TF32 MMA and `accurate=true` IEEE `fma.rn.f32`), and narrows token
    /// outputs back to `io_dtype` (unless `wide=true`) with zero intermediate HBM casts: proves
    /// bit-exact equality against widening the exact same 16-bit tokens to `F32` first across
    /// `ChunkFwdH`, `ChunkFwdO`, `ChunkBwdDqDh`, and `ChunkBwdWyKey` (dense, packed+tail, striped
    /// `Dk=256`, `gated`, `score_tape`, `wide`, `step_decay`, `Before` readout, and `delta_rule`).
    #[test]
    fn whole_fp32_intermediates_match_widened_f32_exactly() {
        let mut seed = 0x5748_4f4c_4533_2133u64;
        let mut draw = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let to_io = |vals: &[f32], io: ReductionIoDType| -> (Vec<u8>, Vec<f32>) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            let mut widened = Vec::with_capacity(vals.len());
            for &x in vals {
                let bits = match io {
                    ReductionIoDType::Bf16 => f32_to_bf16(x),
                    ReductionIoDType::F16 => f32_to_f16(x),
                    ReductionIoDType::F32 => unreachable!(),
                };
                bytes.extend_from_slice(&bits.to_le_bytes());
                widened.push(match io {
                    ReductionIoDType::Bf16 => bf16_to_f32(bits),
                    ReductionIoDType::F16 => f16_to_f32(bits),
                    ReductionIoDType::F32 => unreachable!(),
                });
            }
            (bytes, widened)
        };
        let round_f32_bytes = |f32_raw: &[u8], io: ReductionIoDType| -> Vec<u8> {
            let vals = read_f32s(f32_raw);
            to_io(&vals, io).0
        };
        let c = CHUNK as usize;
        // 1. Linear gated + untaped/score-taped + step_decay across Bf16/F16, fast/accurate,
        //    dense/packed-tail, wide=false/true, Before readout, and striped Dk=256 on Sm86.
        let cases = [
            ("sm90_bf16_gated_fast_t70", TargetSm::Sm90a, ReductionIoDType::Bf16, 64usize, 64usize, 70usize, false, false, true, false, ChunkReadout::After, true),
            ("sm103_f16_gated_acc_packed", TargetSm::Sm103a, ReductionIoDType::F16, 48, 32, 70, true, true, true, true, ChunkReadout::Before, true),
            ("sm86_bf16_sync_score_t70", TargetSm::Sm86, ReductionIoDType::Bf16, 32, 32, 70, false, false, true, false, ChunkReadout::After, true),
            ("sm86_bf16_striped_dk256", TargetSm::Sm86, ReductionIoDType::Bf16, 256, 64, 64, false, true, false, false, ChunkReadout::After, false),
        ];
        for (label, sm, io, dk, dv, t, packed, accurate, score_tape, wide, readout, step_decay) in cases {
            let nc = t.div_ceil(c);
            let masks: Vec<u64> = if packed { vec![1u64 | (1u64 << 19), 1u64 << 2] } else { vec![0; nc] };
            let mut tbl_row = Vec::new();
            for (ch, &m) in masks.iter().enumerate() {
                let (start, n) = ((ch * c) as i32, (t - ch * c).min(c) as i32);
                for w in [start, n, m as i32, (m >> 32) as i32] {
                    tbl_row.extend_from_slice(&w.to_le_bytes());
                }
            }
            let mut tbl_all = Vec::new();
            for _ in 0..BATCH {
                tbl_all.extend_from_slice(&tbl_row);
            }
            let q_raw: Vec<f32> = (0..BATCH * KEY_HEADS * t * dk).map(|_| draw() * 0.4).collect();
            let k_raw: Vec<f32> = (0..BATCH * KEY_HEADS * t * dk).map(|_| draw() * 0.4).collect();
            let v_raw: Vec<f32> = (0..ROWS * t * dv).map(|_| draw() * 0.4).collect();
            let do_raw: Vec<f32> = (0..ROWS * t * dv).map(|_| draw() * 0.4).collect();
            let beta_raw: Vec<f32> = (0..ROWS * t).map(|_| 0.2 + 0.6 * draw().abs()).collect();
            let h0_raw: Vec<f32> = (0..ROWS * dk * dv).map(|_| draw() * 0.3).collect();
            let dhf_raw: Vec<f32> = (0..ROWS * dk * dv).map(|_| draw() * 0.3).collect();
            let mut g_raw = vec![0.0f32; ROWS * t];
            for row in 0..ROWS {
                for (ch, &m) in masks.iter().enumerate() {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let doc = row_documents(m);
                    let mut run = 0.0f32;
                    for a in 0..n {
                        if (a == 0 && (m & 1 != 0)) || (a > 0 && doc[a] != doc[a - 1]) {
                            run = 0.0;
                        } else {
                            run -= 0.08 + 0.25 * draw().abs();
                        }
                        g_raw[row * t + start + a] = run;
                    }
                }
            }
            let (q_16, q_f32) = to_io(&tokens(&q_raw, KEY_HEADS, t, dk), io);
            let (k_16, k_f32) = to_io(&tokens(&k_raw, KEY_HEADS, t, dk), io);
            let (v_16, v_f32) = to_io(&tokens(&v_raw, HEADS, t, dv), io);
            let (do_16, do_f32) = to_io(&tokens(&do_raw, HEADS, t, dv), io);
            let beta_b = f32_bytes(&tokens(&beta_raw, HEADS, t, 1));
            let g_b = f32_bytes(&tokens(&g_raw, HEADS, t, 1));
            let h0_b = f32_bytes(&h0_raw);
            let dhf_b = f32_bytes(&dhf_raw);

            let req_chunks = if packed { nc as u32 } else { 0 };
            let mk_spec = |kind: RecurrenceKernelKind, run_io: ReductionIoDType, gated: bool, st: bool, wd: bool, sd: bool, rd: ChunkReadout| {
                let mut base = wu_spec(sm, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
                base.io_dtype = run_io;
                base.requested_chunks = req_chunks;
                base.gated = gated;
                base.score_tape = st;
                base.wide = wd;
                base.step_decay = sd;
                base.readout = rd;
                base.req.kind = kind;
                base.req.dtype = MmaDType::Tf32;
                base.req.delta_rule = false;
                base.req.accurate = accurate;
                base.req.has_state_in = matches!(kind, RecurrenceKernelKind::ChunkState);
                base.req.has_state_out = matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh);
                base
            };
            let with_tbl = |names: &[&'static str], mut bufs: Vec<Vec<u8>>| {
                let mut n = names.to_vec();
                if packed {
                    n.push("p_chunks");
                    bufs.push(tbl_all.clone());
                }
                (n, bufs)
            };

            let run_all = |run_io: ReductionIoDType| {
                let eb = run_io.element_bytes() as usize;
                let (qb, kb, vb, dob) = if run_io == ReductionIoDType::F32 {
                    (f32_bytes(&q_f32), f32_bytes(&k_f32), f32_bytes(&v_f32), f32_bytes(&do_f32))
                } else {
                    (q_16.clone(), k_16.clone(), v_16.clone(), do_16.clone())
                };
                let hk = emit_recurrence_chunk_fwd_h_ptx(mk_spec(
                    RecurrenceKernelKind::ChunkState, run_io, true, false, false, false, ChunkReadout::After,
                )).unwrap();
                let (_, [hx, hy]) = state_blocks_and_grid(&hk, ROWS as u32);
                let (mut n, mut b) = with_tbl(&["p_k", "p_u", "p_beta", "p_g", "p_h0"], vec![kb.clone(), vb.clone(), beta_b.clone(), g_b.clone(), h0_b.clone()]);
                let at = n.len();
                n.extend(["p_h_chunks", "p_h_final"]);
                b.extend([vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4]]);
                let h_out = run_chunk_test_kernel(&hk, [hx, hy, 1], BATCH as u32, t, &n, b);
                let (hc, hf) = (h_out[at].clone(), h_out[at + 1].clone());

                let ok = emit_recurrence_chunk_fwd_o_ptx(mk_spec(
                    RecurrenceKernelKind::ChunkOutput, run_io, false, score_tape, wide, false, readout,
                )).unwrap();
                let GridDimRule::Fixed(v_blocks_o) = ok.formal_abi.grid_rules[2] else { panic!("expected fixed O value blocks") };
                let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"], vec![qb.clone(), kb.clone(), vb.clone(), hc.clone(), g_b.clone()]);
                let at = n.len();
                let out_eb = if wide || run_io == ReductionIoDType::F32 { 4 } else { eb };
                n.push("p_out");
                b.push(vec![0u8; ROWS * t * dv * out_eb]);
                if score_tape {
                    n.push("p_scores");
                    b.push(vec![0u8; ROWS * t * c * 4]);
                }
                let o_out = run_chunk_test_kernel(&ok, [nc as u32, ROWS as u32, v_blocks_o], BATCH as u32, t, &n, b);
                let out = o_out[at].clone();
                let scores = if score_tape { Some(o_out[at + 1].clone()) } else { None };

                let dqk = emit_recurrence_chunk_bwd_dq_dh_ptx(mk_spec(
                    RecurrenceKernelKind::ChunkBwdDqDh, run_io, false, score_tape, wide, false, readout,
                )).unwrap();
                if score_tape && run_io != ReductionIoDType::F32 {
                    use crate::codegen::tma::{BufferContract, BufferDType};
                    let bc = |dtype: BufferDType, dims: &[usize]| -> BufferContract {
                        let mut d = [0u64; 5];
                        for (dst, &v) in d.iter_mut().zip(dims) {
                            *dst = v as u64;
                        }
                        BufferContract { dtype, rank: dims.len() as u8, dims: d }
                    };
                    let io_bdt = io_to_buffer_dtype(run_io);
                    let out_bdt = if wide { BufferDType::F32 } else { io_bdt };
                    let mut o_args = vec![
                        bc(io_bdt, &[BATCH, t, KEY_HEADS, dk]),
                        bc(io_bdt, &[BATCH, t, KEY_HEADS, dk]),
                        bc(io_bdt, &[BATCH, t, HEADS, dv]),
                        bc(BufferDType::F32, &[BATCH, HEADS, nc, dk, dv]),
                        bc(BufferDType::F32, &[BATCH, t, HEADS]),
                    ];
                    if packed {
                        o_args.push(bc(BufferDType::S32, &[BATCH, nc, 4]));
                    }
                    let o_rets = [bc(out_bdt, &[BATCH, t, HEADS, dv]), bc(BufferDType::F32, &[BATCH, t, HEADS, c])];
                    ok.formal_abi.eval_launch(sm, &o_args, &o_rets, &[], None).unwrap();
                    let o_rets_bad = [bc(out_bdt, &[BATCH, t, HEADS, dv]), bc(io_bdt, &[BATCH, t, HEADS, c])];
                    assert!(ok.formal_abi.eval_launch(sm, &o_args, &o_rets_bad, &[], None).is_err());

                    let mut dq_args = vec![
                        bc(io_bdt, &[BATCH, t, KEY_HEADS, dk]),
                        bc(io_bdt, &[BATCH, t, KEY_HEADS, dk]),
                        bc(io_bdt, &[BATCH, t, HEADS, dv]),
                        bc(BufferDType::F32, &[BATCH, t, HEADS]),
                        bc(BufferDType::F32, &[BATCH, HEADS, dk, dv]),
                        bc(BufferDType::F32, &[BATCH, t, HEADS, c]),
                    ];
                    if packed {
                        dq_args.push(bc(BufferDType::S32, &[BATCH, nc, 4]));
                    }
                    let dq_rets = [
                        bc(BufferDType::F32, &[BATCH, HEADS, nc, dk, dv]),
                        bc(BufferDType::F32, &[BATCH, HEADS, dk, dv]),
                        bc(out_bdt, &[BATCH, t, HEADS, dv]),
                    ];
                    dqk.formal_abi.eval_launch(sm, &dq_args, &dq_rets, &[], None).unwrap();
                    dq_args[5] = bc(io_bdt, &[BATCH, t, HEADS, c]);
                    assert!(dqk.formal_abi.eval_launch(sm, &dq_args, &dq_rets, &[], None).is_err());
                }
                let (_, [dx, dy]) = state_blocks_and_grid(&dqk, ROWS as u32);
                let mut dq_n = vec!["p_q", "p_k", "p_do", "p_g", "p_dh_final"];
                let mut dq_b = vec![qb.clone(), kb.clone(), dob.clone(), g_b.clone(), dhf_b.clone()];
                if let Some(sc) = &scores {
                    dq_n.push("p_scores");
                    dq_b.push(sc.clone());
                }
                let (mut n, mut b) = with_tbl(&dq_n, dq_b);
                let at = n.len();
                n.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
                b.extend([vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4], vec![0u8; ROWS * t * dv * out_eb]]);
                let dq_out = run_chunk_test_kernel(&dqk, [dx, dy, 1], BATCH as u32, t, &n, b);
                let (dhc, dh0, dvn) = (dq_out[at].clone(), dq_out[at + 1].clone(), dq_out[at + 2].clone());

                let wyk = emit_recurrence_chunk_bwd_wy_key_ptx(mk_spec(
                    RecurrenceKernelKind::ChunkBwdWyKey, run_io, false, false, false, step_decay, readout,
                )).unwrap();
                let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g"], vec![qb, kb, vb, dob, hc.clone(), dhc.clone(), g_b.clone()]);
                let at = n.len();
                n.extend(["p_dq", "p_dk", "p_dg"]);
                b.extend([vec![0u8; ROWS * t * dk * eb], vec![0u8; ROWS * t * dk * eb], vec![0u8; ROWS * t * 4]]);
                let wy_out = run_chunk_test_kernel(&wyk, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
                (hc, hf, out, scores, dhc, dh0, dvn, wy_out[at].clone(), wy_out[at + 1].clone(), wy_out[at + 2].clone())
            };

            let (hc_w, hf_w, out_w, sc_w, dhc_w, dh0_w, dvn_w, dq_w, dk_w, dg_w) = run_all(io);
            let (hc_r, hf_r, out_r, sc_r, dhc_r, dh0_r, dvn_r, dq_r, dk_r, dg_r) = run_all(ReductionIoDType::F32);

            assert_eq!(hc_w, hc_r, "{label}: H_chunks mismatch");
            assert_eq!(hf_w, hf_r, "{label}: H_final mismatch");
            assert_eq!(sc_w, sc_r, "{label}: F32 score_tape mismatch");
            assert_eq!(dhc_w, dhc_r, "{label}: dH_chunks mismatch");
            assert_eq!(dh0_w, dh0_r, "{label}: dH_0 mismatch");
            assert_eq!(dg_w, dg_r, "{label}: dG mismatch");
            if wide {
                assert_eq!(out_w, out_r, "{label}: wide O mismatch");
                assert_eq!(dvn_w, dvn_r, "{label}: wide dV_new mismatch");
            } else {
                assert_eq!(out_w, round_f32_bytes(&out_r, io), "{label}: narrowed O mismatch");
                assert_eq!(dvn_w, round_f32_bytes(&dvn_r, io), "{label}: narrowed dV_new mismatch");
            }
            assert_eq!(dq_w, round_f32_bytes(&dq_r, io), "{label}: narrowed dQ mismatch");
            assert_eq!(dk_w, round_f32_bytes(&dk_r, io), "{label}: narrowed dK mismatch");
        }

        // 2. Delta-rule mixed-IO (`p_w`, `p_v_new`, `p_dv_new`, `p_dw`) on `H`, `BwdDqDh`, `BwdWyKey`.
        {
            let (dk, dv, t, nc) = (64usize, 64usize, 64usize, 1usize);
            let q_raw: Vec<f32> = (0..BATCH * KEY_HEADS * t * dk).map(|_| draw() * 0.3).collect();
            let k_raw: Vec<f32> = (0..BATCH * KEY_HEADS * t * dk).map(|_| draw() * 0.3).collect();
            let w_raw: Vec<f32> = (0..ROWS * t * dk).map(|_| draw() * 0.3).collect();
            let u_raw: Vec<f32> = (0..ROWS * t * dv).map(|_| draw() * 0.3).collect();
            let do_raw: Vec<f32> = (0..ROWS * t * dv).map(|_| draw() * 0.3).collect();
            let g_b = f32_bytes(&[-0.1f32; ROWS * 64]);
            let h0_b = f32_bytes(&(0..ROWS * dk * dv).map(|_| draw() * 0.2).collect::<Vec<_>>());
            let dhf_b = f32_bytes(&(0..ROWS * dk * dv).map(|_| draw() * 0.2).collect::<Vec<_>>());
            let (q_16, q_f32) = to_io(&tokens(&q_raw, KEY_HEADS, t, dk), ReductionIoDType::Bf16);
            let (k_16, k_f32) = to_io(&tokens(&k_raw, KEY_HEADS, t, dk), ReductionIoDType::Bf16);
            let (w_16, w_f32) = to_io(&tokens(&w_raw, HEADS, t, dk), ReductionIoDType::Bf16);
            let (u_16, u_f32) = to_io(&tokens(&u_raw, HEADS, t, dv), ReductionIoDType::Bf16);
            let (do_16, do_f32) = to_io(&tokens(&do_raw, HEADS, t, dv), ReductionIoDType::Bf16);
            let mk_delta = |kind: RecurrenceKernelKind, run_io: ReductionIoDType| {
                let mut base = wu_spec(TargetSm::Sm103a, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
                base.io_dtype = run_io;
                base.req.kind = kind;
                base.req.dtype = MmaDType::Tf32;
                base.req.delta_rule = true;
                base.req.has_state_in = matches!(kind, RecurrenceKernelKind::ChunkState);
                base.req.has_state_out = matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh);
                base
            };
            let widen_bf16_bytes = |raw: &[u8]| -> Vec<u8> {
                let vals: Vec<f32> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| bf16_to_f32(u16::from_le_bytes(pair)))
                    .collect();
                f32_bytes(&vals)
            };
            let run_delta = |run_io: ReductionIoDType, vn_override: Option<Vec<u8>>, dvn_override: Option<Vec<u8>>| {
                let eb = run_io.element_bytes() as usize;
                let (qb, kb, wb, ub, dob) = if run_io == ReductionIoDType::F32 {
                    (f32_bytes(&q_f32), f32_bytes(&k_f32), f32_bytes(&w_f32), f32_bytes(&u_f32), f32_bytes(&do_f32))
                } else {
                    (q_16.clone(), k_16.clone(), w_16.clone(), u_16.clone(), do_16.clone())
                };
                let hk = emit_recurrence_chunk_fwd_h_ptx(mk_delta(RecurrenceKernelKind::ChunkState, run_io)).unwrap();
                let (_, [hx, hy]) = state_blocks_and_grid(&hk, ROWS as u32);
                let h_out = run_chunk_test_kernel(
                    &hk, [hx, hy, 1], BATCH as u32, t,
                    &["p_k", "p_w", "p_u", "p_g", "p_h0", "p_h_chunks", "p_v_new", "p_h_final"],
                    vec![kb.clone(), wb.clone(), ub, g_b.clone(), h0_b.clone(), vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * t * dv * eb], vec![0u8; ROWS * dk * dv * 4]],
                );
                let (hc, vn, hf) = (h_out[5].clone(), h_out[6].clone(), h_out[7].clone());
                let dqk = emit_recurrence_chunk_bwd_dq_dh_ptx(mk_delta(RecurrenceKernelKind::ChunkBwdDqDh, run_io)).unwrap();
                let (_, [dx, dy]) = state_blocks_and_grid(&dqk, ROWS as u32);
                let dq_out = run_chunk_test_kernel(
                    &dqk, [dx, dy, 1], BATCH as u32, t,
                    &["p_q", "p_k", "p_do", "p_w", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"],
                    vec![qb.clone(), kb.clone(), dob.clone(), wb, g_b.clone(), dhf_b.clone(), vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4], vec![0u8; ROWS * t * dv * eb]],
                );
                let (dhc, dh0, dvn) = (dq_out[6].clone(), dq_out[7].clone(), dq_out[8].clone());
                let wy_vn = vn_override.unwrap_or_else(|| vn.clone());
                let wy_dvn = dvn_override.unwrap_or_else(|| dvn.clone());
                let wyk = emit_recurrence_chunk_bwd_wy_key_ptx(mk_delta(RecurrenceKernelKind::ChunkBwdWyKey, run_io)).unwrap();
                let wy_out = run_chunk_test_kernel(
                    &wyk, [nc as u32, ROWS as u32, 1], BATCH as u32, t,
                    &["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g", "p_dq", "p_dk", "p_dw", "p_dg"],
                    vec![qb, kb, wy_vn, dob, hc.clone(), dhc.clone(), wy_dvn, g_b.clone(), vec![0u8; ROWS * t * dk * eb], vec![0u8; ROWS * t * dk * eb], vec![0u8; ROWS * t * dk * eb], vec![0u8; ROWS * t * 4]],
                );
                (hc, vn, hf, dhc, dh0, dvn, wy_out[8].clone(), wy_out[9].clone(), wy_out[10].clone(), wy_out[11].clone())
            };
            let (hc_w, vn_w, hf_w, dhc_w, dh0_w, dvn_w, dq_w, dk_w, dw_w, dg_w) =
                run_delta(ReductionIoDType::Bf16, None, None);
            assert_ne!(vn_w, dvn_w, "V_new and dV_new must be distinct buffers for wy_key");
            let (hc_r, vn_r, hf_r, dhc_r, dh0_r, dvn_r, dq_r, dk_r, dw_r, dg_r) =
                run_delta(ReductionIoDType::F32, Some(widen_bf16_bytes(&vn_w)), Some(widen_bf16_bytes(&dvn_w)));
            assert_eq!(hc_w, hc_r, "delta whole H_chunks");
            assert_eq!(hf_w, hf_r, "delta whole H_final");
            assert_eq!(vn_w, round_f32_bytes(&vn_r, ReductionIoDType::Bf16), "delta whole V_new");
            assert_eq!(dhc_w, dhc_r, "delta whole dH_chunks");
            assert_eq!(dh0_w, dh0_r, "delta whole dH_0");
            assert_eq!(dvn_w, round_f32_bytes(&dvn_r, ReductionIoDType::Bf16), "delta whole dV_new");
            assert_eq!(dq_w, round_f32_bytes(&dq_r, ReductionIoDType::Bf16), "delta whole dQ");
            assert_eq!(dk_w, round_f32_bytes(&dk_r, ReductionIoDType::Bf16), "delta whole dK");
            assert_eq!(dw_w, round_f32_bytes(&dw_r, ReductionIoDType::Bf16), "delta whole dW");
            assert_eq!(dg_w, dg_r, "delta whole dG");
        }

        // Negative checks: `ChunkFwdWu`/`ChunkWuBwd`, `PerKeyDim`, and `token_tape` reject mixed-IO `whole`.
        let mut bad_wu = wu_spec(TargetSm::Sm90a, DecayKind::PerHead, 64, 64, 64);
        bad_wu.req.dtype = MmaDType::Tf32;
        assert!(emit_recurrence_chunk_fwd_wu_ptx(bad_wu).is_err());
        assert!(emit_recurrence_chunk_wu_bwd_ptx(bad_wu).is_err());
        let mut bad_pkd = wu_spec(TargetSm::Sm90a, DecayKind::PerKeyDim, 64, 64, 64);
        bad_pkd.req.kind = RecurrenceKernelKind::ChunkOutput;
        bad_pkd.req.dtype = MmaDType::Tf32;
        assert!(emit_recurrence_chunk_fwd_o_ptx(bad_pkd).is_err());
        let mut bad_tape = wu_spec(TargetSm::Sm90a, DecayKind::PerHead, 64, 64, 64);
        bad_tape.req.kind = RecurrenceKernelKind::ChunkState;
        bad_tape.req.dtype = MmaDType::Tf32;
        bad_tape.token_tape = true;
        assert!(emit_recurrence_chunk_fwd_h_ptx(bad_tape).is_err());
    }

    /// `step_exponents=true` reads natural-log per-token decay steps `a_t <= 0` directly and
    /// computes all intra-chunk pair/prefix/suffix/total exponents as zero-subtraction sums of
    /// steps across all 6 chunked launches (`Wu`, `H`, `O`, `WuBwd`, `BwdDqDh`, `BwdWyKey`):
    /// 1. Proves steep-decay linear gated scans (`a_t ~ -20`, `|g_cum| ~ 1800`) across `After`,
    ///    `Before`, and `Apart { ranks: 2 }` readouts (dense, packed+tail with poisoned mid-chunk
    ///    reset values, `F32` and `BF16 whole=true`, `accurate=true`) match independent float64
    ///    truth to `<= 2e-5` (eliminating the `|g|·eps` cumulative subtraction loss!).
    /// 2. Proves the full 6-stage GDN delta rule (`Sm90a` TMA dense + `Sm103a` packed+tail+steep)
    ///    matches independent float64 forward output and `d_a` gradients.
    /// 3. Proves a forked slot call preserves `a_0` on a non-zero parent slot at row 0.
    #[test]
    fn step_exponents_eliminate_cumulative_subtraction_loss_across_all_stages() {
        let mut seed = 0x5354_4550_4558_5031u64;
        let mut draw = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let c = CHUNK as usize;
        let rcp_ln2 = std::f64::consts::LOG2_E;
        let linear_spec = |sm: TargetSm, io: ReductionIoDType, req_dtype: MmaDType, kind: RecurrenceKernelKind, t: usize, dk: usize, dv: usize, accurate: bool| {
            let base = wu_spec(sm, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
            let mut s = ChunkRecurrenceBwdSpec::plain(
                sm,
                io,
                RecurrencePlanRequest {
                    kind,
                    dtype: req_dtype,
                    delta_rule: false,
                    batch: 1,
                    num_heads: 1,
                    has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                    has_state_out: matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh),
                    accurate,
                    ..base.req
                },
            );
            s.requested_key_heads = 1;
            s
        };

        // 1. Steep-decay linear gated scans (`a_t ~ -20.0`, `|g_cum| ~ 1800`) across `F32` and
        //    `BF16 whole=true`, `After`/`Before`/`Apart`, dense & packed+tail (with poisoned
        //    mid-chunk reset steps `+999.0`), verifying exact float64 agreement AND improvement
        //    over cumulative `step_exponents=false`.
        let linear_cases = [
            ("f32_steep_after_dense", TargetSm::Sm90a, ReductionIoDType::F32, ChunkReadout::After, false, true, true),
            ("bf16_whole_steep_before_packed", TargetSm::Sm103a, ReductionIoDType::Bf16, ChunkReadout::Before, true, true, false),
            ("f32_steep_apart2_packed", TargetSm::Sm86, ReductionIoDType::F32, ChunkReadout::Apart { ranks: 2 }, true, true, false),
            ("bf16_moderate_after_dense", TargetSm::Sm90a, ReductionIoDType::Bf16, ChunkReadout::After, false, false, false),
        ];
        for (label, sm, io, readout, packed, steep, check_beats_cum) in linear_cases {
            let (dk, dv, t) = (32usize, 32usize, 70usize);
            let nc = t.div_ceil(c);
            let masks: [u64; 2] = if packed { [1u64 | (1u64 << 21), 1u64 << 2] } else { [0, 0] };
            let mut tbl_bytes = Vec::new();
            for (ch, &m) in masks.iter().enumerate() {
                let (start, n) = ((ch * c) as i32, (t - ch * c).min(c) as i32);
                for w in [start, n, m as i32, (m >> 32) as i32] {
                    tbl_bytes.extend_from_slice(&w.to_le_bytes());
                }
            }
            let q: Vec<f32> = (0..t * dk).map(|_| ((draw() - 0.5) * 0.7) as f32).collect();
            let k: Vec<f32> = (0..t * dk).map(|_| ((draw() - 0.5) * 0.7) as f32).collect();
            let v: Vec<f32> = (0..t * dv).map(|_| ((draw() - 0.5) * 0.7) as f32).collect();
            let dout: Vec<f32> = (0..t * dv).map(|_| ((draw() - 0.5) * 0.7) as f32).collect();
            let beta: Vec<f32> = (0..t).map(|_| (0.2 + 0.6 * draw()) as f32).collect();
            let h0: Vec<f32> = (0..dk * dv).map(|_| ((draw() - 0.5) * 0.2) as f32).collect();
            let dhf: Vec<f32> = (0..dk * dv).map(|_| ((draw() - 0.5) * 0.2) as f32).collect();

            let mut starts = vec![false; t];
            let mut a_truth = vec![0.0f64; t];
            let mut a_in = vec![0.0f32; t];
            let mut g_cum = vec![0.0f32; t];
            for (ch, &m) in masks.iter().enumerate() {
                let (start, n) = (ch * c, (t - ch * c).min(c));
                let doc = row_documents(m);
                let mut run = 0.0f32;
                for a in 0..n {
                    let is_reset = (a == 0 && (m & 1 != 0)) || (a > 0 && doc[a] != doc[a - 1]);
                    starts[start + a] = is_reset;
                    let step = if steep {
                        // Mix steep `-20` with occasional mild `-0.5` so intra-chunk pairs stay
                        // non-zero while cumulative prefixes reach `-1300..-1800`.
                        if a % 7 == 3 { -0.5f32 } else { (-20.0 + 1.5 * (2.0 * draw() - 1.0)) as f32 }
                    } else {
                        (-0.2 - 0.3 * draw()) as f32
                    };
                    if is_reset {
                        a_truth[start + a] = 0.0;
                        // Poison mid-chunk reset tokens (`a > 0`) with `+999.0` to verify reset zeroing!
                        a_in[start + a] = if a > 0 { 999.0 } else { 0.0 };
                        run = 0.0;
                    } else {
                        a_truth[start + a] = f64::from(step);
                        a_in[start + a] = step;
                        run += step * (rcp_ln2 as f32);
                    }
                    g_cum[start + a] = run;
                }
            }

            let whole_mode = io == ReductionIoDType::Bf16 && steep;
            let req_dtype = if io == ReductionIoDType::F32 || whole_mode { MmaDType::Tf32 } else { MmaDType::Bf16 };
            let accurate = req_dtype == MmaDType::Tf32;
            let encode = |xs: &[f32]| -> Vec<u8> {
                if io == ReductionIoDType::F32 { f32_bytes(xs) } else { bf16_bytes(xs) }
            };
            let decode = |raw: &[u8]| -> Vec<f32> {
                if io == ReductionIoDType::F32 { read_f32s(raw) } else { read_bf16s(raw) }
            };
            let q64: Vec<f64> = decode(&encode(&q)).into_iter().map(f64::from).collect();
            let k64: Vec<f64> = decode(&encode(&k)).into_iter().map(f64::from).collect();
            let v64: Vec<f64> = decode(&encode(&v)).into_iter().map(f64::from).collect();
            let do64: Vec<f64> = decode(&encode(&dout)).into_iter().map(f64::from).collect();
            let veff64: Vec<f64> = v64
                .chunks_exact(dv)
                .zip(&beta)
                .flat_map(|(row, &b)| row.iter().map(move |&x| x * f64::from(b)))
                .collect();
            let v_scaled: Vec<f32> = veff64.iter().map(|&x| x as f32).collect();
            let h0_64: Vec<f64> = h0.iter().map(|&x| f64::from(x)).collect();
            let df_64: Vec<f64> = dhf.iter().map(|&x| f64::from(x)).collect();
            let (want_o, want_hf, want_dg) = linear_f64_forward_and_step_dg(&LinearF64Input {
                t, dk, dv, c, q: &q64, k: &k64, v_eff: &veff64, dout: &do64,
                a_step: &a_truth, h0: &h0_64, dfinal: &df_64, starts: &starts, readout,
            });

            let run_pipeline = |step_exponents: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let eb = io.element_bytes() as usize;
                let g_buf = if step_exponents { f32_bytes(&a_in) } else { f32_bytes(&g_cum) };
                let mk = |kind: RecurrenceKernelKind, gated: bool, st: bool, sd: bool, rd: ChunkReadout| {
                    let mut s = linear_spec(sm, io, req_dtype, kind, t, dk, dv, accurate);
                    s.requested_chunks = if packed { nc as u32 } else { 0 };
                    s.gated = gated;
                    s.score_tape = st;
                    s.step_decay = sd;
                    s.step_exponents = step_exponents;
                    s.readout = rd;
                    s
                };
                let with_tbl = |names: &[&'static str], mut bufs: Vec<Vec<u8>>| {
                    let mut n = names.to_vec();
                    if packed { n.push("p_chunks"); bufs.push(tbl_bytes.clone()); }
                    (n, bufs)
                };
                let hk = emit_recurrence_chunk_fwd_h_ptx(mk(RecurrenceKernelKind::ChunkState, true, false, false, ChunkReadout::After)).unwrap();
                let (_, [hx, hy]) = state_blocks_and_grid(&hk, 1);
                let (mut n, mut b) = with_tbl(&["p_k", "p_u", "p_beta", "p_g", "p_h0"], vec![encode(&k), encode(&v), f32_bytes(&beta), g_buf.clone(), f32_bytes(&h0)]);
                let at = n.len();
                n.extend(["p_h_chunks", "p_h_final"]);
                b.extend([vec![0u8; nc * dk * dv * 4], vec![0u8; dk * dv * 4]]);
                let h_out = run_chunk_test_kernel(&hk, [hx, hy, 1], 1, t, &n, b);
                let (hc, hf) = (h_out[at].clone(), read_f32s(&h_out[at + 1]));

                let ok = emit_recurrence_chunk_fwd_o_ptx(mk(RecurrenceKernelKind::ChunkOutput, false, true, false, readout)).unwrap();
                let GridDimRule::Fixed(v_blocks_o) = ok.formal_abi.grid_rules[2] else { panic!("fixed O blocks") };
                let score_eb = if req_dtype == MmaDType::Tf32 { 4 } else { eb };
                let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"], vec![encode(&q), encode(&k), encode(&v_scaled), hc.clone(), g_buf.clone()]);
                let at = n.len();
                n.extend(["p_out", "p_scores"]);
                b.extend([vec![0u8; t * dv * eb], vec![0u8; t * c * score_eb]]);
                let o_out = run_chunk_test_kernel(&ok, [nc as u32, 1, v_blocks_o], 1, t, &n, b);
                let (o_got, sc_b) = (decode(&o_out[at]), o_out[at + 1].clone());

                let dqk = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh, false, true, false, readout)).unwrap();
                let (_, [dx, dy]) = state_blocks_and_grid(&dqk, 1);
                let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_do", "p_g", "p_dh_final", "p_scores"], vec![encode(&q), encode(&k), encode(&dout), g_buf.clone(), f32_bytes(&dhf), sc_b]);
                let at = n.len();
                n.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
                b.extend([vec![0u8; nc * dk * dv * 4], vec![0u8; dk * dv * 4], vec![0u8; t * dv * eb]]);
                let dq_out = run_chunk_test_kernel(&dqk, [dx, dy, 1], 1, t, &n, b);
                let dhc = dq_out[at].clone();

                let wyk = emit_recurrence_chunk_bwd_wy_key_ptx(mk(RecurrenceKernelKind::ChunkBwdWyKey, false, false, true, readout)).unwrap();
                let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g"], vec![encode(&q), encode(&k), encode(&v_scaled), encode(&dout), hc, dhc, g_buf]);
                let at = n.len();
                n.extend(["p_dq", "p_dk", "p_dg"]);
                b.extend([vec![0u8; t * dk * eb], vec![0u8; t * dk * eb], vec![0u8; t * 4]]);
                let wy_out = run_chunk_test_kernel(&wyk, [nc as u32, 1, 1], 1, t, &n, b);
                (o_got, hf, read_f32s(&wy_out[at + 2]))
            };

            let (got_o, got_hf, got_dg) = run_pipeline(true);
            let o_scale = want_o.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
            let hf_scale = want_hf.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
            let dg_scale = want_dg.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
            let (tol_o, tol_dg) = if io == ReductionIoDType::F32 {
                (2e-5, 2e-5)
            } else if whole_mode {
                (1e-2, 2e-2)
            } else {
                (3e-2, 3e-2)
            };
            for (i, (&g, &w)) in got_o.iter().zip(&want_o).enumerate() {
                assert!(g.is_finite() && (f64::from(g) - w).abs() <= tol_o * o_scale, "{label}: O[{i}] got={g:e} want={w:e} scale={o_scale:e}");
            }
            for (i, (&g, &w)) in got_hf.iter().zip(&want_hf).enumerate() {
                assert!(g.is_finite() && (f64::from(g) - w).abs() <= tol_o * hf_scale, "{label}: H_final[{i}] got={g:e} want={w:e}");
            }
            let mut max_se_err = 0.0f64;
            for (i, (&g, &w)) in got_dg.iter().zip(&want_dg).enumerate() {
                assert!(g.is_finite(), "{label}: step_exponents dg[{i}] is non-finite ({g:?})");
                let err = (f64::from(g) - w).abs();
                assert!(err.is_finite(), "{label}: step_exponents dg[{i}] err is non-finite");
                if err > max_se_err { max_se_err = err; }
            }
            assert!(
                max_se_err <= tol_dg * dg_scale,
                "{label}: step_exponents max dg err = {max_se_err:e} > {:e} (scale={dg_scale:e})",
                tol_dg * dg_scale
            );
            for (i, &g) in got_dg.iter().enumerate() {
                if starts[i] {
                    assert_eq!(g, 0.0, "{label}: reset token {i} must have dg=0");
                }
            }
            if check_beats_cum {
                // On steep `-20` decays (`|g_cum| ~ 1800`), cumulative `g_i - g_j` loses ~6-7 bits
                // of exponent precision while `step_exponents=true` eliminates the subtraction loss.
                let (_, _, cum_dg) = run_pipeline(false);
                let mut max_cum_err = 0.0f64;
                for (i, (&g, &w)) in cum_dg.iter().zip(&want_dg).enumerate() {
                    assert!(g.is_finite(), "{label}: cumulative dg[{i}] is non-finite ({g:?})");
                    let err = (f64::from(g) - w).abs();
                    assert!(err.is_finite(), "{label}: cumulative dg[{i}] err is non-finite");
                    if err > max_cum_err { max_cum_err = err; }
                }
                assert!(
                    max_se_err * 10.0 < max_cum_err,
                    "{label}: expected step_exponents ({max_se_err:e}) to beat cumulative ({max_cum_err:e}) by >10x"
                );
            }
        }

        // 2. Full 6-stage GDN delta rule (`Wu -> H -> O -> BwdDqDh -> BwdWyKey -> WuBwd`) with
        //    `step_exponents=true` on `Sm90a` TMA dense and `Sm103a` packed+tail+steep.
        for (sm, packed, steep) in [(TargetSm::Sm90a, false, false), (TargetSm::Sm103a, true, true)] {
            let (dk, dv, t) = (32usize, 32usize, 70usize);
            let nc = t.div_ceil(c);
            let masks: [u64; 2] = if packed { [1u64 | (1u64 << 19), 1u64 << 3] } else { [0, 0] };
            let mut tbl_row = Vec::new();
            for (ch, &m) in masks.iter().enumerate() {
                let (start, n) = ((ch * c) as i32, (t - ch * c).min(c) as i32);
                for w in [start, n, m as i32, (m >> 32) as i32] {
                    tbl_row.extend_from_slice(&w.to_le_bytes());
                }
            }
            let mut tbl_all = Vec::new();
            for _ in 0..BATCH { tbl_all.extend_from_slice(&tbl_row); }
            let q = unit_keys(&mut draw, t, dk);
            let k = unit_keys(&mut draw, t, dk);
            let v: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16((draw() - 0.5) * 0.6) as f32).collect();
            let dout: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16((draw() - 0.5) * 0.6) as f32).collect();
            let beta: Vec<f32> = (0..ROWS * t).map(|_| (0.15 + 0.55 * draw()) as f32).collect();
            let h0: Vec<f32> = (0..ROWS * dk * dv).map(|_| (draw() - 0.5) as f32 * 0.2).collect();
            let dhf: Vec<f32> = (0..ROWS * dk * dv).map(|_| (draw() - 0.5) as f32 * 0.2).collect();
            let mut a_truth = vec![0.0f64; ROWS * t];
            let mut a_in = vec![0.0f32; ROWS * t];
            let mut starts_row = vec![false; t];
            for row in 0..ROWS {
                for (ch, &m) in masks.iter().enumerate() {
                    let (start, n) = (ch * c, (t - ch * c).min(c));
                    let doc = row_documents(m);
                    for a in 0..n {
                        let idx = row * t + start + a;
                        let is_reset = (a == 0 && (m & 1 != 0)) || (a > 0 && doc[a] != doc[a - 1]);
                        if row == 0 { starts_row[start + a] = is_reset; }
                        if is_reset {
                            a_truth[idx] = 0.0;
                            a_in[idx] = if a > 0 { 999.0 } else { 0.0 };
                        } else {
                            let s = if steep { (-16.0 + 2.0 * (2.0 * draw() - 1.0)) as f32 } else { (-0.35 - 0.45 * draw()) as f32 };
                            a_truth[idx] = f64::from(s);
                            a_in[idx] = s;
                        }
                    }
                }
            }
            let laid_q = bf16_bytes(&tokens(&q, KEY_HEADS, t, dk));
            let laid_k = bf16_bytes(&tokens(&k, KEY_HEADS, t, dk));
            let laid_v = bf16_bytes(&tokens(&v, HEADS, t, dv));
            let laid_do = bf16_bytes(&tokens(&dout, HEADS, t, dv));
            let laid_beta = f32_bytes(&tokens(&beta, HEADS, t, 1));
            let laid_a = f32_bytes(&tokens(&a_in, HEADS, t, 1));
            let with_tbl = |names: &[&'static str], mut bufs: Vec<Vec<u8>>| {
                let mut n = names.to_vec();
                if packed { n.push("p_chunks"); bufs.push(tbl_all.clone()); }
                (n, bufs)
            };
            let req_chunks = if packed { nc as u32 } else { 0 };
            let mk = |kind: RecurrenceKernelKind, step_decay: bool| ChunkRecurrenceBwdSpec {
                requested_chunks: req_chunks,
                step_decay,
                step_exponents: true,
                req: RecurrencePlanRequest {
                    kind,
                    has_state_in: matches!(kind, RecurrenceKernelKind::ChunkState),
                    has_state_out: matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh),
                    ..wu_spec(sm, DecayKind::PerHead, t as u32, dk as u32, dv as u32).req
                },
                ..wu_spec(sm, DecayKind::PerHead, t as u32, dk as u32, dv as u32)
            };

            let wu_k = emit_recurrence_chunk_fwd_wu_ptx(mk(RecurrenceKernelKind::ChunkIntra, false)).unwrap();
            let (mut n, mut b) = with_tbl(&["p_k", "p_v", "p_beta", "p_g"], vec![laid_k.clone(), laid_v.clone(), laid_beta.clone(), laid_a.clone()]);
            let at = n.len();
            n.extend(["p_w", "p_u", "p_a"]);
            b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * t * c * 2]]);
            let wu_out = run_chunk_test_kernel(&wu_k, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
            let (w_b, u_b, a_b) = (wu_out[at].clone(), wu_out[at + 1].clone(), wu_out[at + 2].clone());

            let h_k = emit_recurrence_chunk_fwd_h_ptx(mk(RecurrenceKernelKind::ChunkState, false)).unwrap();
            let (_, [hx, hy]) = state_blocks_and_grid(&h_k, ROWS as u32);
            let (mut n, mut b) = with_tbl(&["p_k", "p_w", "p_u", "p_g", "p_h0"], vec![laid_k.clone(), w_b.clone(), u_b, laid_a.clone(), f32_bytes(&h0)]);
            let at = n.len();
            n.extend(["p_h_chunks", "p_v_new", "p_h_final"]);
            b.extend([vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * dk * dv * 4]]);
            let h_out = run_chunk_test_kernel(&h_k, [hx, hy, 1], BATCH as u32, t, &n, b);
            let (hc_b, vn_b) = (h_out[at].clone(), h_out[at + 1].clone());

            let o_k = emit_recurrence_chunk_fwd_o_ptx(mk(RecurrenceKernelKind::ChunkOutput, false)).unwrap();
            let GridDimRule::Fixed(vb_o) = o_k.formal_abi.grid_rules[2] else { panic!("fixed O blocks") };
            let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g"], vec![laid_q.clone(), laid_k.clone(), vn_b.clone(), hc_b.clone(), laid_a.clone()]);
            let at = n.len();
            n.push("p_out");
            b.push(vec![0u8; ROWS * t * dv * 2]);
            let o_out = run_chunk_test_kernel(&o_k, [nc as u32, ROWS as u32, vb_o], BATCH as u32, t, &n, b);
            let got_o = head_rows(&read_bf16s(&o_out[at]), HEADS, t, dv);

            let dq_k = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh, false)).unwrap();
            let (_, [dx, dy]) = state_blocks_and_grid(&dq_k, ROWS as u32);
            let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_do", "p_w", "p_g", "p_dh_final"], vec![laid_q.clone(), laid_k.clone(), laid_do.clone(), w_b, laid_a.clone(), f32_bytes(&dhf)]);
            let at = n.len();
            n.extend(["p_dh_chunks", "p_dh0", "p_dv_new"]);
            b.extend([vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4], vec![0u8; ROWS * t * dv * 2]]);
            let dq_out = run_chunk_test_kernel(&dq_k, [dx, dy, 1], BATCH as u32, t, &n, b);
            let (dhc_b, dvn_b) = (dq_out[at].clone(), dq_out[at + 2].clone());

            let wy_k = emit_recurrence_chunk_bwd_wy_key_ptx(mk(RecurrenceKernelKind::ChunkBwdWyKey, true)).unwrap();
            let (mut n, mut b) = with_tbl(&["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g"], vec![laid_q, laid_k.clone(), vn_b, laid_do, hc_b, dhc_b, dvn_b.clone(), laid_a.clone()]);
            let at = n.len();
            n.extend(["p_dq", "p_dk", "p_dw", "p_dg"]);
            b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * 4]]);
            let wy_out = run_chunk_test_kernel(&wy_k, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
            let (dw_b, sd_wy) = (wy_out[at + 2].clone(), head_rows(&read_f32s(&wy_out[at + 3]), HEADS, t, 1));

            let wub_k = emit_recurrence_chunk_wu_bwd_ptx(mk(RecurrenceKernelKind::ChunkIntra, true)).unwrap();
            let (mut n, mut b) = with_tbl(&["p_k", "p_v", "p_beta", "p_g", "p_a", "p_dw", "p_du"], vec![laid_k, laid_v, laid_beta, laid_a, a_b, dw_b, dvn_b]);
            let at = n.len();
            n.extend(["p_dk", "p_dv", "p_dbeta", "p_dg"]);
            b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dv * 2], vec![0u8; ROWS * t * 4], vec![0u8; ROWS * t * 4]]);
            let wub_out = run_chunk_test_kernel(&wub_k, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &n, b);
            let sd_wu = head_rows(&read_f32s(&wub_out[at + 3]), HEADS, t, 1);

            for row in 0..ROWS {
                let (want_o, want_dg) = delta_row_bf16_f64_truth(row, t, dk, dv, &q, &k, &v, &beta, &dout, &a_truth, &h0, &dhf, &starts_row);
                let o_scale = want_o.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
                for i in 0..t * dv {
                    let g = f64::from(got_o[row * t * dv + i]);
                    assert!(g.is_finite() && (g - want_o[i]).abs() <= 3e-2 * o_scale, "delta se sm={sm:?} packed={packed} o[{i}] got={g:e} want={:e}", want_o[i]);
                }
                let dg_scale = want_dg.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
                for step in 0..t {
                    let idx = row * t + step;
                    if starts_row[step] {
                        assert_eq!(sd_wy[idx], 0.0, "delta se reset wy[{idx}] must be 0");
                        assert_eq!(sd_wu[idx], 0.0, "delta se reset wu[{idx}] must be 0");
                    } else {
                        let got = f64::from(sd_wy[idx] + sd_wu[idx]);
                        assert!(
                            got.is_finite() && (got - want_dg[step]).abs() <= 3e-2 * dg_scale,
                            "delta se sm={sm:?} packed={packed} steep={steep} row={row} t={step} got={got:e} want={:e} scale={dg_scale:e}",
                            want_dg[step]
                        );
                    }
                }
            }
        }

        // 3. Forked slot call entering a non-zero parent slot at row 0 (`starts[0] == 1`):
        //    `a_0` MUST decay the entered slot (`H_final = exp(a_0) * slot_0` when `K = 0`).
        {
            let (dk, dv, t) = (16usize, 16usize, 16usize);
            let mut tbl = Vec::new();
            for w in [0i32, t as i32, 1i32, 0i32] { tbl.extend_from_slice(&w.to_le_bytes()); }
            let mut forks = Vec::new();
            for w in [1i32, 0i32] { forks.extend_from_slice(&w.to_le_bytes()); }
            let mut a_in = vec![0.0f32; t];
            a_in[0] = -1.5;
            let mut slot0 = vec![0.0f32; dk * dv];
            slot0[0] = 2.0;
            let base = wu_spec(TargetSm::Sm103a, DecayKind::PerHead, t as u32, dk as u32, dv as u32);
            let mut h_spec = ChunkRecurrenceBwdSpec::plain(
                TargetSm::Sm103a,
                ReductionIoDType::F32,
                RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::ChunkState,
                    dtype: MmaDType::Tf32,
                    delta_rule: false,
                    batch: 1,
                    num_heads: 1,
                    has_state_in: true,
                    has_state_out: true,
                    accurate: true,
                    ..base.req
                },
            );
            h_spec.requested_key_heads = 1;
            h_spec.requested_chunks = 1;
            h_spec.slots = ChunkSlots::of(1, 0);
            h_spec.step_exponents = true;
            let hk = emit_recurrence_chunk_fwd_h_ptx(h_spec).unwrap();
            let (_, [hx, hy]) = state_blocks_and_grid(&hk, 1);
            let out = run_chunk_test_kernel(
                &hk, [hx, hy, 1], 1, t,
                &["p_k", "p_u", "p_g", "p_h0", "p_chunks", "p_forks", "p_h_chunks", "p_h_final"],
                vec![
                    vec![0u8; t * dk * 4], vec![0u8; t * dv * 4], f32_bytes(&a_in),
                    f32_bytes(&slot0), tbl, forks, vec![0u8; dk * dv * 4], vec![0u8; dk * dv * 4],
                ],
            );
            let hf = read_f32s(&out[7]);
            let want = 2.0f32 * (-1.5f32).exp();
            assert!((hf[0] - want).abs() <= 1e-5 * want, "forked slot a_0 decay: got={} want={want}", hf[0]);
        }

        // 4. Native `gated=true` on linear `ChunkFwdO` + `ChunkBwdWyKey` (un-gated BF16 `v` + FP32 `beta`):
        //    eliminates BF16 pre-rounding of `v * beta` in both `whole=false` and `whole=true`,
        //    cutting saturated-gate (`dt=30`, `a_step=-30`) `dA = sum_t dg[t] * dt[t]` error by >5x,
        //    and also holds exact FP64 parity under `DecayKind::None`.
        for (whole, sm) in [(false, TargetSm::Sm90a), (true, TargetSm::Sm103a)] {
            let (dk, dv, t) = (32usize, 32usize, 64usize);
            let nc = 1usize;
            let q: Vec<f32> = (0..t * dk).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
            let k: Vec<f32> = (0..t * dk).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
            let v: Vec<f32> = (0..t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
            let dout: Vec<f32> = (0..t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
            let beta = vec![30.0f32; t];
            let a_in = vec![-30.0f32; t];
            let h0: Vec<f32> = (0..dk * dv).map(|_| ((draw() - 0.5) * 0.2) as f32).collect();
            let dhf: Vec<f32> = (0..dk * dv).map(|_| ((draw() - 0.5) * 0.2) as f32).collect();
            let starts = vec![false; t];
            let q64: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
            let k64: Vec<f64> = k.iter().map(|&x| f64::from(x)).collect();
            let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
            let do64: Vec<f64> = dout.iter().map(|&x| f64::from(x)).collect();
            let veff64: Vec<f64> = v64
                .chunks_exact(dv)
                .zip(&beta)
                .flat_map(|(row, &b)| row.iter().map(move |&x| x * f64::from(b)))
                .collect();
            let v_preround: Vec<f32> = veff64.iter().map(|&x| x as f32).collect();
            let a_truth: Vec<f64> = a_in.iter().map(|&x| f64::from(x)).collect();
            let h0_64: Vec<f64> = h0.iter().map(|&x| f64::from(x)).collect();
            let df_64: Vec<f64> = dhf.iter().map(|&x| f64::from(x)).collect();
            let (want_o, _, want_dg) = linear_f64_forward_and_step_dg(&LinearF64Input {
                t, dk, dv, c, q: &q64, k: &k64, v_eff: &veff64, dout: &do64,
                a_step: &a_truth, h0: &h0_64, dfinal: &df_64, starts: &starts, readout: ChunkReadout::After,
            });
            let want_da: f64 = want_dg.iter().zip(&beta).map(|(&g, &b)| g * f64::from(b)).sum();

            let req_dtype = if whole { MmaDType::Tf32 } else { MmaDType::Bf16 };
            let mk = |kind: RecurrenceKernelKind, gated: bool, sd: bool| {
                let mut s = linear_spec(sm, ReductionIoDType::Bf16, req_dtype, kind, t, dk, dv, false);
                s.gated = gated;
                s.step_decay = sd;
                s.step_exponents = true;
                s
            };
            let hk = emit_recurrence_chunk_fwd_h_ptx(mk(RecurrenceKernelKind::ChunkState, true, false)).unwrap();
            let (_, [hx, hy]) = state_blocks_and_grid(&hk, 1);
            let h_out = run_chunk_test_kernel(
                &hk, [hx, hy, 1], 1, t,
                &["p_k", "p_u", "p_beta", "p_g", "p_h0", "p_h_chunks", "p_h_final"],
                vec![bf16_bytes(&k), bf16_bytes(&v), f32_bytes(&beta), f32_bytes(&a_in), f32_bytes(&h0),
                     vec![0u8; nc * dk * dv * 4], vec![0u8; dk * dv * 4]],
            );
            let hc = h_out[5].clone();
            let dqk = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh, false, false)).unwrap();
            let (_, [dx, dy]) = state_blocks_and_grid(&dqk, 1);
            let dq_out = run_chunk_test_kernel(
                &dqk, [dx, dy, 1], 1, t,
                &["p_q", "p_k", "p_do", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"],
                vec![bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&dout), f32_bytes(&a_in), f32_bytes(&dhf),
                     vec![0u8; nc * dk * dv * 4], vec![0u8; dk * dv * 4], vec![0u8; t * dv * 2]],
            );
            let dhc = dq_out[5].clone();

            let run_o_and_wy = |gated: bool| -> (Vec<f32>, f64) {
                let mut o_spec = mk(RecurrenceKernelKind::ChunkOutput, gated, false);
                o_spec.wide = true;
                let ok = emit_recurrence_chunk_fwd_o_ptx(o_spec).unwrap();
                let GridDimRule::Fixed(v_blocks_o) = ok.formal_abi.grid_rules[2] else { panic!("fixed O blocks") };
                let (o_names, o_bufs) = if gated {
                    (
                        vec!["p_q", "p_k", "p_v_new", "p_h_chunks", "p_beta", "p_g", "p_out"],
                        vec![bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&v), hc.clone(), f32_bytes(&beta), f32_bytes(&a_in), vec![0u8; t * dv * 4]],
                    )
                } else {
                    (
                        vec!["p_q", "p_k", "p_v_new", "p_h_chunks", "p_g", "p_out"],
                        vec![bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&v_preround), hc.clone(), f32_bytes(&a_in), vec![0u8; t * dv * 4]],
                    )
                };
                let o_out = run_chunk_test_kernel(&ok, [nc as u32, 1, v_blocks_o], 1, t, &o_names, o_bufs);
                let got_o = read_f32s(o_out.last().unwrap());

                let wyk = emit_recurrence_chunk_bwd_wy_key_ptx(mk(RecurrenceKernelKind::ChunkBwdWyKey, gated, true)).unwrap();
                let (w_names, w_bufs) = if gated {
                    (
                        vec!["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_beta", "p_g", "p_dq", "p_dk", "p_dg"],
                        vec![bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&v), bf16_bytes(&dout), hc.clone(), dhc.clone(),
                             f32_bytes(&beta), f32_bytes(&a_in), vec![0u8; t * dk * 2], vec![0u8; t * dk * 2], vec![0u8; t * 4]],
                    )
                } else {
                    (
                        vec!["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_g", "p_dq", "p_dk", "p_dg"],
                        vec![bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&v_preround), bf16_bytes(&dout), hc.clone(), dhc.clone(),
                             f32_bytes(&a_in), vec![0u8; t * dk * 2], vec![0u8; t * dk * 2], vec![0u8; t * 4]],
                    )
                };
                let wy_out = run_chunk_test_kernel(&wyk, [nc as u32, 1, 1], 1, t, &w_names, w_bufs);
                let dg = read_f32s(wy_out.last().unwrap());
                let da: f64 = dg.iter().zip(&beta).map(|(&g, &b)| f64::from(g) * f64::from(b)).sum();
                (got_o, da)
            };

            let (o_gated, da_gated) = run_o_and_wy(true);
            let (_, da_preround) = run_o_and_wy(false);
            let o_scale = want_o.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
            for (i, (&g, &w)) in o_gated.iter().zip(&want_o).enumerate() {
                assert!(
                    g.is_finite() && (f64::from(g) - w).abs() <= 2e-2 * o_scale,
                    "gated whole={whole} O[{i}] got={g:e} want={w:e}"
                );
            }
            let err_gated = (da_gated - want_da).abs() / want_da.abs().max(1e-30);
            let err_preround = (da_preround - want_da).abs() / want_da.abs().max(1e-30);
            assert!(
                err_gated <= 5e-4 && err_gated * 5.0 < err_preround,
                "gated whole={whole} sm={sm:?}: err_gated={err_gated:e} must be <=5e-4 and >5x better than preround={err_preround:e}"
            );
        }

        // 5. Varying per-token/per-head `beta[b, t, h]` across grouped heads (`B=2, Hk=1, Hv=2`),
        //    `BATCH=2`, tail length (`T=70`, 2 chunks), nonzero `h0` & `dh_final`, comparing `O`,
        //    `dQ`, `dK`, and (for `PerHead`) cumulative `dG` against an independent FP64 reference
        //    for BOTH `DecayKind::None` and ordinary `DecayKind::PerHead` (`step_decay=false`,
        //    `step_exponents=false`), catching `beta[i]` vs `beta[j]`, head-stride, and non-step bugs.
        for decay in [DecayKind::None, DecayKind::PerHead] {
            let (dk, dv, t) = (32usize, 32usize, 70usize);
            let nc = t.div_ceil(c);
            let q_k = unit_keys(&mut draw, t, dk);
            let k_k = unit_keys(&mut draw, t, dk);
            let q_h = value_rows(&q_k, t, dk);
            let k_h = value_rows(&k_k, t, dk);
            let v: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
            let dout: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
            // Distinct non-constant per-row, per-token write gates (`0.2..3.5`) so swapping `beta[i]`
            // and `beta[j]` or mixing heads fails immediately.
            let beta: Vec<f32> = (0..ROWS * t)
                .map(|idx| (0.2 + 3.3 * draw() + 0.37 * ((idx / t) as f64)) as f32)
                .collect();
            let h0: Vec<f32> = (0..ROWS * dk * dv).map(|_| ((draw() - 0.5) * 0.4) as f32).collect();
            let dhf: Vec<f32> = (0..ROWS * dk * dv).map(|_| ((draw() - 0.5) * 0.4) as f32).collect();
            let mut g_cum = vec![0.0f32; ROWS * t];
            if decay == DecayKind::PerHead {
                for row in 0..ROWS {
                    let mut acc = 0.0f32;
                    for step in 0..t {
                        if step % c == 0 {
                            acc = 0.0;
                        }
                        acc -= (0.05 + 0.15 * draw()) as f32;
                        g_cum[row * t + step] = acc;
                    }
                }
            }
            let mk_v = |kind: RecurrenceKernelKind, gated: bool| {
                let mut s = wu_spec(TargetSm::Sm90a, decay, t as u32, dk as u32, dv as u32);
                s.req.kind = kind;
                s.req.delta_rule = false;
                s.req.has_state_in = matches!(kind, RecurrenceKernelKind::ChunkState);
                s.req.has_state_out = matches!(kind, RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh);
                s.gated = gated;
                s
            };
            let laid_q = bf16_bytes(&tokens(&q_k, KEY_HEADS, t, dk));
            let laid_k = bf16_bytes(&tokens(&k_k, KEY_HEADS, t, dk));
            let laid_v = bf16_bytes(&tokens(&v, HEADS, t, dv));
            let laid_do = bf16_bytes(&tokens(&dout, HEADS, t, dv));
            let laid_beta = f32_bytes(&tokens(&beta, HEADS, t, 1));
            let laid_g = f32_bytes(&tokens(&g_cum, HEADS, t, 1));

            let hk = emit_recurrence_chunk_fwd_h_ptx(mk_v(RecurrenceKernelKind::ChunkState, true)).unwrap();
            let (_, [hx, hy]) = state_blocks_and_grid(&hk, ROWS as u32);
            let mut h_n = vec!["p_k", "p_u", "p_beta"];
            let mut h_b = vec![laid_k.clone(), laid_v.clone(), laid_beta.clone()];
            if decay == DecayKind::PerHead { h_n.push("p_g"); h_b.push(laid_g.clone()); }
            let h_at = h_n.len() + 1;
            h_n.extend(["p_h0", "p_h_chunks", "p_h_final"]);
            h_b.extend([f32_bytes(&h0), vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4]]);
            let h_out = run_chunk_test_kernel(&hk, [hx, hy, 1], BATCH as u32, t, &h_n, h_b);
            let hc_b = h_out[h_at].clone();

            let mut o_spec = mk_v(RecurrenceKernelKind::ChunkOutput, true);
            o_spec.wide = true;
            let ok = emit_recurrence_chunk_fwd_o_ptx(o_spec).unwrap();
            let GridDimRule::Fixed(v_blocks_o) = ok.formal_abi.grid_rules[2] else { panic!("fixed O blocks") };
            let mut o_n = vec!["p_q", "p_k", "p_v_new", "p_h_chunks", "p_beta"];
            let mut o_b = vec![laid_q.clone(), laid_k.clone(), laid_v.clone(), hc_b.clone(), laid_beta.clone()];
            if decay == DecayKind::PerHead { o_n.push("p_g"); o_b.push(laid_g.clone()); }
            o_n.push("p_out");
            o_b.push(vec![0u8; ROWS * t * dv * 4]);
            let o_out = run_chunk_test_kernel(&ok, [nc as u32, ROWS as u32, v_blocks_o], BATCH as u32, t, &o_n, o_b);
            let got_o = head_rows(&read_f32s(o_out.last().unwrap()), HEADS, t, dv);

            let dqk = emit_recurrence_chunk_bwd_dq_dh_ptx(mk_v(RecurrenceKernelKind::ChunkBwdDqDh, false)).unwrap();
            let (_, [dx, dy]) = state_blocks_and_grid(&dqk, ROWS as u32);
            let mut dq_n = vec!["p_q", "p_k", "p_do"];
            let mut dq_b = vec![laid_q.clone(), laid_k.clone(), laid_do.clone()];
            if decay == DecayKind::PerHead { dq_n.push("p_g"); dq_b.push(laid_g.clone()); }
            let dq_at = dq_n.len() + 1;
            dq_n.extend(["p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"]);
            dq_b.extend([f32_bytes(&dhf), vec![0u8; ROWS * nc * dk * dv * 4], vec![0u8; ROWS * dk * dv * 4], vec![0u8; ROWS * t * dv * 2]]);
            let dq_out = run_chunk_test_kernel(&dqk, [dx, dy, 1], BATCH as u32, t, &dq_n, dq_b);
            let dhc_b = dq_out[dq_at].clone();

            let wyk = emit_recurrence_chunk_bwd_wy_key_ptx(mk_v(RecurrenceKernelKind::ChunkBwdWyKey, true)).unwrap();
            let mut wy_n = vec!["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_beta"];
            let mut wy_b = vec![laid_q, laid_k, laid_v, laid_do, hc_b, dhc_b, laid_beta];
            if decay == DecayKind::PerHead { wy_n.push("p_g"); wy_b.push(laid_g); }
            let wy_at = wy_n.len();
            wy_n.extend(["p_dq", "p_dk"]);
            wy_b.extend([vec![0u8; ROWS * t * dk * 2], vec![0u8; ROWS * t * dk * 2]]);
            if decay == DecayKind::PerHead { wy_n.push("p_dg"); wy_b.push(vec![0u8; ROWS * t * 4]); }
            let wy_out = run_chunk_test_kernel(&wyk, [nc as u32, ROWS as u32, 1], BATCH as u32, t, &wy_n, wy_b);
            let got_dq = head_rows(&read_bf16s(&wy_out[wy_at]), HEADS, t, dk);
            let got_dk = head_rows(&read_bf16s(&wy_out[wy_at + 1]), HEADS, t, dk);
            let got_dg = (decay == DecayKind::PerHead).then(|| head_rows(&read_f32s(&wy_out[wy_at + 2]), HEADS, t, 1));

            let ln2 = std::f64::consts::LN_2;
            for row in 0..ROWS {
                let mut h_seq = vec![vec![0.0f64; dk * dv]; t + 1];
                for i in 0..dk * dv { h_seq[0][i] = f64::from(h0[row * dk * dv + i]); }
                let mut want_o = vec![0.0f64; t * dv];
                let mut step_dec = vec![1.0f64; t];
                for step in 0..t {
                    let dec = if decay == DecayKind::PerHead {
                        let g_prev = if step % c == 0 { 0.0 } else { f64::from(g_cum[row * t + step - 1]) };
                        (f64::from(g_cum[row * t + step]) - g_prev).exp2()
                    } else {
                        1.0
                    };
                    step_dec[step] = dec;
                    let b = f64::from(beta[row * t + step]);
                    for d in 0..dk {
                        let kd = f64::from(k_h[(row * t + step) * dk + d]) * b;
                        for e in 0..dv {
                            h_seq[step + 1][d * dv + e] = dec * h_seq[step][d * dv + e]
                                + kd * f64::from(v[(row * t + step) * dv + e]);
                        }
                    }
                    for e in 0..dv {
                        let mut acc = 0.0f64;
                        for d in 0..dk {
                            acc += f64::from(q_h[(row * t + step) * dk + d]) * h_seq[step + 1][d * dv + e];
                        }
                        want_o[step * dv + e] = acc;
                    }
                }
                let mut dh = vec![0.0f64; dk * dv];
                for i in 0..dk * dv { dh[i] = f64::from(dhf[row * dk * dv + i]); }
                let mut want_dq = vec![0.0f64; t * dk];
                let mut want_dk = vec![0.0f64; t * dk];
                let mut step_dg = vec![0.0f64; t];
                for step in (0..t).rev() {
                    for d in 0..dk {
                        let mut qg = 0.0f64;
                        let qd = f64::from(q_h[(row * t + step) * dk + d]);
                        for e in 0..dv {
                            let doe = f64::from(dout[(row * t + step) * dv + e]);
                            qg += h_seq[step + 1][d * dv + e] * doe;
                            dh[d * dv + e] += qd * doe;
                        }
                        want_dq[step * dk + d] = qg;
                    }
                    let b = f64::from(beta[row * t + step]);
                    for d in 0..dk {
                        let mut kg = 0.0f64;
                        for e in 0..dv {
                            kg += dh[d * dv + e] * f64::from(v[(row * t + step) * dv + e]);
                        }
                        want_dk[step * dk + d] = kg * b;
                    }
                    let mut dg_s = 0.0f64;
                    let dec = step_dec[step];
                    for i in 0..dk * dv {
                        dg_s += dh[i] * dec * h_seq[step][i];
                        dh[i] *= dec;
                    }
                    step_dg[step] = dg_s * ln2;
                }
                let check = |tag: &str, got: &[f32], want: &[f64]| {
                    let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
                    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                        assert!(
                            g.is_finite() && (f64::from(g) - w).abs() <= 3e-2 * scale,
                            "gated varying {decay:?} row={row} {tag}[{i}] got={g:e} want={w:e} scale={scale:e}"
                        );
                    }
                };
                check("O", &got_o[row * t * dv..(row + 1) * t * dv], &want_o);
                check("dQ", &got_dq[row * t * dk..(row + 1) * t * dk], &want_dq);
                check("dK", &got_dk[row * t * dk..(row + 1) * t * dk], &want_dk);
                if let Some(ref dg_all) = got_dg {
                    // Cumulative `dG` satisfies `rev_cumsum(dG)[step] == step_dg[step]` within each chunk.
                    let dg_row = &dg_all[row * t..(row + 1) * t];
                    let mut got_step = vec![0.0f32; t];
                    for ch in 0..nc {
                        let start = ch * c;
                        let end = (start + c).min(t);
                        let mut run = 0.0f64;
                        for step in (start..end).rev() {
                            run += f64::from(dg_row[step]);
                            got_step[step] = run as f32;
                        }
                    }
                    check("dG_step", &got_step, &step_dg);
                }
            }
        }

        // Rated-scan (Mamba-2 SSD) write-gate behavioral witness across `decays near zero` (-35),
        // `saturated gates` (dt = 30), and `the decay bound` (-5): proves `gated = true` +
        // `step_exponents = true` + `step_decay = true` on `ChunkFwdH`/`ChunkFwdO`/`ChunkBwdDqDh`/
        // `ChunkBwdWyKey` avoids pre-rounding `v * dt` to BF16 and matches exact FP64 `[1].rate`
        // (`sum_t dt_t * dL/d(a_t)`) well below `1e-3` relative RMS error.
        for (regime, step_g, dt_scale) in [
            ("decays_near_zero", -35.0f64, 1.35f64),
            ("saturated_gates", -1.2f64, 30.0f64),
            ("the_decay_bound", -5.0f64, 0.73f64),
        ] {
            for whole in [false, true] {
                let (t, dk, dv) = (72usize, 64usize, 64usize);
                let nc = t.div_ceil(c);
                let mut s_rng = 0x517cc1b727220a95u64 ^ (step_g.to_bits());
                let mut next_u = || {
                    s_rng = s_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s_rng >> 11) as f64) / ((1u64 << 53) as f64)
                };
                let q = unit_keys(&mut next_u, t, dk);
                let k = unit_keys(&mut next_u, t, dk);
                let v: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16(next_u() * 2.0 - 1.0) as f32).collect();
                let dout: Vec<f32> = (0..ROWS * t * dv).map(|_| bf16(next_u() * 2.0 - 1.0) as f32).collect();
                let h0: Vec<f32> = (0..ROWS * dk * dv).map(|_| ((next_u() - 0.5) * 0.4) as f32).collect();
                let dhf: Vec<f32> = (0..ROWS * dk * dv).map(|_| ((next_u() - 0.5) * 0.4) as f32).collect();
                let dt: Vec<f32> = (0..ROWS * t)
                    .map(|i| (dt_scale * (0.5 + ((i * 17) % 13) as f64 / 13.0)) as f32)
                    .collect();
                let rate: Vec<f32> = (0..HEADS)
                    .map(|h| (step_g / dt_scale * (0.85 + 0.1 * (h as f64))) as f32)
                    .collect();
                let a_step: Vec<f32> = (0..ROWS * t)
                    .map(|idx| {
                        let h = (idx / t) % HEADS;
                        (f64::from(dt[idx]) * f64::from(rate[h])) as f32
                    })
                    .collect();

                let q_h = value_rows(&q, t, dk);
                let k_h = value_rows(&k, t, dk);
                let laid_q = bf16_bytes(&tokens(&q, KEY_HEADS, t, dk));
                let laid_k = bf16_bytes(&tokens(&k, KEY_HEADS, t, dk));
                let laid_v = bf16_bytes(&tokens(&v, HEADS, t, dv));
                let laid_do = bf16_bytes(&tokens(&dout, HEADS, t, dv));
                let laid_dt = f32_bytes(&tokens(&dt, HEADS, t, 1));
                let laid_a = f32_bytes(&tokens(&a_step, HEADS, t, 1));

                let mk_r = |kind: RecurrenceKernelKind, gated: bool, sd: bool| {
                    let mut s = ChunkRecurrenceBwdSpec::plain(
                        TargetSm::Sm103a,
                        ReductionIoDType::Bf16,
                        RecurrencePlanRequest {
                            kind,
                            dtype: if whole { MmaDType::Tf32 } else { MmaDType::Bf16 },
                            decay: DecayKind::PerHead,
                            batch: BATCH as u32,
                            seq_len: t as u32,
                            num_heads: HEADS as u32,
                            key_dim: dk as u32,
                            value_dim: dv as u32,
                            conv_width: 0,
                            delta_rule: false,
                            has_skip: false,
                            has_silu: false,
                            has_bias: false,
                            has_state_in: kind == RecurrenceKernelKind::ChunkState,
                            has_state_out: matches!(
                                kind,
                                RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkBwdDqDh
                            ),
                            requested_chunk_size: 0,
                            requested_value_block: 0,
                            accurate: false,
                            uses_pdl: false,
                        },
                    );
                    s.requested_key_heads = KEY_HEADS as u32;
                    s.gated = gated;
                    s.step_decay = sd;
                    s.step_exponents = true;
                    s
                };

                let hk = emit_recurrence_chunk_fwd_h_ptx(mk_r(RecurrenceKernelKind::ChunkState, true, false)).unwrap();
                let (hx, hy) = match (hk.formal_abi.grid_rules[0], hk.formal_abi.grid_rules[1]) {
                    (GridDimRule::Fixed(vb), _) => (vb, ROWS as u32),
                    (_, GridDimRule::Fixed(vb)) => (ROWS as u32, vb),
                    _ => (ROWS as u32, 1),
                };
                let h_out = run_chunk_test_kernel(
                    &hk,
                    [hx, hy, 1],
                    BATCH as u32,
                    t,
                    &["p_k", "p_u", "p_beta", "p_g", "p_h0", "p_h_chunks", "p_h_final"],
                    vec![
                        laid_k.clone(),
                        laid_v.clone(),
                        laid_dt.clone(),
                        laid_a.clone(),
                        f32_bytes(&h0),
                        vec![0u8; ROWS * nc * dk * dv * 4],
                        vec![0u8; ROWS * dk * dv * 4],
                    ],
                );
                let hc_b = h_out[5].clone();

                let dqk = emit_recurrence_chunk_bwd_dq_dh_ptx(mk_r(RecurrenceKernelKind::ChunkBwdDqDh, false, false)).unwrap();
                let (dx, dy) = match (dqk.formal_abi.grid_rules[0], dqk.formal_abi.grid_rules[1]) {
                    (GridDimRule::Fixed(vb), _) => (vb, ROWS as u32),
                    (_, GridDimRule::Fixed(vb)) => (ROWS as u32, vb),
                    _ => (ROWS as u32, 1),
                };
                let dq_out = run_chunk_test_kernel(
                    &dqk,
                    [dx, dy, 1],
                    BATCH as u32,
                    t,
                    &["p_q", "p_k", "p_do", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"],
                    vec![
                        laid_q.clone(),
                        laid_k.clone(),
                        laid_do.clone(),
                        laid_a.clone(),
                        f32_bytes(&dhf),
                        vec![0u8; ROWS * nc * dk * dv * 4],
                        vec![0u8; ROWS * dk * dv * 4],
                        vec![0u8; ROWS * t * dv * 2],
                    ],
                );
                let dhc_b = dq_out[5].clone();

                let wyk = emit_recurrence_chunk_bwd_wy_key_ptx(mk_r(RecurrenceKernelKind::ChunkBwdWyKey, true, true)).unwrap();
                let wy_out = run_chunk_test_kernel(
                    &wyk,
                    [nc as u32, ROWS as u32, 1],
                    BATCH as u32,
                    t,
                    &["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_beta", "p_g", "p_dq", "p_dk", "p_dg"],
                    vec![
                        laid_q,
                        laid_k,
                        laid_v,
                        laid_do,
                        hc_b,
                        dhc_b,
                        laid_dt,
                        laid_a,
                        vec![0u8; ROWS * t * dk * 2],
                        vec![0u8; ROWS * t * dk * 2],
                        vec![0u8; ROWS * t * 4],
                    ],
                );
                let got_dg = head_rows(&read_f32s(&wy_out[10]), HEADS, t, 1);

                // Exact FP64 token-by-token adjoint for `[1].rate = sum_{b, t} dt * dL/d(a_t)`.
                let mut got_drate = [0.0f64; HEADS];
                let mut want_drate = [0.0f64; HEADS];
                for row in 0..ROWS {
                    let head = row % HEADS;
                    let mut h_seq = vec![vec![0.0f64; dk * dv]; t + 1];
                    for i in 0..dk * dv { h_seq[0][i] = f64::from(h0[row * dk * dv + i]); }
                    for step in 0..t {
                        let dec = f64::from(a_step[row * t + step]).exp();
                        let b = f64::from(dt[row * t + step]);
                        for d in 0..dk {
                            let kd = f64::from(k_h[(row * t + step) * dk + d]) * b;
                            for e in 0..dv {
                                h_seq[step + 1][d * dv + e] = dec * h_seq[step][d * dv + e]
                                    + kd * f64::from(v[(row * t + step) * dv + e]);
                            }
                        }
                    }
                    let mut dh = vec![0.0f64; dk * dv];
                    for i in 0..dk * dv { dh[i] = f64::from(dhf[row * dk * dv + i]); }
                    for step in (0..t).rev() {
                        for d in 0..dk {
                            let qd = f64::from(q_h[(row * t + step) * dk + d]);
                            for e in 0..dv {
                                dh[d * dv + e] += qd * f64::from(dout[(row * t + step) * dv + e]);
                            }
                        }
                        let dec = f64::from(a_step[row * t + step]).exp();
                        let mut dg_s = 0.0f64;
                        for i in 0..dk * dv {
                            dg_s += dh[i] * dec * h_seq[step][i];
                            dh[i] *= dec;
                        }
                        let b = f64::from(dt[row * t + step]);
                        want_drate[head] += b * dg_s;
                        got_drate[head] += b * f64::from(got_dg[row * t + step]);
                    }
                }
                let err_sq: f64 = got_drate.iter().zip(&want_drate).map(|(g, w)| (g - w).powi(2)).sum();
                let size_sq: f64 = want_drate.iter().map(|w| w.powi(2)).sum();
                let rel_rms = (err_sq / size_sq.max(1e-30)).sqrt();
                let tol = if whole { 5e-4 } else { 5e-3 };
                assert!(
                    rel_rms.is_finite() && rel_rms < tol,
                    "rated scan gated step_exponents {regime} whole={whole}: rel_rms={rel_rms:e} (tol={tol:e}) got={got_drate:?} want={want_drate:?}"
                );
            }
        }

        // Negative checks: non-PerHead and `step_exponents=true` without `step_decay=true` on
        // `ChunkBwdWyKey` / `ChunkWuBwd`, and `gated=true` with `delta_rule=true`, `PerKeyDim`,
        // or `score_tape=true` on `ChunkOutput`/`ChunkBwdWyKey` are rejected.
        let mut bad_pkd = wu_spec(TargetSm::Sm90a, DecayKind::PerKeyDim, 64, 64, 64);
        bad_pkd.step_exponents = true;
        assert!(emit_recurrence_chunk_fwd_wu_ptx(bad_pkd).is_err());
        let mut bad_none = wu_spec(TargetSm::Sm90a, DecayKind::None, 64, 64, 64);
        bad_none.step_exponents = true;
        assert!(emit_recurrence_chunk_fwd_wu_ptx(bad_none).is_err());
        let mut bad_wub = wu_spec(TargetSm::Sm90a, DecayKind::PerHead, 64, 64, 64);
        bad_wub.step_exponents = true;
        assert!(emit_recurrence_chunk_wu_bwd_ptx(bad_wub).is_err());
        let mut bad_wy = wu_spec(TargetSm::Sm90a, DecayKind::PerHead, 64, 64, 64);
        bad_wy.req.kind = RecurrenceKernelKind::ChunkBwdWyKey;
        bad_wy.step_exponents = true;
        assert!(emit_recurrence_chunk_bwd_wy_key_ptx(bad_wy).is_err());
        for kind in [RecurrenceKernelKind::ChunkOutput, RecurrenceKernelKind::ChunkBwdWyKey] {
            let mut bad_delta = wu_spec(TargetSm::Sm90a, DecayKind::PerHead, 64, 64, 64);
            bad_delta.req.kind = kind;
            bad_delta.req.delta_rule = true;
            bad_delta.gated = true;
            assert!(!bad_delta.options_taken(), "{kind:?} gated rejects delta_rule=true");
            let mut bad_pkd_g = wu_spec(TargetSm::Sm90a, DecayKind::PerKeyDim, 64, 64, 64);
            bad_pkd_g.req.kind = kind;
            bad_pkd_g.req.delta_rule = false;
            bad_pkd_g.gated = true;
            assert!(!bad_pkd_g.options_taken(), "{kind:?} gated rejects PerKeyDim");
        }
        let mut bad_st_g = wu_spec(TargetSm::Sm90a, DecayKind::PerHead, 64, 64, 64);
        bad_st_g.req.kind = RecurrenceKernelKind::ChunkOutput;
        bad_st_g.req.delta_rule = false;
        bad_st_g.gated = true;
        bad_st_g.score_tape = true;
        assert!(!bad_st_g.options_taken(), "ChunkOutput gated rejects score_tape");
    }
}
