//! Reverse state carry and per-chunk gradients. A packed chunk's first and last documents own the entering and leaving state adjoints.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    FormalBufferSpec, FormalParamRole, FormalTmaExpectation,
    GridDimRule, ScalarParamRule, derive_expected_tma_spec_with_dtype, dtype_bit,
    mma_dtype_to_tma_dtype,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::{
    CopyAtom, MmaAtom, MmaSyncCoordRegs, MmaSyncScale, TileRows, TmaCopy,
    emit_composed_addr, emit_cp_async, emit_cp_async_commit, emit_cp_async_wait,
    emit_elected_tma_issue, emit_ldmatrix, emit_mma_sync_coords,
    emit_row_swizzle, emit_wgmma_fence, emit_wgmma_wait, mma_operand_type, smem_desc_template,
    tile_layout,
};
use crate::codegen::prefetch::{
    Copies, StepRing, emit_shared_ring, with_ring_registers,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up,
};
use crate::codegen::legalize::{IsaRequest, ProductPath, NvidiaTargetFacts};
use super::RecurrenceLaunchPlan;
use crate::codegen::tma::{TmaDataType, emit_tma_tile_atoms_rolled, tma_atom_loop_registers, tma_atom_subtile_offset};
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, emit_load_global_ptrs, emit_pdl_exit,
    finalize_planned_recurrence_kernel, gram, legalize_recurrence_request, select_recurrence_tile,
};
use crate::codegen::recurrence::heads::{
    CHUNK, SPAN_F32, SPAN_PRED, SPAN_U32, SPAN_U64, chunk_grid, chunk_states, decay_operand,
    documents_within, emit_batch_rows, emit_chunk_count, emit_chunk_span, emit_chunk_starts,
    emit_block_element, emit_block_offset, emit_document_first_row, emit_each_element, emit_each_quad, emit_first_document, emit_fork_entry,
    emit_heads, emit_entry_block, emit_entry_element, emit_last_document, emit_launch_chunk, emit_load_chunk,
    emit_one_document_throughout, emit_row_address, emit_slot_block, emit_slot_element, emit_wide_index_bytes, head_state,
    leading_operand, push_chunk_table,
    slot_states, state_head_bytes, table_tag, token_operand, token_output, token_stride, token_vector, value_head_rows,
};
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_YZ, ChunkBwdSmemLayout, RecurrenceKernelKind, RecurrencePlanError,
    RecurrencePlanRequest, chunk_elem_bytes, plan_chunk_bwd_dq_dh, resident_backward_tiles_mode,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::io_to_buffer_dtype;

/// Complete specification for Stage 4 chunked recurrence backward kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkRecurrenceBwdSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    /// The keys' (and queries') heads, each read by `num_heads / key_heads` value heads (`Hk < Hv`, grouped
    /// queries); zero, the value heads' own.
    pub requested_key_heads: u32,
    /// A packed row's chunks: the entries of the table each launch reads as its last operand (`S32 [B, NC, 4]`,
    /// `heads::TABLE_WORDS`: each chunk's first token, its tokens and the 64-bit mask of the rows starting a
    /// document in it), so each document's state enters as zero at its first row, whole in a chunk or in part, the
    /// table's chunks past a row's last of no tokens; zero, a row's tokens in turn, `ceil(T / C)` chunks.
    pub requested_chunks: u32,
    /// Whether the delta rule's correction reads along reads of its own, `R` (the keys' heads and width, the WY
    /// launch's and its backward's operand after the decays): an erase along a read, `S' = (I - beta k r^T) D S +
    /// beta k v^T`, its Gram `beta_i R_i . K_j 2^(g_i - g_j)` and `W = T (beta R 2^g)`; false, the keys' own (`R =
    /// K`). The states' and outputs' launches read `W` alone, so they take none.
    pub reads: bool,
    /// A forked call's table of memories (`ChunkSlots`): the documents of a packed row's chunk table each
    /// entering a slot's memory and leaving its final in one, the state's walk and its gradient's alone; none
    /// for an unforked call.
    pub slots: ChunkSlots,
    /// The linear rule's write gate, `F32 [B, T, Hv]` after its values (`p_beta`): the states launch scales its
    /// decayed keys by it in fp32, `K 2^(g_last - g) beta` rounded once, its values as they come; none elsewhere.
    pub gated: bool,
    /// The state each token's query reads (`ChunkReadout`): the output's launch and the two that pull it back,
    /// which read the queries; every other launch the state's own, after each update.
    pub readout: ChunkReadout,
    /// Whether `ChunkOutput` writes `p_out` or `ChunkBwdDqDh` writes `p_dv_new` in fp32
    /// (`F32 [B, T, Hv, Dv]`), unrounded for a caller that combines it in fp32 (an epilogue sum,
    /// skip-connection adjoint, or sequence-split merge) and rounds once; false writes the tokens'
    /// dtype. Other stages reject `wide`.
    pub wide: bool,
    /// The tape of states and of their adjoints in the tokens' dtype (`tape_dtype`), as the tensor cores read
    /// them: the states' launch's result and the output's and WY-key backward's operand, the adjoint walk's
    /// result and the WY-key backward's operand. The running state, its adjoint and slot transfers stay fp32.
    pub token_tape: bool,
    /// Store the masked scores before any own-write term in the output
    /// launch, or reuse them instead of repeating QK for each value stripe.
    pub score_tape: bool,
    /// Emit pre-scaled keys `K * 2^(g_last - g)` (masked to the chunk's last document) from
    /// `ChunkFwdWu`, or consume them in `ChunkFwdH`/`ChunkBwdDqDh` with only terminal `g_last`.
    pub key_tape: bool,
    /// Emit pre-scaled queries `Q * 2^g_q` (masked to the chunk's first document) from
    /// `ChunkFwdO`, or consume them in `ChunkBwdDqDh` alongside `score_tape` and `key_tape`.
    pub query_tape: bool,
    /// Emit only the score/query tapes (`p_scores`, optional `p_qg`) from `ChunkFwdO`, omitting
    /// `p_v_new`, `p_h_chunks`, `p_out`, both readout contractions, and value-stripe grid splits.
    /// Used when rematerializing tapes for backward without recomputing an unused readout.
    pub tapes_only: bool,
    /// Whether the output's launch weighs each token's own write (`F32 [Hv, Dk]` after the decays, `p_own`;
    /// RWKV6's bonus `u`): its scores' diagonal `S[i, i] = sum_d Q[i, d] own[d] K[i, d]`, undecayed, the place a
    /// readout before the update leaves empty, so `o_i = q_i^T S_{i-1} + (q_i^T diag(own) k_i) v_i`; none
    /// elsewhere (its gradient is the caller's, elementwise a token).
    pub own: bool,
    /// Emit per-token natural-log step decay gradients `dL/d(a_k)` directly without `q·dQ - k·dK`
    /// cancellation (`PerHead` `ChunkBwdWyKey` and `ChunkWuBwd` only); false emits cumulative-exponent
    /// gradients `dL/d(g_t)` for callers that follow with a reverse prefix scan.
    pub step_decay: bool,
    /// Interpret `p_g` as natural-log per-token decay steps `a_t <= 0` (`PerHead` only) and form all
    /// intra-chunk pair/prefix/suffix/total exponents as zero-subtraction sums of steps scaled by
    /// `1 / ln(2)` inside each chunk. On backward launches that emit `p_dg` (`ChunkBwdWyKey` and
    /// `ChunkWuBwd`), requires `step_decay == true`.
    pub step_exponents: bool,
    pub req: RecurrencePlanRequest,
}

/// The state a token's query reads, which the output's launch and its two backward launches read alike: its scores'
/// mask over a chunk's tokens (`j < limit(i)`) and its query's exponent, each token's decay the chunk's cumulative
/// base-2 log `g` (zero before its first token).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkReadout {
    /// The state after the token's update, `o_i = q_i^T S_i`: `j <= i`, its query decayed to `g_i`.
    After,
    /// The state entering the token, `o_i = q_i^T S_{i-1}` (RWKV6's): `j < i`, its query decayed to `g_{i-1}`, zero
    /// at a chunk's first token, so no exponent is negated (`2^(-g)` overflows at strong decay).
    Before,
    /// The state after the token's decay less every write of its group of `ranks` tokens (Mamba-3's, its MIMO ranks
    /// laid in turn), `o_i = q_i^T (S_i - sum_{j in group(i)} 2^(g_i - g_j) k_j v_j^T)`: `j / R < i / R`, its query
    /// decayed to `g_i`; a group a chunk's alone (`R` divides `C`).
    Apart { ranks: u32 },
}

impl ChunkReadout {
    /// Whether a chunk holds whole groups of the readout's tokens.
    pub const fn grouped(self) -> bool {
        match self {
            Self::Apart { ranks } => ranks > 0 && CHUNK.is_multiple_of(ranks),
            Self::After | Self::Before => true,
        }
    }

    /// The kernel name's part naming the readout (none after the update).
    pub fn tag(self) -> String {
        match self {
            Self::After => String::new(),
            Self::Before => "_rb".into(),
            Self::Apart { ranks } => format!("_ra{ranks}"),
        }
    }
}

/// `pred` where token `row`'s query reads token `col`'s write within their chunk (`ChunkReadout`: `col <= row`
/// after the update, `col < row` before it or apart from its own, `col / R < row / R` apart from its group's), each
/// a register or an immediate; a group's bound in `%r_rlim`.
pub(super) fn emit_readout_mask(body: &mut Vec<Line>, readout: ChunkReadout, pred: &str, col: &str, row: &str) {
    match readout {
        ChunkReadout::After => body.emit(Line::scalar(Alu::SetpLeU32, pred, [vreg_op(col), vreg_op(row)])),
        ChunkReadout::Before | ChunkReadout::Apart { ranks: 1 } => {
            body.emit(Line::scalar(Alu::SetpLtU32, pred, [vreg_op(col), vreg_op(row)]));
        }
        ChunkReadout::Apart { ranks } => {
            body.emit(Line::scalar(Alu::DivU32, "%r_rlim", [vreg_op(row), imm(ranks as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_rlim", [vreg_op("%r_rlim"), imm(ranks as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, pred, [vreg_op(col), vreg_op("%r_rlim")]));
        }
    }
}

fn emit_prior_query_row(body: &mut Vec<Line>, row: &str) -> &'static str {
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_q0", [vreg_op(row), imm(0)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_qrow", [vreg_op(row), imm(1)]));
    body.emit(Line::guarded("%p_q0", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_qrow".into(), srcs: vec![imm(0)] }));
    "%r_qrow"
}

/// One exponent for a head or consecutive exponents for its key
/// columns (`(col_reg, width, tma_g)` where `tma_g` selects TMA B128/B64 swizzle layout).
/// A read before the update starts at zero and then uses
/// the preceding token. Preserve the caller's tile address if needed.
pub(super) fn emit_query_exponent(
    body: &mut Vec<Line>, readout: ChunkReadout, row: &str, keys: Option<(&str, u32, bool)>, gates: &[&str], addr: &str,
) {
    let before = readout == ChunkReadout::Before;
    let at = if before { emit_prior_query_row(body, row) } else { row };
    if let Some((column, width, tma_g)) = keys {
        if tma_g {
            body.emit(Line::scalar(Alu::ShlB32, "%r_idx", [vreg_op(&column), imm(2)]));
            let layout = tile_layout(
                width * 4,
                tile_swizzle(width * 4),
                tile_atom_bytes(width * 4),
                CHUNK,
                true,
            );
            emit_composed_addr(
                body,
                &layout,
                (addr, "%r_g_addr"),
                (at, "%r_idx", "%r_cm_cg", "%r_cm_cl"),
            );
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op(&at), imm(width as u64), vreg_op(&column)]));
            body.emit(Line::scalar(Alu::MadLoU32, addr, [vreg_op("%r_idx"), imm(4), vreg_op("%r_g_addr")]));
            emit_bank_address(body, addr, at, width * 4);
        }
    } else {
        body.emit(Line::scalar(Alu::MadLoU32, &addr, [vreg_op(&at), imm(4), vreg_op("%r_g_addr")]));
    }
    body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, addr, gates)));
    if before {
        for gate in gates {
            body.emit(Line::guarded("%p_q0", false, Typed::Scalar { op: Alu::MovF32, dst: gate.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        }
    }
}

/// Byte offsets inside the 1 KiB `PerHead` `g_off` SMEM region when `step_exponents == true`:
/// `[0..256)` raw base-2 steps `s[0..64]`, `[256..512)` inclusive prefix sums `P[0..64]` (`total`
/// at `STEP_TOTAL_OFF = 508`), `[512..768)` exclusive reverse suffix sums `S[0..64]`.
pub(super) const STEP_PREFIX_OFF: u32 = CHUNK * 4;
pub(super) const STEP_TOTAL_OFF: u32 = STEP_PREFIX_OFF + (CHUNK - 1) * 4;
pub(super) const STEP_SUFFIX_OFF: u32 = CHUNK * 8;

/// Reads a single head-wide query exponent for `row` under `spec.readout`, pulling from the
/// scanned prefix table (`%r_g_addr + STEP_PREFIX_OFF`) when `spec.step_exponents` is enabled.
pub(super) fn emit_head_query_exponent(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    row: &str,
    dst: &str,
    addr: &str,
) {
    let before = spec.readout == ChunkReadout::Before;
    let at = if before { emit_prior_query_row(body, row) } else { row };
    body.emit(Line::scalar(Alu::MadLoU32, &addr, [vreg_op(&at), imm(4), vreg_op("%r_g_addr")]));
    if spec.step_exponents {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr { base: vreg_op(addr), offset: (STEP_PREFIX_OFF) as i64 } }));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr { base: vreg_op(addr), offset: 0 } }));
    }
    if before {
        body.emit(Line::guarded("%p_q0", false, Typed::Scalar { op: Alu::MovF32, dst: dst.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
    }
}

/// Zeroes mid-chunk document-start steps (`r > 0`) and computes the requested 64-element prefix
/// (`P` at `+STEP_PREFIX_OFF`, `total` at `+STEP_TOTAL_OFF`) and/or suffix (`S` at `+STEP_SUFFIX_OFF`)
/// tables inside the 1 KiB `%r_g_addr` region from the base-2 steps `s[0..64]` at `%r_g_addr + 0`
/// using warp 0 in registers with a single CTA `bar.sync 0`.
pub(super) fn emit_prepare_step_exponents(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    need_prefix: bool,
    need_suffix: bool,
) {
    if !spec.step_exponents {
        return;
    }
    let done_lbl = format!("L_PSE_DONE_{}", body.len());
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(32)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: done_lbl.to_string() }));
    super::lanes::emit_warp_load_steps_64_f32(
        body,
        ("%r_g_addr", 0),
        documents_within(spec),
        "%f_dg",
        "%f_old",
    );
    if need_prefix {
        super::lanes::emit_warp_scan_64_f32(
            body,
            super::lanes::ScanDir::ForwardIncl,
            "%f_dg",
            "%f_old",
            "%f_gi",
        );
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dg")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (STEP_PREFIX_OFF) as i64 } }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_old")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (STEP_PREFIX_OFF + 128) as i64 } }));
    }
    if need_suffix {
        if need_prefix {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dg".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
        }
        super::lanes::emit_warp_scan_64_f32(
            body,
            super::lanes::ScanDir::ReverseExcl,
            "%f_dg",
            "%f_old",
            "%f_gi",
        );
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dg")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (STEP_SUFFIX_OFF) as i64 } }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_old")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (STEP_SUFFIX_OFF + 128) as i64 } }));
        if !need_prefix {
            // `total = s[0] + S[0]`, stored at `STEP_TOTAL_OFF` so `Carry::publish` reads one slot.
            body.emit(Line::guarded("%p_t0", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr::from("%r_g_addr") }));
            body.emit(Line::guarded("%p_t0", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_dg".into(), srcs: vec![vreg_op("%f_dg"), vreg_op("%f_old")] }));
            body.emit(Line::guarded("%p_t0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dg")], addr: ins::Addr { base: vreg_op("%r_g_addr"), offset: (STEP_TOTAL_OFF) as i64 } }));
        }
    }
    body.emit(Line::Label(done_lbl.to_string()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
}

fn score_row(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, row: &str) {
    if spec.req.decay == DecayKind::PerHead && !spec.step_exponents {
        emit_query_exponent(body, spec.readout, row, None, &["%f_gi"], "%r_saddr");
    }
    if documents_within(spec) {
        emit_document_first_row(body, "%r_dfirst", row);
    }
}

fn load_score_gates(body: &mut Vec<Line>, column: &str, regs: &[&str]) {
    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(column), imm(4), vreg_op("%r_beta_addr")]));
    body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", regs)));
}

/// The score and its cotangent have the same support. Never form the
/// reciprocal of a later or unrelated document's decay outside it.
fn weigh_score(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, row: &str, col: &str, value: &str, (gate, beta): (&str, &str), scale: f32,
) {
    emit_readout_mask(body, spec.readout, "%p_in", col, row);
    if documents_within(spec) {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op(col), vreg_op("%r_dfirst")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
    }
    if spec.req.decay == DecayKind::PerHead {
        let power = Alu::ex2(spec.req.accurate);
        if spec.step_exponents {
            body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: power, dst: "%f_dg".into(), srcs: vec![vreg_op(gate)] }));
        } else {
            body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::SubF32, dst: "%f_dg".into(), srcs: vec![vreg_op("%f_gi"), vreg_op(gate)] }));
            body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: power, dst: "%f_dg".into(), srcs: vec![vreg_op("%f_dg")] }));
        }
        if scale != 1.0 {
            body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MulF32, dst: ins::Reg::from("%f_dg"), srcs: vec![vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(scale.to_bits()))] }));
        }
        body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MulF32, dst: value.into(), srcs: vec![vreg_op(value), vreg_op("%f_dg")] }));
    }
    if spec.gated {
        body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MulF32, dst: ins::Reg::from(&value[..]), srcs: vec![vreg_op(&value), vreg_op(&beta)] }));
    }
    body.emit(Line::guarded("%p_in", true, Typed::Scalar { op: Alu::MovF32, dst: value.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
}

/// Before the update a token's query term of its exponent's gradient is the next token's (`ChunkReadout::Before`):
/// `%r_qrow` the row after `%r_lr`, `%p_qn` where it is one of the chunk's tokens (`%r_lr` before `%r_last`), else
/// `%r_lr` itself, whose term its caller zeroes. Returns the row's register.
pub(super) fn emit_next_query_row(body: &mut Vec<Line>) -> &'static str {
    body.emit(Line::scalar(Alu::AddU32, "%r_qrow", [vreg_op("%r_lr"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_qn", [vreg_op("%r_lr"), vreg_op("%r_last")]));
    body.emit(Line::guarded("%p_qn", true, Typed::Scalar { op: Alu::MovU32, dst: "%r_qrow".into(), srcs: vec![vreg_op("%r_lr")] }));
    "%r_qrow"
}

/// The readout's registers: a group's bound and the token before a query's.
pub(super) const READOUT_U32: [&str; 2] = ["%r_rlim", "%r_qrow"];
/// The readout's predicates: a chunk's first token, and a row's successor within its chunk's tokens.
pub(super) const READOUT_PRED: [&str; 2] = ["%p_q0", "%p_qn"];

/// A forked call's table of memories: its `given` memories (`F32 [B, S', Hv, Dk, Dv]`, the states' walk's
/// operand in the entering state's place, a row's start and a cache's; at least one), then the `held` slots its
/// documents store their finals in (`F32 [B, H, Hv, Dk, Dv]`, the walk's result after the final state). A document
/// enters slot `load` (one-based over the given then the held; zero, a zero memory) and leaves its final in held
/// slot `store` (zero, none), each a chunk's word of the forks table (`S32 [B, NC, 2]`, `heads::fork_words`: its
/// first chunk's load, its last chunk's store; -1 and zero elsewhere), which only a later document of the row
/// enters. The walks read a document's start from its load alone, the chunk table's reset word aside. The
/// gradient's walk returns the given memories' gradient in the entering state's (`p_dh0`) and the held ones' after
/// its results (`p_dheld`). Where `entries` is past zero, each of the call's `entries` documents adds its entry
/// write to the memory it enters (`F32 [B, D, Hv, Dk, Dv]`, `p_entries`, the states' walk's operand after the
/// forks table; its first chunk's third forks word the document, -1 elsewhere), whose gradient, the memory's it
/// entered, the gradient's walk returns after the held ones' (`p_dentries`; a document entering no chunk's zero).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSlots {
    pub given: u32,
    pub held: u32,
    pub entries: u32,
    /// Adjacent key pairs rotated on a slot load, before adding its entry.
    /// One (cos, sin) pair per chunk, head and key pair, f32 [B, NC, Hv, A, 2].
    pub turns: u32,
    /// The state walk's documents read only given slots. A storing chunk terminates its
    /// document and owns the held slot at that chunk's index. Unused slots are zero.
    pub independent: bool,
}

impl ChunkSlots {
    /// An unforked call's: no table.
    pub const NONE: Self = Self::of(0, 0);

    /// A forked call's table of `given` memories and `held` slots, its documents adding no entry write.
    pub const fn of(given: u32, held: u32) -> Self {
        Self { given, held, entries: 0, turns: 0, independent: false }
    }

    /// Whether the call is forked: its table holds given memories.
    pub const fn forked(self) -> bool {
        self.given > 0
    }
}

impl ChunkRecurrenceBwdSpec {
    /// Default options for a chunked recurrence launch on `target_sm`.
    pub const fn plain(target_sm: TargetSm, io_dtype: ReductionIoDType, req: RecurrencePlanRequest) -> Self {
        Self {
            target_sm,
            io_dtype,
            requested_key_heads: 0,
            requested_chunks: 0,
            reads: false,
            slots: ChunkSlots::NONE,
            gated: false,
            readout: ChunkReadout::After,
            wide: false,
            token_tape: false,
            score_tape: false,
            key_tape: false,
            query_tape: false,
            tapes_only: false,
            own: false,
            step_decay: false,
            step_exponents: false,
            req,
        }
    }

    /// The keys' heads (`requested_key_heads`, else the value heads').
    pub const fn key_heads(&self) -> u32 {
        if self.requested_key_heads == 0 { self.req.num_heads } else { self.requested_key_heads }
    }

    /// Whether global tokens are 16-bit (`Bf16`/`F16`) widened on load and narrowed on store
    /// while shared tiles, state/score tapes, and contractions remain FP32 (`MmaDType::Tf32`).
    pub const fn mixed_whole(&self) -> bool {
        matches!(self.req.dtype, MmaDType::Tf32)
            && matches!(self.io_dtype, ReductionIoDType::Bf16 | ReductionIoDType::F16)
    }

    /// Whether `io_dtype` and `req.dtype` form a legal pair for this chunk stage: exact match, or
    /// mixed-IO `whole` (`Bf16`/`F16` tokens with `Tf32` FP32 intermediates) on `ChunkState`,
    /// `ChunkOutput`, `ChunkBwdDqDh`, or `ChunkBwdWyKey` without `PerKeyDim` decay or `token_tape`.
    pub const fn dtype_pair_ok(&self) -> bool {
        matches!(
            (self.io_dtype, self.req.dtype),
            (ReductionIoDType::Bf16, MmaDType::Bf16)
                | (ReductionIoDType::F16, MmaDType::F16)
                | (ReductionIoDType::F32, MmaDType::Tf32)
        ) || (self.mixed_whole()
            && !self.token_tape
            && !matches!(self.req.decay, DecayKind::PerKeyDim)
            && matches!(
                self.req.kind,
                RecurrenceKernelKind::ChunkState
                    | RecurrenceKernelKind::ChunkOutput
                    | RecurrenceKernelKind::ChunkBwdDqDh
                    | RecurrenceKernelKind::ChunkBwdWyKey
            ))
    }

    /// Storage between the state producer and the consumer of the tape.
    pub(super) const fn tape_dtype(&self) -> ReductionIoDType {
        if self.token_tape { self.io_dtype } else { ReductionIoDType::F32 }
    }

    /// The specialization key's mark of a tape in the tokens' dtype, so the two storages are two kernels.
    pub(super) const fn tape_tag(&self) -> &'static str {
        if !matches!(self.tape_dtype(), ReductionIoDType::F32) { "_ht16" } else { "" }
    }

    /// Head-wide gates retain a second bf16 term in the state adjoint (`req`-only predicate shared
    /// between `select_recurrence_tile` and `plan_chunk_bwd_dq_dh_internal`).
    pub const fn split_head_gate_req(req: RecurrencePlanRequest) -> bool {
        matches!(req.dtype, MmaDType::Bf16) && matches!(req.decay, DecayKind::PerHead)
    }

    /// Head-wide gates retain a second bf16 term in the state adjoint.
    pub const fn split_head_gate(&self) -> bool {
        Self::split_head_gate_req(self.req)
    }

    /// Whether this chunked launch executes contractions on tensor cores (`false` for accurate
    /// FP32, which runs IEEE 754 `fma.rn.f32` on CUDA cores instead of TF32 MMA).
    pub const fn uses_tensor_cores(&self) -> bool {
        chunk_uses_tensor_cores(self.req.dtype, self.req.accurate)
    }

    /// Whether `ChunkBwdDqDh` places value stripes along `grid.x` (`B * Hv <= CUDA_MAX_GRID_YZ`)
    /// rather than `grid.y` (shared between `derive_dq_dh_layout` and PJRT work accounting).
    pub const fn dq_dh_v_fastest_req(req: RecurrencePlanRequest) -> bool {
        (req.batch as u64) * (req.num_heads as u64) <= CUDA_MAX_GRID_YZ as u64
    }

    /// Whether this `ChunkBwdDqDh` spec places value stripes along `grid.x` rather than `grid.y`.
    pub const fn dq_dh_v_fastest(&self) -> bool {
        Self::dq_dh_v_fastest_req(self.req)
    }

    /// Whether this walk consumes pre-scaled keywise operands (`key_tape` for forward, or
    /// `score_tape && key_tape && query_tape` for backward) and therefore stages only the single
    /// terminal exponent row `g[last, 0..dk]` (`<= 1 KiB`) per chunk instead of `[64, dk]` (`32 KiB`).
    pub const fn terminal_gate(&self) -> bool {
        matches!(self.req.decay, DecayKind::PerKeyDim)
            && match self.req.kind {
                RecurrenceKernelKind::ChunkState => self.key_tape,
                RecurrenceKernelKind::ChunkBwdDqDh => self.score_tape && self.key_tape && self.query_tape,
                _ => false,
            }
    }

    /// A stage accepts exactly the options it implements: a tape in the tokens' dtype is a launch's that stores
    /// or reads one, never the WY launch's or its backward's.
    pub const fn options_taken(&self) -> bool {
        self.reads_taken() && self.gated_taken() && self.slots_taken() && self.readout_taken()
            && self.own_taken()
            && (!self.wide || matches!(self.req.kind,
                RecurrenceKernelKind::ChunkOutput | RecurrenceKernelKind::ChunkBwdDqDh))
            && (!self.score_tape || matches!(self.req.kind,
                RecurrenceKernelKind::ChunkOutput | RecurrenceKernelKind::ChunkBwdDqDh))
            && (!self.key_tape || (matches!(self.req.decay, DecayKind::PerKeyDim)
                && match self.req.kind {
                    RecurrenceKernelKind::ChunkIntra => true,
                    RecurrenceKernelKind::ChunkState => !self.gated,
                    RecurrenceKernelKind::ChunkBwdDqDh => self.score_tape && self.query_tape,
                    _ => false,
                }))
            && (!self.query_tape || (matches!(self.req.decay, DecayKind::PerKeyDim)
                && match self.req.kind {
                    RecurrenceKernelKind::ChunkOutput => true,
                    RecurrenceKernelKind::ChunkBwdDqDh => self.score_tape && self.key_tape,
                    _ => false,
                }))
            && (!self.tapes_only || (matches!(self.req.kind, RecurrenceKernelKind::ChunkOutput)
                && self.score_tape
                && !self.wide
                && !self.own
                && !self.token_tape
                && !self.gated
                && self.req.requested_value_block == 0))
            && (!self.token_tape || matches!(self.req.kind,
                RecurrenceKernelKind::ChunkState | RecurrenceKernelKind::ChunkOutput
                    | RecurrenceKernelKind::ChunkBwdDqDh | RecurrenceKernelKind::ChunkBwdWyKey))
            && (!self.step_decay || (matches!(self.req.decay, DecayKind::PerHead)
                && matches!(self.req.kind, RecurrenceKernelKind::ChunkBwdWyKey | RecurrenceKernelKind::ChunkIntra)))
            && (!self.step_exponents || (matches!(self.req.decay, DecayKind::PerHead)
                && (!matches!(self.req.kind, RecurrenceKernelKind::ChunkBwdWyKey) || self.step_decay)))
    }

    /// Whether the launch takes the reads `spec` asks of it (`reads`): the WY launch and its backward alone
    /// (`ChunkIntra`) read reads of their own; every other chunked launch reads `W` or the keys.
    pub const fn reads_taken(&self) -> bool {
        !self.reads || matches!(self.req.kind, RecurrenceKernelKind::ChunkIntra)
    }

    /// Whether the launch takes the write gate `spec` asks of it (`gated`): the linear rule's
    /// states launch (`ChunkState`), or its output / WY-key backward (`ChunkOutput`,
    /// `ChunkBwdWyKey`) under head-wide or no decay without a score tape.
    pub const fn gated_taken(&self) -> bool {
        !self.gated
            || (!self.req.delta_rule
                && (matches!(self.req.kind, RecurrenceKernelKind::ChunkState)
                    || (matches!(
                        self.req.kind,
                        RecurrenceKernelKind::ChunkOutput | RecurrenceKernelKind::ChunkBwdWyKey
                    ) && !matches!(self.req.decay, DecayKind::PerKeyDim)
                        && !self.score_tape)))
    }

    /// Whether the launch takes the readout `spec` asks of it (`readout`): any after the update; another the launches
    /// that read the queries (the output's and its two backward launches) alone, over whole groups a chunk.
    pub const fn readout_taken(&self) -> bool {
        matches!(self.readout, ChunkReadout::After)
            || (self.readout.grouped()
                && matches!(
                    self.req.kind,
                    RecurrenceKernelKind::ChunkOutput
                        | RecurrenceKernelKind::ChunkBwdDqDh
                        | RecurrenceKernelKind::ChunkBwdWyKey
                ))
    }

    /// Whether the launch takes the own write's weight `spec` asks of it (`own`): the output's alone, under a readout
    /// before the update.
    pub const fn own_taken(&self) -> bool {
        !self.own
            || (matches!(self.req.kind, RecurrenceKernelKind::ChunkOutput)
                && matches!(self.readout, ChunkReadout::Before))
    }

    /// Whether the launch takes the table of memories `spec` asks of it (`slots`): the states' walk (its given
    /// memories in its entering state's place) and its gradient's alone, over a packed row's chunk table; every
    /// other chunked launch reads each chunk's entering state from the walk's tape. Held slots belong to a table
    /// of given memories.
    pub const fn slots_taken(&self) -> bool {
        if self.slots.turns > self.req.key_dim / 2 {
            return false;
        }
        if self.slots.independent {
            return matches!(self.req.kind, RecurrenceKernelKind::ChunkState)
                && self.req.has_state_in && self.slots.forked() && self.slots.held == self.requested_chunks
                && self.requested_chunks > 0;
        }
        match (self.slots.forked(), self.slots.held) {
            (false, 0) => self.slots.entries == 0 && self.slots.turns == 0,
            (false, _) => false,
            (true, _) => {
                self.requested_chunks > 0
                    && match self.req.kind {
                        RecurrenceKernelKind::ChunkState => self.req.has_state_in,
                        RecurrenceKernelKind::ChunkBwdDqDh => true,
                        _ => false,
                    }
            }
        }
    }

    /// Whether the value heads group evenly over the key heads, each key head read by `num_heads / key_heads`
    /// of them (`emit_heads`' `%r_hk`): every chunked launch's heads, forward and backward.
    pub const fn grouped(&self) -> bool {
        let key_heads = self.key_heads();
        key_heads > 0 && self.req.num_heads.is_multiple_of(key_heads)
    }

    /// A row's chunks: its table's (`requested_chunks`), else `ceil(T / C)`.
    pub const fn chunks(&self) -> u32 {
        if self.requested_chunks == 0 { self.req.seq_len.div_ceil(CHUNK) } else { self.requested_chunks }
    }

    /// Only the chunk table fixes the trip count at emission. A dense launch reads it from `p_seq`.
    pub(super) fn stages(&self, fitting: u32) -> u32 {
        if self.requested_chunks == 0 { fitting } else { fitting.min(self.requested_chunks) }
    }

    pub(super) fn refills(&self, stages: u32) -> bool {
        self.requested_chunks == 0 || self.requested_chunks > stages
    }

    /// Whether every chunked launch of the spec takes its rows' chunks: a table holds at least a row's chunks of
    /// its tokens in turn (a packed row's documents only add chunks), its chunks those of `C` tokens.
    pub const fn chunks_cover(&self) -> bool {
        self.requested_chunks == 0
            || (self.requested_chunks >= self.req.seq_len.div_ceil(CHUNK)
                && matches!(self.req.requested_chunk_size, 0 | CHUNK))
    }
}

pub(super) fn decay_tag(decay: DecayKind) -> &'static str {
    match decay {
        DecayKind::None => "nod",
        DecayKind::PerHead => "phd",
        DecayKind::PerKeyDim => "pkd",
    }
}

/// A packed row's chunk table where `spec` reads one (`push_chunk_table`), an operand of its own role.
fn push_table_role(
    spec: ChunkRecurrenceBwdSpec,
    params: &mut Vec<PtxParam>,
    arg_specs: &mut Vec<FormalBufferSpec>,
    param_roles: &mut Vec<FormalParamRole>,
    scalar_rules: &mut Vec<ScalarParamRule>,
) {
    let before = arg_specs.len();
    push_chunk_table(spec, params, arg_specs);
    for arg in before..arg_specs.len() {
        param_roles.push(FormalParamRole::DeviceArg(arg as u8));
        scalar_rules.push(ScalarParamRule::Any);
    }
}

pub(super) use crate::codegen::cute::schedule::builder::emit_load_global_ptr;
pub(super) use crate::codegen::tma::tile_swizzle;

/// Physical atom width in bytes for a Hopper swizzled SMEM tile.
pub(super) const fn tile_atom_bytes(row_bytes: u32) -> u32 {
    let bytes = tile_swizzle(row_bytes).bytes();
    if bytes == 0 { 16 } else { bytes }
}

/// Whether a chunked recurrence launch uses native 4D TMA (`cp.async.bulk.tensor.4d`) on dense
/// Hopper/Blackwell sequences (`requested_chunks == 0`) with 16-bit operands (`ChunkBwdWyKey`
/// keeps `wy_copies_ahead` / 128B alignment, and TF32 stays non-TMA).
pub(super) const fn uses_chunk_tma(family: ProductPath, spec: ChunkRecurrenceBwdSpec) -> bool {
    matches!(
        family,
        ProductPath::Wgmma | ProductPath::MmaSync(true)
    ) && !matches!(spec.req.kind, RecurrenceKernelKind::ChunkBwdWyKey)
        && spec.requested_chunks == 0
        && !matches!(spec.req.dtype, MmaDType::Tf32)
}

/// Whether `spec`'s chunked SMEM tiles use TMA/WGMMA swizzled core-matrix atoms (`B128`/`B64`/`B32`):
/// always true for 16-bit Hopper (`wgmma`), and true for Blackwell when 4D TMA stages the tiles.
pub(super) const fn chunk_uses_core_matrix(
    family: ProductPath,
    spec: ChunkRecurrenceBwdSpec,
) -> bool {
    let eb = chunk_elem_bytes(spec.req.dtype);
    (family.warpgroup() && eb == 2)
        || uses_chunk_tma(family, spec)
}

/// Whether `spec`'s chunked contractions issue Hopper asynchronous-proxy `wgmma` instructions
/// (16-bit BF16/F16 on `HopperWgmmaTma`, excluding TF32/F32 synchronous `mma.sync` / scalar FMA).
pub(super) const fn chunk_uses_async_mma(
    family: ProductPath,
    spec: ChunkRecurrenceBwdSpec,
) -> bool {
    family.warpgroup()
        && chunk_elem_bytes(spec.req.dtype) == 2
        && spec.uses_tensor_cores()
}

/// A 64-byte-aligned 128-byte tensor-map `.param` declaration for 4D TMA operands.
pub(super) fn tmap_param(name: &str) -> PtxParam {
    PtxParam { name: name.into(), kind: PtxParamKind::TensorMap }
}

/// Registers a rank-4 `[B, T, H, D]` TMA expectation for `param_index` with `rows` tokens and
/// swizzle-matched `box_inner` elements of `data_type` (`elem_bytes` per element).
pub(super) fn push_head_tma(
    tma_expectations: &mut Vec<FormalTmaExpectation>,
    param_index: u8,
    rows: u32,
    smem_cols: u32,
    data_type: TmaDataType,
    elem_bytes: u32,
) -> Result<(), RecurrencePlanError> {
    let row_bytes = smem_cols * elem_bytes;
    let swz = tile_swizzle(row_bytes);
    let atom_bytes = tile_atom_bytes(row_bytes);
    let box_inner = atom_bytes / elem_bytes;
    let base = derive_expected_tma_spec_with_dtype(param_index, 3, rows, box_inner, data_type, swz)
        .map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
    let [inner, r, ..] = base.box_dim;
    tma_expectations.push(FormalTmaExpectation { rank: 4, box_dim: [inner, 1, r, 1, 1], ..base });
    Ok(())
}

/// Initializes `count` single-arrival CTA `mbarrier`s starting at `bars_reg` (8 bytes each).
pub(super) fn emit_mbar_init(body: &mut Vec<Line>, bars_reg: &str, count: u32) {
    use crate::codegen::inst::{EmitPtx, PtxInst, PtxStmt, immediate};
    body.emit(PtxStmt::guarded("%p_t0", true, PtxInst::Bra { target: "L_MBAR_INIT_DONE".into() }));
    for index in 0..count {
        body.emit(PtxStmt::instruction(PtxInst::MbarInit {
            addr: (bars_reg, index * 8).into(), arrivals: immediate(1),
        }));
    }
    body.emit_all([
        PtxStmt::instruction(PtxInst::ProxyFence { cluster: false }),
        PtxStmt::Label("L_MBAR_INIT_DONE".into()),
        PtxStmt::instruction(PtxInst::BarSync { id: 0, threads: None, aligned: true }),
    ]);
}

pub(super) fn emit_mbar_expect_tx(body: &mut Vec<Line>, bar_reg: &str, tx_bytes: u32) {
    use crate::codegen::inst::{EmitPtx, PtxInst, PtxStmt, Scope, immediate};
    body.emit(PtxStmt::instruction(PtxInst::MbarArrive {
        scope: Scope::Cta, relaxed: false, addr: bar_reg.into(), expect_tx: Some(immediate(tx_bytes.into())),
    }));
}

pub(super) fn emit_mbar_wait(body: &mut Vec<Line>, bar: &str, parity: crate::codegen::inst::Operand, label: &str) {
    crate::codegen::cute::schedule::builder::emit_mbar_wait(body, label, "%p_wait", bar, parity, false);
}

/// Emits the shared chunk-kernel thread/grid/batch/chunk prologue (`griddepcontrol.wait`,
/// `emit_batch_rows`, `p_seq`, `emit_chunk_count`, `%r_tid/%r_lane/%r_warp/%p_t0/%p_w0`, CTA coords).
pub(super) fn emit_chunk_tid_prologue(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    c: u32,
) {
    emit_batch_rows(body, spec.req.num_heads);
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_T".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_seq".into()), offset: 0 } }));
    emit_chunk_count(body, spec, c);
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]));
}

/// Emits `smem_sym -> %r_smem_base` and `add.u32 {reg}, %r_smem_base, {off}` for each region.
pub(super) fn emit_chunk_smem_setup(
    body: &mut Vec<Line>,
    smem_sym: &str,
    addrs: &[(&str, u32)],
) {
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol(smem_sym.into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    for &(reg, off) in addrs {
        body.emit(Line::scalar(Alu::AddU32, reg, [vreg_op("%r_smem_base"), imm(off as u64)]));
    }
}

/// Shared chunk-kernel register declarations (`CHUNK_BASE_*` + extras + `COPY`/`STAGE`/`SPAN`/
/// `READOUT` + MMA operand banks + TMA loop regs + Hopper disjoint slice accumulator banks).
pub(super) fn chunk_base_registers(
    extra_preds: &[&str],
    extra_u32s: &[&str],
    extra_u64s: &[&str],
    extra_f32s: &[&str],
    (family, dtype): (ProductPath, MmaDType),
    slice_widths: impl IntoIterator<Item = u32>,
) -> Vec<PtxRegDecl> {
    const BASE_PREDS: &[&str] = &[
        "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_wait", "%p_rowok", "%p_tma",
    ];
    const BASE_U32S: &[&str] = &[
        "%r_B", "%r_b", "%r_h", "%r_hk", "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp",
        "%r_bh", "%r_valid", "%r_last", "%r_smem_base", "%r_g_addr", "%r_bars", "%r_tma_row0",
        "%r_tma_col", "%r_tmp", "%r_grp", "%r_clane", "%r_c2", "%r_row0", "%r_row1", "%r_lm_arow",
        "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_i", "%r_lr",
        "%r_lc", "%r_lcb", "%r_dr", "%r_dc", "%r_idx", "%r_soff", "%r_saddr", "%r_cvt",
        "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db", "%r_ar",
        "%r_ac", "%r_br", "%r_ld",
    ];
    const BASE_U64S: &[&str] = &["%rd_smem", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_tmap"];
    const BASE_F32S: &[&str] = &["%f_tmp", "%f_old", "%f_gi", "%f_dg"];
    let merge = |base: &[&str], extra: &[&str]| -> Vec<String> {
        let mut out: Vec<String> = base.iter().map(|s| (*s).to_string()).collect();
        for &e in extra {
            if !base.contains(&e) {
                out.push(e.to_string());
            }
        }
        out
    };
    let mut f32_names = merge(BASE_F32S, extra_f32s);
    f32_names.extend((0..CHUNK / 2).map(|i| format!("%f_c{i}")));
    let mut decls = vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: merge(BASE_PREDS, extra_preds) },
        PtxRegDecl::named(PtxType::Pred, &COPY_PRED),
        PtxRegDecl::named(PtxType::U32, &COPY_U32),
        PtxRegDecl::named(PtxType::U32, &STAGE_U32),
        PtxRegDecl::named(PtxType::Pred, &STAGE_PRED),
        PtxRegDecl::named(PtxType::B32, &STAGE_B32),
        PtxRegDecl::named(PtxType::F32, &STAGE_F32),
        PtxRegDecl::named(PtxType::Pred, &SPAN_PRED),
        PtxRegDecl::named(PtxType::Pred, &READOUT_PRED),
        PtxRegDecl::named(PtxType::U32, &SPAN_U32),
        PtxRegDecl::named(PtxType::U32, &READOUT_U32),
        PtxRegDecl::named(PtxType::U64, &SPAN_U64),
        PtxRegDecl::named(PtxType::F32, &SPAN_F32),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_a4", "%r_a5", "%r_a6", "%r_a7",
                "%r_b0", "%r_b1", "%r_b2", "%r_b3", "%r_b4", "%r_b5", "%r_b6", "%r_b7",
                "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::U32, names: merge(BASE_U32S, extra_u32s) },
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::Named { ty: PtxType::U64, names: merge(BASE_U64S, extra_u64s) },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];
    decls.extend(tma_atom_loop_registers());
    decls.extend(slice_acc_bank_decls(family, dtype, slice_widths));
    decls
}

type TmaTransfer<'a> = (&'a str, &'a str, MmaDType, u32, Option<&'a str>, &'a str);

/// Issues a single-lane elected 4D TMA phase onto `bar_reg` (`expect_tx` + all `entries`).
pub(super) fn emit_tma_4d_phase(
    body: &mut Vec<Line>,
    bar_reg: &str,
    entries: &[TmaTransfer<'_>],
    done_label: &str,
) {
    let tx_bytes: u32 = entries
        .iter()
        .map(|&(_, _, dt, cols, _, _)| CHUNK * cols * if dt == MmaDType::Tf32 { 4 } else { 2 })
        .sum();
    emit_elected_tma_issue(body, "%p_tma", done_label, false, |body| {
        emit_mbar_expect_tx(body, bar_reg, tx_bytes);
        for &(param, dst, dt, cols, col_base, head) in entries {
            emit_tma_4d_load(body, dt, cols, dst, param, col_base, head, "%r_tma_row0", "%r_b", bar_reg);
        }
    });
}

/// Stages a `[CHUNK]` per-head F32 scalar vector (`p_g` or `p_beta`) from `src_reg` (`row_reg`
/// base, stride `hv * 4`) into `dst_addr`, supporting `step_exponents` (`* log2(e)` + zero tail),
/// clamped `Tail::Last`, or zero-padded tail.
pub(super) fn emit_stage_chunk_head_vec(
    body: &mut Vec<Line>,
    (src_reg, row_reg, dst_addr): (&str, Option<&str>, &str),
    (hv, clamp_last, scale_log2_e): (u32, bool, bool),
    done_label: &str,
) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(CHUNK as u64)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: done_label.to_string() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(dst_addr), vreg_op("%r_soff")]));
    let idx_reg = if clamp_last {
        body.emit(Line::scalar(Alu::MinU32, "%r_lr", [vreg_op("%r_tid"), vreg_op("%r_last")]));
        "%r_lr"
    } else {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
        "%r_tid"
    };
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(idx_reg)]));
    if let Some(rr) = row_reg {
        body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op(&rr), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(u64::from(hv) * 4)]));
    } else {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_tmp"), imm(u64::from(hv) * 4)]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(src_reg), vreg_op("%rd_off")]));
    if clamp_last {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    if scale_log2_e {
        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
    }
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::Label(done_label.to_string()));
}

/// Issues a single-lane 4D TMA load (`[B, T, H, D]`) of `[CHUNK, smem_cols]` into `smem_dst`
/// completing `bar_reg`. Callers must already be inside a single-lane elected block.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_4d_load(
    body: &mut Vec<Line>,
    dtype: MmaDType,
    smem_cols: u32,
    smem_dst: &str,
    tmap_param_name: &str,
    col_base: Option<&str>,
    head_reg: &str,
    row_reg: &str,
    batch_reg: &str,
    bar_reg: &str,
) {
    let elem_bytes = if dtype == MmaDType::Tf32 { 4 } else { 2 };
    let swz = tile_swizzle(smem_cols * elem_bytes);
    body.emit(Line::scalar(Alu::MovU64, "%rd_tmap", [ins::Operand::Symbol(tmap_param_name.into())]));
    body.emit(Line::scalar(Alu::CvtaParamU64, "%rd_tmap", [vreg_op("%rd_tmap")]));
    emit_tma_tile_atoms_rolled(
        body,
        (dtype, swz),
        (smem_cols, CHUNK, CHUNK, CHUNK),
        (smem_dst, "%rd_tmap"),
        col_base.map(|base| (base, "%r_tma_col")),
        TileRows::Tokens { head: head_reg, row: row_reg, batch: batch_reg },
        TmaCopy::Load(bar_reg),
    );
}

/// Replicates row `%r_valid - 1` of a TMA-loaded F32 `G[CHUNK, dk]` tile into rows `%r_valid..CHUNK`
/// on partial tail chunks (`T % 64 != 0`), preserving `Tail::Last` semantics with zero cost on full chunks.
pub(super) fn emit_g_tma_tail_fixup(
    body: &mut Vec<Line>,
    dk: u32,
    threads: u32,
    async_mma: bool,
    tag: &str,
) {
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_valid"), imm(CHUNK as u64)]));
    body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_GTAIL_{tag}") }));
    body.emit(Line::scalar(Alu::SubU32, "%r_last", [vreg_op("%r_valid"), imm(1)]));
    emit_each_quad(body, CHUNK, dk, threads, &format!("GT_{tag}"), |body| {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_GT_SKIP_{tag}") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(2)]));
        emit_tile_addr(body, true, "%r_g_addr", "%r_last", "%r_lcb", CHUNK, dk * 4);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sg0".into(), "%f_sg1".into(), "%f_sg2".into(), "%f_sg3".into()], addr: ins::Addr::from("%r_saddr") }));
        emit_tile_addr(body, true, "%r_g_addr", "%r_lr", "%r_lcb", CHUNK, dk * 4);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sg0"), vreg_op("%f_sg1"), vreg_op("%f_sg2"), vreg_op("%f_sg3")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::Label(format!("L_GT_SKIP_{tag}")));
    });
    if async_mma {
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::Label(format!("L_GTAIL_{tag}")));
}

/// Eight rows of an ldmatrix each read a 16-byte sector. Delegates to the shared
/// [`crate::codegen::tma::row_bank_bits`] derivation.
pub(super) fn bank_bits(row_bytes: u32) -> (u32, u32) {
    crate::codegen::tma::row_bank_bits(row_bytes)
}

fn emit_bank_address(body: &mut Vec<Line>, dst: &str, row: &str, row_bytes: u32) {
    emit_row_swizzle(body, dst, row, "%r_cm_o", row_bytes);
}

/// The same address for staging, elementwise updates and matrix reads. Matrix tiles start on KiB
/// boundaries; Hopper TMA/WGMMA tiles lower directly through `codegen::cute::tile_layout` +
/// `emit_composed_addr`, and non-Hopper tiles through `codegen::cute::emit_row_swizzle`.
pub(super) fn emit_tile_addr(
    body: &mut Vec<Line>,
    core_matrix: bool,
    base: &str,
    row: &str,
    col_bytes: &str,
    phys_rows: u32,
    row_bytes: u32,
) {
    if core_matrix {
        let layout = tile_layout(
            row_bytes,
            tile_swizzle(row_bytes),
            tile_atom_bytes(row_bytes),
            phys_rows,
            true,
        );
        emit_composed_addr(
            body,
            &layout,
            ("%r_saddr", base),
            (row, col_bytes, "%r_cm_cg", "%r_cm_cl"),
        );
    } else {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(row), imm(row_bytes as u64), vreg_op(col_bytes)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(base), vreg_op("%r_saddr")]));
        emit_bank_address(body, "%r_saddr", row, row_bytes);
    }
}

/// Unpacks 16-bit BF16 or F16 in `%h0` (`PtxType::B16`) into FP32 `dst_f32` across `sm_80`..`sm_120a`.
pub(super) fn emit_unpack_16_to_f32(body: &mut Vec<Line>, dst_f32: &str, dtype: MmaDType) {
    match dtype {
        MmaDType::F16 => {
            body.emit(Line::scalar(Alu::CvtF32F16, dst_f32, [vreg_op("%h0")]));
        }
        _ => {
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_cvt"), imm(16)]));
            body.emit(Line::scalar(Alu::MovB32, dst_f32, [vreg_op("%r_cvt")]));
        }
    }
}

/// Packs FP32 `src_f32` into 16-bit BF16 or F16 in `%h0` (`PtxType::B16`) across `sm_80`..`sm_120a`.
pub(super) fn emit_pack_f32_to_16(body: &mut Vec<Line>, src_f32: &str, dtype: MmaDType) {
    match dtype {
        MmaDType::F16 => {
            body.emit(Line::scalar(Alu::CvtF16F32, "%h0", [vreg_op(src_f32)]));
        }
        _ => {
            body.emit(Line::scalar(Alu::CvtBf16x2F32, "%r_pk0", [vreg_op(src_f32), vreg_op(src_f32)]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%r_pk0".into() }));
        }
    }
}

/// Whether a chunked recurrence launch executes contractions on tensor cores (`false` for
/// accurate FP32, which lowers to IEEE 754 `fma.rn.f32` on CUDA cores instead of TF32 MMA).
pub const fn chunk_uses_tensor_cores(dtype: MmaDType, accurate: bool) -> bool {
    !(accurate && matches!(dtype, MmaDType::Tf32))
}

/// Scratch registers for IEEE FP32 CUDA-core contractions (`emit_chunk_product`).
pub(super) const ACCURATE_F32: [&str; 4] = ["%f_ac0", "%f_ac1", "%f_ac2", "%f_ac3"];

/// Register declarations for IEEE FP32 contractions vs TF32 NaN-preserving rounding.
pub(super) fn accurate_reg_decls(req: RecurrencePlanRequest, eb: u32) -> Vec<PtxRegDecl> {
    if !chunk_uses_tensor_cores(req.dtype, req.accurate) {
        vec![PtxRegDecl::named(PtxType::F32, &ACCURATE_F32)]
    } else if eb == 4 {
        vec![PtxRegDecl::named(PtxType::Pred, &["%p_tf_nan"])]
    } else {
        Vec::new()
    }
}

pub(super) fn emit_exp2_f32(body: &mut Vec<Line>, dst: &str, src: &str, accurate: bool) {
    body.emit(Line::scalar(Alu::ex2(accurate), dst, [vreg_op(src)]));
}

/// A thread's two fragment rows' scales of their keys' writes into the chunk's leaving state, `%f_rs0` and
/// `%f_rs1`: the head's decay from the row's token to the chunk's end, and zero before the chunk's last document.
/// Each is its row's, so it scales a product's rows (`emit_scale_rows`) in place of the keys.
pub(super) fn emit_write_scales(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec) {
    let decays = spec.req.decay != DecayKind::None;
    if decays && !spec.step_exponents {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gend".into()], addr: ins::Addr { base: vreg_op("%r_g_addr"), offset: ((CHUNK - 1) * 4) as i64 } }));
    }
    for (i, row) in ["%r_row0", "%r_row1"].into_iter().enumerate() {
        let scale = format!("%f_rs{i}");
        if decays {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(&row), imm(4), vreg_op("%r_g_addr")]));
            if spec.step_exponents {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![scale.to_string().into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (STEP_SUFFIX_OFF) as i64 } }));
            } else {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::SubF32, &scale, [vreg_op("%f_gend"), vreg_op("%f_gi")]));
            }
            emit_exp2_f32(body, &scale, &scale, spec.req.accurate);
        } else {
            body.emit(Line::scalar(Alu::MovF32, &scale, [ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
        }
        if documents_within(spec) {
            emit_last_document(body, "%p_doc", row);
            body.emit(Line::scalar(Alu::SelpF32, &scale, [vreg_op(&scale), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
        }
    }
}

/// The rows of a 64-row product's first `n` columns in `%f_c` scaled by `emit_write_scales`, ready for a product to
/// accumulate onto (a warpgroup's after a fence: its accumulators changed outside it).
pub(super) fn emit_scale_rows(body: &mut Vec<Line>, family: ProductPath, dtype: MmaDType, n: u32) {
    let acc = slice_acc_prefix(family, dtype, n);
    for g in 0..n / 8 {
        for (r, scale) in ["%f_rs0", "%f_rs1"].into_iter().enumerate() {
            let f = g * 4 + 2 * r as u32;
            for value in [f, f + 1] {
                body.emit(Line::scalar(Alu::MulF32, &format!("{acc}{value}"), [vreg_op(&format!("{acc}{value}")), vreg_op(&scale)]));
            }
        }
    }
    if family == ProductPath::Wgmma {
        emit_wgmma_fence(body);
    }
}

/// Decay one four-column fragment of the query or key in place.
/// Only the first document reads the entering state. Only the last
/// contributes writes to the state that leaves the chunk.
pub(super) fn decay_columns(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, matrix: bool, query: bool,
) {
    let req = spec.req;
    let dk = req.key_dim;
    let documents = documents_within(spec);
    if documents {
        if query {
            emit_first_document(body, "%p_doc", "%r_lr");
        } else {
            emit_last_document(body, "%p_doc", "%r_lr");
        }
    }
    let gates = &STAGE_F32[4..8];
    let ends = &STAGE_F32[8..12];
    let readout = if query { spec.readout } else { ChunkReadout::After };
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            if spec.step_exponents {
                if query {
                    emit_head_query_exponent(body, spec, "%r_lr", "%f_gi", "%r_saddr");
                } else {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_g_addr")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (STEP_SUFFIX_OFF) as i64 } }));
                    if documents {
                        body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_gi".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                    }
                }
            } else {
                emit_query_exponent(body, readout, "%r_lr", None, &["%f_gi"], "%r_saddr");
                if !query {
                    body.emit(Line::scalar(Alu::SubF32, "%f_gi", [vreg_op("%f_gend"), vreg_op("%f_gi")]));
                    if documents {
                        body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_gi".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                    }
                }
            }
            emit_exp2_f32(body, "%f_dg", "%f_gi", req.accurate);
        }
        DecayKind::PerKeyDim => {
            let tma_g = matrix && spec.requested_chunks == 0;
            emit_query_exponent(body, readout, "%r_lr", Some(("%r_lc", dk, tma_g)), gates, "%r_saddr");
            if !query {
                emit_query_exponent(body, ChunkReadout::After, &(CHUNK - 1).to_string(),
                                    Some(("%r_lc", dk, tma_g)), ends, "%r_saddr");
            }
            for (gate, end) in gates.iter().zip(ends) {
                if !query {
                    body.emit(Line::scalar(Alu::SubF32, &gate, [vreg_op(&end), vreg_op(&gate)]));
                }
                if documents {
                    body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: gate.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                }
                emit_exp2_f32(body, gate, gate, req.accurate);
            }
        }
    }
    let base = if query { "%r_q_addr" } else { "%r_k_addr" };
    let eb = chunk_elem_bytes(req.dtype);
    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(eb.trailing_zeros() as u64)]));
    emit_tile_addr(body, matrix, base, "%r_lr", "%r_lcb", CHUNK, align_up(dk, 64) * eb);
    let quad = [STAGE_F32[0], STAGE_F32[1], STAGE_F32[2], STAGE_F32[3]];
    gram::load_quad(body, quad, req.dtype);
    for (value, gate) in quad.iter().zip(gates) {
        if req.decay != DecayKind::None {
            let factor = if req.decay == DecayKind::PerHead { "%f_dg" } else { *gate };
            body.emit(Line::scalar(Alu::MulF32, &value, [vreg_op(&value), vreg_op(&factor)]));
        }
        if documents {
            body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: value.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        }
    }
    if req.dtype == MmaDType::Tf32 {
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &quad)));
    } else {
        emit_pack_quad(body, quad, req.dtype);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
    }
}

/// Packs four FP32 registers `src`, four consecutive columns, into two words of BF16 or F16 pairs, `%r_pk0` (`src[0]`
/// its low half) and `%r_pk1`: one 8-byte store of a 16-bit tile.
pub(super) fn emit_pack_quad(body: &mut Vec<Line>, src: [&str; 4], dtype: MmaDType) {
    let pack = gram::pack_instruction(dtype);
    body.emit(Line::scalar(pack, "%r_pk0", [vreg_op(src[1]), vreg_op(src[0])]));
    body.emit(Line::scalar(pack, "%r_pk1", [vreg_op(src[3]), vreg_op(src[2])]));
}

/// Loads only the single terminal exponent row `p_g[row_last, 0..dk]` (`dk * 4 <= 1024 B`) into
/// `%r_load_dst` using coalesced 16-byte accesses across `dk / 4` threads (`<= 64 <= THREADS`).
pub(super) fn emit_terminal_g_row(
    body: &mut Vec<Line>,
    dk: u32,
    hv: u32,
    async_copy: bool,
    suffix: &str,
) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm((dk / 4) as u64)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_GTERM_{suffix}") }));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_last_ld")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load_src"), imm(token_stride(hv, dk) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op("%rd_g")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_idx", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_idx")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_load_dst"), vreg_op("%r_idx")]));
    if async_copy {
        emit_cp_async(
            body,
            CopyAtom::CpAsync { bytes: 16, cache_global: true },
            "%r_saddr",
            "%rd_load_src",
            None,
        );
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_sg0".into(), "%f_sg1".into(), "%f_sg2".into(), "%f_sg3".into()], addr: ins::Addr::from("%rd_load_src") }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sg0"), vreg_op("%f_sg1"), vreg_op("%f_sg2"), vreg_op("%f_sg3")], addr: ins::Addr::from("%r_saddr") }));
    }
    body.emit(Line::Label(format!("L_GTERM_{suffix}")));
}

/// Strictly intra-row XOR-32B bank-conflict-free swizzle for row-major FP32 tiles `[R, cols]`
/// (`cols % 8 == 0`, 128-byte aligned `base`): `groups = 1 << (cols/8).trailing_zeros().min(2)`
/// gives full 4-way 32-byte XOR so `mma.sync` `st.shared.v2.f32` (8 rows × 8 F32 = 32 B/row) and
/// `ld.shared.v4.f32` gradient reads are both 100% bank-conflict-free with exact intra-row bijection.
pub(super) fn emit_f32_swizzle_off(
    body: &mut Vec<Line>,
    dst: &str,
    base: &str,
    row: &str,
    col: &str,
    cols: u32,
) {
    let groups = 1u32 << (cols / 8).trailing_zeros().min(2);
    body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op(row), imm(cols as u64), vreg_op(col)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_idx", [vreg_op("%r_idx"), imm(2)]));
    if groups > 1 {
        let mask = groups - 1;
        body.emit(Line::scalar(Alu::AndB32, "%r_cm_o", [vreg_op(row), imm(mask as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_cm_o", [vreg_op("%r_cm_o"), imm(5)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_idx", [vreg_op("%r_idx"), vreg_op("%r_cm_o")]));
    }
    body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(base), vreg_op("%r_idx")]));
}

/// Shared bank-conflict-free 2-threads-per-row 16-byte `v4.b32` in-place tile scaling for 64-row
/// 16-bit SMEM tiles (`width % 16 == 0`, 128 threads): consecutive lanes own consecutive rows
/// (`lr = tid & 63`, `lc = (tid >> 6) * (width / 2)`), eliminating bank conflicts across lanes.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_row_scale_v4_16b(
    body: &mut Vec<Line>,
    core_matrix: bool,
    dtype: MmaDType,
    tile_addr: &str,
    width: u32,
    pitch: u32,
    f_lo: &str,
    f_hi: &str,
    scale_reg: &str,
) {
    if dtype == MmaDType::Tf32 {
        let vecs_per_thr = (width / 2) / 4;
        for v in 0..vecs_per_thr {
            if v == 0 {
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(2)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_lc"), imm((v * 4) as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_tmp"), imm(2)]));
            }
            emit_tile_addr(body, core_matrix, tile_addr, "%r_lr", "%r_lcb", CHUNK, pitch);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sg0".into(), "%f_sg1".into(), "%f_sg2".into(), "%f_sg3".into()], addr: ins::Addr::from("%r_saddr") }));
            for i in 0..4u32 {
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_sg{i}"), [vreg_op(&format!("%f_sg{i}")), vreg_op(scale_reg)]));
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sg0"), vreg_op("%f_sg1"), vreg_op("%f_sg2"), vreg_op("%f_sg3")], addr: ins::Addr::from("%r_saddr") }));
        }
        return;
    }
    let pack = gram::pack_instruction(dtype);
    let vecs_per_thr = (width / 2) / 8;
    for v in 0..vecs_per_thr {
        if v == 0 {
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(1)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_lc"), imm((v * 8) as u64)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_tmp"), imm(1)]));
        }
        emit_tile_addr(body, core_matrix, tile_addr, "%r_lr", "%r_lcb", CHUNK, pitch);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
        for p in 0..4u32 {
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{p}").into() }));
            emit_unpack_16_to_f32(body, f_lo, dtype);
            body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
            emit_unpack_16_to_f32(body, f_hi, dtype);
            body.emit(Line::scalar(Alu::MulF32, f_lo, [vreg_op(f_lo), vreg_op(scale_reg)]));
            body.emit(Line::scalar(Alu::MulF32, f_hi, [vreg_op(f_hi), vreg_op(scale_reg)]));
            body.emit(Line::scalar(pack, &format!("%r_pk{p}"), [vreg_op(f_hi), vreg_op(f_lo)]));
        }
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
    }
}

/// Scales the staged query tile (`%r_q_addr`) in place by each row's per-head decay and
/// first-document mask (`128` threads, 64 rows × 2 halves per row).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_scale_query_tile(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    core_matrix: bool,
    width: u32,
    pitch: u32,
    f_lo: &str,
    f_hi: &str,
) {
    let documents = documents_within(spec);
    body.emit(Line::scalar(Alu::AndB32, "%r_lr", [vreg_op("%r_tid"), imm(63)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_lc", [vreg_op("%r_tid"), imm(6)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_lc", [vreg_op("%r_lc"), imm((width / 2) as u64)]));
    if matches!(spec.req.decay, DecayKind::PerHead) {
        emit_head_query_exponent(body, spec, "%r_lr", "%f_gi", "%r_saddr");
        emit_exp2_f32(body, "%f_dg", "%f_gi", spec.req.accurate);
        if documents {
            emit_first_document(body, "%p_doc", "%r_lr");
            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
        }
    } else if documents {
        emit_first_document(body, "%p_doc", "%r_lr");
        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [ins::Operand::Imm(ins::Imm::F32(0x3F800000)), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_dg", [ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
    }
    emit_row_scale_v4_16b(body, core_matrix, spec.req.dtype, "%r_q_addr", width, pitch, f_lo, f_hi, "%f_dg");
}

pub(super) fn emit_non_bw_lane_setup(body: &mut Vec<Line>) {
    emit_mma_sync_coords(
        body,
        "%r_lane",
        "%r_warp",
        1,
        MmaSyncCoordRegs {
            warp_mn: None,
            grp: "%r_grp",
            clane: "%r_clane",
            c2: "%r_c2",
            row0: "%r_row0",
            row1: "%r_row1",
            ldmatrix: Some([
                "%r_lm_arow",
                "%r_lm_acol",
                "%r_lm_brow",
                "%r_lm_bcol",
                "%r_lm_atrow",
                "%r_lm_atcol",
            ]),
        },
    );
}

/// The four warps of the chunk's tensor-core tile.
pub(super) const THREADS: u32 = 128;

/// The inputs that replace a live tile. Their loads can overlap in
/// registers before they take ownership of the previous matrix's bytes.
#[derive(Clone, Copy)]
pub(super) enum Staged {
    Narrow,
    F32,
    Wide(MmaDType),
    Widened(ReductionIoDType),
    Exponents,
}

impl Staged {
    pub(super) const fn tokens(dtype: MmaDType) -> Self {
        if matches!(dtype, MmaDType::Tf32) { Self::F32 } else { Self::Narrow }
    }

    pub(super) const fn spec_tokens(spec: ChunkRecurrenceBwdSpec) -> Self {
        if spec.mixed_whole() {
            Self::Widened(spec.io_dtype)
        } else {
            Self::tokens(spec.req.dtype)
        }
    }

    pub(super) const fn state(dtype: MmaDType, token_tape: bool) -> Self {
        if matches!(dtype, MmaDType::Tf32) {
            Self::F32
        } else if token_tape {
            Self::Narrow
        } else {
            Self::Wide(dtype)
        }
    }
}

/// The 16-byte loads each thread of a tile's staging (`emit_stage_tile`) has in flight before it stores the first, so
/// it waits on global memory once a batch rather than once an element.
const STAGE_LOADS: usize = 4;

/// The registers a tile's staging loads into (`emit_stage_tile`), four words a load for `STAGE_LOADS` loads: fp32 for
/// a wide tile's states, 32-bit words of 16-bit pairs for a narrow tile's tokens; the index of a thread's load and
/// whether it reads the tile.
pub(super) const STAGE_F32: [&str; 4 * STAGE_LOADS] = [
    "%f_sg0", "%f_sg1", "%f_sg2", "%f_sg3", "%f_sg4", "%f_sg5", "%f_sg6", "%f_sg7", "%f_sg8", "%f_sg9", "%f_sg10",
    "%f_sg11", "%f_sg12", "%f_sg13", "%f_sg14", "%f_sg15",
];
pub(super) const STAGE_B32: [&str; 4 * STAGE_LOADS] = [
    "%r_sg0", "%r_sg1", "%r_sg2", "%r_sg3", "%r_sg4", "%r_sg5", "%r_sg6", "%r_sg7", "%r_sg8", "%r_sg9", "%r_sg10",
    "%r_sg11", "%r_sg12", "%r_sg13", "%r_sg14", "%r_sg15",
];
pub(super) const STAGE_U32: [&str; 1] = ["%r_sgv"];
pub(super) const STAGE_PRED: [&str; 1] = ["%p_sg"];

/// Stages a `[rows, cols]` tile of global memory at `gmem_base_reg`, rows `g_stride_elems` elements apart, into
/// shared memory at `smem_dst_reg` in core-matrix or row-major layout, rows of `smem_cols` 16-bit elements: the
/// elements `staged` names, zero past `cols` and in the rows from `valid` on (an immediate, or a register: a tail's
/// tokens). A load moves 16 bytes (eight narrow elements, four wide), each of the CTA's `threads` issuing
/// `STAGE_LOADS` of them before it stores the first; `cols`, `smem_cols` and `g_stride_elems` are whole loads and
/// the base is 16-byte aligned.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_stage_tile(
    body: &mut Vec<Line>,
    staged: Staged,
    gmem_base_reg: &str,
    smem_dst_reg: &str,
    (rows, valid): (u32, ins::Operand),
    (cols, smem_cols): (u32, u32),
    g_stride_elems: u64,
    core_matrix: bool,
    threads: u32,
    tag: &str,
) {
    let (per, elem_bytes, smem_eb, words, ty) = match staged {
        Staged::Narrow => (8, 2, 2u32, &STAGE_B32, PtxTy::B32),
        Staged::F32 => (4, 4, 4u32, &STAGE_F32, PtxTy::F32),
        Staged::Wide(_) => (4, 4, 2u32, &STAGE_F32, PtxTy::F32),
        Staged::Widened(_) => (8, 2, 4u32, &STAGE_B32, PtxTy::B32),
        Staged::Exponents => (4, 4, 4u32, &STAGE_F32, PtxTy::F32),
    };
    let (loads, smem_row_bytes) = (smem_cols / per, smem_cols * smem_eb);
    let total = rows * loads;
    let batch = STAGE_LOADS as u32;
    // `%r_sgv`, a thread's `u`-th load of the batch from `%r_i`; its row `%r_lr` and first column `%r_lc`.
    let place = |body: &mut Vec<Line>, u: u32| {
        body.emit(Line::scalar(Alu::AddU32, "%r_sgv", [vreg_op("%r_i"), imm((u * threads) as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_sgv"), imm(loads as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_sgv"), imm(loads as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_lc", [vreg_op("%r_lc"), imm(per as u64)]));
    };
    let held = |u: u32| -> [&str; 4] { std::array::from_fn(|w| words[u as usize * 4 + w]) };
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label(format!("L_ST_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(total as u64)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_STE_{tag}") }));
    // The batch's loads, each zero where it reads none of the tile.
    for u in 0..batch {
        place(body, u);
        for word in held(u) {
            body.emit(if ty == PtxTy::F32 {
                Line::scalar(Alu::MovF32, word, [ins::Operand::Imm(ins::Imm::F32(0))])
            } else {
                Line::scalar(Alu::MovB32, word, [imm(0)])
            });
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg", [vreg_op("%r_sgv"), imm(total as u64)]));
        if matches!(staged, Staged::Exponents) {
            body.emit(Line::scalar(Alu::MinU32, "%r_lr", [vreg_op("%r_lr"), valid.clone()]));
        } else {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), valid.clone()]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sg", [vreg_op("%p_sg"), vreg_op("%p_in")]));
        }
        if cols < smem_cols {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lc"), imm(cols as u64)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sg", [vreg_op("%p_sg"), vreg_op("%p_in")]));
        }
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_lr")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(g_stride_elems * elem_bytes)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(gmem_base_reg), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_lc"), imm(elem_bytes)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_sg", false, Typed::read(ins::Space::Global, ty, "%rd_ptr", &held(u))));
    }
    // Then their stores: a narrow load's 16 bytes as they are, a wide one's four floats as four 16-bit elements.
    for u in 0..batch {
        place(body, u);
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg", [vreg_op("%r_sgv"), imm(total as u64)]));
        if matches!(staged, Staged::Exponents) {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_sgv"), imm(16), vreg_op(smem_dst_reg)]));
            emit_bank_address(body, "%r_saddr", "%r_lr", smem_cols * 4);
        } else {
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(smem_eb.trailing_zeros() as u64)]));
            emit_tile_addr(body, core_matrix, smem_dst_reg, "%r_lr", "%r_lcb", rows, smem_row_bytes);
        }
        let [w0, w1, w2, w3] = held(u);
        match staged {
            Staged::Narrow | Staged::Exponents | Staged::F32 => {
                body.emit(Line::guarded("%p_sg", false, Typed::write(ins::Space::Shared, ty, "%r_saddr", &[w0, w1, w2, w3])));
            }
            Staged::Wide(dtype) => {
                emit_pack_quad(body, [w0, w1, w2, w3], dtype);
                body.emit(Line::guarded("%p_sg", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
            }
            Staged::Widened(io) => {
                debug_assert!(!core_matrix);
                let f1 = STAGE_F32[1].to_string();
                let f3 = STAGE_F32[3].to_string();
                for (half, (lo, hi)) in [(w0, w1), (w2, w3)].into_iter().enumerate() {
                    super::lanes::emit_widened(body, lo, STAGE_F32[0], Some(&f1), io);
                    super::lanes::emit_widened(body, hi, STAGE_F32[2], Some(&f3), io);
                    body.emit(Line::guarded("%p_sg", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(STAGE_F32[0]), vreg_op(STAGE_F32[1]), vreg_op(STAGE_F32[2]), vreg_op(STAGE_F32[3])], addr: ins::Addr::from("%r_saddr") }));
                    if half == 0 {
                        // `%r_lcb` is 32-byte aligned; flipping bit 4 moves to `+16B` under `emit_bank_address`.
                        body.emit(Line::scalar(Alu::XorB32, "%r_saddr", [vreg_op("%r_saddr"), imm(16)]));
                    }
                }
            }
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm((batch * threads) as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_ST_{tag}") }));
    body.emit(Line::Label(format!("L_STE_{tag}")));
}

/// Stages a chunk operand tile in a ring `load` step: widens 16-bit global tokens into F32 SMEM
/// via `emit_stage_tile(Staged::Widened)` when `spec.mixed_whole()`, else uses `emit_copy_rows`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_ring_load_tokens(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    core_matrix: bool,
    src: &str,
    stage_off: u32,
    cols: u32,
    smem_cols: u32,
    stride_elems: u64,
    threads: u32,
    tag: &str,
) {
    let io_eb = spec.io_dtype.element_bytes();
    let eb = chunk_elem_bytes(spec.req.dtype);
    let stride_bytes = stride_elems * u64::from(io_eb);
    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(stage_off as u64)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load"), imm(stride_bytes)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op(src)]));
    if spec.mixed_whole() {
        emit_stage_tile(
            body, Staged::Widened(spec.io_dtype), "%rd_load_src", "%r_load_dst",
            (CHUNK, vreg_op("%r_valid_ld")), (cols, smem_cols), stride_elems, false, threads, tag,
        );
    } else {
        emit_copy_rows(
            body, "%rd_load_src", "%r_load_dst", CHUNK, cols * eb, smem_cols * eb, stride_bytes,
            core_matrix, Tail::Zeros("%r_valid_ld"), threads, tag,
        );
    }
}

/// Shared per-head scalar row loader for `ChunkFwdH` (`p_g`/`p_beta`) and `ChunkBwdDqDh` (`p_g`),
/// supporting both cumulative base-2 clamping (`async_copy` via `cp.async` or synchronous load)
/// and per-step natural-log scaling (`step_scale = true`, zeroing tail rows).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_ring_scalar_row(
    body: &mut Vec<Line>,
    c: u32,
    src: &str,
    stage_off: u32,
    stride_bytes: u64,
    tag: &str,
    suffix: &str,
    step_scale: bool,
    async_copy: bool,
) {
    if stage_off == 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_load_dst", [vreg_op("%r_sbase")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm(stage_off as u64)]));
    }
    emit_ring_scalar_row_dst(body, c, src, stride_bytes, tag, suffix, step_scale, async_copy);
}

#[allow(clippy::too_many_arguments)]
fn emit_ring_scalar_row_dst(
    body: &mut Vec<Line>,
    c: u32,
    src: &str,
    stride_bytes: u64,
    tag: &str,
    suffix: &str,
    step_scale: bool,
    async_copy: bool,
) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(c as u64)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{tag}_{suffix}") }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_idx", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_load_dst"), vreg_op("%r_idx")]));
    if step_scale {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid_ld")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_tid")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load_src"), imm(stride_bytes)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op(src)]));
        body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_load_src") }));
        body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
    } else {
        body.emit(Line::scalar(Alu::MinU32, "%r_lr_src", [vreg_op("%r_tid"), vreg_op("%r_last_ld")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_lr_src")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load_src"), imm(stride_bytes)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op(src)]));
        if async_copy {
            emit_cp_async(
                body,
                CopyAtom::CpAsync { bytes: 4, cache_global: false },
                "%r_saddr",
                "%rd_load_src",
                None,
            );
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_load_src") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        }
    }
    body.emit(Line::Label(format!("L_{tag}_{suffix}")));
}

pub(super) const COPY_U32: [&str; 3] = ["%r_cp", "%r_src_sz", "%r_lr_src"];
pub(super) const COPY_PRED: [&str; 2] = ["%p_cp_done", "%p_cp_row"];

/// A tail's token vectors are zero past its valid rows. Its cumulative
/// exponents repeat the last row, so no decay runs past the tail.
#[derive(Clone, Copy)]
pub(super) enum Tail {
    None,
    Zeros(&'static str),
    Last(&'static str),
}

/// Copies `rows` rows of `row_bytes`, `stride_bytes` apart in global memory at `src`, into rows of
/// `smem_row_bytes` at `dst` in core-matrix or row-major layout (`core`; `emit_tile_addr`'s, the 16-byte bank
/// permutation of warp-level matrix operands for the latter) with 16-byte `cp.async` by the block's `threads`,
/// filling the columns past `row_bytes` with zeros and the rows past a tail's tokens as `tail` says.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_copy_rows(
    body: &mut Vec<Line>,
    src: &str,
    dst: &str,
    rows: u32,
    row_bytes: u32,
    smem_row_bytes: u32,
    stride_bytes: u64,
    core: bool,
    tail: Tail,
    threads: u32,
    tag: &str,
) {
    let vectors = smem_row_bytes / 16;
    let padded = row_bytes != smem_row_bytes;
    // A group of eight rows repeats both the TMA swizzle atom period and
    // the bank permutation. When a pass of the CTA spans whole groups,
    // the next pass advances by `d_row * atom` inside each atom (`core`) or `threads * 16` (`!core`).
    let repeats = threads.is_multiple_of(vectors * 8) && (rows * vectors).is_multiple_of(threads);
    let step_bytes = if core {
        (threads / vectors) * tile_atom_bytes(smem_row_bytes)
    } else {
        threads * 16
    };
    let passes = if repeats { rows * vectors / threads } else { 1 };
    let index = if repeats {
        "%r_tid"
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_cp", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_CP_{tag}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_cp_done", [vreg_op("%r_cp"), imm((rows * vectors) as u64)]));
        body.emit(Line::guarded("%p_cp_done", false, Typed::Bra { target: format!("L_CPE_{tag}") }));
        "%r_cp"
    };
    body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op(&index), imm(vectors as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_lcb", [vreg_op(&index), imm(vectors as u64)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lcb"), imm(4)]));
    if padded {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_cp_row", [vreg_op("%r_lcb"), imm(row_bytes as u64)]));
    }
    emit_tile_addr(body, core, dst, "%r_lr", "%r_lcb", rows, smem_row_bytes);
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_lcb")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(src), vreg_op("%rd_off")]));
    for pass in 0..passes {
        if pass != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm((threads / vectors) as u64)]));
        }
        let source = match tail {
            Tail::Last(last) => {
                body.emit(Line::scalar(Alu::MinU32, "%r_lr_src", [vreg_op("%r_lr"), vreg_op(&last)]));
                "%r_lr_src"
            }
            Tail::None | Tail::Zeros(_) => "%r_lr",
        };
        let src_size = if let Tail::Zeros(valid) = tail {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), vreg_op(&valid)]));
            if padded {
                body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_cp_row")]));
            }
            body.emit(Line::scalar(Alu::SelpU32, "%r_src_sz", [imm(16), imm(0), vreg_op("%p_in")]));
            Some("%r_src_sz")
        } else if padded {
            body.emit(Line::scalar(Alu::SelpU32, "%r_src_sz", [imm(16), imm(0), vreg_op("%p_cp_row")]));
            Some("%r_src_sz")
        } else {
            None
        };
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op(&source)]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(stride_bytes)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
        emit_cp_async(
            body,
            CopyAtom::CpAsync { bytes: 16, cache_global: true },
            ("%r_saddr", pass * step_bytes),
            "%rd_off",
            src_size,
        );
    }
    if !repeats {
        body.emit(Line::scalar(Alu::AddU32, "%r_cp", [vreg_op("%r_cp"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_CP_{tag}") }));
        body.emit(Line::Label(format!("L_CPE_{tag}")));
    }
}

pub(super) fn chunk_layout_elem(family: ProductPath, spec: ChunkRecurrenceBwdSpec) -> (u32, u32, bool) {
    let eb = chunk_elem_bytes(spec.req.dtype);
    (eb, eb.trailing_zeros(), chunk_uses_core_matrix(family, spec))
}

/// The score and slice can be live together in different accumulator
/// fragments. A carried value starts from a prior state, rather than an
/// outstanding tensor-core operation.
#[derive(Clone, Copy)]
pub(super) enum Accumulators {
    Slice,
    Gram,
    Scratch,
    Carry(u32),
}

impl Accumulators {
    fn registers(self) -> &'static str {
        match self {
            Self::Slice => "%f_c",
            Self::Gram => "%f_s",
            Self::Scratch => "%f_kdh",
            Self::Carry(_) => "%f_carry",
        }
    }
}

pub(super) use Accumulators::Slice as SLICE;
use Accumulators::Gram as GRAM;

/// An independent warpgroup product spans the operand's columns in
/// one instruction (16-bit Hopper `wgmma`). A warp slice (`mma.sync`,
/// including TF32 across all families) reuses a chunk's worth of accumulators.
pub(super) fn product_columns(family: ProductPath, dtype: MmaDType, width: u32) -> u32 {
    if family == ProductPath::Wgmma && dtype != MmaDType::Tf32 {
        width
    } else {
        width.min(CHUNK)
    }
}

fn disjoint_slice_bank_prefix(family: ProductPath, dtype: MmaDType, n: u32) -> Option<String> {
    (family == ProductPath::Wgmma && dtype != MmaDType::Tf32 && n != CHUNK && n > 0)
        .then(|| format!("%f_cw{n}_"))
}

/// Virtual fp32 accumulator prefix for a `SLICE` contraction of `n` columns.
///
/// On Hopper 16-bit `wgmma`, `ptxas` emits `C7511` and serializes every `HGMMA` 1:1 with
/// `WARPGROUP.DEPBAR` when contractions of different widths alias the same virtual register
/// names (e.g. `m64n64k16` into `%f_c0..31` and `m64n128k16` into `%f_c0..63`). Giving each
/// non-`CHUNK` Hopper width its own disjoint virtual bank lets `ptxas` group and coalesce
/// physical registers cleanly without increasing register pressure.
pub(super) fn slice_acc_prefix(
    family: ProductPath,
    dtype: MmaDType,
    n: u32,
) -> std::borrow::Cow<'static, str> {
    match disjoint_slice_bank_prefix(family, dtype, n) {
        Some(prefix) => std::borrow::Cow::Owned(prefix),
        None => std::borrow::Cow::Borrowed("%f_c"),
    }
}

/// Register bank declarations for every distinct non-`CHUNK` Hopper `SLICE` width emitted by a
/// kernel (sorted and deduplicated for deterministic PTX output).
pub(super) fn slice_acc_bank_decls(
    family: ProductPath,
    dtype: MmaDType,
    widths: impl IntoIterator<Item = u32>,
) -> Vec<PtxRegDecl> {
    let widths: std::collections::BTreeSet<u32> = widths.into_iter().collect();
    widths
        .into_iter()
        .filter_map(|n| {
            disjoint_slice_bank_prefix(family, dtype, n)
                .map(|prefix| PtxRegDecl::bank(PtxType::F32, prefix, n / 2))
        })
        .collect()
}

/// The physical right operand. A staged TF32 state has already been
/// rounded after the full-precision state/adjoint inner product.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RightOperand {
    KMajor,
    NMajor,
    RoundedTf32,
}

/// Unified SS-mode tensor-core contraction `C[64, n] = (+=) A[64, k_dim] × B[n, k_dim]^T`
/// with `n % 8 == 0`, `k_dim % 16 == 0`:
/// - Hopper (`sm_90a`): `wgmma.mma_async.sync.aligned.m64n{n}k16`
/// - every other family, Blackwell's included (`chunk_facts`): `ldmatrix` + `mma.sync.m16n8k16`
///
/// Supports sub-tile row/column byte offsets (`a_slice_off`, `b_slice_off`) cleanly.
/// `follows` and `continues` link successive products on one accumulator.
/// No scalar operation reads or writes the fragment until the chain retires.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_chunk_product(
    body: &mut Vec<Line>,
    (family, core_matrix): (ProductPath, bool),
    into: Accumulators,
    dtype: MmaDType,
    accurate: bool,
    n: u32,
    k_dim: u32,
    a_base_reg: &str,
    a_slice_off: u32,
    a_phys_rows: u32,
    a_row_bytes: u32,
    a_mn: bool,
    b_base_reg: &str,
    b_slice_off: u32,
    b_phys_rows: u32,
    b_row_bytes: u32,
    rhs: RightOperand,
    follows: bool,
    continues: bool,
) {
    let b_mn = rhs == RightOperand::NMajor;
    let k_steps = k_dim / 16;
    let first = if let Accumulators::Carry(offset) = into { offset } else { 0 };
    let accumulate = follows || matches!(into, Accumulators::Carry(_));
    let slice_prefix;
    let prefix: &str = match into {
        Accumulators::Slice => {
            slice_prefix = slice_acc_prefix(family, dtype, n);
            &slice_prefix
        }
        other => other.registers(),
    };
    let register = |index| format!("{prefix}{}", first + index);
    let emit_mma_group = |body: &mut Vec<Line>, g: u32, b: [&str; 2]| {
        crate::codegen::cute::mma::emit_fragment_product(
            body, dtype, (prefix, first + g * 4), ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], b, MmaSyncScale::None,
        );
    };
    let emit_swz_ld_addr = |body: &mut Vec<Line>, row: &str, col: &str, base: &str, slice_off: u32, row_bytes: u32| {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_ld", [vreg_op(row), imm(row_bytes as u64), vreg_op(col)]));
        if slice_off != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_ld", [vreg_op("%r_ld"), imm(slice_off as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_ld", [vreg_op(base), vreg_op("%r_ld")]));
        emit_bank_address(body, "%r_ld", row, row_bytes);
    };
    let emit_hoisted_base = |body: &mut Vec<Line>, dst: &str, row: &str, col: &str, base: &str, slice_off: u32, stride: u32, swz_dst: &str, (shift, mask): (u32, u32), pre_swz: bool| {
        body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op(row), imm(stride as u64), vreg_op(col)]));
        if slice_off != 0 {
            body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), imm(slice_off as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(base), vreg_op(dst)]));
        if pre_swz {
            emit_bank_address(body, dst, row, stride);
        } else if mask != 0 {
            body.emit(Line::scalar(Alu::ShlB32, swz_dst, [vreg_op(row), imm(shift as u64)]));
            body.emit(Line::scalar(Alu::AndB32, swz_dst, [vreg_op(swz_dst), imm(mask as u64)]));
        }
    };
    match (family, dtype) {
        (ProductPath::Wgmma, MmaDType::Bf16 | MmaDType::F16) => {
            use crate::codegen::cute::mma::{MatrixPanel, WarpgroupLeft, WarpgroupProduct};
            if !follows { emit_wgmma_fence(body); }
            WarpgroupProduct {
                dtype, atom: MmaAtom::wgmma(mma_operand_type(dtype), n, dtype.wgmma_k()),
                output: (prefix, first), accumulate,
            }.staged(body, k_dim, WarpgroupLeft::Shared(MatrixPanel {
                origin: (a_base_reg, a_slice_off), rows: a_phys_rows, atom_bytes: tile_atom_bytes(a_row_bytes),
                mn_major: a_mn, template: smem_desc_template(tile_swizzle(a_row_bytes), a_phys_rows, a_mn, false),
                registers: ("%rd_da", "%r_da", "%rd_da"),
            }, None), MatrixPanel {
                origin: (b_base_reg, b_slice_off), rows: b_phys_rows, atom_bytes: tile_atom_bytes(b_row_bytes),
                mn_major: b_mn, template: smem_desc_template(tile_swizzle(b_row_bytes), b_phys_rows, b_mn, false),
                registers: ("%rd_db", "%r_db", "%rd_db"),
            });
            if !continues {
                emit_wgmma_wait(body, 0);
            }
        }
        (_, MmaDType::Tf32) if !chunk_uses_tensor_cores(dtype, accurate) => {
            // Exact IEEE 754 FP32 contraction (`fma.rn.f32`, zero TF32 truncation) into the same
            // `m16n8` warp accumulator fragment layout across every NVIDIA architecture.
            let n_groups = n / 8;
            if !accumulate {
                for i in 0..(n_groups * 4) {
                    body.emit(Line::scalar(Alu::MovF32, &register(i), [ins::Operand::Imm(ins::Imm::F32(0))]));
                }
            }
            let tag = body.len();
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
            body.emit(Line::Label(format!("L_F32_K_{tag}")));
            body.emit(Line::instruction(Typed::NoUnroll));
            for (dst, row_reg) in [("%f_ac0", "%r_row0"), ("%f_ac1", "%r_row1")] {
                let (r, c_src) = if a_mn { ("%r_i", row_reg) } else { (row_reg, "%r_i") };
                body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op(&c_src), imm(2)]));
                emit_swz_ld_addr(body, r, "%r_ac", a_base_reg, a_slice_off, a_row_bytes);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr::from("%r_ld") }));
            }
            if !b_mn {
                body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op("%r_i"), imm(2)]));
            }
            for g in 0..n_groups {
                if b_mn {
                    body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op("%r_ac"), imm(2)]));
                    emit_swz_ld_addr(body, "%r_i", "%r_ac", b_base_reg, b_slice_off, b_row_bytes);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ac2".into(), "%f_ac3".into()], addr: ins::Addr::from("%r_ld") }));
                } else {
                    for (dst, dc) in [("%f_ac2", 0u32), ("%f_ac3", 1u32)] {
                        body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op("%r_c2"), imm((g * 8 + dc) as u64)]));
                        emit_swz_ld_addr(body, "%r_br", "%r_ac", b_base_reg, b_slice_off, b_row_bytes);
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr::from("%r_ld") }));
                    }
                }
                let r0 = g * 4;
                for (i, a_r, b_r) in [(0, "%f_ac0", "%f_ac2"), (1, "%f_ac0", "%f_ac3"), (2, "%f_ac1", "%f_ac2"), (3, "%f_ac1", "%f_ac3")] {
                    body.emit(Line::scalar(Alu::FmaF32, &register(r0 + i), [vreg_op(&a_r), vreg_op(&b_r), vreg_op(&register(r0 + i))]));
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_i"), imm(k_dim as u64)]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_F32_K_{tag}") }));
        }
        (_, MmaDType::Tf32) => {
            let n_groups = n / 8;
            if !accumulate {
                for i in 0..(n_groups * 4) {
                    body.emit(Line::scalar(Alu::MovF32, &register(i), [ins::Operand::Imm(ins::Imm::F32(0))]));
                }
            }
            let tag = body.len();
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
            body.emit(Line::Label(format!("L_TF32_K_{tag}")));
            body.emit(Line::instruction(Typed::NoUnroll));
            if a_mn {
                for (reg, dk_off, row_reg) in [
                    ("%r_a0", 0u32, "%r_row0"),
                    ("%r_a1", 0u32, "%r_row1"),
                    ("%r_a2", 4u32, "%r_row0"),
                    ("%r_a3", 4u32, "%r_row1"),
                ] {
                    body.emit(Line::scalar(Alu::AddU32, "%r_ar", [vreg_op("%r_clane"), vreg_op("%r_i")]));
                    if dk_off != 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_ar", [vreg_op("%r_ar"), imm(dk_off as u64)]));
                    }
                    body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op(row_reg), imm(2)]));
                    emit_swz_ld_addr(body, "%r_ar", "%r_ac", a_base_reg, a_slice_off, a_row_bytes);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec![reg.into()], addr: ins::Addr::from("%r_ld") }));
                }
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_ar", [vreg_op("%r_warp"), imm(16), vreg_op("%r_lm_arow")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_i"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op("%r_lm_acol"), vreg_op("%r_tmp")]));
                emit_swz_ld_addr(body, "%r_ar", "%r_ac", a_base_reg, a_slice_off, a_row_bytes);
                emit_ldmatrix(
                    body,
                    CopyAtom::LdMatrix { matrices: 4, transpose: false },
                    &["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                    "%r_ld",
                );
            }
            crate::codegen::cute::mma::emit_tf32_nearest(body, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"]);
            if b_mn {
                for g in 0..n_groups {
                    for (reg, dk_off) in [("%r_b0", 0u32), ("%r_b1", 4u32)] {
                        body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op("%r_clane"), vreg_op("%r_i")]));
                        if dk_off != 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op("%r_br"), imm(dk_off as u64)]));
                        }
                        body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op("%r_grp"), imm((g * 8) as u64)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op("%r_ac"), imm(2)]));
                        emit_swz_ld_addr(body, "%r_br", "%r_ac", b_base_reg, b_slice_off, b_row_bytes);
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec![reg.into()], addr: ins::Addr::from("%r_ld") }));
                    }
                    crate::codegen::cute::mma::emit_tf32_nearest(body, &["%r_b0", "%r_b1"]);
                    emit_mma_group(body, g, ["%r_b0", "%r_b1"]);
                }
            } else {
                let mut g = 0u32;
                while g < n_groups {
                    let pair = g + 1 < n_groups;
                    let row_reg = if pair { "%r_lm_atrow" } else { "%r_lm_brow" };
                    body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op(row_reg), imm((g * 8) as u64)]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_i"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op("%r_lm_bcol"), vreg_op("%r_tmp")]));
                    emit_swz_ld_addr(body, "%r_br", "%r_ac", b_base_reg, b_slice_off, b_row_bytes);
                    let b_regs: &[&str] = if pair { &["%r_b0", "%r_b1", "%r_b2", "%r_b3"] } else { &["%r_b0", "%r_b1"] };
                    emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: b_regs.len() as u8, transpose: false }, b_regs, "%r_ld");
                    if rhs != RightOperand::RoundedTf32 {
                        crate::codegen::cute::mma::emit_tf32_nearest(body, b_regs);
                    }
                    emit_mma_group(body, g, ["%r_b0", "%r_b1"]);
                    if pair {
                        emit_mma_group(body, g + 1, ["%r_b2", "%r_b3"]);
                    }
                    g += if pair { 2 } else { 1 };
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(8)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_i"), imm(k_dim as u64)]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_TF32_K_{tag}") }));
        }
        // Warp tensor cores, which every Blackwell part runs as well (`chunk_facts`).
        _ => {
            let n_groups = n / 8;
            // Splitting B already replicates the load pipeline across
            // products. Loop over its identical K-major swizzle atoms
            // there, while single-panel products can issue the next
            // atom's loads across every boundary.
            let pitch = tile_atom_bytes(a_row_bytes).min(tile_atom_bytes(b_row_bytes));
            let depth = pitch / 32;
            let rolls = if b_phys_rows > n && !core_matrix && !a_mn && !b_mn && n_groups.is_multiple_of(2)
                && depth > 0 && k_steps.is_multiple_of(depth)
            {
                k_steps / depth
            } else {
                1
            };
            if !accumulate {
                for i in 0..(n_groups * 4) {
                    body.emit(Line::scalar(Alu::MovF32, &register(i), [ins::Operand::Imm(ins::Imm::F32(0))]));
                }
            }
            let a_stride = if core_matrix { tile_atom_bytes(a_row_bytes) } else { a_row_bytes };
            let b_stride = if core_matrix { tile_atom_bytes(b_row_bytes) } else { b_row_bytes };
            let a_bits = crate::codegen::tma::row_bank_bits(a_stride);
            let b_bits = crate::codegen::tma::row_bank_bits(b_stride);
            let a_mn_pre_swz = a_mn && (16 * a_stride).is_multiple_of(128);
            if a_mn {
                debug_assert!(!core_matrix || a_stride >= 128);
                body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op("%r_warp"), imm(5)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op("%r_ac"), vreg_op("%r_lm_atcol")]));
                emit_hoisted_base(body, "%r_da", "%r_lm_atrow", "%r_ac", a_base_reg, a_slice_off, a_stride, "%r_cm_rl", a_bits, a_mn_pre_swz);
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_ar", [vreg_op("%r_warp"), imm(16), vreg_op("%r_lm_arow")]));
                emit_hoisted_base(body, "%r_da", "%r_ar", "%r_lm_acol", a_base_reg, a_slice_off, a_stride, "%r_cm_rl", a_bits, false);
            }
            if n_groups >= 2 {
                let (b_row, b_col) = if b_mn { ("%r_lm_arow", "%r_lm_acol") } else { ("%r_lm_atrow", "%r_lm_bcol") };
                emit_hoisted_base(body, "%r_db", b_row, b_col, b_base_reg, b_slice_off, b_stride, "%r_cm_rg", b_bits, false);
            }
            let (a_mask, b_mask) = (a_bits.1, b_bits.1);
            let emit_hoisted_swz_addr = |body: &mut Vec<Line>, base: &'static str, swz_reg: &str, mask: u32, delta: u32| -> &'static str {
                if delta == 0 {
                    if mask != 0 {
                        body.emit(Line::scalar(Alu::XorB32, "%r_ld", [vreg_op(base), vreg_op(swz_reg)]));
                        "%r_ld"
                    } else {
                        base
                    }
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_ld", [vreg_op(base), imm(delta as u64)]));
                    if mask != 0 {
                        body.emit(Line::scalar(Alu::XorB32, "%r_ld", [vreg_op("%r_ld"), vreg_op(swz_reg)]));
                    }
                    "%r_ld"
                }
            };
            const A_BANKS: [[&str; 4]; 2] = [
                ["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                ["%r_a4", "%r_a5", "%r_a6", "%r_a7"],
            ];
            const B_BANKS: [[&str; 4]; 2] = [
                ["%r_b0", "%r_b1", "%r_b2", "%r_b3"],
                ["%r_b4", "%r_b5", "%r_b6", "%r_b7"],
            ];
            let emit_load_a = |body: &mut Vec<Line>, ks: u32, bank: usize| {
                let a_delta = if a_mn {
                    ks * 16 * a_stride
                } else if core_matrix {
                    tma_atom_subtile_offset(a_phys_rows, a_stride, 32, ks)
                } else {
                    ks * 32
                };
                let a_addr = emit_hoisted_swz_addr(
                    body, "%r_da", "%r_cm_rl", if a_mn_pre_swz { 0 } else { a_mask }, a_delta,
                );
                emit_ldmatrix(
                    body,
                    CopyAtom::LdMatrix { matrices: 4, transpose: a_mn },
                    &A_BANKS[bank],
                    a_addr,
                );
            };
            let emit_load_b_pair = |body: &mut Vec<Line>, ks: u32, g: u32, bank: usize| {
                let b_delta = if b_mn {
                    let col_off = if core_matrix {
                        tma_atom_subtile_offset(b_phys_rows, b_stride, 16, g)
                    } else {
                        g * 16
                    };
                    ks * 16 * b_stride + col_off
                } else {
                    let k_off = if core_matrix {
                        tma_atom_subtile_offset(b_phys_rows, b_stride, 32, ks)
                    } else {
                        ks * 32
                    };
                    g * 8 * b_stride + k_off
                };
                let b_addr = emit_hoisted_swz_addr(body, "%r_db", "%r_cm_rg", b_mask, b_delta);
                emit_ldmatrix(
                    body,
                    CopyAtom::LdMatrix { matrices: 4, transpose: b_mn },
                    &B_BANKS[bank],
                    b_addr,
                );
            };
            let tag = body.len();
            if rolls > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(rolls as u64)]));
                body.emit(Line::Label(format!("L_K_ATOM_{tag}")));
                body.emit(Line::instruction(Typed::NoUnroll));
            }
            crate::codegen::cute::mma::emit_fragment_pipeline(
                body,
                rime_cute::TiledMma {
                    atom: MmaAtom::mma_sync(mma_operand_type(dtype)), atom_grid: [CHUNK / 16, 1, 1],
                    val_reps: [1, n_groups, k_steps / rolls],
                },
                const { std::num::NonZeroU32::new(2).unwrap() },
                |body, step| {
                    let (ks, g) = (step.k, step.first_n);
                    if g == 0 {
                        emit_load_a(body, ks, step.a_bank);
                    }
                    if step.count == 2 {
                        emit_load_b_pair(body, ks, g, step.b_bank);
                    } else {
                        if b_mn {
                            let col_off = if core_matrix {
                                tma_atom_subtile_offset(b_phys_rows, b_stride, 16, g)
                            } else {
                                g * 16
                            };
                            body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op("%r_lm_arow"), imm((ks * 16) as u64)]));
                            body.emit(Line::scalar(Alu::MadLoU32, "%r_ld", [vreg_op("%r_br"), imm(b_stride as u64), imm((b_slice_off + col_off) as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_ld", [vreg_op(b_base_reg), vreg_op("%r_ld")]));
                            emit_bank_address(body, "%r_ld", "%r_br", b_stride);
                        } else {
                            let k_off = if core_matrix {
                                tma_atom_subtile_offset(b_phys_rows, b_stride, 32, ks)
                            } else {
                                ks * 32
                            };
                            body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op("%r_lm_brow"), imm((g * 8) as u64)]));
                            body.emit(Line::scalar(Alu::MadLoU32, "%r_ld", [vreg_op("%r_br"), imm(b_stride as u64), vreg_op("%r_lm_bcol")]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_ld", [vreg_op("%r_ld"), imm((b_slice_off + k_off) as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_ld", [vreg_op(b_base_reg), vreg_op("%r_ld")]));
                            emit_bank_address(body, "%r_ld", "%r_br", b_stride);
                        }
                        emit_ldmatrix(
                            body,
                            CopyAtom::LdMatrix { matrices: 2, transpose: b_mn },
                            &B_BANKS[step.b_bank][..2],
                            "%r_ld",
                        );
                    }
                },
                |body, step| {
                    let bank = B_BANKS[step.b_bank];
                    for i in 0..step.count as usize {
                        crate::codegen::cute::mma::emit_fragment_product(
                            body, dtype, (prefix, first + (step.first_n + i as u32) * 4),
                            A_BANKS[step.a_bank], [bank[2 * i], bank[2 * i + 1]], MmaSyncScale::None,
                        );
                    }
                },
            );
            if rolls > 1 {
                body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_da"), imm(pitch as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_db", [vreg_op("%r_db"), imm(pitch as u64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_in", [vreg_op("%r_i"), imm(0)]));
                body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_K_ATOM_{tag}") }));
            }
        }
    }
}

/// A walk's state or its adjoint. A lane retains the same register
/// pairs as the tensor products that update them. A larger fragment
/// lives in a row-major shared tile.
pub(super) struct Carry {
    pub(super) family: ProductPath,
    pub(super) core_matrix: bool,
    pub(super) padded: u32,
    pub(super) values: u32,
    pub(super) registers: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    Write,
    Update,
}

pub(super) enum Contribution {
    Write,
    Query,
    QueryLow,
    Erase,
}

impl Carry {
    /// Per thread, a 64-row stripe is a register per two columns on the warp tensor cores' layout (two rows of two
    /// values per eight columns).
    fn offset(&self, row: u32, col: u32) -> u32 {
        (row / 64 * self.values + col) / 2
    }

    pub(super) fn names(&self) -> impl Iterator<Item = String> {
        let count = if self.registers { self.offset(self.padded, 0) } else { 0 };
        (0..count).map(|i| format!("%f_carry{i}"))
    }

    /// Visit each adjacent pair once with its coordinates in %r_lr and %r_lc.
    fn pairs(&self, body: &mut Vec<Line>, tag: &str, access: Access, visit: impl Fn(&mut Vec<Line>, &str, &str)) {
        if !self.registers {
            emit_each_element(body, self.padded, self.values / 2, 128, tag, |body| {
                body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(1)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_dha", [vreg_op("%r_i"), imm(8), vreg_op("%r_carry_addr")]));
                if access != Access::Write {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_c0".into(), "%f_c1".into()], addr: ins::Addr::from("%r_dha") }));
                }
                visit(body, "%f_c0", "%f_c1");
                if access != Access::Read {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_c0"), vreg_op("%f_c1")], addr: ins::Addr::from("%r_dha") }));
                }
            });
            return;
        }
        self.fragments(body, |body, a, b, _| visit(body, a, b));
    }

    /// Pairs in the same key row share a decay exponent. Mark the
    /// first pair of the row so it can load that exponent once.
    pub(super) fn fragments(
        &self, body: &mut Vec<Line>, visit: impl Fn(&mut Vec<Line>, &str, &str, bool),
    ) {
        for d in (0..self.padded).step_by(64) {
            for (r, row) in ["%r_row0", "%r_row1"].into_iter().enumerate() {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op(row), imm(d as u64)]));
                for col in (0..self.values).step_by(8) {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_c2"), imm(col as u64)]));
                    let reg = self.offset(d, col) + 2 * r as u32;
                    visit(body, &format!("%f_carry{reg}"), &format!("%f_carry{}", reg + 1), col == 0);
                }
            }
        }
    }

    /// The other key of the same pair at the same two value columns: adjacent rows map to neighbouring groups of
    /// four lanes in the register fragments of mma and wgmma.
    fn partner(&self, body: &mut Vec<Line>, values: [&str; 2], peer: &[&str]) {
        if self.registers {
            for (source, dest) in values.into_iter().zip(peer) {
                body.emit(Line::scalar(Alu::MovB32, "%r_pk0", [vreg_op(&source)]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_pk1".into(), src: "%r_pk0".into(), lane: imm(4), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, dest, [vreg_op("%r_pk1")]));
            }
        } else {
            body.emit(Line::scalar(Alu::XorB32, "%r_pair", [vreg_op("%r_lr"), imm(1)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_pair", [vreg_op("%r_pair"), imm(self.values as u64), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_pair", [vreg_op("%r_pair"), imm(4), vreg_op("%r_carry_addr")]));
            body.emit(Line::guarded("%p_turn", false, Typed::read(ins::Space::Shared, PtxTy::F32, "%r_pair", peer)));
        }
    }

    fn direct(&self) -> bool {
        self.registers
    }

    /// Add a write to the forward state or a read to its adjoint, `stripes` its 64-row stripes each with its left
    /// operand (`(row, (base, offset, pitch))`). The erase has its sign folded into the product's right operand
    /// when it accumulates directly into register fragments.
    ///
    /// Products straight into the carry's registers are independent of one another: a warpgroup's (Hopper's) issue
    /// as one chain, fenced once and waited on once. A warp's wait retires its own products alone (PTX ISA
    /// §9.7.15.7.3), so a caller that next rewrites a tile they read syncs the CTA first; the step's release of its
    /// ring slot does for the slot's tiles. A carry in shared memory takes each slice's product apart and adds it
    /// (`drain`), every warp's done before the next.
    pub(super) fn update(
        &self, body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec,
        stripes: &[(u32, (&str, u32, u32), &str)], product: Contribution,
    ) {
        let mode = match product {
            Contribution::Write | Contribution::Query | Contribution::QueryLow => SmemAccumMode::Add,
            Contribution::Erase => SmemAccumMode::Sub,
        };
        let eb = chunk_elem_bytes(spec.req.dtype);
        let matrix = self.core_matrix;
        let slices: Vec<_> = stripes
            .iter()
            .flat_map(|&(row, left, right)| (0..self.values).step_by(64).map(move |col| (row, col, left, right)))
            .collect();
        for (index, &(row, col, (base, offset, pitch), right)) in slices.iter().enumerate() {
            let n = (self.values - col).min(64);
            let tile = slice_byte_offset(col, CHUNK, self.values * eb, true, matrix, eb);
            if self.direct() {
                let (follows, continues) = (index > 0, index + 1 < slices.len());
                let into = Accumulators::Carry(self.offset(row, col));
                emit_chunk_product(
                    body, (self.family, matrix), into, spec.req.dtype, spec.req.accurate, n, CHUNK,
                    base, offset, CHUNK, pitch, true,
                    right, tile, CHUNK, self.values * eb, RightOperand::NMajor,
                    follows, continues,
                );
            } else {
                emit_chunk_product(
                    body, (self.family, matrix), SLICE, spec.req.dtype, spec.req.accurate, n, CHUNK,
                    base, offset, CHUNK, pitch, true,
                    right, tile, CHUNK, self.values * eb, RightOperand::NMajor,
                    false, false,
                );
                self.drain(body, spec.req.dtype, n, (row, col), mode);
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
        }
    }

    /// A slice's product, accumulated apart (`direct` none: a carry in shared memory), into the carry.
    fn drain(&self, body: &mut Vec<Line>, dtype: MmaDType, n: u32, at: (u32, u32), mode: SmemAccumMode) {
        let (row, col) = at;
        emit_drain_tc_to_smem_f32(body, self.family, dtype, n, "%r_carry_addr", row, col, self.values, Some(mode), false);
    }
}

fn emit_gated_adjoint_split_pair(body: &mut Vec<Line>, j: u32, lo_reg: &str) {
    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{j}").into() }));
    body.emit(Line::scalar(Alu::CvtF32Bf16, "%f_qv", [vreg_op("%h0")]));
    body.emit(Line::scalar(Alu::CvtF32Bf16, "%f_kv", [vreg_op("%h1")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_qv", [vreg_op("%f_qv"), vreg_op("%f_dg")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_dg")]));
    body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_pk{j}"), [vreg_op("%f_kv"), vreg_op("%f_qv")]));
    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{j}").into() }));
    body.emit(Line::scalar(Alu::CvtF32Bf16, "%f_tmp", [vreg_op("%h0")]));
    body.emit(Line::scalar(Alu::CvtF32Bf16, "%f_old", [vreg_op("%h1")]));
    body.emit(Line::scalar(Alu::SubF32, "%f_qv", [vreg_op("%f_qv"), vreg_op("%f_tmp")]));
    body.emit(Line::scalar(Alu::SubF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_old")]));
    body.emit(Line::scalar(Alu::CvtBf16x2F32, lo_reg, [vreg_op("%f_kv"), vreg_op("%f_qv")]));
}

/// Prepares dedicated `do_hi`/`do_lo` BF16 split tiles from `%r_do_addr` and `%r_g_addr` without
/// touching `%r_do_addr`, `%r_dh16_addr`, or `%b_gram*`, so callers can merge its publish barrier
/// with `carry.publish` when `!late_do`.
fn emit_gated_adjoint_split_prep(
    body: &mut Vec<Line>,
    carry: &Carry,
    spec: ChunkRecurrenceBwdSpec,
    scale: f32,
) {
    let matrix = carry.core_matrix;
    let documents = documents_within(spec);
    let width = carry.values;
    let pitch = width * 2;
    let words = width * CHUNK / (THREADS * 2);
    for i in 0..words / 4 {
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_tid"), imm((i * THREADS) as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_dr", [vreg_op("%r_idx"), imm((width / 8) as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_lcb", [vreg_op("%r_idx"), imm((width / 8) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lcb"), imm(4)]));
        emit_tile_addr(body, matrix, "%r_do_addr", "%r_dr", "%r_lcb", CHUNK, pitch);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
        emit_head_query_exponent(body, spec, "%r_dr", "%f_gi", "%r_gptr");
        emit_exp2_f32(body, "%f_dg", "%f_gi", spec.req.accurate);
        if scale != 1.0 {
            body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(scale.to_bits()))]));
        }
        if documents {
            emit_first_document(body, "%p_doc", "%r_dr");
            body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_dg".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        }
        for j in 0..4u32 {
            emit_gated_adjoint_split_pair(body, j, &format!("%r_a{j}"));
        }
        body.emit(Line::scalar(Alu::SubU32, "%r_soff", [vreg_op("%r_saddr"), vreg_op("%r_do_addr")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gptr", [vreg_op("%r_do_hi_addr"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_gptr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_gptr", [vreg_op("%r_do_lo_addr"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_a0"), vreg_op("%r_a1"), vreg_op("%r_a2"), vreg_op("%r_a3")], addr: ins::Addr::from("%r_gptr") }));
    }
}

/// Apply the head gate once on the smaller side of Qᵀ dO. Two bf16
/// fragments represent the scaled value, retaining the precision of dH.
/// When dedicated `do_hi`/`do_lo` tiles sit outside the ring (`split_tiles`),
/// compute both halves in one pass without modifying `dO` (hoisted before
/// `carry.publish`'s barrier when `prep_done` is true), then chain all
/// `hi`/`lo` stripes into one `wgmma` wait. Otherwise stage in place and
/// restore `dO` when the tile holds both halves.
fn emit_gated_adjoint(
    body: &mut Vec<Line>,
    carry: &Carry,
    spec: ChunkRecurrenceBwdSpec,
    scale: f32,
    split_tiles: bool,
    prep_done: bool,
) {
    let matrix = carry.core_matrix;
    let async_mma = chunk_uses_async_mma(carry.family, spec);
    let documents = documents_within(spec);
    let on_output = 2 * carry.values <= CHUNK;
    if split_tiles && on_output {
        if !prep_done {
            emit_gated_adjoint_split_prep(body, carry, spec, scale);
            if async_mma {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        let stride = carry.padded * 2;
        let mut stripes = Vec::new();
        for row in (0..carry.padded).step_by(CHUNK as usize) {
            let left = ("%r_q_addr", slice_byte_offset(row, CHUNK, stride, true, matrix, 2), stride);
            stripes.push((row, left, "%r_do_hi_addr"));
            stripes.push((row, left, "%r_do_lo_addr"));
        }
        carry.update(body, spec, &stripes, Contribution::Query);
        if carry.direct() {
            // The scores next replace `Q` which every warp's products read.
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        return;
    }
    // The same register footprint as the residual of one 64-key tile
    // fits a residual and the original matrix for two or more value stripes.
    let width = if on_output { carry.values } else { CHUNK };
    let target = if on_output { "%r_do_addr" } else { "%r_q_addr" };
    let pitch = if on_output { width * 2 } else { carry.padded * 2 };
    let words = width * CHUNK / (THREADS * 2);
    let tiles = if on_output { 1 } else { carry.padded / CHUNK };
    for tile in 0..tiles {
        let first = tile * CHUNK;
        for pass in 0..if on_output { 3 } else { 2 } {
            for i in 0..words / 4 {
                body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_tid"), imm((i * THREADS) as u64)]));
                body.emit(Line::scalar(Alu::DivU32, "%r_dr", [vreg_op("%r_idx"), imm((width / 8) as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_lcb", [vreg_op("%r_idx"), imm((width / 8) as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_lcb", [vreg_op("%r_lcb"), imm(16), imm((first * 2) as u64)]));
                emit_tile_addr(body, matrix, target, "%r_dr", "%r_lcb", CHUNK, pitch);
                let base = if pass == 2 { words } else { 0 };
                let parts = std::array::from_fn::<_, 4, _>(|j| format!("%r_qlo{}", base + 4 * i + j as u32));
                if pass != 0 {
                    body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::B32, "%r_saddr", &parts)));
                    continue;
                }
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                if on_output {
                    for j in 0..4 {
                        body.emit(Line::scalar(Alu::MovB32, &format!("%r_qlo{}", words + i * 4 + j), [vreg_op(&format!("%r_pk{j}"))]));
                    }
                }
                emit_head_query_exponent(body, spec, "%r_dr", "%f_gi", "%r_gptr");
                emit_exp2_f32(body, "%f_dg", "%f_gi", spec.req.accurate);
                if scale != 1.0 {
                    body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(scale.to_bits()))]));
                }
                if documents {
                    emit_first_document(body, "%p_doc", "%r_dr");
                    body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_dg".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                }
                for (j, part) in parts.iter().enumerate() {
                    emit_gated_adjoint_split_pair(body, j as u32, part);
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
            }
            if async_mma {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            if pass == 2 {
                break;
            }
            let end = if on_output { carry.padded } else { first + CHUNK };
            let stride = carry.padded * 2;
            let stripes: Vec<_> = (first..end)
                .step_by(CHUNK as usize)
                .map(|row| (row, ("%r_q_addr", slice_byte_offset(row, CHUNK, stride, true, matrix, 2), stride), "%r_do_addr"))
                .collect();
            let product = if pass == 0 { Contribution::Query } else { Contribution::QueryLow };
            carry.update(body, spec, &stripes, product);
            if carry.direct() {
                // The next pass, and the scores after the last, rewrite a tile every warp's products read.
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
        }
    }
}

/// A square tensor-core result consumed by another product. The
/// carry's scores wait in register pairs or a separate TMEM slice
/// until the adjoint finishes reading Q and can reuse its tile.
#[derive(Clone, Copy)]
pub(super) enum MatrixResult {
    Output,
    Carry(f32),
    Inverse,
}

impl MatrixResult {
    pub(super) fn emit(self, body: &mut Vec<Line>, matrix: bool, spec: ChunkRecurrenceBwdSpec) {
        let (dest, scale) = match self {
            Self::Output => ("%r_s_addr", 1.0),
            Self::Carry(scale) => ("%r_q_addr", scale),
            Self::Inverse => ("%r_f2_addr", 1.0),
        };
        let eb = chunk_elem_bytes(spec.req.dtype);
        let held = matches!(self, Self::Carry(_));
        let score = !matches!(self, Self::Inverse);
        let decays = score && spec.req.decay == DecayKind::PerHead;
        let pack = gram::pack_instruction(spec.req.dtype);
        let pitch = CHUNK * eb;

        let src = if held { GRAM } else { SLICE }.registers();
        let groups: Vec<u32> = if decays && spec.step_exponents {
            (0..CHUNK / 8).rev().collect()
        } else {
            (0..CHUNK / 8).collect()
        };
        for (ri, row) in ["%r_row0", "%r_row1"].into_iter().enumerate() {
            if score {
                score_row(body, spec, row);
            }
            let q_row = if decays && spec.step_exponents {
                body.emit(Line::scalar(Alu::MovF32, STAGE_F32[4], [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                if spec.readout == ChunkReadout::Before {
                    emit_prior_query_row(body, row)
                } else {
                    row
                }
            } else {
                row
            };
            for &group in &groups {
                let pair = 2 * group + ri as u32;
                let lo = 2 * pair;
                let offset = group * 8;
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm(offset as u64)]));
                if decays {
                    if spec.step_exponents {
                        super::lanes::emit_span_group_4_f32(
                            body, "%r_g_addr", q_row, "%r_dc", STAGE_F32[4], "%f_sg0", "%f_sg1", STAGE_F32[5], group > 0,
                        );
                    } else {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_dc"), imm(4), vreg_op("%r_g_addr")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sg0".into(), "%f_sg1".into()], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
                if score {
                    body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_dc"), imm(1)]));
                    if spec.gated {
                        load_score_gates(body, "%r_dc", &STAGE_F32[2..4]);
                    }
                    weigh_score(body, spec, row, "%r_dc", &format!("{src}{lo}"), ("%f_sg0", STAGE_F32[2]), scale);
                    weigh_score(body, spec, row, "%r_idx", &format!("{src}{}", lo + 1), ("%f_sg1", STAGE_F32[3]), scale);
                }
                if eb == 4 {
                    if !held {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(2)]));
                        emit_tile_addr(body, matrix, dest, row, "%r_lcb", CHUNK, pitch);
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("{src}{lo}")), vreg_op(&format!("{src}{}", lo + 1))], addr: ins::Addr::from("%r_saddr") }));
                    }
                } else {
                    let word = if held { format!("%b_gram{pair}") } else { "%r_pk0".into() };
                    body.emit(Line::scalar(pack, &word, [vreg_op(&format!("{src}{}", lo + 1)), vreg_op(&format!("{src}{lo}"))]));
                    if !held {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                        emit_tile_addr(body, matrix, dest, row, "%r_lcb", CHUNK, pitch);
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum SmemAccumMode {
    Add,
    Sub,
}

/// Move one product to its row-major fp32 tile (optionally XOR-16B swizzled to avoid 8-way
/// SMEM bank conflicts). A fresh tile is initialized directly; only contributions to an existing sum read it.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_drain_tc_to_smem_f32(
    body: &mut Vec<Line>,
    family: ProductPath,
    dtype: MmaDType,
    n: u32,
    smem_dst_base: &str,
    row_off: u32,
    col_off: u32,
    total_cols: u32,
    mode: Option<SmemAccumMode>,
    swizzle: bool,
) {
    let acc = slice_acc_prefix(family, dtype, n);
    let write = |body: &mut Vec<Line>, start: u32, count: u32, offset: u32| {
        let regs = (start..start + count).map(|i| format!("{acc}{i}")).collect::<Vec<_>>();
        let addr = ("%r_saddr", offset);
        if let Some(sign) = mode {
            let op = match sign { SmemAccumMode::Add => Alu::AddF32, SmemAccumMode::Sub => Alu::SubF32 };
            let old = &STAGE_F32[..regs.len()];
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, addr, old)));
            for (reg, prior) in regs.iter().zip(old) {
                body.emit(Line::scalar(op, reg, [vreg_op(prior), vreg_op(reg)]));
            }
        }
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, addr, &regs)));
    };
    for g in 0..(n / 8) {
        for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
            body.emit(Line::scalar(Alu::AddU32, "%r_dr", [vreg_op(&row), imm(row_off as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((col_off + g * 8) as u64)]));
            if swizzle {
                emit_f32_swizzle_off(body, "%r_saddr", smem_dst_base, "%r_dr", "%r_dc", total_cols);
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_dr"), imm(total_cols as u64), vreg_op("%r_dc")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op(smem_dst_base)]));
            }
            write(body, g * 4 + ri * 2, 2, 0);
        }
    }
}

/// Computes the byte offset for a matrix slice along the non-K axis (`slice_start`), respecting
/// Hopper TMA swizzle atoms (`B128`/`B64`/`B32`) vs row-major and K-major vs MN-major layout.
pub(super) fn slice_byte_offset(
    slice_start: u32,
    phys_rows: u32,
    row_bytes: u32,
    is_mn: bool,
    core_matrix: bool,
    elem_bytes: u32,
) -> u32 {
    if core_matrix {
        let atom = tile_atom_bytes(row_bytes);
        if is_mn {
            crate::codegen::tma::tma_atom_subtile_offset(phys_rows, atom, elem_bytes, slice_start)
        } else {
            slice_start * atom
        }
    } else if is_mn {
        slice_start * elem_bytes
    } else {
        slice_start * row_bytes
    }
}

// ===========================================================================
// 1. ChunkBwdDqDh — Reverse-Chunk Tensor-Core State Adjoint Carry
// ===========================================================================

/// Emits Stage 4 reverse-chunk tensor-core state adjoint carry kernel (`ChunkBwdDqDh`):
/// - Runs across chunks `c = num_chunks - 1` down to `0` per `(bh, v_block)` with ZERO atomics.
/// - Emits `wgmma` (`sm_90a`) or `ldmatrix`+`mma.sync` (every other family, Blackwell's included: `chunk_facts`)
///   for every matrix contraction.
/// - Outputs exact per-chunk exit adjoint states `p_dh_chunks[B, Hv, num_chunks, Dk, Dv]`,
///   initial-state adjoint `p_dh0[B, Hv, Dk, Dv]`, and total value gradient `p_dv_new[B, T, Hv, Dv]`.
pub fn emit_recurrence_chunk_bwd_dq_dh_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(spec, facts)
}

pub(super) struct DqDhExtra {
    staged_w: bool,
    staged_s: bool,
    split_tiles: Option<(u32, u32)>,
    g_in_header: bool,
    v_fastest: bool,
    striped: bool,
}

/// Derives the complete `ChunkBwdDqDh` SMEM layout (including promoted `W`/`S` ring staging and
/// dedicated `do_hi`/`do_lo` split-query tiles) so `select_recurrence_tile`, candidate ranking,
/// and launch emission all price and validate the exact same layout.
pub(super) fn derive_dq_dh_layout(
    spec: Option<ChunkRecurrenceBwdSpec>,
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
    plan: &mut RecurrenceLaunchPlan,
    striped: bool,
) -> Result<(ChunkBwdSmemLayout, DqDhExtra), RecurrencePlanError> {
    let c = plan.chunk_size;
    let dk_pad = align_up(req.key_dim, 64);
    let bv = plan.value_block;
    let eb = chunk_elem_bytes(req.dtype);
    if let Some(s) = spec {
        plan.stages = s.stages(plan.stages);
    }
    let terminal_g = spec.is_some_and(|s| s.terminal_gate());
    let layout_req = if terminal_g { RecurrencePlanRequest { decay: DecayKind::PerHead, ..req } } else { req };
    let mut layout = resident_backward_tiles_mode(layout_req, facts, false, c, bv, striped)?;
    if plan.stages == 1 {
        plan.smem_bytes = layout.total_bytes;
    }
    let score_tape = spec.is_some_and(|s| s.score_tape);
    let split_head_gate = ChunkRecurrenceBwdSpec::split_head_gate_req(req);
    let mut staged_w = !striped && layout.w_off != layout.s_off;
    let mut staged_s = false;
    // Keywise decay: pull `W` (and `S` when `score_tape=true`) into each async ring stage
    // whenever two full stages plus persistent `dH` fit in SMEM, eliminating synchronous
    // `delayed()` stalls per chunk (185/193 KiB at bv=32, 201/209 KiB at bv=64 on H100/B300).
    if !terminal_g && matches!(req.decay, DecayKind::PerKeyDim) && (req.delta_rule || score_tape) && !staged_w {
        let w_bytes = if req.delta_rule { align_up(c * dk_pad * eb, 1024) } else { 0 };
        let s_bytes = align_up(c * c * eb, 1024);
        let dh_bytes = layout.total_bytes - layout.dh_f32_off;
        let new_w_off = layout.s_off;
        let (new_s_off, new_stage_end, new_dh_f32_off) = if score_tape {
            let s_off = new_w_off + w_bytes;
            let end = s_off + s_bytes;
            (s_off, end, end)
        } else {
            let end = new_w_off + w_bytes;
            (end, end, end + s_bytes)
        };
        let new_total = new_dh_f32_off + dh_bytes;
        let stage_span = new_stage_end - layout.g_off;
        let new_smem = if plan.stages > 1 { new_total + stage_span } else { new_total };
        if new_smem <= facts.max_smem_bytes {
            let dh16_delta = layout.dh_16_off - layout.dh_f32_off;
            layout.w_off = new_w_off;
            layout.s_off = new_s_off;
            layout.dh_f32_off = new_dh_f32_off;
            layout.dh_16_off = new_dh_f32_off + dh16_delta;
            layout.total_bytes = new_total;
            plan.smem_bytes = new_smem;
            staged_w = req.delta_rule;
            staged_s = score_tape;
        }
    } else if score_tape && !staged_s && !striped {
        // Stage `p_scores` (`8 KiB` for 16-bit, `16 KiB` for fp32) inside each async ring stage
        // whenever it fits so both TMA and `cp.async` walks overlap scores asynchronously instead
        // of writing synchronously into a 2-stage ring's `%r_q_addr`.
        let s_bytes = align_up(c * c * eb, 1024);
        let dh_bytes = layout.total_bytes - layout.dh_f32_off;
        let new_s_off = layout.s_off;
        let new_dh_f32_off = new_s_off + s_bytes;
        let new_total = new_dh_f32_off + dh_bytes;
        let stage_span = new_dh_f32_off - layout.g_off;
        let new_smem = if plan.stages > 1 { new_total + stage_span } else { new_total };
        let promote_smem = if new_smem <= facts.max_smem_bytes {
            Some((plan.stages, new_smem))
        } else if plan.stages > 1 && new_total <= facts.max_smem_bytes {
            Some((1, new_total))
        } else {
            None
        };
        if let Some((new_stages, smem)) = promote_smem {
            let dh16_delta = layout.dh_16_off - layout.dh_f32_off;
            layout.s_off = new_s_off;
            layout.dh_f32_off = new_dh_f32_off;
            layout.dh_16_off = new_dh_f32_off + dh16_delta;
            layout.total_bytes = new_total;
            plan.stages = new_stages;
            plan.smem_bytes = smem;
            staged_s = true;
        } else if plan.stages > 1 {
            plan.stages = 1;
            plan.smem_bytes = layout.total_bytes;
        }
    }
    // Compact unused header / per-head `g` padding once so TF32 starts at byte 0 (`Q` at byte 256
    // for 256 B `PerHead` `g`, preserving 2 CTAs/SM on tight `sm_89` shapes with zero idle gap)
    // and 16-bit packs 1–2 stages of `PerHead` `g` at `[256 + 256*s ..]` inside the 1024 B header
    // (fitting 2-stage `bv=32` in `115,712 B` == 2 CTAs/SM on B300/B200/H100).
    let compact_per_head_g = !terminal_g
        && !striped
        && matches!(req.decay, DecayKind::PerHead)
        && spec.is_none_or(|s| !s.step_exponents)
        && layout.do_off != layout.w_off
        && layout.q_off == layout.g_off + 1024;
    let is_tf32 = matches!(req.dtype, MmaDType::Tf32);
    let header_drop = if is_tf32 && layout.g_off == 1024 { 1024 } else { 0 };
    let blocks = u64::from(req.batch) * u64::from(req.num_heads) * u64::from(req.value_dim / bv);
    let g_in_header = !is_tf32
        && compact_per_head_g
        && plan.stages <= 2
        && {
            let saved = 1024 * plan.stages;
            let new_smem = plan.smem_bytes.saturating_sub(saved);
            plan.smem_bytes > facts.max_smem_bytes
                || matches!(
                    (
                        super::state_grid(facts, plan.threads_per_block, plan.smem_bytes, plan.tmem_columns, blocks, (req.key_dim, bv, 32)),
                        super::state_grid(facts, plan.threads_per_block, new_smem, plan.tmem_columns, blocks, (req.key_dim, bv, 32)),
                    ),
                    (Some(old_grid), Some(new_grid)) if new_grid.waves < old_grid.waves
                )
        };
    let per_stage_drop = if g_in_header {
        1024
    } else if is_tf32 && header_drop > 0 && compact_per_head_g {
        768
    } else {
        0
    };
    let tail_drop = header_drop + per_stage_drop;
    if header_drop > 0 {
        layout.g_off -= header_drop;
    }
    if tail_drop > 0 {
        layout.q_off -= tail_drop;
        layout.k_off -= tail_drop;
        layout.do_off -= tail_drop;
        layout.w_off -= tail_drop;
        layout.s_off -= tail_drop;
        layout.dh_f32_off -= tail_drop;
        layout.dh_16_off -= tail_drop;
        layout.total_bytes -= tail_drop;
        plan.smem_bytes -= header_drop + per_stage_drop * plan.stages;
    }
    // Head-wide BF16 split query (`split_head_gate`): allocate dedicated `do_hi`/`do_lo` tiles once
    // outside the ring when `2 * bv <= C` and doing so does not increase CTA waves (preserving
    // 2 CTAs/SM occupancy whenever `blocks` exceeds one SM-wave).
    let mut split_tiles = None;
    if split_head_gate && !striped && 2 * bv <= c {
        let do_bytes = align_up(c * bv * 2, 1024);
        let new_smem = plan.smem_bytes + 2 * do_bytes;
        let waves_ok = new_smem <= facts.max_smem_bytes
            && matches!(
                (
                    super::state_grid(facts, plan.threads_per_block, plan.smem_bytes, plan.tmem_columns, blocks, (req.key_dim, bv, 32)),
                    super::state_grid(facts, plan.threads_per_block, new_smem, plan.tmem_columns, blocks, (req.key_dim, bv, 32)),
                ),
                (Some(old_grid), Some(new_grid)) if new_grid.waves <= old_grid.waves
            );
        if waves_ok {
            let hi_off = layout.total_bytes;
            let lo_off = hi_off + do_bytes;
            layout.total_bytes += 2 * do_bytes;
            plan.smem_bytes = new_smem;
            split_tiles = Some((hi_off, lo_off));
        }
    }
    // Promote dense 16-bit reverse walks beyond 2 stages (up to 4) whenever all ring operands
    // live inside the ring (no delayed `%r_dbar` buffer) and deeper pipelining preserves per-SM
    // CTA occupancy tier and wave count. Relocate persistent buffers before the contiguous ring
    // so `StepRing.stage_stride = layout.total_bytes - layout.g_off == stage_span` holds cleanly.
    let has_delayed_layout = layout.do_off == layout.w_off
        || (req.delta_rule && !staged_w)
        || (spec.is_some_and(|s| s.score_tape) && !staged_s);
    if !striped
        && !is_tf32
        && !g_in_header
        && !has_delayed_layout
        && !spec.is_some_and(|s| s.key_tape || s.query_tape || s.score_tape)
        && plan.stages == 2
        && spec.is_none_or(|s| s.requested_chunks == 0)
    {
        let stage_end = if staged_s { layout.dh_f32_off } else { layout.s_off };
        let stage_span = stage_end.saturating_sub(layout.g_off);
        let persistent_bytes = layout.total_bytes.saturating_sub(stage_end);
        let smem_cta_tier = |bytes| facts.shared_residency(THREADS, bytes);
        let base_tier = smem_cta_tier(plan.smem_bytes);
        let needed_tier = base_tier.min(blocks.div_ceil(u64::from(facts.multiprocessors)).max(1) as u32);
        if stage_span > 0
            && stage_span == plan.smem_bytes.saturating_sub(layout.total_bytes)
            && let Some(base_grid) = super::state_grid(
                facts,
                plan.threads_per_block,
                plan.smem_bytes,
                plan.tmem_columns,
                blocks,
                (req.key_dim, bv, 32),
            )
        {
            for cand_stages in (3..=4u32).rev() {
                let ring_off = layout.g_off.saturating_add(persistent_bytes);
                let cand_smem = ring_off.saturating_add(stage_span.saturating_mul(cand_stages));
                if cand_smem <= facts.max_smem_bytes
                    && smem_cta_tier(cand_smem) >= needed_tier
                    && let Some(cand_grid) = super::state_grid(
                        facts,
                        plan.threads_per_block,
                        cand_smem,
                        plan.tmem_columns,
                        blocks,
                        (req.key_dim, bv, 32),
                    )
                    && cand_grid.waves <= base_grid.waves
                    && cand_grid.work <= base_grid.work
                {
                    if !staged_s {
                        layout.s_off -= stage_span;
                    }
                    layout.dh_f32_off -= stage_span;
                    layout.dh_16_off -= stage_span;
                    if let Some((hi, lo)) = split_tiles.as_mut() {
                        *hi -= stage_span;
                        *lo -= stage_span;
                    }
                    layout.g_off += persistent_bytes;
                    layout.q_off += persistent_bytes;
                    layout.k_off += persistent_bytes;
                    layout.do_off += persistent_bytes;
                    if staged_w {
                        layout.w_off += persistent_bytes;
                    } else {
                        layout.w_off = layout.s_off;
                    }
                    if staged_s {
                        layout.s_off += persistent_bytes;
                    }
                    layout.total_bytes = layout.g_off + stage_span;
                    plan.stages = cand_stages;
                    plan.smem_bytes = cand_smem;
                    break;
                }
            }
        }
    }
    let v_fastest = ChunkRecurrenceBwdSpec::dq_dh_v_fastest_req(req);
    Ok((layout, DqDhExtra { staged_w, staged_s, split_tiles, g_in_header, v_fastest, striped }))
}

/// Selects the optimal `ChunkBwdDqDh` value block and layout using the exact promoted SMEM footprint
/// shared between `select_recurrence_tile` (`spec = None`) and `plan_chunk_bwd_dq_dh_internal`.
pub(super) fn select_dq_dh_tile(
    spec: Option<ChunkRecurrenceBwdSpec>,
    req: RecurrencePlanRequest,
    facts: NvidiaTargetFacts,
) -> Result<(RecurrenceLaunchPlan, ChunkBwdSmemLayout, DqDhExtra), RecurrencePlanError> {
    let terminal_g = spec.is_some_and(|s| s.terminal_gate());
    let pick_mode = |striped: bool| -> Result<(RecurrenceLaunchPlan, ChunkBwdSmemLayout, DqDhExtra), RecurrencePlanError> {
        let build = |cand_req: RecurrencePlanRequest| -> Result<(RecurrenceLaunchPlan, ChunkBwdSmemLayout, DqDhExtra), RecurrencePlanError> {
            let plan_req = if terminal_g { RecurrencePlanRequest { decay: DecayKind::PerHead, ..cand_req } } else { cand_req };
            let mut plan = plan_chunk_bwd_dq_dh(plan_req, facts, striped)?;
            let (layout, extra) = derive_dq_dh_layout(spec, cand_req, facts, &mut plan, striped)?;
            Ok((plan, layout, extra))
        };
        let first = build(req)?;
        if req.requested_value_block != 0 {
            return Ok(first);
        }
        let first_bv = first.0.value_block;
        let heads = u64::from(req.batch) * u64::from(req.num_heads);
        let alternatives = super::chunk_fwd::value_blocks(req)
            .filter(|&bv| bv != first_bv)
            .filter_map(|bv| build(RecurrencePlanRequest { requested_value_block: bv, ..req }).ok());
        std::iter::once(first)
            .chain(alternatives)
            .filter_map(|(plan, layout, extra)| {
                let bv = plan.value_block;
                let blocks = heads * u64::from(req.value_dim / bv);
                let grid = super::state_grid(
                    facts, plan.threads_per_block, plan.smem_bytes, plan.tmem_columns, blocks, (req.key_dim, bv, 32),
                )?;
                Some((grid.work, plan, layout, extra))
            })
            .min_by_key(|&(cost, plan, _, _)| (cost, std::cmp::Reverse(plan.value_block)))
            .map(|(_, plan, layout, extra)| (plan, layout, extra))
            .ok_or(RecurrencePlanError::SmemBudgetExceeded)
    };
    match pick_mode(false) {
        Err(RecurrencePlanError::SmemBudgetExceeded)
            if matches!(req.dtype, MmaDType::Tf32)
                && !matches!(req.decay, DecayKind::PerKeyDim)
                && req.key_dim > CHUNK =>
        {
            pick_mode(true)
        }
        other => other,
    }
}

fn plan_chunk_bwd_dq_dh_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkBwdSmemLayout, DqDhExtra), RecurrencePlanError> {
    let facts = super::chunk_facts(facts)?;
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(spec.req.kind, RecurrenceKernelKind::ChunkBwdDqDh) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.options_taken() {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.dtype_pair_ok() {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !spec.grouped() || !spec.chunks_cover() {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let req = spec.req;
    let (plan, layout, extra) = select_dq_dh_tile(Some(spec), req, facts)?;
    let c = plan.chunk_size; // 64
    let dk = req.key_dim;
    let dk_pad = align_up(dk, 64);
    let dv = req.value_dim;
    let bv = plan.value_block;
    let threads = plan.threads_per_block; // 128
    let smem_bytes = plan.smem_bytes;
    let DqDhExtra { staged_w, staged_s, split_tiles, g_in_header, v_fastest, striped } = extra;

    let spec_key = format!(
        "rime_rec_cbwd_dqdh_{}_{}_{}_c{}_dk{}_dv{}_bv{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        c,
        dk,
        dv,
        bv,
        if plan.stages > 2 { format!("_s{}", plan.stages) } else { String::new() },
        if striped { "_sk" } else { "" },
        if layout.g_off == 0 { "_nh" } else { "" },
        if !g_in_header && layout.q_off == layout.g_off + 256 { "_cg" } else { "" },
        if g_in_header { "_gh" } else { "" },
        if spec.split_head_gate() && !striped && 2 * bv <= c && split_tiles.is_none() { "_nst" } else { "" },
        table_tag(spec),
        spec.readout.tag(),
        spec.tape_tag(),
        if spec.mixed_whole() { "_whole" } else { "" },
        if spec.wide { "_wide" } else { "" },
        if spec.score_tape { "_scores" } else { "" },
        if spec.key_tape { "_kg" } else { "" },
        if spec.query_tape { "_qg" } else { "" },
        if spec.step_exponents { "_se" } else { "" },
        if req.has_state_out { "_dhf" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        spec.target_sm,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_cbwd_dqdh_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let (hv, hk) = (req.num_heads, spec.key_heads());
    let uses_tma = !extra.striped && uses_chunk_tma(facts.family, spec);
    let tok_tma_dt = mma_dtype_to_tma_dtype(req.dtype);
    let mut abi = super::KernelAbiBuilder::default();
    let mut push_maybe_tma = |name: &str, buf: FormalBufferSpec, tma: Option<(u32, TmaDataType, u32)>| -> Result<u8, RecurrencePlanError> {
        let idx = abi.arg_specs.len() as u8;
        if uses_tma && let Some((cols, dt, elem_bytes)) = tma {
            let p_idx = abi.params.len() as u8;
            abi.params.push(tmap_param(name));
            abi.param_roles.push(FormalParamRole::TmaInput(idx));
            abi.scalar_rules.push(ScalarParamRule::Any);
            abi.arg_specs.push(buf);
            push_head_tma(&mut abi.tma_expectations, p_idx, c, cols, dt, elem_bytes)?;
            Ok(idx)
        } else {
            Ok(abi.push_device_arg(name, buf))
        }
    };
    push_maybe_tma("p_q", leading_operand(io_mask, hk, dk), Some((dk_pad, tok_tma_dt, 2)))?;
    push_maybe_tma("p_k", token_operand(io_mask, hk, dk), Some((dk_pad, tok_tma_dt, 2)))?;
    push_maybe_tma("p_do", token_operand(io_mask, hv, dv), Some((bv, tok_tma_dt, 2)))?;

    let mut dhf_arg_idx: Option<u8> = None;
    let terminal_g = spec.terminal_gate();
    for (name, arg, tma) in [
        req.delta_rule.then(|| ("p_w", token_operand(io_mask, hv, dk), Some((dk_pad, tok_tma_dt, 2u32)))),
        decay_operand(req.decay, hv, dk).map(|g| {
            let tma = (matches!(req.decay, DecayKind::PerKeyDim) && !terminal_g).then_some((dk, TmaDataType::Float32, 4u32));
            ("p_g", g, tma)
        }),
        req.has_state_out.then(|| ("p_dh_final", head_state(hv, dk, dv), None)),
        spec.score_tape.then(|| ("p_scores", token_output(io_mask, hv, c, spec.mixed_whole()), Some((c, tok_tma_dt, 2u32)))),
    ]
    .into_iter()
    .flatten()
    {
        let idx = push_maybe_tma(name, arg, tma)?;
        if name == "p_dh_final" {
            dhf_arg_idx = Some(idx);
        }
    }
    push_table_role(spec, &mut abi.params, &mut abi.arg_specs, &mut abi.param_roles, &mut abi.scalar_rules);

    let ChunkSlots { given, held, entries, .. } = spec.slots;
    let entering = if spec.slots.forked() { slot_states(hv, dk, dv, given) } else { head_state(hv, dk, dv) };
    abi.push_ret("p_dh_chunks", chunk_states(spec, dv));
    abi.push_ret("p_dh0", entering);
    abi.push_ret("p_dv_new", token_output(io_mask, hv, dv, spec.wide));
    if held > 0 {
        abi.push_ret("p_dheld", slot_states(hv, dk, dv, held));
    }
    if entries > 0 {
        abi.push_ret("p_dentries", slot_states(hv, dk, dv, entries));
    }
    abi.push_scalar_u32("p_batch", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    abi.push_scalar_u32("p_seq", ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    if let Some(arg_index) = dhf_arg_idx.filter(|_| !spec.slots.forked()) {
        abi.alias(arg_index, 1, false);
    }
    let grid_rules = if v_fastest {
        [GridDimRule::Fixed(dv / bv), value_head_rows(hv), GridDimRule::Fixed(1)]
    } else {
        [value_head_rows(hv), GridDimRule::Fixed(dv / bv), GridDimRule::Fixed(1)]
    };
    let (params, formal_abi) = abi.build_abi(threads, grid_rules, smem_bytes);

    let planned = finalize_chunk_plan(
        spec,
        plan,
        facts,
        (bv.min(64), plan.stages, smem_bytes, plan.tmem_columns, threads, uses_tma),
        (kernel_name, params, formal_abi),
    )?;
    Ok((planned, layout, DqDhExtra { staged_w, staged_s, split_tiles, g_in_header, v_fastest, striped }))
}

pub(super) fn finalize_chunk_plan(
    spec: ChunkRecurrenceBwdSpec,
    plan: RecurrenceLaunchPlan,
    facts: NvidiaTargetFacts,
    (tile_n, stages, smem_bytes, tmem_columns, threads_per_block, uses_tma): (u32, u32, u32, u32, u32, bool),
    (kernel_name, params, formal_abi): (String, Vec<PtxParam>, crate::codegen::abi::FormalKernelAbi),
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    let req = spec.req;
    let isa_plan = legalize_recurrence_request(
        IsaRequest {
            target_sm: spec.target_sm,
            mma_dtype: req.dtype,
            tile_m: 64,
            tile_n,
            tile_k: req.dtype.mma_sync_k(),
            stages,
            smem_bytes,
            tmem_columns,
            threads_per_block,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_tma,
            uses_mma: spec.uses_tensor_cores(),
            uses_cta_group_2: false,
            uses_clc: false,
            uses_pdl: req.uses_pdl,
        },
        facts,
    )?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns,
        threads_per_block,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Plans `ChunkBwdDqDh` under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_recurrence_chunk_bwd_dq_dh_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_bwd_dq_dh_internal(spec, facts).map(|(planned, _, _)| planned)
}

/// Emits `ChunkBwdDqDh` under explicit [`NvidiaTargetFacts`].
pub fn emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    emit_scaled_query_adjoint(spec, facts, 1.0)
}

/// Emit the carry with a query scale applied at the head-wide decay, before narrowing.
pub fn emit_scaled_query_adjoint(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
    query_scale: f32,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let split_query = spec.split_head_gate();
    if !split_query && query_scale != 1.0 {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily.into());
    }
    let (planned, layout, extra) = plan_chunk_bwd_dq_dh_internal(spec, facts)?;
    let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let (req, family) = (spec.req, plan.family);
    let (hv, hk) = (req.num_heads, spec.key_heads());
    let (eb, eb_shift, mut core_matrix) = chunk_layout_elem(family, spec);
    let striped_dk = extra.striped;
    let g_in_header = extra.g_in_header;
    let async_mma = chunk_uses_async_mma(family, spec);
    let uses_tma = !striped_dk && uses_chunk_tma(family, spec);
    if striped_dk && family != ProductPath::Wgmma {
        core_matrix = false;
    }
    let (c, dk, dv, bv) = (plan.chunk_size, req.key_dim, req.value_dim, plan.value_block);
    let dk_pad = align_up(dk, 64);
    // The blocked keywise contraction writes its scores to a tile of its own.
    let by_threads = matches!(req.decay, DecayKind::PerKeyDim);
    let terminal_g = spec.terminal_gate();
    let scores = MatrixResult::Carry(query_scale);
    let gram = if (by_threads && !terminal_g) || extra.staged_s { "%r_s_addr" } else { "%r_q_addr" };
    let late_do = layout.do_off == layout.w_off;
    let staged_w = extra.staged_w;
    let staged_s = extra.staged_s;
    let split_tiles = extra.split_tiles;
    let decays = !matches!(req.decay, DecayKind::None);
    let documents = documents_within(spec);
    // The walk scales the adjoint as it saves it and the chunk's
    // query and key after forming the local scores.
    let scaled = decays || documents;
    // The operands of a chunk lie together from `g_off` to `s_off`. The first stage is followed by the buffers of
    // the chunk being worked on, and the second comes after those.
    let ring = StepRing {
        stages: plan.stages,
        stage_stride: layout.total_bytes - layout.g_off,
        steps: "%r_NC",
        smem: "%r_ring",
        refills: spec.refills(plan.stages),
    };
    let dh_f32_off = layout.dh_f32_off;
    let dh_16_off = layout.dh_16_off;

    let pack_op = gram::pack_instruction(req.dtype);
    let has_delayed = late_do || (req.delta_rule && !staged_w) || (spec.score_tape && !staged_s);
    let mut body = Vec::<Line>::with_capacity(960);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if !uses_tma {
        emit_load_global_ptrs(&mut body, &[("%rd_q", "p_q"), ("%rd_k", "p_k"), ("%rd_do", "p_do")]);
        if req.delta_rule {
            emit_load_global_ptr(&mut body, "%rd_w", "p_w");
        }
        if spec.score_tape {
            emit_load_global_ptr(&mut body, "%rd_scores", "p_scores");
        }
    }
    let (forked, given, held) = (spec.slots.forked(), spec.slots.given, spec.slots.held);
    let slot_tables = ("%rd_dh0", if held > 0 { "%rd_held" } else { "%rd_dh0" });
    let entered = spec.slots.entries > 0;
    for (flag, reg, param) in [
        (matches!(req.decay, DecayKind::PerHead) || (!uses_tma && by_threads) || terminal_g, "%rd_g", "p_g"),
        (req.has_state_out, "%rd_dhf", "p_dh_final"),
        (forked, "%rd_dh0", "p_dh0"),
        (held > 0, "%rd_held", "p_dheld"),
        (entered, "%rd_entries", "p_dentries"),
    ] {
        if flag {
            emit_load_global_ptr(&mut body, reg, param);
        }
    }
    emit_chunk_tid_prologue(&mut body, spec, c);
    let axes = if extra.v_fastest { [ins::Axis::Y, ins::Axis::X] } else { [ins::Axis::X, ins::Axis::Y] };
    super::emit_value_stripe(&mut body, axes, bv);
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_voff"), imm(dv.into())]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    // Each non-TMA operand advanced to the head the CTA reads: the queries' and keys' its key head.
    let io_eb = spec.io_dtype.element_bytes();
    let mut columns: Vec<(&str, &str, u64)> = Vec::new();
    let (dk_b, dv_b) = (u64::from(dk) * u64::from(io_eb), u64::from(dv) * u64::from(io_eb));
    if !uses_tma {
        columns.extend([("%rd_q", "%r_hk", dk_b), ("%rd_k", "%r_hk", dk_b), ("%rd_do", "%r_h", dv_b)]);
        if spec.score_tape {
            columns.push(("%rd_scores", "%r_h", u64::from(c) * u64::from(eb)));
        }
        if req.delta_rule {
            columns.push(("%rd_w", "%r_h", dk_b));
        }
    }
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => columns.push(("%rd_g", "%r_h", 4)),
        DecayKind::PerKeyDim if !uses_tma || terminal_g => columns.push(("%rd_g", "%r_h", u64::from(dk) * 4)),
        DecayKind::PerKeyDim => {}
    }
    let wide_dvn = spec.wide || io_eb == 4;
    let dvn_eb: u32 = if wide_dvn { 4 } else { 2 };
    emit_heads(&mut body, spec, &columns);

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_cbwd".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    if uses_tma {
        body.emit(Line::scalar(Alu::MovU32, "%r_bars", [vreg_op("%r_smem_base")]));
        if has_delayed {
            body.emit(Line::scalar(Alu::AddU32, "%r_dbar", [vreg_op("%r_bars"), imm((plan.stages * 8) as u64)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_dpar", [imm(0)]));
        }
        emit_mbar_init(&mut body, "%r_bars", plan.stages + u32::from(has_delayed));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_ring", [vreg_op("%r_smem_base"), imm(layout.g_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_s_addr", [vreg_op("%r_smem_base"), imm(layout.s_off as u64)]));
    if striped_dk {
        body.emit(Line::scalar(Alu::AddU32, "%r_q_addr", [vreg_op("%r_smem_base"), imm(layout.q_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_k_addr", [vreg_op("%r_smem_base"), imm(layout.k_off as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_carry_addr", [vreg_op("%r_smem_base"), imm(dh_f32_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dh16_addr", [vreg_op("%r_smem_base"), imm(dh_16_off as u64)]));
    if let Some((hi_off, lo_off)) = split_tiles {
        body.emit(Line::scalar(Alu::AddU32, "%r_do_hi_addr", [vreg_op("%r_smem_base"), imm(hi_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_do_lo_addr", [vreg_op("%r_smem_base"), imm(lo_off as u64)]));
    }

    emit_non_bw_lane_setup(&mut body);

    // Initialize `smem_dh_f32[dk_pad, bv]` from `p_dh_final[bh, :, v_off..]` or `0.0`.
    // Keep `p_dh0` / `%rd_dh0_h`, `p_dh_chunks` / `%rd_dhc_c`, and `p_dv_new` / `%rd_dvn_c` out
    // of uniform-register live ranges across the chunk mainloop so Blackwell stays at 0 UR spills.
    let tape_bytes = spec.tape_dtype().element_bytes();
    if req.has_state_out || forked || entered {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_voff_f32", [vreg_op("%r_voff"), imm(4)]));
    }
    if req.has_state_out {
        emit_wide_index_bytes(&mut body, "%rd_dh_bh", "%r_bh", state_head_bytes(dk, dv, 4));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhf_h", [vreg_op("%rd_dhf"), vreg_op("%rd_dh_bh")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhf_h", [vreg_op("%rd_dhf_h"), vreg_op("%rd_voff_f32")]));
    }
    let threads = plan.threads_per_block;
    let carry = Carry { family, core_matrix, padded: dk_pad, values: bv, registers: dh_f32_off == dh_16_off };
    carry.state(&mut body, "INIT_DH", Access::Write, |body, values, _| {
        for value in values {
            body.emit(Line::scalar(Alu::MovF32, value, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        if req.has_state_out {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(dk as u64)]));
            emit_block_element(body, "%rd_dhf_h", dv, 4);
            body.emit(Line::guarded("%p_in", false, Typed::read(ins::Space::Global, PtxTy::F32, "%rd_ptr", values)));
        }
    });
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    if forked {
        // Each slot's gradient block zero, its documents' adding to it.
        body.emit(Line::scalar(Alu::MovU32, "%r_fstore", [imm(0)]));
        body.emit(Line::Label("L_SLOTS_ZERO".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_enter", [vreg_op("%r_fstore"), imm((given + held) as u64)]));
        body.emit(Line::guarded("%p_enter", false, Typed::Bra { target: "L_SLOTS_ZEROED".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_fload", [vreg_op("%r_fstore"), imm(1)]));
        emit_slot_block(&mut body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff_f32");
        emit_each_element(&mut body, dk, bv, threads, "SLOT_ZERO", |body| {
            emit_slot_element(body, dv);
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%rd_ptr") }));
        });
        body.emit(Line::scalar(Alu::AddU32, "%r_fstore", [vreg_op("%r_fstore"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_SLOTS_ZERO".into() }));
        body.emit(Line::Label("L_SLOTS_ZEROED".into()));
    }
    if entered {
        // Each document's entry write's gradient zero, its first chunk writing it: a document entering no chunk
        // takes none.
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_entry", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_fentry", [imm(0)]));
        body.emit(Line::Label("L_ENTRIES_ZERO".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_fentry"), imm(spec.slots.entries as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ENTRIES_ZEROED".into() }));
        emit_entry_block(&mut body, spec, (hv, dk, dv), "%rd_voff_f32");
        emit_each_element(&mut body, dk_pad, bv, threads, "ENTRY_ZERO", |body| {
            emit_entry_element(body, (dk, dv));
            body.emit(Line::guarded("%p_entered", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%rd_ptr") }));
        });
        body.emit(Line::scalar(Alu::AddU32, "%r_fentry", [vreg_op("%r_fentry"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_ENTRIES_ZERO".into() }));
        body.emit(Line::Label("L_ENTRIES_ZEROED".into()));
    }

    // Step `step` walks chunk `NC - 1 - step`, from the last to the first, as the state's gradient does.
    let reversed = |body: &mut Vec<Line>, step: &str, chunk: &str| {
        body.emit(Line::scalar(Alu::SubU32, chunk, [vreg_op("%r_NC"), vreg_op(step)]));
        body.emit(Line::scalar(Alu::SubU32, chunk, [vreg_op(chunk), imm(1)]));
    };
    // Copies the operands of a chunk (`emit_load_chunk`: its tokens `%r_valid_ld`, fewer than `C` in a tail, and
    // its last): `Q_c`, `K_c` and `W_c` of `[C, dk_pad]`, `dO_c[C, bv]` and `g_c`.
    let sync_ring = !uses_tma && spec.mixed_whole() && plan.stages == 1;
    // With one reused stage a scalar copy cannot be in flight across
    // the delayed matrix loads. Feed it directly to the same shared tile.
    let async_scalar = !spec.step_exponents && (!has_delayed || plan.stages > 1);
    let copies = if sync_ring {
        Copies::Sync
    } else if !uses_tma {
        Copies::CpAsync { tensor_cores: core_matrix }
    } else if matches!(req.decay, DecayKind::PerHead) || terminal_g {
        Copies::TmaWithScalar { bars: "%r_bars", bar: "%r_fbar", async_scalar }
    } else {
        Copies::Tma { bars: "%r_bars", bar: "%r_fbar" }
    };
    // Overlap coalesced `dH_chunks` global stores (`537 MB`) AFTER `emit_shared_ring` releases the
    // ring slot and issues the next chunk's TMA load whenever `%r_dh16_addr` stays untouched across
    // `step()` (`staged_w || !req.delta_rule`) and `TmaWithScalar` guarantees `bar.sync 0` before
    // the next chunk's `carry.publish`.
    let defer_dh_store = matches!(copies, Copies::TmaWithScalar { .. })
        && spec.requested_chunks == 0
        && !forked
        && !striped_dk
        && carry.coalesces_tape(spec)
        && (staged_w || !req.delta_rule);
    let load = |body: &mut Vec<Line>, step: &str, suffix: &str| {
        reversed(body, step, "%r_load");
        let load_per_head_g = |body: &mut Vec<Line>, async_copy: bool| {
            if g_in_header {
                body.emit(Line::scalar(Alu::ShlB32, "%r_load_dst", [vreg_op("%r_stage"), imm(8)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_load_dst"), imm(256)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_smem_base"), vreg_op("%r_load_dst")]));
                emit_ring_scalar_row_dst(
                    body, c, "%rd_g", token_stride(hv, 1) * 4, "GPH", suffix, spec.step_exponents, async_copy,
                );
            } else {
                emit_ring_scalar_row(
                    body, c, "%rd_g", 0, token_stride(hv, 1) * 4, "GPH", suffix, spec.step_exponents, async_copy,
                );
            }
        };
        let scalar_g = matches!(req.decay, DecayKind::PerHead) || terminal_g;
        if uses_tma {
            if scalar_g {
                emit_load_chunk(body, spec, c, "%r_load", "%rd_load");
                if terminal_g {
                    body.emit(Line::scalar(Alu::MovU32, "%r_load_dst", [vreg_op("%r_sbase")]));
                    emit_terminal_g_row(body, dk, hv, async_scalar, suffix);
                } else {
                    load_per_head_g(body, async_scalar);
                }
            }
            let issue_tma = |body: &mut Vec<Line>| {
                body.emit(Line::scalar(Alu::ShlB32, "%r_tma_row0", [vreg_op("%r_load"), imm(6)]));
                let tx_bytes = c * (if by_threads && !terminal_g { dk * 4 } else { 0 }
                    + 2 * dk_pad * 2
                    + if !late_do { bv * 2 } else { 0 }
                    + if staged_w { dk_pad * 2 } else { 0 }
                    + if staged_s { c * 2 } else { 0 });
                emit_mbar_expect_tx(body, "%r_fbar", tx_bytes);
                if by_threads && !terminal_g {
                    emit_tma_4d_load(body, MmaDType::Tf32, dk, "%r_sbase", "p_g", None, "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
                }
                for (off, param, cols, col_base, head) in [
                    (layout.q_off, "p_q", dk_pad, None, "%r_hk"),
                    (layout.k_off, "p_k", dk_pad, None, "%r_hk"),
                ] {
                    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm((off - layout.g_off) as u64)]));
                    emit_tma_4d_load(body, req.dtype, cols, "%r_load_dst", param, col_base, head, "%r_tma_row0", "%r_b", "%r_fbar");
                }
                if !late_do {
                    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm((layout.do_off - layout.g_off) as u64)]));
                    emit_tma_4d_load(body, req.dtype, bv, "%r_load_dst", "p_do", Some("%r_voff"), "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
                }
                if staged_w {
                    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm((layout.w_off - layout.g_off) as u64)]));
                    emit_tma_4d_load(body, req.dtype, dk_pad, "%r_load_dst", "p_w", None, "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
                }
                if staged_s {
                    body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm((layout.s_off - layout.g_off) as u64)]));
                    emit_tma_4d_load(body, req.dtype, c, "%r_load_dst", "p_scores", None, "%r_h", "%r_tma_row0", "%r_b", "%r_fbar");
                }
            };
            if scalar_g {
                emit_elected_tma_issue(body, "%p_tma", &format!("L_TMA_LD_{suffix}"), false, issue_tma);
            } else {
                issue_tma(body);
            }
            return;
        }
        emit_load_chunk(body, spec, c, "%r_load", "%rd_load");
        if terminal_g {
            body.emit(Line::scalar(Alu::MovU32, "%r_load_dst", [vreg_op("%r_sbase")]));
            emit_terminal_g_row(body, dk, hv, !sync_ring, suffix);
        } else if matches!(req.decay, DecayKind::PerHead) {
            load_per_head_g(body, !sync_ring);
        }
        // Each copy's rows: its bytes read, its shared row's bytes and the bytes between its tokens' rows (a head's
        // of every head, `token_stride`, in 64 bits).
        let copy = |body: &mut Vec<Line>, src: &str, off: u32, row: (u32, u32, u64), core: bool, tail: Tail, tag: &str| {
            let (row_bytes, smem_row_bytes, stride_bytes) = row;
            body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm((off - layout.g_off) as u64)]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load"), imm(stride_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op(src)]));
            emit_copy_rows(
                body, "%rd_load_src", "%r_load_dst", c, row_bytes, smem_row_bytes, stride_bytes, core, tail,
                plan.threads_per_block, &format!("{tag}_{suffix}"),
            );
        };
        if matches!(req.decay, DecayKind::PerKeyDim) && !terminal_g {
            copy(body, "%rd_g", layout.g_off, (dk * 4, dk * 4, token_stride(hv, dk) * 4),
                 false, Tail::Last("%r_last_ld"), "G");
        }
        if !striped_dk {
            emit_ring_load_tokens(body, spec, core_matrix, "%rd_q", layout.q_off - layout.g_off, dk, dk_pad, token_stride(hk, dk), plan.threads_per_block, &format!("Q_{suffix}"));
            emit_ring_load_tokens(body, spec, core_matrix, "%rd_k", layout.k_off - layout.g_off, dk, dk_pad, token_stride(hk, dk), plan.threads_per_block, &format!("K_{suffix}"));
        }
        if !late_do {
            emit_ring_load_tokens(body, spec, core_matrix, "%rd_do_v", layout.do_off - layout.g_off, bv, bv, token_stride(hv, dv), plan.threads_per_block, &format!("DO_{suffix}"));
        }
        if staged_w {
            emit_ring_load_tokens(body, spec, core_matrix, "%rd_w", layout.w_off - layout.g_off, dk, dk_pad, token_stride(hv, dk), plan.threads_per_block, &format!("W_{suffix}"));
        }
        if staged_s {
            if sync_ring {
                body.emit(Line::scalar(Alu::AddU32, "%r_load_dst", [vreg_op("%r_sbase"), imm((layout.s_off - layout.g_off) as u64)]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_load"), imm(token_stride(hv, c) * 4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op("%rd_scores")]));
                emit_stage_tile(
                    body, Staged::F32, "%rd_load_src", "%r_load_dst", (c, vreg_op("%r_valid_ld")), (c, c),
                    token_stride(hv, c), false, plan.threads_per_block, &format!("SC_{suffix}"),
                );
            } else {
                copy(body, "%rd_scores", layout.s_off, (c * eb, c * eb, token_stride(hv, c) * u64::from(eb)), core_matrix, Tail::Zeros("%r_valid_ld"), "SC");
            }
        }
    };
    let coalesce_tape = carry.coalesces_tape(spec);
    let emit_dhc_c = |body: &mut Vec<Line>| {
        emit_load_global_ptr(body, "%rd_dhc", "p_dh_chunks");
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_bhc", [vreg_op("%r_bh"), vreg_op("%r_NC")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_cidx")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_bhc", [vreg_op("%rd_bhc"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_dhc_c", [vreg_op("%rd_bhc"), imm(state_head_bytes(dk, dv, tape_bytes))]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhc_c", [vreg_op("%rd_dhc"), vreg_op("%rd_dhc_c")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_voff"), imm(tape_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhc_c", [vreg_op("%rd_dhc_c"), vreg_op("%rd_tmp")]));
    };
    let emit_dvn_c = |body: &mut Vec<Line>| {
        emit_load_global_ptr(body, "%rd_dvn", "p_dv_new");
        emit_wide_index_bytes(body, "%rd_tmp", "%r_h", u64::from(dv) * u64::from(dvn_eb));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dvn", [vreg_op("%rd_dvn"), vreg_op("%rd_tmp")]));
        if uses_tma && spec.requested_chunks == 0 {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_dvn_c", [vreg_op("%r_b"), vreg_op("%r_T")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_cidx"), imm(c as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dvn_c", [vreg_op("%rd_dvn_c"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_dvn_c", [vreg_op("%rd_dvn_c"), imm(token_stride(hv, dv) * u64::from(dvn_eb))]));
        } else {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_dvn_c", [vreg_op("%rd_cidx"), imm(token_stride(hv, dv) * u64::from(dvn_eb))]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_dvn_c", [vreg_op("%rd_dvn_c"), vreg_op("%rd_dvn")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_voff"), imm(dvn_eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dvn_c", [vreg_op("%rd_dvn_c"), vreg_op("%rd_tmp")]));
    };
    let step = |body: &mut Vec<Line>| {
        if g_in_header {
            body.emit(Line::scalar(Alu::ShlB32, "%r_g_addr", [vreg_op("%r_stage"), imm(8)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_g_addr", [vreg_op("%r_g_addr"), imm(256)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_g_addr", [vreg_op("%r_smem_base"), vreg_op("%r_g_addr")]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_g_addr", [vreg_op("%r_sbase")]));
        }
        let offset = if late_do { 0 } else { layout.do_off - layout.g_off };
        body.emit(Line::scalar(Alu::AddU32, "%r_do_addr", [vreg_op("%r_sbase"), imm(offset.into())]));
        if !striped_dk {
            body.emit(Line::scalar(Alu::AddU32, "%r_q_addr", [vreg_op("%r_sbase"), imm((layout.q_off - layout.g_off) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_k_addr", [vreg_op("%r_sbase"), imm((layout.k_off - layout.g_off) as u64)]));
        }
        if staged_s {
            body.emit(Line::scalar(Alu::AddU32, "%r_s_addr", [vreg_op("%r_sbase"), imm((layout.s_off - layout.g_off) as u64)]));
        }
        reversed(body, "%r_kidx", "%r_cidx");
        // The chunk's tokens: a tail's rows past them store nothing; a table's chunk of none (past its row's last)
        // leaves the state's gradient as it is, its slice of the tape zero (step 1).
        emit_chunk_span(body, spec, c, "%r_cidx", "%r_valid", "%rd_cidx");
        if uses_tma && by_threads && !terminal_g {
            emit_g_tma_tail_fixup(body, dk, threads, async_mma, "CBD");
        }
        if spec.requested_chunks > 0 {
            // A gap in the table has no token span. It only owns a zero slice
            // of the adjoint tape, not a second copy of the live carry.
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_in", [vreg_op("%r_valid"), imm(0)]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_PRESENT".into() }));
            emit_dhc_c(body);
            body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            // A quad's four zeros take as many 32-bit words as an element has bytes.
            let words = &["%f_tmp"; 4][..tape_bytes as usize];
            emit_each_quad(body, dk, bv, threads, "EMPTY_CHUNK", |body| {
                emit_block_element(body, "%rd_dhc_c", dv, tape_bytes);
                body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", words)));
            });
            body.emit(Line::instruction(Typed::Bra { target: "L_CHUNK_SKIP".into() }));
            body.emit(Line::Label("L_PRESENT".into()));
            emit_chunk_starts(body, spec, "%r_cidx");
        }
        if forked {
            // The chunk's forks entry, read once: the slot its document entered (`%r_fload`, its gradient added at
            // the chunk's end) and the held slot it leaves (`%r_fstore`).
            emit_fork_entry(body, spec, "%r_cidx");
        }
        if held > 0 {
            // A storing document's last chunk: its final's gradient the held slot's, every later document entering
            // it walked already.
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_left", [vreg_op("%r_fstore"), imm(0)]));
            body.emit(Line::guarded("%p_left", true, Typed::Bra { target: "L_HELD_TAKEN".into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_fheld", [vreg_op("%r_fstore"), imm(given as u64)]));
            emit_slot_block(body, spec, (hv, dk, dv), "%r_fheld", slot_tables, "%rd_voff_f32");
            carry.pairs(body, "HELD_TAKE", Access::Update, |body, a, b| {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(dk as u64)]));
                emit_slot_element(body, dv);
                body.emit(Line::guarded("%p_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_slot".into(), "%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: ins::Reg::from(&a[..]), srcs: vec![vreg_op(&a), vreg_op("%f_slot")] }));
                body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: ins::Reg::from(&b[..]), srcs: vec![vreg_op(&b), vreg_op("%f_tmp")] }));
            });
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::Label("L_HELD_TAKEN".into()));
        }

        emit_prepare_step_exponents(body, spec, true, true);
        if !coalesce_tape {
            emit_dhc_c(body);
        }
        carry.publish(body, spec, false);

        // The query, key and carry have read their last exponents. A one-stage walk
        // can use those bytes for dO. Each delayed copy reads this chunk's token span.
        let delayed = |body: &mut Vec<Line>, staged: Staged, source: &str, tmap: &str, dest: &str, heads_cnt: u32,
                       width: u32, columns: (u32, u32), start: u32, col_reg: Option<&str>, tag: &str| {
            if uses_tma {
                // Order any prior generic-proxy SMEM reads/writes (`ldmatrix`, `ld.shared`, `st.shared`)
                // across all warps before async-proxy TMA overwrites `dest`, regardless of carry placement.
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                let smem_cols = columns.1;
                emit_elected_tma_issue(body, "%p_tma", &format!("L_DTMA_{tag}"), false, |body| {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_tma_row0", [vreg_op("%r_cidx"), imm(6)]));
                    emit_mbar_expect_tx(body, "%r_dbar", c * smem_cols * eb);
                    let col_base = match (col_reg, start) {
                        (Some(r), _) => Some(r),
                        (None, 0) => None,
                        (None, s) => {
                            body.emit(Line::scalar(Alu::MovU32, "%r_tma_c0", [imm(s as u64)]));
                            Some("%r_tma_c0")
                        }
                    };
                    emit_tma_4d_load(body, req.dtype, smem_cols, dest, tmap, col_base, "%r_h", "%r_tma_row0", "%r_b", "%r_dbar");
                });
                emit_mbar_wait(body, "%r_dbar", crate::codegen::inst::register("%r_dpar"), &format!("L_DW_{tag}"));
                body.emit(Line::scalar(Alu::XorB32, "%r_dpar", [vreg_op("%r_dpar"), imm(1)]));
                return;
            }
            let src_eb = if matches!(staged, Staged::Widened(_)) { io_eb } else { eb };
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_load_src", [vreg_op("%rd_cidx"), imm(token_stride(heads_cnt, width) * u64::from(src_eb))]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), vreg_op(source)]));
            if start != 0 {
                body.emit(Line::scalar(Alu::AddU64, "%rd_load_src", [vreg_op("%rd_load_src"), imm((start * src_eb) as u64)]));
            }
            emit_stage_tile(
                body, staged, "%rd_load_src", dest, (c, vreg_op("%r_valid")), columns,
                token_stride(heads_cnt, width), core_matrix, threads, tag,
            );
            if async_mma {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        };
        let tok_staged = Staged::spec_tokens(spec);
        let score_staged = Staged::tokens(req.dtype);
        let scale_q_tile = |body: &mut Vec<Line>, width: u32, pitch: u32| {
            emit_scale_query_tile(body, spec, core_matrix, width, pitch, "%f_qv", "%f_kv");
        };
        let store_dvn_slice = |body: &mut Vec<Line>, nt: u32, bv_off: u32, is_last: bool| {
            let acc = slice_acc_prefix(family, req.dtype, nt);
            if req.delta_rule || (!wide_dvn && eb == 2) {
                // Every warp has read this slice of `dO_c` before it is replaced.
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            for g in 0..(nt / 8) {
                let r0 = g * 4;
                for (ri, row_r) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                    let f = r0 + ri * 2;
                    body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((bv_off + g * 8) as u64)]));
                    if wide_dvn {
                        emit_row_address(body, "%rd_dvn_c", row_r, token_stride(hv, dv) * 4, "%r_dc", 4);
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op(&row_r), vreg_op("%r_valid")]));
                        body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("{acc}{f}")), vreg_op(&format!("{acc}{}", f + 1))], addr: ins::Addr::from("%rd_ptr") }));
                    }
                    if eb == 4 {
                        if !wide_dvn {
                            let io_pack = gram::pack_instruction(spec.io_dtype.to_mma_dtype());
                            body.emit(Line::scalar(io_pack, "%r_pk0", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                            emit_row_address(body, "%rd_dvn_c", row_r, token_stride(hv, dv) * 2, "%r_dc", 2);
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op(&row_r), vreg_op("%r_valid")]));
                            body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%rd_ptr") }));
                        }
                        if req.delta_rule {
                            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(2)]));
                            emit_tile_addr(body, core_matrix, "%r_do_addr", row_r, "%r_lcb", c, bv * 4);
                            if carry.direct() {
                                body.emit(Line::scalar(Alu::NegF32, &format!("{acc}{f}"), [vreg_op(&format!("{acc}{f}"))]));
                                body.emit(Line::scalar(Alu::NegF32, &format!("{acc}{}", f + 1), [vreg_op(&format!("{acc}{}", f + 1))]));
                            }
                            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("{acc}{f}")), vreg_op(&format!("{acc}{}", f + 1))], addr: ins::Addr::from("%r_saddr") }));
                        }
                    } else if !wide_dvn || req.delta_rule {
                        body.emit(Line::scalar(pack_op, "%r_pk0", [vreg_op(&format!("{acc}{}", f + 1)), vreg_op(&format!("{acc}{f}"))]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                        emit_tile_addr(body, core_matrix, "%r_do_addr", row_r, "%r_lcb", c, bv * 2);
                        if req.delta_rule && carry.direct() {
                            body.emit(Line::scalar(Alu::XorB32, "%r_pk0", [vreg_op("%r_pk0"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
                        }
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
            }
            if is_last && async_mma && req.delta_rule {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        };
        let store_gram_tile = |body: &mut Vec<Line>| {
            for g in 0..c / 8 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(eb_shift as u64)]));
                for (ri, row) in ["%r_row0", "%r_row1"].into_iter().enumerate() {
                    let pair = 2 * g + ri as u32;
                    emit_tile_addr(body, core_matrix, "%r_q_addr", row, "%r_lcb", c, c * eb);
                    if eb == 4 {
                        let lo = 2 * pair;
                        let pair = [lo, lo + 1].map(|i| format!("{}{i}", GRAM.registers()));
                        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &pair)));
                    } else {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op(&format!("%b_gram{pair}"))], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
            }
            if async_mma {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        };
        if striped_dk {
            // Single-pass 64-key streamed walk (fits `Dk=256, fp32` in 54 KiB SMEM on 99 KiB GPUs
            // without reloading `Q`/`K` from HBM): each 64-key stripe updates `S`, `K @ dH`, and `dH`.
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            if late_do {
                delayed(body, tok_staged, "%rd_do_v", "p_do", "%r_do_addr", hv, dv, (bv, bv), 0, Some("%r_voff"), "DO");
            }
            if scaled {
                emit_write_scales(body, spec);
            }
            let kdh_target = if carry.direct() { SLICE } else { Accumulators::Scratch };
            for d0 in (0..dk_pad).step_by(c as usize) {
                let cols = (dk - d0).min(c);
                delayed(body, tok_staged, "%rd_q", "p_q", "%r_q_addr", hk, dk, (cols, c), d0, None, &format!("QS_{d0}"));
                delayed(body, tok_staged, "%rd_k", "p_k", "%r_k_addr", hk, dk, (cols, c), d0, None, &format!("KS_{d0}"));
                if !spec.score_tape {
                    emit_chunk_product(
                        body, (family, core_matrix), GRAM, req.dtype, req.accurate, c, c,
                        "%r_q_addr", 0, c, c * eb, false,
                        "%r_k_addr", 0, c, c * eb, RightOperand::KMajor,
                        d0 > 0, false,
                    );
                }
                emit_chunk_product(
                    body, (family, core_matrix), kdh_target, req.dtype, req.accurate, bv, c,
                    "%r_k_addr", 0, c, c * eb, false,
                    "%r_dh16_addr", d0 * bv * eb, dk_pad, bv * eb, RightOperand::NMajor,
                    d0 > 0, false,
                );
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                if scaled {
                    scale_q_tile(body, c, c * eb);
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                carry.update(body, spec, &[(d0, ("%r_q_addr", 0, c * eb), "%r_do_addr")], Contribution::Query);
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            if !carry.direct() {
                let acc = slice_acc_prefix(family, req.dtype, bv);
                for i in 0..(bv / 2) {
                    body.emit(Line::scalar(Alu::MovF32, &format!("{acc}{i}"), [vreg_op(&format!("%f_kdh{i}"))]));
                }
            }
            if spec.score_tape {
                delayed(body, score_staged, "%rd_scores", "p_scores", "%r_q_addr", hv, c, (c, c), 0, None, "SCORES");
            } else {
                scores.emit(body, core_matrix, spec);
                store_gram_tile(body);
            }
            if scaled {
                emit_scale_rows(body, family, req.dtype, bv);
            }
            emit_chunk_product(
                body, (family, core_matrix), SLICE, req.dtype, req.accurate, bv, c,
                "%r_q_addr", 0, c, c * eb, true,
                "%r_do_addr", 0, c, bv * eb, RightOperand::NMajor,
                true, false,
            );
            emit_dvn_c(body);
            store_dvn_slice(body, bv, 0, true);
            if req.delta_rule {
                for d0 in (0..dk_pad).step_by(c as usize) {
                    let cols = (dk - d0).min(c);
                    delayed(body, tok_staged, "%rd_w", "p_w", "%r_k_addr", hv, dk, (cols, c), d0, None, &format!("WS_{d0}"));
                    carry.update(body, spec, &[(d0, ("%r_k_addr", 0, c * eb), "%r_do_addr")], Contribution::Erase);
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
            }
        } else {
            // 2. Compute the readout's decayed `S[C, C]` (BF16/F16/TF32 core-matrix or row-major): its mask and its queries'
            //    exponents the readout's (`ChunkReadout`).
            if by_threads && !spec.score_tape {
                gram::emit(body, spec, dk_pad, core_matrix, uses_tma, threads, gram::Product::Readout);
            } else if !spec.score_tape {
                // Tensor-core `S = Q_c @ K_c^T` (`[64, dk_pad] @ [64, dk_pad]^T`).
                // Without decay or documents, steps 3-4 are skipped and `QDO_0_0` runs next without modifying `Q_c`
                // or `K_c`.
                emit_chunk_product(
                    body, (family, core_matrix), GRAM, req.dtype, req.accurate, c, dk_pad,
                    "%r_q_addr", 0, c, dk_pad * eb, false,
                    "%r_k_addr", 0, c, dk_pad * eb, RightOperand::KMajor,
                    false, false,
                );
            }
            if !spec.score_tape && !by_threads {
                // Keep the pairs in registers while dH still reads Q.
                scores.emit(body, core_matrix, spec);
            }
            // When dedicated `do_hi`/`do_lo` split tiles sit outside the ring and `dO` is already
            // resident (`!late_do`), prepare both halves before `carry.publish`'s barrier so one
            // `fence` + `bar.sync` publishes `dH_16`, `do_hi`, and `do_lo` together.
            let hoist_split_prep = split_query && split_tiles.is_some() && !late_do && 2 * carry.values <= CHUNK;
            if hoist_split_prep {
                emit_gated_adjoint_split_prep(body, &carry, spec, query_scale);
            }
            // From here `dH` accumulates and decays scale `K_c` and `Q_c` in place.
            if async_mma {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            if !defer_dh_store {
                if coalesce_tape {
                    emit_dhc_c(body);
                }
                carry.store_tape_coalesced(body, spec, "%rd_dhc_c", "%r_dh16_addr", threads, "DH_V4");
            }

            // The tape already consumed the terminal decay. The readout
            // used Q and K unscaled, so only now can they change in place. A head's decay of a key's write is its row's,
            // which scales the rows of `K dH` (step 6) in place of the keys; the scales are read while the exponents
            // are (a one-stage walk's `dO` takes their bytes next).
            let keys_scaled = scaled && by_threads && !spec.key_tape;
            let queries_scaled = scaled && !split_query && !spec.query_tape;
            if scaled && !by_threads {
                emit_write_scales(body, spec);
            }
            if keys_scaled || queries_scaled {
                if !keys_scaled && queries_scaled && !matches!(req.decay, DecayKind::PerKeyDim) && dk.is_multiple_of(16) && threads == 128 && c == 64 {
                    scale_q_tile(body, dk, dk_pad * eb);
                } else if keys_scaled && queries_scaled && by_threads && matches!(spec.readout, ChunkReadout::After) && eb == 2 && dk.is_multiple_of(8) {
                    // Vectorized 16B `v4.b32` fused keywise `K` & `Q` scaling via shared `emit_each_key_v4_g`.
                    super::chunk_fwd::emit_each_key_v4_g(body, dk, threads, uses_tma, "%r_lcb", "QKDEC_V4", |body| {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                        // K *= exp2(end - g), preserving raw `g` in `STAGE_F32[8..16]` for Q below.
                        if documents {
                            emit_last_document(body, "%p_doc", "%r_lr");
                        }
                        emit_tile_addr(body, core_matrix, "%r_k_addr", "%r_lr", "%r_lcb", c, dk_pad * 2);
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                        for p in 0..4usize {
                            for (dst, idx) in [("%f_qv", 2 * p), ("%f_kv", 2 * p + 1)] {
                                body.emit(Line::scalar(Alu::SubF32, dst, [vreg_op(STAGE_F32[idx]), vreg_op(STAGE_F32[8 + idx])]));
                                if documents {
                                    body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: dst.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                                }
                                emit_exp2_f32(body, dst, dst, req.accurate);
                            }
                            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{p}").into() }));
                            emit_unpack_16_to_f32(body, "%f_tmp", req.dtype);
                            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_qv")]));
                            body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
                            emit_unpack_16_to_f32(body, "%f_old", req.dtype);
                            body.emit(Line::scalar(Alu::MulF32, "%f_old", [vreg_op("%f_old"), vreg_op("%f_kv")]));
                            if documents {
                                body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_tmp".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                                body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_old".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                            }
                            body.emit(Line::scalar(pack_op, &format!("%r_pk{p}"), [vreg_op("%f_old"), vreg_op("%f_tmp")]));
                        }
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
                        // Q *= exp2(g), transforming `STAGE_F32[8..16]` in place.
                        if documents {
                            emit_first_document(body, "%p_doc", "%r_lr");
                        }
                        for k in 0..8usize {
                            let g = STAGE_F32[8 + k];
                            if documents {
                                body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: g.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                            }
                            emit_exp2_f32(body, g, g, req.accurate);
                        }
                        emit_tile_addr(body, core_matrix, "%r_q_addr", "%r_lr", "%r_lcb", c, dk_pad * 2);
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                        super::chunk_fwd::emit_scale_v4_packed(body, req.dtype, |k| STAGE_F32[8 + k]);
                        if documents {
                            for p in 0..4usize {
                                body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovB32, dst: format!("%r_pk{p}").into(), srcs: vec![imm(0)] }));
                            }
                        }
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_saddr") }));
                    });
                } else {
                    emit_each_quad(body, c, dk, threads, "QKDEC", |body| {
                        if keys_scaled {
                            decay_columns(body, spec, core_matrix, false);
                        }
                        if queries_scaled {
                            decay_columns(body, spec, core_matrix, true);
                        }
                    });
                }
                if async_mma {
                    body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
                }
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            if late_do {
                delayed(body, tok_staged, "%rd_do_v", "p_do", "%r_do_addr", hv, dv, (bv, bv), 0, Some("%r_voff"), "DO");
            }

            // 5. Accumulate `dH_c[dk_pad, bv] += Q_dec^T @ dO_c` in 64-row × <=64-col tensor-core tiles!
            if split_query {
                emit_gated_adjoint(body, &carry, spec, query_scale, split_tiles.is_some(), hoist_split_prep);
            } else {
                let stripes: Vec<_> = (0..dk_pad)
                    .step_by(CHUNK as usize)
                    .map(|d0| (d0, ("%r_q_addr", slice_byte_offset(d0, CHUNK, dk_pad * eb, true, core_matrix, eb), dk_pad * eb), "%r_do_addr"))
                    .collect();
                carry.update(body, spec, &stripes, Contribution::Query);
                if carry.direct() && !staged_s && !(uses_tma && spec.score_tape) {
                    // The scores replace the queries every warp's products read (`delayed` already
                    // fences + syncs when `uses_tma && spec.score_tape`).
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
            }

            // `S` replaces `Q_c`, whose last product is done, once its rows are decayed and cut off at the diagonal.
            if spec.score_tape {
                if !staged_s {
                    delayed(body, score_staged, "%rd_scores", "p_scores", gram, hv, c, (c, c), 0, None, "SCORES");
                }
            } else if !by_threads {
                store_gram_tile(body);
            }

            // 6. Compute `dV_new[C, bv] = S^T @ dO_c + K_dec @ dH_{c+1}` in `n_tile <= 64` slices on
            //    tensor cores and write directly to `p_dv_new[bh, c*C.., v_off..]`. The delta rule needs it again, so each
            //    slice also replaces that of `dO_c`, which nothing reads any more.
            if wide_dvn || eb != 2 {
                emit_dvn_c(body);
            }
            let mut bv_off = 0u32;
            while bv_off < bv {
                let nt = (bv - bv_off).min(64);
                let do_sl = slice_byte_offset(bv_off, c, bv * eb, true, core_matrix, eb);
                let dh_sl = slice_byte_offset(bv_off, dk_pad, bv * eb, true, core_matrix, eb);
                if scaled && !by_threads {
                    // `K dH_{c+1}`, its rows scaled by their keys' writes (`emit_write_scales`), then `S^T dO_c` onto it.
                    emit_chunk_product(
                        body, (family, core_matrix), SLICE, req.dtype, req.accurate, nt, dk_pad,
                        "%r_k_addr", 0, c, dk_pad * eb, false,
                        "%r_dh16_addr", dh_sl, dk_pad, bv * eb, RightOperand::NMajor,
                        false, false,
                    );
                    emit_scale_rows(body, family, req.dtype, nt);
                    emit_chunk_product(
                        body, (family, core_matrix), SLICE, req.dtype, req.accurate, nt, c,
                        gram, 0, c, c * eb, true,
                        "%r_do_addr", do_sl, c, bv * eb, RightOperand::NMajor,
                        true, false,
                    );
                } else {
                    // First contraction: `S^T [64, 64] @ dO_c [64, nt]` (both MN-major -> zero transpose).
                    emit_chunk_product(
                        body, (family, core_matrix), SLICE, req.dtype, req.accurate, nt, c,
                        gram, 0, c, c * eb, true,
                        "%r_do_addr", do_sl, c, bv * eb, RightOperand::NMajor,
                        false, true,
                    );
                    // Accumulate `K_dec @ dH_{c+1}` (a key's decay scaled its columns) onto the `%f_c` accumulators.
                    emit_chunk_product(
                        body, (family, core_matrix), SLICE, req.dtype, req.accurate, nt, dk_pad,
                        "%r_k_addr", 0, c, dk_pad * eb, false,
                        "%r_dh16_addr", dh_sl, dk_pad, bv * eb, RightOperand::NMajor,
                        true, false,
                    );
                }
                store_dvn_slice(body, nt, bv_off, bv_off + nt >= bv);
                bv_off += nt;
            }
            if !wide_dvn && eb == 2 {
                // Coalesced 16B `st.global.v4.b32` writeback of `dV_new[C, bv]` from `%r_do_addr` (100% L2 sectors).
                emit_dvn_c(body);
                let stride = token_stride(hv, dv) * 2;
                emit_each_element(body, c, bv / 8, threads, "DVN_V4", |body| {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(4)]));
                    emit_tile_addr(body, core_matrix, "%r_do_addr", "%r_lr", "%r_lcb", c, bv * 2);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%r_saddr") }));
                    if req.delta_rule && carry.direct() {
                        for p in 0..4u32 {
                            body.emit(Line::scalar(Alu::XorB32, &format!("%r_pk{p}"), [vreg_op(&format!("%r_pk{p}")), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
                        }
                    }
                    emit_row_address(body, "%rd_dvn_c", "%r_lr", stride, "%r_lc", 16);
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
                    body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ptr") }));
                });
            }

            // 7. Delta-rule (`V_new = U - W @ H_c`): `dH_c[dk_pad, bv] -= W_c^T @ dV_new` on tensor cores!
            //    `store_dvn_slice`'s final slice already fenced and synced `%r_do_addr` (and retired
            //    `%r_dh16_addr`/`gram`); `DVN_V4` only reads `%r_do_addr`, so no extra barrier is needed.
            if req.delta_rule {
                if staged_w {
                    body.emit(Line::scalar(Alu::AddU32, "%r_w_addr", [vreg_op("%r_sbase"), imm((layout.w_off - layout.g_off) as u64)]));
                }
                if (!by_threads || terminal_g) && !staged_w {
                    // The last dV product also retired the packed state, large enough
                    // for all of W when the value block spans at least one chunk.
                    body.emit(Line::scalar(Alu::MovU32, "%r_w_addr", [vreg_op("%r_dh16_addr")]));
                    delayed(body, tok_staged, "%rd_w", "p_w", "%r_w_addr", hv, dk, (dk, dk_pad), 0, None, "W");
                }
                if by_threads && !terminal_g && !staged_w {
                    for d_stripe in 0..(dk_pad / 64) {
                        let d0 = d_stripe * 64;
                        if d_stripe > 0 && carry.direct() && !uses_tma {
                            // Every warp's products have read the stripe of W this one replaces
                            // (`delayed` already fences + syncs when `uses_tma`).
                            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                        }
                        // The final dV slice retired the keywise Gram matrix. Its single tile holds one
                        // stripe of W through all value slices, independently of the prefetch ring.
                        delayed(body, tok_staged, "%rd_w", "p_w", gram, hv, dk, ((dk - d0).min(c), c), d0, None, &format!("W_{d_stripe}"));
                        carry.update(body, spec, &[(d0, (gram, 0, c * eb), "%r_do_addr")], Contribution::Erase);
                    }
                } else {
                    let stripes: Vec<_> = (0..dk_pad)
                        .step_by(CHUNK as usize)
                        .map(|d0| (d0, ("%r_w_addr", slice_byte_offset(d0, CHUNK, dk_pad * eb, true, core_matrix, eb), dk_pad * eb), "%r_do_addr"))
                        .collect();
                    carry.update(body, spec, &stripes, Contribution::Erase);
                }
            }
        }
        if forked {
            // A forked document's first chunk entered its table slot: the slot's gradient takes the state's (a given
            // memory's, `p_dh0`, or a held one's, `p_dheld`, which the document leaving it takes up at its last
            // chunk), and the state before it, another document's, none (`%r_fload`, `%p_enter`: the entry the
            // chunk's start read).
            body.emit(Line::guarded("%p_enter", true, Typed::Bra { target: "L_CHUNK_SKIP".into() }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_reset", [vreg_op("%r_fload"), imm(0)]));
            body.emit(Line::guarded("%p_reset", true, Typed::Bra { target: "L_SLOT_FOUND".into() }));
            emit_slot_block(body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff_f32");
            body.emit(Line::Label("L_SLOT_FOUND".into()));
            if entered {
                emit_entry_block(body, spec, (hv, dk, dv), "%rd_voff_f32");
            }
            // A shared row may still be its neighbour's source. A register
            // pair can be cleared as soon as its warp has exchanged rows.
            let shared_turn = spec.slots.turns > 0 && !carry.registers;
            let clear = |body: &mut Vec<Line>, a: &str, b: &str| {
                body.emit(Line::scalar(Alu::MovF32, a, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::scalar(Alu::MovF32, b, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            };
            let access = if shared_turn { Access::Read } else { Access::Update };
            carry.pairs(body, "SLOT_GRAD", access, |body, a, b| {
                if entered {
                    emit_entry_element(body, (dk, dv));
                    body.emit(Line::guarded("%p_entered", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(a), vreg_op(b)], addr: ins::Addr::from("%rd_ptr") }));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(dk as u64)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_reset")]));
                if spec.slots.turns > 0 {
                    super::heads::emit_slot_turn(body, spec.slots.turns, &[a, b], true, |body, peer| {
                        carry.partner(body, [a, b], peer);
                    });
                }
                emit_slot_element(body, dv);
                body.emit(Line::guarded("%p_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_slot".into(), "%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_slot".into(), srcs: vec![vreg_op("%f_slot"), vreg_op(a)] }));
                body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_tmp".into(), srcs: vec![vreg_op("%f_tmp"), vreg_op(b)] }));
                body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_slot"), vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
                if !shared_turn {
                    clear(body, a, b);
                }
            });
            if shared_turn {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                carry.pairs(body, "CLEAR_DH", Access::Write, clear);
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::Label("L_CHUNK_SKIP".into()));
        } else if spec.requested_chunks > 0 {
            // A chunk starting a document entered its state as zero: the state before it, another document's,
            // takes none of its gradient (`%p_reset`, read at the chunk's start).
            body.emit(Line::guarded("%p_reset", true, Typed::Bra { target: "L_CHUNK_SKIP".into() }));
            carry.pairs(body, "RESET_DH", Access::Write, |body, a, b| {
                body.emit(Line::scalar(Alu::MovF32, a, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::scalar(Alu::MovF32, b, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            });
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::Label("L_CHUNK_SKIP".into()));
        }
    };
    // The chunks go from the last to the first, as the state's gradient does.
    if !uses_tma {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_do_v", [vreg_op("%r_voff"), imm(io_eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_do_v", [vreg_op("%rd_do_v"), vreg_op("%rd_do")]));
    }
    let store_dh = |body: &mut Vec<Line>| {
        if defer_dh_store {
            emit_dhc_c(body);
            carry.store_tape_coalesced(body, spec, "%rd_dhc_c", "%r_dh16_addr", threads, "DH_V4");
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_CHUNK_END", &load, &step, &store_dh);
    body.emit(Line::Label("L_CHUNK_END".into()));

    // Store final `dH_0[bh, :, v_off..]` to `p_dh0` (a forked call's slots took their gradients as they went).
    if !forked {
        emit_load_global_ptr(&mut body, "%rd_dh0", "p_dh0");
        emit_wide_index_bytes(&mut body, "%rd_dh_bh", "%r_bh", state_head_bytes(dk, dv, 4));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_voff_f32", [vreg_op("%r_voff"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dh0_h", [vreg_op("%rd_dh0"), vreg_op("%rd_dh_bh")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dh0_h", [vreg_op("%rd_dh0_h"), vreg_op("%rd_voff_f32")]));
        carry.store_state(&mut body, (dk, dv), "%rd_dh0_h", "ST_DH0");
    }

    emit_pdl_exit(&mut body, req.uses_pdl);

    let mut extra_f32: Vec<String> = carry.names().collect();
    if striped_dk && !carry.direct() {
        extra_f32.extend((0..(bv / 2)).map(|i| format!("{}{i}", Accumulators::Scratch.registers())));
    }
    extra_f32.extend((0..32).map(|i| format!("{}{i}", GRAM.registers())));
    let mut reg_decls = with_ring_registers(chunk_base_registers(
        &["%p_kdone", "%p_wrap"],
        &[
            "%r_voff", "%r_valid_ld", "%r_last_ld", "%r_q_addr", "%r_k_addr", "%r_do_addr",
            "%r_s_addr", "%r_do_hi_addr", "%r_do_lo_addr", "%r_fbar", "%r_dbar", "%r_dpar",
            "%r_boff", "%r_tma_c0", "%r_dha", "%r_carry_addr", "%r_dh16_addr", "%r_par", "%r_d",
            "%r_dcb", "%r_gptr", "%r_cidx", "%r_load", "%r_load_dst", "%r_ring", "%r_kidx",
            "%r_stage", "%r_sbase", "%r_w_addr",
        ],
        &[
            "%rd_q", "%rd_k", "%rd_do", "%rd_w", "%rd_g", "%rd_dhf", "%rd_dhc", "%rd_dh0",
            "%rd_dvn", "%rd_scores", "%rd_dh_bh", "%rd_voff_f32", "%rd_dh0_h", "%rd_dhf_h",
            "%rd_cidx", "%rd_load", "%rd_load_src", "%rd_do_v", "%rd_dvn_c", "%rd_bhc",
            "%rd_dhc_c",
        ],
        &["%f_sum", "%f_qv", "%f_kv", "%f_gj", "%f_gend", "%f_dgs0", "%f_dgs1", "%f_rs0", "%f_rs1"],
        (family, req.dtype),
        (0..bv).step_by(64).map(|off| (bv - off).min(64)),
    ));
    reg_decls.push(PtxRegDecl::Named { ty: PtxType::F32, names: extra_f32 });
    if by_threads {
        reg_decls.extend(gram::registers(0));
    } else if eb == 2 {
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%b_gram", c / 4));
    }
    if spec.mixed_whole() {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_t"]));
    }
    if spec.step_exponents {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]));
    }
    reg_decls.extend(accurate_reg_decls(req, eb));
    if split_query && split_tiles.is_none() {
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%r_qlo", 16));
    }

    finalize_planned_recurrence_kernel(
        Emitter::ChunkBackwardDqDh,
        facts,
        planned,
        1,
        Some("smem_cbwd".into()),
        reg_decls,
        body,
    )
}

// ===========================================================================
// 2. ChunkBwdWyKey — Parallel Per-Chunk `vq=128` Held-Sum + WY/Key Backward
// ===========================================================================

/// Emits Stage 4 parallel per-chunk `ChunkBwdWyKey` kernel (`vq = value_block`, `128` on B300/
/// H100) holding `dS_qk[C, C]` across all `v_off = 0, vq, ... < Dv` tiles with ZERO `[C, C]` HBM
/// materialization and ZERO atomics:
/// - Computes exact `p_dq[B, T, Hv, Dk]`, `p_dk[B, T, Hv, Dk]`, optional `p_dw[B, T, Hv, Dk]`
///   (`delta_rule=true`, `- dV_new @ H_c^T`), and optional exact chain-rule `p_dg` (`PerHead`
///   `[B, T, Hv]` or `PerKeyDim` `[B, T, Hv, Dk]`) using `wgmma` / `mma.sync`.
pub fn emit_recurrence_chunk_bwd_wy_key_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(spec, facts)
}

fn plan_chunk_bwd_wy_key_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkBwdSmemLayout, u32), RecurrencePlanError> {
    let facts = super::chunk_facts(facts)?;
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(spec.req.kind, RecurrenceKernelKind::ChunkBwdWyKey) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.options_taken() {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.dtype_pair_ok() {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !spec.grouped() || !spec.chunks_cover() {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let beta_bytes = if spec.gated { CHUNK * 4 } else { 0 };
    let tile_facts = NvidiaTargetFacts {
        max_smem_bytes: facts.max_smem_bytes.saturating_sub(beta_bytes),
        ..facts
    };
    let mut plan = select_recurrence_tile(spec.req, tile_facts)?;
    let stripe = plan.key_dim;
    let req = spec.req;
    let c = plan.chunk_size; // 64
    let dk = req.key_dim;
    let dv = req.value_dim;
    let vq = plan.value_block; // held-sum width (128 on B300/H100 when Dv >= 128!)
    let threads = plan.threads_per_block; // 128
    let layout = resident_backward_tiles_mode(super::wy_tile(req, stripe, vq), tile_facts, true, c, vq, stripe < dk)?;
    let beta_off = plan.smem_bytes;
    let smem_bytes = plan.smem_bytes + beta_bytes;
    plan.smem_bytes = smem_bytes;

    let spec_key = format!(
        "rime_rec_cbwd_wykey_{}_{}_{}_c{}_dk{}_dv{}_vq{}{}{}{}{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        c,
        dk,
        dv,
        vq,
        if stripe == dk { String::new() } else { format!("_bk{stripe}") },
        if spec.gated { "_g" } else { "" },
        table_tag(spec),
        spec.readout.tag(),
        spec.tape_tag(),
        if spec.mixed_whole() { "_whole" } else { "" },
        if spec.step_decay { "_sd" } else { "" },
        if spec.step_exponents { "_se" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        spec.target_sm,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_cbwd_wykey_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let (hv, hk) = (req.num_heads, spec.key_heads());

    let mut abi = super::KernelAbiBuilder::default();
    for (name, buf) in [
        ("p_q", leading_operand(io_mask, hk, dk)),
        ("p_k", token_operand(io_mask, hk, dk)),
        ("p_v_new", token_operand(io_mask, hv, dv)),
        ("p_do", token_operand(io_mask, hv, dv)),
        ("p_h_chunks", chunk_states(spec, dv)),
        ("p_dh_chunks", chunk_states(spec, dv)),
    ] {
        abi.push_device_arg(name, buf);
    }
    for (name, arg) in [
        req.delta_rule.then(|| ("p_dv_new", token_operand(io_mask, hv, dv))),
        spec.gated.then(|| ("p_beta", token_vector(hv))),
        decay_operand(req.decay, hv, dk).map(|g| ("p_g", g)),
    ]
    .into_iter()
    .flatten()
    {
        abi.push_device_arg(name, arg);
    }
    push_table_role(spec, &mut abi.params, &mut abi.arg_specs, &mut abi.param_roles, &mut abi.scalar_rules);

    abi.push_ret("p_dq", token_operand(io_mask, hv, dk));
    abi.push_ret("p_dk", token_operand(io_mask, hv, dk));
    for (name, ret) in [
        req.delta_rule.then(|| ("p_dw", token_operand(io_mask, hv, dk))),
        decay_operand(req.decay, hv, dk).map(|g| ("p_dg", g)),
    ]
    .into_iter()
    .flatten()
    {
        abi.push_ret(name, ret);
    }
    abi.push_scalar_u32("p_batch", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    abi.push_scalar_u32("p_seq", ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    let (params, formal_abi) = abi.build_abi(
        threads,
        [chunk_grid(spec), value_head_rows(hv), GridDimRule::Fixed(1)],
        smem_bytes,
    );

    let planned = finalize_chunk_plan(
        spec,
        plan,
        facts,
        (product_columns(plan.family, req.dtype, c.max(stripe)), plan.stages, smem_bytes, plan.tmem_columns, threads, false),
        (kernel_name, params, formal_abi),
    )?;
    Ok((planned, layout, beta_off))
}

/// Plans `ChunkBwdWyKey` under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_recurrence_chunk_bwd_wy_key_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_bwd_wy_key_internal(spec, facts).map(|(planned, _, _)| planned)
}

/// The entering state and leaving adjoint are read together, in coalesced
/// quads. The product for the decay gradient sees both in fp32. Only the
/// two operands for tensor cores are rounded. H goes to shared memory and
/// dH borrows an idle shared tile, or remains packed in its issuing
/// lanes until it can replace dO.
struct StatePairs {
    keys: u32,
    values: u32,
    eb: u32,
    lanes: u32,
    rows: u32,
    core: bool,
    adjoint: Option<(&'static str, u32)>,
    registers: u32,
}

#[derive(Clone, Copy)]
enum WyAdjointTile {
    Exponents(u32),
    Output(u32),
}

impl WyAdjointTile {
    const fn smem_reg_and_keys(self) -> (&'static str, u32) {
        match self {
            Self::Exponents(keys) => ("%r_g_addr", keys),
            Self::Output(keys) => ("%r_dk_addr", keys),
        }
    }
}

impl StatePairs {
    fn new(
        keys: u32, values: u32, eb: u32, threads: u32, core: bool, adjoint: Option<(&'static str, u32)>,
        facts: NvidiaTargetFacts,
    ) -> Self {
        // A group fills one 128-byte line or the largest power-of-two
        // part of one that divides every row. Each lane issues both
        // halves of its 32 bytes together, then stores one packed vector.
        let lanes = (1 << (values / 8).trailing_zeros()).min(128 / 32);
        let registers = facts.thread_registers.min(facts.block_registers / threads);
        Self { keys, values, eb, lanes, rows: threads / lanes, core, adjoint, registers }
    }

    fn groups(&self) -> u32 {
        self.keys.div_ceil(self.rows)
    }

    /// The first keys can already occupy shared memory. Only the
    /// remaining groups need to survive in registers beyond their store.
    fn shared(&self) -> u32 {
        self.adjoint.map_or(0, |(_, keys)| keys)
    }

    fn tile(&self, first: u32) -> Option<&'static str> {
        self.adjoint.filter(|&(_, keys)| first < keys).map(|(tile, _)| tile)
    }

    fn words(&self) -> u32 {
        let groups = (self.keys - self.shared()).div_ceil(self.rows);
        let per_packet = if self.eb == 4 { 8 } else { 4 };
        // A single vector suffices when every group stores immediately.
        (groups * self.values * per_packet / (8 * self.lanes)).max(per_packet)
    }

    /// Derives the shared-memory tile (if any) that can hold a prefix of `dH` in `ChunkBwdWyKey`,
    /// shared identically between `select_recurrence_tile` register admission and PTX emission.
    fn wy_adjoint_tile(
        family: ProductPath,
        req: RecurrencePlanRequest,
        dk: u32,
        vq: u32,
        striped: bool,
    ) -> Option<WyAdjointTile> {
        let eb = chunk_elem_bytes(req.dtype);
        let single = vq == req.value_dim;
        let first_keys = product_columns(family, req.dtype, dk);
        let gate_bytes = CHUNK * match req.decay {
            DecayKind::None => 0,
            DecayKind::PerHead => if striped && eb == 4 { dk / 16 } else { 1 },
            DecayKind::PerKeyDim => dk,
        } * 4;
        if dk * vq * eb <= gate_bytes {
            Some(WyAdjointTile::Exponents(dk))
        } else if single && first_keys * vq * eb <= CHUNK * dk * 4 {
            Some(WyAdjointTile::Output(first_keys))
        } else {
            None
        }
    }

    fn start(&self, body: &mut Vec<Line>) {
        body.emit(Line::scalar(Alu::ShrU32, "%r_d", [vreg_op("%r_tid"), imm((self.lanes.ilog2()) as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_vi", [vreg_op("%r_tid"), imm((self.lanes - 1) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_vi", [vreg_op("%r_vi"), imm(3)]));
    }

    /// Only a final, partial group needs predication. The key coordinate
    /// in shared memory is relative to the tile at `first`.
    fn packets(&self, body: &mut Vec<Line>, first: u32, count: u32, mut visit: impl FnMut(&mut Vec<Line>, u32, u32, Option<&str>)) {
        self.start(body);
        let shift = self.eb.trailing_zeros();
        let step_div = if self.eb == 4 { 1 } else { 2 };
        for dr in (0..count).step_by(self.rows as usize) {
            let group = (first + dr) / self.rows;
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_d"), imm(dr as u64)]));
            let pred = if dr + self.rows > count {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(count as u64)]));
                Some("%p_in")
            } else {
                None
            };
            let step = self.lanes * 8;
            let shared = first + dr < self.shared();
            // A row's column packets are disjoint. Keep the loads in
            // one basic block so they can all issue before the tensor
            // product needs the tile. Only the suffix consumes registers
            // beyond the packet's own store.
            for col in (0..self.values).step_by(step as usize) {
                let word = if shared {
                    0
                } else {
                    let held = (first + dr - self.shared()) / self.rows;
                    (held * self.values + col) / (step_div * self.lanes)
                };
                body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_vi"), imm(col as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(shift as u64)]));
                visit(body, group, word, pred);
            }
        }
    }

    /// A 16-bit tape (`tape`, the tokens' dtype) holds the two operands as the tensor cores read them: its words
    /// go to shared memory and to the adjoint as they are, and the decay gradient widens them, as fla's does.
    fn stage(&self, body: &mut Vec<Line>, req: RecurrencePlanRequest, tape: ReductionIoDType) -> RightOperand {
        let round = req.dtype == MmaDType::Tf32 && !req.accurate;
        let pack = gram::pack_instruction(req.dtype);
        let narrow = tape != ReductionIoDType::F32;
        self.packets(body, 0, self.keys, |body, group, word, pred| {
            emit_block_offset(body, "%rd_off", "%rd_ptr", "%r_lr", req.value_dim, "%r_lc", tape.element_bytes());
            if self.eb == 4 {
                for (base, index) in [("%rd_hc_v", 0), ("%rd_dhc_v", 8)] {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&base), vreg_op("%rd_off")]));
                    for lane in [0, 4] {
                        let start = index + lane;
                        let quad = &STAGE_F32[start..start + 4];
                        body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::F32, ("%rd_ptr", lane as u32 * 4), quad)));
                    }
                }
                emit_tile_addr(body, self.core, "%r_sb_addr", "%r_lr", "%r_lcb", self.keys, self.values * 4);
                if req.decay != DecayKind::None {
                    for i in 0..8 {
                        let state = format!("%f_state{group}");
                        body.emit(Line::predicated(pred, Typed::Scalar { op: Alu::FmaF32, dst: state.as_str().into(), srcs: vec![vreg_op(STAGE_F32[i]), vreg_op(STAGE_F32[i + 8]), vreg_op(&state)] }));
                    }
                }
                // Every warp reads the same right operand. Round it
                // once per state word after computing the exact dot,
                // before it crosses the CTA's staging barrier.
                for (half, offset) in [0, 4, 8, 12].into_iter().enumerate() {
                    let words = ["%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"];
                    for (j, dst) in words.iter().enumerate() {
                        body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op(&format!("%f_sg{}", offset + j))]));
                    }
                    if round {
                        crate::codegen::cute::mma::emit_tf32_nearest(body, &words);
                    }
                    if half >= 2 {
                        if let Some(tile) = self.tile(group * self.rows) {
                            if half == 2 {
                                emit_tile_addr(body, self.core, tile, "%r_lr", "%r_lcb", self.shared(), self.values * 4);
                            }
                        } else {
                            for (j, src) in words.iter().enumerate() {
                                let dest = word as usize + offset - 8 + j;
                                body.emit(Line::predicated(pred, Typed::Scalar { op: Alu::MovB32, dst: format!("%b_adj{dest}").into(), srcs: vec![vreg_op(src)] }));
                            }
                            continue;
                        }
                    }
                    if half % 2 == 1 {
                        body.emit(Line::scalar(Alu::XorB32, "%r_saddr", [vreg_op("%r_saddr"), imm(16)]));
                    }
                    body.emit(Line::predicated(pred, Typed::write(ins::Space::Shared, PtxTy::B32, "%r_saddr", &words)));
                }
                return;
            }
            let adjoint: [String; 4] = std::array::from_fn(|pair| format!("%b_adj{}", word + pair as u32));
            if narrow {
                let state = ["%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"];
                for (base, words) in [("%rd_hc_v", state), ("%rd_dhc_v", adjoint.each_ref().map(String::as_str))] {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&base), vreg_op("%rd_off")]));
                    body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::B32, "%rd_ptr", &words)));
                }
                if req.decay != DecayKind::None {
                    for (pair, word) in adjoint.iter().enumerate() {
                        let held = [(format!("%r_pk{pair}"), 2 * pair), (word.clone(), 8 + 2 * pair)];
                        for (source, index) in held {
                            let high = STAGE_F32[index + 1].to_string();
                            super::lanes::emit_widened(body, &source, STAGE_F32[index], Some(&high), tape);
                        }
                    }
                }
            } else {
                for (base, index) in [("%rd_hc_v", 0), ("%rd_dhc_v", 8)] {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&base), vreg_op("%rd_off")]));
                    for lane in [0, 4] {
                        let start = index + lane;
                        let quad = &STAGE_F32[start..start + 4];
                        body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::F32, ("%rd_ptr", lane as u32 * 4), quad)));
                    }
                }
            }
            emit_tile_addr(body, self.core, "%r_sb_addr", "%r_lr", "%r_lcb", self.keys, self.values * 2);
            if req.decay != DecayKind::None {
                for i in 0..8 {
                    let state = format!("%f_state{group}");
                        body.emit(Line::predicated(pred, Typed::Scalar { op: Alu::FmaF32, dst: state.as_str().into(), srcs: vec![vreg_op(STAGE_F32[i]), vreg_op(STAGE_F32[i + 8]), vreg_op(&state)] }));
                }
            }
            if !narrow {
                for (pair, word) in adjoint.iter().enumerate() {
                    let lo = 8 + pair * 2;
                    body.emit(Line::predicated(pred, Typed::Scalar { op: pack, dst: word.as_str().into(), srcs: vec![vreg_op(STAGE_F32[lo + 1]), vreg_op(STAGE_F32[lo])] }));
                    body.emit(Line::predicated(pred, Typed::Scalar { op: pack, dst: format!("%r_pk{pair}").into(), srcs: vec![vreg_op(STAGE_F32[lo - 7]), vreg_op(STAGE_F32[lo - 8])] }));
                }
            }
            body.emit(Line::predicated(pred, Typed::write(ins::Space::Shared, PtxTy::B32, "%r_saddr", &["%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"])));
            if let Some(tile) = self.tile(group * self.rows) {
                self.store(body, tile, self.shared(), word, pred);
            }
        });
        if round { RightOperand::RoundedTf32 } else { RightOperand::KMajor }
    }

    fn store(&self, body: &mut Vec<Line>, tile: &str, phys_rows: u32, word: u32, pred: Option<&str>) {
        emit_tile_addr(body, self.core, tile, "%r_lr", "%r_lcb", phys_rows, self.values * self.eb);
        for packet in 0..self.eb / 2 {
            if packet != 0 {
                body.emit(Line::scalar(Alu::XorB32, "%r_saddr", [vreg_op("%r_saddr"), imm(16)]));
            }
            let words: [String; 4] = std::array::from_fn(|i| format!("%b_adj{}", word + 4 * packet + i as u32));
            body.emit(Line::predicated(pred, Typed::write(ins::Space::Shared, PtxTy::B32, "%r_saddr", &words)));
        }
    }

    /// The warp responsible for the chunk's first row takes the state
    /// contribution once. All later rows accumulate into the same quads,
    /// using `scratch_reg` (`dk * 4` bytes of retired SMEM, e.g. `%r_sb_addr`)
    /// so hoisted `V_new` at `%r_sa_addr` is never overwritten.
    fn finish(&self, body: &mut Vec<Line>, scratch_reg: &str) {
        self.start(body);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_vi"), imm(0)]));
        for g in 0..self.groups() {
            let sum = format!("%f_state{g}");
            super::lanes::emit_lane_sum(body, &sum, "%f_tmp", self.lanes);
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_d"), imm((g * self.rows) as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_lr"), imm(4), vreg_op(scratch_reg)]));
            body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&sum)], addr: ins::Addr::from("%r_saddr") }));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_tid"), imm(16), vreg_op(scratch_reg)]));
        for base in (0..self.keys).step_by(KEYS_PER_WARP as usize) {
            let end = end_gradients(base);
            let quads = (self.keys - base).min(KEYS_PER_WARP) / 4;
            for value in &end {
                body.emit(Line::scalar(Alu::MovF32, value, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(quads as u64)]));
            body.emit(Line::guarded("%p_in", false, Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_saddr", base * 4), &end)));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
}

/// Whether `ChunkBwdWyKey`'s register-held `StatePairs` adjoint words fit beside the kernel's
/// fixed accumulators and address state on `facts` without spilling.
pub(super) fn wy_key_fits_registers(
    facts: NvidiaTargetFacts,
    req: RecurrencePlanRequest,
    dk: u32,
    vq: u32,
    striped: bool,
) -> bool {
    let eb = chunk_elem_bytes(req.dtype);
    let core_matrix = facts.family.warpgroup() && eb == 2;
    let adjoint_tile = StatePairs::wy_adjoint_tile(facts.family, req, dk, vq, striped)
        .map(WyAdjointTile::smem_reg_and_keys);
    let pairs = StatePairs::new(dk, vq, eb, 128, core_matrix, adjoint_tile, facts);
    // Measured `ptxas` WY-key fixed body baseline across `sm_80..sm_120a`: 188 regs for packed
    // 16-bit (keeps `Dk=256, Dv=64` whole at 252 <= 255) and 212 regs for TF32 `m16n8k8` (`251`
    // regs at `Dk=128, words=32` on `sm_100a`; `24B` spill at `Dk=256, words=32, end=8`), plus
    // `%f_state` (`pairs.groups()`), `%f_end` (`4 * ceil(dk / 128)`), stripe state, and `%b_adj`.
    let base = if eb == 4 { 212 } else { 196 };
    let stripe_regs = if striped { 4 } else { 0 };
    base + stripe_regs + pairs.words() + pairs.groups() + 4 * dk.div_ceil(KEYS_PER_WARP) <= pairs.registers
}

/// One fp32 quad per lane. Warp w accumulates rows w, w + warps, ...
/// even for a short stripe, so cutting a head preserves the reduction order.
const KEYS_PER_WARP: u32 = 32 * 4;

fn end_gradients(base: u32) -> [String; 4] {
    std::array::from_fn(|i| format!("%f_end{}", base / 32 + i as u32))
}

/// Scale the inter-chunk gradients and retain K·dK before the intra-chunk
/// products change dK. Keep each quad's end exponents live across its
/// assigned rows. A tail's staged keys are zero, so no row reduction needs
/// a separate path through the tail.
fn scale_inter(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, core: bool, tma_g: bool, dk: u32, rows: u32, warps: u32,
) {
    let req = spec.req;
    let before = spec.readout == ChunkReadout::Before;
    let documents = documents_within(spec);
    let decays = req.decay != DecayKind::None;
    let per_key = req.decay == DecayKind::PerKeyDim;
    let gate = |body: &mut Vec<Line>, row: &str, readout, regs: [&str; 4]| {
        let columns = per_key.then_some(("%r_lc", dk, tma_g));
        let dest = if per_key { &regs[..] } else { &regs[..1] };
        emit_query_exponent(body, readout, row, columns, dest, "%r_gptr");
    };
    let now = ["%f_c0", "%f_c1", "%f_c2", "%f_c3"];
    let end = ["%f_c4", "%f_c5", "%f_c6", "%f_c7"];
    let prior = ["%f_c8", "%f_c9", "%f_c10", "%f_c11"];
    let grad = ["%f_c12", "%f_c13", "%f_c14", "%f_c15"];
    let keys = ["%f_c16", "%f_c17", "%f_c18", "%f_c19"];
    for base in (0..dk).step_by(KEYS_PER_WARP as usize) {
        let sums = end_gradients(base);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_lc", [vreg_op("%r_lane"), imm(4), imm(base as u64)]));
        if dk - base < KEYS_PER_WARP {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_lc"), imm(dk as u64)]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: format!("L_SCALED_{base}") }));
        }
        if decays {
            gate(body, &(rows - 1).to_string(), ChunkReadout::After, end);
            if documents {
                emit_one_document_throughout(body, "%p_doc");
            }
            for (i, sum) in sums.iter().enumerate() {
                if per_key || i == 0 {
                    emit_exp2_f32(body, "%f_dg", end[i], req.accurate);
                    if documents {
                        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
                    }
                }
                body.emit(Line::guarded("%p_w0", false, Typed::Scalar { op: Alu::MulF32, dst: sum.to_string().into(), srcs: vec![vreg_op(sum), vreg_op("%f_dg")] }));
            }
            let eb = chunk_elem_bytes(req.dtype);
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(eb.trailing_zeros() as u64)]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_warp")]));
        body.emit(Line::Label(format!("L_SCALE_ROW_{base}")));
        if decays {
            gate(body, "%r_lr", ChunkReadout::After, now);
            if before {
                gate(body, "%r_lr", ChunkReadout::Before, prior);
            }
            emit_tile_addr(body, core, "%r_sb_addr", "%r_lr", "%r_lcb", rows, dk * chunk_elem_bytes(req.dtype));
            gram::load_quad(body, keys, req.dtype);
        }
        for (query, address) in [(true, "%r_dq_addr"), (false, "%r_dk_addr")] {
            emit_f32_swizzle_off(body, "%r_saddr", address, "%r_lr", "%r_lc", dk);
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &grad)));
            if documents {
                if query {
                    emit_first_document(body, "%p_doc", "%r_lr");
                } else {
                    emit_last_document(body, "%p_doc", "%r_lr");
                }
            }
            if !decays && !query && spec.gated {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_gptr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_beta_addr")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dg".into()], addr: ins::Addr::from("%r_gptr") }));
            }
            for (i, value) in grad.iter().enumerate() {
                if decays && (per_key || i == 0) {
                    let exponent = if !query {
                        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(end[i]), vreg_op(now[i])]));
                        if documents {
                            body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_dg".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                        }
                        "%f_dg"
                    } else if before {
                        prior[i]
                    } else {
                        now[i]
                    };
                    emit_exp2_f32(body, "%f_dg", exponent, req.accurate);
                    if !query && spec.gated {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_gptr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_beta_addr")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_gptr") }));
                        body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), vreg_op("%f_tmp")]));
                    }
                }
                if decays || (!query && spec.gated) {
                    body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op("%f_dg")]));
                }
                if documents {
                    body.emit(Line::scalar(Alu::SelpF32, value, [vreg_op(value), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
                }
                if !query && decays {
                    body.emit(Line::scalar(Alu::FmaF32, &sums[i], [vreg_op(keys[i]), vreg_op(value), vreg_op(&sums[i])]));
                }
            }
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &grad)));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(warps as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(rows as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_SCALE_ROW_{base}") }));
        if dk - base < KEYS_PER_WARP {
            body.emit(Line::Label(format!("L_SCALED_{base}")));
        }
    }
}

/// Scale inter-chunk `dQ_inter`/`dK_inter` for `step_decay` (`PerHead`), computing exact
/// cancellation-free `dtotal = <H_c, dH_{c+1}> * 2^(g_last)` (in `%f_dtotal` on thread 0) and
/// per-row dot products `p_row[lr] = Q[lr]·dQ_inter[lr]` / `n_row[lr] = K[lr]·dK_inter[lr]`
/// (held in `%f_p_row` / `%f_n_row` on lane `lr / 4` of warp `lr % 4`).
fn scale_inter_step_decay(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, core: bool, dk: u32, rows: u32, warps: u32,
) {
    let req = spec.req;
    let eb = chunk_elem_bytes(req.dtype);
    let eb_shift = eb.trailing_zeros();
    let before = spec.readout == ChunkReadout::Before;
    let documents = documents_within(spec);
    let grad = ["%f_c12", "%f_c13", "%f_c14", "%f_c15"];
    let tok = ["%f_c16", "%f_c17", "%f_c18", "%f_c19"];

    // 1. Reduce stripe's `<H_c, dH_{c+1}>` (held on warp 0 in `%f_end*`) into `%f_dtotal` and
    //    scale by `2^(g_last) * 1[one_doc]`. All warps run `emit_lane_sum` uniformly.
    body.emit(Line::scalar(Alu::MovF32, "%f_dtotal", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    for base in (0..dk).step_by(KEYS_PER_WARP as usize) {
        for sum in end_gradients(base) {
            body.emit(Line::guarded("%p_w0", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_dtotal".into(), srcs: vec![vreg_op("%f_dtotal"), vreg_op(&sum)] }));
        }
    }
    super::lanes::emit_lane_sum(body, "%f_dtotal", "%f_tmp", 32);
    let (p_lo, p_hi, s_lo, s_hi) = (STAGE_F32[0], STAGE_F32[1], STAGE_F32[2], STAGE_F32[3]);
    if spec.step_exponents {
        super::lanes::emit_warp_load_steps_64_f32(body, ("%r_g_addr", 0), false, p_lo, p_hi);
        body.emit(Line::scalar(Alu::MovF32, &s_lo, [vreg_op(&p_lo)]));
        body.emit(Line::scalar(Alu::MovF32, &s_hi, [vreg_op(&p_hi)]));
        super::lanes::emit_warp_scan_64_f32(body, super::lanes::ScanDir::ForwardIncl, p_lo, p_hi, "%f_qv");
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&p_hi)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(31), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_gend", [vreg_op("%b_shfl_out")]));
        super::lanes::emit_warp_scan_64_f32(body, super::lanes::ScanDir::ReverseExcl, s_lo, s_hi, "%f_qv");
    } else {
        emit_query_exponent(body, ChunkReadout::After, &(rows - 1).to_string(), None, &["%f_gend"], "%r_gptr");
    }
    emit_exp2_f32(body, "%f_dg", "%f_gend", req.accurate);
    if documents {
        emit_one_document_throughout(body, "%p_doc");
        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
    }
    body.emit(Line::scalar(Alu::MulF32, "%f_dtotal", [vreg_op("%f_dtotal"), vreg_op("%f_dg")]));
    body.emit(Line::scalar(Alu::MovF32, "%f_p_row", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_n_row", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));

    // 2. Walk each warp's 16 rows, scaling `dQ_inter` and `dK_inter` and accumulating row dots.
    body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_warp")]));
    body.emit(Line::Label("L_SI_SD_ROW".into()));
    // Keep one row's two exponent lookups and vector products live.
    body.emit(Line::instruction(Typed::NoUnroll));
    if spec.step_exponents {
        if before {
            let at = emit_prior_query_row(body, "%r_lr");
            super::lanes::emit_warp_lookup_64_f32(body, at, p_lo, p_hi, "%f_gj");
            body.emit(Line::guarded("%p_q0", false, Typed::Scalar { op: Alu::MovF32, dst: "%f_gj".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
            emit_exp2_f32(body, "%f_qv", "%f_gj", req.accurate);
        } else {
            super::lanes::emit_warp_lookup_64_f32(body, "%r_lr", p_lo, p_hi, "%f_gi");
            emit_exp2_f32(body, "%f_qv", "%f_gi", req.accurate);
        }
        if documents {
            emit_first_document(body, "%p_doc", "%r_lr");
            body.emit(Line::scalar(Alu::SelpF32, "%f_qv", [vreg_op("%f_qv"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
        }
        super::lanes::emit_warp_lookup_64_f32(body, "%r_lr", s_lo, s_hi, "%f_dg");
    } else {
        emit_query_exponent(body, ChunkReadout::After, "%r_lr", None, &["%f_gi"], "%r_gptr");
        if before {
            emit_query_exponent(body, ChunkReadout::Before, "%r_lr", None, &["%f_gj"], "%r_gptr");
            emit_exp2_f32(body, "%f_qv", "%f_gj", req.accurate);
        } else {
            emit_exp2_f32(body, "%f_qv", "%f_gi", req.accurate);
        }
        if documents {
            emit_first_document(body, "%p_doc", "%r_lr");
            body.emit(Line::scalar(Alu::SelpF32, "%f_qv", [vreg_op("%f_qv"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
        }
        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_gend"), vreg_op("%f_gi")]));
    }
    if documents {
        emit_last_document(body, "%p_doc", "%r_lr");
        body.emit(Line::guarded("%p_doc", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_dg".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
    }
    emit_exp2_f32(body, "%f_kv", "%f_dg", req.accurate);
    if documents {
        body.emit(Line::scalar(Alu::SelpF32, "%f_kv", [vreg_op("%f_kv"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
    }
    if spec.gated {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_gptr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_beta_addr")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_gptr") }));
        body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_tmp")]));
    }
    body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_old", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    for base in (0..dk).step_by(KEYS_PER_WARP as usize) {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_lc", [vreg_op("%r_lane"), imm(4), imm(base as u64)]));
        if dk - base < KEYS_PER_WARP {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_lc"), imm(dk as u64)]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: format!("L_SI_SD_JOIN_{base}") }));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(eb_shift as u64)]));
        for (grad_addr, tok_addr, scale_reg, acc_reg) in [
            ("%r_dq_addr", "%r_sa_addr", "%f_qv", "%f_sum"),
            ("%r_dk_addr", "%r_sb_addr", "%f_kv", "%f_old"),
        ] {
            emit_f32_swizzle_off(body, "%r_saddr", grad_addr, "%r_lr", "%r_lc", dk);
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &grad)));
            for v in &grad {
                body.emit(Line::scalar(Alu::MulF32, &v, [vreg_op(&v), vreg_op(&scale_reg)]));
            }
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &grad)));
            emit_tile_addr(body, core, tok_addr, "%r_lr", "%r_lcb", rows, dk * eb);
            gram::load_quad(body, tok, req.dtype);
            for (v, t) in grad.iter().zip(&tok) {
                body.emit(Line::scalar(Alu::FmaF32, &acc_reg, [vreg_op(&t), vreg_op(&v), vreg_op(&acc_reg)]));
            }
        }
        if dk - base < KEYS_PER_WARP {
            body.emit(Line::Label(format!("L_SI_SD_JOIN_{base}")));
        }
    }
    super::lanes::emit_lane_sum(body, "%f_sum", "%f_tmp", 32);
    super::lanes::emit_lane_sum(body, "%f_old", "%f_tmp", 32);
    body.emit(Line::scalar(Alu::ShrU32, "%r_idx", [vreg_op("%r_lr"), imm(2)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_lane"), vreg_op("%r_idx")]));
    body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MovF32, dst: "%f_p_row".into(), srcs: vec![vreg_op("%f_sum")] }));
    body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MovF32, dst: "%f_n_row".into(), srcs: vec![vreg_op("%f_old")] }));
    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(warps as u64)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(rows as u64)]));
    body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_SI_SD_ROW".into() }));
}

/// Reduces warp-local `dintra` 16-column sums (`%f_c{reg_off..reg_off+16}` on `grp == 0`) across
/// all 4 warps via 1024 bytes at `scratch` into `%f_dintra` (`0.0` at `tid == 0` and `tid >= 64`).
fn emit_step_decay_intra_reduce(body: &mut Vec<Line>, scratch: &str, reg_off: u32) {
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_grp"), imm(0)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(8)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_idx", [vreg_op("%r_c2"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_soff", [vreg_op("%r_soff"), vreg_op("%r_idx")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(scratch), vreg_op("%r_soff")]));
    for g in 0..8u32 {
        let r0 = reg_off + g * 2;
        let off = g * 32;
        let regs = [format!("%f_c{r0}"), format!("%f_c{}", r0 + 1)];
        body.emit(Line::guarded("%p_in", false, Typed::write(ins::Space::Shared, PtxTy::F32, ("%r_saddr", off), &regs)));
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    super::lanes::emit_sum_4warps_shifted_64(body, scratch, "%f_dintra");
}

/// Computes exact cancellation-free intra-chunk step decay contribution
/// `dintra[k] = sum_{i: k-1 < upper_end(i)} sum_{j < k} dS_dec[i, j] * (Q[i] · K[j])`
/// strictly excluding the zero-decay diagonal (`j == i` for `After`, `j == i - 1` for `Before`),
/// using `CB = Q @ K^T` into `%f_c0..31` and zero-subtraction 4-lane row prefix scans.
///
/// When `raw_f32` is true (`eb == 2`, both unstriped and striped on stripe 0), reads unrounded FP32
/// `dS_raw` from `%r_ds_addr` before packing (summing `CB = sum_s Q_s @ K_s^T` across all key
/// stripes when `dk < width` so F16 never underflows `dS_dec`), and leaves each warp's 16 column
/// sums in `%f_c16..31` (untouched by `L_DS_PACKED`) for [`emit_step_decay_intra_reduce`] after
/// `L_DS_PACKED`. Otherwise (`eb == 4`) reads full-FP32 `dS_dec` from `%r_ds_addr` after
/// `emit_gradient_rows` and reduces immediately through `%r_dq_addr` into `%f_dintra`.
#[allow(clippy::too_many_arguments)]
fn emit_step_decay_intra(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    family: ProductPath,
    core_matrix: bool,
    dk: u32,
    width: u32,
    threads: u32,
    raw_f32: bool,
) {
    let req = spec.req;
    let hk = spec.key_heads();
    let eb = chunk_elem_bytes(req.dtype);
    let eb_shift = eb.trailing_zeros();
    let documents = documents_within(spec);
    let before = matches!(spec.readout, ChunkReadout::Before);
    let apart_ranks = match spec.readout {
        ChunkReadout::Apart { ranks } => Some(ranks),
        _ => None,
    };

    // 1. `CB[64, 64] = sum_s Q_s[64, dk] @ K_s[64, dk]^T` directly into `%f_c0..31`.
    emit_chunk_product(
        body, (family, core_matrix), SLICE, req.dtype, req.accurate, CHUNK, dk,
        "%r_sa_addr", 0, CHUNK, dk * eb, false,
        "%r_sb_addr", 0, CHUNK, dk * eb, RightOperand::KMajor,
        false, false,
    );
    if raw_f32 && dk < width {
        let async_mma = chunk_uses_async_mma(family, spec);
        let publish = |body: &mut Vec<Line>| {
            if async_mma {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        };
        for s in (dk..width).step_by(dk as usize) {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_off4", [vreg_op("%rd_q_c"), imm((s * eb) as u64)]));
            emit_stage_tile(
                body, Staged::tokens(req.dtype), "%rd_off4", "%r_sa_addr", (CHUNK, vreg_op("%r_valid")), (dk, dk),
                token_stride(hk, width), core_matrix, threads, &format!("SDQ_{s}"),
            );
            body.emit(Line::scalar(Alu::AddU64, "%rd_off4", [vreg_op("%rd_k_c"), imm((s * eb) as u64)]));
            emit_stage_tile(
                body, Staged::tokens(req.dtype), "%rd_off4", "%r_sb_addr", (CHUNK, vreg_op("%r_valid")), (dk, dk),
                token_stride(hk, width), core_matrix, threads, &format!("SDK_{s}"),
            );
            publish(body);
            if family == ProductPath::Wgmma {
                body.emit(Line::instruction(Typed::WgmmaFence));
            }
            emit_chunk_product(
                body, (family, core_matrix), SLICE, req.dtype, req.accurate, CHUNK, dk,
                "%r_sa_addr", 0, CHUNK, dk * eb, false,
                "%r_sb_addr", 0, CHUNK, dk * eb, RightOperand::KMajor,
                true, false,
            );
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        emit_stage_tile(
            body, Staged::tokens(req.dtype), "%rd_q_c", "%r_sa_addr", (CHUNK, vreg_op("%r_valid")), (dk, dk),
            token_stride(hk, width), core_matrix, threads, "SDQ_0",
        );
        emit_stage_tile(
            body, Staged::tokens(req.dtype), "%rd_k_c", "%r_sb_addr", (CHUNK, vreg_op("%r_valid")), (dk, dk),
            token_stride(hk, width), core_matrix, threads, "SDK_0",
        );
        publish(body);
    }

    // 2. Multiply by strict-lower `dS_dec` and run exact zero-subtraction 4-lane prefix scan per row.
    for (ri, row_r) in ["%r_row0", "%r_row1"].into_iter().enumerate() {
        if before {
            body.emit(Line::scalar(Alu::MaxU32, "%r_rlim", [vreg_op(&row_r), imm(1)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_rlim", [vreg_op("%r_rlim"), imm(1)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_rlim", [vreg_op(&row_r)]));
        }
        if raw_f32 {
            if documents {
                emit_document_first_row(body, "%r_dfirst", row_r);
            }
            if !spec.step_exponents {
                emit_query_exponent(body, spec.readout, row_r, None, &["%f_gi"], "%r_saddr");
            }
            if let Some(ranks) = apart_ranks {
                body.emit(Line::scalar(Alu::DivU32, "%r_j", [vreg_op(&row_r), imm(ranks as u64)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_j", [vreg_op("%r_j"), imm(ranks as u64)]));
            }
        }
        let emit_raw_dg_scale = |body: &mut Vec<Line>, dc: usize, ds_val: &str, m_reg: &str| {
            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
            emit_exp2_f32(body, "%f_dg", "%f_dg", req.accurate);
            body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), vreg_op(ds_val)]));
            if spec.gated {
                body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_dg"), vreg_op(STAGE_F32[2 + dc])]));
            }
            body.emit(Line::scalar(Alu::MulF32, m_reg, [vreg_op(m_reg), vreg_op("%f_dg")]));
        };
        let mask_lim = if raw_f32 && apart_ranks.is_some() { "%r_j" } else { "%r_rlim" };
        if raw_f32 && spec.step_exponents {
            // Walk groups 7..=0 to form exact zero-subtraction span sums `span(col, q(row))`,
            // scaling `%f_c*` in place before the forward 0..8 prefix scan below.
            let q_row = if before { emit_prior_query_row(body, row_r) } else { row_r };
            body.emit(Line::scalar(Alu::MovF32, STAGE_F32[4], [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            for g in (0..8u32).rev() {
                let m0 = format!("%f_c{}", g * 4 + (ri as u32) * 2);
                let m1 = format!("%f_c{}", g * 4 + (ri as u32) * 2 + 1);
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
                super::lanes::emit_span_group_4_f32(
                    body, "%r_g_addr", q_row, "%r_dc", STAGE_F32[4], STAGE_F32[0], STAGE_F32[1], STAGE_F32[5], g > 0,
                );
                emit_f32_swizzle_off(body, "%r_saddr", "%r_ds_addr", row_r, "%r_dc", CHUNK);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into(), "%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
                if spec.gated {
                    load_score_gates(body, "%r_dc", &STAGE_F32[2..4]);
                }
                for (dc, (m_reg, ds_val, span_reg)) in
                    [(&m0, "%f_qv", STAGE_F32[0]), (&m1, "%f_kv", STAGE_F32[1])].into_iter().enumerate()
                {
                    let col = if dc == 0 {
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_dc"), vreg_op(&mask_lim)]));
                        "%r_dc"
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_lc1", [vreg_op("%r_dc"), imm(1)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lc1"), vreg_op(&mask_lim)]));
                        "%r_lc1"
                    };
                    if documents {
                        body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op(&col), vreg_op("%r_dfirst")]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
                    }
                    body.emit(Line::scalar(Alu::MovF32, "%f_dg", [vreg_op(span_reg)]));
                    emit_raw_dg_scale(body, dc, ds_val, m_reg);
                    body.emit(Line::scalar(Alu::SelpF32, m_reg, [vreg_op(m_reg), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
                }
            }
        }
        body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        for g in 0..8u32 {
            let m0 = format!("%f_c{}", g * 4 + (ri as u32) * 2);
            let m1 = format!("%f_c{}", g * 4 + (ri as u32) * 2 + 1);
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_c2"), imm((g * 8) as u64)]));
            if !(raw_f32 && spec.step_exponents) {
                if raw_f32 {
                    emit_f32_swizzle_off(body, "%r_saddr", "%r_ds_addr", row_r, "%r_dc", CHUNK);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into(), "%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
                    if spec.gated {
                        load_score_gates(body, "%r_dc", &STAGE_F32[2..4]);
                    }
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_gptr", [vreg_op("%r_dc"), imm(4), vreg_op("%r_g_addr")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gj".into(), "%f_tmp".into()], addr: ins::Addr::from("%r_gptr") }));
                } else {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(eb_shift as u64)]));
                    emit_tile_addr(body, core_matrix, "%r_ds_addr", row_r, "%r_lcb", CHUNK, CHUNK * eb);
                    if eb == 4 {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into(), "%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
                    } else {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into()], addr: ins::Addr::from("%r_saddr") }));
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%r_pk0".into() }));
                        emit_unpack_16_to_f32(body, "%f_qv", req.dtype);
                        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
                        emit_unpack_16_to_f32(body, "%f_kv", req.dtype);
                    }
                }
                for (dc, (m_reg, ds_val, g_col)) in
                    [(&m0, "%f_qv", "%f_gj"), (&m1, "%f_kv", "%f_tmp")].into_iter().enumerate()
                {
                    let col = if dc == 0 {
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_dc"), vreg_op(&mask_lim)]));
                        "%r_dc"
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_lc1", [vreg_op("%r_dc"), imm(1)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lc1"), vreg_op(&mask_lim)]));
                        "%r_lc1"
                    };
                    if raw_f32 {
                        if documents {
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op(&col), vreg_op("%r_dfirst")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
                        }
                        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_gi"), vreg_op(&g_col)]));
                        emit_raw_dg_scale(body, dc, ds_val, m_reg);
                    } else {
                        body.emit(Line::scalar(Alu::MulF32, m_reg, [vreg_op(m_reg), vreg_op(ds_val)]));
                    }
                    body.emit(Line::scalar(Alu::SelpF32, m_reg, [vreg_op(m_reg), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
                }
            }
            // Zero-subtraction 4-lane prefix scan of `(m0, m1)` across `clane = 0..3`.
            body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(&m0), vreg_op(&m1)]));
            super::lanes::emit_warp_scan_up_f32(body, "%f_tmp", "%f_qv", "%r_clane", 2);
            super::lanes::emit_warp_shift_up1_f32(body, "%f_tmp", "%f_qv", "%r_clane");
            body.emit(Line::scalar(Alu::AddF32, "%f_qv", [vreg_op("%f_sum"), vreg_op("%f_qv")]));
            body.emit(Line::scalar(Alu::AddF32, &m0, [vreg_op("%f_qv"), vreg_op(&m0)]));
            body.emit(Line::scalar(Alu::AddF32, &m1, [vreg_op(&m0), vreg_op(&m1)]));
            if g < 7 {
                body.emit(Line::scalar(Alu::OrB32, "%r_idx", [vreg_op("%r_lane"), imm(3)]));
                body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_tmp")]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: vreg_op("%r_idx"), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_qv", [vreg_op("%b_shfl_out")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_qv")]));
            }
            // Keep prefix `P[row, t]` strictly where `t < upper_end(row)`.
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_dc"), vreg_op("%r_rlim")]));
            body.emit(Line::scalar(Alu::SelpF32, &m0, [vreg_op(&m0), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_lc1", [vreg_op("%r_dc"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lc1"), vreg_op("%r_rlim")]));
            body.emit(Line::scalar(Alu::SelpF32, &m1, [vreg_op(&m1), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_in")]));
        }
    }

    // 3. Fold both thread rows and all 8 `grp`s of the warp into 16 column sums on `grp == 0`.
    for g in 0..8u32 {
        for dc in 0..2u32 {
            let dst = format!("%f_c{}", g * 2 + dc);
            let s0 = format!("%f_c{}", g * 4 + dc);
            let s1 = format!("%f_c{}", g * 4 + 2 + dc);
            body.emit(Line::scalar(Alu::AddF32, &dst, [vreg_op(&s0), vreg_op(&s1)]));
            super::lanes::emit_strided_lane_sum(body, &dst, "%f_tmp", 8, 4);
        }
    }
    if raw_f32 {
        // Hold warp's 16 column sums in `%f_c16..31` across `L_DS_PACKED` (which touches `%f_c0..15`).
        for i in 0..16u32 {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_c{}", 16 + i), [vreg_op(&format!("%f_c{i}"))]));
        }
    } else {
        emit_step_decay_intra_reduce(body, "%r_dq_addr", 0);
    }
}

/// Finalizes per-stripe `step_dg = (dprev + dtotal) + (dnext + dintra)` in `ChunkBwdWyKey`
/// using the retired `%r_dq_addr` tile (`>= 4096 B`) after `dQ`/`dK` have been stored to HBM.
fn emit_step_decay_finish(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    family: ProductPath,
    core_matrix: bool,
    dk: u32,
    width: u32,
) {
    let req = spec.req;
    let eb = chunk_elem_bytes(req.dtype);
    let striped = dk < width;
    let before = matches!(spec.readout, ChunkReadout::Before);

    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    if eb == 4 {
        emit_step_decay_intra(body, spec, family, core_matrix, dk, width, THREADS, false);
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    // Deposit `p_row[0..64]` at `%r_dq_addr + 0`, `n_row[0..64]` at `%r_dq_addr + 256`,
    // and `dtotal` at `%r_dq_addr + 520`.
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lane"), imm(16)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_lane"), imm(4), vreg_op("%r_warp")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_idx"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dq_addr"), vreg_op("%r_soff")]));
    body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_p_row")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_n_row")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 256 } }));
    body.emit(Line::guarded("%p_t0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_dtotal")], addr: ins::Addr { base: vreg_op("%r_dq_addr"), offset: 520 } }));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    let rev_dir = if before { super::lanes::ScanDir::ReverseExcl } else { super::lanes::ScanDir::ReverseIncl };
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(32)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_SD_SCAN_DONE".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dq_addr"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 256 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kv".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 384 } }));
    super::lanes::emit_warp_scan_64_f32(body, super::lanes::ScanDir::ForwardExcl, "%f_qv", "%f_kv", "%f_sum");
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_qv")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 256 } }));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_kv")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 384 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gi".into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gj".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
    super::lanes::emit_warp_scan_64_f32(body, rev_dir, "%f_gi", "%f_gj", "%f_sum");
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_gi")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_gj")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
    body.emit(Line::Label("L_SD_SCAN_DONE".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(64)]));
    body.emit(Line::scalar(Alu::MovF32, "%f_kv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_qv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dq_addr"), vreg_op("%r_soff")]));
    body.emit(Line::guarded("%p_in", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::guarded("%p_in", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 256 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_gend".into()], addr: ins::Addr { base: vreg_op("%r_dq_addr"), offset: 520 } }));
    body.emit(Line::scalar(Alu::AddF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_gend")]));
    body.emit(Line::scalar(Alu::AddF32, "%f_qv", [vreg_op("%f_qv"), vreg_op("%f_dintra")]));
    body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_kv"), vreg_op("%f_qv")]));
    if striped {
        body.emit(Line::scalar(Alu::AddF32, "%f_head_sum", [vreg_op("%f_head_sum"), vreg_op("%f_sum")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_end", [vreg_op("%r_stripe"), imm((width - dk) as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_rowok", [vreg_op("%p_rowok"), vreg_op("%p_end")]));
    } else {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off4", [vreg_op("%r_tid"), imm((req.num_heads * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dg_c"), vreg_op("%rd_off4")]));
    let out_reg = if striped { "%f_head_sum" } else { "%f_sum" };
    body.emit(Line::guarded("%p_rowok", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(out_reg)], addr: ins::Addr::from("%rd_ptr") }));
}

/// Emits `ChunkBwdWyKey` under explicit [`NvidiaTargetFacts`].
pub fn emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, reg_decls, body) = build_chunk_bwd_wy_key_body(spec, facts)?;
    finalize_planned_recurrence_kernel(
        Emitter::ChunkBackwardWyKey,
        facts,
        planned,
        1,
        Some("smem_cbwd".into()),
        reg_decls,
        body,
    )
}

/// Assembles `ChunkBwdWyKey`'s planned metadata, registers, and PTX body without running protocol audit.
pub(super) fn build_chunk_bwd_wy_key_body(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, Vec<PtxRegDecl>, Vec<Line>), RecurrencePlanError> {
    let (planned, layout, beta_off) = plan_chunk_bwd_wy_key_internal(spec, facts)?;
    let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let (req, family) = (spec.req, plan.family);
    let (hv, hk) = (req.num_heads, spec.key_heads());
    let (eb, eb_shift, core_matrix) = chunk_layout_elem(family, spec);
    let (c, width, dk, dv, vq) = (plan.chunk_size, req.key_dim, plan.key_dim, req.value_dim, plan.value_block);
    let striped = dk < width;
    let decays = !matches!(req.decay, DecayKind::None);
    let documents = documents_within(spec);
    let g_off = layout.g_off;
    let ds_off = layout.ds_off;
    let dq_off = layout.dq_off;
    let dk_off = layout.dk_off;
    let dw_off = layout.dw_off;
    let sa_off = layout.sa_off;
    let sb_off = layout.sb_off;
    // The queries, the keys and the output's adjoint each have a tile of their own where the launch copies them
    // ahead and they fit beside the products (`resident_backward_tiles`, `wy_copies_ahead`): their copies are
    // issued before the state's products and land while those run. Otherwise each input is staged into the
    // stage it replaces, as it is needed.
    let prefetch = layout.k_off > layout.q_off;

    let mut body = Vec::<Line>::with_capacity(1100);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(&mut body, &[("%rd_vn", "p_v_new"), ("%rd_do", "p_do")]);
    if req.delta_rule {
        emit_load_global_ptr(&mut body, "%rd_dvn", "p_dv_new");
    }
    emit_chunk_tid_prologue(&mut body, spec, c);
    body.emit(Line::scalar(Alu::MovU32, "%r_cidx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bh", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_cidx"), vreg_op("%r_NC")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_bh"), vreg_op("%r_BH")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    // The value streams belong to the CTA's head across all key stripes.
    let io_eb = spec.io_dtype.element_bytes();
    let dv_b = u64::from(dv) * u64::from(io_eb);
    let mut columns = vec![("%rd_vn", "%r_h", dv_b), ("%rd_do", "%r_h", dv_b)];
    if req.delta_rule {
        columns.push(("%rd_dvn", "%r_h", dv_b));
    }
    emit_heads(&mut body, spec, &columns);
    // The chunk's tokens (`%r_valid`, fewer than `C` in a tail; a table's chunk of none exits before its tensor
    // memory) and its first token's row of the batch row's, `b T + t0`.
    emit_launch_chunk(&mut body, spec, c, "%rd_bht");

    emit_chunk_smem_setup(
        &mut body,
        "smem_cbwd",
        &[
            ("%r_g_addr", g_off),
            ("%r_ds_addr", ds_off),
            ("%r_dq_addr", dq_off),
            ("%r_dk_addr", dk_off),
            ("%r_dw_addr", dw_off),
        ],
    );
    // Per-key dS is still live across stripes; its exponent tile retires
    // after the intra-chunk products. For 16-bit head decay, scores narrow in place,
    // freeing the upper half of the fp32 score tile for the warp sums; for TF32 (`eb == 4`),
    // dS remains 16 KiB so warp sums reuse retired `dS` (`!striped`) or `g_addr` (`striped`).
    if req.decay == DecayKind::PerKeyDim || (decays && eb == 4 && striped) {
        body.emit(Line::scalar(Alu::MovU32, "%r_dgs_addr", [vreg_op("%r_g_addr")]));
    } else if decays && eb == 4 {
        body.emit(Line::scalar(Alu::MovU32, "%r_dgs_addr", [vreg_op("%r_ds_addr")]));
    } else if decays {
        body.emit(Line::scalar(Alu::AddU32, "%r_dgs_addr", [vreg_op("%r_ds_addr"), imm((c * c * 2) as u64)]));
    }

    emit_non_bw_lane_setup(&mut body);

    // Per-chunk global pointers, each operand's every head's row apart from the chunk's first, `%rd_bht`.
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_v_off", [vreg_op("%rd_bht"), imm(token_stride(hv, dv) * u64::from(io_eb))]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_vn_c", [vreg_op("%rd_vn"), vreg_op("%rd_v_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_do_c", [vreg_op("%rd_do"), vreg_op("%rd_v_off")]));
    if req.delta_rule {
        body.emit(Line::scalar(Alu::AddU64, "%rd_dvn_c", [vreg_op("%rd_dvn"), vreg_op("%rd_v_off")]));
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_bhc", [vreg_op("%r_bh"), vreg_op("%r_NC")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_cidx")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_bhc", [vreg_op("%rd_bhc"), vreg_op("%rd_tmp")]));
    let tape = spec.tape_dtype();
    let tape_bytes = tape.element_bytes();
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_h_off", [vreg_op("%rd_bhc"), imm(state_head_bytes(width, dv, tape_bytes))]));

    let threads = plan.threads_per_block;
    let single = vq == dv;
    let swizzled_f32 = true;
    let wy_tile = StatePairs::wy_adjoint_tile(family, req, dk, vq, striped);
    let in_output = matches!(wy_tile, Some(WyAdjointTile::Output(_)));
    let pairs = StatePairs::new(dk, vq, eb, threads, core_matrix, wy_tile.map(WyAdjointTile::smem_reg_and_keys), facts);
    // Derive each token stream's base from the stripe when the stream
    // becomes live. The decay and its gradient need no loop-carried
    // 64-bit pointers across the state products.
    let head = |body: &mut Vec<Line>, heads, index: &str, cols: u32, bytes: u32, names: &[&str]| {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_col_off", [vreg_op("%rd_bht"), imm(token_stride(heads, cols) * u64::from(bytes))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op(&index), imm((cols * bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_col_off", [vreg_op("%rd_col_off"), vreg_op("%rd_tmp")]));
        if striped && cols == width {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_stripe"), imm(bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_col_off", [vreg_op("%rd_col_off"), vreg_op("%rd_tmp")]));
        }
        for name in names {
            let ptr = format!("%rd_{name}_c");
            emit_load_global_ptr(body, &ptr, &format!("p_{name}"));
            body.emit(Line::scalar(Alu::AddU64, &ptr, [vreg_op(&ptr), vreg_op("%rd_col_off")]));
        }
    };
    // Single-value-block striped prefetching launches hold `dO` (and `V_new` when neither `dW`
    // scratch reuse nor KDA BF16 `vq < 128` off-diagonal TC needs `sa_off`) invariant across
    // stripes in `do_off`/`sa_off`, and double-buffer `(Q, K)` across stripes when `plan.stages == 2`.
    let kda_offdiag_eligible = req.dtype == MmaDType::Bf16
        && req.decay == DecayKind::PerKeyDim
        && dk == CHUNK
        && plan.threads_per_block == 128
        && !matches!(spec.readout, ChunkReadout::Apart { .. })
        && (family != ProductPath::Wgmma || core_matrix);
    let hoist_do = striped && prefetch && single;
    let hoist_v = hoist_do && !req.delta_rule && !(kda_offdiag_eligible && vq < 128);
    let qk_ring = hoist_do && plan.stages == 2;
    let async_v = prefetch && !hoist_v && !qk_ring;
    let do_off_in_dk = if in_output { pairs.shared() * vq * eb } else { 0 };
    // When `overlay_h_ds` (`!prefetch && single && !striped`, e.g. B300 `Dk=Dv=128` at `114,944 B`
    // = 2 CTAs/SM) leaves `[do_off_in_dk .. c*dk*4)` unused in `%r_dk_addr` until `dK`,
    // stage the output adjoint concurrently with the first value tile.
    let overlay_async = !prefetch
        && single
        && !striped
        && !spec.mixed_whole()
        && eb == 2
        && (vq * eb).is_multiple_of(16)
        && (dk * eb).is_multiple_of(16)
        && do_off_in_dk + c * vq * eb <= c * dk * 4
        && (pairs.shared() >= dk || ds_off >= sb_off + c * vq * eb);
    let qk_stride = layout.total_bytes.saturating_sub(layout.q_off);

    let copy_qk = |body: &mut Vec<Line>, stage_reg: Option<&str>, advance: u64, (q_tag, k_tag): (&str, &str)| {
        head(body, hk, "%r_hk", width, eb, &["q", "k"]);
        if advance > 0 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_q_c", [vreg_op("%rd_q_c"), imm(advance)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_k_c", [vreg_op("%rd_k_c"), imm(advance)]));
        }
        for (src, dst, at, tag) in [("%rd_q_c", "%r_sa_addr", layout.q_off, q_tag),
                                    ("%rd_k_c", "%r_sb_addr", layout.k_off, k_tag)] {
            if let Some(sreg) = stage_reg {
                body.emit(Line::scalar(Alu::MadLoU32, &dst, [vreg_op(&sreg), imm(qk_stride as u64), imm(at as u64)]));
                body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op("%r_smem_base"), vreg_op(dst)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, &dst, [vreg_op("%r_smem_base"), imm(at as u64)]));
            }
            emit_copy_rows(body, src, dst, c, dk * eb, dk * eb, token_stride(hk, width) * u64::from(eb), core_matrix,
                           Tail::Zeros("%r_valid"), threads, tag);
        }
        emit_cp_async_commit(body);
    };

    // Each stripe consumes the same score gradient. The first forms and packs it; the others
    // restart just the key-indexed accumulators and advance their global pointers by one stripe.
    if spec.gated {
        body.emit(Line::scalar(Alu::AddU32, "%r_beta_addr", [vreg_op("%r_smem_base"), imm(beta_off as u64)]));
        head(&mut body, hv, "%r_h", 1, 4, &["beta"]);
        emit_stage_chunk_head_vec(&mut body, ("%rd_beta_c", None, "%r_beta_addr"), (hv, false, false), "L_BETA_DONE");
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    if striped {
        body.emit(Line::scalar(Alu::MovU32, "%r_stripe", [imm(0)]));
        if matches!(req.decay, DecayKind::PerHead) {
            body.emit(Line::scalar(Alu::MovF32, "%f_head_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    }
    if hoist_do {
        body.emit(Line::scalar(Alu::AddU32, "%r_do_addr", [vreg_op("%r_smem_base"), imm(layout.do_off as u64)]));
        emit_copy_rows(&mut body, "%rd_do_c", "%r_do_addr", c, vq * eb, vq * eb, token_stride(hv, dv) * u64::from(eb),
                       core_matrix, Tail::Zeros("%r_valid"), threads, "DOP");
        if hoist_v {
            body.emit(Line::scalar(Alu::AddU32, "%r_sa_addr", [vreg_op("%r_smem_base"), imm(sa_off as u64)]));
            emit_copy_rows(&mut body, "%rd_vn_c", "%r_sa_addr", c, vq * eb, vq * eb, token_stride(hv, dv) * u64::from(eb),
                           core_matrix, Tail::Zeros("%r_valid"), threads, "VNP");
        }
        emit_cp_async_commit(&mut body);
    }
    if qk_ring {
        body.emit(Line::scalar(Alu::MovU32, "%r_qpar", [imm(0)]));
        copy_qk(&mut body, None, 0, ("QP0", "KP0"));
    }
    if striped {
        body.emit(Line::Label("L_KEY_STRIPE".into()));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_first_stripe", [vreg_op("%r_stripe"), imm(0)]));
    }
    // The stages' addresses, which the queries and keys take after the products where they have tiles of their own.
    body.emit(Line::scalar(Alu::AddU32, "%r_sa_addr", [vreg_op("%r_smem_base"), imm(sa_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sb_addr", [vreg_op("%r_smem_base"), imm(sb_off as u64)]));
    let held_dw = req.delta_rule && !single;
    if !single {
        let zero_quads = (sa_off - ds_off) / 16;
        body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
        if striped {
            body.emit(Line::guarded("%p_first_stripe", true, Typed::Scalar { op: Alu::AddU32, dst: "%r_i".into(), srcs: vec![vreg_op("%r_i"), imm(((dq_off - ds_off) / 16) as u64)] }));
        }
        body.emit(Line::Label("L_ZACC".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(zero_quads as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ZACCE".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_ds_addr"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp"), vreg_op("%f_tmp"), vreg_op("%f_tmp"), vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_ZACC".into() }));
        body.emit(Line::Label("L_ZACCE".into()));
    }

    if qk_ring {
        // Overlap the next stripe's `(Q, K)` copy into the alternate stage while this stripe runs.
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_stripe"), imm(dk as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_has_next", [vreg_op("%r_tmp"), imm(width as u64)]));
        body.emit(Line::guarded("%p_has_next", true, Typed::Bra { target: "L_QK_NO_NEXT".into() }));
        body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_qpar"), imm(1)]));
        copy_qk(&mut body, Some("%r_tmp"), u64::from(dk) * u64::from(eb), ("QP", "KP"));
        body.emit(Line::Label("L_QK_NO_NEXT".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_sa_addr", [vreg_op("%r_smem_base"), imm(sa_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sb_addr", [vreg_op("%r_smem_base"), imm(sb_off as u64)]));
    } else if prefetch {
        // The queries and keys, copied into their own tiles while the state's products run, each addressed
        // through a stage's register until the stages take theirs: no address of theirs stays live across the
        // products.
        copy_qk(&mut body, None, 0, ("QP", "KP"));
        body.emit(Line::scalar(Alu::AddU32, "%r_sa_addr", [vreg_op("%r_smem_base"), imm(sa_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sb_addr", [vreg_op("%r_smem_base"), imm(sb_off as u64)]));
    }

    // State partials accumulate across all value blocks before the key reduction.
    if decays {
        for g in 0..pairs.groups() {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_state{g}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    }

    // A full-width product has no back edge. Drop its loop-carried
    // pointers before the state and adjoint fragments become live.
    if !single {
        body.emit(Line::scalar(Alu::MovU32, "%r_voff", [imm(0)]));
        body.emit(Line::Label("L_VLOOP".into()));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_voff_16", [vreg_op("%r_voff"), imm(io_eb as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_voff_tape", [vreg_op("%r_voff"), imm(tape_bytes as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_voff_tape", [imm(0)]));
    }
    for stream in ["do", "vn"].into_iter().chain(req.delta_rule.then_some("dvn")) {
        let src = vreg_op(&format!("%rd_{stream}_c"));
        let dst = format!("%rd_{stream}_v");
        body.emit(if single {
            Line::scalar(Alu::MovU64, &dst, [src])
        } else {
            Line::scalar(Alu::AddU64, &dst, [src, vreg_op("%rd_voff_16")])
        });
    }
    // H and its adjoint use the same [head, chunk, key, value] index.
    // Only the byte offset, shared by both, spans the key walk.
    if striped {
        emit_wide_index_bytes(&mut body, "%rd_tmp", "%r_stripe", u64::from(dv) * u64::from(tape_bytes));
        body.emit(Line::scalar(Alu::AddU64, "%rd_voff_tape", [vreg_op("%rd_voff_tape"), vreg_op("%rd_tmp")]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_voff_tape", [vreg_op("%rd_voff_tape"), vreg_op("%rd_h_off")]));
    for (ptr, source) in [("%rd_hc_v", "p_h_chunks"), ("%rd_dhc_v", "p_dh_chunks")] {
        emit_load_global_ptr(&mut body, ptr, source);
        body.emit(Line::scalar(Alu::AddU64, ptr, [vreg_op(ptr), vreg_op("%rd_voff_tape")]));
    }

    // Operands turn over one at a time: dV and H, dO and H, dO and V,
    // V and dH. Keep V in place for the last two contractions.
    let async_mma = chunk_uses_async_mma(family, spec);
    let publish = |body: &mut Vec<Line>| {
        if async_mma {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    };
    let tokens = |body: &mut Vec<Line>, src, dst, label| {
        emit_stage_tile(body, Staged::spec_tokens(spec), src, dst, (c, vreg_op("%r_valid")), (vq, vq), token_stride(hv, dv),
                        core_matrix, threads, label);
        publish(body);
    };
    // A token tile copied into its own tile as one group of `cp.async` copies, waited on where it is read.
    let copied = |body: &mut Vec<Line>, src: &str, dst: &str, label: &str| {
        emit_copy_rows(body, src, dst, c, vq * eb, vq * eb, token_stride(hv, dv) * u64::from(eb), core_matrix,
                       Tail::Zeros("%r_valid"), threads, label);
        emit_cp_async_commit(body);
    };
    let arrived = |body: &mut Vec<Line>, pending: u32| {
        emit_cp_async_wait(body, pending);
        publish(body);
    };
    // `a`'s rows by `b`'s into `dst`; an adjoint product's dH held in registers is staged a chunk at a
    // time into `spill`, a retired tile of a chunk's rows. The other products use both operands in place at
    // their full widths.
    let mut slice_widths = Vec::new();
    let mut product = |body: &mut Vec<Line>, dst: &str, sign: SmemAccumMode, adjoint: bool, columns: u32,
                   (a, b, spill, rhs): (&str, &str, &str, RightOperand), sync_after: bool| {
        let resident = if adjoint && pairs.shared() < columns { c.min(columns) } else { columns };
        let span = product_columns(family, req.dtype, resident);
        for offset in (0..columns).step_by(span as usize) {
            let n = (columns - offset).min(span);
            let is_last = offset + n >= columns;
            slice_widths.push(n);
            let (a, b, start, b_rows) = if !adjoint {
                let slice = slice_byte_offset(offset, columns, vq * eb, false, core_matrix, eb);
                (a, b, slice, columns)
            } else if let Some(tile) = pairs.tile(offset) {
                let slice = slice_byte_offset(offset, pairs.shared(), vq * eb, false, core_matrix, eb);
                (a, tile, slice, pairs.shared())
            } else {
                pairs.packets(body, offset, n, |body, _, word, pred| pairs.store(body, spill, n, word, pred));
                publish(body);
                (a, spill, 0, n)
            };
            emit_chunk_product(
                body, (family, core_matrix), SLICE, req.dtype, req.accurate, n, vq,
                a, 0, c, vq * eb, false,
                b, start, b_rows, vq * eb, rhs,
                false, false,
            );
            if adjoint && in_output && offset == 0 {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            if single && matches!(sign, SmemAccumMode::Sub) {
                use super::chunk_fwd::{ProductOutput, emit_store_product};
                let tag = format!("DW_V4_{offset}");
                // `%r_dq_addr` (`c * dk * 4` B) is untouched before `dQ` (`single == true`), so
                // every `n`-column `dW` slice drains coalesced 16B `v4.b32` via disjoint
                // `%r_dq_addr + offset * 128` (`c * dk * 2` B total) with zero pre-barriers.
                let scratch = if io_eb == 2 && n.is_multiple_of(8) {
                    let sc_reg = if offset == 0 {
                        "%r_dq_addr"
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_dq_addr"), imm((offset * 128) as u64)]));
                        "%r_da"
                    };
                    Some((sc_reg, tag.as_str(), false))
                } else {
                    None
                };
                emit_store_product(body, family, (req.dtype, spec.io_dtype), n, offset, dk, token_stride(hv, width), ProductOutput::Negated, scratch);
                if is_last && sync_after {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
            } else {
                emit_drain_tc_to_smem_f32(
                    body, family, req.dtype, n, dst, 0, offset, columns, (!single).then_some(sign), swizzled_f32,
                );
                let reuses_spill = adjoint && pairs.tile(offset).is_none();
                if (reuses_spill && !is_last) || (is_last && sync_after) {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
            }
        }
    };
    if (prefetch && !hoist_do) || overlay_async {
        // In issue order, stage both independent operands while the state pairs load.
        if req.delta_rule {
            copied(&mut body, "%rd_dvn_v", "%r_sa_addr", "DVNP");
        }
        if overlay_async {
            body.emit(Line::scalar(Alu::AddU32, "%r_do_addr", [vreg_op("%r_dk_addr"), imm(do_off_in_dk as u64)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_do_addr", [vreg_op("%r_smem_base"), imm(layout.do_off as u64)]));
        }
        copied(&mut body, "%rd_do_v", "%r_do_addr", "DOP");
        if !req.delta_rule {
            copied(&mut body, "%rd_vn_v", "%r_sa_addr", "VNP");
        }
    } else if hoist_do && async_v {
        if req.delta_rule {
            copied(&mut body, "%rd_dvn_v", "%r_sa_addr", "DVNP");
        } else {
            copied(&mut body, "%rd_vn_v", "%r_sa_addr", "VNP");
        }
    }
    let state_rhs = pairs.stage(&mut body, req, tape);
    if hoist_do {
        if qk_ring || !async_v || !req.delta_rule {
            body.emit(Line::guarded("%p_first_stripe", true, Typed::Bra { target: "L_P0_DONE".into() }));
            emit_cp_async_wait(&mut body, if qk_ring { 2 } else { 1 });
            body.emit(Line::Label("L_P0_DONE".into()));
            if !req.delta_rule {
                publish(&mut body);
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_do_addr", [vreg_op("%r_smem_base"), imm(layout.do_off as u64)]));
    }
    if req.delta_rule {
        if (prefetch && !hoist_do) || overlay_async {
            arrived(&mut body, 1);
        } else if hoist_do && async_v {
            arrived(&mut body, 0);
        } else {
            tokens(&mut body, "%rd_dvn_v", "%r_sa_addr", "DVNV");
        }
        if single {
            head(&mut body, hv, "%r_h", width, io_eb, &["dw"]);
            body.emit(Line::scalar(Alu::MovU64, "%rd_dst", [vreg_op("%rd_dw_c")]));
        }
        product(&mut body, "%r_dw_addr", SmemAccumMode::Sub, false, dk, ("%r_sa_addr", "%r_sb_addr", "", state_rhs), true);
        if async_v || overlay_async {
            // The dW drain retires the value adjoint. Its replacement can
            // run beside dQ whether dO owns a stage or borrows the dK tail.
            copied(&mut body, "%rd_vn_v", "%r_sa_addr", "VNP");
        }
    }
    // The output's adjoint, the state's queries' (`dQ`), then the new values, the scores' (`dS`) and the keys'.
    let (output, values) = if prefetch || overlay_async { ("%r_do_addr", "%r_sa_addr") } else { ("%r_sa_addr", "%r_sb_addr") };
    let pending_values = async_v || overlay_async;
    if !hoist_do && pending_values {
        // dO and the replacement V belong to consecutive groups. Only
        // the older group must retire before the state multiplication.
        arrived(&mut body, 1);
        if prefetch {
            body.emit(Line::scalar(Alu::AddU32, "%r_do_addr", [vreg_op("%r_smem_base"), imm(layout.do_off as u64)]));
        }
    } else if !prefetch {
        tokens(&mut body, "%rd_do_v", "%r_sa_addr", "DOV");
    }
    product(&mut body, "%r_dq_addr", SmemAccumMode::Add, false, dk, (output, "%r_sb_addr", "", state_rhs), !pending_values);
    if pending_values {
        arrived(&mut body, 0);
    } else if !hoist_v {
        // The value adjoint occupied this slot until dW consumed it.
        tokens(&mut body, "%rd_vn_v", values, "VNV");
    }
    if striped {
        body.emit(Line::guarded("%p_first_stripe", true, Typed::Bra { target: "L_DS_HELD".into() }));
    }
    // `%r_ds_addr` is disjoint from `V_new`, `dH`, and `%r_dk_addr`, and `dK` runs `bar.sync 0`
    // after each value block, so `dS` needs no trailing barrier unless `dH` overwrites `output` or
    // `overlay_async` drains `dK` into `%r_dk_addr` without an `in_output` pre-drain barrier.
    let ds_sync_after = (!prefetch && !overlay_async && pairs.shared() < dk)
        || (overlay_async && !in_output);
    product(&mut body, "%r_ds_addr", SmemAccumMode::Add, false, c, (output, values, "", RightOperand::KMajor), ds_sync_after);
    if striped {
        body.emit(Line::Label("L_DS_HELD".into()));
    }
    // A retired stage holds dH's later tiles: `sb_off` (`H_c`, retired after `dQ`) when prefetching
    // or `overlay_async`, or `output` (`sa_off`) when staging sequentially.
    let spill = if prefetch || overlay_async { "%r_sb_addr" } else { output };
    product(&mut body, "%r_dk_addr", SmemAccumMode::Add, true, dk, (values, "", spill, state_rhs), true);
    if !single {
        body.emit(Line::scalar(Alu::AddU32, "%r_voff", [vreg_op("%r_voff"), imm(vq.into())]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_voff"), imm(dv.into())]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_VLOOP".into() }));
    }
    if decays {
        // `%r_sb_addr` (`sb_off`) is retired after `L_VLOOP` and spans `>= dk * 4` bytes, keeping
        // any hoisted `V_new` at `%r_sa_addr` intact across stripes.
        pairs.finish(&mut body, "%r_sb_addr");
        // Only now can the exponents replace the last packed adjoint.
        let per_head = req.decay == DecayKind::PerHead;
        head(&mut body, hv, "%r_h", if per_head { 1 } else { width }, 4, &["g", "dg"]);
        if per_head {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(c as u64)]));
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_G_DONE".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tid"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_addr"), vreg_op("%r_soff")]));
            if spec.step_exponents {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), vreg_op("%r_valid")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_tid")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(token_stride(hv, 1) * 4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g_c"), vreg_op("%rd_off")]));
                body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::guarded("%p_rowok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
            } else {
                // A tail's tokens past its last hold the last one's exponent: no decay past it.
                body.emit(Line::scalar(Alu::MinU32, "%r_tmp", [vreg_op("%r_tid"), vreg_op("%r_last")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(token_stride(hv, 1) * 4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g_c"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
            }
            body.emit(Line::Label("L_G_DONE".into()));
            if spec.step_exponents && documents {
                super::heads::emit_zero_mid_chunk_resets(&mut body, "%r_g_addr");
            }
        } else {
            emit_stage_tile(&mut body, Staged::Exponents, "%rd_g_c", "%r_g_addr", (c, vreg_op("%r_last")), (dk, dk),
                            token_stride(hv, width), false, threads, "GPKD");
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    // Only a direct dW store needs a token pointer beside the packed adjoint.
    if !prefetch {
        head(&mut body, hk, "%r_hk", width, io_eb, &["q", "k"]);
    }
    head(&mut body, hv, "%r_h", width, io_eb, if held_dw { &["dq", "dk", "dw"] } else { &["dq", "dk"] });
    // 2. Scale inter-chunk `dQ_inter[i, d] *= exp2(gq[i, d])` (the readout's query exponent), `dK_inter[i, d] *=
    //    exp2(g_end[d] - g[i, d])`, and stage `Q_c[C, dk]` into `stage_a` and `K_c[C, dk]` into `stage_b`: a packed
    //    chunk's `dQ_inter` past its first document zero (the entering state its first document's) and `dK_inter`
    //    before its last document zero (the leaving state its last's).
    if qk_ring {
        body.emit(Line::guarded("%p_has_next", true, Typed::Bra { target: "L_QKW_LAST".into() }));
        emit_cp_async_wait(&mut body, 1);
        body.emit(Line::instruction(Typed::Bra { target: "L_QKW_DONE".into() }));
        body.emit(Line::Label("L_QKW_LAST".into()));
        emit_cp_async_wait(&mut body, 0);
        body.emit(Line::Label("L_QKW_DONE".into()));
        publish(&mut body);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sa_addr", [vreg_op("%r_qpar"), imm(qk_stride as u64), imm(layout.q_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sa_addr", [vreg_op("%r_smem_base"), vreg_op("%r_sa_addr")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sb_addr", [vreg_op("%r_qpar"), imm(qk_stride as u64), imm(layout.k_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sb_addr", [vreg_op("%r_smem_base"), vreg_op("%r_sb_addr")]));
    } else if prefetch {
        if hoist_v {
            arrived(&mut body, 0);
        }
        // Copied into their own tiles while the products ran, and waited on before reading.
        body.emit(Line::scalar(Alu::AddU32, "%r_sa_addr", [vreg_op("%r_smem_base"), imm(layout.q_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sb_addr", [vreg_op("%r_smem_base"), imm(layout.k_off as u64)]));
    } else {
        emit_stage_tile(
            &mut body, Staged::spec_tokens(spec), "%rd_q_c", "%r_sa_addr", (c, vreg_op("%r_valid")), (dk, dk), token_stride(hk, width),
            core_matrix, plan.threads_per_block, "QC",
        );
        emit_stage_tile(
            &mut body, Staged::spec_tokens(spec), "%rd_k_c", "%r_sb_addr", (c, vreg_op("%r_valid")), (dk, dk), token_stride(hk, width),
            core_matrix, plan.threads_per_block, "KC",
        );
        publish(&mut body);
    }
    if decays || documents || spec.gated {
        if spec.step_decay {
            scale_inter_step_decay(&mut body, spec, core_matrix, dk, c, threads / 32);
        } else {
            scale_inter(&mut body, spec, core_matrix, false, dk, c, threads / 32);
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    // 3. Intra-chunk `dQ_intra` & `dK_intra`:
    //    - `PerHead`/`None`: pack causal decayed `dS[C, C]` into `smem_ds` (16-bit) and execute
    //      tensor-core `dQ += dS @ K_c` and `dK += dS^T @ Q_c`!
    //    - `PerKeyDim` (KDA): exact FP32 relative-exponent accumulation with zero `exp2(-g)` overflow,
    //      using tensor-core off-diagonal contractions (`wgmma.m64n16k16` on Hopper, `ldmatrix.x4` +
    //      `mma.sync.m16n8k16` on Blackwell/Ampere/Ada) whenever 16 KiB of dead stage SMEM is free.
    let offdiag_tc = if kda_offdiag_eligible {
        if prefetch && vq >= 128 {
            Some(gram::OffDiagTc { family, ds16_off: sb_off, scratch_off: sb_off + 8192, scratch_pitch: CHUNK, col_off: 0 })
        } else if prefetch {
            debug_assert!(!hoist_v, "hoist_v must yield sa_off for KDA vq < 128 offdiag_tc");
            Some(gram::OffDiagTc { family, ds16_off: sa_off, scratch_off: sb_off, scratch_pitch: CHUNK, col_off: 0 })
        } else if vq >= 128 {
            Some(gram::OffDiagTc { family, ds16_off: sa_off + 8192, scratch_off: sb_off + 8192, scratch_pitch: CHUNK, col_off: 0 })
        } else {
            None
        }
    } else {
        None
    };
    if matches!(req.decay, DecayKind::PerKeyDim) {
        let keys = gram::Gradient::Readout { width: dk };
        gram::pull(&mut body, spec, core_matrix, plan.threads_per_block, keys, offdiag_tc);
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    } else {
        // For 16-bit `step_decay` (both unstriped and striped), evaluate full-head intra-chunk
        // `M = CB * dS_raw * 2^(g_q - g)` in FP32 on stripe 0 BEFORE `dS` narrows to 16-bit
        // (eliminates F16 underflow on steep decays across all key stripes).
        let early_sd_intra = spec.step_decay && eb == 2;
        if striped {
            body.emit(Line::guarded("%p_first_stripe", true, Typed::Bra { target: "L_DS_PACKED".into() }));
        }
        if early_sd_intra {
            if qk_ring {
                head(&mut body, hk, "%r_hk", width, eb, &["q", "k"]);
            }
            emit_step_decay_intra(&mut body, spec, family, core_matrix, dk, width, threads, true);
        }
        // A lane keeps four consecutive columns, including their exponents,
        // across its rows. Retain the packed quads until every fp32 read has
        // retired, then reuse the same tile for the tensor operands.
        let rows = threads * 4 / c;
        let scores = [STAGE_F32[0], STAGE_F32[1], STAGE_F32[2], STAGE_F32[3]];
        let columns = &STAGE_F32[4..8];
        let gates = &STAGE_F32[12..16];
        body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_tid"), imm((c / 4) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(2)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_dr", [vreg_op("%r_tid"), imm((c / 4) as u64)]));
        if spec.gated {
            load_score_gates(&mut body, "%r_lc", gates);
        }
        if decays && !spec.step_exponents {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gptr", [vreg_op("%r_lc"), imm(4), vreg_op("%r_g_addr")]));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_gptr", columns)));
        }
        for i in 0..(c / rows) {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_dr"), imm((i * rows) as u64)]));
            if decays && spec.step_exponents {
                let q_row = if spec.readout == ChunkReadout::Before {
                    emit_prior_query_row(&mut body, "%r_lr")
                } else {
                    "%r_lr"
                };
                super::lanes::emit_span_quad_16_f32(
                    &mut body,
                    "%r_g_addr",
                    q_row,
                    "%r_lc",
                    [columns[0], columns[1], columns[2], columns[3]],
                    STAGE_F32[8],
                );
            }
            emit_f32_swizzle_off(&mut body, "%r_saddr", "%r_ds_addr", "%r_lr", "%r_lc", c);
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &scores)));
            score_row(&mut body, spec, "%r_lr");
            for (col, score) in scores.iter().enumerate() {
                body.emit(Line::scalar(Alu::AddU32, "%r_lc1", [vreg_op("%r_lc"), imm(col as u64)]));
                weigh_score(&mut body, spec, "%r_lr", "%r_lc1", score, (columns[col], gates[col]), 1.0);
            }
            if eb == 4 {
                for (col, score) in scores.iter().enumerate() {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_c{}", i * 4 + col as u32), [vreg_op(&score)]));
                }
            } else {
                emit_pack_quad(&mut body, scores, req.dtype);
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_c{}", i * 2), [vreg_op("%r_pk0")]));
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_c{}", i * 2 + 1), [vreg_op("%r_pk1")]));
            }
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(eb_shift as u64)]));
        for i in 0..(c / rows) {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_dr"), imm((i * rows) as u64)]));
            emit_tile_addr(&mut body, core_matrix, "%r_ds_addr", "%r_lr", "%r_lcb", c, c * eb);
            if eb == 4 {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_c{}", i * 4)), vreg_op(&format!("%f_c{}", i * 4 + 1)), vreg_op(&format!("%f_c{}", i * 4 + 2)), vreg_op(&format!("%f_c{}", i * 4 + 3))], addr: ins::Addr::from("%r_saddr") }));
            } else {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_c{}", i * 2)), vreg_op(&format!("%f_c{}", i * 2 + 1))], addr: ins::Addr::from("%r_saddr") }));
            }
        }
        publish(&mut body);
        if early_sd_intra {
            emit_step_decay_intra_reduce(&mut body, "%r_dgs_addr", 16);
        }

        if striped {
            body.emit(Line::Label("L_DS_PACKED".into()));
            if early_sd_intra {
                body.emit(Line::guarded("%p_first_stripe", true, Typed::Scalar { op: Alu::MovF32, dst: "%f_dintra".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
            }
        }
        // Tensor-core `dQ[64, dk] += dS[64, 64] @ K_c[64, dk]` (`b_mn = true`!)
        // and `dK[64, dk] += dS^T[64, 64] @ Q_c[64, dk]` (`a_mn = true, b_mn = true`!).
        // `%r_dq_addr` and `%r_dk_addr` are disjoint and all MMA inputs are read-only, so one
        // barrier after the entire loop suffices.
        let mut d_o = 0u32;
        while d_o < dk {
            let nt = product_columns(family, req.dtype, dk - d_o);
            slice_widths.push(nt);
            let kq_sl = slice_byte_offset(d_o, c, dk * eb, true, core_matrix, eb);
            emit_chunk_product(&mut body, (family, core_matrix), SLICE, req.dtype, req.accurate, nt, c, "%r_ds_addr", 0, c, c * eb, false, "%r_sb_addr", kq_sl, c, dk * eb, RightOperand::NMajor, false, false);
            emit_drain_tc_to_smem_f32(&mut body, family, req.dtype, nt, "%r_dq_addr", 0, d_o, dk, Some(SmemAccumMode::Add), swizzled_f32);
            emit_chunk_product(&mut body, (family, core_matrix), SLICE, req.dtype, req.accurate, nt, c, "%r_ds_addr", 0, c, c * eb, true, "%r_sa_addr", kq_sl, c, dk * eb, RightOperand::NMajor, false, false);
            emit_drain_tc_to_smem_f32(&mut body, family, req.dtype, nt, "%r_dk_addr", 0, d_o, dk, Some(SmemAccumMode::Add), swizzled_f32);
            d_o += nt;
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    if decays && !spec.step_decay {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_i", [vreg_op("%r_warp"), imm(dk as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_i", [vreg_op("%r_lane"), imm(4), vreg_op("%r_i")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(4), vreg_op("%r_dgs_addr")]));
        for base in (0..dk).step_by(KEYS_PER_WARP as usize) {
            let sums = end_gradients(base);
            let pred = if dk - base < KEYS_PER_WARP {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lane"), imm(((dk - base) / 4) as u64)]));
                Some("%p_in")
            } else {
                None
            };
            body.emit(Line::predicated(pred, Typed::write(ins::Space::Shared, PtxTy::F32, ("%r_saddr", base * 4), &sums)));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    emit_gradient_rows(&mut body, spec, core_matrix, dk, plan.threads_per_block, held_dw);

    if spec.step_decay {
        emit_step_decay_finish(&mut body, spec, family, core_matrix, dk, width);
    }

    if striped {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        if qk_ring {
            body.emit(Line::scalar(Alu::XorB32, "%r_qpar", [vreg_op("%r_qpar"), imm(1)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_stripe", [vreg_op("%r_stripe"), imm(dk as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_stripe"), imm(width as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_KEY_STRIPE".into() }));
    }

    emit_pdl_exit(&mut body, req.uses_pdl);

    let mut extra_f32 = vec!["%f_sum", "%f_qv", "%f_kv", "%f_gj", "%f_gend", "%f_head_sum"];
    if spec.step_decay {
        extra_f32.extend(["%f_p_row", "%f_n_row", "%f_dtotal", "%f_dintra"]);
    }
    let mut reg_decls = chunk_base_registers(
        &["%p_vdone", "%p_ddone", "%p_end", "%p_first_stripe", "%p_has_next"],
        &[
            "%r_cidx", "%r_voff", "%r_vi", "%r_stripe", "%r_qpar", "%r_beta_addr", "%r_ds_addr",
            "%r_dq_addr", "%r_dk_addr", "%r_dw_addr", "%r_sa_addr", "%r_sb_addr", "%r_dgs_addr",
            "%r_do_addr", "%r_dpar", "%r_j", "%r_d", "%r_lc1", "%r_dcb", "%r_soff2", "%r_gptr",
        ],
        &[
            "%rd_vn", "%rd_do", "%rd_dvn", "%rd_bht", "%rd_dst", "%rd_col_off", "%rd_q_c",
            "%rd_k_c", "%rd_dq_c", "%rd_dk_c", "%rd_dw_c", "%rd_v_off", "%rd_vn_c", "%rd_do_c",
            "%rd_dvn_c", "%rd_bhc", "%rd_h_off", "%rd_g_c", "%rd_dg_c", "%rd_beta_c",
            "%rd_voff_16", "%rd_voff_tape", "%rd_do_v", "%rd_vn_v", "%rd_hc_v", "%rd_dhc_v",
            "%rd_dvn_v", "%rd_off4",
        ],
        &extra_f32,
        (family, req.dtype),
        slice_widths,
    );
    reg_decls.extend([
        PtxRegDecl::bank(PtxType::F32, "%f_state", pairs.groups()),
        PtxRegDecl::bank(PtxType::F32, "%f_end", 4 * dk.div_ceil(KEYS_PER_WARP)),
        PtxRegDecl::bank(PtxType::B32, "%b_adj", pairs.words()),
        PtxRegDecl::named(PtxType::B32, &["%b_t"]),
    ]);
    if req.decay == DecayKind::PerKeyDim {
        reg_decls.extend(gram::registers(offdiag_tc.map_or(0, gram::OffDiagTc::acc_regs)));
    } else {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]));
    }
    reg_decls.extend(accurate_reg_decls(req, eb));

    Ok((planned, reg_decls, body))
}

/// Store one stripe of token gradients. A warp owns a row and works in quads,
/// using the fp32 derivatives it has just loaded for the decay derivative too.
/// When a key row spans stripes, lane r holds row r's subtotal for its warp.
fn emit_gradient_rows(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, core: bool, dk: u32, threads: u32, held_dw: bool,
) {
    use crate::codegen::recurrence::lanes::emit_lane_sum;

    let req = spec.req;
    let eb = chunk_elem_bytes(req.dtype);
    let eb_shift = eb.trailing_zeros();
    let io_eb = spec.io_dtype.element_bytes();
    let width = req.key_dim;
    let striped = dk < width;
    let before = matches!(spec.readout, ChunkReadout::Before);
    let emit_dg = req.decay != DecayKind::None && !spec.step_decay;
    let per_head = emit_dg && matches!(req.decay, DecayKind::PerHead);
    let stride = token_stride(req.num_heads, width) * u64::from(io_eb);
    let step = threads / 32;
    let dq = ["%f_c0", "%f_c1", "%f_c2", "%f_c3"];
    let dk_bar = ["%f_c4", "%f_c5", "%f_c6", "%f_c7"];
    let dw = ["%f_c8", "%f_c9", "%f_c10", "%f_c11"];
    let query = ["%f_c12", "%f_c13", "%f_c14", "%f_c15"];
    let key = ["%f_c16", "%f_c17", "%f_c18", "%f_c19"];
    let end = ["%f_c20", "%f_c21", "%f_c22", "%f_c23"];
    let dg = ["%f_c24", "%f_c25", "%f_c26", "%f_c27"];
    let floats = |body: &mut Vec<Line>, base: &str, row: &str, regs: [&str; 4]| {
        emit_f32_swizzle_off(body, "%r_saddr", base, row, "%r_lc", dk);
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &regs)));
    };
    body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_warp")]));
    body.emit(Line::Label("L_GRAD_ROW".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_GRAD_END".into() }));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_lr")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), imm(stride)]));
    if per_head {
        body.emit(Line::scalar(Alu::DivU32, "%r_idx", [vreg_op("%r_lr"), imm(step as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_lane"), vreg_op("%r_idx")]));
        if !striped {
            body.emit(Line::scalar(Alu::MovF32, "%f_head_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    }
    if emit_dg {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_end", [vreg_op("%r_lr"), vreg_op("%r_last")]));
    }
    for base in (0..dk).step_by(KEYS_PER_WARP as usize) {
        if per_head {
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::MadLoU32, "%r_lc", [vreg_op("%r_lane"), imm(4), imm(base as u64)]));
        if dk - base < KEYS_PER_WARP {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_lc"), imm(dk as u64)]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: format!("L_GRAD_JOIN_{base}") }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_lc"), imm(io_eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_tmp")]));
        floats(body, "%r_dq_addr", "%r_lr", dq);
        floats(body, "%r_dk_addr", "%r_lr", dk_bar);
        if held_dw {
            floats(body, "%r_dw_addr", "%r_lr", dw);
        }
        for (ptr, values) in [("%rd_dq_c", dq), ("%rd_dk_c", dk_bar)].into_iter()
            .chain(held_dw.then_some(("%rd_dw_c", dw)))
        {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&ptr), vreg_op("%rd_off")]));
            if io_eb == 4 {
                body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", &values)));
            } else {
                emit_pack_quad(body, values, spec.io_dtype.to_mma_dtype());
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%rd_ptr") }));
            }
        }
        if emit_dg {
            // A before-update read uses the following token's query (zero past the last).
            let query_row = if before { emit_next_query_row(body) } else { "%r_lr" };
            body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(eb_shift as u64)]));
            emit_tile_addr(body, core, "%r_sa_addr", query_row, "%r_lcb", CHUNK, dk * eb);
            gram::load_quad(body, query, req.dtype);
            if before {
                floats(body, "%r_dq_addr", query_row, dq);
            }
            emit_tile_addr(body, core, "%r_sb_addr", "%r_lr", "%r_lcb", CHUNK, dk * eb);
            gram::load_quad(body, key, req.dtype);
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff2", [vreg_op("%r_lc"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_dgs_addr"), vreg_op("%r_soff2")]));
            body.emit(Line::guarded("%p_end", true, Typed::Bra { target: format!("L_END_GRAD_{base}") }));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &end)));
            for warp in 1..step {
                body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_saddr", warp * dk * 4), &dg)));
                for i in 0..4 {
                    body.emit(Line::scalar(Alu::AddF32, end[i], [vreg_op(end[i]), vreg_op(dg[i])]));
                }
            }
            body.emit(Line::Label(format!("L_END_GRAD_{base}")));
            for i in 0..4 {
                if before {
                    body.emit(Line::guarded("%p_qn", true, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from(&query[i].to_string()[..]), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                }
                body.emit(Line::scalar(Alu::MulF32, dg[i], [vreg_op(query[i]), vreg_op(dq[i])]));
                body.emit(Line::scalar(Alu::NegF32, key[i], [vreg_op(key[i])]));
                body.emit(Line::scalar(Alu::FmaF32, dg[i], [vreg_op(key[i]), vreg_op(dk_bar[i]), vreg_op(dg[i])]));
                body.emit(Line::guarded("%p_end", false, Typed::Scalar { op: Alu::AddF32, dst: ins::Reg::from(&dg[i].to_string()[..]), srcs: vec![vreg_op(dg[i]), vreg_op(end[i])] }));
                if per_head {
                    body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op(dg[i])]));
                } else {
                    body.emit(Line::scalar(Alu::MulF32, dg[i], [vreg_op(dg[i]), ins::Operand::Imm(ins::Imm::F32(0x3f317218))]));
                }
            }
            if !per_head {
                if io_eb == 4 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dg_c"), vreg_op("%rd_off")]));
                } else {
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_off4", [vreg_op("%rd_off"), imm(1)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dg_c"), vreg_op("%rd_off4")]));
                }
                body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", &dg)));
            }
        }
        if dk - base < KEYS_PER_WARP {
            body.emit(Line::Label(format!("L_GRAD_JOIN_{base}")));
        }
        if per_head {
            // Stripes divide a head in units of the tensor-core K extent. Sum
            // the four lanes of each such unit and visit those sums in key
            // order, giving every partition of the same head identical bits.
            emit_lane_sum(body, "%f_sum", "%f_tmp", 4);
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_sum")]));
            for lane in (0..(dk - base).min(KEYS_PER_WARP) / 4).step_by(4) {
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(lane as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_tmp", [vreg_op("%b_shfl_out")]));
                body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_head_sum".into(), srcs: vec![vreg_op("%f_head_sum"), vreg_op("%f_tmp")] }));
            }
        }
    }
    if per_head {
        if striped {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_end", [vreg_op("%r_stripe"), imm((width - dk) as u64)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_end")]));
        }
        body.emit(Line::scalar(Alu::MulF32, "%f_sum", [vreg_op("%f_head_sum"), ins::Operand::Imm(ins::Imm::F32(0x3f317218))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off4", [vreg_op("%r_lr"), imm((req.num_heads * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dg_c"), vreg_op("%rd_off4")]));
        body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(step as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_GRAD_ROW".into() }));
    body.emit(Line::Label("L_GRAD_END".into()));
}
