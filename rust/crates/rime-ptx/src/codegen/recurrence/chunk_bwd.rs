//! Stage 4 Chunked Recurrence Backward Direct PTX Emitters (`ChunkBwdDqDh` & `ChunkBwdWyKey`)
//! for GDN / KDA / SSD / GLA across ALL NVIDIA GPU families (`sm_80`..`sm_120a`):
//!
//! - **`emit_recurrence_chunk_bwd_dq_dh_ptx[_with_facts]` (`ChunkBwdDqDh`):**
//!   Reverse-chunk tensor-core state-adjoint carry (`tcgen05`+TMEM / `wgmma` / `ldmatrix`+`mma.sync`)
//!   parallelized across `(b hv, v_block)` with ZERO atomics, persisting per-chunk adjoint states
//!   `dH_chunks[B, Hv, num_chunks, Dk, Dv]`, terminal `dH_0[B, Hv, Dk, Dv]`, and `dV_new[B, T, Hv, Dv]`.
//! - **`emit_recurrence_chunk_bwd_wy_key_ptx[_with_facts]` (`ChunkBwdWyKey`):**
//!   Parallel per-chunk tensor-core **`vq = value_block` (`vq=128` on B300/H100) held-sum**
//!   `dS_qk[C, C] = sum_{v_tile} dO[:, vq] @ V_new[:, vq]^T` + inter-chunk `dQ_inter`/`dK_inter`/
//!   `dW` + intra-chunk `dS @ K` / `dS^T @ Q` + exact `ln(2)` chain-rule `dG` (`PerHead`/`PerKeyDim`)
//!   with ZERO `[C, C]` HBM materialization and ZERO atomics.
//!
//! Both read the layer's operands as it holds them, `[B, T, H, D]` (`heads`): the queries and keys a key head's,
//! read in place by its `Hv / Hk` value heads, the rest and every gradient a value head's (a key head's own the
//! caller's sum of its value heads'); the chunks' states are the forward's entering ones (`ChunkFwdH`'s,
//! `H_c` at chunk `c`, the first the initial state). A packed row's chunk holds its documents whole or in part
//! (`heads::TABLE_WORDS`), each pullback the forward's: the scores' pairs one document's, the entering state's
//! gradient its first document's rows', the leaving state's adjoint its last document's.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::gemm::epilogue::emit_tmem_barrier;
use crate::codegen::prefetch::{
    Copies, StepRing, emit_shared_ring, insert_tmem_free, with_ring_registers,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxParam, PtxRegDecl, PtxType, SwizzleMode, align_up, core_matrix_lbo_sbo,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_idesc_major, encode_tcgen05_smem_desc,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, finalize_planned_recurrence_kernel,
    legalize_recurrence_request, select_recurrence_tile,
};
use crate::codegen::recurrence::heads::{
    CHUNK, Column, SPAN_F32, SPAN_PRED, SPAN_U32, SPAN_U64, chunk_grid, chunk_states, decay_operand,
    documents_within, emit_batch_rows, emit_chunk_count, emit_chunk_span, emit_chunk_starts,
    emit_document_first_row, emit_each_element, emit_first_document, emit_fork_entry, emit_key_range,
    emit_heads, emit_entry_block, emit_entry_element, emit_last_document, emit_launch_chunk, emit_load_chunk,
    emit_one_document_throughout, emit_row_address, emit_slot_block, emit_slot_element, head_state,
    leading_operand, pointer, push_chunk_table,
    scalar, slot_states, table_tag, token_operand, token_stride, value_head_rows,
};
use crate::codegen::recurrence::plan::{
    ChunkBwdSmemLayout, RecurrenceKernelKind, RecurrencePlanError,
    RecurrencePlanRequest, derive_chunk_bwd_smem_layout, derive_recurrence_plan,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::{emit_scalar_store_from_f32, io_to_buffer_dtype};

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
    /// Whether the output's launch writes its output in fp32 (`F32 [B, T, Hv, Dv]`), unrounded for a caller that
    /// reads it wider than the tokens (an epilogue's sum, the earlier shards' states a sequence split adds) and
    /// rounds it once; false, in the tokens' dtype. Every other launch reads the tokens alone.
    pub wide: bool,
    /// Whether the output's launch weighs each token's own write (`F32 [Hv, Dk]` after the decays, `p_own`;
    /// RWKV6's bonus `u`): its scores' diagonal `S[i, i] = sum_d Q[i, d] own[d] K[i, d]`, undecayed, the place a
    /// readout before the update leaves empty, so `o_i = q_i^T S_{i-1} + (q_i^T diag(own) k_i) v_i`; none
    /// elsewhere (its gradient is the caller's, elementwise a token).
    pub own: bool,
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
pub(super) fn emit_readout_mask(body: &mut Vec<String>, readout: ChunkReadout, pred: &str, col: &str, row: &str) {
    match readout {
        ChunkReadout::After => body.push(format!("setp.le.u32 {pred}, {col}, {row};")),
        ChunkReadout::Before | ChunkReadout::Apart { ranks: 1 } => {
            body.push(format!("setp.lt.u32 {pred}, {col}, {row};"));
        }
        ChunkReadout::Apart { ranks } => {
            body.push(format!("div.u32 %r_rlim, {row}, {ranks};"));
            body.push(format!("mul.lo.u32 %r_rlim, %r_rlim, {ranks};"));
            body.push(format!("setp.lt.u32 {pred}, {col}, %r_rlim;"));
        }
    }
}

/// Loads into `dst` token `row`'s query exponent from the chunk's cumulative exponents at `g_addr` (`F32 [C]`, or
/// `[C, Dk]` at key dimension `key` where given): `g[row]`, or before the update `g[row - 1]` and zero at the
/// chunk's first token. `index` and `addr` are scratch registers; `%r_qrow` and `%p_q0` the readout's.
pub(super) fn emit_query_exponent(
    body: &mut Vec<String>,
    readout: ChunkReadout,
    dst: &str,
    g_addr: &str,
    row: &str,
    key: Option<(&str, u32)>,
    (index, addr): (&str, &str),
) {
    let before = matches!(readout, ChunkReadout::Before);
    let at = if before {
        body.push(format!("setp.eq.u32 %p_q0, {row}, 0;"));
        body.push(format!("sub.u32 %r_qrow, {row}, 1;"));
        body.push("@%p_q0 mov.u32 %r_qrow, 0;".into());
        "%r_qrow"
    } else {
        row
    };
    match key {
        Some((d, dk)) => {
            body.push(format!("mad.lo.u32 {index}, {at}, {dk}, {d};"));
            body.push(format!("shl.b32 {index}, {index}, 2;"));
        }
        None => body.push(format!("shl.b32 {index}, {at}, 2;")),
    }
    body.push(format!("add.u32 {addr}, {g_addr}, {index};"));
    body.push(format!("ld.shared.f32 {dst}, [{addr}];"));
    if before {
        body.push(format!("@%p_q0 mov.f32 {dst}, 0f00000000;"));
    }
}

/// Before the update a token's query term of its exponent's gradient is the next token's (`ChunkReadout::Before`):
/// `%r_qrow` the row after `%r_lr`, `%p_qn` where it is one of the chunk's tokens (`%r_lr` before `%r_last`), else
/// `%r_lr` itself, whose term its caller zeroes. Returns the row's register.
pub(super) fn emit_next_query_row(body: &mut Vec<String>) -> &'static str {
    body.push("add.u32 %r_qrow, %r_lr, 1;".into());
    body.push("setp.lt.u32 %p_qn, %r_lr, %r_last;".into());
    body.push("@!%p_qn mov.u32 %r_qrow, %r_lr;".into());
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
    /// The state walk's documents read only given slots. A storing chunk terminates its
    /// document and owns the held slot at that chunk's index. Unused slots are zero.
    pub independent: bool,
}

impl ChunkSlots {
    /// An unforked call's: no table.
    pub const NONE: Self = Self::of(0, 0);

    /// A forked call's table of `given` memories and `held` slots, its documents adding no entry write.
    pub const fn of(given: u32, held: u32) -> Self {
        Self { given, held, entries: 0, independent: false }
    }

    /// Whether the call is forked: its table holds given memories.
    pub const fn forked(self) -> bool {
        self.given > 0
    }
}

impl ChunkRecurrenceBwdSpec {
    /// The keys' heads (`requested_key_heads`, else the value heads').
    pub const fn key_heads(&self) -> u32 {
        if self.requested_key_heads == 0 { self.req.num_heads } else { self.requested_key_heads }
    }

    /// Whether the launch takes the reads `spec` asks of it (`reads`): the WY launch and its backward alone
    /// (`ChunkIntra`) read reads of their own; every other chunked launch reads `W` or the keys.
    pub const fn reads_taken(&self) -> bool {
        !self.reads || matches!(self.req.kind, RecurrenceKernelKind::ChunkIntra)
    }

    /// Whether the launch takes the write gate `spec` asks of it (`gated`): the linear rule's states launch alone.
    pub const fn gated_taken(&self) -> bool {
        !self.gated || (matches!(self.req.kind, RecurrenceKernelKind::ChunkState) && !self.req.delta_rule)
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
        if self.slots.independent {
            return matches!(self.req.kind, RecurrenceKernelKind::ChunkState)
                && self.req.has_state_in && self.slots.forked() && self.slots.held == self.requested_chunks
                && self.requested_chunks > 0;
        }
        match (self.slots.forked(), self.slots.held) {
            (false, 0) => self.slots.entries == 0,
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

pub(super) fn emit_load_global_ptr(body: &mut Vec<String>, reg: &str, param: &str) {
    body.push(format!("ld.param.u64 {reg}, [{param}];"));
    body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
}

/// Computes core-matrix K-major SMEM address (`SwizzleMode::None`, `LBO=128`, `SBO=8*row_bytes`)
/// for `(row_reg, col_bytes_reg)`:
/// `(row / 8) * (8 * row_bytes) + (col_bytes / 16) * 128 + (row % 8) * 16 + (col_bytes % 16)`.
pub(super) fn emit_core_matrix_addr(
    body: &mut Vec<String>,
    dst_reg: &str,
    base_reg: &str,
    row_reg: &str,
    col_bytes_reg: &str,
    row_bytes: u32,
) {
    body.push(format!("shr.u32 %r_cm_rg, {row_reg}, 3;"));
    body.push(format!("and.b32 %r_cm_rl, {row_reg}, 7;"));
    body.push(format!("shr.u32 %r_cm_cg, {col_bytes_reg}, 4;"));
    body.push(format!("and.b32 %r_cm_cl, {col_bytes_reg}, 15;"));
    body.push(format!("mul.lo.u32 %r_cm_o, %r_cm_rg, {};", 8 * row_bytes));
    body.push("mad.lo.u32 %r_cm_o, %r_cm_cg, 128, %r_cm_o;".into());
    body.push("mad.lo.u32 %r_cm_o, %r_cm_rl, 16, %r_cm_o;".into());
    body.push("add.u32 %r_cm_o, %r_cm_o, %r_cm_cl;".into());
    body.push(format!("add.u32 {dst_reg}, {base_reg}, %r_cm_o;"));
}

/// Unpacks 16-bit BF16 or F16 in `%h0` (`PtxType::B16`) into FP32 `dst_f32` across `sm_80`..`sm_120a`.
pub(super) fn emit_unpack_16_to_f32(body: &mut Vec<String>, dst_f32: &str, dtype: MmaDType) {
    match dtype {
        MmaDType::F16 => {
            body.push(format!("cvt.f32.f16 {dst_f32}, %h0;"));
        }
        _ => {
            body.push("mov.b16 %uh0, %h0;".into());
            body.push("cvt.u32.u16 %r_cvt, %uh0;".into());
            body.push("shl.b32 %r_cvt, %r_cvt, 16;".into());
            body.push(format!("mov.b32 {dst_f32}, %r_cvt;"));
        }
    }
}

/// Packs FP32 `src_f32` into 16-bit BF16 or F16 in `%h0` (`PtxType::B16`) across `sm_80`..`sm_120a`.
pub(super) fn emit_pack_f32_to_16(body: &mut Vec<String>, src_f32: &str, dtype: MmaDType) {
    match dtype {
        MmaDType::F16 => {
            body.push(format!("cvt.rn.f16.f32 %h0, {src_f32};"));
        }
        _ => {
            body.push(format!("cvt.rn.bf16x2.f32 %r_pk0, {src_f32}, {src_f32};"));
            body.push("mov.b32 {%h0, %h1}, %r_pk0;".into());
        }
    }
}

/// Packs four FP32 registers `src`, four consecutive columns, into two words of BF16 or F16 pairs, `%r_pk0` (`src[0]`
/// its low half) and `%r_pk1`: one 8-byte store of a 16-bit tile.
pub(super) fn emit_pack_quad(body: &mut Vec<String>, src: [&str; 4], dtype: MmaDType) {
    let pack = if matches!(dtype, MmaDType::F16) { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    body.push(format!("{pack} %r_pk0, {}, {};", src[1], src[0]));
    body.push(format!("{pack} %r_pk1, {}, {};", src[3], src[2]));
}

/// Emits standard Table-139 + `ldmatrix` lane index prologue for non-Blackwell families.
pub(super) fn emit_non_bw_lane_setup(body: &mut Vec<String>) {
    body.push("shr.u32 %r_grp, %r_lane, 2;".into());
    body.push("and.b32 %r_clane, %r_lane, 3;".into());
    body.push("shl.b32 %r_c2, %r_clane, 1;".into());
    body.push("mad.lo.u32 %r_row0, %r_warp, 16, %r_grp;".into());
    body.push("add.u32 %r_row1, %r_row0, 8;".into());
    body.push("and.b32 %r_lm_arow, %r_lane, 15;".into());
    body.push("and.b32 %r_lm_acol, %r_lane, 16;".into());
    body.push("and.b32 %r_lm_brow, %r_lane, 7;".into());
    body.push("and.b32 %r_lm_bcol, %r_lane, 8;".into());
    body.push("shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into());
    body.push("shr.u32 %r_lm_atrow, %r_lane, 1;".into());
    body.push("and.b32 %r_lm_atrow, %r_lm_atrow, 8;".into());
    body.push("or.b32 %r_lm_atrow, %r_lm_atrow, %r_lm_brow;".into());
    body.push("mov.u32 %r_lm_atcol, %r_lm_bcol;".into());
}

/// What a tile staged into shared memory (`emit_stage_tile`) holds in global memory: the tokens' 16-bit elements,
/// copied as they lie, or fp32 (a chunk's states) rounded once to the 16-bit `MmaDType` the tensor cores read.
#[derive(Clone, Copy)]
pub(super) enum Staged {
    Narrow,
    Wide(MmaDType),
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
    body: &mut Vec<String>,
    staged: Staged,
    gmem_base_reg: &str,
    smem_dst_reg: &str,
    (rows, valid): (u32, &str),
    (cols, smem_cols): (u32, u32),
    g_stride_elems: u32,
    core_matrix: bool,
    threads: u32,
    tag: &str,
) {
    let (per, elem_bytes, words, ty) = match staged {
        Staged::Narrow => (8, 2, &STAGE_B32, "b32"),
        Staged::Wide(_) => (4, 4, &STAGE_F32, "f32"),
    };
    let (loads, smem_row_bytes) = (smem_cols / per, smem_cols * 2);
    let total = rows * loads;
    let batch = STAGE_LOADS as u32;
    // `%r_sgv`, a thread's `u`-th load of the batch from `%r_i`; its row `%r_lr` and first column `%r_lc`.
    let place = |body: &mut Vec<String>, u: u32| {
        body.push(format!("add.u32 %r_sgv, %r_i, {};", u * threads));
        body.push(format!("div.u32 %r_lr, %r_sgv, {loads};"));
        body.push(format!("rem.u32 %r_lc, %r_sgv, {loads};"));
        body.push(format!("mul.lo.u32 %r_lc, %r_lc, {per};"));
    };
    let held = |u: u32| -> [&str; 4] { std::array::from_fn(|w| words[u as usize * 4 + w]) };
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_ST_{tag}:"));
    body.push(format!("setp.ge.u32 %p_done, %r_i, {total};"));
    body.push(format!("@%p_done bra L_STE_{tag};"));
    // The batch's loads, each zero where it reads none of the tile.
    for u in 0..batch {
        place(body, u);
        for word in held(u) {
            body.push(if ty == "f32" { format!("mov.f32 {word}, 0f00000000;") } else { format!("mov.b32 {word}, 0;") });
        }
        body.push(format!("setp.lt.u32 %p_sg, %r_sgv, {total};"));
        body.push(format!("setp.lt.u32 %p_in, %r_lr, {valid};"));
        body.push("and.pred %p_sg, %p_sg, %p_in;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_lc, {cols};"));
        body.push("and.pred %p_sg, %p_sg, %p_in;".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {g_stride_elems}, %r_lc;"));
        body.push(format!("mul.wide.u32 %rd_off, %r_idx, {elem_bytes};"));
        body.push(format!("add.u64 %rd_ptr, {gmem_base_reg}, %rd_off;"));
        let [w0, w1, w2, w3] = held(u);
        body.push(format!("@%p_sg ld.global.v4.{ty} {{{w0}, {w1}, {w2}, {w3}}}, [%rd_ptr];"));
    }
    // Then their stores: a narrow load's 16 bytes as they are, a wide one's four floats as four 16-bit elements.
    for u in 0..batch {
        place(body, u);
        body.push(format!("setp.lt.u32 %p_sg, %r_sgv, {total};"));
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        if core_matrix {
            emit_core_matrix_addr(body, "%r_saddr", smem_dst_reg, "%r_lr", "%r_lcb", smem_row_bytes);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {smem_row_bytes}, %r_lcb;"));
            body.push(format!("add.u32 %r_saddr, {smem_dst_reg}, %r_saddr;"));
        }
        let [w0, w1, w2, w3] = held(u);
        match staged {
            Staged::Narrow => {
                body.push(format!("@%p_sg st.shared.v4.b32 [%r_saddr], {{{w0}, {w1}, {w2}, {w3}}};"));
            }
            Staged::Wide(dtype) => {
                emit_pack_quad(body, [w0, w1, w2, w3], dtype);
                body.push("@%p_sg st.shared.v2.b32 [%r_saddr], {%r_pk0, %r_pk1};".into());
            }
        }
    }
    body.push(format!("add.u32 %r_i, %r_i, {};", batch * threads));
    body.push(format!("bra L_ST_{tag};"));
    body.push(format!("L_STE_{tag}:"));
}

/// What a chunk's rows past a sequence's last token hold (`%r_valid_ld` its tokens, `%r_last_ld` its last):
/// zeros (its queries, keys and values), or its last token's row (its exponents, so no decay runs past it);
/// `Whole` where every row is read (a chunk's states, rows of keys rather than of tokens).
#[derive(Clone, Copy)]
pub(super) enum Tail {
    Zeros,
    Last,
    Whole,
}

/// Copies `rows` rows of `row_bytes`, `stride_bytes` apart in global memory at `src`, into rows of
/// `smem_row_bytes` at `dst` with 16-byte `cp.async` by the block's `threads`, filling the columns past
/// `row_bytes` with zeros and the rows past a tail's tokens as `tail` says.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_copy_rows(
    body: &mut Vec<String>,
    src: &str,
    dst: &str,
    rows: u32,
    row_bytes: u32,
    smem_row_bytes: u32,
    stride_bytes: u64,
    core_matrix: bool,
    tail: Tail,
    threads: u32,
    tag: &str,
) {
    let vectors = smem_row_bytes / 16;
    body.push("mov.u32 %r_cp, %r_tid;".into());
    body.push(format!("L_CP_{tag}:"));
    body.push(format!("setp.ge.u32 %p_cp_done, %r_cp, {};", rows * vectors));
    body.push(format!("@%p_cp_done bra L_CPE_{tag};"));
    body.push(format!("div.u32 %r_lr, %r_cp, {vectors};"));
    body.push(format!("rem.u32 %r_lcb, %r_cp, {vectors};"));
    body.push("shl.b32 %r_lcb, %r_lcb, 4;".into());
    body.push(format!("setp.lt.u32 %p_in, %r_lcb, {row_bytes};"));
    // A tail's rows past its tokens: zeros, or its last token's row where they hold its value on.
    let read_row = match tail {
        Tail::Zeros => {
            body.push("setp.lt.u32 %p_cp_row, %r_lr, %r_valid_ld;".into());
            body.push("and.pred %p_in, %p_in, %p_cp_row;".into());
            "%r_lr"
        }
        Tail::Last => {
            body.push("min.u32 %r_lr_src, %r_lr, %r_last_ld;".into());
            "%r_lr_src"
        }
        Tail::Whole => "%r_lr",
    };
    body.push("selp.u32 %r_src_sz, 16, 0, %p_in;".into());
    body.push("selp.u32 %r_idx, %r_lcb, 0, %p_in;".into());
    // The row's place in 64 bits: rows of many heads' tokens lie further apart than a u32 reaches.
    body.push(format!("cvt.u64.u32 %rd_off, {read_row};"));
    body.push(format!("mul.lo.u64 %rd_off, %rd_off, {stride_bytes};"));
    body.push(format!("add.u64 %rd_ptr, {src}, %rd_off;"));
    body.push("cvt.u64.u32 %rd_off, %r_idx;".into());
    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
    if core_matrix {
        emit_core_matrix_addr(body, "%r_saddr", dst, "%r_lr", "%r_lcb", smem_row_bytes);
    } else {
        body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {smem_row_bytes}, %r_lcb;"));
        body.push(format!("add.u32 %r_saddr, {dst}, %r_saddr;"));
    }
    body.push("cp.async.cg.shared.global [%r_saddr], [%rd_ptr], 16, %r_src_sz;".into());
    body.push(format!("add.u32 %r_cp, %r_cp, {threads};"));
    body.push(format!("bra L_CP_{tag};"));
    body.push(format!("L_CPE_{tag}:"));
}

/// Where a product accumulates: tensor memory from the column in register `column` on Blackwell DC, and the
/// registers numbered from `registers` elsewhere.
#[derive(Clone, Copy)]
pub(super) struct Accumulators {
    column: &'static str,
    registers: &'static str,
}

/// Those of a slice, which all products but one reuse.
pub(super) const SLICE: Accumulators = Accumulators { column: "%r_tmem", registers: "%f_c" };
/// Those `S` waits in while slices are multiplied.
const GRAM: Accumulators = Accumulators { column: "%r_tmem_gram", registers: "%f_s" };
/// The column of `GRAM`: a slice has at most as many.
const GRAM_COLUMN: u32 = 64;

/// Unified SS-mode tensor-core contraction `C[64, n] = (+=) A[64, k_dim] × B[n, k_dim]^T`
/// with `n <= 64`, `n % 8 == 0`, `k_dim % 16 == 0` across ALL 4 NVIDIA families:
/// - Blackwell DC (`sm_100a`/`sm_103a`): `tcgen05.mma.cta_group::1`
/// - Hopper (`sm_90a`): `wgmma.mma_async.sync.aligned.m64n{n}k16`
/// - SM120 / Ampere / Ada (`sm_80`..`sm_89`, `sm_120a`): `ldmatrix` + `mma.sync.m16n8k16`
///
/// Supports sub-tile row/column byte offsets (`a_slice_off`, `b_slice_off`) cleanly.
/// Where the next contraction accumulates onto this one (`continues`), Blackwell issues both before it waits.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_rec_bwd_tc_mma_ss(
    body: &mut Vec<String>,
    family: NvidiaIsaFamily,
    into: Accumulators,
    dtype: MmaDType,
    n: u32,
    k_dim: u32,
    a_base_reg: &str,
    a_slice_off: u32,
    a_row_bytes: u32,
    a_mn: bool,
    b_base_reg: &str,
    b_slice_off: u32,
    b_row_bytes: u32,
    b_mn: bool,
    accumulate: bool,
    continues: bool,
    tag: &str,
) {
    let k_steps = k_dim / 16;
    let Accumulators { column, registers } = into;
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            let tc_kind = dtype.tcgen05_kind();
            let idesc = encode_tcgen05_idesc_major(dtype, 64, n, a_mn, b_mn);
            let [a_desc_hi, b_desc_hi] = [(a_row_bytes, a_mn), (b_row_bytes, b_mn)].map(|(row_bytes, mn_major)| {
                let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, mn_major);
                encode_tcgen05_smem_desc(0, lbo, sbo, 0, SwizzleMode::None)
            });
            let a_step = if a_mn { 16 * a_row_bytes } else { 256 };
            let b_step = if b_mn { 16 * b_row_bytes } else { 256 };

            body.push(format!("@!%p_t0 bra L_BW_W_{tag};"));
            body.push("tcgen05.fence::after_thread_sync;".into());
            body.push(format!("mov.b32 %r_idesc, {idesc};"));
            for ks in 0..k_steps {
                let a_off = a_slice_off + ks * a_step;
                let b_off = b_slice_off + ks * b_step;
                body.push(format!("add.u32 %r_da, {a_base_reg}, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
                body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_da, %r_da;".into());
                body.push(format!("or.b64 %rd_da, %rd_da, {a_desc_hi};"));
                body.push(format!("add.u32 %r_db, {b_base_reg}, {b_off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {b_desc_hi};"));
                if accumulate || ks > 0 {
                    body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
                } else {
                    body.push("setp.ne.u32 %p_acc, %r_tid, %r_tid;".into());
                }
                body.push(format!(
                    "tcgen05.mma.cta_group::1.{tc_kind} [{column}], %rd_da, %rd_db, %r_idesc, %p_acc;"
                ));
            }
            if continues {
                body.push(format!("L_BW_W_{tag}:"));
                return;
            }
            body.push(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_mma];"
                    .into(),
            );
            body.push(format!("L_BW_W_{tag}:"));
            body.push(format!("L_BW_SPIN_{tag}:"));
            body.push(
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar_mma], %r_turn;"
                    .into(),
            );
            body.push(format!("@!%p_wait bra L_BW_SPIN_{tag};"));
            // Later stages rewrite the operands these products read through the other proxy.
            body.push("fence.proxy.async.shared::cta;".into());
            body.push("xor.b32 %r_turn, %r_turn, 1;".into());
            body.push("bar.sync 0;".into());
            body.push("tcgen05.fence::after_thread_sync;".into());
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            let dtype_ptx = dtype.ptx_elem();
            let [a_desc_hi, b_desc_hi] = [(a_row_bytes, a_mn), (b_row_bytes, b_mn)].map(|(row_bytes, mn_major)| {
                let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, mn_major);
                encode_smem_matrix_desc(0, lbo, sbo, 0, SwizzleMode::None)
            });
            let a_step = if a_mn { 16 * a_row_bytes } else { 256 };
            let b_step = if b_mn { 16 * b_row_bytes } else { 256 };
            let ta = u32::from(a_mn);
            let tb = u32::from(b_mn);
            let n_regs = (n / 8) * 4;
            if !accumulate {
                for i in 0..n_regs {
                    body.push(format!("mov.f32 {registers}{i}, 0f00000000;"));
                }
            }
            let acc_tuple = (0..n_regs)
                .map(|i| format!("{registers}{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            body.push("wgmma.fence.sync.aligned;".into());
            for ks in 0..k_steps {
                let a_off = a_slice_off + ks * a_step;
                let b_off = b_slice_off + ks * b_step;
                body.push(format!("add.u32 %r_da, {a_base_reg}, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
                body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_da, %r_da;".into());
                body.push(format!("or.b64 %rd_da, %rd_da, {a_desc_hi};"));
                body.push(format!("add.u32 %r_db, {b_base_reg}, {b_off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {b_desc_hi};"));
                body.push(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{dtype_ptx}.{dtype_ptx} {{{acc_tuple}}}, %rd_da, %rd_db, 1, 1, 1, {ta}, {tb};"
                ));
            }
            body.push("wgmma.commit_group.sync.aligned;".into());
            body.push("wgmma.wait_group.sync.aligned 0;".into());
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            let dtype_ptx = dtype.ptx_elem();
            let n_groups = n / 8;
            let n_regs = n_groups * 4;
            if !accumulate {
                for i in 0..n_regs {
                    body.push(format!("mov.f32 {registers}{i}, 0f00000000;"));
                }
            }
            for ks in 0..k_steps {
                if a_mn {
                    body.push(format!("add.u32 %r_ar, %r_lm_atrow, {};", ks * 16));
                    body.push("shl.b32 %r_ac, %r_warp, 5;".into());
                    body.push("add.u32 %r_ac, %r_ac, %r_lm_atcol;".into());
                    body.push(format!("mad.lo.u32 %r_ld, %r_ar, {a_row_bytes}, %r_ac;"));
                    body.push(format!("add.u32 %r_ld, %r_ld, {a_slice_off};"));
                    body.push(format!("add.u32 %r_ld, {a_base_reg}, %r_ld;"));
                    body.push(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld];"
                            .into(),
                    );
                } else {
                    body.push("mad.lo.u32 %r_ar, %r_warp, 16, %r_lm_arow;".into());
                    body.push(format!("mad.lo.u32 %r_ld, %r_ar, {a_row_bytes}, %r_lm_acol;"));
                    body.push(format!("add.u32 %r_ld, %r_ld, {};", a_slice_off + ks * 32));
                    body.push(format!("add.u32 %r_ld, {a_base_reg}, %r_ld;"));
                    body.push(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld];"
                            .into(),
                    );
                }
                for g in 0..n_groups {
                    let r0 = g * 4;
                    if b_mn {
                        body.push(format!("add.u32 %r_br, %r_lm_arow, {};", ks * 16));
                        body.push(format!(
                            "mad.lo.u32 %r_ld, %r_br, {b_row_bytes}, {};",
                            b_slice_off + g * 16
                        ));
                        body.push(format!("add.u32 %r_ld, {b_base_reg}, %r_ld;"));
                        body.push(
                            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r_b0, %r_b1}, [%r_ld];"
                                .into(),
                        );
                    } else {
                        body.push(format!("add.u32 %r_br, %r_lm_brow, {};", g * 8));
                        body.push(format!("mad.lo.u32 %r_ld, %r_br, {b_row_bytes}, %r_lm_bcol;"));
                        body.push(format!("add.u32 %r_ld, %r_ld, {};", b_slice_off + ks * 32));
                        body.push(format!("add.u32 %r_ld, {b_base_reg}, %r_ld;"));
                        body.push(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_b0, %r_b1}, [%r_ld];"
                                .into(),
                        );
                    }
                    let acc: Vec<String> = (r0..r0 + 4).map(|i| format!("{registers}{i}")).collect();
                    let acc = acc.join(", ");
                    body.push(format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.{dtype_ptx}.{dtype_ptx}.f32 {{{acc}}}, {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{%r_b0, %r_b1}}, {{{acc}}};"
                    ));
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

/// Drains a `64 × n` tensor-core tile (from TMEM on Blackwell DC or `%f_c0..` on Hopper/SM120/
/// Ampere/Ada) into row-major FP32 SMEM `[total_rows, total_cols]` at `(row_off, col_off)`,
/// applying `Add` or `Sub`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_drain_tc_to_smem_f32(
    body: &mut Vec<String>,
    family: NvidiaIsaFamily,
    n: u32,
    smem_dst_base: &str,
    row_off: u32,
    col_off: u32,
    total_cols: u32,
    mode: SmemAccumMode,
    tag: &str,
) {
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    if is_bw {
        for c8 in 0..(n / 8) {
            let col0 = c8 * 8;
            body.push(format!("add.u32 %r_tcol, %r_tmem_row, {col0};"));
            body.push(
                "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_c0,%f_c1,%f_c2,%f_c3,%f_c4,%f_c5,%f_c6,%f_c7}, [%r_tcol];"
                    .into(),
            );
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            body.push(format!("@!%p_lrow_ok bra L_DR_{tag}_{c8};"));
            body.push(format!("add.u32 %r_dr, %r_lrow, {row_off};"));
            body.push(format!("mad.lo.u32 %r_idx, %r_dr, {total_cols}, {};", col_off + col0));
            body.push("shl.b32 %r_soff, %r_idx, 2;".into());
            body.push(format!("add.u32 %r_saddr, {smem_dst_base}, %r_soff;"));
            for j in 0..8u32 {
                let boff = j * 4;
                match mode {
                    SmemAccumMode::Add => {
                        body.push(format!("ld.shared.f32 %f_old, [%r_saddr + {boff}];"));
                        body.push(format!("add.f32 %f_old, %f_old, %f_c{j};"));
                        body.push(format!("st.shared.f32 [%r_saddr + {boff}], %f_old;"));
                    }
                    SmemAccumMode::Sub => {
                        body.push(format!("ld.shared.f32 %f_old, [%r_saddr + {boff}];"));
                        body.push(format!("sub.f32 %f_old, %f_old, %f_c{j};"));
                        body.push(format!("st.shared.f32 [%r_saddr + {boff}], %f_old;"));
                    }
                }
            }
            body.push(format!("L_DR_{tag}_{c8}:"));
        }
        body.push("tcgen05.fence::before_thread_sync;".into());
    } else {
        for g in 0..(n / 8) {
            let r0 = g * 4;
            for (ri, row_r) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                body.push(format!("add.u32 %r_dr, {row_r}, {row_off};"));
                body.push(format!("add.u32 %r_dc, %r_c2, {};", col_off + g * 8));
                body.push(format!("mad.lo.u32 %r_idx, %r_dr, {total_cols}, %r_dc;"));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push(format!("add.u32 %r_saddr, {smem_dst_base}, %r_soff;"));
                for d in 0..2u32 {
                    let f = r0 + ri * 2 + d;
                    let boff = d * 4;
                    match mode {
                        SmemAccumMode::Add => {
                            body.push(format!("ld.shared.f32 %f_old, [%r_saddr + {boff}];"));
                            body.push(format!("add.f32 %f_old, %f_old, %f_c{f};"));
                            body.push(format!("st.shared.f32 [%r_saddr + {boff}], %f_old;"));
                        }
                        SmemAccumMode::Sub => {
                            body.push(format!("ld.shared.f32 %f_old, [%r_saddr + {boff}];"));
                            body.push(format!("sub.f32 %f_old, %f_old, %f_c{f};"));
                            body.push(format!("st.shared.f32 [%r_saddr + {boff}], %f_old;"));
                        }
                    }
                }
            }
        }
    }
}

/// Computes the byte offset for a matrix slice along the non-K axis (`slice_start`), respecting
/// core-matrix vs row-major and K-major vs MN-major layout.
pub(super) fn slice_byte_offset(slice_start: u32, row_bytes: u32, is_mn: bool, core_matrix: bool) -> u32 {
    if is_mn {
        if core_matrix {
            (slice_start / 8) * 128
        } else {
            slice_start * 2
        }
    } else {
        slice_start * row_bytes
    }
}

// ===========================================================================
// 1. ChunkBwdDqDh — Reverse-Chunk Tensor-Core State Adjoint Carry
// ===========================================================================

/// Emits Stage 4 reverse-chunk tensor-core state adjoint carry kernel (`ChunkBwdDqDh`):
/// - Runs across chunks `c = num_chunks - 1` down to `0` per `(bh, v_block)` with ZERO atomics.
/// - Emits `tcgen05`+TMEM (`sm_100a`/`sm_103a`), `wgmma` (`sm_90a`), or `ldmatrix`+`mma.sync`
///   (`sm_80`..`sm_89`, `sm_120a`) for every matrix contraction.
/// - Outputs exact per-chunk exit adjoint states `p_dh_chunks[B, Hv, num_chunks, Dk, Dv]`,
///   initial-state adjoint `p_dh0[B, Hv, Dk, Dv]`, and total value gradient `p_dv_new[B, T, Hv, Dv]`.
pub fn emit_recurrence_chunk_bwd_dq_dh_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(spec, facts)
}

fn plan_chunk_bwd_dq_dh_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkBwdSmemLayout), RecurrencePlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(spec.req.kind, RecurrenceKernelKind::ChunkBwdDqDh) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.reads_taken() || !spec.gated_taken() || !spec.slots_taken() || !spec.readout_taken() || !spec.own_taken() {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !spec.grouped() || !spec.chunks_cover() {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let mut plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let c = plan.chunk_size; // 64
    let dk = req.key_dim;
    let dv = req.value_dim;
    let bv = plan.value_block;
    let threads = plan.threads_per_block; // 128
    let layout = derive_chunk_bwd_smem_layout(false, req.decay, req.delta_rule, c, dk, bv)?;
    plan.stages = spec.stages(plan.stages);
    if plan.stages == 1 {
        plan.smem_bytes = layout.total_bytes;
    }
    let smem_bytes = plan.smem_bytes;

    let kernel_name = format!(
        "rime_rec_cbwd_dqdh_{}_{}_{}_c{}_dk{}_dv{}_bv{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        c,
        dk,
        dv,
        bv,
        table_tag(spec),
        spec.readout.tag(),
        if req.has_state_out { "_dhf" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        spec.target_sm,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let (hv, hk) = (req.num_heads, spec.key_heads());

    // The layer's operands as it holds them, `[B, T, H, D]`: the queries and keys a key head's, the rest a
    // value head's (`heads`).
    let mut params = vec![pointer("p_q"), pointer("p_k"), pointer("p_do")];
    let mut arg_specs =
        vec![leading_operand(io_mask, hk, dk), token_operand(io_mask, hk, dk), token_operand(io_mask, hv, dv)];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    let mut dhf_arg_idx: Option<u8> = None;
    let optional = [
        req.delta_rule.then(|| ("p_w", token_operand(io_mask, hv, dk))),
        decay_operand(req.decay, hv, dk).map(|g| ("p_g", g)),
        req.has_state_out.then(|| ("p_dh_final", head_state(hv, dk, dv))),
    ];
    for (name, arg) in optional.into_iter().flatten() {
        let idx = arg_specs.len() as u8;
        if name == "p_dh_final" {
            dhf_arg_idx = Some(idx);
        }
        param_roles.push(FormalParamRole::DeviceArg(idx));
        params.push(pointer(name));
        arg_specs.push(arg);
        scalar_rules.push(ScalarParamRule::Any);
    }
    push_table_role(spec, &mut params, &mut arg_specs, &mut param_roles, &mut scalar_rules);

    // A forked call's given memories' gradient in the entering state's (`ChunkSlots`), its held ones' after.
    let ChunkSlots { given, held, entries, .. } = spec.slots;
    let entering = if spec.slots.forked() { slot_states(hv, dk, dv, given) } else { head_state(hv, dk, dv) };
    let mut ret_specs = vec![chunk_states(spec, dv), entering, token_operand(io_mask, hv, dv)];
    params.extend([pointer("p_dh_chunks"), pointer("p_dh0"), pointer("p_dv_new")]);
    if held > 0 {
        params.push(pointer("p_dheld"));
        ret_specs.push(slot_states(hv, dk, dv, held));
    }
    if entries > 0 {
        // Each document's entry write's gradient, the memory's it entered (`ChunkSlots::entries`).
        params.push(pointer("p_dentries"));
        ret_specs.push(slot_states(hv, dk, dv, entries));
    }
    params.extend(["p_batch", "p_seq"].map(scalar));
    param_roles.extend((0..ret_specs.len() as u8).map(FormalParamRole::DeviceRet));
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend(ret_specs.iter().map(|_| ScalarParamRule::Any));
    scalar_rules.extend([ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDim { arg: 0, dim: 1 }]);

    // The final state's gradient may be the entering state's buffer; a forked call's given memories' are not its
    // shape.
    let mut allowed_aliases = Vec::new();
    if let Some(arg_index) = dhf_arg_idx.filter(|_| !spec.slots.forked()) {
        allowed_aliases.push(AliasRule { arg_index, ret_index: 1, required: false });
    }

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [value_head_rows(hv), GridDimRule::Fixed(dv / bv), GridDimRule::Fixed(1)],
    smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 64,
        tile_n: bv.min(64),
        tile_k: 16,
        stages: plan.stages,
        smem_bytes,
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: true,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    };
    Ok((planned, layout))
}

/// Plans `ChunkBwdDqDh` under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_recurrence_chunk_bwd_dq_dh_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_bwd_dq_dh_internal(spec, facts).map(|(planned, _)| planned)
}

/// Emits `ChunkBwdDqDh` under explicit [`NvidiaTargetFacts`].
pub fn emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = plan_chunk_bwd_dq_dh_internal(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let (hv, hk) = (req.num_heads, spec.key_heads());
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let core_matrix = is_bw || is_hopper;
    let c = plan.chunk_size; // 64
    let dk = req.key_dim;
    let dk_pad = align_up(dk, 64);
    let dv = req.value_dim;
    let bv = plan.value_block;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    // Exponents per key make `S` a sum no tensor core computes. The threads write it to a buffer of its own.
    let by_threads = matches!(req.decay, DecayKind::PerKeyDim);
    let readout = spec.readout;
    let gram = if by_threads { "%r_s_addr" } else { "%r_q_addr" };
    let decays = !matches!(req.decay, DecayKind::None);
    let documents = documents_within(spec);
    // Whether steps 3-4 scale `K_c`, `Q_c` and the carried adjoint in place: under a decay, or where a packed
    // chunk's documents cut them (`documents`).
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

    let pack_op = match req.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    let mut body = Vec::with_capacity(960);
    body.push("// Stage 4 ChunkBwdDqDh: reverse-chunk tensor-core state adjoint carry (zero atomics)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_global_ptr(&mut body, "%rd_q", "p_q");
    emit_load_global_ptr(&mut body, "%rd_k", "p_k");
    emit_load_global_ptr(&mut body, "%rd_do", "p_do");
    if req.delta_rule {
        emit_load_global_ptr(&mut body, "%rd_w", "p_w");
    }
    if !matches!(req.decay, DecayKind::None) {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
    }
    if req.has_state_out {
        emit_load_global_ptr(&mut body, "%rd_dhf", "p_dh_final");
    }
    emit_load_global_ptr(&mut body, "%rd_dhc", "p_dh_chunks");
    emit_load_global_ptr(&mut body, "%rd_dh0", "p_dh0");
    emit_load_global_ptr(&mut body, "%rd_dvn", "p_dv_new");
    let (forked, given, held) = (spec.slots.forked(), spec.slots.given, spec.slots.held);
    // A slot's block's gradient (`emit_slot_block`): the given memories', or the held ones' where the call stores
    // any.
    let slot_tables = ("%rd_dh0", if held > 0 { "%rd_held" } else { "%rd_dh0" });
    if held > 0 {
        emit_load_global_ptr(&mut body, "%rd_held", "p_dheld");
    }
    let entered = spec.slots.entries > 0;
    if entered {
        emit_load_global_ptr(&mut body, "%rd_entries", "p_dentries");
    }
    emit_batch_rows(&mut body, hv);
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    // The chunks, the last a tail of the sequence's remaining tokens where `C` does not divide it, or a packed
    // row's table's.
    emit_chunk_count(&mut body, spec, c);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("mov.u32 %r_bh, %ctaid.x;".into());
    body.push("mov.u32 %r_tmp, %ctaid.y;".into());
    body.push(format!("mul.lo.u32 %r_voff, %r_tmp, {bv};"));
    body.push("setp.ge.u32 %p_oob, %r_bh, %r_BH;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("setp.ge.u32 %p_oob, %r_voff, {dv};"));
    body.push("@%p_oob bra L_EXIT;".into());
    // Each operand advanced to the head the CTA reads: the queries' and keys' its key head.
    let mut columns = vec![("%rd_q", "%r_hk", dk * 2), ("%rd_k", "%r_hk", dk * 2), ("%rd_do", "%r_h", dv * 2)];
    if req.delta_rule {
        columns.push(("%rd_w", "%r_h", dk * 2));
    }
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => columns.push(("%rd_g", "%r_h", 4)),
        DecayKind::PerKeyDim => columns.push(("%rd_g", "%r_h", dk * 4)),
    }
    columns.push(("%rd_dvn", "%r_h", dv * 2));
    emit_heads(&mut body, spec, &columns);

    body.push("mov.u64 %rd_smem, smem_cbwd;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_ring, %r_smem_base, {};", layout.g_off));
    body.push(format!("add.u32 %r_s_addr, %r_smem_base, {};", layout.s_off));
    body.push(format!("add.u32 %r_dhf_addr, %r_smem_base, {dh_f32_off};"));
    body.push(format!("add.u32 %r_dh16_addr, %r_smem_base, {dh_16_off};"));

    if is_bw {
        body.push("add.u32 %r_bar_mma, %r_smem_base, 0;".into());
        body.push("add.u32 %r_taddr, %r_smem_base, 64;".into());
        body.push("@!%p_w0 bra L_BW_ALLOC_DONE;".into());
        body.push(format!(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
            plan.tmem_columns
        ));
        body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
        body.push("L_BW_ALLOC_DONE:".into());
        body.push("@!%p_t0 bra L_BW_MB_DONE;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_mma], 1;".into());
        body.push("L_BW_MB_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("ld.shared.u32 %r_tmem, [%r_taddr];".into());
        body.push(format!("add.u32 %r_tmem_gram, %r_tmem, {GRAM_COLUMN};"));
        body.push("shl.b32 %r_tmem_row, %r_warp, 21;".into());
        body.push("add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into());
        emit_tcgen05_local_row_map(
            &mut body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp",
        );
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    // Initialize `smem_dh_f32[dk_pad, bv]` from `p_dh_final[bh, :, v_off..]` or `0.0`.
    body.push(format!("mul.wide.u32 %rd_dh_bh, %r_bh, {};", dk * dv * 4));
    body.push("mul.wide.u32 %rd_voff_f32, %r_voff, 4;".into());
    body.push("add.u64 %rd_dh0_h, %rd_dh0, %rd_dh_bh;".into());
    body.push("add.u64 %rd_dh0_h, %rd_dh0_h, %rd_voff_f32;".into());
    if req.has_state_out {
        body.push("add.u64 %rd_dhf_h, %rd_dhf, %rd_dh_bh;".into());
        body.push("add.u64 %rd_dhf_h, %rd_dhf_h, %rd_voff_f32;".into());
    }
    let dh_pad_elems = dk_pad * bv;
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_INIT_DH:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {dh_pad_elems};"));
    body.push("@%p_done bra L_INIT_DHE;".into());
    body.push(format!("div.u32 %r_lr, %r_i, {bv};"));
    body.push(format!("rem.u32 %r_lc, %r_i, {bv};"));
    body.push("mov.f32 %f_tmp, 0f00000000;".into());
    if req.has_state_out {
        body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
        body.push("@!%p_in bra L_INIT_DH_ST;".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dhf_h, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("L_INIT_DH_ST:".into());
    }
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    body.push("add.u32 %r_saddr, %r_dhf_addr, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push("add.u32 %r_i, %r_i, 128;".into());
    body.push("bra L_INIT_DH;".into());
    body.push("L_INIT_DHE:".into());
    body.push("bar.sync 0;".into());
    // Each element of the CTA's block of the slot at `%rd_slot` (`[dk, bv]` of `Dv`-wide rows) in `%rd_ptr`, its
    // state's gradient's in shared memory at `%r_saddr` (`[dk_pad, bv]`), and `each` of it; rows past the keys none.
    let threads = plan.threads_per_block;
    let each_slot_element = |body: &mut Vec<String>, tag: &str, each: &dyn Fn(&mut Vec<String>)| {
        emit_each_element(body, dk_pad, bv, threads, tag, |body| {
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_dhf_addr, %r_soff;".into());
            emit_slot_element(body, dv);
            body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
            each(body);
        });
    };
    if forked {
        // Each slot's gradient block zero, its documents' adding to it.
        body.push("mov.u32 %r_fstore, 0;".into());
        body.push("L_SLOTS_ZERO:".into());
        body.push(format!("setp.ge.u32 %p_enter, %r_fstore, {};", given + held));
        body.push("@%p_enter bra L_SLOTS_ZEROED;".into());
        body.push("add.u32 %r_fload, %r_fstore, 1;".into());
        emit_slot_block(&mut body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff_f32");
        each_slot_element(&mut body, "SLOT_ZERO", &|body| body.push("@%p_in st.global.f32 [%rd_ptr], 0f00000000;".into()));
        body.push("add.u32 %r_fstore, %r_fstore, 1;".into());
        body.push("bra L_SLOTS_ZERO;".into());
        body.push("L_SLOTS_ZEROED:".into());
    }
    if entered {
        // Each document's entry write's gradient zero, its first chunk writing it: a document entering no chunk
        // takes none.
        body.push("setp.eq.u32 %p_entry, %r_tid, %r_tid;".into());
        body.push("mov.u32 %r_fentry, 0;".into());
        body.push("L_ENTRIES_ZERO:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_fentry, {};", spec.slots.entries));
        body.push("@%p_done bra L_ENTRIES_ZEROED;".into());
        emit_entry_block(&mut body, spec, (hv, dk, dv), "%rd_voff_f32");
        emit_each_element(&mut body, dk_pad, bv, threads, "ENTRY_ZERO", |body| {
            emit_entry_element(body, (dk, dv));
            body.push("@%p_entered st.global.f32 [%rd_ptr], 0f00000000;".into());
        });
        body.push("add.u32 %r_fentry, %r_fentry, 1;".into());
        body.push("bra L_ENTRIES_ZERO;".into());
        body.push("L_ENTRIES_ZEROED:".into());
    }

    // Step `step` walks chunk `NC - 1 - step`, from the last to the first, as the state's gradient does.
    let reversed = |body: &mut Vec<String>, step: &str, chunk: &str| {
        body.push(format!("sub.u32 {chunk}, %r_NC, {step};"));
        body.push(format!("sub.u32 {chunk}, {chunk}, 1;"));
    };
    // Copies the operands of a chunk (`emit_load_chunk`: its tokens `%r_valid_ld`, fewer than `C` in a tail, and
    // its last): `Q_c`, `K_c` and `W_c` of `[C, dk_pad]`, `dO_c[C, bv]` and `g_c`.
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        reversed(body, step, "%r_load");
        emit_load_chunk(body, spec, c, "%r_load", "%rd_load");
        if matches!(req.decay, DecayKind::PerHead) {
            // One exponent per token, which make one row of shared memory, a tail's past its last token its
            // last one's.
            body.push("mov.u32 %r_load_dst, %r_sbase;".into());
            body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
            body.push(format!("@!%p_in bra L_GPH_{suffix};"));
            body.push("min.u32 %r_lr_src, %r_tid, %r_last_ld;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_lr_src;".into());
            body.push("add.u64 %rd_load_src, %rd_load, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_load_src, %rd_load_src, {};", token_stride(hv, 1) * 4));
            body.push("add.u64 %rd_load_src, %rd_load_src, %rd_g;".into());
            body.push("shl.b32 %r_idx, %r_tid, 2;".into());
            body.push("add.u32 %r_saddr, %r_load_dst, %r_idx;".into());
            body.push("ld.global.u32 %r_g_word, [%rd_load_src];".into());
            body.push("st.shared.u32 [%r_saddr], %r_g_word;".into());
            body.push(format!("L_GPH_{suffix}:"));
        }
        // Each copy's rows: its bytes read, its shared row's bytes and the bytes between its tokens' rows (a head's
        // of every head, `token_stride`, in 64 bits).
        let mut copy = |src: &str, off: u32, row: (u32, u32, u64), core_matrix: bool, tail: Tail, tag: &str| {
            let (row_bytes, smem_row_bytes, stride_bytes) = row;
            body.push(format!("add.u32 %r_load_dst, %r_sbase, {};", off - layout.g_off));
            body.push(format!("mul.lo.u64 %rd_load_src, %rd_load, {stride_bytes};"));
            body.push(format!("add.u64 %rd_load_src, %rd_load_src, {src};"));
            emit_copy_rows(
                body, "%rd_load_src", "%r_load_dst", c, row_bytes, smem_row_bytes, stride_bytes, core_matrix, tail,
                plan.threads_per_block, &format!("{tag}_{suffix}"),
            );
        };
        if matches!(req.decay, DecayKind::PerKeyDim) {
            copy("%rd_g", layout.g_off, (dk * 4, dk * 4, token_stride(hv, dk) * 4), false, Tail::Last, "G");
        }
        let keys = (dk * 2, dk_pad * 2, token_stride(hk, dk) * 2);
        copy("%rd_q", layout.q_off, keys, core_matrix, Tail::Zeros, "Q");
        copy("%rd_k", layout.k_off, keys, core_matrix, Tail::Zeros, "K");
        copy("%rd_do_v", layout.do_off, (bv * 2, bv * 2, token_stride(hv, dv) * 2), core_matrix, Tail::Zeros, "DO");
        if req.delta_rule && !by_threads {
            copy("%rd_w", layout.w_off, (dk * 2, dk_pad * 2, token_stride(hv, dk) * 2), core_matrix, Tail::Zeros, "W");
        }
    };
    let step = |body: &mut Vec<String>| {
        for (slot, off) in [
            ("%r_g_addr", layout.g_off), ("%r_q_addr", layout.q_off),
            ("%r_k_addr", layout.k_off), ("%r_do_addr", layout.do_off),
        ] {
            body.push(format!("add.u32 {slot}, %r_sbase, {};", off - layout.g_off));
        }
        if req.delta_rule && !by_threads {
            body.push(format!("add.u32 %r_w_addr, %r_sbase, {};", layout.w_off - layout.g_off));
        }
        reversed(body, "%r_kidx", "%r_cidx");
        // The chunk's tokens: a tail's rows past them store nothing; a table's chunk of none (past its row's last)
        // leaves the state's gradient as it is, its slice of the tape zero (step 1).
        emit_chunk_span(body, spec, c, "%r_cidx", "%r_valid", "%rd_cidx");
        if spec.requested_chunks > 0 {
            // The documents starting at the chunk's rows (`%p_reset` its first row's, read at the chunk's end).
            emit_chunk_starts(body, spec, "%r_cidx");
            body.push("setp.eq.u32 %p_oob, %r_valid, 0;".into());
        }
        body.push(format!("mul.lo.u64 %rd_dvn_c, %rd_cidx, {};", token_stride(hv, dv) * 2));
        body.push("add.u64 %rd_dvn_c, %rd_dvn_c, %rd_dvn;".into());
        body.push("mul.wide.u32 %rd_tmp, %r_voff, 2;".into());
        body.push("add.u64 %rd_dvn_c, %rd_dvn_c, %rd_tmp;".into());
        if forked {
            // The chunk's forks entry, read once: the slot its document entered (`%r_fload`, its gradient added at
            // the chunk's end) and the held slot it leaves (`%r_fstore`).
            body.push("@%p_oob bra L_HELD_TAKEN;".into());
            emit_fork_entry(body, spec, "%r_cidx");
        }
        if held > 0 {
            // A storing document's last chunk: its final's gradient the held slot's, every later document entering
            // it walked already.
            body.push("setp.ne.u32 %p_left, %r_fstore, 0;".into());
            body.push("@!%p_left bra L_HELD_TAKEN;".into());
            body.push(format!("add.u32 %r_fheld, %r_fstore, {given};"));
            emit_slot_block(body, spec, (hv, dk, dv), "%r_fheld", slot_tables, "%rd_voff_f32");
            each_slot_element(body, "HELD_TAKE", &|body| {
                body.push("@!%p_in bra L_HELD_TAKE_ADDED;".into());
                body.push("ld.global.f32 %f_slot, [%rd_ptr];".into());
                body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("add.f32 %f_tmp, %f_tmp, %f_slot;".into());
                body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
                body.push("L_HELD_TAKE_ADDED:".into());
            });
            body.push("bar.sync 0;".into());
        }
        if forked {
            body.push("L_HELD_TAKEN:".into());
        }

        // 1. Persist `dH_{c+1}` to `p_dh_chunks[bh, cidx, :, v_off..]` AND pack `smem_dh_16[dk_pad, bv]`.
        body.push("mul.wide.u32 %rd_bhc, %r_bh, %r_NC;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_cidx;".into());
        body.push("add.u64 %rd_bhc, %rd_bhc, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_dhc_c, %rd_bhc, {};", dk * dv * 4));
        body.push("add.u64 %rd_dhc_c, %rd_dhc, %rd_dhc_c;".into());
        body.push("add.u64 %rd_dhc_c, %rd_dhc_c, %rd_voff_f32;".into());
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_SAVE_DH:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dh_pad_elems};"));
        body.push("@%p_done bra L_SAVE_DHE;".into());
        body.push(format!("div.u32 %r_lr, %r_i, {bv};"));
        body.push(format!("rem.u32 %r_lc, %r_i, {bv};"));
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_dhf_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        if spec.requested_chunks > 0 {
            body.push("@%p_oob mov.f32 %f_tmp, 0f00000000;".into());
        }
        body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
        body.push("@!%p_in bra L_SAVE_DH_PACK;".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dhc_c, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        body.push("L_SAVE_DH_PACK:".into());
        emit_pack_f32_to_16(body, "%f_tmp", req.dtype);
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        if core_matrix {
            emit_core_matrix_addr(body, "%r_saddr", "%r_dh16_addr", "%r_lr", "%r_lcb", bv * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_lcb;", bv * 2));
            body.push("add.u32 %r_saddr, %r_dh16_addr, %r_saddr;".into());
        }
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
        body.push("add.u32 %r_i, %r_i, 128;".into());
        body.push("bra L_SAVE_DH;".into());
        body.push("L_SAVE_DHE:".into());
        if spec.requested_chunks > 0 {
            body.push("@%p_oob bra L_CHUNK_SKIP;".into());
        }

        // 2. Compute the readout's decayed `S[C, C]` (BF16/F16 core-matrix or row-major): its mask and its queries'
        //    exponents the readout's (`ChunkReadout`).
        if by_threads {
            // Exact FP32 relative-exponent Gram `S[i, j] = mask(i, j) ? sum_d Q[i,d]*K[j,d]*exp2(gq[i,d]-g[j,d]) : 0`.
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push("L_SPKD:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * c));
            body.push("@%p_done bra L_SPKD_END;".into());
            body.push(format!("div.u32 %r_lr, %r_i, {c};"));
            body.push(format!("rem.u32 %r_lc, %r_i, {c};"));
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            emit_readout_mask(body, readout, "%p_oob_s", "%r_lc", "%r_lr");
            if documents {
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
                body.push("setp.ge.u32 %p_doc, %r_lc, %r_dfirst;".into());
                body.push("and.pred %p_oob_s, %p_oob_s, %p_doc;".into());
            }
            body.push("@!%p_oob_s bra L_SPKD_ST;".into());
            body.push("mov.u32 %r_d, 0;".into());
            body.push("L_SPKD_D:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dk};"));
            body.push("@%p_ddone bra L_SPKD_ST;".into());
            body.push("shl.b32 %r_dcb, %r_d, 1;".into());
            if core_matrix {
                emit_core_matrix_addr(body, "%r_saddr", "%r_q_addr", "%r_lr", "%r_dcb", dk_pad * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_dcb;", dk_pad * 2));
                body.push("add.u32 %r_saddr, %r_q_addr, %r_saddr;".into());
            }
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, "%f_qv", req.dtype);
            if core_matrix {
                emit_core_matrix_addr(body, "%r_saddr", "%r_k_addr", "%r_lc", "%r_dcb", dk_pad * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lc, {}, %r_dcb;", dk_pad * 2));
                body.push("add.u32 %r_saddr, %r_k_addr, %r_saddr;".into());
            }
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, "%f_kv", req.dtype);
            let key = Some(("%r_d", dk));
            emit_query_exponent(body, readout, "%f_gi", "%r_g_addr", "%r_lr", key, ("%r_idx", "%r_saddr"));
            body.push(format!("mad.lo.u32 %r_idx, %r_lc, {dk}, %r_d;"));
            body.push("shl.b32 %r_soff, %r_idx, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_gj, [%r_saddr];".into());
            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push("mul.f32 %f_tmp, %f_qv, %f_kv;".into());
            body.push("fma.rn.f32 %f_sum, %f_tmp, %f_dg, %f_sum;".into());
            body.push("add.u32 %r_d, %r_d, 1;".into());
            body.push("bra L_SPKD_D;".into());
            body.push("L_SPKD_ST:".into());
            emit_pack_f32_to_16(body, "%f_sum", req.dtype);
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            if core_matrix {
                emit_core_matrix_addr(body, "%r_saddr", "%r_s_addr", "%r_lr", "%r_lcb", c * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_lcb;", c * 2));
                body.push("add.u32 %r_saddr, %r_s_addr, %r_saddr;".into());
            }
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
            body.push("add.u32 %r_i, %r_i, 128;".into());
            body.push("bra L_SPKD;".into());
            body.push("L_SPKD_END:".into());
        } else {
            // Tensor-core `S = Q_c @ K_c^T` (`[64, dk_pad] @ [64, dk_pad]^T`).
            // Without decay or documents, steps 3-4 are skipped and `DH_QDO_0_0` runs next on a disjoint TMEM
            // column without modifying `Q_c` or `K_c`, so Blackwell overlaps both before waiting.
            emit_rec_bwd_tc_mma_ss(
                body, family, GRAM, req.dtype, c, dk_pad, "%r_q_addr", 0, dk_pad * 2, false,
                "%r_k_addr", 0, dk_pad * 2, false, false, !scaled, "S_QK",
            );
        }
        if by_threads || !is_bw {
            // From here `dH` accumulates and decays scale `K_c` and `Q_c` in place. A `tcgen05` product ends so.
            if core_matrix {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }

        // 3. Scale `K_c` in-place to `K_dec[i, d] = K_c[i, d] * exp2(g_end[d] - g[i, d])`, a packed chunk's rows
        //    before its last document zero (the leaving state its last document's).
        if scaled {
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push("L_KDEC:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * dk));
            body.push("@%p_done bra L_KDECE;".into());
            body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
            body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            if core_matrix {
                emit_core_matrix_addr(body, "%r_saddr", "%r_k_addr", "%r_lr", "%r_lcb", dk_pad * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_lcb;", dk_pad * 2));
                body.push("add.u32 %r_saddr, %r_k_addr, %r_saddr;".into());
            }
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, "%f_kv", req.dtype);
            if matches!(req.decay, DecayKind::PerHead) {
                body.push(format!("ld.shared.f32 %f_gend, [%r_g_addr + {}];", (c - 1) * 4));
                body.push("shl.b32 %r_soff, %r_lr, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_gptr];".into());
            } else if decays {
                body.push(format!("mad.lo.u32 %r_idx, {}, {dk}, %r_lc;", c - 1));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gend, [%r_gptr];".into());
                body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_lc;"));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_gptr];".into());
            }
            if decays {
                body.push("sub.f32 %f_dg, %f_gend, %f_gi;".into());
                body.push(format!("{ex2} %f_dg, %f_dg;"));
                body.push("mul.f32 %f_kv, %f_kv, %f_dg;".into());
            }
            if documents {
                emit_last_document(body, "%p_doc", "%r_lr");
                body.push("selp.f32 %f_kv, %f_kv, 0f00000000, %p_doc;".into());
            }
            emit_pack_f32_to_16(body, "%f_kv", req.dtype);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
            body.push("add.u32 %r_i, %r_i, 128;".into());
            body.push("bra L_KDEC;".into());
            body.push("L_KDECE:".into());
            if core_matrix {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }

        // 4. Decay `smem_dh_f32[d, v] *= exp2(g_end[d])` and scale `Q_c` in-place to `Q_dec = Q_c * exp2(gq)`, its
        //    exponent the readout's: a packed chunk's carried adjoint none where a document starts past its first
        //    row (its entering state reaching its last document none), its queries past its first document zero.
        if scaled {
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push("L_DHDEC:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_i, {};", dk * bv));
            body.push("@%p_done bra L_DHDECE;".into());
            body.push(format!("div.u32 %r_lr, %r_i, {bv};"));
            match req.decay {
                DecayKind::PerHead => body.push(format!("ld.shared.f32 %f_gend, [%r_g_addr + {}];", (c - 1) * 4)),
                DecayKind::PerKeyDim => {
                    body.push(format!("mad.lo.u32 %r_idx, {}, {dk}, %r_lr;", c - 1));
                    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                    body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                    body.push("ld.shared.f32 %f_gend, [%r_gptr];".into());
                }
                DecayKind::None => {}
            }
            if decays {
                body.push(format!("{ex2} %f_dg, %f_gend;"));
            } else {
                body.push("mov.f32 %f_dg, 0f3F800000;".into());
            }
            if documents {
                emit_one_document_throughout(body, "%p_doc");
                body.push("selp.f32 %f_dg, %f_dg, 0f00000000, %p_doc;".into());
            }
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_dhf_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
            body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
            body.push("add.u32 %r_i, %r_i, 128;".into());
            body.push("bra L_DHDEC;".into());
            body.push("L_DHDECE:".into());

            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push("L_QDEC:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * dk));
            body.push("@%p_done bra L_QDECE;".into());
            body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
            body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            if core_matrix {
                emit_core_matrix_addr(body, "%r_saddr", "%r_q_addr", "%r_lr", "%r_lcb", dk_pad * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_lcb;", dk_pad * 2));
                body.push("add.u32 %r_saddr, %r_q_addr, %r_saddr;".into());
            }
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, "%f_qv", req.dtype);
            if decays {
                let key = by_threads.then_some(("%r_lc", dk));
                emit_query_exponent(body, readout, "%f_gi", "%r_g_addr", "%r_lr", key, ("%r_idx", "%r_gptr"));
                body.push(format!("{ex2} %f_dg, %f_gi;"));
                body.push("mul.f32 %f_qv, %f_qv, %f_dg;".into());
            }
            if documents {
                emit_first_document(body, "%p_doc", "%r_lr");
                body.push("selp.f32 %f_qv, %f_qv, 0f00000000, %p_doc;".into());
            }
            emit_pack_f32_to_16(body, "%f_qv", req.dtype);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
            body.push("add.u32 %r_i, %r_i, 128;".into());
            body.push("bra L_QDEC;".into());
            body.push("L_QDECE:".into());
            if core_matrix {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }

        // 5. Accumulate `dH_c[dk_pad, bv] += Q_dec^T @ dO_c` in 64-row × <=64-col tensor-core tiles!
        for d_stripe in 0..(dk_pad / 64) {
            let d0 = d_stripe * 64;
            let q_sl = slice_byte_offset(d0, dk_pad * 2, true, core_matrix);
            let mut bv_o = 0u32;
            let mut bv_i = 0u32;
            while bv_o < bv {
                let nt = (bv - bv_o).min(64);
                let do_sl = slice_byte_offset(bv_o, bv * 2, true, core_matrix);
                emit_rec_bwd_tc_mma_ss(
                    body, family, SLICE, req.dtype, nt, c, "%r_q_addr", q_sl, dk_pad * 2, true,
                    "%r_do_addr", do_sl, bv * 2, true, false, false, &format!("DH_QDO_{d_stripe}_{bv_i}"),
                );
                emit_drain_tc_to_smem_f32(
                    body, family, nt, "%r_dhf_addr", d0, bv_o, bv, SmemAccumMode::Add,
                    &format!("DH_QDO_{d_stripe}_{bv_i}"),
                );
                body.push("bar.sync 0;".into());
                bv_o += nt;
                bv_i += 1;
            }
        }

        // `S` replaces `Q_c`, whose last product is done, once its rows are decayed and cut off at the diagonal.
        if !by_threads {
            if is_bw {
                if matches!(req.decay, DecayKind::PerHead) {
                    emit_query_exponent(body, readout, "%f_gi", "%r_g_addr", "%r_lrow", None, ("%r_soff", "%r_saddr"));
                }
                if documents {
                    emit_document_first_row(body, "%r_dfirst", "%r_lrow");
                }
                for c8 in 0..(c / 8) {
                    let col0 = c8 * 8;
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {};", GRAM_COLUMN + col0));
                    body.push(
                        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_c0,%f_c1,%f_c2,%f_c3,%f_c4,%f_c5,%f_c6,%f_c7}, [%r_tcol];"
                            .into(),
                    );
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                    body.push(format!("@!%p_lrow_ok bra L_BS_{c8};"));
                    for j in 0..8u32 {
                        let col = col0 + j;
                        emit_readout_mask(body, readout, "%p_in", &col.to_string(), "%r_lrow");
                        if documents {
                            body.push(format!("setp.ge.u32 %p_doc, {col}, %r_dfirst;"));
                            body.push("and.pred %p_in, %p_in, %p_doc;".into());
                        }
                        if matches!(req.decay, DecayKind::PerHead) {
                            body.push(format!("ld.shared.f32 %f_gj, [%r_g_addr + {}];", col * 4));
                            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
                            body.push(format!("{ex2} %f_dg, %f_dg;"));
                            body.push(format!("mul.f32 %f_c{j}, %f_c{j}, %f_dg;"));
                        }
                        body.push(format!("selp.f32 %f_c{j}, %f_c{j}, 0f00000000, %p_in;"));
                    }
                    for pair in 0..4u32 {
                        body.push(format!(
                            "{pack_op} %r_pk{pair}, %f_c{}, %f_c{};",
                            pair * 2 + 1,
                            pair * 2
                        ));
                    }
                    body.push(format!("mov.u32 %r_lcb, {};", col0 * 2));
                    emit_core_matrix_addr(body, "%r_saddr", "%r_q_addr", "%r_lrow", "%r_lcb", c * 2);
                    body.push("st.shared.v4.b32 [%r_saddr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                    body.push(format!("L_BS_{c8}:"));
                }
                body.push("tcgen05.fence::before_thread_sync;".into());
            } else {
                if documents {
                    emit_document_first_row(body, "%r_dfirst", "%r_row0");
                    emit_document_first_row(body, "%r_dfirst1", "%r_row1");
                }
                for g in 0..(c / 8) {
                    let r0 = g * 4;
                    for (ri, row_r, first) in [(0u32, "%r_row0", "%r_dfirst"), (1u32, "%r_row1", "%r_dfirst1")] {
                        if matches!(req.decay, DecayKind::PerHead) {
                            let scratch = ("%r_soff", "%r_saddr");
                            emit_query_exponent(body, readout, "%f_gi", "%r_g_addr", row_r, None, scratch);
                        }
                        for d in 0..2u32 {
                            let f = r0 + ri * 2 + d;
                            body.push(format!("add.u32 %r_dc, %r_c2, {};", g * 8 + d));
                            emit_readout_mask(body, readout, "%p_in", "%r_dc", row_r);
                            if documents {
                                body.push(format!("setp.ge.u32 %p_doc, %r_dc, {first};"));
                                body.push("and.pred %p_in, %p_in, %p_doc;".into());
                            }
                            if matches!(req.decay, DecayKind::PerHead) {
                                body.push("shl.b32 %r_soff, %r_dc, 2;".into());
                                body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                                body.push("ld.shared.f32 %f_gj, [%r_saddr];".into());
                                body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
                                body.push(format!("{ex2} %f_dg, %f_dg;"));
                                body.push(format!("mul.f32 %f_s{f}, %f_s{f}, %f_dg;"));
                            }
                            body.push(format!("selp.f32 %f_tmp, %f_s{f}, 0f00000000, %p_in;"));
                            emit_pack_f32_to_16(body, "%f_tmp", req.dtype);
                            body.push("shl.b32 %r_lcb, %r_dc, 1;".into());
                            if core_matrix {
                                emit_core_matrix_addr(body, "%r_saddr", "%r_q_addr", row_r, "%r_lcb", c * 2);
                            } else {
                                body.push(format!("mad.lo.u32 %r_saddr, {row_r}, {}, %r_lcb;", c * 2));
                                body.push("add.u32 %r_saddr, %r_q_addr, %r_saddr;".into());
                            }
                            body.push("st.shared.b16 [%r_saddr], %h0;".into());
                        }
                    }
                }
            }
            if core_matrix {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }

        // 6. Compute `dV_new[C, bv] = S^T @ dO_c + K_dec @ dH_{c+1}` in `n_tile <= 64` slices on
        //    tensor cores and write directly to `p_dv_new[bh, c*C.., v_off..]`. The delta rule needs it again, so each
        //    slice also replaces that of `dO_c`, which nothing reads any more.
        let mut bv_off = 0u32;
        let mut bv_idx = 0u32;
        while bv_off < bv {
            let nt = (bv - bv_off).min(64);
            let do_sl = slice_byte_offset(bv_off, bv * 2, true, core_matrix);
            let dh_sl = slice_byte_offset(bv_off, bv * 2, true, core_matrix);
            // First contraction: `S^T [64, 64] @ dO_c [64, nt]` (both MN-major -> zero transpose).
            emit_rec_bwd_tc_mma_ss(
                body, family, SLICE, req.dtype, nt, c, gram, 0, c * 2, true, "%r_do_addr",
                do_sl, bv * 2, true, false, true, &format!("DV_INTRA_{bv_idx}"),
            );
            // Accumulate `K_dec @ dH_{c+1}` directly onto FP32 TMEM / `%f_c` accumulators.
            emit_rec_bwd_tc_mma_ss(
                body, family, SLICE, req.dtype, nt, dk_pad, "%r_k_addr", 0, dk_pad * 2, false,
                "%r_dh16_addr", dh_sl, bv * 2, true, true, false, &format!("DV_INTER_{bv_idx}"),
            );
            if req.delta_rule && !is_bw {
                // Every warp has read this slice of `dO_c` before it is replaced.
                body.push("bar.sync 0;".into());
            }
            // Store finalized FP32 `dV_new[64, nt]` to `p_dv_new[bh, c*C.., v_off + bv_off..]`.
            if is_bw {
                for c8 in 0..(nt / 8) {
                    let col0 = c8 * 8;
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {col0};"));
                    body.push(
                        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_c0,%f_c1,%f_c2,%f_c3,%f_c4,%f_c5,%f_c6,%f_c7}, [%r_tcol];"
                            .into(),
                    );
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                    if c8 + 1 == nt / 8 {
                        // The next product may overwrite these columns while the last of them are stored.
                        emit_tmem_barrier(body, 1);
                    }
                    body.push(format!("@!%p_lrow_ok bra L_BDV_{bv_idx}_{c8};"));
                    for pair in 0..4u32 {
                        let (hi, lo) = (pair * 2 + 1, pair * 2);
                        body.push(format!("{pack_op} %r_pk{pair}, %f_c{hi}, %f_c{lo};"));
                    }
                    emit_row_address(
                        body, "%rd_dvn_c", "%r_lrow", token_stride(hv, dv) * 2, Column::At(bv_off + col0), 2,
                    );
                    body.push("setp.lt.u32 %p_rowok, %r_lrow, %r_valid;".into());
                    body.push("@%p_rowok st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                    if req.delta_rule {
                        body.push(format!("mov.u32 %r_lcb, {};", (bv_off + col0) * 2));
                        emit_core_matrix_addr(body, "%r_saddr", "%r_do_addr", "%r_lrow", "%r_lcb", bv * 2);
                        body.push("st.shared.v4.b32 [%r_saddr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                    }
                    body.push(format!("L_BDV_{bv_idx}_{c8}:"));
                }
            } else {
                for g in 0..(nt / 8) {
                    let r0 = g * 4;
                    for (ri, row_r) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                        let f = r0 + ri * 2;
                        body.push(format!("{pack_op} %r_pk0, %f_c{}, %f_c{f};", f + 1));
                        body.push(format!("add.u32 %r_dc, %r_c2, {};", bv_off + g * 8));
                        emit_row_address(body, "%rd_dvn_c", row_r, token_stride(hv, dv) * 2, Column::Of("%r_dc"), 2);
                        body.push(format!("setp.lt.u32 %p_rowok, {row_r}, %r_valid;"));
                        body.push("@%p_rowok st.global.b32 [%rd_ptr], %r_pk0;".into());
                        if req.delta_rule {
                            body.push("shl.b32 %r_lcb, %r_dc, 1;".into());
                            if core_matrix {
                                emit_core_matrix_addr(body, "%r_saddr", "%r_do_addr", row_r, "%r_lcb", bv * 2);
                            } else {
                                body.push(format!("mad.lo.u32 %r_saddr, {row_r}, {}, %r_lcb;", bv * 2));
                                body.push("add.u32 %r_saddr, %r_do_addr, %r_saddr;".into());
                            }
                            body.push("st.shared.b32 [%r_saddr], %r_pk0;".into());
                        }
                    }
                }
            }
            body.push("bar.sync 0;".into());
            bv_off += nt;
            bv_idx += 1;
        }

        // 7. Delta-rule (`V_new = U - W @ H_c`): `dH_c[dk_pad, bv] -= W_c^T @ dV_new` on tensor cores!
        if req.delta_rule {
            if core_matrix {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
            for d_stripe in 0..(dk_pad / 64) {
                let d0 = d_stripe * 64;
                // The final dV slice retired the keywise Gram matrix. Its single tile holds one
                // stripe of W through all value slices, independently of the prefetch ring.
                let (w, w_sl, pitch) = if by_threads {
                    body.push(format!("mul.lo.u64 %rd_load_src, %rd_cidx, {};", token_stride(hv, dk) * 2));
                    body.push("add.u64 %rd_load_src, %rd_load_src, %rd_w;".into());
                    body.push(format!("add.u64 %rd_load_src, %rd_load_src, {};", d0 * 2));
                    emit_stage_tile(
                        body, Staged::Narrow, "%rd_load_src", gram, (c, "%r_valid"), ((dk - d0).min(c), c),
                        hv * dk, core_matrix, threads, &format!("W_{d_stripe}"),
                    );
                    if core_matrix {
                        body.push("fence.proxy.async.shared::cta;".into());
                    }
                    body.push("bar.sync 0;".into());
                    (gram, 0, c * 2)
                } else {
                    ("%r_w_addr", slice_byte_offset(d0, dk_pad * 2, true, core_matrix), dk_pad * 2)
                };
                let mut bv_o = 0u32;
                let mut bv_i = 0u32;
                while bv_o < bv {
                    let nt = (bv - bv_o).min(64);
                    let dvn_sl = slice_byte_offset(bv_o, bv * 2, true, core_matrix);
                    emit_rec_bwd_tc_mma_ss(
                        body, family, SLICE, req.dtype, nt, c, w, w_sl, pitch, true,
                        "%r_do_addr", dvn_sl, bv * 2, true, false, false, &format!("DH_WDV_{d_stripe}_{bv_i}"),
                    );
                    emit_drain_tc_to_smem_f32(
                        body, family, nt, "%r_dhf_addr", d0, bv_o, bv, SmemAccumMode::Sub,
                        &format!("DH_WDV_{d_stripe}_{bv_i}"),
                    );
                    body.push("bar.sync 0;".into());
                    bv_o += nt;
                    bv_i += 1;
                }
            }
        }
        if forked {
            // A forked document's first chunk entered its table slot: the slot's gradient takes the state's (a given
            // memory's, `p_dh0`, or a held one's, `p_dheld`, which the document leaving it takes up at its last
            // chunk), and the state before it, another document's, none (`%r_fload`, `%p_enter`: the entry the
            // chunk's start read).
            body.push("@!%p_enter bra L_CHUNK_SKIP;".into());
            body.push("setp.ne.u32 %p_reset, %r_fload, 0;".into());
            body.push("@!%p_reset bra L_SLOT_FOUND;".into());
            emit_slot_block(body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff_f32");
            body.push("L_SLOT_FOUND:".into());
            if entered {
                emit_entry_block(body, spec, (hv, dk, dv), "%rd_voff_f32");
            }
            each_slot_element(body, "SLOT_GRAD", &|body| {
                body.push("and.pred %p_in, %p_in, %p_reset;".into());
                body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("@%p_in ld.global.f32 %f_slot, [%rd_ptr];".into());
                body.push("@%p_in add.f32 %f_slot, %f_slot, %f_tmp;".into());
                body.push("@%p_in st.global.f32 [%rd_ptr], %f_slot;".into());
                if entered {
                    // The document's entry write's gradient, the memory's it entered.
                    emit_entry_element(body, (dk, dv));
                    body.push("@%p_entered st.global.f32 [%rd_ptr], %f_tmp;".into());
                }
                body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
            });
            body.push("bar.sync 0;".into());
            body.push("L_CHUNK_SKIP:".into());
        } else if spec.requested_chunks > 0 {
            // A chunk starting a document entered its state as zero: the state before it, another document's,
            // takes none of its gradient (`%p_reset`, read at the chunk's start).
            body.push("@!%p_reset bra L_CHUNK_SKIP;".into());
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push("L_RESET_DH:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_i, {dh_pad_elems};"));
            body.push("@%p_done bra L_RESET_DHE;".into());
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_dhf_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
            body.push(format!("add.u32 %r_i, %r_i, {};", plan.threads_per_block));
            body.push("bra L_RESET_DH;".into());
            body.push("L_RESET_DHE:".into());
            body.push("bar.sync 0;".into());
            body.push("L_CHUNK_SKIP:".into());
        }
    };
    // The chunks go from the last to the first, as the state's gradient does.
    body.push("mul.wide.u32 %rd_do_v, %r_voff, 2;".into());
    body.push("add.u64 %rd_do_v, %rd_do_v, %rd_do;".into());
    let copies = Copies::CpAsync { tensor_cores: core_matrix };
    emit_shared_ring(&mut body, ring, copies, "L_CHUNK_END", &load, &step, &|_| {});
    body.push("L_CHUNK_END:".into());
    if is_bw {
        let end = body.len();
        insert_tmem_free(&mut body, end, ("%r_tmem", plan.tmem_columns), 1, "%p_w0");
    }

    // Store final `dH_0[bh, :, v_off..]` to `p_dh0` (a forked call's slots took their gradients as they went).
    if !forked {
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_ST_DH0:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {};", dk * bv));
        body.push("@%p_done bra L_ST_DH0E;".into());
        body.push(format!("div.u32 %r_lr, %r_i, {bv};"));
        body.push(format!("rem.u32 %r_lc, %r_i, {bv};"));
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_dhf_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dh0_h, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        body.push("add.u32 %r_i, %r_i, 128;".into());
        body.push("bra L_ST_DH0;".into());
        body.push("L_ST_DH0E:".into());
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let f_acc_names: Vec<String> = (0..32).map(|i| format!("%f_c{i}")).collect();
    let mut f32_names = vec![
        "%f_tmp".into(),
        "%f_old".into(),
        "%f_sum".into(),
        "%f_qv".into(),
        "%f_kv".into(),
        "%f_gi".into(),
        "%f_gj".into(),
        "%f_gend".into(),
        "%f_dg".into(),
        "%f_dgs0".into(),
        "%f_dgs1".into(),
    ];
    f32_names.extend(f_acc_names);
    f32_names.extend((0..32).map(|i| format!("{}{i}", GRAM.registers)));

    let reg_decls = with_ring_registers(vec![
        PtxRegDecl::named(PtxType::Pred, &STAGE_PRED),
        PtxRegDecl::named(PtxType::U32, &STAGE_U32),
        PtxRegDecl::named(PtxType::B32, &STAGE_B32),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone",
                "%p_lrow_ok", "%p_acc", "%p_wait", "%p_kdone", "%p_wrap", "%p_cp_done", "%p_cp_row", "%p_rowok",
            ],
        ),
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
                "%r_idesc", "%r_tmem", "%r_tmem_gram", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1",
                "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_b", "%r_h", "%r_hk",
                "%r_voff", "%r_valid", "%r_last", "%r_valid_ld", "%r_last_ld", "%r_lr_src", "%r_g_word",
                "%r_smem_base", "%r_g_addr", "%r_q_addr", "%r_k_addr", "%r_do_addr", "%r_s_addr",
                "%r_dhf_addr", "%r_dh16_addr", "%r_bar_mma", "%r_taddr", "%r_tmem_row",
                "%r_tcol", "%r_lrow", "%r_par", "%r_tmp", "%r_grp", "%r_clane", "%r_c2", "%r_row0",
                "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow",
                "%r_lm_atcol", "%r_i", "%r_d", "%r_lr", "%r_lc", "%r_lcb", "%r_dcb", "%r_dr",
                "%r_dc", "%r_idx", "%r_soff", "%r_saddr", "%r_gptr", "%r_cvt", "%r_cidx", "%r_load",
                "%r_load_dst", "%r_cp", "%r_src_sz", "%r_ring", "%r_kidx", "%r_stage", "%r_sbase", "%r_w_addr", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da",
                "%r_db", "%r_ar", "%r_ac", "%r_br", "%r_ld",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_do", "%rd_w", "%rd_g", "%rd_dhf", "%rd_dhc", "%rd_dh0",
                "%rd_dvn", "%rd_smem", "%rd_dh_bh", "%rd_voff_f32", "%rd_dh0_h",
                "%rd_dhf_h", "%rd_tmp", "%rd_cidx", "%rd_load", "%rd_load_src", "%rd_do_v",
                "%rd_dvn_c", "%rd_bhc", "%rd_dhc_c", "%rd_off",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ]);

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
///   `[B, T, Hv]` or `PerKeyDim` `[B, T, Hv, Dk]`) using `tcgen05` / `wgmma` / `mma.sync`.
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
) -> Result<(PlannedRecurrenceKernel, ChunkBwdSmemLayout), RecurrencePlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(spec.req.kind, RecurrenceKernelKind::ChunkBwdWyKey) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.reads_taken() || !spec.gated_taken() || !spec.slots_taken() || !spec.readout_taken() || !spec.own_taken() {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !spec.grouped() || !spec.chunks_cover() {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let plan = select_recurrence_tile(spec.req, facts)?;
    let stripe = plan.key_dim;
    let req = spec.req;
    let c = plan.chunk_size; // 64
    let dk = req.key_dim;
    let dv = req.value_dim;
    let vq = plan.value_block; // held-sum width (128 on B300/H100 when Dv >= 128!)
    let threads = plan.threads_per_block; // 128
    let smem_bytes = plan.smem_bytes;
    let layout = derive_chunk_bwd_smem_layout(true, req.decay, req.delta_rule, c, stripe, vq)?;

    let kernel_name = format!(
        "rime_rec_cbwd_wykey_{}_{}_{}_c{}_dk{}_dv{}_vq{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        c,
        dk,
        dv,
        vq,
        if stripe == dk { String::new() } else { format!("_bk{stripe}") },
        table_tag(spec),
        spec.readout.tag(),
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        spec.target_sm,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let (hv, hk) = (req.num_heads, spec.key_heads());

    // The layer's operands as it holds them, `[B, T, H, D]`: the queries and keys a key head's, the rest and
    // every gradient a value head's (a key head's own the caller's sum of its value heads').
    let mut params = ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks"].map(pointer).to_vec();
    let mut arg_specs = vec![
        leading_operand(io_mask, hk, dk),
        token_operand(io_mask, hk, dk),
        token_operand(io_mask, hv, dv),
        token_operand(io_mask, hv, dv),
        chunk_states(spec, dv),
        chunk_states(spec, dv),
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
        FormalParamRole::DeviceArg(4),
        FormalParamRole::DeviceArg(5),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 6];

    let optional = [
        req.delta_rule.then(|| ("p_dv_new", token_operand(io_mask, hv, dv))),
        decay_operand(req.decay, hv, dk).map(|g| ("p_g", g)),
    ];
    for (name, arg) in optional.into_iter().flatten() {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        params.push(pointer(name));
        arg_specs.push(arg);
        scalar_rules.push(ScalarParamRule::Any);
    }
    push_table_role(spec, &mut params, &mut arg_specs, &mut param_roles, &mut scalar_rules);

    let mut ret_specs = vec![token_operand(io_mask, hv, dk), token_operand(io_mask, hv, dk)];
    params.extend([pointer("p_dq"), pointer("p_dk")]);
    param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
    scalar_rules.extend([ScalarParamRule::Any; 2]);
    let returned = [
        req.delta_rule.then(|| ("p_dw", token_operand(io_mask, hv, dk))),
        decay_operand(req.decay, hv, dk).map(|g| ("p_dg", g)),
    ];
    for (name, ret) in returned.into_iter().flatten() {
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        params.push(pointer(name));
        ret_specs.push(ret);
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.extend(["p_batch", "p_seq"].map(scalar));
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        chunk_grid(spec),
        value_head_rows(hv),
        GridDimRule::Fixed(1),
    ],
    smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 64,
        tile_n: c,
        tile_k: 16,
        stages: 1,
        smem_bytes,
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: true,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    };
    Ok((planned, layout))
}

/// Plans `ChunkBwdWyKey` under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_recurrence_chunk_bwd_wy_key_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_bwd_wy_key_internal(spec, facts).map(|(planned, _)| planned)
}

/// Emits `ChunkBwdWyKey` under explicit [`NvidiaTargetFacts`].
pub fn emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = plan_chunk_bwd_wy_key_internal(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let (hv, hk) = (req.num_heads, spec.key_heads());
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let core_matrix = is_bw || is_hopper;
    let c = plan.chunk_size; // 64
    let width = req.key_dim;
    let dk = plan.key_dim;
    let striped = dk < width;
    let dv = req.value_dim;
    let vq = plan.value_block; // held-sum width (128 on B300/H100 when Dv >= 128!)
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    // The readout's queries' exponents (`ChunkReadout`): before the update each its token's before, apart from it
    // in every other readout.
    let readout = spec.readout;
    let before = matches!(readout, ChunkReadout::Before);
    let decays = !matches!(req.decay, DecayKind::None);
    let documents = documents_within(spec);
    let g_off = layout.g_off;
    let ds_off = layout.ds_off;
    let dq_off = layout.dq_off;
    let dk_off = layout.dk_off;
    let dw_off = layout.dw_off;
    let sa_off = layout.sa_off;
    let sb_off = layout.sb_off;

    let mut body = Vec::with_capacity(1100);
    body.push("// Stage 4 ChunkBwdWyKey: vq held-sum dS_qk + fused WY/Key backward (zero atomics)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_global_ptr(&mut body, "%rd_q", "p_q");
    emit_load_global_ptr(&mut body, "%rd_k", "p_k");
    emit_load_global_ptr(&mut body, "%rd_vn", "p_v_new");
    emit_load_global_ptr(&mut body, "%rd_do", "p_do");
    emit_load_global_ptr(&mut body, "%rd_hc", "p_h_chunks");
    emit_load_global_ptr(&mut body, "%rd_dhc", "p_dh_chunks");
    if req.delta_rule {
        emit_load_global_ptr(&mut body, "%rd_dvn", "p_dv_new");
        emit_load_global_ptr(&mut body, "%rd_dw", "p_dw");
    }
    if !matches!(req.decay, DecayKind::None) {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
        emit_load_global_ptr(&mut body, "%rd_dg", "p_dg");
    }
    emit_load_global_ptr(&mut body, "%rd_dq", "p_dq");
    emit_load_global_ptr(&mut body, "%rd_dk", "p_dk");
    emit_batch_rows(&mut body, hv);
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    // The chunks, the last a tail of the sequence's remaining tokens where `C` does not divide it, or a packed
    // row's table's.
    emit_chunk_count(&mut body, spec, c);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("mov.u32 %r_cidx, %ctaid.x;".into());
    body.push("mov.u32 %r_bh, %ctaid.y;".into());
    body.push("setp.ge.u32 %p_oob, %r_cidx, %r_NC;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_bh, %r_BH;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    // Each operand and gradient advanced to the head the CTA reads or writes: the queries and keys its key
    // head's.
    let mut columns = vec![
        ("%rd_q", "%r_hk", width * 2),
        ("%rd_k", "%r_hk", width * 2),
        ("%rd_vn", "%r_h", dv * 2),
        ("%rd_do", "%r_h", dv * 2),
        ("%rd_dq", "%r_h", width * 2),
        ("%rd_dk", "%r_h", width * 2),
    ];
    if req.delta_rule {
        columns.extend([("%rd_dvn", "%r_h", dv * 2), ("%rd_dw", "%r_h", width * 2)]);
    }
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => columns.extend([("%rd_g", "%r_h", 4), ("%rd_dg", "%r_h", 4)]),
        DecayKind::PerKeyDim => columns.extend([("%rd_g", "%r_h", width * 4), ("%rd_dg", "%r_h", width * 4)]),
    }
    emit_heads(&mut body, spec, &columns);
    // The chunk's tokens (`%r_valid`, fewer than `C` in a tail; a table's chunk of none exits before its tensor
    // memory) and its first token's row of the batch row's, `b T + t0`.
    emit_launch_chunk(&mut body, spec, c, "%rd_bht");

    body.push("mov.u64 %rd_smem, smem_cbwd;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_g_addr, %r_smem_base, {g_off};"));
    body.push(format!("add.u32 %r_ds_addr, %r_smem_base, {ds_off};"));
    body.push(format!("add.u32 %r_dq_addr, %r_smem_base, {dq_off};"));
    body.push(format!("add.u32 %r_dk_addr, %r_smem_base, {dk_off};"));
    body.push(format!("add.u32 %r_dw_addr, %r_smem_base, {dw_off};"));
    body.push(format!("add.u32 %r_sa_addr, %r_smem_base, {sa_off};"));
    body.push(format!("add.u32 %r_sb_addr, %r_smem_base, {sb_off};"));
    // The stripe's exponents are dead at the final reduction, but later stripes still read dS.
    // The head exponent vector takes one aligned KiB, enough for the CTA's two floats per lane.
    body.push("mov.u32 %r_dgs_addr, %r_g_addr;".into());

    if is_bw {
        body.push("add.u32 %r_bar_mma, %r_smem_base, 0;".into());
        body.push("add.u32 %r_taddr, %r_smem_base, 64;".into());
        body.push("@!%p_w0 bra L_BW_ALLOC_DONE;".into());
        body.push(format!(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
            plan.tmem_columns
        ));
        body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
        body.push("L_BW_ALLOC_DONE:".into());
        body.push("@!%p_t0 bra L_BW_MB_DONE;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_mma], 1;".into());
        body.push("L_BW_MB_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("ld.shared.u32 %r_tmem, [%r_taddr];".into());
        body.push("shl.b32 %r_tmem_row, %r_warp, 21;".into());
        body.push("add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into());
        emit_tcgen05_local_row_map(
            &mut body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp",
        );
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    // Per-chunk global pointers, each operand's every head's row apart from the chunk's first, `%rd_bht`.
    body.push(format!("mul.lo.u64 %rd_qk_off, %rd_bht, {};", token_stride(hk, width) * 2));
    body.push("add.u64 %rd_q_c, %rd_q, %rd_qk_off;".into());
    body.push("add.u64 %rd_k_c, %rd_k, %rd_qk_off;".into());
    body.push(format!("mul.lo.u64 %rd_qk_off, %rd_bht, {};", token_stride(hv, width) * 2));
    body.push("add.u64 %rd_dq_c, %rd_dq, %rd_qk_off;".into());
    body.push("add.u64 %rd_dk_c, %rd_dk, %rd_qk_off;".into());
    if req.delta_rule {
        body.push("add.u64 %rd_dw_c, %rd_dw, %rd_qk_off;".into());
    }
    body.push(format!("mul.lo.u64 %rd_v_off, %rd_bht, {};", token_stride(hv, dv) * 2));
    body.push("add.u64 %rd_vn_c, %rd_vn, %rd_v_off;".into());
    body.push("add.u64 %rd_do_c, %rd_do, %rd_v_off;".into());
    if req.delta_rule {
        body.push("add.u64 %rd_dvn_c, %rd_dvn, %rd_v_off;".into());
    }
    body.push("mul.wide.u32 %rd_bhc, %r_bh, %r_NC;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_cidx;".into());
    body.push("add.u64 %rd_bhc, %rd_bhc, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_h_off, %rd_bhc, {};", width * dv * 4));
    body.push("add.u64 %rd_dhc_c, %rd_dhc, %rd_h_off;".into());
    // The chunked forward (`ChunkFwdH`) holds each chunk's entering state at its own index,
    // `p_h_chunks[bh, c] = H_c` (chunk 0's the call's initial state, zero or not): the same row as the
    // adjoints' `p_dh_chunks[bh, c]`.
    body.push("add.u64 %rd_hc_c, %rd_hc, %rd_h_off;".into());

    // Each stripe consumes the same score gradient. The first forms and packs it; the others
    // restart just the key-indexed accumulators and advance their global pointers by one stripe.
    if striped {
        body.push("mov.u32 %r_stripe, 0;".into());
        if matches!(req.decay, DecayKind::PerHead) {
            body.push("mov.f32 %f_head_sum, 0f00000000;".into());
        }
        body.push("L_KEY_STRIPE:".into());
        body.push("setp.eq.u32 %p_first_stripe, %r_stripe, 0;".into());
    }
    let zero_words = (sa_off - ds_off) / 4;
    body.push("mov.u32 %r_i, %r_tid;".into());
    if striped {
        body.push(format!("@!%p_first_stripe add.u32 %r_i, %r_i, {};", (dq_off - ds_off) / 4));
    }
    body.push("L_ZACC:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {zero_words};"));
    body.push("@%p_done bra L_ZACCE;".into());
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    body.push("add.u32 %r_saddr, %r_ds_addr, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
    body.push("add.u32 %r_i, %r_i, 128;".into());
    body.push("bra L_ZACC;".into());
    body.push("L_ZACCE:".into());

    // Zero register-held `dG_state[tid (+ 128)]` and stage `g_c` into `smem_g`.
    if !matches!(req.decay, DecayKind::None) {
        body.push("mov.f32 %f_dgs0, 0f00000000;".into());
        body.push("mov.f32 %f_dgs1, 0f00000000;".into());
        if matches!(req.decay, DecayKind::PerHead) {
            body.push(format!("mul.lo.u64 %rd_g_c, %rd_bht, {};", token_stride(hv, 1) * 4));
            body.push("add.u64 %rd_dg_c, %rd_dg, %rd_g_c;".into());
            body.push("add.u64 %rd_g_c, %rd_g, %rd_g_c;".into());
            body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
            body.push("@!%p_in bra L_G_DONE;".into());
            // A tail's tokens past its last hold the last one's exponent: no decay past it.
            body.push("min.u32 %r_tmp, %r_tid, %r_last;".into());
            body.push("cvt.u64.u32 %rd_off, %r_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", token_stride(hv, 1) * 4));
            body.push("add.u64 %rd_ptr, %rd_g_c, %rd_off;".into());
            body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("shl.b32 %r_soff, %r_tid, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
            body.push("L_G_DONE:".into());
        } else {
            body.push(format!("mul.lo.u64 %rd_g_c, %rd_bht, {};", token_stride(hv, width) * 4));
            body.push("add.u64 %rd_dg_c, %rd_dg, %rd_g_c;".into());
            body.push("add.u64 %rd_g_c, %rd_g, %rd_g_c;".into());
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push("L_GPKD:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * dk));
            body.push("@%p_done bra L_G_DONE;".into());
            body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
            body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
            body.push("min.u32 %r_lr, %r_lr, %r_last;".into());
            emit_row_address(&mut body, "%rd_g_c", "%r_lr", token_stride(hv, width) * 4, Column::Of("%r_lc"), 4);
            body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
            body.push("add.u32 %r_i, %r_i, 128;".into());
            body.push("bra L_GPKD;".into());
            body.push("L_G_DONE:".into());
        }
    }
    body.push("bar.sync 0;".into());

    // 1. V-streaming held-sum loop (`v_off = 0, vq, 2*vq, ... < Dv`):
    //    Holds `dS_raw[C, C]`, `dQ_inter[C, Dk]`, `dK_inter[C, Dk]`, `dW[C, Dk]`, `dG_state[Dk]`!
    body.push("mov.u32 %r_voff, 0;".into());
    body.push("L_VLOOP:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_voff, {dv};"));
    body.push("@%p_done bra L_VLOOP_END;".into());
    body.push("mul.wide.u32 %rd_voff_16, %r_voff, 2;".into());
    body.push("mul.wide.u32 %rd_voff_f32, %r_voff, 4;".into());
    body.push("add.u64 %rd_do_v, %rd_do_c, %rd_voff_16;".into());
    body.push("add.u64 %rd_vn_v, %rd_vn_c, %rd_voff_16;".into());
    body.push("add.u64 %rd_hc_v, %rd_hc_c, %rd_voff_f32;".into());
    body.push("add.u64 %rd_dhc_v, %rd_dhc_c, %rd_voff_f32;".into());

    // 1a. `dS_raw[64, 64] += dO[64, vq] @ V_new[64, vq]^T` (`vq=128` held-sum on B300/H100!).
    emit_stage_tile(
        &mut body, Staged::Narrow, "%rd_do_v", "%r_sa_addr", (c, "%r_valid"), (vq, vq), hv * dv, core_matrix,
        plan.threads_per_block, "DOV",
    );
    if striped {
        body.push("@!%p_first_stripe bra L_DS_HELD;".into());
    }
    emit_stage_tile(
        &mut body, Staged::Narrow, "%rd_vn_v", "%r_sb_addr", (c, "%r_valid"), (vq, vq), hv * dv, core_matrix,
        plan.threads_per_block, "VNV",
    );
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, req.dtype, c, vq, "%r_sa_addr", 0, vq * 2, false, "%r_sb_addr", 0,
        vq * 2, false, false, false, "DS_HELD",
    );
    emit_drain_tc_to_smem_f32(
        &mut body, family, c, "%r_ds_addr", 0, 0, c, SmemAccumMode::Add, "DS_HELD",
    );
    body.push("bar.sync 0;".into());
    if striped {
        body.push("L_DS_HELD:".into());
    }

    // 1b..1d read the chunk's entering state `H_c`.

    // 1b. Stage `H_c[dk, vq]` into `stage_b` -> `dQ_inter[64, dk] += dO[64, vq] @ H_c[dk, vq]^T`.
    emit_stage_tile(
        &mut body, Staged::Wide(req.dtype), "%rd_hc_v", "%r_sb_addr", (dk, &dk.to_string()), (vq, vq), dv,
        core_matrix, plan.threads_per_block, "HCV",
    );
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());
    let mut d_o = 0u32;
    let mut d_i = 0u32;
    while d_o < dk {
        let nt = (dk - d_o).min(64);
        let h_sl = slice_byte_offset(d_o, vq * 2, false, core_matrix);
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, req.dtype, nt, vq, "%r_sa_addr", 0, vq * 2, false, "%r_sb_addr",
            h_sl, vq * 2, false, false, false, &format!("DQ_INT_{d_i}"),
        );
        emit_drain_tc_to_smem_f32(
            &mut body, family, nt, "%r_dq_addr", 0, d_o, dk, SmemAccumMode::Add,
            &format!("DQ_INT_{d_i}"),
        );
        body.push("bar.sync 0;".into());
        d_o += nt;
        d_i += 1;
    }

    // 1c. Delta-rule: `dW[64, dk] -= dV_new[64, vq] @ H_c[dk, vq]^T` (`H_c` still hot in `stage_b`!).
    if req.delta_rule {
        body.push("add.u64 %rd_dvn_v, %rd_dvn_c, %rd_voff_16;".into());
        emit_stage_tile(
            &mut body, Staged::Narrow, "%rd_dvn_v", "%r_sa_addr", (c, "%r_valid"), (vq, vq), hv * dv, core_matrix,
            plan.threads_per_block, "DVNV",
        );
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
        let mut d_o = 0u32;
        let mut d_i = 0u32;
        while d_o < dk {
            let nt = (dk - d_o).min(64);
            let h_sl = slice_byte_offset(d_o, vq * 2, false, core_matrix);
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, req.dtype, nt, vq, "%r_sa_addr", 0, vq * 2, false, "%r_sb_addr",
                h_sl, vq * 2, false, false, false, &format!("DW_INT_{d_i}"),
            );
            emit_drain_tc_to_smem_f32(
                &mut body, family, nt, "%r_dw_addr", 0, d_o, dk, SmemAccumMode::Sub,
                &format!("DW_INT_{d_i}"),
            );
            body.push("bar.sync 0;".into());
            d_o += nt;
            d_i += 1;
        }
    }

    // 1d. Accumulate `dG_state[d] += sum_{v in vq} H_c[d, v] * dH_{c+1}[d, v]` in thread registers.
    if !matches!(req.decay, DecayKind::None) {
        let dgs_slots = if dk > 128 { 2u32 } else { 1u32 };
        for slot in 0..dgs_slots {
            let d_off = slot * 128;
            body.push(format!("add.u32 %r_d, %r_tid, {d_off};"));
            body.push(format!("setp.ge.u32 %p_done, %r_d, {dk};"));
            body.push(format!("@%p_done bra L_DGSE_{slot};"));
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            body.push("mov.u32 %r_vi, 0;".into());
            body.push(format!("L_DGS_V_{slot}:"));
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_vdone, %r_vi, {vq};"));
            body.push(format!("@%p_vdone bra L_DGS_VE_{slot};"));
            body.push(format!("mad.lo.u32 %r_idx, %r_d, {dv}, %r_vi;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_hc_v, %rd_off;".into());
            body.push("ld.global.f32 %f_hv, [%rd_ptr];".into());
            body.push("add.u64 %rd_ptr, %rd_dhc_v, %rd_off;".into());
            body.push("ld.global.f32 %f_dhv, [%rd_ptr];".into());
            body.push("fma.rn.f32 %f_sum, %f_hv, %f_dhv, %f_sum;".into());
            body.push("add.u32 %r_vi, %r_vi, 1;".into());
            body.push(format!("bra L_DGS_V_{slot};"));
            body.push(format!("L_DGS_VE_{slot}:"));
            body.push(format!("add.f32 %f_dgs{slot}, %f_dgs{slot}, %f_sum;"));
            body.push(format!("L_DGSE_{slot}:"));
        }
    }

    // 1e. Stage `V_new[64, vq]` into `stage_a` and `dH_{c+1}[dk, vq]` into `stage_b` ->
    //     `dK_inter[64, dk] += V_new[64, vq] @ dH_{c+1}[dk, vq]^T`.
    emit_stage_tile(
        &mut body, Staged::Narrow, "%rd_vn_v", "%r_sa_addr", (c, "%r_valid"), (vq, vq), hv * dv, core_matrix,
        plan.threads_per_block, "VNV2",
    );
    emit_stage_tile(
        &mut body, Staged::Wide(req.dtype), "%rd_dhc_v", "%r_sb_addr", (dk, &dk.to_string()), (vq, vq), dv,
        core_matrix, plan.threads_per_block, "DHCV",
    );
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());
    let mut d_o = 0u32;
    let mut d_i = 0u32;
    while d_o < dk {
        let nt = (dk - d_o).min(64);
        let dh_sl = slice_byte_offset(d_o, vq * 2, false, core_matrix);
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, req.dtype, nt, vq, "%r_sa_addr", 0, vq * 2, false, "%r_sb_addr",
            dh_sl, vq * 2, false, false, false, &format!("DK_INT_{d_i}"),
        );
        emit_drain_tc_to_smem_f32(
            &mut body, family, nt, "%r_dk_addr", 0, d_o, dk, SmemAccumMode::Add,
            &format!("DK_INT_{d_i}"),
        );
        body.push("bar.sync 0;".into());
        d_o += nt;
        d_i += 1;
    }

    body.push(format!("add.u32 %r_voff, %r_voff, {vq};"));
    body.push("bra L_VLOOP;".into());
    body.push("L_VLOOP_END:".into());

    // 2. Scale inter-chunk `dQ_inter[i, d] *= exp2(gq[i, d])` (the readout's query exponent), `dK_inter[i, d] *=
    //    exp2(g_end[d] - g[i, d])`, and stage `Q_c[C, dk]` into `stage_a` and `K_c[C, dk]` into `stage_b`: a packed
    //    chunk's `dQ_inter` past its first document zero (the entering state its first document's) and `dK_inter`
    //    before its last document zero (the leaving state its last's).
    emit_stage_tile(
        &mut body, Staged::Narrow, "%rd_q_c", "%r_sa_addr", (c, "%r_valid"), (dk, dk), hk * width, core_matrix,
        plan.threads_per_block, "QC",
    );
    emit_stage_tile(
        &mut body, Staged::Narrow, "%rd_k_c", "%r_sb_addr", (c, "%r_valid"), (dk, dk), hk * width, core_matrix,
        plan.threads_per_block, "KC",
    );
    if decays || documents {
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_SCALE_INTER:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * dk));
        body.push("@%p_done bra L_SCALE_INTER_E;".into());
        body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
        body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
        match req.decay {
            DecayKind::PerHead => {
                body.push(format!("ld.shared.f32 %f_gend, [%r_g_addr + {}];", (c - 1) * 4));
                body.push("shl.b32 %r_soff, %r_lr, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_gptr];".into());
            }
            DecayKind::PerKeyDim => {
                body.push(format!("mad.lo.u32 %r_idx, {}, {dk}, %r_lc;", c - 1));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gend, [%r_gptr];".into());
                body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_lc;"));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_gptr];".into());
            }
            DecayKind::None => {}
        }
        if decays {
            let query = if before {
                let key = matches!(req.decay, DecayKind::PerKeyDim).then_some(("%r_lc", dk));
                emit_query_exponent(&mut body, readout, "%f_gq", "%r_g_addr", "%r_lr", key, ("%r_idx", "%r_gptr"));
                "%f_gq"
            } else {
                "%f_gi"
            };
            body.push(format!("{ex2} %f_dg, {query};"));
        } else {
            body.push("mov.f32 %f_dg, 0f3F800000;".into());
        }
        if documents {
            emit_first_document(&mut body, "%p_doc", "%r_lr");
            body.push("selp.f32 %f_dg, %f_dg, 0f00000000, %p_doc;".into());
        }
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_dq_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());

        if decays {
            body.push("sub.f32 %f_dg, %f_gend, %f_gi;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
        } else {
            body.push("mov.f32 %f_dg, 0f3F800000;".into());
        }
        if documents {
            emit_last_document(&mut body, "%p_doc", "%r_lr");
            body.push("selp.f32 %f_dg, %f_dg, 0f00000000, %p_doc;".into());
        }
        body.push("add.u32 %r_saddr, %r_dk_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push("add.u32 %r_i, %r_i, 128;".into());
        body.push("bra L_SCALE_INTER;".into());
        body.push("L_SCALE_INTER_E:".into());
    }
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // Save `dG_end_k[d] = sum_r K[r, d] * dK_inter[r, d] + dG_state[d] * exp2(g_end[d])` in
    // thread registers BEFORE adding intra-chunk `dK_intra` into `smem_dk`!
    if !matches!(req.decay, DecayKind::None) {
        let dgs_slots = if dk > 128 { 2u32 } else { 1u32 };
        for slot in 0..dgs_slots {
            let d_off = slot * 128;
            body.push(format!("add.u32 %r_d, %r_tid, {d_off};"));
            body.push(format!("setp.ge.u32 %p_done, %r_d, {dk};"));
            body.push(format!("@%p_done bra L_DGENDE_{slot};"));
            if matches!(req.decay, DecayKind::PerHead) {
                body.push(format!("ld.shared.f32 %f_gend, [%r_g_addr + {}];", (c - 1) * 4));
            } else {
                body.push(format!("mad.lo.u32 %r_idx, {}, {dk}, %r_d;", c - 1));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gend, [%r_gptr];".into());
            }
            body.push(format!("{ex2} %f_dg, %f_gend;"));
            if documents {
                // The entering state reaches the chunk's end only where it is one document throughout.
                emit_one_document_throughout(&mut body, "%p_doc");
                body.push("selp.f32 %f_dg, %f_dg, 0f00000000, %p_doc;".into());
            }
            body.push(format!("mul.f32 %f_sum, %f_dgs{slot}, %f_dg;"));
            body.push("shl.b32 %r_dcb, %r_d, 1;".into());
            body.push("mov.u32 %r_lr, 0;".into());
            body.push(format!("L_DGEND_R_{slot}:"));
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_rdone, %r_lr, {c};"));
            body.push(format!("@%p_rdone bra L_DGEND_RE_{slot};"));
            if core_matrix {
                emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sb_addr", "%r_lr", "%r_dcb", dk * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_dcb;", dk * 2));
                body.push("add.u32 %r_saddr, %r_sb_addr, %r_saddr;".into());
            }
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(&mut body, "%f_kv", req.dtype);
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_d;"));
            body.push("shl.b32 %r_soff, %r_idx, 2;".into());
            body.push("add.u32 %r_saddr, %r_dk_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
            body.push("fma.rn.f32 %f_sum, %f_kv, %f_old, %f_sum;".into());
            body.push("add.u32 %r_lr, %r_lr, 1;".into());
            body.push(format!("bra L_DGEND_R_{slot};"));
            body.push(format!("L_DGEND_RE_{slot}:"));
            body.push(format!("mov.f32 %f_dgs{slot}, %f_sum;"));
            body.push(format!("L_DGENDE_{slot}:"));
        }
        body.push("bar.sync 0;".into());
    }

    // 3. Intra-chunk `dQ_intra` & `dK_intra`:
    //    - `PerHead`/`None`: pack causal decayed `dS[C, C]` into `smem_ds` (16-bit) and execute
    //      tensor-core `dQ += dS @ K_c` and `dK += dS^T @ Q_c`!
    //    - `PerKeyDim` (KDA): exact FP32 relative-exponent accumulation with zero `exp2(-g)` overflow!
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_PKD_IQK:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * dk));
        body.push("@%p_done bra L_PKD_IQKE;".into());
        body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
        body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_gi, [%r_gptr];".into());
        // Row `lr`'s query exponent, its key's (`%f_gi`) before the update its token's before.
        let query = if before {
            emit_query_exponent(&mut body, readout, "%f_gq", "%r_g_addr", "%r_lr", Some(("%r_lc", dk)),
                                ("%r_idx", "%r_gptr"));
            "%f_gq"
        } else {
            "%f_gi"
        };
        body.push("mov.f32 %f_sum, 0f00000000;".into());
        body.push("mov.f32 %f_sum2, 0f00000000;".into());
        // `dQ_intra[lr, lc] = sum_{mask(lr, j)} dS_raw[lr, j] * K[j, lc] * exp2(gq[lr, lc] - g[j, lc])`, its rows
        // from the first of `lr`'s document (a packed chunk's documents' pairs none).
        let end = emit_key_range(&mut body, documents, "%r_lr");
        body.push("L_PKD_J1:".into());
        body.push(".pragma \"nounroll\";".into());
        emit_readout_mask(&mut body, readout, "%p_in", "%r_j", "%r_lr");
        body.push("@!%p_in bra L_PKD_J1E;".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {c}, %r_j;"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push("add.u32 %r_saddr, %r_ds_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_dsv, [%r_saddr];".into());
        if core_matrix {
            emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sb_addr", "%r_j", "%r_lcb", dk * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, %r_j, {}, %r_lcb;", dk * 2));
            body.push("add.u32 %r_saddr, %r_sb_addr, %r_saddr;".into());
        }
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(&mut body, "%f_kv", req.dtype);
        body.push(format!("mad.lo.u32 %r_idx, %r_j, {dk}, %r_lc;"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_gj, [%r_gptr];".into());
        body.push(format!("sub.f32 %f_dg, {query}, %f_gj;"));
        body.push(format!("{ex2} %f_dg, %f_dg;"));
        body.push("mul.f32 %f_tmp, %f_dsv, %f_kv;".into());
        body.push("fma.rn.f32 %f_sum, %f_tmp, %f_dg, %f_sum;".into());
        body.push("add.u32 %r_j, %r_j, 1;".into());
        body.push("bra L_PKD_J1;".into());
        body.push("L_PKD_J1E:".into());

        // `dK_intra[lr, lc] = sum_{mask(r, lr)} dS_raw[r, lr] * Q[r, lc] * exp2(gq[r, lc] - g[lr, lc])`, its rows from
        // `lr` on to its document's end (`%r_dend`), each past the readout's mask skipped.
        body.push("mov.u32 %r_j, %r_lr;".into());
        body.push("L_PKD_J2:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_jdone, %r_j, {end};"));
        body.push("@%p_jdone bra L_PKD_J2E;".into());
        if !matches!(readout, ChunkReadout::After) {
            emit_readout_mask(&mut body, readout, "%p_in", "%r_lr", "%r_j");
            body.push("@!%p_in bra L_PKD_J2N;".into());
        }
        body.push(format!("mad.lo.u32 %r_idx, %r_j, {c}, %r_lr;"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push("add.u32 %r_saddr, %r_ds_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_dsv, [%r_saddr];".into());
        if core_matrix {
            emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sa_addr", "%r_j", "%r_lcb", dk * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, %r_j, {}, %r_lcb;", dk * 2));
            body.push("add.u32 %r_saddr, %r_sa_addr, %r_saddr;".into());
        }
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(&mut body, "%f_qv", req.dtype);
        let key = Some(("%r_lc", dk));
        emit_query_exponent(&mut body, readout, "%f_gj", "%r_g_addr", "%r_j", key, ("%r_idx", "%r_gptr"));
        body.push("sub.f32 %f_dg, %f_gj, %f_gi;".into());
        body.push(format!("{ex2} %f_dg, %f_dg;"));
        body.push("mul.f32 %f_tmp, %f_dsv, %f_qv;".into());
        body.push("fma.rn.f32 %f_sum2, %f_tmp, %f_dg, %f_sum2;".into());
        body.push("L_PKD_J2N:".into());
        body.push("add.u32 %r_j, %r_j, 1;".into());
        body.push("bra L_PKD_J2;".into());
        body.push("L_PKD_J2E:".into());

        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_dq_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
        body.push("add.f32 %f_old, %f_old, %f_sum;".into());
        body.push("st.shared.f32 [%r_saddr], %f_old;".into());
        body.push("add.u32 %r_saddr, %r_dk_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
        body.push("add.f32 %f_old, %f_old, %f_sum2;".into());
        body.push("st.shared.f32 [%r_saddr], %f_old;".into());
        body.push("add.u32 %r_i, %r_i, 128;".into());
        body.push("bra L_PKD_IQK;".into());
        body.push("L_PKD_IQKE:".into());
        body.push("bar.sync 0;".into());
    } else {
        if striped {
            body.push("@!%p_first_stripe bra L_DS_PACKED;".into());
        }
        // Pack causal decayed FP32 `smem_ds[64, 64]` into 16-bit in-place across two barrier-
        // separated passes: each of 128 threads packs 16 consecutive pairs into `%f_c0..15`,
        // synchronizes, then stores into `smem_ds` in core-matrix or row-major layout.
        let pack_op = match req.dtype {
            MmaDType::F16 => "cvt.rn.f16x2.f32",
            _ => "cvt.rn.bf16x2.f32",
        };
        // Each thread `tid` handles 16 consecutive 2-element pairs: `pair_idx = tid + k * 128`, `k = 0..16`.
        // Total pairs = `128 * 16 = 2048` = `4096` elements = full `64 × 64` `dS`!
        for k in 0..16u32 {
            body.push(format!("add.u32 %r_pidx, %r_tid, {};", k * 128));
            body.push("shl.b32 %r_e0, %r_pidx, 1;".into());
            body.push(format!("div.u32 %r_lr, %r_e0, {c};"));
            body.push(format!("rem.u32 %r_lc, %r_e0, {c};"));
            if matches!(req.decay, DecayKind::PerHead) {
                emit_query_exponent(&mut body, readout, "%f_gi", "%r_g_addr", "%r_lr", None, ("%r_soff", "%r_gptr"));
            }
            if documents {
                // A pair of two of a packed chunk's documents none (both of the pair's columns `lr`'s row's).
                emit_document_first_row(&mut body, "%r_dfirst", "%r_lr");
            }
            // Element 0 (`lr, lc`)
            body.push("shl.b32 %r_soff, %r_e0, 2;".into());
            body.push("add.u32 %r_saddr, %r_ds_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_v0, [%r_saddr];".into());
            emit_readout_mask(&mut body, readout, "%p_in", "%r_lc", "%r_lr");
            if documents {
                body.push("setp.ge.u32 %p_doc, %r_lc, %r_dfirst;".into());
                body.push("and.pred %p_in, %p_in, %p_doc;".into());
            }
            if matches!(req.decay, DecayKind::PerHead) {
                body.push("shl.b32 %r_soff, %r_lc, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gj, [%r_gptr];".into());
                body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
                body.push(format!("{ex2} %f_dg, %f_dg;"));
                body.push("mul.f32 %f_v0, %f_v0, %f_dg;".into());
            }
            body.push("selp.f32 %f_v0, %f_v0, 0f00000000, %p_in;".into());
            // Element 1 (`lr, lc + 1`)
            body.push("add.u32 %r_lc1, %r_lc, 1;".into());
            body.push("ld.shared.f32 %f_v1, [%r_saddr + 4];".into());
            emit_readout_mask(&mut body, readout, "%p_in", "%r_lc1", "%r_lr");
            if documents {
                body.push("setp.ge.u32 %p_doc, %r_lc1, %r_dfirst;".into());
                body.push("and.pred %p_in, %p_in, %p_doc;".into());
            }
            if matches!(req.decay, DecayKind::PerHead) {
                body.push("shl.b32 %r_soff, %r_lc1, 2;".into());
                body.push("add.u32 %r_gptr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gj, [%r_gptr];".into());
                body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
                body.push(format!("{ex2} %f_dg, %f_dg;"));
                body.push("mul.f32 %f_v1, %f_v1, %f_dg;".into());
            }
            body.push("selp.f32 %f_v1, %f_v1, 0f00000000, %p_in;".into());
            body.push(format!("{pack_op} %r_pk0, %f_v1, %f_v0;"));
            body.push(format!("mov.b32 %f_c{k}, %r_pk0;"));
        }
        body.push("bar.sync 0;".into());
        for k in 0..16u32 {
            body.push(format!("add.u32 %r_pidx, %r_tid, {};", k * 128));
            body.push("shl.b32 %r_e0, %r_pidx, 1;".into());
            body.push(format!("div.u32 %r_lr, %r_e0, {c};"));
            body.push(format!("rem.u32 %r_lc, %r_e0, {c};"));
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            if core_matrix {
                emit_core_matrix_addr(&mut body, "%r_saddr", "%r_ds_addr", "%r_lr", "%r_lcb", c * 2);
            } else {
                body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_lcb;", c * 2));
                body.push("add.u32 %r_saddr, %r_ds_addr, %r_saddr;".into());
            }
            body.push(format!("mov.b32 %r_pk0, %f_c{k};"));
            body.push("st.shared.b32 [%r_saddr], %r_pk0;".into());
        }
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());

        if striped {
            body.push("L_DS_PACKED:".into());
        }
        // Tensor-core `dQ[64, dk] += dS[64, 64] @ K_c[64, dk]` (`b_mn = true`!)
        // and `dK[64, dk] += dS^T[64, 64] @ Q_c[64, dk]` (`a_mn = true, b_mn = true`!).
        let mut d_o = 0u32;
        let mut d_i = 0u32;
        while d_o < dk {
            let nt = (dk - d_o).min(64);
            let kq_sl = slice_byte_offset(d_o, dk * 2, true, core_matrix);
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, req.dtype, nt, c, "%r_ds_addr", 0, c * 2, false, "%r_sb_addr",
                kq_sl, dk * 2, true, false, false, &format!("DQ_ITR_{d_i}"),
            );
            emit_drain_tc_to_smem_f32(
                &mut body, family, nt, "%r_dq_addr", 0, d_o, dk, SmemAccumMode::Add,
                &format!("DQ_ITR_{d_i}"),
            );
            body.push("bar.sync 0;".into());
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, req.dtype, nt, c, "%r_ds_addr", 0, c * 2, true, "%r_sa_addr",
                kq_sl, dk * 2, true, false, false, &format!("DK_ITR_{d_i}"),
            );
            emit_drain_tc_to_smem_f32(
                &mut body, family, nt, "%r_dk_addr", 0, d_o, dk, SmemAccumMode::Add,
                &format!("DK_ITR_{d_i}"),
            );
            body.push("bar.sync 0;".into());
            d_o += nt;
            d_i += 1;
        }
    }

    // Publish the stripe's register-held state contributions in the spent exponent tile.
    if !matches!(req.decay, DecayKind::None) {
        let dgs_slots = if dk > 128 { 2u32 } else { 1u32 };
        for slot in 0..dgs_slots {
            let d_off = slot * 128;
            body.push(format!("add.u32 %r_d, %r_tid, {d_off};"));
            body.push(format!("setp.ge.u32 %p_done, %r_d, {dk};"));
            body.push(format!("@%p_done bra L_DGS_FL_{slot};"));
            body.push("shl.b32 %r_soff, %r_d, 2;".into());
            body.push("add.u32 %r_saddr, %r_dgs_addr, %r_soff;".into());
            body.push(format!("st.shared.f32 [%r_saddr], %f_dgs{slot};"));
            body.push(format!("L_DGS_FL_{slot}:"));
        }
        body.push("bar.sync 0;".into());
    }

    // 4. Store exact `p_dq`, `p_dk`, optional `p_dw`, and optional exact chain-rule `p_dg`!
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_ST_GRADS:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {};", c * dk));
    body.push("@%p_done bra L_ST_GRADSE;".into());
    // A tail's rows past its tokens are none of the sequence's.
    body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
    body.push("setp.ge.u32 %p_oob, %r_lr, %r_valid;".into());
    body.push("@%p_oob bra L_ST_GRADS_NEXT;".into());
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    // A gradient's row a token's, every value head's row apart, its place in 64 bits (`token_stride`).
    body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
    body.push("cvt.u64.u32 %rd_off, %r_lr;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", token_stride(hv, width) * 2));
    body.push("mul.wide.u32 %rd_tmp, %r_lc, 2;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());

    body.push("add.u32 %r_saddr, %r_dq_addr, %r_soff;".into());
    body.push("ld.shared.f32 %f_v0, [%r_saddr];".into());
    body.push("add.u64 %rd_ptr, %rd_dq_c, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_v0", spec.io_dtype);

    body.push("add.u32 %r_saddr, %r_dk_addr, %r_soff;".into());
    body.push("ld.shared.f32 %f_v1, [%r_saddr];".into());
    body.push("add.u64 %rd_ptr, %rd_dk_c, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_v1", spec.io_dtype);

    if req.delta_rule {
        body.push("add.u32 %r_saddr, %r_dw_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("add.u64 %rd_ptr, %rd_dw_c, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_tmp", spec.io_dtype);
    }

    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push(format!("div.u32 %r_lr, %r_i, {dk};"));
        body.push(format!("rem.u32 %r_lc, %r_i, {dk};"));
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        // The query term's row: the token's own, or before the update the next token's (whose exponent is this
        // token's), none past the chunk's last.
        let query_row = if before { emit_next_query_row(&mut body) } else { "%r_lr" };
        if core_matrix {
            emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sa_addr", query_row, "%r_lcb", dk * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, {query_row}, {}, %r_lcb;", dk * 2));
            body.push("add.u32 %r_saddr, %r_sa_addr, %r_saddr;".into());
        }
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(&mut body, "%f_qv", req.dtype);
        if before {
            // The next token's `dQ`, its query's zero past the chunk's last.
            body.push(format!("mad.lo.u32 %r_idx, %r_qrow, {dk}, %r_lc;"));
            body.push("shl.b32 %r_idx, %r_idx, 2;".into());
            body.push("add.u32 %r_saddr, %r_dq_addr, %r_idx;".into());
            body.push("ld.shared.f32 %f_v0, [%r_saddr];".into());
            body.push("@!%p_qn mov.f32 %f_qv, 0f00000000;".into());
        }
        if core_matrix {
            emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sb_addr", "%r_lr", "%r_lcb", dk * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_lcb;", dk * 2));
            body.push("add.u32 %r_saddr, %r_sb_addr, %r_saddr;".into());
        }
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(&mut body, "%f_kv", req.dtype);
        body.push("mul.f32 %f_tmp, %f_qv, %f_v0;".into());
        body.push("neg.f32 %f_kv, %f_kv;".into());
        body.push("fma.rn.f32 %f_tmp, %f_kv, %f_v1, %f_tmp;".into());
        body.push("setp.eq.u32 %p_end, %r_lr, %r_last;".into());
        body.push("@!%p_end bra L_PKD_DG_ST;".into());
        body.push("shl.b32 %r_soff2, %r_lc, 2;".into());
        body.push("add.u32 %r_saddr, %r_dgs_addr, %r_soff2;".into());
        body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
        body.push("add.f32 %f_tmp, %f_tmp, %f_old;".into());
        body.push("L_PKD_DG_ST:".into());
        body.push("mul.f32 %f_tmp, %f_tmp, 0f3f317218;".into()); // * ln(2)
        // The gradient's fp32 element at the 16-bit one's place doubled.
        body.push("shl.b64 %rd_off4, %rd_off, 1;".into());
        body.push("add.u64 %rd_ptr, %rd_dg_c, %rd_off4;".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
    }
    body.push("L_ST_GRADS_NEXT:".into());
    body.push("add.u32 %r_i, %r_i, 128;".into());
    body.push("bra L_ST_GRADS;".into());
    body.push("L_ST_GRADSE:".into());

    // For `PerHead`, sum `ln(2) * (Q[r, d]*dQ[r, d] - K[r, d]*dK[r, d] + (r==C-1 ? dG_end[d] : 0))`
    // across `d = 0..dk` for each row `r = 0..c - 1` (1 thread per row, 64 active threads!).
    if matches!(req.decay, DecayKind::PerHead) {
        body.push("setp.lt.u32 %p_in, %r_tid, %r_valid;".into());
        body.push("@!%p_in bra L_PHD_DGE;".into());
        body.push("mov.u32 %r_lr, %r_tid;".into());
        // The query term's row (before the update the next token's, none past the chunk's last).
        let query_row = if before { emit_next_query_row(&mut body) } else { "%r_lr" };
        if striped {
            body.push("mov.f32 %f_sum, %f_head_sum;".into());
        } else {
            body.push("mov.f32 %f_sum, 0f00000000;".into());
        }
        body.push("mov.u32 %r_d, 0;".into());
        body.push("L_PHD_D:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dk};"));
        body.push("@%p_ddone bra L_PHD_DE;".into());
        body.push("shl.b32 %r_dcb, %r_d, 1;".into());
        if core_matrix {
            emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sa_addr", query_row, "%r_dcb", dk * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, {query_row}, {}, %r_dcb;", dk * 2));
            body.push("add.u32 %r_saddr, %r_sa_addr, %r_saddr;".into());
        }
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(&mut body, "%f_qv", req.dtype);
        if before {
            body.push("@!%p_qn mov.f32 %f_qv, 0f00000000;".into());
        }
        if core_matrix {
            emit_core_matrix_addr(&mut body, "%r_saddr", "%r_sb_addr", "%r_lr", "%r_dcb", dk * 2);
        } else {
            body.push(format!("mad.lo.u32 %r_saddr, %r_lr, {}, %r_dcb;", dk * 2));
            body.push("add.u32 %r_saddr, %r_sb_addr, %r_saddr;".into());
        }
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(&mut body, "%f_kv", req.dtype);
        body.push(format!("mad.lo.u32 %r_idx, {query_row}, {dk}, %r_d;"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push("add.u32 %r_saddr, %r_dq_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_v0, [%r_saddr];".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_d;"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push("add.u32 %r_saddr, %r_dk_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_v1, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_sum, %f_qv, %f_v0, %f_sum;".into());
        body.push("neg.f32 %f_kv, %f_kv;".into());
        body.push("fma.rn.f32 %f_sum, %f_kv, %f_v1, %f_sum;".into());
        body.push("setp.eq.u32 %p_end, %r_lr, %r_last;".into());
        body.push("@!%p_end bra L_PHD_DN;".into());
        body.push("shl.b32 %r_soff2, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_dgs_addr, %r_soff2;".into());
        body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
        body.push("add.f32 %f_sum, %f_sum, %f_old;".into());
        body.push("L_PHD_DN:".into());
        body.push("add.u32 %r_d, %r_d, 1;".into());
        body.push("bra L_PHD_D;".into());
        body.push("L_PHD_DE:".into());
        if striped {
            body.push("mov.f32 %f_head_sum, %f_sum;".into());
            body.push(format!("setp.lt.u32 %p_done, %r_stripe, {};", width - dk));
            body.push("@%p_done bra L_PHD_DGE;".into());
        }
        body.push("mul.f32 %f_sum, %f_sum, 0f3f317218;".into()); // * ln(2)
        body.push(format!("mul.lo.u32 %r_idx, %r_lr, {hv};"));
        body.push("mul.wide.u32 %rd_off4, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dg_c, %rd_off4;".into());
        body.push("st.global.f32 [%rd_ptr], %f_sum;".into());
        body.push("L_PHD_DGE:".into());
    }

    if striped {
        body.push("bar.sync 0;".into());
        for ptr in ["%rd_q_c", "%rd_k_c", "%rd_dq_c", "%rd_dk_c"].into_iter()
            .chain(req.delta_rule.then_some("%rd_dw_c"))
        {
            body.push(format!("add.u64 {ptr}, {ptr}, {};", dk * 2));
        }
        for ptr in ["%rd_hc_c", "%rd_dhc_c"] {
            body.push(format!("add.u64 {ptr}, {ptr}, {};", dk * dv * 4));
        }
        if matches!(req.decay, DecayKind::PerKeyDim) {
            for ptr in ["%rd_g", "%rd_dg"] {
                body.push(format!("add.u64 {ptr}, {ptr}, {};", dk * 4));
            }
        }
        body.push(format!("add.u32 %r_stripe, %r_stripe, {dk};"));
        body.push(format!("setp.lt.u32 %p_done, %r_stripe, {width};"));
        body.push("@%p_done bra L_KEY_STRIPE;".into());
    }

    if is_bw {
        body.push("bar.sync 0;".into());
        body.push("@!%p_w0 bra L_EXIT;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push(format!(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem, {};",
            plan.tmem_columns
        ));
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let f_acc_names: Vec<String> = (0..32).map(|i| format!("%f_c{i}")).collect();
    let mut f32_names = vec![
        "%f_tmp".into(),
        "%f_old".into(),
        "%f_sum".into(),
        "%f_sum2".into(),
        "%f_qv".into(),
        "%f_kv".into(),
        "%f_hv".into(),
        "%f_dhv".into(),
        "%f_dsv".into(),
        "%f_v0".into(),
        "%f_v1".into(),
        "%f_gi".into(),
        "%f_gj".into(),
        "%f_gend".into(),
        "%f_dg".into(),
        "%f_head_sum".into(),
        "%f_dgs0".into(),
        "%f_dgs1".into(),
        "%f_gq".into(),
    ];
    f32_names.extend(f_acc_names);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_vdone", "%p_rdone",
                "%p_jdone", "%p_ddone", "%p_end", "%p_lrow_ok", "%p_acc", "%p_wait", "%p_cp_row", "%p_first_stripe",
            ],
        ),
        PtxRegDecl::named(PtxType::Pred, &SPAN_PRED),
        PtxRegDecl::named(PtxType::Pred, &READOUT_PRED),
        PtxRegDecl::named(PtxType::U32, &SPAN_U32),
        PtxRegDecl::named(PtxType::U32, &READOUT_U32),
        PtxRegDecl::named(PtxType::U64, &SPAN_U64),
        PtxRegDecl::named(PtxType::F32, &SPAN_F32),
        PtxRegDecl::named(PtxType::Pred, &STAGE_PRED),
        PtxRegDecl::named(PtxType::U32, &STAGE_U32),
        PtxRegDecl::named(PtxType::F32, &STAGE_F32),
        PtxRegDecl::named(PtxType::B32, &STAGE_B32),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_idesc", "%r_tmem", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1",
                "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_b", "%r_h", "%r_hk",
                "%r_cidx", "%r_valid", "%r_last", "%r_voff", "%r_vi", "%r_stripe", "%r_smem_base", "%r_g_addr",
                "%r_ds_addr", "%r_dq_addr", "%r_dk_addr", "%r_dw_addr", "%r_sa_addr", "%r_sb_addr",
                "%r_dgs_addr", "%r_bar_mma", "%r_taddr", "%r_tmem_row", "%r_tcol",
                "%r_lrow", "%r_turn", "%r_tmp", "%r_grp", "%r_clane", "%r_c2", "%r_row0",
                "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow",
                "%r_lm_atcol", "%r_i", "%r_j", "%r_d", "%r_lr", "%r_lc", "%r_lc1", "%r_lcb",
                "%r_dcb", "%r_dr", "%r_dc", "%r_pidx", "%r_e0", "%r_idx", "%r_soff", "%r_soff2",
                "%r_saddr", "%r_gptr", "%r_cvt", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl",
                "%r_cm_o", "%r_da", "%r_db", "%r_ar", "%r_ac", "%r_br", "%r_ld",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_vn", "%rd_do", "%rd_hc", "%rd_dhc", "%rd_dvn", "%rd_dw",
                "%rd_g", "%rd_dg", "%rd_dq", "%rd_dk", "%rd_smem", "%rd_bht", "%rd_tmp",
                "%rd_qk_off", "%rd_q_c", "%rd_k_c", "%rd_dq_c", "%rd_dk_c", "%rd_dw_c",
                "%rd_v_off", "%rd_vn_c", "%rd_do_c", "%rd_dvn_c", "%rd_bhc", "%rd_h_off",
                "%rd_hc_c", "%rd_dhc_c", "%rd_g_c", "%rd_dg_c", "%rd_voff_16", "%rd_voff_f32",
                "%rd_do_v", "%rd_vn_v", "%rd_hc_v", "%rd_dhc_v", "%rd_dvn_v", "%rd_off",
                "%rd_off4", "%rd_ptr",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];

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
