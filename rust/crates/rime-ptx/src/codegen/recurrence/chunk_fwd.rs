//! Stage 4 chunked recurrence forward emitters, one kernel a stage for every NVIDIA family (`tcgen05`+TMEM,
//! `wgmma`, `ldmatrix`+`mma.sync`), their contractions the backward's (`chunk_bwd::emit_rec_bwd_tc_mma_ss`):
//!
//! - **`emit_recurrence_chunk_fwd_wu_ptx[_with_facts]`:** a chunk's WY form of the delta rule, the template's
//!   weighted launch (fla's `chunk_scaled_dot_kkt`, `solve_tril` and `recompute_w_u` in one): its keys' Gram
//!   `A = tril(beta_i K_i K_j^T 2^(g_i - g_j), -1)`, the inverse `T = (I + A)^-1` by forward substitution, and
//!   `W = T (beta K 2^g)`, `U = T (beta V)`, each chunk a CTA, the last a masked tail.
//!
//! A packed row's chunk holds its documents whole or in part (`heads::TABLE_WORDS`): each stage's products keep to
//! a document's rows, the Gram's and scores' pairs one document's, the entering state reaching its first
//! document's rows alone (`W`'s rows past it zero) and the leaving state its last's.
//! - **`emit_recurrence_chunk_fwd_h_ptx[_with_facts]`:** the delta rule's state over the chunks in order, the
//!   template's states launch (fla's `chunk_gated_delta_rule_fwd_h`), the backward's `ChunkBwdDqDh` run forward: each
//!   chunk's entering state `H_c` kept, `V_new = U - W H_c`, then `H_{c+1} = 2^g_last H_c + (K 2^(g_last - g))^T
//!   V_new`, a CTA a head's block of values, the next chunk's operands copied while one is worked on.
//! - **`emit_recurrence_chunk_fwd_o_ptx[_with_facts]`:** a chunk's output, the template's output launch (fla's
//!   `chunk_fwd_o`): `O = (Q 2^g) H_c + (Q K^T 2^(g_i - g_j), causal) V_new`, both products accumulating together, a
//!   CTA a chunk of a head's block of values.

use crate::codegen::abi::{
    FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::gemm::epilogue::emit_tmem_barrier;
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxParam, PtxRegDecl, PtxType, SwizzleMode, align_up,
    checked_align_up, emit_tcgen05_local_row_map,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::prefetch::{Copies, StepRing, emit_shared_ring, insert_tmem_free, with_ring_registers};
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::chunk_bwd::{
    ChunkRecurrenceBwdSpec, ChunkSlots, READOUT_PRED, READOUT_U32, SLICE, STAGE_B32, STAGE_F32, STAGE_PRED,
    STAGE_U32, SmemAccumMode, Staged, Tail, decay_tag, emit_copy_rows, emit_core_matrix_addr,
    emit_drain_tc_to_smem_f32, emit_load_global_ptr, emit_non_bw_lane_setup, emit_pack_f32_to_16, emit_pack_quad,
    emit_query_exponent, emit_readout_mask, emit_rec_bwd_tc_mma_ss, emit_stage_tile, emit_unpack_16_to_f32,
    slice_byte_offset,
};
use crate::codegen::recurrence::heads::{
    CHUNK, Column, SPAN_F32, SPAN_PRED, SPAN_U32, SPAN_U64, chunk_grid, chunk_states, decay_operand,
    documents_within, emit_batch_rows, emit_block_element, emit_chunk_count, emit_chunk_span, emit_chunk_starts,
    emit_document_end_row, emit_document_first_row, emit_each_element, emit_each_quad, emit_first_document,
    emit_fork_entry, emit_heads, emit_key_range, fork_words,
    emit_entry_block,
    emit_entry_element, emit_last_document, emit_launch_chunk, emit_load_chunk, emit_one_document_throughout,
    emit_row_address, emit_slot_block, emit_slot_element, head_keys, head_state,
    leading_operand, pointer, push_chunk_table,
    push_reads, scalar, slot_states, table_tag, token_operand, token_stride, token_vector, value_head_rows,
};
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, RecurrenceKernelKind, RecurrenceLaunchPlan, RecurrencePlanError,
    RecurrencePlanRequest, round_tmem_cols,
};
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, finalize_planned_recurrence_kernel, inverse, legalize_recurrence_request,
};
use crate::codegen::rows::primitives::io_to_buffer_dtype;
use crate::codegen::tma::BufferDType;


/// The threads of a CTA: four warps, two rows of 16 tokens each in `mma.sync`'s tiles.
const THREADS: u32 = 128;

/// The fp32 registers a state's four values move through (`emit_each_quad`): the staging's first load's
/// (`chunk_bwd::STAGE_F32`), which no state loop holds while a tile is staged.
const QUAD: [&str; 4] = [STAGE_F32[0], STAGE_F32[1], STAGE_F32[2], STAGE_F32[3]];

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

/// The layout of a chunk's WY launch of `decay` over keys of `key_dim` and values of `value_dim`, with `reads` of
/// its own or not.
pub fn derive_chunk_fwd_wu_layout(
    decay: DecayKind,
    key_dim: u32,
    value_dim: u32,
    reads: bool,
) -> Result<ChunkFwdWuLayout, RecurrencePlanError> {
    let budget = RecurrencePlanError::SmemBudgetExceeded;
    let dk_pad = checked_align_up(key_dim, 64).ok_or(budget)?;
    let piece = |bytes: u64| -> Result<u32, RecurrencePlanError> {
        u32::try_from(bytes).ok().and_then(|b| checked_align_up(b, 1024)).ok_or(budget)
    };
    let (c, dk, dv) = (u64::from(CHUNK), u64::from(key_dim), u64::from(value_dim));
    let g_bytes = match decay {
        DecayKind::None => 0,
        DecayKind::PerHead => piece(c * 4)?,
        DecayKind::PerKeyDim => piece(c * dk * 4)?,
    };
    let g_off = 1024;
    let beta_off = g_off + g_bytes;
    let k_off = beta_off.checked_add(piece(c * 4)?).ok_or(budget)?;
    let v_off = k_off.checked_add(piece(c * u64::from(dk_pad) * 2)?).ok_or(budget)?;
    let a_off = v_off.checked_add(piece(c * dv * 2)?).ok_or(budget)?;
    let t_off = a_off.checked_add(piece(c * c * 4)?).ok_or(budget)?;
    let r_off = t_off.checked_add(piece(c * c * 2)?).ok_or(budget)?;
    let total_bytes = r_off.checked_add(if reads { piece(c * u64::from(dk_pad) * 2)? } else { 0 }).ok_or(budget)?;
    Ok(ChunkFwdWuLayout { g_off, beta_off, k_off, v_off, a_off, t_off, r_off, total_bytes })
}

/// Plans a chunk's WY launch of `spec` (`ChunkStage::Wu`) against `facts`: a CTA a chunk of a head, its values whole.
fn plan_chunk_fwd_wu_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdWuLayout), RecurrencePlanError> {
    check_chunk_request(spec, facts, ChunkStage::Wu)?;
    let req = spec.req;
    let layout = derive_chunk_fwd_wu_layout(req.decay, req.key_dim, req.value_dim, spec.reads)?;
    if layout.total_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let (c, dk, dv, hv) = (CHUNK, req.key_dim, req.value_dim, req.num_heads);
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
    let launch = ChunkLaunch {
        shape: String::new(),
        params,
        arg_specs,
        ret_specs: vec![token_operand(io, hv, dk), token_operand(io, hv, dv), token_operand(io, hv, c)],
        grid_rules: [chunk_grid(spec), value_head_rows(hv), GridDimRule::Fixed(1)],
        value_block: dv,
        stages: 1,
        smem_bytes: layout.total_bytes,
        tile_n: SLICE_COLUMNS,
    };
    Ok((planned_chunk_launch(spec, facts, ChunkStage::Wu, launch)?, layout))
}

/// Plans a chunk's WY launch under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_fwd_wu_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_fwd_wu_internal(spec, facts).map(|(planned, _)| planned)
}

/// Emits a chunk's WY launch for `spec`'s target.
pub fn emit_recurrence_chunk_fwd_wu_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_fwd_wu_ptx_with_facts(spec, facts)
}

/// The shared-memory address of element `(row, col_bytes)` of a `[rows, row_bytes]` 16-bit tile at `base`: the
/// tensor cores' core matrices on Blackwell DC and Hopper, rows elsewhere.
fn emit_tile_addr(body: &mut Vec<String>, core_matrix: bool, base: &str, row: &str, col_bytes: &str, row_bytes: u32) {
    if core_matrix {
        emit_core_matrix_addr(body, "%r_saddr", base, row, col_bytes, row_bytes);
    } else {
        body.push(format!("mad.lo.u32 %r_saddr, {row}, {row_bytes}, {col_bytes};"));
        body.push(format!("add.u32 %r_saddr, {base}, %r_saddr;"));
    }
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

/// `spec` checked against `stage` and `facts`, once for every chunk stage: the delta rule's kind `stage` plans; a
/// state in or out only the states' launch holds; reads of the correction's own only the WY launch and its backward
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
    if facts.target_sm != spec.target_sm
        || req.kind != stage.kind()
        || (!req.delta_rule && matches!(stage, ChunkStage::Wu | ChunkStage::WuBwd))
        || (stage != ChunkStage::H && (req.has_state_in || req.has_state_out))
        || !spec.reads_taken()
        || !spec.gated_taken()
        || !spec.readout_taken()
        || !spec.own_taken()
        || !spec.slots_taken()
        || req.accurate
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) || spec.io_dtype.to_mma_dtype() != req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !matches!(req.requested_chunk_size, 0 | CHUNK) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let width = |dim: u32| (16..=256).contains(&dim) && dim.is_multiple_of(16);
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
fn value_blocks(req: RecurrencePlanRequest) -> impl Iterator<Item = u32> {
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
    grid_rules: [GridDimRule; 3],
    value_block: u32,
    stages: u32,
    smem_bytes: u32,
    tile_n: u32,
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
    let ChunkLaunch { shape, mut params, arg_specs, ret_specs, grid_rules, value_block, stages, smem_bytes, tile_n } =
        launch;
    let family = facts.family;
    let tmem_columns = if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { round_tmem_cols(tile_n)? } else { 0 };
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
    let kernel_name = format!(
        "rime_rec_{}_{}_{}{}_c{CHUNK}_h{}k{}_dk{}_dv{}{shape}{table}{readout}{}{}{}_{arch}",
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
        if req.has_state_in { "_h0" } else { "" },
        if req.has_state_out { "_hf" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
    );
    params.extend(["p_batch", "p_seq"].map(scalar));
    let (args, rets) = (arg_specs.len() as u8, ret_specs.len() as u8);
    let mut param_roles: Vec<FormalParamRole> = (0..args).map(FormalParamRole::DeviceArg).collect();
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
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let isa_plan = legalize_recurrence_request(
        IsaRequest {
            target_sm: spec.target_sm,
            mma_dtype: req.dtype,
            tile_m: 64,
            tile_n,
            tile_k: 16,
            stages,
            smem_bytes,
            tmem_columns,
            threads_per_block: THREADS,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_tma: false,
            uses_mma: true,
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
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    })
}

/// A launch's lanes set up: on Blackwell DC its planned tensor memory slice allocated (`%r_tmem`), the products'
/// barrier initialized and each lane's row of the slice (`%r_lrow`); elsewhere `mma.sync`'s (`emit_non_bw_lane_setup`).
fn emit_lane_setup(body: &mut Vec<String>, columns: u32) {
    if columns == 0 {
        emit_non_bw_lane_setup(body);
        return;
    }
    body.extend([
        "add.u32 %r_bar_mma, %r_smem_base, 0;".into(),
        "add.u32 %r_taddr, %r_smem_base, 64;".into(),
        "@!%p_w0 bra L_BW_ALLOC_DONE;".into(),
        format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {columns};"),
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into(),
        "L_BW_ALLOC_DONE:".into(),
        "@!%p_t0 bra L_BW_MB_DONE;".into(),
        "mbarrier.init.shared::cta.b64 [%r_bar_mma], 1;".into(),
        "L_BW_MB_DONE:".into(),
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "ld.shared.u32 %r_tmem, [%r_taddr];".into(),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into(),
    ]);
    emit_tcgen05_local_row_map(body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp");
    body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
    body.push("mov.u32 %r_turn, 0;".into());
}

/// Release the same tensor-memory columns the plan allocated.
fn emit_tmem_release(body: &mut Vec<String>, columns: u32) {
    if columns != 0 {
        let end = body.len();
        insert_tmem_free(body, end, ("%r_tmem", columns), 1, "%p_w0");
    }
}

/// A launch's exit, its dependents launched where it `uses_pdl`.
fn emit_exit(body: &mut Vec<String>, uses_pdl: bool) {
    body.push("L_EXIT:".into());
    if uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
}

/// A key dimension's cumulative exponents of the chunk's `c` tokens (`F32 [C, Dk]` from the rows at `%rd_row`, `stride`
/// apart) into shared memory at `%r_g_addr`, a tail's past its last token (`%r_last`) its last one's, so no decay runs
/// past it.
fn emit_key_exponents(body: &mut Vec<String>, c: u32, dk: u32, stride: u64, tag: &str) {
    emit_each_quad(body, c, dk, THREADS, tag, |body| {
        body.push("min.u32 %r_d, %r_lr, %r_last;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_d;".into());
        body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {stride};"));
        body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        let quad = QUAD.join(", ");
        body.push(format!("ld.global.v4.f32 {{{quad}}}, [%rd_ptr];"));
        body.push("shl.b32 %r_soff, %r_i, 4;".into());
        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
        body.push(format!("st.shared.v4.f32 [%r_saddr], {{{quad}}};"));
    });
}

enum Gram {
    Forward,
    Adjoint { beta: u32 },
}

/// A chunk's Gram matrix under a key dimension's decay, `F32 [C, C]` at `dst`: `G[i, j] = sum_d R[i, d] K[j, d]
/// 2^(g[i, d] - g[j, d])` below the diagonal (`j < i`, the exponent's difference at most zero) and zero on and above
/// it, scaled by the row's `beta_i` in the forward. The adjoint consumes dM as it forms G, keeping
/// only the pair's beta contribution and dS for the keys. Each pair's own
/// exponent sits inside the keys' sum, which no tensor core forms. `R` is the tile at `rows` (the reads, else the
/// keys), `K` the keys' at `%r_k_addr`, the exponents `F32 [C, Dk]` at `%r_g_addr`; `tag` its labels'. A pair of
/// two of a packed chunk's documents is zero (`spec`'s, `emit_document_first_row`).
#[allow(clippy::too_many_arguments)]
fn emit_key_gram(
    body: &mut Vec<String>,
    spec: ChunkRecurrenceBwdSpec,
    c: u32,
    dk: u32,
    dk_pad: u32,
    core_matrix: bool,
    dtype: MmaDType,
    rows: &str,
    gram: Gram,
) {
    let (tag, dst) = match gram {
        Gram::Forward => ("AK", "%r_a_addr"),
        Gram::Adjoint { .. } => ("GM", "%r_f1_addr"),
    };
    emit_each_element(body, c, c, THREADS, tag, |body| {
        body.push("mov.f32 %f_sum, 0f00000000;".into());
        if matches!(gram, Gram::Adjoint { .. }) {
            body.push("mov.f32 %f_s, 0f00000000;".into());
        }
        body.push("setp.ge.u32 %p_oob_s, %r_lc, %r_lr;".into());
        if documents_within(spec) {
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            body.push("setp.lt.u32 %p_doc, %r_lc, %r_dfirst;".into());
            body.push("or.pred %p_oob_s, %p_oob_s, %p_doc;".into());
        }
        body.push(format!("@%p_oob_s bra L_{tag}_ST;"));
        body.push("mov.u32 %r_d, 0;".into());
        body.push(format!("L_{tag}_D:"));
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dk};"));
        body.push(format!("@%p_ddone bra L_{tag}_B;"));
        body.push("shl.b32 %r_dcb, %r_d, 1;".into());
        for (tile, row, value) in [(rows, "%r_lr", "%f_qv"), ("%r_k_addr", "%r_lc", "%f_kv")] {
            emit_tile_addr(body, core_matrix, tile, row, "%r_dcb", dk_pad * 2);
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, value, dtype);
        }
        for (row, exponent) in [("%r_lr", "%f_gi"), ("%r_lc", "%f_gj")] {
            body.push(format!("mad.lo.u32 %r_idx, {row}, {dk}, %r_d;"));
            body.push("shl.b32 %r_soff, %r_idx, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push(format!("ld.shared.f32 {exponent}, [%r_saddr];"));
        }
        body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
        body.push("ex2.approx.ftz.f32 %f_dg, %f_dg;".into());
        body.push("mul.f32 %f_tmp, %f_qv, %f_kv;".into());
        body.push("fma.rn.f32 %f_sum, %f_tmp, %f_dg, %f_sum;".into());
        body.push("add.u32 %r_d, %r_d, 1;".into());
        body.push(format!("bra L_{tag}_D;"));
        body.push(format!("L_{tag}_B:"));
        body.push("shl.b32 %r_soff, %r_lr, 2;".into());
        match gram {
            Gram::Forward => {
                body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("mul.f32 %f_sum, %f_sum, %f_tmp;".into());
            }
            Gram::Adjoint { beta } => {
                body.push("add.u32 %r_saddr, %r_vec_addr, %r_soff;".into());
                body.push(format!("ld.shared.f32 %f_old, [%r_saddr + {beta}];"));
                body.push("shl.b32 %r_soff, %r_i, 2;".into());
                body.push("add.u32 %r_saddr, %r_f1_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("neg.f32 %f_tmp, %f_tmp;".into());
                body.push("mul.f32 %f_s, %f_tmp, %f_old;".into());
                body.push("mul.f32 %f_sum, %f_tmp, %f_sum;".into());
            }
        }
        body.push(format!("L_{tag}_ST:"));
        if matches!(gram, Gram::Adjoint { .. }) {
            emit_pack_f32_to_16(body, "%f_s", dtype);
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, "%r_s16_addr", "%r_lr", "%r_lcb", c * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        }
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push(format!("add.u32 %r_saddr, {dst}, %r_soff;"));
        body.push("st.shared.f32 [%r_saddr], %f_sum;".into());
    });
}

/// Bring the current chunk's rows into a 16-bit tile. The ABI lays each head on a
/// whole number of 16-byte loads. Only the address of the chunk's first token is global.
fn stage_tokens(
    body: &mut Vec<String>, core_matrix: bool, src: &str, dst: &str, cols: (u32, u32), stride: u32, tag: &str,
) {
    body.push(format!("mul.lo.u64 %rd_src, %rd_row, {};", u64::from(stride) * 2));
    body.push(format!("add.u64 %rd_src, %rd_src, {src};"));
    emit_stage_tile(
        body, Staged::Narrow, "%rd_src", dst, (CHUNK, "%r_valid"), cols, stride, core_matrix, THREADS, tag,
    );
}

/// The state launch's `[dk, bv]` fp32 state in shared memory (at `%r_hf_addr`, rows of `bv` values) stored to
/// global memory four values a thread at a time (`emit_each_quad`), each quad at the `%rd_ptr` its row `%r_lr` and
/// first value `%r_lc` give (`address`): a held slot's or the call's final state.
fn emit_state_rows(body: &mut Vec<String>, (dk, bv): (u32, u32), tag: &str, address: impl FnOnce(&mut Vec<String>)) {
    emit_each_quad(body, dk, bv, THREADS, tag, |body| {
        let quad = QUAD.join(", ");
        body.push("shl.b32 %r_soff, %r_i, 4;".into());
        body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
        body.push(format!("ld.shared.v4.f32 {{{quad}}}, [%r_saddr];"));
        address(body);
        body.push(format!("st.global.v4.f32 [%rd_ptr], {{{quad}}};"));
    });
}

/// A chunk launch's registers: its predicates, `u32`s, `u64`s and `f32` scalars, beside every launch's 16-bit
/// halves, packed `b32` operands, descriptors and the products' 32 fp32 accumulators (`%f_c`).
fn chunk_registers(preds: &[&str], u32s: &[&str], u64s: &[&str], f32s: &[&str]) -> Vec<PtxRegDecl> {
    let mut f32_names: Vec<String> = f32s.iter().map(|name| (*name).to_string()).collect();
    f32_names.extend((0..32).map(|i| format!("%f_c{i}")));
    vec![
        PtxRegDecl::named(PtxType::Pred, preds),
        PtxRegDecl::named(PtxType::Pred, &STAGE_PRED),
        PtxRegDecl::named(PtxType::U32, &STAGE_U32),
        PtxRegDecl::named(PtxType::F32, &STAGE_F32),
        PtxRegDecl::named(PtxType::B32, &STAGE_B32),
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
                "%r_idesc", "%r_tmem", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_pk0", "%r_pk1",
                "%r_pk2", "%r_pk3",
            ],
        ),
        PtxRegDecl::named(PtxType::U32, u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(PtxType::U64, u64s),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ]
}

/// Stores a finished `64 x n` product (tensor memory's or `%f_c`'s) in the tokens' dtype to the rows of `width`
/// columns, `stride` apart, at `%rd_dst` from column `col_off`: rows past the chunk's tokens (`%r_valid`) and columns
/// past `width` none.
#[allow(clippy::too_many_arguments)]
fn emit_store_product(
    body: &mut Vec<String>,
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    n: u32,
    col_off: u32,
    width: u32,
    stride: u64,
    tag: &str,
    wide: bool,
) {
    let pack = if matches!(dtype, MmaDType::F16) { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let bytes = if wide { 4 } else { 2 };
    if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        let groups = n / 8;
        for c8 in 0..groups {
            let col0 = c8 * 8;
            body.push(format!("add.u32 %r_tcol, %r_tmem_row, {col0};"));
            body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_c0,%f_c1,%f_c2,%f_c3,%f_c4,%f_c5,%f_c6,%f_c7}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            if c8 + 1 == groups {
                // The next product may overwrite these columns while their last values are stored.
                emit_tmem_barrier(body, 1);
            }
            if col_off + col0 >= width {
                continue;
            }
            body.push(format!("@!%p_lrow_ok bra L_SP_{tag}_{c8};"));
            if !wide {
                for pair in 0..4u32 {
                    body.push(format!("{pack} %r_pk{pair}, %f_c{}, %f_c{};", pair * 2 + 1, pair * 2));
                }
            }
            emit_row_address(body, "%rd_dst", "%r_lrow", stride * bytes, Column::At(col_off + col0), bytes as u32);
            body.push("setp.lt.u32 %p_rowok, %r_lrow, %r_valid;".into());
            if wide {
                body.push("@%p_rowok st.global.v4.f32 [%rd_ptr], {%f_c0, %f_c1, %f_c2, %f_c3};".into());
                body.push("@%p_rowok st.global.v4.f32 [%rd_ptr+16], {%f_c4, %f_c5, %f_c6, %f_c7};".into());
            } else {
                body.push("@%p_rowok st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            }
            body.push(format!("L_SP_{tag}_{c8}:"));
        }
    } else {
        for g in 0..(n / 8) {
            if col_off + g * 8 >= width {
                continue;
            }
            for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                let f = g * 4 + ri * 2;
                if !wide {
                    body.push(format!("{pack} %r_pk0, %f_c{}, %f_c{f};", f + 1));
                }
                body.push(format!("add.u32 %r_dc, %r_c2, {};", col_off + g * 8));
                emit_row_address(body, "%rd_dst", row, stride * bytes, Column::Of("%r_dc"), bytes as u32);
                body.push(format!("setp.lt.u32 %p_rowok, {row}, %r_valid;"));
                if wide {
                    body.push(format!("@%p_rowok st.global.v2.f32 [%rd_ptr], {{%f_c{f}, %f_c{}}};", f + 1));
                } else {
                    body.push("@%p_rowok st.global.b32 [%rd_ptr], %r_pk0;".into());
                }
            }
        }
    }
}

/// Emits a chunk's WY launch (`ChunkIntra` of the delta rule) under explicit [`NvidiaTargetFacts`]: a CTA a chunk of a
/// value head (`ctaid.x` the chunk, `ctaid.y` the batch's row of value heads), its keys `[B, T, Hk, Dk]` (a value
/// head's key head's), values `[B, T, Hv, Dv]`, write gates `F32 [B, T, Hv]` and, with a decay, each chunk's
/// cumulative base-2 log decays (`F32 [B, T, Hv]`, a key dimension's `[B, T, Hv, Dk]`); its results `W [B, T, Hv,
/// Dk]`, `U [B, T, Hv, Dv]` and each chunk's inverse `T = (I + A)^-1`, its rows the chunk's tokens' (`[B, T, Hv, C]`,
/// which the backward reads), in the tokens' dtype.
pub fn emit_recurrence_chunk_fwd_wu_ptx_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = plan_chunk_fwd_wu_internal(spec, facts)?;
    let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let core_matrix = is_bw || matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let (c, dk, dv, hv, hk) = (CHUNK, req.key_dim, req.value_dim, req.num_heads, spec.key_heads());
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = "ex2.approx.ftz.f32";
    let decays = !matches!(req.decay, DecayKind::None);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);
    // The Gram's rows and `W`'s keys: a correction's reads of its own (`spec.reads`), else the keys.
    let rows_addr = if spec.reads { "%r_r_addr" } else { "%r_k_addr" };

    let mut body = Vec::with_capacity(1024);
    body.push("// Stage 4 chunked forward WY: A = tril(beta K K^T 2^dg, -1), T = (I + A)^-1, W = T beta K 2^g, U = T beta V".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [("%rd_k", "p_k"), ("%rd_v", "p_v"), ("%rd_beta", "p_beta"), ("%rd_w", "p_w"), ("%rd_u", "p_u"), ("%rd_a", "p_a")] {
        emit_load_global_ptr(&mut body, reg, param);
    }
    if decays {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
    }
    if spec.reads {
        emit_load_global_ptr(&mut body, "%rd_r", "p_r");
    }
    emit_batch_rows(&mut body, hv);
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    emit_chunk_count(&mut body, spec, c);
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_t0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_w0, %r_warp, 0;".into(),
        "mov.u32 %r_cidx, %ctaid.x;".into(),
        "mov.u32 %r_bh, %ctaid.y;".into(),
        "setp.ge.u32 %p_oob, %r_bh, %r_BH;".into(),
        "@%p_oob bra L_EXIT;".into(),
        "setp.ge.u32 %p_oob, %r_cidx, %r_NC;".into(),
        "@%p_oob bra L_EXIT;".into(),
    ]);
    let g_bytes = if by_key { dk * 4 } else { 4 };
    let mut columns = vec![("%rd_k", "%r_hk", dk * 2), ("%rd_v", "%r_h", dv * 2), ("%rd_beta", "%r_h", 4)];
    columns.extend([("%rd_w", "%r_h", dk * 2), ("%rd_u", "%r_h", dv * 2), ("%rd_a", "%r_h", c * 2)]);
    if decays {
        columns.push(("%rd_g", "%r_h", g_bytes));
    }
    if spec.reads {
        columns.push(("%rd_r", "%r_hk", dk * 2));
    }
    emit_heads(&mut body, spec, &columns);
    // The chunk's tokens (fewer than `C` in a tail), its last, and its first token's row of the batch's.
    emit_launch_chunk(&mut body, spec, c, "%rd_row");
    body.extend([
        "mov.u64 %rd_smem, smem_cfwd;".into(),
        "cvt.u32.u64 %r_smem_base, %rd_smem;".into(),
    ]);
    for (reg, off) in [
        ("%r_g_addr", layout.g_off),
        ("%r_b_addr", layout.beta_off),
        ("%r_k_addr", layout.k_off),
        ("%r_v_addr", layout.v_off),
        ("%r_a_addr", layout.a_off),
        ("%r_t_addr", layout.t_off),
        ("%r_r_addr", layout.r_off),
    ] {
        body.push(format!("add.u32 {reg}, %r_smem_base, {off};"));
    }
    emit_lane_setup(&mut body, plan.tmem_columns);

    // 1. The chunk's exponents (a tail's past its last token its last one's, so no decay runs past it) and write
    //    gates (a tail's zero), its keys and values (a tail's rows zero), and the Gram matrix's zeros.
    body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
    body.push("@!%p_in bra L_GB_DONE;".into());
    body.push("min.u32 %r_lr, %r_tid, %r_last;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_lr;".into());
    body.push("add.u64 %rd_tok, %rd_row, %rd_tmp;".into());
    body.push("shl.b32 %r_soff, %r_tid, 2;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_tok, {};", u64::from(hv) * 4));
    if matches!(req.decay, DecayKind::PerHead) {
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
    body.push("setp.lt.u32 %p_rowok, %r_tid, %r_valid;".into());
    body.push("mov.f32 %f_tmp, 0f00000000;".into());
    body.push("@%p_rowok ld.global.f32 %f_tmp, [%rd_ptr];".into());
    body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push("L_GB_DONE:".into());
    if by_key {
        emit_key_exponents(&mut body, c, dk, token_stride(hv, dk), "GK");
    }
    stage_tokens(&mut body, core_matrix, "%rd_k", "%r_k_addr", (dk, dk_pad), hk * dk, "K");
    if spec.reads {
        stage_tokens(&mut body, core_matrix, "%rd_r", "%r_r_addr", (dk, dk_pad), hk * dk, "R");
    }
    stage_tokens(&mut body, core_matrix, "%rd_v", "%r_v_addr", (dv, dv), hv * dv, "V");
    if !by_key {
        emit_each_element(&mut body, c, c, THREADS, "AZ", |body| {
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
        });
    }
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 2. The Gram matrix `A[i, j] = beta_i sum_d R[i, d] K[j, d] 2^(g[i, d] - g[j, d])` (`R` the reads, else the keys)
    //    below the diagonal: a head's decay (or none) a factor of the tensor cores' product, a key dimension's each
    //    pair's own exponent inside the keys' sum, which no tensor core forms, by the threads.
    if by_key {
        emit_key_gram(&mut body, spec, c, dk, dk_pad, core_matrix, dtype, rows_addr, Gram::Forward);
    } else {
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, c, dk_pad, rows_addr, 0, dk_pad * 2, false, "%r_k_addr", 0,
            dk_pad * 2, false, false, false, "WU_KK",
        );
        emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_a_addr", 0, 0, c, SmemAccumMode::Add, "WU_KK");
        body.push("bar.sync 0;".into());
        emit_each_element(&mut body, c, c, THREADS, "AS", |body| {
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_aptr, %r_a_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_sum, [%r_aptr];".into());
            body.push("shl.b32 %r_soff, %r_lr, 2;".into());
            body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push("mul.f32 %f_sum, %f_sum, %f_tmp;".into());
            if decays {
                body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                body.push("shl.b32 %r_soff, %r_lc, 2;".into());
                body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gj, [%r_saddr];".into());
                body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
                body.push(format!("{ex2} %f_dg, %f_dg;"));
                body.push("mul.f32 %f_sum, %f_sum, %f_dg;".into());
            }
            body.push("setp.lt.u32 %p_in, %r_lc, %r_lr;".into());
            if documents_within(spec) {
                // A pair of two documents none: `A`, and so `T`, each document's block alone.
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
                body.push("setp.ge.u32 %p_doc, %r_lc, %r_dfirst;".into());
                body.push("and.pred %p_in, %p_in, %p_doc;".into());
            }
            body.push("selp.f32 %f_sum, %f_sum, 0f00000000, %p_in;".into());
            body.push("st.shared.f32 [%r_aptr], %f_sum;".into());
        });
    }
    // 3. The complete inverse in place, ready for both products.
    inverse::emit(&mut body, c, "%r_a_addr", "%r_tid", "bar.sync 0;");

    // 4. `T` in the tokens' dtype, its diagonal ones and above it zeros, to the tensor cores and the chunk's rows of
    //    `p_a` (a tail's rows none); the keys scaled in place to `beta_i K[i, d] 2^g[i(, d)]` and the values to
    //    `beta_i V[i, e]`. A packed chunk's keys past its first document zero: the entering state meets its first
    //    document's rows alone, `T` each document's block, so `W`'s rows past it zero.
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", token_stride(hv, c) * 2));
    body.push("add.u64 %rd_dst, %rd_dst, %rd_a;".into());
    emit_each_element(&mut body, c, c, THREADS, "TP", |body| {
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        emit_pack_f32_to_16(body, "%f_tmp", dtype);
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        emit_tile_addr(body, core_matrix, "%r_t_addr", "%r_lr", "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
        body.push("setp.lt.u32 %p_rowok, %r_lr, %r_valid;".into());
        emit_row_address(body, "%rd_dst", "%r_lr", token_stride(hv, c) * 2, Column::Of("%r_lc"), 2);
        body.push("@%p_rowok st.global.b16 [%rd_ptr], %h0;".into());
    });
    for (base, width, padded, scaled, tag) in [(rows_addr, dk, dk_pad, decays, "KS"), ("%r_v_addr", dv, dv, false, "VS")] {
        emit_each_element(&mut body, c, width, THREADS, tag, |body| {
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, base, "%r_lr", "%r_lcb", padded * 2);
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, "%f_kv", dtype);
            body.push("mov.u32 %r_aptr, %r_saddr;".into());
            body.push("shl.b32 %r_soff, %r_lr, 2;".into());
            body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push("mul.f32 %f_kv, %f_kv, %f_tmp;".into());
            if scaled {
                if by_key {
                    body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_lc;"));
                    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                }
                body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                body.push(format!("{ex2} %f_dg, %f_gi;"));
                body.push("mul.f32 %f_kv, %f_kv, %f_dg;".into());
            }
            if tag == "KS" && documents_within(spec) {
                emit_first_document(body, "%p_doc", "%r_lr");
                body.push("selp.f32 %f_kv, %f_kv, 0f00000000, %p_doc;".into());
            }
            emit_pack_f32_to_16(body, "%f_kv", dtype);
            body.push("st.shared.b16 [%r_aptr], %h0;".into());
        });
    }
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 5. `W = T (beta K 2^g)` and `U = T (beta V)` in slices of at most 64 columns, each stored as it finishes.
    for (dst, src, base, width, padded, tag) in [
        ("%rd_w", "%rd_wc", rows_addr, dk, dk_pad, "W"),
        ("%rd_u", "%rd_uc", "%r_v_addr", dv, dv, "U"),
    ] {
        body.push(format!("mul.lo.u64 {src}, %rd_row, {};", token_stride(hv, width) * 2));
        body.push(format!("add.u64 %rd_dst, {src}, {dst};"));
        let mut off = 0;
        while off < padded {
            let n = (padded - off).min(64);
            let slice = slice_byte_offset(off, padded * 2, true, core_matrix);
            let at = format!("{tag}{off}");
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, dtype, n, c, "%r_t_addr", 0, c * 2, false, base, slice, padded * 2, true,
                false, false, &at,
            );
            emit_store_product(&mut body, family, dtype, n, off, width, token_stride(hv, width), &at, false);
            body.push("bar.sync 0;".into());
            off += n;
        }
    }
    emit_tmem_release(&mut body, plan.tmem_columns);
    emit_exit(&mut body, req.uses_pdl);

    let preds = [
        "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone", "%p_lrow_ok", "%p_acc", "%p_wait",
        "%p_rowok",
    ];
    let u32s = [
        "%r_B", "%r_b", "%r_h", "%r_hk",
        "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_cidx", "%r_valid", "%r_last",
        "%r_smem_base", "%r_g_addr", "%r_b_addr", "%r_k_addr", "%r_v_addr", "%r_a_addr", "%r_t_addr", "%r_r_addr",
        "%r_bar_mma",
        "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_turn", "%r_tmp", "%r_grp", "%r_clane", "%r_c2", "%r_row0",
        "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_i",
        "%r_d", "%r_lr", "%r_lc", "%r_lcb", "%r_dcb", "%r_dr", "%r_dc", "%r_idx", "%r_soff", "%r_saddr", "%r_aptr",
        "%r_row", "%r_cvt", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db", "%r_ar",
        "%r_ac", "%r_br", "%r_ld",
    ];
    let u64s = [
        "%rd_k", "%rd_v", "%rd_beta", "%rd_g", "%rd_r", "%rd_w", "%rd_u", "%rd_a", "%rd_smem", "%rd_row", "%rd_tok",
        "%rd_tmp",
        "%rd_off", "%rd_ptr", "%rd_src", "%rd_dst", "%rd_wc", "%rd_uc",
    ];
    let f32s = ["%f_tmp", "%f_old", "%f_sum", "%f_qv", "%f_kv", "%f_gi", "%f_gj", "%f_dg"];
    let mut reg_decls = chunk_registers(&preds, &u32s, &u64s, &f32s);
    reg_decls.extend(inverse::registers());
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
    let budget = RecurrencePlanError::SmemBudgetExceeded;
    let dk_pad = u64::from(checked_align_up(key_dim, 64).ok_or(budget)?);
    let piece = |bytes: u64| -> Result<u32, RecurrencePlanError> {
        u32::try_from(bytes).ok().and_then(|b| checked_align_up(b, 1024)).ok_or(budget)
    };
    let (c, bv) = (u64::from(CHUNK), u64::from(value_block));
    let h32_off = 1024;
    let h16_off = h32_off + piece(dk_pad * bv * 4)?;
    let h16_bytes = if delta_rule { piece(dk_pad * bv * 2)? } else { 0 };
    let ring_off = h16_off.checked_add(h16_bytes).ok_or(budget)?;
    let g_bytes = match decay {
        DecayKind::None => 0,
        DecayKind::PerHead => piece(c * 4)?,
        DecayKind::PerKeyDim => piece(c * u64::from(key_dim) * 4)?,
    };
    let b_off = g_bytes;
    let k_off = b_off.checked_add(if gated { piece(c * 4)? } else { 0 }).ok_or(budget)?;
    let w_off = k_off.checked_add(piece(c * dk_pad * 2)?).ok_or(budget)?;
    let w_bytes = if delta_rule { piece(c * dk_pad * 2)? } else { 0 };
    let u_off = w_off.checked_add(w_bytes).ok_or(budget)?;
    let stage_bytes = u_off.checked_add(piece(c * bv * 2)?).ok_or(budget)?;
    let total_bytes = stage_bytes.checked_mul(stages).and_then(|ring| ring.checked_add(ring_off)).ok_or(budget)?;
    Ok(ChunkFwdHLayout { h32_off, h16_off, ring_off, g_off: 0, b_off, k_off, w_off, u_off, stage_bytes, total_bytes })
}

/// The state walk serializes the chunks of a head, but its value columns are independent. Count
/// sequential product slices across waves of resident CTAs. Splitting a head helps where it fills
/// idle SMs or lets more warpgroups share an SM. Account for both buffers whenever a second
/// stage fits, so the multiplier never has to wait for a serial refill. For equal numbers of
/// slices, expose more independent warpgroups, then reuse K and W over the widest block.
fn plan_chunk_fwd_h_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdHLayout), RecurrencePlanError> {
    check_chunk_request(spec, facts, ChunkStage::H)?;
    let req = spec.req;
    let (dk, dv, hv) = (req.key_dim, req.value_dim, req.num_heads);
    let walks = if spec.slots.independent { spec.requested_chunks } else { 1 };
    let heads = u64::from(req.batch) * u64::from(hv) * u64::from(walks);
    let buffers = spec.stages(2);
    let (bv, stages, layout, _, _) = value_blocks(req)
        .filter_map(|bv| {
            let (stages, layout) = (1..=buffers).rev().find_map(|stages| {
                let layout = derive_chunk_fwd_h_layout(req.decay, req.delta_rule, spec.gated, dk, bv, stages).ok()?;
                (layout.total_bytes <= facts.max_smem_bytes).then_some((stages, layout))
            })?;
            let mut capacity = facts.resident_threads / THREADS;
            if facts.family == NvidiaIsaFamily::BlackwellTcgen05Tmem {
                let columns = round_tmem_cols(bv.min(SLICE_COLUMNS)).ok()?;
                capacity = capacity.min(facts.max_tmem_columns / columns);
            }
            let resident = capacity.min(facts.max_smem_bytes / layout.total_bytes);
            let slots = std::num::NonZeroU64::new(u64::from(facts.multiprocessors) * u64::from(resident))?;
            let blocks = heads * u64::from(dv / bv);
            let waves = blocks.div_ceil(slots.get());
            let slices = waves * u64::from(bv.div_ceil(SLICE_COLUMNS));
            // Count a second resident group only where there is work for it on every SM.
            let active = (blocks / u64::from(facts.multiprocessors)).clamp(1, u64::from(resident));
            Some((bv, stages, layout, slices, active))
        })
        .min_by_key(|&(bv, _, _, slices, active)| (slices, std::cmp::Reverse((active, bv))))
        .ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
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
    let ChunkSlots { given, held, entries, independent } = spec.slots;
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
    let launch = ChunkLaunch {
        shape: format!("_bv{bv}_s{stages}"),
        params,
        arg_specs,
        ret_specs,
        grid_rules: if independent {
            [chunk_grid(spec), value_head_rows(hv), GridDimRule::Fixed(dv / bv)]
        } else {
            [value_head_rows(hv), GridDimRule::Fixed(dv / bv), GridDimRule::Fixed(1)]
        },
        value_block: bv,
        stages,
        smem_bytes: layout.total_bytes,
        tile_n: bv.min(SLICE_COLUMNS),
    };
    Ok((planned_chunk_launch(spec, facts, ChunkStage::H, launch)?, layout))
}

/// Plans the delta rule's state launch under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_fwd_h_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_fwd_h_internal(spec, facts).map(|(planned, _)| planned)
}

/// Emits the delta rule's state launch for `spec`'s target.
pub fn emit_recurrence_chunk_fwd_h_ptx(
    spec: ChunkRecurrenceBwdSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_chunk_fwd_h_ptx_with_facts(spec, facts)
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
    let (planned, layout) = plan_chunk_fwd_h_internal(spec, facts)?;
    let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let core_matrix = is_bw || matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let (c, dk, dv, bv) = (CHUNK, req.key_dim, req.value_dim, plan.value_block);
    let (hv, hk) = (req.num_heads, spec.key_heads());
    // The bytes between a value head's tokens' rows of `V_new`, every value head's between them.
    let value_rows = token_stride(hv, dv) * 2;
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = "ex2.approx.ftz.f32";
    let decays = !matches!(req.decay, DecayKind::None);
    let pack = if matches!(dtype, MmaDType::F16) { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let slots = [
        ("%r_g_addr", layout.g_off),
        ("%r_b_addr", layout.b_off),
        ("%r_k_addr", layout.k_off),
        ("%r_w_addr", layout.w_off),
        ("%r_u_addr", layout.u_off),
    ];

    let mut body = Vec::with_capacity(1024);
    body.push("// Stage 4 chunked forward state: H_c kept, V_new = U - W H_c, H_{c+1} = 2^g_last H_c + K_dec^T V_new".into());
    // The delta rule's `W` and `V_new`; the linear rule's update its values as they come (`V_new = U`).
    let delta = req.delta_rule;
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [("%rd_k", "p_k"), ("%rd_u", "p_u"), ("%rd_hc", "p_h_chunks")] {
        emit_load_global_ptr(&mut body, reg, param);
    }
    if delta {
        emit_load_global_ptr(&mut body, "%rd_w", "p_w");
        emit_load_global_ptr(&mut body, "%rd_vn", "p_v_new");
    }
    let gated = spec.gated;
    if gated {
        emit_load_global_ptr(&mut body, "%rd_beta", "p_beta");
    }
    if decays {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
    }
    if req.has_state_in {
        emit_load_global_ptr(&mut body, "%rd_h0", "p_h0");
    }
    if req.has_state_out {
        emit_load_global_ptr(&mut body, "%rd_hf", "p_h_final");
    }
    let (forked, given, held) = (spec.slots.forked(), spec.slots.given, spec.slots.held);
    let independent = spec.slots.independent;
    let (bh_axis, block_axis) = if independent { ("y", "z") } else { ("x", "y") };
    // A slot's block (`emit_slot_block`): the given memories', or the held ones' where the call stores any.
    let slot_tables = ("%rd_h0", if held > 0 { "%rd_held" } else { "%rd_h0" });
    if held > 0 {
        emit_load_global_ptr(&mut body, "%rd_held", "p_held");
    }
    let entered = spec.slots.entries > 0;
    if entered {
        emit_load_global_ptr(&mut body, "%rd_entries", "p_entries");
    }
    emit_batch_rows(&mut body, hv);
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    emit_chunk_count(&mut body, spec, c);
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_t0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_w0, %r_warp, 0;".into(),
        format!("mov.u32 %r_bh, %ctaid.{bh_axis};"),
        format!("mov.u32 %r_tmp, %ctaid.{block_axis};"),
        format!("mul.lo.u32 %r_voff, %r_tmp, {bv};"),
        "setp.ge.u32 %p_oob, %r_bh, %r_BH;".into(),
        "@%p_oob bra L_EXIT;".into(),
    ]);
    // The token operands at the CTA's heads; the states (`[B, Hv, ..]`) at its row of value heads, `%r_bh`.
    let mut columns = vec![("%rd_k", "%r_hk", dk * 2), ("%rd_u", "%r_h", dv * 2)];
    if delta {
        columns.extend([("%rd_w", "%r_h", dk * 2), ("%rd_vn", "%r_h", dv * 2)]);
    }
    if gated {
        columns.push(("%rd_beta", "%r_h", 4));
    }
    if decays {
        columns.push(("%rd_g", "%r_h", if matches!(req.decay, DecayKind::PerKeyDim) { dk * 4 } else { 4 }));
    }
    emit_heads(&mut body, spec, &columns);
    body.extend([
        "mov.u64 %rd_smem, smem_cfwd;".into(),
        "cvt.u32.u64 %r_smem_base, %rd_smem;".into(),
        format!("add.u32 %r_ring, %r_smem_base, {};", layout.ring_off),
        format!("add.u32 %r_hf_addr, %r_smem_base, {};", layout.h32_off),
        format!("add.u32 %r_h16_addr, %r_smem_base, {};", layout.h16_off),
        // The head's state block and the values' block of the head's tokens.
        format!("mul.wide.u32 %rd_h_bh, %r_bh, {};", dk * dv * 4),
        "mul.wide.u32 %rd_voff4, %r_voff, 4;".into(),
        "add.u64 %rd_h_bh, %rd_h_bh, %rd_voff4;".into(),
        "mul.wide.u32 %rd_tmp, %r_voff, 2;".into(),
        "add.u64 %rd_u_v, %rd_u, %rd_tmp;".into(),
    ]);
    if delta {
        body.push("add.u64 %rd_vn_v, %rd_vn, %rd_tmp;".into());
    }
    // A document's first chunk owns the whole interval up to the next load. A chunk
    // with no store clears only its own unused slot. No CTA reads another CTA's output.
    let clear_slot = |body: &mut Vec<String>| {
        for value in QUAD {
            body.push(format!("mov.f32 {value}, 0f00000000;"));
        }
        emit_each_quad(body, dk, bv, THREADS, "HZ", |body| {
            emit_slot_element(body, dv);
            body.push(format!("st.global.v4.f32 [%rd_ptr], {{{}}};", QUAD.join(", ")));
        });
    };
    if independent {
        body.push("mov.u32 %r_begin, %ctaid.x;".into());
        body.push("add.u32 %r_stop, %r_begin, 1;".into());
        emit_fork_entry(&mut body, spec, "%r_begin");
        body.push("setp.ne.u32 %p_left, %r_fstore, 0;".into());
        body.push("@%p_left bra L_SLOT_OWNED;".into());
        body.push(format!("add.u32 %r_fheld, %r_stop, {given};"));
        emit_slot_block(&mut body, spec, (hv, dk, dv), "%r_fheld", slot_tables, "%rd_voff4");
        clear_slot(&mut body);
        body.push("L_SLOT_OWNED:".into());
        // Chunk zero also owns a prefix with no entering slot. Padding at the end
        // belongs to the last walk, which keeps its final and zeros the unused tape.
        body.push("setp.eq.u32 %p_done, %r_begin, 0;".into());
        body.push("or.pred %p_enter, %p_enter, %p_done;".into());
        body.push("@!%p_enter bra L_EXIT;".into());
        body.push("L_OWNER:".into());
        body.push("setp.ge.u32 %p_done, %r_stop, %r_NC;".into());
        body.push("@%p_done bra L_INTERVAL;".into());
        let bytes = fork_words(spec.slots) * 4;
        body.push(format!("add.u64 %rd_ft, %rd_ft, {bytes};"));
        body.push("ld.global.s32 %r_fload, [%rd_ft];".into());
        body.push("setp.ge.s32 %p_enter, %r_fload, 0;".into());
        body.push("@%p_enter bra L_INTERVAL;".into());
        body.push("add.u32 %r_stop, %r_stop, 1;".into());
        body.push("bra L_OWNER;".into());
        body.push("L_INTERVAL:".into());
        body.push("sub.u32 %r_steps, %r_stop, %r_begin;".into());
    }
    emit_lane_setup(&mut body, plan.tmem_columns);

    // The state's block, `[Dk_pad, Bv]`: the entering state's or zeros, the rows past the keys zero (a forked call's
    // first document enters its own slot).
    let enter = |body: &mut Vec<String>, tag: &str, source: Option<&str>, add_entry: bool| {
        let quad = QUAD.join(", ");
        emit_each_quad(body, dk_pad, bv, THREADS, tag, |body| {
            for value in QUAD {
                body.push(format!("mov.f32 {value}, 0f00000000;"));
            }
            if let Some(base) = source {
                body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
                if forked {
                    body.push("and.pred %p_in, %p_in, %p_reset;".into());
                }
                emit_block_element(body, base, dv);
                body.push(format!("@%p_in ld.global.v4.f32 {{{quad}}}, [%rd_ptr];"));
            }
            if add_entry {
                emit_entry_element(body, (dk, dv));
                let extra = &STAGE_F32[4..8];
                body.push(format!("@%p_entered ld.global.v4.f32 {{{}}}, [%rd_ptr];", extra.join(", ")));
                for (value, term) in QUAD.into_iter().zip(extra) {
                    body.push(format!("@%p_entered add.f32 {value}, {value}, {term};"));
                }
            }
            body.push("shl.b32 %r_soff, %r_i, 4;".into());
            body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
            body.push(format!("st.shared.v4.f32 [%r_saddr], {{{quad}}};"));
        });
        body.push("bar.sync 0;".into());
    };
    let initial = req.has_state_in && !forked;
    if initial {
        body.push("add.u64 %rd_h0, %rd_h0, %rd_h_bh;".into());
    }
    enter(&mut body, "H0", initial.then_some("%rd_h0"), false);
    if held > 0 && !independent {
        // Each held slot's block zero until a document stores it.
        body.push("mov.u32 %r_fstore, 0;".into());
        body.push("L_HELD_ZERO:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_fstore, {held};"));
        body.push("@%p_done bra L_HELD_ZEROED;".into());
        body.push(format!("add.u32 %r_fload, %r_fstore, {};", given + 1));
        emit_slot_block(&mut body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff4");
        clear_slot(&mut body);
        body.push("add.u32 %r_fstore, %r_fstore, 1;".into());
        body.push("bra L_HELD_ZERO;".into());
        body.push("L_HELD_ZEROED:".into());
    }

    // The prefetch ring advances within this walk. The operand tables and state tape
    // always use the absolute chunk number within the batch row.
    fn chunk_at<'a>(body: &mut Vec<String>, step: &'a str, independent: bool) -> &'a str {
        if independent {
            body.push(format!("add.u32 %r_chunk, %r_begin, {step};"));
            "%r_chunk"
        } else {
            step
        }
    }
    // Copies a chunk's operands (`emit_load_chunk`): its exponents and write gate (a tail's past its last token its
    // last one's), keys, `W` and `U`'s block (a tail's rows zero).
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        let chunk = chunk_at(body, step, independent);
        emit_load_chunk(body, spec, c, chunk, "%rd_load");
        // A value head's scalar a token, `F32 [B, T, Hv]` at `src`, to its row of the stage at `off`.
        let scalar_row = |body: &mut Vec<String>, src: &str, off: u32, tag: &str| {
            body.push(format!("add.u32 %r_load_dst, %r_sbase, {off};"));
            body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
            body.push(format!("@!%p_in bra L_{tag}_{suffix};"));
            body.push("min.u32 %r_lr_src, %r_tid, %r_last_ld;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_lr_src;".into());
            body.push("add.u64 %rd_load_src, %rd_load, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_load_src, %rd_load_src, {};", u64::from(hv) * 4));
            body.push(format!("add.u64 %rd_load_src, %rd_load_src, {src};"));
            body.push("shl.b32 %r_idx, %r_tid, 2;".into());
            body.push("add.u32 %r_saddr, %r_load_dst, %r_idx;".into());
            body.push("ld.global.u32 %r_g_word, [%rd_load_src];".into());
            body.push("st.shared.u32 [%r_saddr], %r_g_word;".into());
            body.push(format!("L_{tag}_{suffix}:"));
        };
        if matches!(req.decay, DecayKind::PerHead) {
            scalar_row(body, "%rd_g", layout.g_off, "GPH");
        }
        if gated {
            scalar_row(body, "%rd_beta", layout.b_off, "GB");
        }
        // Each copy's rows: its bytes read, its shared row's bytes and the bytes between its tokens' rows (a
        // head's of every head, `[B, T, H, D]`, in 64 bits).
        let mut copy = |src: &str, off: u32, row: (u32, u32, u64), core: bool, tail: Tail, tag: &str| {
            let (row_bytes, smem_row_bytes, stride_bytes) = row;
            body.push(format!("add.u32 %r_load_dst, %r_sbase, {off};"));
            body.push(format!("mul.lo.u64 %rd_load_src, %rd_load, {stride_bytes};"));
            body.push(format!("add.u64 %rd_load_src, %rd_load_src, {src};"));
            emit_copy_rows(
                body, "%rd_load_src", "%r_load_dst", c, row_bytes, smem_row_bytes, stride_bytes, core, tail, THREADS,
                &format!("{tag}_{suffix}"),
            );
        };
        let heads = |of: u32, bytes: u32| u64::from(of) * u64::from(bytes);
        if matches!(req.decay, DecayKind::PerKeyDim) {
            copy("%rd_g", layout.g_off, (dk * 4, dk * 4, heads(hv, dk * 4)), false, Tail::Last, "G");
        }
        copy("%rd_k", layout.k_off, (dk * 2, dk_pad * 2, heads(hk, dk * 2)), core_matrix, Tail::Zeros, "K");
        if delta {
            copy("%rd_w", layout.w_off, (dk * 2, dk_pad * 2, heads(hv, dk * 2)), core_matrix, Tail::Zeros, "W");
        }
        copy("%rd_u_v", layout.u_off, (bv * 2, bv * 2, heads(hv, dv * 2)), core_matrix, Tail::Zeros, "U");
    };
    let step = |body: &mut Vec<String>| {
        for (slot, off) in slots {
            body.push(format!("add.u32 {slot}, %r_sbase, {off};"));
        }
        let chunk = chunk_at(body, "%r_kidx", independent);
        emit_chunk_span(body, spec, c, chunk, "%r_valid", "%rd_cidx");
        if delta {
            body.push(format!("mul.lo.u64 %rd_dst, %rd_cidx, {value_rows};"));
            body.push("add.u64 %rd_dst, %rd_dst, %rd_vn_v;".into());
        }
        if spec.requested_chunks > 0 {
            // A table's chunk of no tokens (past its row's last) leaves the state as it is, its entering state on the
            // tape zero (step 1); one starting a document enters it as zero, the row's state before it another
            // document's; a forked call's document the table slot its first chunk names (`emit_fork_entry`), a
            // given memory, one an earlier document of the row left, or zero. The documents starting past its
            // first row (`emit_chunk_starts`) the state's update reads (step 3).
            emit_chunk_starts(body, spec, chunk);
            body.push("setp.eq.u32 %p_oob, %r_valid, 0;".into());
            body.push("@%p_oob bra L_CHUNK_KEPT;".into());
            if forked {
                emit_fork_entry(body, spec, chunk);
                body.push("@!%p_enter bra L_CHUNK_KEPT;".into());
                body.push("setp.ne.u32 %p_reset, %r_fload, 0;".into());
                body.push("@!%p_reset bra L_SLOT_TAKEN;".into());
                emit_slot_block(body, spec, (hv, dk, dv), "%r_fload", slot_tables, "%rd_voff4");
                body.push("L_SLOT_TAKEN:".into());
                if entered {
                    // The document's entry write, added to the memory it enters.
                    emit_entry_block(body, spec, (hv, dk, dv), "%rd_voff4");
                }
            } else {
                body.push("@!%p_reset bra L_CHUNK_KEPT;".into());
            }
            enter(body, "HR", forked.then_some("%rd_slot"), entered);
            body.push("L_CHUNK_KEPT:".into());
        }

        // 1. The chunk's entering state to `p_h_chunks[bh, chunk, :, v_off..]` and its copy in the tokens' dtype.
        body.push("mul.wide.u32 %rd_hc_c, %r_bh, %r_NC;".into());
        body.push(format!("cvt.u64.u32 %rd_tmp, {chunk};"));
        body.push("add.u64 %rd_hc_c, %rd_hc_c, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_hc_c, %rd_hc_c, {};", dk * dv * 4));
        body.push("add.u64 %rd_hc_c, %rd_hc_c, %rd_hc;".into());
        body.push("add.u64 %rd_hc_c, %rd_hc_c, %rd_voff4;".into());
        // Four values a thread at a time (`emit_each_quad`): one 16-byte load of the state, one store of it and one
        // 8-byte store of its 16-bit copy.
        emit_each_quad(body, dk_pad, bv, THREADS, "HS", |body| {
            let quad = QUAD.join(", ");
            body.push("shl.b32 %r_soff, %r_i, 4;".into());
            body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
            body.push(format!("ld.shared.v4.f32 {{{quad}}}, [%r_saddr];"));
            if spec.requested_chunks > 0 {
                for value in QUAD {
                    body.push(format!("@%p_oob mov.f32 {value}, 0f00000000;"));
                }
            }
            body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
            emit_block_element(body, "%rd_hc_c", dv);
            body.push(format!("@%p_in st.global.v4.f32 [%rd_ptr], {{{quad}}};"));
            // `W H`'s operand, the delta rule's alone.
            if delta {
                emit_pack_quad(body, QUAD, dtype);
                body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
                emit_tile_addr(body, core_matrix, "%r_h16_addr", "%r_lr", "%r_lcb", bv * 2);
                body.push("st.shared.v2.b32 [%r_saddr], {%r_pk0, %r_pk1};".into());
            }
        });
        if core_matrix && delta {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
        if spec.requested_chunks > 0 {
            body.push("@%p_oob bra L_CHUNK_SKIP;".into());
        }

        if delta {
            // 2. (The delta rule's.) `V_new = U - W H_c` a slice of values at a time, to `p_v_new` (a tail's rows none) and in place of
            //    `U`'s slice, which the state's update reads.
            let mut off = 0;
            while off < bv {
                let n = (bv - off).min(64);
                let at = format!("VN{off}");
                let slice = slice_byte_offset(off, bv * 2, true, core_matrix);
                emit_rec_bwd_tc_mma_ss(
                    body, family, SLICE, dtype, n, dk_pad, "%r_w_addr", 0, dk_pad * 2, false, "%r_h16_addr", slice,
                    bv * 2, true, false, false, &at,
                );
                if is_bw {
                    let groups = n / 8;
                    for c8 in 0..groups {
                        let col0 = off + c8 * 8;
                        body.push(format!("add.u32 %r_tcol, %r_tmem_row, {};", c8 * 8));
                        body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_c0,%f_c1,%f_c2,%f_c3,%f_c4,%f_c5,%f_c6,%f_c7}, [%r_tcol];".into());
                        body.push("tcgen05.wait::ld.sync.aligned;".into());
                        if c8 + 1 == groups {
                            emit_tmem_barrier(body, 1);
                        }
                        body.push(format!("@!%p_lrow_ok bra L_VN_{at}_{c8};"));
                        body.push(format!("mov.u32 %r_lcb, {};", col0 * 2));
                        emit_tile_addr(body, core_matrix, "%r_u_addr", "%r_lrow", "%r_lcb", bv * 2);
                        body.push("ld.shared.v4.b32 {%r_pk0, %r_pk1, %r_pk2, %r_pk3}, [%r_saddr];".into());
                        for pair in 0..4u32 {
                            body.push(format!("mov.b32 {{%h0, %h1}}, %r_pk{pair};"));
                            for (half, f) in [("%h0", pair * 2), ("%h1", pair * 2 + 1)] {
                                body.push(format!("mov.b16 %h0, {half};"));
                                emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                                body.push(format!("sub.f32 %f_c{f}, %f_tmp, %f_c{f};"));
                            }
                            body.push(format!("{pack} %r_pk{pair}, %f_c{}, %f_c{};", pair * 2 + 1, pair * 2));
                        }
                        body.push("st.shared.v4.b32 [%r_saddr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                        emit_row_address(body, "%rd_dst", "%r_lrow", value_rows, Column::At(col0), 2);
                        body.push("setp.lt.u32 %p_rowok, %r_lrow, %r_valid;".into());
                        body.push("@%p_rowok st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                        body.push(format!("L_VN_{at}_{c8}:"));
                    }
                } else {
                    for g in 0..(n / 8) {
                        for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                            let f = g * 4 + ri * 2;
                            body.push(format!("add.u32 %r_dc, %r_c2, {};", off + g * 8));
                            body.push("shl.b32 %r_lcb, %r_dc, 1;".into());
                            emit_tile_addr(body, core_matrix, "%r_u_addr", row, "%r_lcb", bv * 2);
                            body.push("ld.shared.b32 %r_pk0, [%r_saddr];".into());
                            body.push("mov.b32 {%h0, %h1}, %r_pk0;".into());
                            emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                            body.push(format!("sub.f32 %f_c{f}, %f_tmp, %f_c{f};"));
                            body.push("mov.b16 %h0, %h1;".into());
                            emit_unpack_16_to_f32(body, "%f_tmp", dtype);
                            body.push(format!("sub.f32 %f_c{}, %f_tmp, %f_c{};", f + 1, f + 1));
                            body.push(format!("{pack} %r_pk0, %f_c{}, %f_c{f};", f + 1));
                            body.push("st.shared.b32 [%r_saddr], %r_pk0;".into());
                            emit_row_address(body, "%rd_dst", row, value_rows, Column::Of("%r_dc"), 2);
                            body.push(format!("setp.lt.u32 %p_rowok, {row}, %r_valid;"));
                            body.push("@%p_rowok st.global.b32 [%rd_ptr], %r_pk0;".into());
                        }
                    }
                }
                body.push("bar.sync 0;".into());
                off += n;
            }
        }

        // 3. The state decayed over the chunk, `H *= 2^g_last`, and its keys in place to `K[i] 2^(g_last - g_i)`, the
        //    linear rule's times its write gate `beta_i` (`gated`) in fp32 before they round once. A packed chunk's
        //    leaving state is its last document's: the state it entered none of it where a document starts past its
        //    first row, and the keys before its last document zero.
        let documents = documents_within(spec);
        if decays || gated || documents {
            let by_key = matches!(req.decay, DecayKind::PerKeyDim);
            let last = |body: &mut Vec<String>, column: &str| {
                if by_key {
                    body.push(format!("mad.lo.u32 %r_idx, {}, {dk}, {column};", c - 1));
                    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                    body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                    body.push("ld.shared.f32 %f_gend, [%r_saddr];".into());
                } else {
                    body.push(format!("ld.shared.f32 %f_gend, [%r_g_addr + {}];", (c - 1) * 4));
                }
            };
            if decays || documents {
                // A row's decay is its key's, alike over its values: four of them a thread at a time.
                emit_each_quad(body, dk, bv, THREADS, "HD", |body| {
                    let quad = QUAD.join(", ");
                    if decays {
                        last(body, "%r_lr");
                        body.push(format!("{ex2} %f_dg, %f_gend;"));
                    } else {
                        body.push("mov.f32 %f_dg, 0f3F800000;".into());
                    }
                    if documents {
                        emit_one_document_throughout(body, "%p_doc");
                        body.push("selp.f32 %f_dg, %f_dg, 0f00000000, %p_doc;".into());
                    }
                    body.push("shl.b32 %r_soff, %r_i, 4;".into());
                    body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
                    body.push(format!("ld.shared.v4.f32 {{{quad}}}, [%r_saddr];"));
                    for value in QUAD {
                        body.push(format!("mul.f32 {value}, {value}, %f_dg;"));
                    }
                    body.push(format!("st.shared.v4.f32 [%r_saddr], {{{quad}}};"));
                });
            }
            emit_each_quad(body, c, dk, THREADS, "KD", |body| {
                // A head's keys share one scale. Per-key decay uses aligned quads of both
                // cumulative exponents, with the same relative exponent as the scalar product.
                let scales = if by_key {
                    let ends = &STAGE_F32[4..8];
                    let rows = &STAGE_F32[8..12];
                    body.push("shl.b32 %r_soff, %r_lc, 2;".into());
                    body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                    body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr+{}];", ends.join(", "), (c - 1) * dk * 4));
                    body.push("shl.b32 %r_soff, %r_i, 4;".into());
                    body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                    body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr];", rows.join(", ")));
                    for (end, row) in ends.iter().zip(rows) {
                        body.push(format!("sub.f32 {end}, {end}, {row};"));
                        body.push(format!("{ex2} {end}, {end};"));
                    }
                    ends
                } else {
                    if decays {
                        last(body, "%r_lc");
                        body.push("shl.b32 %r_soff, %r_lr, 2;".into());
                        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                        body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                        body.push("sub.f32 %f_dg, %f_gend, %f_gi;".into());
                        body.push(format!("{ex2} %f_dg, %f_dg;"));
                    } else {
                        body.push("mov.f32 %f_dg, 0f3F800000;".into());
                    }
                    &["%f_dg"][..]
                };
                if gated {
                    body.push("shl.b32 %r_soff, %r_lr, 2;".into());
                    body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
                    body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                }
                if documents {
                    emit_last_document(body, "%p_doc", "%r_lr");
                }
                for scale in scales {
                    if gated {
                        body.push(format!("mul.f32 {scale}, {scale}, %f_gi;"));
                    }
                    if documents {
                        body.push(format!("selp.f32 {scale}, {scale}, 0f00000000, %p_doc;"));
                    }
                }
                body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
                emit_tile_addr(body, core_matrix, "%r_k_addr", "%r_lr", "%r_lcb", dk_pad * 2);
                body.push("ld.shared.v2.b32 {%r_pk0, %r_pk1}, [%r_saddr];".into());
                for (pair, &[low, high]) in QUAD.as_chunks::<2>().0.iter().enumerate() {
                    body.push(format!("mov.b32 {{%h0, %h1}}, %r_pk{pair};"));
                    emit_unpack_16_to_f32(body, low, dtype);
                    body.push("mov.b16 %h0, %h1;".into());
                    emit_unpack_16_to_f32(body, high, dtype);
                }
                for (value, scale) in QUAD.into_iter().zip(scales.iter().cycle()) {
                    body.push(format!("mul.f32 {value}, {value}, {scale};"));
                }
                emit_pack_quad(body, QUAD, dtype);
                body.push("st.shared.v2.b32 [%r_saddr], {%r_pk0, %r_pk1};".into());
            });
        }
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());

        // 4. `H += K_dec^T V_new` in tiles of 64 keys by at most 64 values.
        for stripe in 0..(dk_pad / 64) {
            let d0 = stripe * 64;
            let keys = slice_byte_offset(d0, dk_pad * 2, true, core_matrix);
            let mut off = 0;
            while off < bv {
                let n = (bv - off).min(64);
                let values = slice_byte_offset(off, bv * 2, true, core_matrix);
                let at = format!("HU{stripe}_{off}");
                emit_rec_bwd_tc_mma_ss(
                    body, family, SLICE, dtype, n, c, "%r_k_addr", keys, dk_pad * 2, true, "%r_u_addr", values,
                    bv * 2, true, false, false, &at,
                );
                emit_drain_tc_to_smem_f32(body, family, n, "%r_hf_addr", d0, off, bv, SmemAccumMode::Add, &at);
                body.push("bar.sync 0;".into());
                off += n;
            }
        }
        if held > 0 {
            // 5. A storing document's last chunk leaves its final in its held slot (`%r_fstore`, read at the chunk's
            //    start), which a later document of the row enters.
            body.push("setp.ne.u32 %p_left, %r_fstore, 0;".into());
            body.push("@!%p_left bra L_SLOT_LEFT;".into());
            if independent {
                body.push(format!("add.u32 %r_fheld, {chunk}, {};", given + 1));
            } else {
                body.push(format!("add.u32 %r_fheld, %r_fstore, {given};"));
            }
            emit_slot_block(body, spec, (hv, dk, dv), "%r_fheld", slot_tables, "%rd_voff4");
            emit_state_rows(body, (dk, bv), "HW", |body| emit_slot_element(body, dv));
            body.push("bar.sync 0;".into());
            body.push("L_SLOT_LEFT:".into());
        }
        if spec.requested_chunks > 0 {
            body.push("L_CHUNK_SKIP:".into());
        }
    };
    let ring = StepRing {
        stages: plan.stages, stage_stride: layout.stage_bytes,
        steps: if independent { "%r_steps" } else { "%r_NC" }, smem: "%r_ring",
        refills: spec.refills(plan.stages),
    };
    emit_shared_ring(&mut body, ring, Copies::CpAsync { tensor_cores: core_matrix }, "L_CHUNK_END", &load, &step, &|_| {});
    body.push("L_CHUNK_END:".into());
    emit_tmem_release(&mut body, plan.tmem_columns);
    if req.has_state_out {
        if independent {
            body.push("setp.ne.u32 %p_done, %r_stop, %r_NC;".into());
            body.push("@%p_done bra L_EXIT;".into());
        }
        body.push("add.u64 %rd_hf, %rd_hf, %rd_h_bh;".into());
        emit_state_rows(&mut body, (dk, bv), "HF", |body| emit_block_element(body, "%rd_hf", dv));
    }
    emit_exit(&mut body, req.uses_pdl);

    let preds = [
        "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_lrow_ok", "%p_acc", "%p_wait", "%p_kdone", "%p_wrap",
        "%p_cp_done", "%p_cp_row", "%p_rowok",
    ];
    let u32s = [
        "%r_B", "%r_b", "%r_h", "%r_hk",
        "%r_begin", "%r_stop", "%r_steps", "%r_chunk",
        "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_voff", "%r_valid", "%r_valid_ld",
        "%r_last_ld", "%r_lr_src", "%r_g_word", "%r_smem_base", "%r_g_addr", "%r_k_addr", "%r_w_addr", "%r_u_addr",
        "%r_hf_addr", "%r_h16_addr", "%r_b_addr", "%r_bar_mma", "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow",
        "%r_tmp", "%r_grp",
        "%r_clane", "%r_c2", "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol",
        "%r_lm_atrow", "%r_lm_atcol", "%r_i", "%r_lr", "%r_lc", "%r_lcb", "%r_dr", "%r_dc", "%r_idx", "%r_soff",
        "%r_saddr", "%r_cvt", "%r_load_dst", "%r_cp", "%r_src_sz", "%r_ring", "%r_kidx", "%r_par", "%r_stage",
        "%r_sbase", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db", "%r_ar", "%r_ac",
        "%r_br", "%r_ld",
    ];
    let u64s = [
        "%rd_k", "%rd_w", "%rd_u", "%rd_g", "%rd_beta", "%rd_h0", "%rd_hf", "%rd_hc", "%rd_vn", "%rd_smem", "%rd_h_bh",
        "%rd_voff4", "%rd_u_v", "%rd_vn_v", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_load", "%rd_load_src", "%rd_cidx",
        "%rd_dst", "%rd_hc_c",
    ];
    let f32s = ["%f_tmp", "%f_old", "%f_gi", "%f_gend", "%f_dg"];
    let reg_decls = with_ring_registers(chunk_registers(&preds, &u32s, &u64s, &f32s));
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
    pub q_off: u32,
    pub k_off: u32,
    pub vn_off: u32,
    pub h_off: u32,
    pub s_off: u32,
    pub total_bytes: u32,
}

/// The layout of a chunk's output launch of `decay` over keys of `key_dim` and a block of `value_block` values.
pub fn derive_chunk_fwd_o_layout(
    decay: DecayKind,
    key_dim: u32,
    value_block: u32,
) -> Result<ChunkFwdOLayout, RecurrencePlanError> {
    let budget = RecurrencePlanError::SmemBudgetExceeded;
    let dk_pad = u64::from(checked_align_up(key_dim, 64).ok_or(budget)?);
    let piece = |bytes: u64| -> Result<u32, RecurrencePlanError> {
        u32::try_from(bytes).ok().and_then(|b| checked_align_up(b, 1024)).ok_or(budget)
    };
    let (c, bv) = (u64::from(CHUNK), u64::from(value_block));
    let g_bytes = match decay {
        DecayKind::None => 0,
        DecayKind::PerHead => piece(c * 4)?,
        DecayKind::PerKeyDim => piece(c * u64::from(key_dim) * 4)?,
    };
    let g_off = 1024;
    let q_off = g_off + g_bytes;
    let k_off = q_off.checked_add(piece(c * dk_pad * 2)?).ok_or(budget)?;
    let vn_off = k_off.checked_add(piece(c * dk_pad * 2)?).ok_or(budget)?;
    let h_off = vn_off.checked_add(piece(c * bv * 2)?).ok_or(budget)?;
    let s_off = h_off.checked_add(piece(dk_pad * bv * 2)?).ok_or(budget)?;
    let total_bytes = s_off.checked_add(piece(c * c * 2)?).ok_or(budget)?;
    Ok(ChunkFwdOLayout { g_off, q_off, k_off, vn_off, h_off, s_off, total_bytes })
}

/// Plans a chunk's output launch of `spec` (`ChunkStage::O`) against `facts`: a CTA a chunk of a head's block of
/// values, the widest block that fits.
fn plan_chunk_fwd_o_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdOLayout), RecurrencePlanError> {
    check_chunk_request(spec, facts, ChunkStage::O)?;
    let req = spec.req;
    let (bv, layout) = value_blocks(req)
        .find_map(|bv| {
            let layout = derive_chunk_fwd_o_layout(req.decay, req.key_dim, bv).ok()?;
            (layout.total_bytes <= facts.max_smem_bytes).then_some((bv, layout))
        })
        .ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let (dk, dv, hv, hk) = (req.key_dim, req.value_dim, req.num_heads, spec.key_heads());
    let io = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    // Its output in the tokens' dtype, or fp32 whatever theirs where its caller reads it wide
    // (`ChunkRecurrenceBwdSpec::wide`).
    let narrow = token_operand(io, hv, dv);
    let output = if spec.wide {
        FormalBufferSpec { dtype_mask: dtype_bit(BufferDType::F32), same_dtype_as_arg: None, ..narrow }
    } else {
        narrow
    };
    let mut params = ["p_q", "p_k", "p_v_new", "p_h_chunks"].map(pointer).to_vec();
    let mut arg_specs = vec![
        leading_operand(io, hk, dk),
        token_operand(io, hk, dk),
        token_operand(io, hv, dv),
        chunk_states(spec, dv),
    ];
    if let Some(g) = decay_operand(req.decay, hv, dk) {
        params.push(pointer("p_g"));
        arg_specs.push(g);
    }
    if spec.own {
        params.push(pointer("p_own"));
        arg_specs.push(head_keys(hv, dk));
    }
    push_chunk_table(spec, &mut params, &mut arg_specs);
    params.push(pointer("p_out"));
    let launch = ChunkLaunch {
        shape: format!("_bv{bv}{}{}", if spec.wide { "_wide" } else { "" }, if spec.own { "_own" } else { "" }),
        params,
        arg_specs,
        ret_specs: vec![output],
        grid_rules: [chunk_grid(spec), value_head_rows(hv), GridDimRule::Fixed(dv / bv)],
        value_block: bv,
        stages: 1,
        smem_bytes: layout.total_bytes,
        // A per-key score is computed on the threads. Otherwise the score product spans the whole chunk.
        tile_n: if req.decay == DecayKind::PerKeyDim { bv.min(SLICE_COLUMNS) } else { CHUNK },
    };
    Ok((planned_chunk_launch(spec, facts, ChunkStage::O, launch)?, layout))
}

/// Plans a chunk's output launch under explicit [`NvidiaTargetFacts`] without emitting PTX.
pub fn plan_recurrence_chunk_fwd_o_with_facts(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_chunk_fwd_o_internal(spec, facts).map(|(planned, _)| planned)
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
    let (planned, layout) = plan_chunk_fwd_o_internal(spec, facts)?;
    let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let core_matrix = is_bw || matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let (c, dk, dv, bv) = (CHUNK, req.key_dim, req.value_dim, plan.value_block);
    let (hv, hk) = (req.num_heads, spec.key_heads());
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = "ex2.approx.ftz.f32";
    let decays = !matches!(req.decay, DecayKind::None);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);

    let mut body = Vec::with_capacity(1024);
    body.push("// Stage 4 chunked forward output: O = (Q 2^g) H_c + (Q K^T 2^(g_i - g_j), causal) V_new".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [("%rd_q", "p_q"), ("%rd_k", "p_k"), ("%rd_vn", "p_v_new"), ("%rd_hc", "p_h_chunks"), ("%rd_out", "p_out")] {
        emit_load_global_ptr(&mut body, reg, param);
    }
    if decays {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
    }
    if spec.own {
        emit_load_global_ptr(&mut body, "%rd_own", "p_own");
    }
    emit_batch_rows(&mut body, hv);
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    emit_chunk_count(&mut body, spec, c);
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_t0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_w0, %r_warp, 0;".into(),
        "mov.u32 %r_cidx, %ctaid.x;".into(),
        "mov.u32 %r_bh, %ctaid.y;".into(),
        "mov.u32 %r_tmp, %ctaid.z;".into(),
        format!("mul.lo.u32 %r_voff, %r_tmp, {bv};"),
        "setp.ge.u32 %p_oob, %r_bh, %r_BH;".into(),
        "@%p_oob bra L_EXIT;".into(),
        "setp.ge.u32 %p_oob, %r_cidx, %r_NC;".into(),
        "@%p_oob bra L_EXIT;".into(),
    ]);
    // The output's elements: the tokens' dtype's, or fp32 where its caller reads it wide.
    let out_bytes: u32 = if spec.wide { 4 } else { 2 };
    let mut columns = vec![("%rd_q", "%r_hk", dk * 2), ("%rd_k", "%r_hk", dk * 2), ("%rd_vn", "%r_h", dv * 2)];
    columns.push(("%rd_out", "%r_h", dv * out_bytes));
    if decays {
        columns.push(("%rd_g", "%r_h", if by_key { dk * 4 } else { 4 }));
    }
    if spec.own {
        // A value head's row of the own write's weights, `[Hv, Dk]` (no token's: the same at every one).
        columns.push(("%rd_own", "%r_h", dk * 4));
    }
    emit_heads(&mut body, spec, &columns);
    emit_launch_chunk(&mut body, spec, c, "%rd_row");
    body.extend([
        "mov.u64 %rd_smem, smem_cfwd;".into(),
        "cvt.u32.u64 %r_smem_base, %rd_smem;".into(),
    ]);
    for (reg, off) in [
        ("%r_g_addr", layout.g_off),
        ("%r_q_addr", layout.q_off),
        ("%r_k_addr", layout.k_off),
        ("%r_vn_addr", layout.vn_off),
        ("%r_h16_addr", layout.h_off),
        ("%r_s_addr", layout.s_off),
    ] {
        body.push(format!("add.u32 {reg}, %r_smem_base, {off};"));
    }
    emit_lane_setup(&mut body, plan.tmem_columns);

    // 1. The chunk's exponents (a tail's past its last token its last one's), queries, keys and `V_new`'s block (a
    //    tail's rows zero), and its entering state's block in the tokens' dtype (rows past the keys zero).
    if matches!(req.decay, DecayKind::PerHead) {
        body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
        body.push("@!%p_in bra L_G_DONE;".into());
        body.push("min.u32 %r_lr, %r_tid, %r_last;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_lr;".into());
        body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", u64::from(hv) * 4));
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_tid, 2;".into());
        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push("L_G_DONE:".into());
    }
    if by_key {
        emit_key_exponents(&mut body, c, dk, token_stride(hv, dk), "GK");
    }
    body.push("mul.wide.u32 %rd_tmp, %r_voff, 2;".into());
    body.push("add.u64 %rd_vn_v, %rd_vn, %rd_tmp;".into());
    body.push(format!("mul.wide.u32 %rd_tmp, %r_voff, {out_bytes};"));
    body.push("add.u64 %rd_out_v, %rd_out, %rd_tmp;".into());
    stage_tokens(&mut body, core_matrix, "%rd_q", "%r_q_addr", (dk, dk_pad), hk * dk, "Q");
    stage_tokens(&mut body, core_matrix, "%rd_k", "%r_k_addr", (dk, dk_pad), hk * dk, "K");
    stage_tokens(&mut body, core_matrix, "%rd_vn_v", "%r_vn_addr", (bv, bv), hv * dv, "VN");
    body.push("mul.wide.u32 %rd_tmp, %r_bh, %r_NC;".into());
    body.push("cvt.u64.u32 %rd_off, %r_cidx;".into());
    body.push("add.u64 %rd_tmp, %rd_tmp, %rd_off;".into());
    body.push(format!("mul.lo.u64 %rd_src, %rd_tmp, {};", dk * dv * 4));
    body.push("add.u64 %rd_src, %rd_src, %rd_hc;".into());
    body.push("mul.wide.u32 %rd_tmp, %r_voff, 4;".into());
    body.push("add.u64 %rd_src, %rd_src, %rd_tmp;".into());
    emit_stage_tile(
        &mut body, Staged::Wide(dtype), "%rd_src", "%r_h16_addr", (dk_pad, &dk.to_string()), (bv, bv), dv,
        core_matrix, THREADS, "H",
    );
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 2. The causal scores `S[i, j] = sum_d Q[i, d] K[j, d] 2^(g[i(, d)] - g[j(, d)])`, `j <= i`, in the tokens'
    //    dtype: a head's decay (or none) a factor of the tensor cores' product, a key dimension's by the threads; a
    //    pair of two of a packed chunk's documents none (`first`, the register holding the first row of `row`'s
    //    document, `emit_document_first_row`).
    let readout = spec.readout;
    let documents = documents_within(spec);
    let score = |body: &mut Vec<String>, value: &str, row: &str, column: &str, first: &str| {
        if decays && !by_key {
            emit_query_exponent(body, readout, "%f_gi", "%r_g_addr", row, None, ("%r_soff", "%r_saddr"));
            body.push(format!("shl.b32 %r_soff, {column}, 2;"));
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_gj, [%r_saddr];".into());
            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push(format!("mul.f32 {value}, {value}, %f_dg;"));
        }
        emit_readout_mask(body, readout, "%p_in", column, row);
        if documents {
            body.push(format!("setp.ge.u32 %p_doc, {column}, {first};"));
            body.push("and.pred %p_in, %p_in, %p_doc;".into());
        }
        body.push(format!("selp.f32 {value}, {value}, 0f00000000, %p_in;"));
        emit_pack_f32_to_16(body, value, dtype);
        body.push(format!("shl.b32 %r_lcb, {column}, 1;"));
        emit_tile_addr(body, core_matrix, "%r_s_addr", row, "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
    };
    if by_key {
        emit_each_element(&mut body, c, c, THREADS, "SK", |body| {
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            emit_readout_mask(body, readout, "%p_oob_s", "%r_lc", "%r_lr");
            body.push("@!%p_oob_s bra L_SK_ST;".into());
            body.push("mov.u32 %r_d, 0;".into());
            body.push("L_SK_D:".into());
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dk};"));
            body.push("@%p_ddone bra L_SK_ST;".into());
            body.push("shl.b32 %r_dcb, %r_d, 1;".into());
            for (base, row, value) in [("%r_q_addr", "%r_lr", "%f_qv"), ("%r_k_addr", "%r_lc", "%f_kv")] {
                emit_tile_addr(body, core_matrix, base, row, "%r_dcb", dk_pad * 2);
                body.push("ld.shared.b16 %h0, [%r_saddr];".into());
                emit_unpack_16_to_f32(body, value, dtype);
            }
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
            body.push("bra L_SK_D;".into());
            body.push("L_SK_ST:".into());
            if documents {
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
            }
            score(body, "%f_sum", "%r_lr", "%r_lc", "%r_dfirst");
        });
    } else {
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, c, dk_pad, "%r_q_addr", 0, dk_pad * 2, false, "%r_k_addr", 0,
            dk_pad * 2, false, false, false, "O_QK",
        );
        if is_bw {
            if documents {
                emit_document_first_row(&mut body, "%r_dfirst", "%r_lrow");
            }
            for c8 in 0..(c / 8) {
                body.push(format!("add.u32 %r_tcol, %r_tmem_row, {};", c8 * 8));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_c0,%f_c1,%f_c2,%f_c3,%f_c4,%f_c5,%f_c6,%f_c7}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                if c8 + 1 == c / 8 {
                    emit_tmem_barrier(&mut body, 1);
                }
                body.push(format!("@!%p_lrow_ok bra L_SB_{c8};"));
                for j in 0..8u32 {
                    body.push(format!("mov.u32 %r_dc, {};", c8 * 8 + j));
                    score(&mut body, &format!("%f_c{j}"), "%r_lrow", "%r_dc", "%r_dfirst");
                }
                body.push(format!("L_SB_{c8}:"));
            }
        } else {
            if documents {
                emit_document_first_row(&mut body, "%r_dfirst", "%r_row0");
                emit_document_first_row(&mut body, "%r_dfirst1", "%r_row1");
            }
            for g in 0..(c / 8) {
                for (ri, row, first) in [(0u32, "%r_row0", "%r_dfirst"), (1u32, "%r_row1", "%r_dfirst1")] {
                    for d in 0..2u32 {
                        body.push(format!("add.u32 %r_dc, %r_c2, {};", g * 8 + d));
                        score(&mut body, &format!("%f_c{}", g * 4 + ri * 2 + d), row, "%r_dc", first);
                    }
                }
            }
        }
    }
    // 2b. Each token's own write weighed (`ChunkRecurrenceBwdSpec::own`, RWKV6's bonus): the diagonal a readout
    //     before the update leaves empty, `S[i, i] = sum_d Q[i, d] own[d] K[i, d]` undecayed, in the tokens'
    //     dtype as every score, once every warp has written its scores (a tail's rows zero, as its queries).
    if spec.own {
        body.push("bar.sync 0;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
        body.push("@!%p_in bra L_OWN_DONE;".into());
        body.push("mov.f32 %f_sum, 0f00000000;".into());
        body.push("mov.u32 %r_d, 0;".into());
        body.push("L_OWN_D:".into());
        body.push("shl.b32 %r_dcb, %r_d, 1;".into());
        for (base, value) in [("%r_q_addr", "%f_qv"), ("%r_k_addr", "%f_kv")] {
            emit_tile_addr(&mut body, core_matrix, base, "%r_tid", "%r_dcb", dk_pad * 2);
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(&mut body, value, dtype);
        }
        body.push("mul.wide.u32 %rd_off, %r_d, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_own, %rd_off;".into());
        body.push("ld.global.f32 %f_own, [%rd_ptr];".into());
        body.push("mul.f32 %f_tmp, %f_qv, %f_own;".into());
        body.push("fma.rn.f32 %f_sum, %f_tmp, %f_kv, %f_sum;".into());
        body.push("add.u32 %r_d, %r_d, 1;".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dk};"));
        body.push("@!%p_ddone bra L_OWN_D;".into());
        emit_pack_f32_to_16(&mut body, "%f_sum", dtype);
        body.push("shl.b32 %r_lcb, %r_tid, 1;".into());
        emit_tile_addr(&mut body, core_matrix, "%r_s_addr", "%r_tid", "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
        body.push("L_OWN_DONE:".into());
    }
    // 3. The queries in place to `Q[i] 2^g[i(, d)]` (the readout's exponent), which meet the entering state, once
    //    every warp has read them for the scores: a packed chunk's past its first document zero, the entering
    //    state its first document's.
    body.push("bar.sync 0;".into());
    if decays || documents {
        emit_each_element(&mut body, c, dk, THREADS, "QD", |body| {
            if decays {
                let key = by_key.then_some(("%r_lc", dk));
                emit_query_exponent(body, readout, "%f_gi", "%r_g_addr", "%r_lr", key, ("%r_idx", "%r_saddr"));
                body.push(format!("{ex2} %f_dg, %f_gi;"));
            } else {
                body.push("mov.f32 %f_dg, 0f3F800000;".into());
            }
            if documents {
                emit_first_document(body, "%p_doc", "%r_lr");
                body.push("selp.f32 %f_dg, %f_dg, 0f00000000, %p_doc;".into());
            }
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, "%r_q_addr", "%r_lr", "%r_lcb", dk_pad * 2);
            body.push("ld.shared.b16 %h0, [%r_saddr];".into());
            emit_unpack_16_to_f32(body, "%f_qv", dtype);
            body.push("mul.f32 %f_qv, %f_qv, %f_dg;".into());
            emit_pack_f32_to_16(body, "%f_qv", dtype);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        });
    }
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 4. `O = (Q 2^g) H_c + S V_new` a slice of values at a time, both products accumulating together.
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", token_stride(hv, dv) * u64::from(out_bytes)));
    body.push("add.u64 %rd_dst, %rd_dst, %rd_out_v;".into());
    let mut off = 0;
    while off < bv {
        let n = (bv - off).min(64);
        let values = slice_byte_offset(off, bv * 2, true, core_matrix);
        let at = format!("O{off}");
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, n, dk_pad, "%r_q_addr", 0, dk_pad * 2, false, "%r_h16_addr", values,
            bv * 2, true, false, true, &format!("{at}_INTER"),
        );
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, n, c, "%r_s_addr", 0, c * 2, false, "%r_vn_addr", values, bv * 2, true,
            true, false, &format!("{at}_INTRA"),
        );
        emit_store_product(&mut body, family, dtype, n, off, dv, token_stride(hv, dv), &at, spec.wide);
        body.push("bar.sync 0;".into());
        off += n;
    }
    emit_tmem_release(&mut body, plan.tmem_columns);
    emit_exit(&mut body, req.uses_pdl);

    let preds = [
        "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone", "%p_lrow_ok", "%p_acc", "%p_wait",
        "%p_rowok",
    ];
    let u32s = [
        "%r_B", "%r_b", "%r_h", "%r_hk",
        "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_cidx", "%r_voff", "%r_valid", "%r_last",
        "%r_smem_base", "%r_g_addr", "%r_q_addr", "%r_k_addr", "%r_vn_addr", "%r_h16_addr", "%r_s_addr", "%r_bar_mma",
        "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_turn", "%r_tmp", "%r_grp", "%r_clane", "%r_c2", "%r_row0",
        "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_i",
        "%r_d", "%r_lr", "%r_lc", "%r_lcb", "%r_dcb", "%r_dr", "%r_dc", "%r_idx", "%r_soff", "%r_saddr", "%r_cvt",
        "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db", "%r_ar", "%r_ac", "%r_br",
        "%r_ld",
    ];
    let u64s = [
        "%rd_q", "%rd_k", "%rd_vn", "%rd_hc", "%rd_out", "%rd_g", "%rd_smem", "%rd_row", "%rd_tmp", "%rd_off",
        "%rd_ptr", "%rd_src", "%rd_dst", "%rd_vn_v", "%rd_out_v", "%rd_own",
    ];
    let f32s = ["%f_tmp", "%f_old", "%f_sum", "%f_qv", "%f_kv", "%f_gi", "%f_gj", "%f_dg", "%f_own"];
    let reg_decls = chunk_registers(&preds, &u32s, &u64s, &f32s);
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
/// The scaled keys retire after `dW (K 2^g)^T`. Their storage then holds `T` beside `dT`, `X` and `dS` in turn.
/// The values retire after `dU V^T`. Their space holds the second product. Keywise exponents use
/// both value tiles before the values arrive and again after the value gradient leaves.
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
    let budget = RecurrencePlanError::SmemBudgetExceeded;
    let dk_pad = u64::from(checked_align_up(key_dim, 64).ok_or(budget)?);
    let piece = |bytes: u64| -> Result<u32, RecurrencePlanError> {
        u32::try_from(bytes).ok().and_then(|b| checked_align_up(b, 1024)).ok_or(budget)
    };
    let (c, dv) = (u64::from(CHUNK), u64::from(value_dim));
    let mut at = 1024u32;
    let mut next = |bytes: u64| -> Result<u32, RecurrencePlanError> {
        let off = at;
        at = at.checked_add(piece(bytes)?).ok_or(budget)?;
        Ok(off)
    };
    let vecs_off = next(c * 4 * 4)?;
    let r_off = if reads { next(c * dk_pad * 2)? } else { 0 };
    let k_off = next(c * dk_pad * 2)?;
    // `K 2^g`, then two adjacent inverse-sized matrices.
    let tile = u64::from(piece(c * c * 2)?);
    let kg_off = next((c * dk_pad * 2).max(2 * tile))?;
    let (d16_off, s16_off) = (kg_off, kg_off);
    let t_off = kg_off + u32::try_from(tile).map_err(|_| budget)?;
    // The values, then the second product, then the scaled inverse.
    let dw_off = next(c * dk_pad * 2)?;
    let v_bytes = piece((c * dv * 2).max(c * c * 4))?;
    let values = u64::from(v_bytes) + c * dv * 2;
    let by_key = matches!(decay, DecayKind::PerKeyDim);
    let exponents = if by_key { c * u64::from(key_dim) * 4 } else { 0 };
    let v_off = next(values.max(exponents))?;
    let du_off = v_off + v_bytes;
    let gk_off = if by_key { v_off } else { 0 };
    let f2_off = v_off;
    let ts_off = if by_key { t_off } else { f2_off };
    let f1_off = next(c * c * 4)?;
    let total_bytes = at;
    Ok(ChunkWuBwdLayout {
        vecs_off, gk_off, r_off, k_off, kg_off, v_off, dw_off, du_off, t_off, ts_off, d16_off, s16_off, f1_off,
        f2_off, total_bytes,
    })
}

/// Plans a chunk's WY backward of `spec` (`ChunkStage::WuBwd`) against `facts`.
fn plan_chunk_wu_bwd_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkWuBwdLayout), RecurrencePlanError> {
    check_chunk_request(spec, facts, ChunkStage::WuBwd)?;
    let req = spec.req;
    let layout = derive_chunk_wu_bwd_layout(req.decay, req.key_dim, req.value_dim, spec.reads)?;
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
    let launch = ChunkLaunch {
        shape: String::new(),
        params,
        arg_specs,
        ret_specs,
        grid_rules: [chunk_grid(spec), value_head_rows(hv), GridDimRule::Fixed(1)],
        value_block: dv,
        stages: 1,
        smem_bytes: layout.total_bytes,
        tile_n: 64,
    };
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
/// A key dimension's decay sits inside the keys' sums, which no tensor core forms: `M`'s decayed Gram and the
/// keys' gradient through `M` (`dS` against each pair's own `2^(g_i,d - g_j,d)`, a later token's exponent never
/// above an earlier one's) run on the threads, as the WY launch's own Gram does, and `dK`'s part through `KB`
/// meets each key dimension's `2^g` after the tensor cores' `(T diag(beta))^T dW`.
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
    let plan = planned.launch_plan.ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let core_matrix = is_bw || matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let (c, dk, dv, hv, hk) = (CHUNK, req.key_dim, req.value_dim, req.num_heads, spec.key_heads());
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = "ex2.approx.ftz.f32";
    let by_head = matches!(req.decay, DecayKind::PerHead);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);
    let decays = by_head || by_key;
    // The Gram's rows and `W`'s keys: a correction's reads of its own (`spec.reads`), else the keys; their tile and
    // its offset.
    let (rows_addr, rows_off) =
        if spec.reads { ("%r_r_addr", layout.r_off) } else { ("%r_k_addr", layout.k_off) };
    // `ln 2`, the exponents' base-2 chain.
    let ln2 = format!("0f{:08x}", std::f32::consts::LN_2.to_bits());
    let (g_vec, b_vec, db_vec, dg_vec) = (0, c * 4, 2 * c * 4, 3 * c * 4);

    let mut body = Vec::with_capacity(1400);
    body.push("// Stage 4 chunked WY backward: dT, dM = -tril(T^T dT T^T), dK, dV, dbeta, dg (zero atomics)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [
        ("%rd_k", "p_k"), ("%rd_v", "p_v"), ("%rd_beta", "p_beta"), ("%rd_a", "p_a"), ("%rd_dw", "p_dw"),
        ("%rd_du", "p_du"), ("%rd_dk", "p_dk"), ("%rd_dv", "p_dv"), ("%rd_dbeta", "p_dbeta"),
    ] {
        emit_load_global_ptr(&mut body, reg, param);
    }
    if decays {
        emit_load_global_ptr(&mut body, "%rd_g", "p_g");
        emit_load_global_ptr(&mut body, "%rd_dg", "p_dg");
    }
    if spec.reads {
        emit_load_global_ptr(&mut body, "%rd_r", "p_r");
        emit_load_global_ptr(&mut body, "%rd_dr", "p_dr");
    }
    emit_batch_rows(&mut body, hv);
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    emit_chunk_count(&mut body, spec, c);
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_t0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_w0, %r_warp, 0;".into(),
        "mov.u32 %r_cidx, %ctaid.x;".into(),
        "mov.u32 %r_bh, %ctaid.y;".into(),
        "setp.ge.u32 %p_oob, %r_bh, %r_BH;".into(),
        "@%p_oob bra L_EXIT;".into(),
        "setp.ge.u32 %p_oob, %r_cidx, %r_NC;".into(),
        "@%p_oob bra L_EXIT;".into(),
    ]);
    let mut columns = vec![("%rd_k", "%r_hk", dk * 2), ("%rd_v", "%r_h", dv * 2), ("%rd_beta", "%r_h", 4)];
    columns.extend([("%rd_a", "%r_h", c * 2), ("%rd_dw", "%r_h", dk * 2), ("%rd_du", "%r_h", dv * 2)]);
    columns.extend([("%rd_dk", "%r_h", dk * 2), ("%rd_dv", "%r_h", dv * 2), ("%rd_dbeta", "%r_h", 4)]);
    if decays {
        let g_bytes = if by_key { dk * 4 } else { 4 };
        columns.extend([("%rd_g", "%r_h", g_bytes), ("%rd_dg", "%r_h", g_bytes)]);
    }
    if spec.reads {
        columns.extend([("%rd_r", "%r_hk", dk * 2), ("%rd_dr", "%r_h", dk * 2)]);
    }
    emit_heads(&mut body, spec, &columns);
    emit_launch_chunk(&mut body, spec, c, "%rd_row");
    body.extend([
        "mov.u64 %rd_smem, smem_cfwd;".into(),
        "cvt.u32.u64 %r_smem_base, %rd_smem;".into(),
    ]);
    for (reg, off) in [
        ("%r_vec_addr", layout.vecs_off), ("%r_k_addr", layout.k_off), ("%r_kg_addr", layout.kg_off),
        ("%r_v_addr", layout.v_off), ("%r_dw_addr", layout.dw_off), ("%r_du_addr", layout.du_off),
        ("%r_t_addr", layout.t_off), ("%r_ts_addr", layout.ts_off), ("%r_d16_addr", layout.d16_off),
        ("%r_s16_addr", layout.s16_off), ("%r_f1_addr", layout.f1_off), ("%r_f2_addr", layout.f2_off),
        ("%r_g_addr", layout.gk_off), ("%r_r_addr", layout.r_off),
    ] {
        body.push(format!("add.u32 {reg}, %r_smem_base, {off};"));
    }
    emit_lane_setup(&mut body, plan.tmem_columns);
    // Key dimension `d`'s exponent of token `row` (`F32 [C, Dk]` at `%r_g_addr`) into `exponent`.
    let key_exponent = |body: &mut Vec<String>, row: &str, d: &str, exponent: &str| {
        body.push(format!("mad.lo.u32 %r_idx, {row}, {dk}, {d};"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
        body.push(format!("ld.shared.f32 {exponent}, [%r_saddr];"));
    };
    // Key dimension `d` of token `row` of a `[C, Dk_pad]` tile (`tile`: the keys', the reads') into `value`.
    let tile_key = |body: &mut Vec<String>, tile: &str, row: &str, d: &str, value: &str| {
        body.push(format!("shl.b32 %r_lcb, {d}, 1;"));
        emit_tile_addr(body, core_matrix, tile, row, "%r_lcb", dk_pad * 2);
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(body, value, dtype);
    };
    // A token's entry of a `[C]` vector (`off` its byte offset in the vectors' piece) at `%r_saddr`.
    let vec_at = |body: &mut Vec<String>, off: u32, token: &str| {
        body.push(format!("shl.b32 %r_soff, {token}, 2;"));
        body.push("add.u32 %r_saddr, %r_vec_addr, %r_soff;".into());
        if off > 0 {
            body.push(format!("add.u32 %r_saddr, %r_saddr, {off};"));
        }
    };
    // Element `(row, col)` of a `[C, C]` f32 product at `%r_saddr`.
    let product_at = |body: &mut Vec<String>, base: &str, row: &str, col: &str| {
        body.push(format!("mad.lo.u32 %r_idx, {row}, {c}, {col};"));
        body.push("shl.b32 %r_soff, %r_idx, 2;".into());
        body.push(format!("add.u32 %r_saddr, {base}, %r_soff;"));
    };
    // Element `(row, col)` of a `[C, C]` 16-bit tile into `value`.
    let tile_value = |body: &mut Vec<String>, base: &str, row: &str, col: &str, value: &str| {
        body.push(format!("shl.b32 %r_lcb, {col}, 1;"));
        emit_tile_addr(body, core_matrix, base, row, "%r_lcb", c * 2);
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        emit_unpack_16_to_f32(body, value, dtype);
    };

    // 1. The chunk's exponents (a tail's past its last token its last one's) and write gates (a tail's zero), and
    //    the gradients' sums zeroed; then its keys, `K 2^g`, values, `dW` and `dU` (a tail's rows zero) and
    //    both products zeroed.
    body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
    body.push("@!%p_in bra L_VEC_DONE;".into());
    body.push("min.u32 %r_lr, %r_tid, %r_last;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_lr;".into());
    body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", u64::from(hv) * 4));
    if by_head {
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        vec_at(&mut body, g_vec, "%r_tid");
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
    body.push("setp.lt.u32 %p_rowok, %r_tid, %r_valid;".into());
    body.push("mov.f32 %f_tmp, 0f00000000;".into());
    body.push("@%p_rowok ld.global.f32 %f_tmp, [%rd_ptr];".into());
    vec_at(&mut body, b_vec, "%r_tid");
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    for off in [db_vec, dg_vec] {
        vec_at(&mut body, off, "%r_tid");
        body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
    }
    body.push("L_VEC_DONE:".into());
    if by_key {
        emit_key_exponents(&mut body, c, dk, token_stride(hv, dk), "GK");
    }
    // The first product zeroed; the second shares the values' bytes, zeroed once they are read (`DT`).
    emit_each_element(&mut body, c, c, THREADS, "FZ", |body| {
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_f1_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
    });
    body.push("bar.sync 0;".into());
    stage_tokens(&mut body, core_matrix, "%rd_k", "%r_k_addr", (dk, dk_pad), hk * dk, "K");
    if spec.reads {
        stage_tokens(&mut body, core_matrix, "%rd_r", "%r_r_addr", (dk, dk_pad), hk * dk, "R");
    }
    stage_tokens(&mut body, core_matrix, "%rd_dw", "%r_dw_addr", (dk, dk_pad), hv * dk, "DW");
    body.push("bar.sync 0;".into());
    let documents = documents_within(spec);
    emit_each_element(&mut body, c, dk_pad, THREADS, "KG", |body| {
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        if documents {
            // The forward's W is zero after the first document, so those gradients reach nothing.
            emit_first_document(body, "%p_doc", "%r_lr");
            emit_tile_addr(body, core_matrix, "%r_dw_addr", "%r_lr", "%r_lcb", dk_pad * 2);
            body.push("@!%p_doc mov.b16 %h0, 0;".into());
            body.push("@!%p_doc st.shared.b16 [%r_saddr], %h0;".into());
        }
        emit_tile_addr(body, core_matrix, rows_addr, "%r_lr", "%r_lcb", dk_pad * 2);
        body.push("ld.shared.b16 %h0, [%r_saddr];".into());
        // `K 2^g`, the keys `W`'s gradient meets (a padded column's key zero, its exponent the last column's).
        body.push("mov.u32 %r_aptr, %r_saddr;".into());
        if decays {
            emit_unpack_16_to_f32(body, "%f_kv", dtype);
            if by_key {
                body.push(format!("min.u32 %r_d, %r_lc, {};", dk - 1));
                key_exponent(body, "%r_lr", "%r_d", "%f_gi");
            } else {
                vec_at(body, g_vec, "%r_lr");
                body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
            }
            body.push(format!("{ex2} %f_dg, %f_gi;"));
            body.push("mul.f32 %f_kv, %f_kv, %f_dg;".into());
            emit_pack_f32_to_16(body, "%f_kv", dtype);
        }
        body.push(format!("sub.u32 %r_aptr, %r_aptr, {rows_off};"));
        body.push(format!("add.u32 %r_aptr, %r_aptr, {};", layout.kg_off));
        body.push("st.shared.b16 [%r_aptr], %h0;".into());
    });
    // Key scaling has consumed the exponents. V and dU use this storage through the value gradient.
    if by_key {
        body.push("bar.sync 0;".into());
    }
    stage_tokens(&mut body, core_matrix, "%rd_v", "%r_v_addr", (dv, dv), hv * dv, "V");
    stage_tokens(&mut body, core_matrix, "%rd_du", "%r_du_addr", (dv, dv), hv * dv, "DU");
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // A column sum `sum_j T[j, i] P[j, i]` (`j >= i`, `T` lower) of `T .* F1` for each token `i < C` into `%f_sum`.
    let column_sum = |body: &mut Vec<String>, tag: &str| {
        body.push("mov.f32 %f_sum, 0f00000000;".into());
        body.push("mov.u32 %r_d, %r_tid;".into());
        body.push(format!("L_CS_{tag}:"));
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {c};"));
        body.push(format!("@%p_ddone bra L_CSE_{tag};"));
        tile_value(body, "%r_t_addr", "%r_d", "%r_tid", "%f_qv");
        product_at(body, "%r_f1_addr", "%r_d", "%r_tid");
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_sum, %f_qv, %f_kv, %f_sum;".into());
        body.push("add.u32 %r_d, %r_d, 1;".into());
        body.push(format!("bra L_CS_{tag};"));
        body.push(format!("L_CSE_{tag}:"));
    };

    // 2. `F1 = dW (K 2^g)^T`: the exponents' gradient through `KB`, `ln 2 beta_i sum_j T[j, i] F1[j, i]`.
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, dtype, c, dk_pad, "%r_dw_addr", 0, dk_pad * 2, false, "%r_kg_addr", 0, dk_pad * 2,
        false, false, false, "WB_DTK",
    );
    emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f1_addr", 0, 0, c, SmemAccumMode::Add, "WB_DTK");
    body.push("bar.sync 0;".into());
    // All warps have consumed the scaled keys. Their storage now holds the inverse
    // and its gradient beside one another.
    stage_tokens(&mut body, core_matrix, "%rd_a", "%r_t_addr", (c, c), hv * c, "T");
    body.push("bar.sync 0;".into());
    if by_head {
        body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
        body.push("@!%p_in bra L_DGK_DONE;".into());
        column_sum(&mut body, "DGK");
        vec_at(&mut body, b_vec, "%r_tid");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("mul.f32 %f_sum, %f_sum, %f_tmp;".into());
        body.push(format!("mul.f32 %f_sum, %f_sum, {ln2};"));
        vec_at(&mut body, dg_vec, "%r_tid");
        body.push("st.shared.f32 [%r_saddr], %f_sum;".into());
        body.push("L_DGK_DONE:".into());
        body.push("bar.sync 0;".into());
    }

    // 3. `F1 += dU V^T`, `dT'`: the write gates' gradient through `KB` and `VB`, `sum_j T[j, i] F1[j, i]`; then
    //    `dT = tril(F1 diag(beta), -1)` in the tokens' dtype, a pair of two of a packed chunk's documents none (`T`
    //    each document's block), so `X`, `dM` and `dS` after it each document's block.
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, dtype, c, dv, "%r_du_addr", 0, dv * 2, false, "%r_v_addr", 0, dv * 2, false, false,
        false, "WB_DTV",
    );
    emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f1_addr", 0, 0, c, SmemAccumMode::Add, "WB_DTV");
    body.push("bar.sync 0;".into());
    body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
    body.push("@!%p_in bra L_DB_DONE;".into());
    column_sum(&mut body, "DB");
    vec_at(&mut body, db_vec, "%r_tid");
    body.push("st.shared.f32 [%r_saddr], %f_sum;".into());
    body.push("L_DB_DONE:".into());
    // `T`'s columns scaled by `beta_c 2^g_c` (`decayed`) or `beta_c`, in the tokens' dtype.
    let scaled_t = |body: &mut Vec<String>, decayed: bool, dst: &str, tag: &str| {
        emit_each_element(body, c, c, THREADS, tag, |body| {
            tile_value(body, "%r_t_addr", "%r_lr", "%r_lc", "%f_tmp");
            vec_at(body, b_vec, "%r_lc");
            body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
            body.push("mul.f32 %f_tmp, %f_tmp, %f_kv;".into());
            if decayed {
                vec_at(body, g_vec, "%r_lc");
                body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                body.push(format!("{ex2} %f_dg, %f_gi;"));
                body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
            }
            emit_pack_f32_to_16(body, "%f_tmp", dtype);
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, dst, "%r_lr", "%r_lcb", c * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        });
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
    };
    // The value adjoint uses the same scaled inverse as the key adjoint unless a head
    // decay enters the latter. With keywise decay, finish dV before storing exponents again.
    let value_gradient = |body: &mut Vec<String>, tile: &str| {
        body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", token_stride(hv, dv) * 2));
        body.push("add.u64 %rd_dst, %rd_dst, %rd_dv;".into());
        let mut off = 0;
        while off < dv {
            let n = (dv - off).min(64);
            let values = slice_byte_offset(off, dv * 2, true, core_matrix);
            let at = format!("DV{off}");
            emit_rec_bwd_tc_mma_ss(
                body, family, SLICE, dtype, n, c, tile, 0, c * 2, true, "%r_du_addr", values, dv * 2, true,
                false, false, &at,
            );
            emit_store_product(body, family, dtype, n, off, dv, token_stride(hv, dv), &at, false);
            body.push("bar.sync 0;".into());
            off += n;
        }
    };
    if by_key {
        scaled_t(&mut body, false, "%r_f2_addr", "TSV");
        value_gradient(&mut body, "%r_f2_addr");
    }
    emit_each_element(&mut body, c, c, THREADS, "DT", |body| {
        // The values read (`dU V^T` drained), the second product they share bytes with zeroed for `X`.
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_f2_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
        product_at(body, "%r_f1_addr", "%r_lr", "%r_lc");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        vec_at(body, b_vec, "%r_lc");
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("mul.f32 %f_tmp, %f_tmp, %f_kv;".into());
        body.push("setp.lt.u32 %p_in, %r_lc, %r_lr;".into());
        if documents {
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            body.push("setp.ge.u32 %p_doc, %r_lc, %r_dfirst;".into());
            body.push("and.pred %p_in, %p_in, %p_doc;".into());
        }
        body.push("selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_in;".into());
        emit_pack_f32_to_16(body, "%f_tmp", dtype);
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        emit_tile_addr(body, core_matrix, "%r_d16_addr", "%r_lr", "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
    });
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 4. `X = dT T^T` into `F2`, then in the tokens' dtype in `dT`'s place, and `F1` zeroed for `T^T X`.
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, dtype, c, c, "%r_d16_addr", 0, c * 2, false, "%r_t_addr", 0, c * 2, false, false,
        false, "WB_X",
    );
    emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f2_addr", 0, 0, c, SmemAccumMode::Add, "WB_X");
    body.push("bar.sync 0;".into());
    emit_each_element(&mut body, c, c, THREADS, "XP", |body| {
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_f2_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
        body.push("add.u32 %r_saddr, %r_f1_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
        emit_pack_f32_to_16(body, "%f_tmp", dtype);
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        emit_tile_addr(body, core_matrix, "%r_d16_addr", "%r_lr", "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
    });
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 5. `F1 = T^T X` (`dM` its negated strict lower part) and `F2 = K K^T`, the keys' Gram matrix: a key
    //    dimension's decay each pair's own inside the keys' sum, `F2[i, j] = sum_d K[i, d] K[j, d] 2^(g[i, d] -
    //    g[j, d])` below the diagonal (`j < i`, the exponent's difference at most zero), on the threads.
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, dtype, c, c, "%r_t_addr", 0, c * 2, true, "%r_d16_addr", 0, c * 2, true, false,
        false, "WB_TX",
    );
    emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f1_addr", 0, 0, c, SmemAccumMode::Add, "WB_TX");
    body.push("bar.sync 0;".into());
    if by_key {
        // X and dV have retired. Replace both value tiles with the cumulative exponents.
        emit_key_exponents(&mut body, c, dk, token_stride(hv, dk), "GK_GRAM");
        body.push("bar.sync 0;".into());
        emit_key_gram(&mut body, spec, c, dk, dk_pad, core_matrix, dtype, rows_addr, Gram::Adjoint { beta: b_vec });
    } else {
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, c, dk_pad, rows_addr, 0, dk_pad * 2, false, "%r_k_addr", 0,
            dk_pad * 2, false, false, false, "WB_G",
        );
        emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f2_addr", 0, 0, c, SmemAccumMode::Add, "WB_G");
    }
    body.push("bar.sync 0;".into());

    // `P[i, j] = dM[i, j] G[i, j] 2^(g_i - g_j)` into `%f_tmp` and the pair's exponent's power into `%f_dg` (one
    // where a key dimension's decay sits in `G` itself).
    let pair = |body: &mut Vec<String>, row: &str, col: &str| {
        product_at(body, "%r_f1_addr", row, col);
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push("neg.f32 %f_qv, %f_qv;".into());
        product_at(body, "%r_f2_addr", row, col);
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("mul.f32 %f_tmp, %f_qv, %f_kv;".into());
        body.push("mov.f32 %f_dg, 0f3f800000;".into());
        if by_head {
            vec_at(body, g_vec, row);
            body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
            vec_at(body, g_vec, col);
            body.push("ld.shared.f32 %f_gj, [%r_saddr];".into());
            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
        }
    };
    // 6. A row a thread: the write gate's gradient through `M`, `sum_j P[i, j]`, the exponent's `ln 2 beta_i sum_j
    //    P[i, j]`, and `dS[i, j] = dM[i, j] beta_i 2^(g_i - g_j)` (`j < i`, else zero) in the tokens' dtype.
    body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
    body.push("@!%p_in bra L_ROW_DONE;".into());
    // dM is already zero between documents. Never scale that zero by another document's decay.
    if documents && by_head {
        emit_document_first_row(&mut body, "%r_dfirst", "%r_tid");
    }
    vec_at(&mut body, b_vec, "%r_tid");
    body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
    body.push("mov.f32 %f_sum, 0f00000000;".into());
    body.push("mov.u32 %r_d, 0;".into());
    body.push("L_ROW:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {c};"));
    body.push("@%p_ddone bra L_ROW_E;".into());
    if by_key {
        // The pair's beta contribution sits in F1. Its dS was written by the same lane.
        product_at(&mut body, "%r_f1_addr", "%r_tid", "%r_d");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("add.f32 %f_sum, %f_sum, %f_tmp;".into());
    } else {
        body.push("mov.f32 %f_tmp, 0f00000000;".into());
        body.push("mov.f32 %f_qv, 0f00000000;".into());
        body.push("setp.ge.u32 %p_oob_s, %r_d, %r_tid;".into());
        if documents && by_head {
            body.push("setp.lt.u32 %p_doc, %r_d, %r_dfirst;".into());
            body.push("or.pred %p_oob_s, %p_oob_s, %p_doc;".into());
        }
        body.push("@%p_oob_s bra L_ROW_S;".into());
        pair(&mut body, "%r_tid", "%r_d");
        body.push("add.f32 %f_sum, %f_sum, %f_tmp;".into());
        body.push("mul.f32 %f_qv, %f_qv, %f_old;".into());
        body.push("mul.f32 %f_qv, %f_qv, %f_dg;".into());
        body.push("L_ROW_S:".into());
        emit_pack_f32_to_16(&mut body, "%f_qv", dtype);
        body.push("shl.b32 %r_lcb, %r_d, 1;".into());
        emit_tile_addr(&mut body, core_matrix, "%r_s16_addr", "%r_tid", "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
    }
    body.push("add.u32 %r_d, %r_d, 1;".into());
    body.push("bra L_ROW;".into());
    body.push("L_ROW_E:".into());
    vec_at(&mut body, db_vec, "%r_tid");
    body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
    body.push("add.f32 %f_tmp, %f_tmp, %f_sum;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    if by_head {
        vec_at(&mut body, dg_vec, "%r_tid");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("mul.f32 %f_sum, %f_sum, %f_old;".into());
        body.push(format!("fma.rn.f32 %f_tmp, %f_sum, {ln2}, %f_tmp;"));
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push("L_ROW_DONE:".into());
    body.push("bar.sync 0;".into());
    // 7. A column a thread: the exponent's gradient through `M`'s later tokens, `-ln 2 sum_{i > j} beta_i P[i, j]`.
    if by_head {
        body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
        body.push("@!%p_in bra L_COL_DONE;".into());
        body.push("mov.f32 %f_sum, 0f00000000;".into());
        body.push("add.u32 %r_d, %r_tid, 1;".into());
        let end = if documents {
            emit_document_end_row(&mut body, "%r_dend", "%r_tid");
            "%r_dend".to_string()
        } else {
            c.to_string()
        };
        body.push("L_COL:".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {end};"));
        body.push("@%p_ddone bra L_COL_E;".into());
        pair(&mut body, "%r_d", "%r_tid");
        vec_at(&mut body, b_vec, "%r_d");
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_sum, %f_tmp, %f_kv, %f_sum;".into());
        body.push("add.u32 %r_d, %r_d, 1;".into());
        body.push("bra L_COL;".into());
        body.push("L_COL_E:".into());
        vec_at(&mut body, dg_vec, "%r_tid");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push(format!("mul.f32 %f_sum, %f_sum, {ln2};"));
        body.push("sub.f32 %f_tmp, %f_tmp, %f_sum;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push("L_COL_DONE:".into());
        // No column may still be reading F2 when the scaled inverse replaces it.
        body.push("bar.sync 0;".into());
    }

    // 8. `dK = (T diag(beta 2^g))^T dW + dS K + dS^T K` a slice of keys at a time, the three products together; a key
    //    dimension's decay `(T diag(beta))^T dW` on the tensor cores and the rest on the threads
    //    (`keys_through_m`), with the exponents' gradient.
    scaled_t(&mut body, by_head, "%r_ts_addr", "TSK");
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", token_stride(hv, dk) * 2));
    body.push("add.u64 %rd_dst, %rd_dst, %rd_dk;".into());
    if by_key {
        body.push(format!("mul.lo.u64 %rd_gdst, %rd_row, {};", token_stride(hv, dk) * 4));
        body.push("add.u64 %rd_gdst, %rd_gdst, %rd_dg;".into());
    }
    if spec.reads {
        body.push(format!("mul.lo.u64 %rd_rdst, %rd_row, {};", token_stride(hv, dk) * 2));
        body.push("add.u64 %rd_rdst, %rd_rdst, %rd_dr;".into());
        body.push("mov.u64 %rd_kdst, %rd_dst;".into());
    }
    // Key dimension `off + lc` of token `lr` (`emit_each_element`'s) of a slice of `n` keys whose `(T
    // diag(beta))^T dW` lies in `F1` (`[C, n]`): the reads' side `P 2^g_i + sum_{j < i} dS[i, j] K[j] 2^(g_i -
    // g_j)` and the keys' `sum_{r > i} dS[r, i] R[r] 2^(g_r - g_i)` (each exponent's difference at most zero), the
    // reads' and keys' gradients (their sum the keys' where the reads are the keys), and the exponent's `ln 2 (R[i]
    // reads' side - K[i] keys' side)`, stored where the token is the chunk's.
    let keys_through_m = |body: &mut Vec<String>, off: u32, n: u32| {
        let tag = format!("KM{off}");
        emit_each_element(body, c, n, THREADS, &tag, |body| {
            body.push(format!("add.u32 %r_kd, %r_lc, {off};"));
            body.push(format!("setp.ge.u32 %p_oob_s, %r_kd, {dk};"));
            body.push(format!("@%p_oob_s bra L_{tag}_N;"));
            key_exponent(body, "%r_lr", "%r_kd", "%f_gi");
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_f1_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push(format!("{ex2} %f_dg, %f_gi;"));
            body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
            body.push("mov.f32 %f_row, 0f00000000;".into());
            body.push("mov.f32 %f_col, 0f00000000;".into());
            let end = emit_key_range(body, documents, "%r_lr");
            body.push(format!("L_{tag}_J:"));
            body.push(format!("setp.ge.u32 %p_ddone, %r_j, {end};"));
            body.push(format!("@%p_ddone bra L_{tag}_JE;"));
            body.push("setp.eq.u32 %p_oob_s, %r_j, %r_lr;".into());
            body.push(format!("@%p_oob_s bra L_{tag}_JN;"));
            key_exponent(body, "%r_j", "%r_kd", "%f_gj");
            body.push("setp.lt.u32 %p_oob_s, %r_j, %r_lr;".into());
            body.push(format!("@!%p_oob_s bra L_{tag}_C;"));
            tile_key(body, "%r_k_addr", "%r_j", "%r_kd", "%f_kv");
            tile_value(body, "%r_s16_addr", "%r_lr", "%r_j", "%f_s");
            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push("mul.f32 %f_s, %f_s, %f_kv;".into());
            body.push("fma.rn.f32 %f_row, %f_s, %f_dg, %f_row;".into());
            body.push(format!("bra L_{tag}_JN;"));
            body.push(format!("L_{tag}_C:"));
            tile_key(body, rows_addr, "%r_j", "%r_kd", "%f_kv");
            tile_value(body, "%r_s16_addr", "%r_j", "%r_lr", "%f_s");
            body.push("sub.f32 %f_dg, %f_gj, %f_gi;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push("mul.f32 %f_s, %f_s, %f_kv;".into());
            body.push("fma.rn.f32 %f_col, %f_s, %f_dg, %f_col;".into());
            body.push(format!("L_{tag}_JN:"));
            body.push("add.u32 %r_j, %r_j, 1;".into());
            body.push(format!("bra L_{tag}_J;"));
            body.push(format!("L_{tag}_JE:"));
            body.push("setp.ge.u32 %p_oob_s, %r_lr, %r_valid;".into());
            body.push(format!("@%p_oob_s bra L_{tag}_N;"));
            // `dG = ln 2 (R[i] reads' side - K[i] keys' side)`, then the reads' and keys' gradients.
            body.push("add.f32 %f_tmp, %f_tmp, %f_row;".into());
            tile_key(body, rows_addr, "%r_lr", "%r_kd", "%f_qv");
            tile_key(body, "%r_k_addr", "%r_lr", "%r_kd", "%f_kv");
            body.push("mul.f32 %f_s, %f_kv, %f_col;".into());
            body.push("neg.f32 %f_s, %f_s;".into());
            body.push("fma.rn.f32 %f_s, %f_qv, %f_tmp, %f_s;".into());
            body.push(format!("mul.f32 %f_s, %f_s, {ln2};"));
            emit_row_address(body, "%rd_gdst", "%r_lr", token_stride(hv, dk) * 4, Column::Of("%r_kd"), 4);
            body.push("st.global.f32 [%rd_ptr], %f_s;".into());
            if spec.reads {
                emit_pack_f32_to_16(body, "%f_tmp", dtype);
                emit_row_address(body, "%rd_rdst", "%r_lr", token_stride(hv, dk) * 2, Column::Of("%r_kd"), 2);
                body.push("st.global.b16 [%rd_ptr], %h0;".into());
                body.push("mov.f32 %f_tmp, %f_col;".into());
            } else {
                body.push("add.f32 %f_tmp, %f_tmp, %f_col;".into());
            }
            emit_pack_f32_to_16(body, "%f_tmp", dtype);
            emit_row_address(body, "%rd_dst", "%r_lr", token_stride(hv, dk) * 2, Column::Of("%r_kd"), 2);
            body.push("st.global.b16 [%rd_ptr], %h0;".into());
            body.push(format!("L_{tag}_N:"));
        });
    };
    let mut off = 0;
    while off < dk_pad {
        let n = (dk_pad - off).min(64);
        let keys = slice_byte_offset(off, dk_pad * 2, true, core_matrix);
        let at = format!("DK{off}");
        if by_key {
            // `F1 = (T diag(beta))^T dW` over the slice's keys, `[C, n]`, from zero.
            emit_each_element(&mut body, c, n, THREADS, &format!("{at}Z"), |body| {
                body.push("shl.b32 %r_soff, %r_i, 2;".into());
                body.push("add.u32 %r_saddr, %r_f1_addr, %r_soff;".into());
                body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
            });
            body.push("bar.sync 0;".into());
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, dtype, n, c, "%r_ts_addr", 0, c * 2, true, "%r_dw_addr", keys, dk_pad * 2,
                true, false, false, &at,
            );
            emit_drain_tc_to_smem_f32(&mut body, family, n, "%r_f1_addr", 0, 0, n, SmemAccumMode::Add, &at);
            body.push("bar.sync 0;".into());
            keys_through_m(&mut body, off, n);
            body.push("bar.sync 0;".into());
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
        for &(a, a_mn, b, accumulate, continues, part) in products {
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, dtype, n, c, a, 0, c * 2, a_mn, b, keys, dk_pad * 2, true, accumulate,
                continues, &format!("{at}_{part}"),
            );
            if spec.reads && part != "W" {
                let (dst, side) = if part == "S" { ("%rd_rdst", "R") } else { ("%rd_kdst", "K") };
                body.push(format!("mov.u64 %rd_dst, {dst};"));
                emit_store_product(&mut body, family, dtype, n, off, dk, token_stride(hv, dk), &format!("{at}{side}"), false);
                body.push("bar.sync 0;".into());
            }
        }
        if !spec.reads {
            emit_store_product(&mut body, family, dtype, n, off, dk, token_stride(hv, dk), &at, false);
            body.push("bar.sync 0;".into());
        }
        off += n;
    }

    // Keywise dV was stored before reusing its shared memory for the exponent tile.
    if !by_key {
        if by_head {
            scaled_t(&mut body, false, "%r_ts_addr", "TSV");
        }
        value_gradient(&mut body, "%r_ts_addr");
    }

    // 10. The write gates' and exponents' gradients of the chunk's tokens.
    body.push("setp.lt.u32 %p_rowok, %r_tid, %r_valid;".into());
    body.push("@!%p_rowok bra L_VOUT_DONE;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_tid;".into());
    body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_off, {};", u64::from(hv) * 4));
    // A key dimension's exponents' gradient stored with its keys' (step 8).
    let outputs: &[(u32, &str)] = if by_head { &[(db_vec, "%rd_dbeta"), (dg_vec, "%rd_dg")] } else { &[(db_vec, "%rd_dbeta")] };
    for &(off, dst) in outputs {
        vec_at(&mut body, off, "%r_tid");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push(format!("add.u64 %rd_ptr, {dst}, %rd_off;"));
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
    }
    body.push("L_VOUT_DONE:".into());
    emit_tmem_release(&mut body, plan.tmem_columns);
    emit_exit(&mut body, req.uses_pdl);

    let preds = [
        "%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone", "%p_lrow_ok", "%p_acc", "%p_wait",
        "%p_rowok",
    ];
    let u32s = [
        "%r_B", "%r_b", "%r_h", "%r_hk",
        "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_cidx", "%r_valid", "%r_last",
        "%r_smem_base", "%r_vec_addr", "%r_k_addr", "%r_kg_addr", "%r_v_addr", "%r_dw_addr", "%r_du_addr", "%r_t_addr",
        "%r_ts_addr", "%r_d16_addr", "%r_s16_addr", "%r_f1_addr", "%r_f2_addr", "%r_bar_mma", "%r_taddr",
        "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_turn", "%r_tmp", "%r_grp", "%r_clane", "%r_c2", "%r_row0", "%r_row1",
        "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_i", "%r_d", "%r_lr",
        "%r_lc", "%r_lcb", "%r_dr", "%r_dc", "%r_idx", "%r_soff", "%r_saddr", "%r_aptr", "%r_cvt", "%r_cm_rg",
        "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db", "%r_ar", "%r_ac", "%r_br", "%r_ld",
        "%r_g_addr", "%r_r_addr", "%r_kd", "%r_j", "%r_dcb",
    ];
    let u64s = [
        "%rd_k", "%rd_v", "%rd_beta", "%rd_g", "%rd_a", "%rd_dw", "%rd_du", "%rd_dk", "%rd_dv", "%rd_dbeta", "%rd_dg",
        "%rd_smem", "%rd_row", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_src", "%rd_dst", "%rd_gdst", "%rd_r", "%rd_dr",
        "%rd_rdst", "%rd_kdst",
    ];
    let f32s = ["%f_tmp", "%f_old", "%f_sum", "%f_qv", "%f_kv", "%f_gi", "%f_gj", "%f_dg", "%f_row", "%f_col", "%f_s"];
    let reg_decls = chunk_registers(&preds, &u32s, &u64s, &f32s);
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
        ParamVal, bf16_bytes, f32_bytes, read_bf16s, read_f32s, run_ptx_grid, run_ptx_grid_3d,
    };
    use crate::codegen::recurrence::chunk_bwd::{
        ChunkReadout, emit_recurrence_chunk_bwd_dq_dh_ptx, emit_recurrence_chunk_bwd_wy_key_ptx,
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

    fn wu_spec(sm: TargetSm, decay: DecayKind, seq_len: u32, key_dim: u32, value_dim: u32) -> ChunkRecurrenceBwdSpec {
        ChunkRecurrenceBwdSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            requested_key_heads: KEY_HEADS as u32,
            requested_chunks: 0,
            reads: false,
            slots: ChunkSlots::NONE,
            gated: false,
            readout: ChunkReadout::After,
            wide: false,
            own: false,
            req: RecurrencePlanRequest {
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
            },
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
                    &params,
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
        // With whole waves of heads, a split cannot expose any more value work on this device.
        linear.req.batch = facts.multiprocessors;
        let (planned, layout) = plan_chunk_fwd_h_internal(linear, facts).unwrap();
        let plan = planned.launch_plan.unwrap();
        assert_eq!((plan.value_block, plan.stages, layout.total_bytes), (128, 1, 99 * 1024));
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
            let GridDimRule::Fixed(blocks) = emitted.formal_abi.grid_rules[1] else { panic!("value grid") };
            (blocks, facts.max_smem_bytes / emitted.smem_bytes)
        };
        // A sparse grid keeps full tensor-core slices. A busier grid fits two independent
        // warpgroups on each SM, each with the next chunk's loads in flight.
        assert_eq!(run(1, facts.multiprocessors), (2, 1));
        assert_eq!(run(16, facts.multiprocessors), (4, 2));
        assert_eq!(run(1, 32), (4, 2));
        let mut narrow = spec;
        narrow.target_sm = TargetSm::Sm103a;
        narrow.req.requested_value_block = 32;
        let state = emit_recurrence_chunk_fwd_h_ptx(narrow).unwrap();
        assert_eq!(state.tmem_columns, 32);
        narrow.req.kind = RecurrenceKernelKind::ChunkOutput;
        narrow.req.has_state_in = false;
        narrow.req.has_state_out = false;
        narrow.req.decay = DecayKind::PerKeyDim;
        let output = emit_recurrence_chunk_fwd_o_ptx(narrow).unwrap();
        assert_eq!(output.tmem_columns, state.tmem_columns);
        // A single entry in a packed table fixes the number of steps even though the token
        // count is a launch parameter. Only the current chunk will occupy the ring.
        spec.req.seq_len = 40;
        spec.requested_chunks = 1;
        spec.req.requested_value_block = 64;
        let emitted = emit_recurrence_chunk_fwd_h_ptx_with_facts(spec, facts).unwrap();
        let current = derive_chunk_fwd_h_layout(spec.req.decay, true, false, 128, 64, 1).unwrap();
        assert_eq!(emitted.smem_bytes, current.total_bytes);

        spec.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        spec.req.has_state_in = false;
        let reverse = emit_recurrence_chunk_bwd_dq_dh_ptx(spec).unwrap();
        let current = crate::codegen::recurrence::derive_chunk_bwd_smem_layout(
            false, spec.req.decay, true, CHUNK, spec.req.key_dim, spec.req.requested_value_block,
        ).unwrap();
        assert_eq!(reverse.smem_bytes, current.total_bytes);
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
                let ran = run_ptx_grid(&wu.ptx_text, [chunks as u32, heads as u32], wu.threads_per_block, wu.smem_bytes, &params, buffers);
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
                        let mut vn = vec![0.0f64; n * dv];
                        for i in 0..n {
                            for e in 0..dv {
                                let wh: f64 = (0..dk).map(|d| f64::from(w[(h * t + start + i) * dk + d]) * bf16(hs[d * dv + e])).sum();
                                vn[i * dv + e] = bf16(f64::from(u[(h * t + start + i) * dv + e]) - wh);
                                want_vn[(h * t + start + i) * dv + e] = vn[i * dv + e];
                            }
                        }
                        let last = start + n - 1;
                        for d in 0..dk {
                            let fall = exponent(h, last, d);
                            for e in 0..dv {
                                let update: f64 = (0..n)
                                    .filter(|&i| writes(chunk, i, n))
                                    .map(|i| bf16(f64::from(k[(h * t + start + i) * dk + d]) * (fall - exponent(h, start + i, d)).exp2()) * vn[i * dv + e])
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
                        let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[1] else {
                            panic!("a head's value blocks")
                        };
                        let (threads, smem) = (kernel.threads_per_block, kernel.smem_bytes);
                        let ran = run_ptx_grid(&kernel.ptx_text, [heads as u32, blocks], threads, smem, &params, buffers);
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

                    let kernel = emit_recurrence_chunk_fwd_h_ptx(tabled(h_spec(sm, decay, t as u32, dk as u32, dv as u32)))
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
                    let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[1] else { panic!("a head's value blocks") };
                    let ran = run_ptx_grid(&kernel.ptx_text, [heads as u32, blocks], kernel.threads_per_block, kernel.smem_bytes, &params, buffers);
                    for (name, got, want) in [
                        ("H_c", read_f32s(&ran.buffers[at]), &want_hc),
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
                                let at = slot_at(b, document_of(b, chunk) as usize, documents, head);
                                hs.iter_mut().zip(&entries[at..at + dk * dv]).for_each(|(x, &e)| *x += f64::from(e));
                            }
                        } else if !forked && reset {
                            hs.iter_mut().for_each(|x| *x = 0.0);
                        }
                        want_hc[(h * table_chunks + chunk) * dk * dv..][..dk * dv].copy_from_slice(&hs);
                        let mut vn = vec![0.0f64; n * dv];
                        let token = |i: usize| h * t + start + i;
                        for i in 0..n {
                            for e in 0..dv {
                                let wh: f64 =
                                    (0..dk).map(|d| f64::from(w[token(i) * dk + d]) * bf16(hs[d * dv + e])).sum();
                                vn[i * dv + e] = bf16(f64::from(u[token(i) * dv + e]) - wh);
                                want_vn[token(i) * dv + e] = vn[i * dv + e];
                            }
                        }
                        let fall = f64::from(g[token(n - 1)]);
                        for d in 0..dk {
                            for e in 0..dv {
                                let update: f64 = (0..n)
                                    .map(|i| {
                                        let kept = (fall - f64::from(g[token(i)])).exp2();
                                        bf16(f64::from(k[token(i) * dk + d]) * kept) * vn[i * dv + e]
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
                        names.push("p_entries");
                        buffers.push(f32_bytes(&entries));
                    }
                }
                let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[if independent { 2 } else { 1 }] else {
                    panic!("a head's value blocks")
                };
                let grid = if independent { [table_chunks as u32, heads as u32, blocks] } else { [heads as u32, blocks, 1] };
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
    /// coordinates W selects, one in a partial key stripe. Both value slices use that stripe.
    #[test]
    fn the_keywise_carry_reuses_the_score_tile_for_every_value_slice() {
        let (t, dk, dv) = (70usize, 80usize, 128usize);
        let mut spec = wu_spec(TargetSm::Sm90a, DecayKind::PerKeyDim, t as u32, dk as u32, dv as u32);
        spec.req.kind = RecurrenceKernelKind::ChunkBwdDqDh;
        spec.req.has_state_out = true;
        spec.req.requested_value_block = dv as u32;
        let mut k = vec![0.0; BATCH * KEY_HEADS * t * dk];
        let mut w = vec![0.0; ROWS * t * dk];
        for token in [0, t - 1] {
            for row in k.chunks_mut(t * dk) {
                row[token * dk] = 1.0;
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
        let names = ["p_q", "p_k", "p_do", "p_w", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"];
        let buffers = vec![
            vec![0; k.len() * 2], bf16_bytes(&tokens(&k, KEY_HEADS, t, dk)), vec![0; ROWS * t * dv * 2],
            bf16_bytes(&tokens(&w, HEADS, t, dk)), vec![0; w.len() * 4], f32_bytes(&exit),
            vec![0; exit.len() * 8], vec![0; exit.len() * 4], vec![0; ROWS * t * dv * 2],
        ];
        let kernel = emit_recurrence_chunk_bwd_dq_dh_ptx(spec).unwrap();
        let walked = launch(&kernel, [ROWS as u32, 1, 1], &names, buffers, t);
        for head in exit.chunks_mut(dk * dv) {
            for j in 0..dv {
                head[dv + j] = -2.0 * head[j];
                head[(dk - 1) * dv + j] = head[j];
            }
        }
        assert_eq!(read_f32s(&walked[7]), exit);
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
        let state = |seed| f32_bytes(&draw(ROWS * chunks * d * d, seed));
        let key = |seed| narrow(BATCH * KEY_HEADS * t * d, seed);
        let value = |seed| narrow(tokens * d, seed);
        let names = ["p_q", "p_k", "p_v_new", "p_do", "p_h_chunks", "p_dh_chunks", "p_dv_new", "p_g",
                     "p_dq", "p_dk", "p_dw", "p_dg"];
        for decay in [DecayKind::PerHead, DecayKind::PerKeyDim] {
            let mut spec = wu_spec(TargetSm::Sm86, decay, t as u32, d as u32, d as u32);
            // All six training launches must fit together at this shape.
            let stage = |kind| ChunkRecurrenceBwdSpec { req: RecurrencePlanRequest { kind, ..spec.req }, ..spec };
            emit_recurrence_chunk_fwd_wu_ptx(stage(ChunkIntra)).unwrap();
            emit_recurrence_chunk_fwd_h_ptx(stage(ChunkState)).unwrap();
            emit_recurrence_chunk_fwd_o_ptx(stage(ChunkOutput)).unwrap();
            emit_recurrence_chunk_bwd_dq_dh_ptx(stage(ChunkBwdDqDh)).unwrap();
            emit_recurrence_chunk_wu_bwd_ptx(stage(ChunkIntra)).unwrap();
            spec.req.kind = ChunkBwdWyKey;
            let gates = if decay == DecayKind::PerHead { 1 } else { d };
            if gates == d {
                spec.req.requested_value_block = 64;
            }
            let g = (0..tokens * gates).map(|i| {
                let row = i / gates / HEADS % t % CHUNK as usize;
                -(((row + 1) * (1 + i % gates % 7)) as f32) / 128.0
            }).collect::<Vec<_>>();
            let run = |sm| {
                let case = ChunkRecurrenceBwdSpec { target_sm: sm, ..spec };
                let kernel = emit_recurrence_chunk_bwd_wy_key_ptx(case).unwrap();
                let values = vec![
                    key(11), key(13), value(17), value(19), state(23), state(29), value(31), f32_bytes(&g),
                    vec![0xff; tokens * d * 2], vec![0xff; tokens * d * 2], vec![0xff; tokens * d * 2],
                    vec![0xff; tokens * gates * 4],
                ];
                launch(&kernel, [chunks as u32, ROWS as u32, 1], &names, values, t).split_off(8)
            };
            let striped = run(TargetSm::Sm86);
            let whole = run(TargetSm::Sm90a);
            for ((actual, expected), name) in striped.iter().zip(&whole).zip(&names[8..]) {
                let read = if *name == "p_dg" { read_f32s } else { read_bf16s };
                let first = read(actual).into_iter().zip(read(expected)).position(|(a, b)| !a.is_finite() || a != b);
                assert_eq!(first, None, "{decay:?} {name} first different or unwritten element");
            }
        }
    }

    /// Runs `kernel` over `grid` with `params` naming `buffers` in order and the batch and token counts, returning its
    /// buffers.
    fn launch(kernel: &GeneratedKernel, grid: [u32; 3], names: &[&str], buffers: Vec<Vec<u8>>, t: usize)
              -> Vec<Vec<u8>> {
        let mut params: Vec<(&str, ParamVal)> = names.iter().enumerate().map(|(index, &name)| (name, ParamVal::Buf(index))).collect();
        params.extend([("p_batch", ParamVal::U32(BATCH as u32)), ("p_seq", ParamVal::U32(t as u32))]);
        run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &params, buffers).buffers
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
            let laid_g = if per_token > 0 { f32_bytes(&tokens(&g, HEADS, t, per_token)) } else { Vec::new() };
            let gates: Vec<Vec<u8>> = if per_token > 0 { vec![laid_g] } else { Vec::new() };
            let named = |names: &[&'static str]| -> Vec<&'static str> {
                let mut all = names.to_vec();
                if per_token > 0 {
                    all.push("p_g");
                }
                all
            };
            // Its tokens in turn, then packed documents starting within its chunks (`DOCUMENTS`).
            for packed in [false, true] {
                let (table, masks) = layout_table(t, packed);
                let chunks = masks.len();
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
                let (laid_v, laid_beta) = (bf16_bytes(&tokens(&v, HEADS, t, dv)), f32_bytes(&tokens(&beta, HEADS, t, 1)));
                let mut buffers = vec![laid_k.clone(), laid_v, laid_beta];
                buffers.extend(gates.clone());
                let mut names = named(&["p_k", "p_v", "p_beta"]);
                tabled(&mut names, &mut buffers);
                buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
                names.extend(["p_w", "p_u", "p_a"]);
                let ran = launch(&wu, [chunks as u32, heads as u32, 1], &names, buffers, t);
                let (w, u) = (ran[ran.len() - 3].clone(), ran[ran.len() - 2].clone());
                let states = emit_recurrence_chunk_fwd_h_ptx(spec(RecurrenceKernelKind::ChunkState)).unwrap();
                let GridDimRule::Fixed(blocks) = states.formal_abi.grid_rules[1] else { panic!("a head's value blocks") };
                let mut buffers = vec![laid_k.clone(), w, u];
                buffers.extend(gates.clone());
                let mut names = named(&["p_k", "p_w", "p_u"]);
                tabled(&mut names, &mut buffers);
                buffers.extend([vec![0u8; heads * chunks * dk * dv * 4], vec![0u8; heads * t * dv * 2]]);
                names.extend(["p_h_chunks", "p_v_new"]);
                let ran = launch(&states, [heads as u32, blocks, 1], &names, buffers, t);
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
                        let run = |wide: bool, owned: bool| {
                            let mut output = spec(RecurrenceKernelKind::ChunkOutput);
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
                            let mut buffers = vec![laid_q.clone(), laid_k.clone(), vn_bytes.clone(), hc_bytes.clone()];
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
                        let out = run(false, false);
                        for (index, (&got, &want)) in out.iter().zip(want.iter()).enumerate() {
                            assert!(
                                (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                                "{sm:?} {decay:?} {readout:?} packed {packed} O[{index}] = {got}, float64 {want}"
                            );
                        }
                        // Its fp32 output, whose rounding to bf16 is the narrow one's every element.
                        if matches!(readout, ChunkReadout::After) {
                            let wide = run(true, false);
                            for (index, (&got, &narrow)) in wide.iter().zip(out.iter()).enumerate() {
                                assert_eq!(bf16(f64::from(got)) as f32, narrow, "{sm:?} {decay:?} wide O[{index}]");
                            }
                        }
                        // Before the update, each token's own write weighed in the diagonal it leaves empty,
                        // `(q_i^T diag(own) k_i) v_i`, undecayed, the score rounded to bf16 as every other.
                        if matches!(readout, ChunkReadout::Before) {
                            let owned = run(false, true);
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
            }
        }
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
        for (decay, per_token) in [(DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)] {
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
            let laid_g = f32_bytes(&tokens(&g, HEADS, t, per_token));
            // Its tokens in turn, then packed documents starting within its chunks (`DOCUMENTS`).
            for packed in [false, true] {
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
                let GridDimRule::Fixed(blocks) = states.formal_abi.grid_rules[1] else { panic!("a head's value blocks") };
                let (mut names, mut buffers) =
                    tabled(&["p_k", "p_u", "p_g"], vec![laid_k.clone(), laid_v.clone(), laid_g.clone()]);
                names.push("p_h_chunks");
                buffers.push(vec![0u8; heads * chunks * dk * dv * 4]);
                let ran = launch(&states, [heads as u32, blocks, 1], &names, buffers, t);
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
                        let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[1] else {
                            panic!("a head's value blocks")
                        };
                        let names = ["p_q", "p_k", "p_do", "p_g", "p_dh_final", "p_dh_chunks", "p_dh0", "p_dv_new"];
                        let buffers = vec![
                            laid_q.clone(),
                            laid_k.clone(),
                            laid_do.clone(),
                            laid_g.clone(),
                            f32_bytes(&dfinal),
                            f32_bytes(&vec![SENTINEL; heads * chunks * dk * dv]),
                            f32_bytes(&vec![SENTINEL; heads * dk * dv]),
                            vec![0u8; heads * t * dv * 2],
                        ];
                        let (names, buffers) = tabled(&names, buffers);
                        let walked = launch(&kernel, [heads as u32, blocks, 1], &names, buffers, t);
                        near(&format!("{label} dH_c"), &read_f32s(&walked[5]), &want_dhc, 2e-2);
                        near(&format!("{label} dH0"), &read_f32s(&walked[6]), &want_dh0, 2e-2);
                        near(&format!("{label} dV"), &head_rows(&read_bf16s(&walked[7]), HEADS, t, dv), &want_dv, 2e-2);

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
            }
        }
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
                // One fast head forgets eleven bits a token. Resetting the exponent at a document boundary
                // makes the ratio across the boundary overflow, though every ratio within a document is <= 1.
                if packed {
                    for d in 0..per_token {
                        let mut exponent = 0.0;
                        for i in 0..t {
                            if i % c == 0 || DOCUMENTS.contains(&i) {
                                exponent = 0.0;
                            }
                            exponent -= 11.0;
                            g[i * gw + d] = exponent;
                        }
                    }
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
}
