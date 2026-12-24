//! Stage 4 chunked recurrence forward emitters, one kernel a stage for every NVIDIA family (`tcgen05`+TMEM,
//! `wgmma`, `ldmatrix`+`mma.sync`), their contractions the backward's (`chunk_bwd::emit_rec_bwd_tc_mma_ss`):
//!
//! - **`emit_recurrence_chunk_fwd_wu_ptx[_with_facts]`:** a chunk's WY form of the delta rule, the template's
//!   weighted launch (fla's `chunk_scaled_dot_kkt`, `solve_tril` and `recompute_w_u` in one): its keys' Gram
//!   `A = tril(beta_i K_i K_j^T 2^(g_i - g_j), -1)`, the inverse `T = (I + A)^-1` by forward substitution, and
//!   `W = T (beta K 2^g)`, `U = T (beta V)`, each chunk a CTA, the last a masked tail.
//! - **`emit_recurrence_chunk_fwd_h_ptx[_with_facts]`:** the delta rule's state over the chunks in order, the
//!   template's states launch (fla's `chunk_gated_delta_rule_fwd_h`), the backward's `ChunkBwdDqDh` run forward: each
//!   chunk's entering state `H_c` kept, `V_new = U - W H_c`, then `H_{c+1} = 2^g_last H_c + (K 2^(g_last - g))^T
//!   V_new`, a CTA a head's block of values, the next chunk's operands copied while one is worked on.
//! - **`emit_recurrence_chunk_fwd_o_ptx[_with_facts]`:** a chunk's output, the template's output launch (fla's
//!   `chunk_fwd_o`): `O = (Q 2^g) H_c + (Q K^T 2^(g_i - g_j), causal) V_new`, both products accumulating together, a
//!   CTA a chunk of a head's block of values.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::gemm::epilogue::emit_tmem_barrier;
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxParam, PtxParamKind, PtxRegDecl, PtxType, SwizzleMode, align_up,
    checked_align_up, emit_tcgen05_local_row_map,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::prefetch::{Copies, StepRing, emit_shared_ring, insert_tmem_free, with_ring_registers};
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::chunk_bwd::{
    ChunkRecurrenceBwdSpec, SLICE, SmemAccumMode, Tail, decay_tag, emit_copy_rows, emit_core_matrix_addr,
    emit_drain_tc_to_smem_f32, emit_load_global_ptr, emit_non_bw_lane_setup, emit_pack_f32_to_16,
    emit_rec_bwd_tc_mma_ss, emit_unpack_16_to_f32, slice_byte_offset,
};
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, RecurrenceKernelKind, RecurrenceLaunchPlan, RecurrencePlanError,
};
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, finalize_planned_recurrence_kernel, legalize_recurrence_request,
};
use crate::codegen::rows::primitives::io_to_buffer_dtype;
use crate::codegen::tma::BufferDType;

/// The tokens of a chunk: the trained geometry's, a sequence's last chunk a tail of the rest.
const CHUNK: u32 = 64;

/// The threads of a CTA: four warps, two rows of 16 tokens each in `mma.sync`'s tiles.
const THREADS: u32 = 128;

/// The tensor-memory columns of one product's slice (`chunk_bwd::SLICE`, at most 64 columns).
const SLICE_COLUMNS: u32 = 64;

/// Shared memory of a chunk's WY launch (`emit_recurrence_chunk_fwd_wu_ptx`), each piece 1024-byte aligned after a
/// header holding the tensor-core barrier and the tensor-memory address: the chunk's exponents (`F32 [C]`, a key
/// dimension's `[C, Dk]`) and write gates (`F32 [C]`), its keys (`[C, Dk_pad]`, the tensor cores' layout) and values
/// (`[C, Dv]`), the Gram matrix and its inverse in place (`F32 [C, C]`), and the inverse in the tokens' dtype
/// (`[C, C]`), which the products read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkFwdWuLayout {
    pub g_off: u32,
    pub beta_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub a_off: u32,
    pub t_off: u32,
    pub total_bytes: u32,
}

/// The layout of a chunk's WY launch of `decay` over keys of `key_dim` and values of `value_dim`.
pub fn derive_chunk_fwd_wu_layout(
    decay: DecayKind,
    key_dim: u32,
    value_dim: u32,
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
    let total_bytes = t_off.checked_add(piece(c * c * 2)?).ok_or(budget)?;
    Ok(ChunkFwdWuLayout { g_off, beta_off, k_off, v_off, a_off, t_off, total_bytes })
}

/// Plans a chunk's WY launch of `spec` (`RecurrenceKernelKind::ChunkIntra` of the delta rule) against `facts`:
/// keys and values of 16 to 256 a multiple of 16, chunks of 64 tokens, a CTA a chunk of a head.
fn plan_chunk_fwd_wu_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdWuLayout), RecurrencePlanError> {
    let req = spec.req;
    if facts.target_sm != spec.target_sm
        || !matches!(req.kind, RecurrenceKernelKind::ChunkIntra)
        || !req.delta_rule
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) || spec.io_dtype.to_mma_dtype() != req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let width = |dim: u32| (16..=256).contains(&dim) && dim.is_multiple_of(16);
    if req.num_heads == 0 || !width(req.key_dim) || !width(req.value_dim) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if !matches!(req.requested_chunk_size, 0 | CHUNK) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let bh = u64::from(req.batch) * u64::from(req.num_heads);
    if req.seq_len == 0 || req.seq_len.div_ceil(CHUNK) > CUDA_MAX_GRID_X || bh > u64::from(CUDA_MAX_GRID_YZ) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let layout = derive_chunk_fwd_wu_layout(req.decay, req.key_dim, req.value_dim)?;
    if layout.total_bytes > facts.max_smem_bytes || THREADS > facts.max_threads_per_block {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let family = facts.family;
    let tmem_columns = if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { SLICE_COLUMNS } else { 0 };
    let plan = RecurrenceLaunchPlan {
        family,
        chunk_size: CHUNK,
        key_dim: req.key_dim,
        value_block: req.value_dim,
        conv_width: 0,
        stages: 1,
        threads_per_block: THREADS,
        smem_bytes: layout.total_bytes,
        tmem_columns,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    };
    let (c, dk, dv) = (CHUNK, req.key_dim, req.value_dim);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_rec_cfwd_wu_{}_{}_c{c}_dk{dk}_dv{dv}{}{}_{arch}",
        spec.io_dtype.tag(),
        decay_tag(req.decay),
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
    );
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let any = DimConstraint::AnyPos;
    let (eq_bh, eq_t) = (DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::EqArgDim { arg: 0, dim: 1 });
    let fixed = DimConstraint::Fixed;
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = vec![pointer("p_k"), pointer("p_v"), pointer("p_beta")];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [any, any, fixed(dk), any, any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dv), any, any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, any, any, any], same_dtype_as_arg: None },
    ];
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(pointer("p_g"));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, any, any, any], same_dtype_as_arg: None });
        }
        DecayKind::PerKeyDim => {
            params.push(pointer("p_g"));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dk), any, any], same_dtype_as_arg: None });
        }
    }
    let args = arg_specs.len() as u8;
    let ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dk), any, any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dv), any, any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(c), any, any], same_dtype_as_arg: Some(0) },
    ];
    params.extend([pointer("p_w"), pointer("p_u"), pointer("p_a")]);
    params.extend(["p_bh", "p_seq"].map(|name| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) }));
    let mut param_roles: Vec<FormalParamRole> = (0..args).map(FormalParamRole::DeviceArg).collect();
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::DeviceRet(2),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    let mut scalar_rules = vec![ScalarParamRule::Any; usize::from(args) + 3];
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
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: c, mul: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
        ],
        smem_bytes: layout.total_bytes,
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
            tile_n: dk.max(dv).min(64),
            tile_k: 16,
            stages: 1,
            smem_bytes: layout.total_bytes,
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
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns,
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    };
    Ok((planned, layout))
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

/// Every element `(%r_lr, %r_lc)` of a `[rows, cols]` tile by the CTA's threads in turn, `each` emitting its work.
fn emit_each_element(body: &mut Vec<String>, rows: u32, cols: u32, tag: &str, each: impl FnOnce(&mut Vec<String>)) {
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_EL_{tag}:"));
    body.push(format!("setp.ge.u32 %p_done, %r_i, {};", rows * cols));
    body.push(format!("@%p_done bra L_ELE_{tag};"));
    body.push(format!("div.u32 %r_lr, %r_i, {cols};"));
    body.push(format!("rem.u32 %r_lc, %r_i, {cols};"));
    each(body);
    body.push(format!("add.u32 %r_i, %r_i, {THREADS};"));
    body.push(format!("bra L_EL_{tag};"));
    body.push(format!("L_ELE_{tag}:"));
}

/// Stores a finished `64 x n` product (tensor memory's or `%f_c`'s) in the tokens' dtype to the rows of `[_, width]`
/// at `%rd_dst` from column `col_off`: rows past the chunk's tokens (`%r_valid`) and columns past `width` none.
#[allow(clippy::too_many_arguments)]
fn emit_store_product(
    body: &mut Vec<String>,
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    n: u32,
    col_off: u32,
    width: u32,
    tag: &str,
) {
    let pack = if matches!(dtype, MmaDType::F16) { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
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
            for pair in 0..4u32 {
                body.push(format!("{pack} %r_pk{pair}, %f_c{}, %f_c{};", pair * 2 + 1, pair * 2));
            }
            body.push(format!("mad.lo.u32 %r_idx, %r_lrow, {width}, {};", col_off + col0));
            body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
            body.push("add.u64 %rd_ptr, %rd_dst, %rd_off;".into());
            body.push("setp.lt.u32 %p_rowok, %r_lrow, %r_valid;".into());
            body.push("@%p_rowok st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            body.push(format!("L_SP_{tag}_{c8}:"));
        }
    } else {
        for g in 0..(n / 8) {
            if col_off + g * 8 >= width {
                continue;
            }
            for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                let f = g * 4 + ri * 2;
                body.push(format!("{pack} %r_pk0, %f_c{}, %f_c{f};", f + 1));
                body.push(format!("add.u32 %r_dc, %r_c2, {};", col_off + g * 8));
                body.push(format!("mad.lo.u32 %r_idx, {row}, {width}, %r_dc;"));
                body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_dst, %rd_off;".into());
                body.push(format!("setp.lt.u32 %p_rowok, {row}, %r_valid;"));
                body.push("@%p_rowok st.global.b32 [%rd_ptr], %r_pk0;".into());
            }
        }
    }
}

/// Emits a chunk's WY launch (`ChunkIntra` of the delta rule) under explicit [`NvidiaTargetFacts`]: a CTA a chunk of a
/// head (`ctaid.x` the chunk, `ctaid.y` the head), its keys `[BH, T, Dk]`, values `[BH, T, Dv]`, write gates
/// `F32 [BH, T]` and, with a decay, each chunk's cumulative base-2 log decays (`F32 [BH, T]`, a key dimension's
/// `[BH, T, Dk]`); its results `W [BH, T, Dk]`, `U [BH, T, Dv]` and each chunk's inverse `T = (I + A)^-1`, its rows
/// the chunk's tokens' (`[BH, T, C]`, which the backward reads), in the tokens' dtype.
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
    let (c, dk, dv) = (CHUNK, req.key_dim, req.value_dim);
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let decays = !matches!(req.decay, DecayKind::None);
    let by_key = matches!(req.decay, DecayKind::PerKeyDim);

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
    body.extend([
        "ld.param.u32 %r_BH, [p_bh];".into(),
        "ld.param.u32 %r_T, [p_seq];".into(),
        // `ceil(T / C)` as `1 + (T - 1) / C`, which no sequence of a u32's tokens wraps.
        "sub.u32 %r_NC, %r_T, 1;".into(),
        format!("div.u32 %r_NC, %r_NC, {c};"),
        "add.u32 %r_NC, %r_NC, 1;".into(),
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
        // The chunk's tokens (fewer than `C` in a tail), its last, and its first token's row of the sequences.
        format!("mul.lo.u32 %r_valid, %r_cidx, {c};"),
        "sub.u32 %r_valid, %r_T, %r_valid;".into(),
        format!("min.u32 %r_valid, %r_valid, {c};"),
        "sub.u32 %r_last, %r_valid, 1;".into(),
        "mul.wide.u32 %rd_row, %r_bh, %r_T;".into(),
        format!("mul.wide.u32 %rd_tmp, %r_cidx, {c};"),
        "add.u64 %rd_row, %rd_row, %rd_tmp;".into(),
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
    ] {
        body.push(format!("add.u32 {reg}, %r_smem_base, {off};"));
    }
    if is_bw {
        body.extend([
            "add.u32 %r_bar_mma, %r_smem_base, 0;".into(),
            "add.u32 %r_taddr, %r_smem_base, 64;".into(),
            "@!%p_w0 bra L_BW_ALLOC_DONE;".into(),
            format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {SLICE_COLUMNS};"),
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
        emit_tcgen05_local_row_map(&mut body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp");
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    // 1. The chunk's exponents (a tail's past its last token its last one's, so no decay runs past it) and write
    //    gates (a tail's zero), its keys and values (a tail's rows zero), and the Gram matrix's zeros.
    body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
    body.push("@!%p_in bra L_GB_DONE;".into());
    body.push("min.u32 %r_lr, %r_tid, %r_last;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_lr;".into());
    body.push("add.u64 %rd_tok, %rd_row, %rd_tmp;".into());
    body.push("shl.b32 %r_soff, %r_tid, 2;".into());
    if matches!(req.decay, DecayKind::PerHead) {
        body.push("shl.b64 %rd_off, %rd_tok, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push("shl.b64 %rd_off, %rd_tok, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
    body.push("setp.lt.u32 %p_rowok, %r_tid, %r_valid;".into());
    body.push("mov.f32 %f_tmp, 0f00000000;".into());
    body.push("@%p_rowok ld.global.f32 %f_tmp, [%rd_ptr];".into());
    body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push("L_GB_DONE:".into());
    if by_key {
        emit_each_element(&mut body, c, dk, "GK", |body| {
            body.push("min.u32 %r_d, %r_lr, %r_last;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_d;".into());
            body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_off, {dk};"));
            body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
            body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
            body.push("shl.b64 %rd_off, %rd_off, 2;".into());
            body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
            body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        });
    }
    for (src, dst, width, padded, tag) in [("%rd_k", "%r_k_addr", dk, dk_pad, "K"), ("%rd_v", "%r_v_addr", dv, dv, "V")] {
        body.push(format!("mul.lo.u64 %rd_src, %rd_row, {};", width * 2));
        body.push(format!("add.u64 %rd_src, %rd_src, {src};"));
        emit_each_element(&mut body, c, padded, tag, |body| {
            // Zeros past the columns read and past the chunk's tokens.
            body.push(format!("setp.lt.u32 %p_in, %r_lc, {width};"));
            body.push("setp.lt.u32 %p_rowok, %r_lr, %r_valid;".into());
            body.push("and.pred %p_in, %p_in, %p_rowok;".into());
            body.push("mov.b16 %h0, 0;".into());
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {width}, %r_lc;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
            body.push("add.u64 %rd_ptr, %rd_src, %rd_off;".into());
            body.push("@%p_in ld.global.b16 %h0, [%rd_ptr];".into());
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, dst, "%r_lr", "%r_lcb", padded * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        });
    }
    if !by_key {
        emit_each_element(&mut body, c, c, "AZ", |body| {
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
        });
    }
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 2. The Gram matrix `A[i, j] = beta_i sum_d K[i, d] K[j, d] 2^(g[i, d] - g[j, d])` below the diagonal: a head's
    //    decay (or none) a factor of the tensor cores' product, a key dimension's each pair's own exponent inside
    //    the keys' sum, which no tensor core forms, by the threads.
    if by_key {
        emit_each_element(&mut body, c, c, "AK", |body| {
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            body.push("setp.ge.u32 %p_oob_s, %r_lc, %r_lr;".into());
            body.push("@%p_oob_s bra L_AK_ST;".into());
            body.push("mov.u32 %r_d, 0;".into());
            body.push("L_AK_D:".into());
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dk};"));
            body.push("@%p_ddone bra L_AK_B;".into());
            body.push("shl.b32 %r_dcb, %r_d, 1;".into());
            for (row, value) in [("%r_lr", "%f_qv"), ("%r_lc", "%f_kv")] {
                emit_tile_addr(body, core_matrix, "%r_k_addr", row, "%r_dcb", dk_pad * 2);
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
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push("mul.f32 %f_tmp, %f_qv, %f_kv;".into());
            body.push("fma.rn.f32 %f_sum, %f_tmp, %f_dg, %f_sum;".into());
            body.push("add.u32 %r_d, %r_d, 1;".into());
            body.push("bra L_AK_D;".into());
            body.push("L_AK_B:".into());
            body.push("shl.b32 %r_soff, %r_lr, 2;".into());
            body.push("add.u32 %r_saddr, %r_b_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push("mul.f32 %f_sum, %f_sum, %f_tmp;".into());
            body.push("L_AK_ST:".into());
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], %f_sum;".into());
        });
    } else {
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, c, dk_pad, "%r_k_addr", 0, dk_pad * 2, false, "%r_k_addr", 0,
            dk_pad * 2, false, false, false, "WU_KK",
        );
        emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_a_addr", 0, 0, c, SmemAccumMode::Add, "WU_KK");
        body.push("bar.sync 0;".into());
        emit_each_element(&mut body, c, c, "AS", |body| {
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
            body.push("selp.f32 %f_sum, %f_sum, 0f00000000, %p_in;".into());
            body.push("st.shared.f32 [%r_aptr], %f_sum;".into());
        });
    }
    body.push("bar.sync 0;".into());

    // 3. `T = (I + A)^-1`, unit lower, row by row in place: `T[i, j] = -(A[i, j] + sum_{j < k < i} A[i, k] T[k, j])`,
    //    each thread `j < i` of a row its own entry, written once every entry of the row is read.
    body.push("mov.u32 %r_row, 1;".into());
    body.push("L_SOLVE:".into());
    body.push("setp.lt.u32 %p_in, %r_tid, %r_row;".into());
    body.push("mov.f32 %f_sum, 0f00000000;".into());
    body.push("@!%p_in bra L_SOLVE_W;".into());
    body.push(format!("mul.lo.u32 %r_idx, %r_row, {c};"));
    body.push("add.u32 %r_idx, %r_idx, %r_tid;".into());
    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
    body.push("add.u32 %r_aptr, %r_a_addr, %r_soff;".into());
    body.push("ld.shared.f32 %f_sum, [%r_aptr];".into());
    body.push("add.u32 %r_d, %r_tid, 1;".into());
    body.push("L_SOLVE_K:".into());
    body.push("setp.ge.u32 %p_ddone, %r_d, %r_row;".into());
    body.push("@%p_ddone bra L_SOLVE_N;".into());
    body.push(format!("mad.lo.u32 %r_idx, %r_row, {c}, %r_d;"));
    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
    body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
    body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
    body.push(format!("mad.lo.u32 %r_idx, %r_d, {c}, %r_tid;"));
    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
    body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
    body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
    body.push("fma.rn.f32 %f_sum, %f_qv, %f_kv, %f_sum;".into());
    body.push("add.u32 %r_d, %r_d, 1;".into());
    body.push("bra L_SOLVE_K;".into());
    body.push("L_SOLVE_N:".into());
    body.push("neg.f32 %f_sum, %f_sum;".into());
    body.push("L_SOLVE_W:".into());
    body.push("bar.sync 0;".into());
    body.push("@%p_in st.shared.f32 [%r_aptr], %f_sum;".into());
    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_row, %r_row, 1;".into());
    body.push(format!("setp.lt.u32 %p_in, %r_row, {c};"));
    body.push("@%p_in bra L_SOLVE;".into());

    // 4. `T` in the tokens' dtype, its diagonal ones and above it zeros, to the tensor cores and the chunk's rows of
    //    `p_a` (a tail's rows none); the keys scaled in place to `beta_i K[i, d] 2^g[i(, d)]` and the values to
    //    `beta_i V[i, e]`.
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", c * 2));
    body.push("add.u64 %rd_dst, %rd_dst, %rd_a;".into());
    emit_each_element(&mut body, c, c, "TP", |body| {
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_a_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("setp.lt.u32 %p_in, %r_lc, %r_lr;".into());
        body.push("selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_in;".into());
        body.push("setp.eq.u32 %p_in, %r_lc, %r_lr;".into());
        body.push("selp.f32 %f_tmp, 0f3f800000, %f_tmp, %p_in;".into());
        emit_pack_f32_to_16(body, "%f_tmp", dtype);
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        emit_tile_addr(body, core_matrix, "%r_t_addr", "%r_lr", "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
        body.push("setp.lt.u32 %p_rowok, %r_lr, %r_valid;".into());
        body.push("mul.wide.u32 %rd_off, %r_i, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_dst, %rd_off;".into());
        body.push("@%p_rowok st.global.b16 [%rd_ptr], %h0;".into());
    });
    for (base, width, padded, scaled, tag) in [("%r_k_addr", dk, dk_pad, decays, "KS"), ("%r_v_addr", dv, dv, false, "VS")] {
        emit_each_element(&mut body, c, width, tag, |body| {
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
        ("%rd_w", "%rd_wc", "%r_k_addr", dk, dk_pad, "W"),
        ("%rd_u", "%rd_uc", "%r_v_addr", dv, dv, "U"),
    ] {
        body.push(format!("mul.lo.u64 {src}, %rd_row, {};", width * 2));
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
            emit_store_product(&mut body, family, dtype, n, off, width, &at);
            body.push("bar.sync 0;".into());
            off += n;
        }
    }
    if is_bw {
        let end = body.len();
        insert_tmem_free(&mut body, end, ("%r_tmem", SLICE_COLUMNS), 1, "%p_w0");
    }
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = ["%f_tmp", "%f_old", "%f_sum", "%f_qv", "%f_kv", "%f_gi", "%f_gj", "%f_dg"]
        .map(String::from)
        .into();
    f32_names.extend((0..32).map(|i| format!("%f_c{i}")));
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone", "%p_lrow_ok", "%p_acc", "%p_wait", "%p_rowok"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_idesc", "%r_tmem", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_cidx", "%r_valid", "%r_last",
                "%r_smem_base", "%r_g_addr", "%r_b_addr", "%r_k_addr", "%r_v_addr", "%r_a_addr", "%r_t_addr",
                "%r_bar_mma", "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_turn", "%r_tmp", "%r_grp", "%r_clane",
                "%r_c2", "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow",
                "%r_lm_atcol", "%r_i", "%r_d", "%r_lr", "%r_lc", "%r_lcb", "%r_dcb", "%r_dr", "%r_dc", "%r_idx",
                "%r_soff", "%r_saddr", "%r_aptr", "%r_row", "%r_cvt", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl",
                "%r_cm_o", "%r_da", "%r_db", "%r_ar", "%r_ac", "%r_br", "%r_ld",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_k", "%rd_v", "%rd_beta", "%rd_g", "%rd_w", "%rd_u", "%rd_a", "%rd_smem", "%rd_row", "%rd_tok", "%rd_tmp",
                "%rd_off", "%rd_ptr", "%rd_src", "%rd_dst", "%rd_wc", "%rd_uc",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];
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
/// block `F32 [Dk_pad, Bv]` and its copy in the tokens' dtype (the tensor cores' layout), then `stages` stages of a
/// chunk's operands, each the chunk's exponents (`F32 [C]`, a key dimension's `[C, Dk]`), keys and `W` (`[C,
/// Dk_pad]`) and `U`'s block (`[C, Bv]`, replaced by `V_new`'s once formed), offsets from the stage's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkFwdHLayout {
    pub h32_off: u32,
    pub h16_off: u32,
    pub ring_off: u32,
    pub g_off: u32,
    pub k_off: u32,
    pub w_off: u32,
    pub u_off: u32,
    pub stage_bytes: u32,
    pub total_bytes: u32,
}

/// The layout of the state launch of `decay` over keys of `key_dim`, a block of `value_block` values, `stages` stages.
pub fn derive_chunk_fwd_h_layout(
    decay: DecayKind,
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
    let ring_off = h16_off.checked_add(piece(dk_pad * bv * 2)?).ok_or(budget)?;
    let g_bytes = match decay {
        DecayKind::None => 0,
        DecayKind::PerHead => piece(c * 4)?,
        DecayKind::PerKeyDim => piece(c * u64::from(key_dim) * 4)?,
    };
    let k_off = g_bytes;
    let w_off = k_off.checked_add(piece(c * dk_pad * 2)?).ok_or(budget)?;
    let u_off = w_off.checked_add(piece(c * dk_pad * 2)?).ok_or(budget)?;
    let stage_bytes = u_off.checked_add(piece(c * bv * 2)?).ok_or(budget)?;
    let total_bytes = stage_bytes.checked_mul(stages).and_then(|ring| ring.checked_add(ring_off)).ok_or(budget)?;
    Ok(ChunkFwdHLayout { h32_off, h16_off, ring_off, g_off: 0, k_off, w_off, u_off, stage_bytes, total_bytes })
}

/// Plans the delta rule's state launch of `spec` (`RecurrenceKernelKind::ChunkState` of the delta rule) against
/// `facts`: the widest block of values that fits (every CTA of a head repeats the keys' work), two stages where they
/// fit so the next chunk's copies run beside a chunk's products.
fn plan_chunk_fwd_h_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdHLayout), RecurrencePlanError> {
    let req = spec.req;
    if facts.target_sm != spec.target_sm
        || !matches!(req.kind, RecurrenceKernelKind::ChunkState)
        || !req.delta_rule
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) || spec.io_dtype.to_mma_dtype() != req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let width = |dim: u32| (16..=256).contains(&dim) && dim.is_multiple_of(16);
    if req.num_heads == 0 || !width(req.key_dim) || !width(req.value_dim) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if !matches!(req.requested_chunk_size, 0 | CHUNK) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let bh = u64::from(req.batch) * u64::from(req.num_heads);
    if req.seq_len == 0 || bh > u64::from(CUDA_MAX_GRID_X) || THREADS > facts.max_threads_per_block {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let blocks: Vec<u32> = if req.requested_value_block > 0 {
        vec![req.requested_value_block]
    } else {
        [128, req.value_dim, 64, 32, 16].into_iter().filter(|&bv| bv <= req.value_dim).collect()
    };
    let fits = |bv: u32, stages: u32| {
        bv.is_multiple_of(16)
            && req.value_dim.is_multiple_of(bv)
            && derive_chunk_fwd_h_layout(req.decay, req.key_dim, bv, stages)
                .is_ok_and(|layout| layout.total_bytes <= facts.max_smem_bytes)
    };
    let bv = blocks.into_iter().find(|&bv| fits(bv, 1)).ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let stages = if fits(bv, 2) { 2 } else { 1 };
    let layout = derive_chunk_fwd_h_layout(req.decay, req.key_dim, bv, stages)?;
    if req.value_dim / bv > CUDA_MAX_GRID_YZ {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let family = facts.family;
    let tmem_columns = if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { SLICE_COLUMNS } else { 0 };
    let plan = RecurrenceLaunchPlan {
        family,
        chunk_size: CHUNK,
        key_dim: req.key_dim,
        value_block: bv,
        conv_width: 0,
        stages,
        threads_per_block: THREADS,
        smem_bytes: layout.total_bytes,
        tmem_columns,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    };
    let (dk, dv) = (req.key_dim, req.value_dim);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_rec_cfwd_h_{}_{}_c{CHUNK}_dk{dk}_dv{dv}_bv{bv}_s{stages}{}{}{}{}_{arch}",
        spec.io_dtype.tag(),
        decay_tag(req.decay),
        if req.has_state_in { "_h0" } else { "" },
        if req.has_state_out { "_hf" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
    );
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let any = DimConstraint::AnyPos;
    let (eq_bh, eq_t) = (DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::EqArgDim { arg: 0, dim: 1 });
    let eq_nc = DimConstraint::CeilDivArgDim { arg: 0, dim: 1, div: CHUNK as u16 };
    let fixed = DimConstraint::Fixed;
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = vec![pointer("p_k"), pointer("p_w"), pointer("p_u")];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [any, any, fixed(dk), any, any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dk), any, any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dv), any, any], same_dtype_as_arg: Some(0) },
    ];
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(pointer("p_g"));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, any, any, any], same_dtype_as_arg: None });
        }
        DecayKind::PerKeyDim => {
            params.push(pointer("p_g"));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dk), any, any], same_dtype_as_arg: None });
        }
    }
    let state = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, fixed(dk), fixed(dv), any, any], same_dtype_as_arg: None };
    if req.has_state_in {
        params.push(pointer("p_h0"));
        arg_specs.push(state);
    }
    let args = arg_specs.len() as u8;
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_bh, eq_nc, fixed(dk), fixed(dv), any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dv), any, any], same_dtype_as_arg: Some(0) },
    ];
    params.extend([pointer("p_h_chunks"), pointer("p_v_new")]);
    if req.has_state_out {
        params.push(pointer("p_h_final"));
        ret_specs.push(state);
    }
    let rets = ret_specs.len() as u8;
    params.extend(["p_bh", "p_seq"].map(|name| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) }));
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
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(dv / bv), GridDimRule::Fixed(1)],
        smem_bytes: layout.total_bytes,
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
            tile_n: bv.min(64),
            tile_k: 16,
            stages,
            smem_bytes: layout.total_bytes,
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
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns,
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    };
    Ok((planned, layout))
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
/// head's block of values (`ctaid.x` the head, `ctaid.y` the block), its keys and `W` `[BH, T, Dk]`, `U` `[BH, T,
/// Dv]` (the chunked WY launch's), each chunk's cumulative base-2 log decays with a decay and the entering state
/// `F32 [BH, Dk, Dv]` with `has_state_in`; its results each chunk's entering state `F32 [BH, NC, Dk, Dv]`, `V_new
/// [BH, T, Dv]` in the tokens' dtype and, with `has_state_out`, the final state `F32 [BH, Dk, Dv]`.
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
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let decays = !matches!(req.decay, DecayKind::None);
    let pack = if matches!(dtype, MmaDType::F16) { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let slots = [("%r_g_addr", layout.g_off), ("%r_k_addr", layout.k_off), ("%r_w_addr", layout.w_off), ("%r_u_addr", layout.u_off)];

    let mut body = Vec::with_capacity(1024);
    body.push("// Stage 4 chunked forward state: H_c kept, V_new = U - W H_c, H_{c+1} = 2^g_last H_c + K_dec^T V_new".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [("%rd_k", "p_k"), ("%rd_w", "p_w"), ("%rd_u", "p_u"), ("%rd_hc", "p_h_chunks"), ("%rd_vn", "p_v_new")] {
        emit_load_global_ptr(&mut body, reg, param);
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
    body.extend([
        "ld.param.u32 %r_BH, [p_bh];".into(),
        "ld.param.u32 %r_T, [p_seq];".into(),
        "sub.u32 %r_NC, %r_T, 1;".into(),
        format!("div.u32 %r_NC, %r_NC, {c};"),
        "add.u32 %r_NC, %r_NC, 1;".into(),
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_t0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_w0, %r_warp, 0;".into(),
        "mov.u32 %r_bh, %ctaid.x;".into(),
        "mov.u32 %r_tmp, %ctaid.y;".into(),
        format!("mul.lo.u32 %r_voff, %r_tmp, {bv};"),
        "setp.ge.u32 %p_oob, %r_bh, %r_BH;".into(),
        "@%p_oob bra L_EXIT;".into(),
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
        "add.u64 %rd_vn_v, %rd_vn, %rd_tmp;".into(),
    ]);
    if is_bw {
        body.extend([
            "add.u32 %r_bar_mma, %r_smem_base, 0;".into(),
            "add.u32 %r_taddr, %r_smem_base, 64;".into(),
            "@!%p_w0 bra L_BW_ALLOC_DONE;".into(),
            format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {SLICE_COLUMNS};"),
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
        emit_tcgen05_local_row_map(&mut body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp");
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    // The state's block, `[Dk_pad, Bv]`: the entering state's or zeros, the rows past the keys zero.
    emit_each_element(&mut body, dk_pad, bv, "H0", |body| {
        body.push("mov.f32 %f_tmp, 0f00000000;".into());
        if req.has_state_in {
            body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_h0, %rd_h_bh;".into());
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
            body.push("@%p_in ld.global.f32 %f_tmp, [%rd_ptr];".into());
        }
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    });
    body.push("bar.sync 0;".into());

    // Chunk `step`'s first token's row of the sequences, in `%rd_{of}`.
    let first_row = |body: &mut Vec<String>, step: &str, of: &str| {
        body.push(format!("mul.wide.u32 %rd_{of}, %r_bh, %r_T;"));
        body.push(format!("mul.wide.u32 %rd_tmp, {step}, {c};"));
        body.push(format!("add.u64 %rd_{of}, %rd_{of}, %rd_tmp;"));
    };
    // Copies a chunk's operands: its exponents (a tail's past its last token its last one's), keys, `W` and `U`'s
    // block (a tail's rows zero).
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        first_row(body, step, "load");
        body.push(format!("mul.lo.u32 %r_valid_ld, {step}, {c};"));
        body.push("sub.u32 %r_valid_ld, %r_T, %r_valid_ld;".into());
        body.push(format!("min.u32 %r_valid_ld, %r_valid_ld, {c};"));
        body.push("sub.u32 %r_last_ld, %r_valid_ld, 1;".into());
        if matches!(req.decay, DecayKind::PerHead) {
            body.push(format!("add.u32 %r_load_dst, %r_sbase, {};", layout.g_off));
            body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
            body.push(format!("@!%p_in bra L_GPH_{suffix};"));
            body.push("min.u32 %r_lr_src, %r_tid, %r_last_ld;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_lr_src;".into());
            body.push("add.u64 %rd_load_src, %rd_load, %rd_tmp;".into());
            body.push("shl.b64 %rd_load_src, %rd_load_src, 2;".into());
            body.push("add.u64 %rd_load_src, %rd_load_src, %rd_g;".into());
            body.push("shl.b32 %r_idx, %r_tid, 2;".into());
            body.push("add.u32 %r_saddr, %r_load_dst, %r_idx;".into());
            body.push("ld.global.u32 %r_g_word, [%rd_load_src];".into());
            body.push("st.shared.u32 [%r_saddr], %r_g_word;".into());
            body.push(format!("L_GPH_{suffix}:"));
        }
        let mut copy = |src: &str, off: u32, row: [u32; 3], core: bool, tail: Tail, tag: &str| {
            let [row_bytes, smem_row_bytes, stride_bytes] = row;
            body.push(format!("add.u32 %r_load_dst, %r_sbase, {off};"));
            body.push(format!("mul.lo.u64 %rd_load_src, %rd_load, {stride_bytes};"));
            body.push(format!("add.u64 %rd_load_src, %rd_load_src, {src};"));
            emit_copy_rows(
                body, "%rd_load_src", "%r_load_dst", c, row_bytes, smem_row_bytes, stride_bytes, core, tail, THREADS,
                &format!("{tag}_{suffix}"),
            );
        };
        if matches!(req.decay, DecayKind::PerKeyDim) {
            copy("%rd_g", layout.g_off, [dk * 4; 3], false, Tail::Last, "G");
        }
        let keys = [dk * 2, dk_pad * 2, dk * 2];
        copy("%rd_k", layout.k_off, keys, core_matrix, Tail::Zeros, "K");
        copy("%rd_w", layout.w_off, keys, core_matrix, Tail::Zeros, "W");
        copy("%rd_u_v", layout.u_off, [bv * 2, bv * 2, dv * 2], core_matrix, Tail::Zeros, "U");
    };
    let step = |body: &mut Vec<String>| {
        for (slot, off) in slots {
            body.push(format!("add.u32 {slot}, %r_sbase, {off};"));
        }
        first_row(body, "%r_kidx", "cidx");
        body.push(format!("mul.lo.u32 %r_valid, %r_kidx, {c};"));
        body.push("sub.u32 %r_valid, %r_T, %r_valid;".into());
        body.push(format!("min.u32 %r_valid, %r_valid, {c};"));
        body.push(format!("mul.lo.u64 %rd_dst, %rd_cidx, {};", dv * 2));
        body.push("add.u64 %rd_dst, %rd_dst, %rd_vn_v;".into());

        // 1. The chunk's entering state to `p_h_chunks[bh, chunk, :, v_off..]` and its copy in the tokens' dtype.
        body.push("mul.wide.u32 %rd_hc_c, %r_bh, %r_NC;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_kidx;".into());
        body.push("add.u64 %rd_hc_c, %rd_hc_c, %rd_tmp;".into());
        body.push(format!("mul.lo.u64 %rd_hc_c, %rd_hc_c, {};", dk * dv * 4));
        body.push("add.u64 %rd_hc_c, %rd_hc_c, %rd_hc;".into());
        body.push("add.u64 %rd_hc_c, %rd_hc_c, %rd_voff4;".into());
        emit_each_element(body, dk_pad, bv, "HS", |body| {
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_hc_c, %rd_off;".into());
            body.push("@%p_in st.global.f32 [%rd_ptr], %f_tmp;".into());
            emit_pack_f32_to_16(body, "%f_tmp", dtype);
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, "%r_h16_addr", "%r_lr", "%r_lcb", bv * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        });
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());

        // 2. `V_new = U - W H_c` a slice of values at a time, to `p_v_new` (a tail's rows none) and in place of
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
                    body.push(format!("mad.lo.u32 %r_idx, %r_lrow, {dv}, {col0};"));
                    body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
                    body.push("add.u64 %rd_ptr, %rd_dst, %rd_off;".into());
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
                        body.push(format!("mad.lo.u32 %r_idx, {row}, {dv}, %r_dc;"));
                        body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
                        body.push("add.u64 %rd_ptr, %rd_dst, %rd_off;".into());
                        body.push(format!("setp.lt.u32 %p_rowok, {row}, %r_valid;"));
                        body.push("@%p_rowok st.global.b32 [%rd_ptr], %r_pk0;".into());
                    }
                }
            }
            body.push("bar.sync 0;".into());
            off += n;
        }

        // 3. The state decayed over the chunk, `H *= 2^g_last`, and its keys in place to `K[i] 2^(g_last - g_i)`.
        if decays {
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
            emit_each_element(body, dk, bv, "HD", |body| {
                last(body, "%r_lr");
                body.push(format!("{ex2} %f_dg, %f_gend;"));
                body.push(format!("mad.lo.u32 %r_idx, %r_lr, {bv}, %r_lc;"));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("mul.f32 %f_tmp, %f_tmp, %f_dg;".into());
                body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
            });
            emit_each_element(body, c, dk, "KD", |body| {
                last(body, "%r_lc");
                if by_key {
                    body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_lc;"));
                } else {
                    body.push("mov.u32 %r_idx, %r_lr;".into());
                }
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                body.push("sub.f32 %f_dg, %f_gend, %f_gi;".into());
                body.push(format!("{ex2} %f_dg, %f_dg;"));
                body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
                emit_tile_addr(body, core_matrix, "%r_k_addr", "%r_lr", "%r_lcb", dk_pad * 2);
                body.push("ld.shared.b16 %h0, [%r_saddr];".into());
                emit_unpack_16_to_f32(body, "%f_kv", dtype);
                body.push("mul.f32 %f_kv, %f_kv, %f_dg;".into());
                emit_pack_f32_to_16(body, "%f_kv", dtype);
                body.push("st.shared.b16 [%r_saddr], %h0;".into());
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
    };
    let ring = StepRing { stages: plan.stages, stage_stride: layout.stage_bytes, steps: "%r_NC", smem: "%r_ring", refills: true };
    emit_shared_ring(&mut body, ring, Copies::CpAsync { tensor_cores: core_matrix }, "L_CHUNK_END", &load, &step, &|_| {});
    body.push("L_CHUNK_END:".into());
    if is_bw {
        let end = body.len();
        insert_tmem_free(&mut body, end, ("%r_tmem", SLICE_COLUMNS), 1, "%p_w0");
    }
    if req.has_state_out {
        emit_each_element(&mut body, dk, bv, "HF", |body| {
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {bv}, %r_lc;"));
            body.push("shl.b32 %r_soff, %r_idx, 2;".into());
            body.push("add.u32 %r_saddr, %r_hf_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_hf, %rd_h_bh;".into());
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        });
    }
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = ["%f_tmp", "%f_old", "%f_kv", "%f_gi", "%f_gend", "%f_dg"].map(String::from).into();
    f32_names.extend((0..32).map(|i| format!("%f_c{i}")));
    let reg_decls = with_ring_registers(vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_lrow_ok", "%p_acc", "%p_wait", "%p_kdone", "%p_wrap", "%p_cp_done", "%p_cp_row", "%p_rowok"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_idesc", "%r_tmem", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_voff", "%r_valid", "%r_valid_ld",
                "%r_last_ld", "%r_lr_src", "%r_g_word", "%r_smem_base", "%r_g_addr", "%r_k_addr", "%r_w_addr", "%r_u_addr",
                "%r_hf_addr", "%r_h16_addr", "%r_bar_mma", "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_tmp",
                "%r_grp", "%r_clane", "%r_c2", "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow",
                "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_i", "%r_lr", "%r_lc", "%r_lcb", "%r_dr", "%r_dc",
                "%r_idx", "%r_soff", "%r_saddr", "%r_cvt", "%r_load_dst", "%r_cp", "%r_src_sz", "%r_ring", "%r_kidx", "%r_par",
                "%r_stage", "%r_sbase", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db",
                "%r_ar", "%r_ac", "%r_br", "%r_ld",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_k", "%rd_w", "%rd_u", "%rd_g", "%rd_h0", "%rd_hf", "%rd_hc", "%rd_vn", "%rd_smem", "%rd_h_bh",
                "%rd_voff4", "%rd_u_v", "%rd_vn_v", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_load", "%rd_load_src",
                "%rd_cidx", "%rd_dst", "%rd_hc_c",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ]);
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

/// Plans a chunk's output launch of `spec` (`RecurrenceKernelKind::ChunkOutput` of the delta rule) against `facts`: a
/// CTA a chunk of a head's block of values, the widest block that fits.
fn plan_chunk_fwd_o_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkFwdOLayout), RecurrencePlanError> {
    let req = spec.req;
    if facts.target_sm != spec.target_sm
        || !matches!(req.kind, RecurrenceKernelKind::ChunkOutput)
        || !req.delta_rule
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) || spec.io_dtype.to_mma_dtype() != req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let width = |dim: u32| (16..=256).contains(&dim) && dim.is_multiple_of(16);
    if req.num_heads == 0 || !width(req.key_dim) || !width(req.value_dim) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if !matches!(req.requested_chunk_size, 0 | CHUNK) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let bh = u64::from(req.batch) * u64::from(req.num_heads);
    if req.seq_len == 0 || req.seq_len.div_ceil(CHUNK) > CUDA_MAX_GRID_X || bh > u64::from(CUDA_MAX_GRID_YZ)
        || THREADS > facts.max_threads_per_block
    {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let blocks: Vec<u32> = if req.requested_value_block > 0 {
        vec![req.requested_value_block]
    } else {
        [128, req.value_dim, 64, 32, 16].into_iter().filter(|&bv| bv <= req.value_dim).collect()
    };
    let bv = blocks
        .into_iter()
        .find(|&bv| {
            bv.is_multiple_of(16)
                && req.value_dim.is_multiple_of(bv)
                && derive_chunk_fwd_o_layout(req.decay, req.key_dim, bv)
                    .is_ok_and(|layout| layout.total_bytes <= facts.max_smem_bytes)
        })
        .ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let layout = derive_chunk_fwd_o_layout(req.decay, req.key_dim, bv)?;
    if req.value_dim / bv > CUDA_MAX_GRID_YZ {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let family = facts.family;
    let tmem_columns = if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { SLICE_COLUMNS } else { 0 };
    let plan = RecurrenceLaunchPlan {
        family,
        chunk_size: CHUNK,
        key_dim: req.key_dim,
        value_block: bv,
        conv_width: 0,
        stages: 1,
        threads_per_block: THREADS,
        smem_bytes: layout.total_bytes,
        tmem_columns,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    };
    let (dk, dv) = (req.key_dim, req.value_dim);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_rec_cfwd_o_{}_{}_c{CHUNK}_dk{dk}_dv{dv}_bv{bv}{}{}_{arch}",
        spec.io_dtype.tag(),
        decay_tag(req.decay),
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
    );
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let any = DimConstraint::AnyPos;
    let (eq_bh, eq_t) = (DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::EqArgDim { arg: 0, dim: 1 });
    let eq_nc = DimConstraint::CeilDivArgDim { arg: 0, dim: 1, div: CHUNK as u16 };
    let fixed = DimConstraint::Fixed;
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = vec![pointer("p_q"), pointer("p_k"), pointer("p_v_new"), pointer("p_h_chunks")];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [any, any, fixed(dk), any, any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dk), any, any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dv), any, any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_bh, eq_nc, fixed(dk), fixed(dv), any], same_dtype_as_arg: None },
    ];
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(pointer("p_g"));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, any, any, any], same_dtype_as_arg: None });
        }
        DecayKind::PerKeyDim => {
            params.push(pointer("p_g"));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dk), any, any], same_dtype_as_arg: None });
        }
    }
    let args = arg_specs.len() as u8;
    let ret_specs = vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(dv), any, any], same_dtype_as_arg: Some(0) }];
    params.push(pointer("p_out"));
    params.extend(["p_bh", "p_seq"].map(|name| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) }));
    let mut param_roles: Vec<FormalParamRole> = (0..args).map(FormalParamRole::DeviceArg).collect();
    param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    let mut scalar_rules = vec![ScalarParamRule::Any; usize::from(args) + 1];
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
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: CHUNK, mul: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(dv / bv),
        ],
        smem_bytes: layout.total_bytes,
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
            tile_n: bv.min(64),
            tile_k: 16,
            stages: 1,
            smem_bytes: layout.total_bytes,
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
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns,
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    };
    Ok((planned, layout))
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
/// of a head's block of values (`ctaid.x` the chunk, `ctaid.y` the head, `ctaid.z` the block), its queries (scaled
/// as the layer reads them) and keys `[BH, T, Dk]`, `V_new [BH, T, Dv]` and each chunk's entering state `F32 [BH,
/// NC, Dk, Dv]` (the state launch's) and, with a decay, each chunk's cumulative base-2 log decays; its result
/// `O = (Q 2^g) H_c + (Q K^T 2^(g_i - g_j), causal) V_new`, `[BH, T, Dv]` in the tokens' dtype.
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
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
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
    body.extend([
        "ld.param.u32 %r_BH, [p_bh];".into(),
        "ld.param.u32 %r_T, [p_seq];".into(),
        "sub.u32 %r_NC, %r_T, 1;".into(),
        format!("div.u32 %r_NC, %r_NC, {c};"),
        "add.u32 %r_NC, %r_NC, 1;".into(),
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
        format!("mul.lo.u32 %r_valid, %r_cidx, {c};"),
        "sub.u32 %r_valid, %r_T, %r_valid;".into(),
        format!("min.u32 %r_valid, %r_valid, {c};"),
        "sub.u32 %r_last, %r_valid, 1;".into(),
        "mul.wide.u32 %rd_row, %r_bh, %r_T;".into(),
        format!("mul.wide.u32 %rd_tmp, %r_cidx, {c};"),
        "add.u64 %rd_row, %rd_row, %rd_tmp;".into(),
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
    if is_bw {
        body.extend([
            "add.u32 %r_bar_mma, %r_smem_base, 0;".into(),
            "add.u32 %r_taddr, %r_smem_base, 64;".into(),
            "@!%p_w0 bra L_BW_ALLOC_DONE;".into(),
            format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {SLICE_COLUMNS};"),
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
        emit_tcgen05_local_row_map(&mut body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp");
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    // 1. The chunk's exponents (a tail's past its last token its last one's), queries, keys and `V_new`'s block (a
    //    tail's rows zero), and its entering state's block in the tokens' dtype (rows past the keys zero).
    if matches!(req.decay, DecayKind::PerHead) {
        body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
        body.push("@!%p_in bra L_G_DONE;".into());
        body.push("min.u32 %r_lr, %r_tid, %r_last;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_lr;".into());
        body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_tid, 2;".into());
        body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push("L_G_DONE:".into());
    }
    if by_key {
        emit_each_element(&mut body, c, dk, "GK", |body| {
            body.push("min.u32 %r_d, %r_lr, %r_last;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_d;".into());
            body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
            body.push(format!("mul.lo.u64 %rd_off, %rd_off, {dk};"));
            body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
            body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
            body.push("shl.b64 %rd_off, %rd_off, 2;".into());
            body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
            body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        });
    }
    body.push("mul.wide.u32 %rd_tmp, %r_voff, 2;".into());
    body.push("add.u64 %rd_vn_v, %rd_vn, %rd_tmp;".into());
    body.push("add.u64 %rd_out_v, %rd_out, %rd_tmp;".into());
    for (src, dst, width, stride, padded, tag) in [
        ("%rd_q", "%r_q_addr", dk, dk, dk_pad, "Q"),
        ("%rd_k", "%r_k_addr", dk, dk, dk_pad, "K"),
        ("%rd_vn_v", "%r_vn_addr", bv, dv, bv, "VN"),
    ] {
        body.push(format!("mul.lo.u64 %rd_src, %rd_row, {};", stride * 2));
        body.push(format!("add.u64 %rd_src, %rd_src, {src};"));
        emit_each_element(&mut body, c, padded, tag, |body| {
            body.push(format!("setp.lt.u32 %p_in, %r_lc, {width};"));
            body.push("setp.lt.u32 %p_rowok, %r_lr, %r_valid;".into());
            body.push("and.pred %p_in, %p_in, %p_rowok;".into());
            body.push("mov.b16 %h0, 0;".into());
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {stride}, %r_lc;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
            body.push("add.u64 %rd_ptr, %rd_src, %rd_off;".into());
            body.push("@%p_in ld.global.b16 %h0, [%rd_ptr];".into());
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, dst, "%r_lr", "%r_lcb", padded * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        });
    }
    body.push("mul.wide.u32 %rd_tmp, %r_bh, %r_NC;".into());
    body.push("cvt.u64.u32 %rd_off, %r_cidx;".into());
    body.push("add.u64 %rd_tmp, %rd_tmp, %rd_off;".into());
    body.push(format!("mul.lo.u64 %rd_src, %rd_tmp, {};", dk * dv * 4));
    body.push("add.u64 %rd_src, %rd_src, %rd_hc;".into());
    body.push("mul.wide.u32 %rd_tmp, %r_voff, 4;".into());
    body.push("add.u64 %rd_src, %rd_src, %rd_tmp;".into());
    emit_each_element(&mut body, dk_pad, bv, "H", |body| {
        body.push("mov.f32 %f_tmp, 0f00000000;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_lr, {dk};"));
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dv}, %r_lc;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_src, %rd_off;".into());
        body.push("@%p_in ld.global.f32 %f_tmp, [%rd_ptr];".into());
        emit_pack_f32_to_16(body, "%f_tmp", dtype);
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        emit_tile_addr(body, core_matrix, "%r_h16_addr", "%r_lr", "%r_lcb", bv * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
    });
    if core_matrix {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());

    // 2. The causal scores `S[i, j] = sum_d Q[i, d] K[j, d] 2^(g[i(, d)] - g[j(, d)])`, `j <= i`, in the tokens'
    //    dtype: a head's decay (or none) a factor of the tensor cores' product, a key dimension's by the threads.
    let score = |body: &mut Vec<String>, value: &str, row: &str, column: &str| {
        if decays && !by_key {
            body.push(format!("shl.b32 %r_soff, {row}, 2;"));
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
            body.push(format!("shl.b32 %r_soff, {column}, 2;"));
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_gj, [%r_saddr];".into());
            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push(format!("mul.f32 {value}, {value}, %f_dg;"));
        }
        body.push(format!("setp.le.u32 %p_in, {column}, {row};"));
        body.push(format!("selp.f32 {value}, {value}, 0f00000000, %p_in;"));
        emit_pack_f32_to_16(body, value, dtype);
        body.push(format!("shl.b32 %r_lcb, {column}, 1;"));
        emit_tile_addr(body, core_matrix, "%r_s_addr", row, "%r_lcb", c * 2);
        body.push("st.shared.b16 [%r_saddr], %h0;".into());
    };
    if by_key {
        emit_each_element(&mut body, c, c, "SK", |body| {
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            body.push("setp.gt.u32 %p_oob_s, %r_lc, %r_lr;".into());
            body.push("@%p_oob_s bra L_SK_ST;".into());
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
            for (row, exponent) in [("%r_lr", "%f_gi"), ("%r_lc", "%f_gj")] {
                body.push(format!("mad.lo.u32 %r_idx, {row}, {dk}, %r_d;"));
                body.push("shl.b32 %r_soff, %r_idx, 2;".into());
                body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
                body.push(format!("ld.shared.f32 {exponent}, [%r_saddr];"));
            }
            body.push("sub.f32 %f_dg, %f_gi, %f_gj;".into());
            body.push(format!("{ex2} %f_dg, %f_dg;"));
            body.push("mul.f32 %f_tmp, %f_qv, %f_kv;".into());
            body.push("fma.rn.f32 %f_sum, %f_tmp, %f_dg, %f_sum;".into());
            body.push("add.u32 %r_d, %r_d, 1;".into());
            body.push("bra L_SK_D;".into());
            body.push("L_SK_ST:".into());
            score(body, "%f_sum", "%r_lr", "%r_lc");
        });
    } else {
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, c, dk_pad, "%r_q_addr", 0, dk_pad * 2, false, "%r_k_addr", 0,
            dk_pad * 2, false, false, false, "O_QK",
        );
        if is_bw {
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
                    score(&mut body, &format!("%f_c{j}"), "%r_lrow", "%r_dc");
                }
                body.push(format!("L_SB_{c8}:"));
            }
        } else {
            for g in 0..(c / 8) {
                for (ri, row) in [(0u32, "%r_row0"), (1u32, "%r_row1")] {
                    for d in 0..2u32 {
                        body.push(format!("add.u32 %r_dc, %r_c2, {};", g * 8 + d));
                        score(&mut body, &format!("%f_c{}", g * 4 + ri * 2 + d), row, "%r_dc");
                    }
                }
            }
        }
    }
    // 3. The queries in place to `Q[i] 2^g[i(, d)]`, which meet the entering state, once every warp has read them
    //    for the scores.
    body.push("bar.sync 0;".into());
    if decays {
        emit_each_element(&mut body, c, dk, "QD", |body| {
            if by_key {
                body.push(format!("mad.lo.u32 %r_idx, %r_lr, {dk}, %r_lc;"));
            } else {
                body.push("mov.u32 %r_idx, %r_lr;".into());
            }
            body.push("shl.b32 %r_soff, %r_idx, 2;".into());
            body.push("add.u32 %r_saddr, %r_g_addr, %r_soff;".into());
            body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
            body.push(format!("{ex2} %f_dg, %f_gi;"));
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
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", dv * 2));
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
        emit_store_product(&mut body, family, dtype, n, off, dv, &at);
        body.push("bar.sync 0;".into());
        off += n;
    }
    if is_bw {
        let end = body.len();
        insert_tmem_free(&mut body, end, ("%r_tmem", SLICE_COLUMNS), 1, "%p_w0");
    }
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = ["%f_tmp", "%f_old", "%f_sum", "%f_qv", "%f_kv", "%f_gi", "%f_gj", "%f_dg"]
        .map(String::from)
        .into();
    f32_names.extend((0..32).map(|i| format!("%f_c{i}")));
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone", "%p_lrow_ok", "%p_acc", "%p_wait", "%p_rowok"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_idesc", "%r_tmem", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_cidx", "%r_voff", "%r_valid",
                "%r_last", "%r_smem_base", "%r_g_addr", "%r_q_addr", "%r_k_addr", "%r_vn_addr", "%r_h16_addr",
                "%r_s_addr", "%r_bar_mma", "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_turn", "%r_tmp",
                "%r_grp", "%r_clane", "%r_c2", "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow",
                "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_i", "%r_d", "%r_lr", "%r_lc", "%r_lcb", "%r_dcb",
                "%r_dr", "%r_dc", "%r_idx", "%r_soff", "%r_saddr", "%r_cvt", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg",
                "%r_cm_cl", "%r_cm_o", "%r_da", "%r_db", "%r_ar", "%r_ac", "%r_br", "%r_ld",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_vn", "%rd_hc", "%rd_out", "%rd_g", "%rd_smem", "%rd_row", "%rd_tmp", "%rd_off",
                "%rd_ptr", "%rd_src", "%rd_dst", "%rd_vn_v", "%rd_out_v",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];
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
/// exponents, write gates and the write gates' and exponents' gradients (`F32 [C]` each, one piece), its keys and
/// keys `K 2^g` (`[C, Dk_pad]`), values (`[C, Dv]`), `dW` (`[C, Dk_pad]`) and `dU` (`[C, Dv]`), its inverse `T`,
/// `T`'s columns scaled, `dT` then `X = dT T^T`, and the scores' gradient `dS` (`[C, C]` each, the tensor cores'
/// layout), and two `F32 [C, C]` products.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkWuBwdLayout {
    pub vecs_off: u32,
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

/// The layout of a chunk's WY backward over keys of `key_dim` and values of `value_dim`.
pub fn derive_chunk_wu_bwd_layout(key_dim: u32, value_dim: u32) -> Result<ChunkWuBwdLayout, RecurrencePlanError> {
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
    let k_off = next(c * dk_pad * 2)?;
    let kg_off = next(c * dk_pad * 2)?;
    let v_off = next(c * dv * 2)?;
    let dw_off = next(c * dk_pad * 2)?;
    let du_off = next(c * dv * 2)?;
    let t_off = next(c * c * 2)?;
    let ts_off = next(c * c * 2)?;
    let d16_off = next(c * c * 2)?;
    let s16_off = next(c * c * 2)?;
    let f1_off = next(c * c * 4)?;
    let f2_off = next(c * c * 4)?;
    let total_bytes = at;
    Ok(ChunkWuBwdLayout { vecs_off, k_off, kg_off, v_off, dw_off, du_off, t_off, ts_off, d16_off, s16_off, f1_off, f2_off, total_bytes })
}

/// Plans a chunk's WY backward of `spec` (the delta rule's `ChunkIntra`, a decay a head's or none) against `facts`.
fn plan_chunk_wu_bwd_internal(
    spec: ChunkRecurrenceBwdSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ChunkWuBwdLayout), RecurrencePlanError> {
    let req = spec.req;
    if facts.target_sm != spec.target_sm
        || !matches!(req.kind, RecurrenceKernelKind::ChunkIntra)
        || !req.delta_rule
        || matches!(req.decay, DecayKind::PerKeyDim)
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16) || spec.io_dtype.to_mma_dtype() != req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let width = |dim: u32| (16..=256).contains(&dim) && dim.is_multiple_of(16);
    if req.num_heads == 0 || !width(req.key_dim) || !width(req.value_dim) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if !matches!(req.requested_chunk_size, 0 | CHUNK) {
        return Err(RecurrencePlanError::InvalidChunkSize);
    }
    let bh = u64::from(req.batch) * u64::from(req.num_heads);
    if req.seq_len == 0 || req.seq_len.div_ceil(CHUNK) > CUDA_MAX_GRID_X || bh > u64::from(CUDA_MAX_GRID_YZ)
        || THREADS > facts.max_threads_per_block
    {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let layout = derive_chunk_wu_bwd_layout(req.key_dim, req.value_dim)?;
    if layout.total_bytes > facts.max_smem_bytes {
        return Err(RecurrencePlanError::SmemBudgetExceeded);
    }
    let family = facts.family;
    let tmem_columns = if matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem) { SLICE_COLUMNS } else { 0 };
    let plan = RecurrenceLaunchPlan {
        family,
        chunk_size: CHUNK,
        key_dim: req.key_dim,
        value_block: req.value_dim,
        conv_width: 0,
        stages: 1,
        threads_per_block: THREADS,
        smem_bytes: layout.total_bytes,
        tmem_columns,
        swizzle: SwizzleMode::None,
        v_swizzle: SwizzleMode::None,
        k_outer_box: 1,
        v_outer_box: 1,
    };
    let (c, dk, dv) = (CHUNK, req.key_dim, req.value_dim);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_rec_cwu_bwd_{}_{}_c{c}_dk{dk}_dv{dv}{}{}_{arch}",
        spec.io_dtype.tag(),
        decay_tag(req.decay),
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
    );
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let any = DimConstraint::AnyPos;
    let (eq_bh, eq_t) = (DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::EqArgDim { arg: 0, dim: 1 });
    let fixed = DimConstraint::Fixed;
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let decays = matches!(req.decay, DecayKind::PerHead);
    let mut params = vec![pointer("p_k"), pointer("p_v"), pointer("p_beta")];
    let tokens = |width: u32, same: Option<u8>, mask: u16| FormalBufferSpec {
        dtype_mask: mask, rank: Some(3), dims: [eq_bh, eq_t, fixed(width), any, any], same_dtype_as_arg: same,
    };
    let gates = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, any, any, any], same_dtype_as_arg: None };
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [any, any, fixed(dk), any, any], same_dtype_as_arg: None },
        tokens(dv, Some(0), io_mask),
        gates,
    ];
    if decays {
        params.push(pointer("p_g"));
        arg_specs.push(gates);
    }
    params.extend([pointer("p_a"), pointer("p_dw"), pointer("p_du")]);
    arg_specs.extend([tokens(c, Some(0), io_mask), tokens(dk, Some(0), io_mask), tokens(dv, Some(0), io_mask)]);
    let args = arg_specs.len() as u8;
    let mut ret_specs = vec![tokens(dk, Some(0), io_mask), tokens(dv, Some(0), io_mask), gates];
    params.extend([pointer("p_dk"), pointer("p_dv"), pointer("p_dbeta")]);
    if decays {
        params.push(pointer("p_dg"));
        ret_specs.push(gates);
    }
    let rets = ret_specs.len() as u8;
    params.extend(["p_bh", "p_seq"].map(|name| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) }));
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
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: c, mul: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
        ],
        smem_bytes: layout.total_bytes,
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
            tile_n: 64,
            tile_k: 16,
            stages: 1,
            smem_bytes: layout.total_bytes,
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
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns,
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    };
    Ok((planned, layout))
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
/// [`NvidiaTargetFacts`]: a CTA a chunk of a head, its keys `[BH, T, Dk]`, values `[BH, T, Dv]`, write gates and,
/// with a head's decay, each chunk's cumulative base-2 log decays (`F32 [BH, T]`), each chunk's inverse `T`
/// (`[BH, T, C]`, the WY launch's) and the gradients of `W` and `U`; its results the keys' and values' gradients of
/// the WY form, the write gates' and, with a decay, the cumulative exponents' (`F32 [BH, T]`).
/// With `KB = diag(beta) K 2^g`, `VB = diag(beta) V`, `T = (I + M)^-1`, `M[i, j] = beta_i K_i.K_j 2^(g_i - g_j)`
/// (`j < i`): `dT = (dW (K 2^g)^T + dU V^T) diag(beta)`, the write gates' and exponents' gradients through `KB` and
/// `VB` columns of `T .* dT'` summed, `dM = -tril(T^T dT T^T, -1)`, `dK = (T diag(beta 2^g))^T dW + dS K + dS^T K`
/// with `dS = dM .* beta_i 2^(g_i - g_j)`, `dV = (T diag(beta))^T dU`: no `[C, D]` gradient held apart.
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
    let (c, dk, dv) = (CHUNK, req.key_dim, req.value_dim);
    let dk_pad = align_up(dk, 64);
    let dtype = req.dtype;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let decays = matches!(req.decay, DecayKind::PerHead);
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
    body.extend([
        "ld.param.u32 %r_BH, [p_bh];".into(),
        "ld.param.u32 %r_T, [p_seq];".into(),
        "sub.u32 %r_NC, %r_T, 1;".into(),
        format!("div.u32 %r_NC, %r_NC, {c};"),
        "add.u32 %r_NC, %r_NC, 1;".into(),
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
        format!("mul.lo.u32 %r_valid, %r_cidx, {c};"),
        "sub.u32 %r_valid, %r_T, %r_valid;".into(),
        format!("min.u32 %r_valid, %r_valid, {c};"),
        "sub.u32 %r_last, %r_valid, 1;".into(),
        "mul.wide.u32 %rd_row, %r_bh, %r_T;".into(),
        format!("mul.wide.u32 %rd_tmp, %r_cidx, {c};"),
        "add.u64 %rd_row, %rd_row, %rd_tmp;".into(),
        "mov.u64 %rd_smem, smem_cfwd;".into(),
        "cvt.u32.u64 %r_smem_base, %rd_smem;".into(),
    ]);
    for (reg, off) in [
        ("%r_vec_addr", layout.vecs_off), ("%r_k_addr", layout.k_off), ("%r_kg_addr", layout.kg_off),
        ("%r_v_addr", layout.v_off), ("%r_dw_addr", layout.dw_off), ("%r_du_addr", layout.du_off),
        ("%r_t_addr", layout.t_off), ("%r_ts_addr", layout.ts_off), ("%r_d16_addr", layout.d16_off),
        ("%r_s16_addr", layout.s16_off), ("%r_f1_addr", layout.f1_off), ("%r_f2_addr", layout.f2_off),
    ] {
        body.push(format!("add.u32 {reg}, %r_smem_base, {off};"));
    }
    if is_bw {
        body.extend([
            "add.u32 %r_bar_mma, %r_smem_base, 0;".into(),
            "add.u32 %r_taddr, %r_smem_base, 64;".into(),
            "@!%p_w0 bra L_BW_ALLOC_DONE;".into(),
            format!("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {SLICE_COLUMNS};"),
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
        emit_tcgen05_local_row_map(&mut body, 64, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp");
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }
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
    //    the gradients' sums zeroed; then its keys, `K 2^g`, values, `dW`, `dU` and `T` (a tail's rows zero) and
    //    both products zeroed.
    body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
    body.push("@!%p_in bra L_VEC_DONE;".into());
    body.push("min.u32 %r_lr, %r_tid, %r_last;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_lr;".into());
    body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    if decays {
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
    emit_each_element(&mut body, c, c, "FZ", |body| {
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        for base in ["%r_f1_addr", "%r_f2_addr"] {
            body.push(format!("add.u32 %r_saddr, {base}, %r_soff;"));
            body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
        }
    });
    body.push("bar.sync 0;".into());
    for (src, dst, width, padded, tag) in [
        ("%rd_k", "%r_k_addr", dk, dk_pad, "K"),
        ("%rd_v", "%r_v_addr", dv, dv, "V"),
        ("%rd_dw", "%r_dw_addr", dk, dk_pad, "DW"),
        ("%rd_du", "%r_du_addr", dv, dv, "DU"),
        ("%rd_a", "%r_t_addr", c, c, "T"),
    ] {
        body.push(format!("mul.lo.u64 %rd_src, %rd_row, {};", width * 2));
        body.push(format!("add.u64 %rd_src, %rd_src, {src};"));
        emit_each_element(&mut body, c, padded, tag, |body| {
            body.push(format!("setp.lt.u32 %p_in, %r_lc, {width};"));
            body.push("setp.lt.u32 %p_rowok, %r_lr, %r_valid;".into());
            body.push("and.pred %p_in, %p_in, %p_rowok;".into());
            body.push("mov.b16 %h0, 0;".into());
            body.push(format!("mad.lo.u32 %r_idx, %r_lr, {width}, %r_lc;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 2;".into());
            body.push("add.u64 %rd_ptr, %rd_src, %rd_off;".into());
            body.push("@%p_in ld.global.b16 %h0, [%rd_ptr];".into());
            body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
            emit_tile_addr(body, core_matrix, dst, "%r_lr", "%r_lcb", padded * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
            if tag == "K" {
                // `K 2^g`, the keys `W`'s gradient meets.
                body.push("mov.u32 %r_aptr, %r_saddr;".into());
                if decays {
                    emit_unpack_16_to_f32(body, "%f_kv", dtype);
                    vec_at(body, g_vec, "%r_lr");
                    body.push("ld.shared.f32 %f_gi, [%r_saddr];".into());
                    body.push(format!("{ex2} %f_dg, %f_gi;"));
                    body.push("mul.f32 %f_kv, %f_kv, %f_dg;".into());
                    emit_pack_f32_to_16(body, "%f_kv", dtype);
                }
                body.push(format!("sub.u32 %r_aptr, %r_aptr, {};", layout.k_off));
                body.push(format!("add.u32 %r_aptr, %r_aptr, {};", layout.kg_off));
                body.push("st.shared.b16 [%r_aptr], %h0;".into());
            }
        });
    }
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
    if decays {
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
    //    `dT = tril(F1 diag(beta), -1)` in the tokens' dtype.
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
    emit_each_element(&mut body, c, c, "DT", |body| {
        product_at(body, "%r_f1_addr", "%r_lr", "%r_lc");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        vec_at(body, b_vec, "%r_lc");
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("mul.f32 %f_tmp, %f_tmp, %f_kv;".into());
        body.push("setp.lt.u32 %p_in, %r_lc, %r_lr;".into());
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
    emit_each_element(&mut body, c, c, "XP", |body| {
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

    // 5. `F1 = T^T X` (`dM` its negated strict lower part) and `F2 = K K^T`, the keys' Gram matrix.
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, dtype, c, c, "%r_t_addr", 0, c * 2, true, "%r_d16_addr", 0, c * 2, true, false,
        false, "WB_TX",
    );
    emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f1_addr", 0, 0, c, SmemAccumMode::Add, "WB_TX");
    body.push("bar.sync 0;".into());
    emit_rec_bwd_tc_mma_ss(
        &mut body, family, SLICE, dtype, c, dk_pad, "%r_k_addr", 0, dk_pad * 2, false, "%r_k_addr", 0, dk_pad * 2,
        false, false, false, "WB_G",
    );
    emit_drain_tc_to_smem_f32(&mut body, family, c, "%r_f2_addr", 0, 0, c, SmemAccumMode::Add, "WB_G");
    body.push("bar.sync 0;".into());

    // `P[i, j] = dM[i, j] G[i, j] 2^(g_i - g_j)` into `%f_tmp` and the pair's exponent's power into `%f_dg`.
    let pair = |body: &mut Vec<String>, row: &str, col: &str| {
        product_at(body, "%r_f1_addr", row, col);
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push("neg.f32 %f_qv, %f_qv;".into());
        product_at(body, "%r_f2_addr", row, col);
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("mul.f32 %f_tmp, %f_qv, %f_kv;".into());
        body.push("mov.f32 %f_dg, 0f3f800000;".into());
        if decays {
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
    vec_at(&mut body, b_vec, "%r_tid");
    body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
    body.push("mov.f32 %f_sum, 0f00000000;".into());
    body.push("mov.u32 %r_d, 0;".into());
    body.push("L_ROW:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {c};"));
    body.push("@%p_ddone bra L_ROW_E;".into());
    body.push("mov.f32 %f_tmp, 0f00000000;".into());
    body.push("mov.f32 %f_qv, 0f00000000;".into());
    body.push("setp.ge.u32 %p_oob_s, %r_d, %r_tid;".into());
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
    body.push("add.u32 %r_d, %r_d, 1;".into());
    body.push("bra L_ROW;".into());
    body.push("L_ROW_E:".into());
    vec_at(&mut body, db_vec, "%r_tid");
    body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
    body.push("add.f32 %f_tmp, %f_tmp, %f_sum;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    if decays {
        vec_at(&mut body, dg_vec, "%r_tid");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("mul.f32 %f_sum, %f_sum, %f_old;".into());
        body.push(format!("fma.rn.f32 %f_tmp, %f_sum, {ln2}, %f_tmp;"));
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push("L_ROW_DONE:".into());
    body.push("bar.sync 0;".into());
    // 7. A column a thread: the exponent's gradient through `M`'s later tokens, `-ln 2 sum_{i > j} beta_i P[i, j]`.
    if decays {
        body.push(format!("setp.lt.u32 %p_in, %r_tid, {c};"));
        body.push("@!%p_in bra L_COL_DONE;".into());
        body.push("mov.f32 %f_sum, 0f00000000;".into());
        body.push("add.u32 %r_d, %r_tid, 1;".into());
        body.push("L_COL:".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {c};"));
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
    }

    // `T`'s columns scaled by `beta_c 2^g_c` (`decayed`) or `beta_c`, in the tokens' dtype.
    let scaled_t = |body: &mut Vec<String>, decayed: bool, tag: &str| {
        emit_each_element(body, c, c, tag, |body| {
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
            emit_tile_addr(body, core_matrix, "%r_ts_addr", "%r_lr", "%r_lcb", c * 2);
            body.push("st.shared.b16 [%r_saddr], %h0;".into());
        });
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
    };

    // 8. `dK = (T diag(beta 2^g))^T dW + dS K + dS^T K` a slice of keys at a time, the three products together.
    scaled_t(&mut body, decays, "TSK");
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", dk * 2));
    body.push("add.u64 %rd_dst, %rd_dst, %rd_dk;".into());
    let mut off = 0;
    while off < dk_pad {
        let n = (dk_pad - off).min(64);
        let keys = slice_byte_offset(off, dk_pad * 2, true, core_matrix);
        let at = format!("DK{off}");
        for (a, a_row, a_mn, b, accumulate, continues, part) in [
            ("%r_ts_addr", c * 2, true, "%r_dw_addr", false, true, "W"),
            ("%r_s16_addr", c * 2, false, "%r_k_addr", true, true, "S"),
            ("%r_s16_addr", c * 2, true, "%r_k_addr", true, false, "ST"),
        ] {
            emit_rec_bwd_tc_mma_ss(
                &mut body, family, SLICE, dtype, n, c, a, 0, a_row, a_mn, b, keys, dk_pad * 2, true, accumulate,
                continues, &format!("{at}_{part}"),
            );
        }
        emit_store_product(&mut body, family, dtype, n, off, dk, &at);
        body.push("bar.sync 0;".into());
        off += n;
    }

    // 9. `dV = (T diag(beta))^T dU` a slice of values at a time.
    scaled_t(&mut body, false, "TSV");
    body.push(format!("mul.lo.u64 %rd_dst, %rd_row, {};", dv * 2));
    body.push("add.u64 %rd_dst, %rd_dst, %rd_dv;".into());
    let mut off = 0;
    while off < dv {
        let n = (dv - off).min(64);
        let values = slice_byte_offset(off, dv * 2, true, core_matrix);
        let at = format!("DV{off}");
        emit_rec_bwd_tc_mma_ss(
            &mut body, family, SLICE, dtype, n, c, "%r_ts_addr", 0, c * 2, true, "%r_du_addr", values, dv * 2, true,
            false, false, &at,
        );
        emit_store_product(&mut body, family, dtype, n, off, dv, &at);
        body.push("bar.sync 0;".into());
        off += n;
    }

    // 10. The write gates' and exponents' gradients of the chunk's tokens.
    body.push("setp.lt.u32 %p_rowok, %r_tid, %r_valid;".into());
    body.push("@!%p_rowok bra L_VOUT_DONE;".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_tid;".into());
    body.push("add.u64 %rd_off, %rd_row, %rd_tmp;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    let outputs: &[(u32, &str)] = if decays { &[(db_vec, "%rd_dbeta"), (dg_vec, "%rd_dg")] } else { &[(db_vec, "%rd_dbeta")] };
    for &(off, dst) in outputs {
        vec_at(&mut body, off, "%r_tid");
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push(format!("add.u64 %rd_ptr, {dst}, %rd_off;"));
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
    }
    body.push("L_VOUT_DONE:".into());
    if is_bw {
        let end = body.len();
        insert_tmem_free(&mut body, end, ("%r_tmem", SLICE_COLUMNS), 1, "%p_w0");
    }
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = ["%f_tmp", "%f_old", "%f_sum", "%f_qv", "%f_kv", "%f_gi", "%f_gj", "%f_dg"]
        .map(String::from)
        .into();
    f32_names.extend((0..32).map(|i| format!("%f_c{i}")));
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_t0", "%p_w0", "%p_oob", "%p_done", "%p_in", "%p_oob_s", "%p_ddone", "%p_lrow_ok", "%p_acc", "%p_wait", "%p_rowok"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_idesc", "%r_tmem", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1", "%r_pk0", "%r_pk1", "%r_pk2", "%r_pk3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_T", "%r_NC", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_cidx", "%r_valid", "%r_last",
                "%r_smem_base", "%r_vec_addr", "%r_k_addr", "%r_kg_addr", "%r_v_addr", "%r_dw_addr", "%r_du_addr",
                "%r_t_addr", "%r_ts_addr", "%r_d16_addr", "%r_s16_addr", "%r_f1_addr", "%r_f2_addr", "%r_bar_mma",
                "%r_taddr", "%r_tmem_row", "%r_tcol", "%r_lrow", "%r_turn", "%r_tmp", "%r_grp", "%r_clane", "%r_c2",
                "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow",
                "%r_lm_atcol", "%r_i", "%r_d", "%r_lr", "%r_lc", "%r_lcb", "%r_dr", "%r_dc", "%r_idx", "%r_soff",
                "%r_saddr", "%r_aptr", "%r_cvt", "%r_cm_rg", "%r_cm_rl", "%r_cm_cg", "%r_cm_cl", "%r_cm_o", "%r_da",
                "%r_db", "%r_ar", "%r_ac", "%r_br", "%r_ld",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_k", "%rd_v", "%rd_beta", "%rd_g", "%rd_a", "%rd_dw", "%rd_du", "%rd_dk", "%rd_dv", "%rd_dbeta",
                "%rd_dg", "%rd_smem", "%rd_row", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_src", "%rd_dst",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];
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
    use crate::codegen::recurrence::plan::RecurrencePlanRequest;
    use crate::codegen::reduction::ReductionIoDType;

    fn wu_spec(sm: TargetSm, decay: DecayKind, heads: u32, seq_len: u32, key_dim: u32, value_dim: u32) -> ChunkRecurrenceBwdSpec {
        ChunkRecurrenceBwdSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkIntra,
                dtype: MmaDType::Bf16,
                decay,
                delta_rule: true,
                batch: 1,
                seq_len,
                num_heads: heads,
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

    /// Each chunk's `W` and `U` in float64 from the operands as the launch reads them (`bf16` keys and values), the
    /// inverse and the scaled keys and values rounded to bf16 where the launch's tensor cores read them.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        k: &[f32], v: &[f32], beta: &[f32], g: &[f32], decay: DecayKind, heads: usize, t: usize, dk: usize, dv: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let c = CHUNK as usize;
        let (mut w, mut u, mut inverse) = (vec![0.0; heads * t * dk], vec![0.0; heads * t * dv], vec![0.0; heads * t * c]);
        for h in 0..heads {
            for start in (0..t).step_by(c) {
                let n = c.min(t - start);
                let row = |i: usize| h * t + start + i;
                let exponent = |i: usize, d: usize| match decay {
                    DecayKind::None => 0.0,
                    DecayKind::PerHead => f64::from(g[row(i)]),
                    DecayKind::PerKeyDim => f64::from(g[row(i) * dk + d]),
                };
                let mut a = vec![vec![0.0f64; n]; n];
                for i in 0..n {
                    for j in 0..i {
                        let sum: f64 = (0..dk)
                            .map(|d| {
                                f64::from(k[row(i) * dk + d]) * f64::from(k[row(j) * dk + d])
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
                            .map(|j| {
                                bf16(inv[i][j])
                                    * bf16(f64::from(beta[row(j)]) * f64::from(k[row(j) * dk + d]) * exponent(j, d).exp2())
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

    /// A chunk's WY launch on every family's tensor cores against float64: two heads over 100 tokens, a whole chunk
    /// and a tail of 36, unit keys of 32 (padded to 64 for the tensor cores), write gates in (0, 1) and each
    /// chunk's cumulative decays a head's, a key dimension's or none; values of 48, a slice narrower than 64.
    #[test]
    fn a_chunks_wy_form_matches_float64_on_every_family() {
        let (heads, t, dk, dv) = (2usize, 100usize, 32usize, 48usize);
        let mut state = 0x9e37_79b9u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let mut k: Vec<f32> = (0..heads * t * dk).map(|_| (draw() - 0.5) as f32).collect();
        for row in k.chunks_mut(dk) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x = bf16(f64::from(*x / norm)) as f32);
        }
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        for (decay, per_token) in [(DecayKind::None, 0), (DecayKind::PerHead, 1), (DecayKind::PerKeyDim, dk)] {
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
            let (want_w, want_u, want_a) = reference(&k, &v, &beta, &g, decay, heads, t, dk, dv);
            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                let kernel = emit_recurrence_chunk_fwd_wu_ptx(wu_spec(sm, decay, heads as u32, t as u32, dk as u32, dv as u32))
                    .unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_v", ParamVal::Buf(1)), ("p_beta", ParamVal::Buf(2))];
                let mut buffers = vec![bf16_bytes(&k), bf16_bytes(&v), f32_bytes(&beta)];
                if per_token > 0 {
                    params.push(("p_g", ParamVal::Buf(3)));
                    buffers.push(f32_bytes(&g));
                }
                let at = buffers.len();
                params.extend([
                    ("p_w", ParamVal::Buf(at)),
                    ("p_u", ParamVal::Buf(at + 1)),
                    ("p_a", ParamVal::Buf(at + 2)),
                    ("p_bh", ParamVal::U32(heads as u32)),
                    ("p_seq", ParamVal::U32(t as u32)),
                ]);
                buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * CHUNK as usize * 2]]);
                let ran = run_ptx_grid(
                    &kernel.ptx_text,
                    [(t as u32).div_ceil(CHUNK), heads as u32],
                    kernel.threads_per_block,
                    kernel.smem_bytes,
                    &params,
                    buffers,
                );
                for (name, got, want) in [
                    ("W", read_bf16s(&ran.buffers[at]), &want_w),
                    ("U", read_bf16s(&ran.buffers[at + 1]), &want_u),
                    ("T", read_bf16s(&ran.buffers[at + 2]), &want_a),
                ] {
                    for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                            "{sm:?} {decay:?} {name}[{index}] = {got}, float64 {want}"
                        );
                    }
                }
            }
        }
    }

    fn h_spec(sm: TargetSm, decay: DecayKind, heads: u32, seq_len: u32, key_dim: u32, value_dim: u32) -> ChunkRecurrenceBwdSpec {
        let mut spec = wu_spec(sm, decay, heads, seq_len, key_dim, value_dim);
        spec.req.kind = RecurrenceKernelKind::ChunkState;
        spec.req.has_state_in = true;
        spec.req.has_state_out = true;
        spec
    }

    /// The delta rule's state launch on every family against float64 over the WY launch's own `W` and `U`: two heads
    /// over 100 tokens (a chunk and a tail of 36), an entering state, keys of 32 and values of 48, each chunk's
    /// cumulative decays a head's, a key dimension's or none. Its entering states, `V_new` and final state each
    /// within the bf16 rounding the launch's tensor cores read (`H_c`, `V_new`, the decayed keys).
    #[test]
    fn the_delta_rules_chunked_states_match_float64_on_every_family() {
        let (heads, t, dk, dv) = (2usize, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let nc = t.div_ceil(c);
        let mut state = 0x2545_f491u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let mut k: Vec<f32> = (0..heads * t * dk).map(|_| (draw() - 0.5) as f32).collect();
        for row in k.chunks_mut(dk) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x = bf16(f64::from(*x / norm)) as f32);
        }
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
            // `W` and `U` from the WY launch, as the state launch reads them.
            let wu = emit_recurrence_chunk_fwd_wu_ptx(wu_spec(TargetSm::Sm80, decay, heads as u32, t as u32, dk as u32, dv as u32)).unwrap();
            let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_v", ParamVal::Buf(1)), ("p_beta", ParamVal::Buf(2))];
            let mut buffers = vec![bf16_bytes(&k), bf16_bytes(&v), f32_bytes(&beta)];
            if per_token > 0 {
                params.push(("p_g", ParamVal::Buf(3)));
                buffers.push(f32_bytes(&g));
            }
            let at = buffers.len();
            params.extend([
                ("p_w", ParamVal::Buf(at)),
                ("p_u", ParamVal::Buf(at + 1)),
                ("p_a", ParamVal::Buf(at + 2)),
                ("p_bh", ParamVal::U32(heads as u32)),
                ("p_seq", ParamVal::U32(t as u32)),
            ]);
            buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
            let ran = run_ptx_grid(&wu.ptx_text, [nc as u32, heads as u32], wu.threads_per_block, wu.smem_bytes, &params, buffers);
            let (w, u) = (read_bf16s(&ran.buffers[at]), read_bf16s(&ran.buffers[at + 1]));

            // Float64 over the same `W` and `U`.
            let exponent = |h: usize, i: usize, d: usize| match decay {
                DecayKind::None => 0.0,
                DecayKind::PerHead => f64::from(g[h * t + i]),
                DecayKind::PerKeyDim => f64::from(g[(h * t + i) * dk + d]),
            };
            let (mut want_hc, mut want_vn, mut want_hf) = (vec![0.0f64; heads * nc * dk * dv], vec![0.0f64; heads * t * dv], vec![0.0f64; heads * dk * dv]);
            for h in 0..heads {
                let mut hs: Vec<f64> = h0[h * dk * dv..(h + 1) * dk * dv].iter().map(|&x| f64::from(x)).collect();
                for chunk in 0..nc {
                    let start = chunk * c;
                    let n = c.min(t - start);
                    want_hc[(h * nc + chunk) * dk * dv..][..dk * dv].copy_from_slice(&hs);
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
                                .map(|i| bf16(f64::from(k[(h * t + start + i) * dk + d]) * (fall - exponent(h, start + i, d)).exp2()) * vn[i * dv + e])
                                .sum();
                            hs[d * dv + e] = hs[d * dv + e] * fall.exp2() + update;
                        }
                    }
                }
                want_hf[h * dk * dv..][..dk * dv].copy_from_slice(&hs);
            }

            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                let kernel = emit_recurrence_chunk_fwd_h_ptx(h_spec(sm, decay, heads as u32, t as u32, dk as u32, dv as u32))
                    .unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                let mut params = vec![("p_k", ParamVal::Buf(0)), ("p_w", ParamVal::Buf(1)), ("p_u", ParamVal::Buf(2))];
                let mut buffers = vec![bf16_bytes(&k), bf16_bytes(&w), bf16_bytes(&u)];
                if per_token > 0 {
                    params.push(("p_g", ParamVal::Buf(buffers.len())));
                    buffers.push(f32_bytes(&g));
                }
                params.push(("p_h0", ParamVal::Buf(buffers.len())));
                buffers.push(f32_bytes(&h0));
                let at = buffers.len();
                params.extend([
                    ("p_h_chunks", ParamVal::Buf(at)),
                    ("p_v_new", ParamVal::Buf(at + 1)),
                    ("p_h_final", ParamVal::Buf(at + 2)),
                    ("p_bh", ParamVal::U32(heads as u32)),
                    ("p_seq", ParamVal::U32(t as u32)),
                ]);
                buffers.extend([vec![0u8; heads * nc * dk * dv * 4], vec![0u8; heads * t * dv * 2], vec![0u8; heads * dk * dv * 4]]);
                let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[1] else { panic!("a head's value blocks") };
                let ran = run_ptx_grid(&kernel.ptx_text, [heads as u32, blocks], kernel.threads_per_block, kernel.smem_bytes, &params, buffers);
                for (name, got, want) in [
                    ("H_c", read_f32s(&ran.buffers[at]), &want_hc),
                    ("V_new", read_bf16s(&ran.buffers[at + 1]), &want_vn),
                    ("H_final", read_f32s(&ran.buffers[at + 2]), &want_hf),
                ] {
                    for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                            "{sm:?} {decay:?} {name}[{index}] = {got}, float64 {want}"
                        );
                    }
                }
            }
        }
    }

    /// Runs `kernel` over `grid` with `params` naming `buffers` in order and the head and token counts, returning its
    /// buffers.
    fn launch(kernel: &GeneratedKernel, grid: [u32; 3], names: &[&str], buffers: Vec<Vec<u8>>, heads: usize, t: usize) -> Vec<Vec<u8>> {
        let mut params: Vec<(&str, ParamVal)> = names.iter().enumerate().map(|(index, &name)| (name, ParamVal::Buf(index))).collect();
        params.extend([("p_bh", ParamVal::U32(heads as u32)), ("p_seq", ParamVal::U32(t as u32))]);
        run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &params, buffers).buffers
    }

    /// A chunk's output launch on every family against float64 over the state launch's own entering states and
    /// `V_new` (the WY and state launches chained before it): two heads over 100 tokens, queries and keys of 32, values
    /// of 48, each chunk's cumulative decays a head's, a key dimension's or none; within the bf16 rounding its tensor
    /// cores read (the entering state, the decayed queries, the scores).
    #[test]
    fn a_chunks_output_matches_float64_on_every_family() {
        let (heads, t, dk, dv) = (2usize, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let nc = t.div_ceil(c);
        let mut state = 0x6a09_e667u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let unit = |draw: &mut dyn FnMut() -> f64| {
            let mut x: Vec<f32> = (0..heads * t * dk).map(|_| (draw() - 0.5) as f32).collect();
            for row in x.chunks_mut(dk) {
                let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                row.iter_mut().for_each(|x| *x = bf16(f64::from(*x / norm)) as f32);
            }
            x
        };
        let (q, k) = (unit(&mut draw), unit(&mut draw));
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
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
            let gates: Vec<Vec<u8>> = if per_token > 0 { vec![f32_bytes(&g)] } else { Vec::new() };
            let named = |names: &[&'static str]| -> Vec<&'static str> {
                let mut all = names.to_vec();
                if per_token > 0 {
                    all.push("p_g");
                }
                all
            };
            let spec = |kind: RecurrenceKernelKind| {
                let mut spec = wu_spec(TargetSm::Sm80, decay, heads as u32, t as u32, dk as u32, dv as u32);
                spec.req.kind = kind;
                spec
            };
            let wu = emit_recurrence_chunk_fwd_wu_ptx(spec(RecurrenceKernelKind::ChunkIntra)).unwrap();
            let mut buffers = vec![bf16_bytes(&k), bf16_bytes(&v), f32_bytes(&beta)];
            buffers.extend(gates.clone());
            buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
            let mut names = named(&["p_k", "p_v", "p_beta"]);
            names.extend(["p_w", "p_u", "p_a"]);
            let ran = launch(&wu, [nc as u32, heads as u32, 1], &names, buffers, heads, t);
            let (w, u) = (ran[ran.len() - 3].clone(), ran[ran.len() - 2].clone());
            let states = emit_recurrence_chunk_fwd_h_ptx(spec(RecurrenceKernelKind::ChunkState)).unwrap();
            let GridDimRule::Fixed(blocks) = states.formal_abi.grid_rules[1] else { panic!("a head's value blocks") };
            let mut buffers = vec![bf16_bytes(&k), w, u];
            buffers.extend(gates.clone());
            buffers.extend([vec![0u8; heads * nc * dk * dv * 4], vec![0u8; heads * t * dv * 2]]);
            let mut names = named(&["p_k", "p_w", "p_u"]);
            names.extend(["p_h_chunks", "p_v_new"]);
            let ran = launch(&states, [heads as u32, blocks, 1], &names, buffers, heads, t);
            let (hc_bytes, vn_bytes) = (ran[ran.len() - 2].clone(), ran[ran.len() - 1].clone());
            let (hc, vn) = (read_f32s(&hc_bytes), read_bf16s(&vn_bytes));

            let exponent = |h: usize, i: usize, d: usize| match decay {
                DecayKind::None => 0.0,
                DecayKind::PerHead => f64::from(g[h * t + i]),
                DecayKind::PerKeyDim => f64::from(g[(h * t + i) * dk + d]),
            };
            let mut want = vec![0.0f64; heads * t * dv];
            for h in 0..heads {
                for i in 0..t {
                    let (chunk, start) = (i / c, i / c * c);
                    let scores: Vec<f64> = (start..=i)
                        .map(|j| {
                            bf16((0..dk)
                                .map(|d| f64::from(q[(h * t + i) * dk + d]) * f64::from(k[(h * t + j) * dk + d]) * (exponent(h, i, d) - exponent(h, j, d)).exp2())
                                .sum())
                        })
                        .collect();
                    for e in 0..dv {
                        let inter: f64 = (0..dk)
                            .map(|d| bf16(f64::from(q[(h * t + i) * dk + d]) * exponent(h, i, d).exp2()) * bf16(f64::from(hc[((h * nc + chunk) * dk + d) * dv + e])))
                            .sum();
                        let intra: f64 = (start..=i).map(|j| scores[j - start] * f64::from(vn[(h * t + j) * dv + e])).sum();
                        want[(h * t + i) * dv + e] = inter + intra;
                    }
                }
            }
            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                let mut output = spec(RecurrenceKernelKind::ChunkOutput);
                output.target_sm = sm;
                let kernel = emit_recurrence_chunk_fwd_o_ptx(output).unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                let GridDimRule::Fixed(blocks) = kernel.formal_abi.grid_rules[2] else { panic!("a head's value blocks") };
                let mut buffers = vec![bf16_bytes(&q), bf16_bytes(&k), vn_bytes.clone(), hc_bytes.clone()];
                buffers.extend(gates.clone());
                buffers.push(vec![0u8; heads * t * dv * 2]);
                let mut names = named(&["p_q", "p_k", "p_v_new", "p_h_chunks"]);
                names.push("p_out");
                let ran = launch(&kernel, [nc as u32, heads as u32, blocks], &names, buffers, heads, t);
                for (index, (&got, &want)) in read_bf16s(&ran[ran.len() - 1]).iter().zip(want.iter()).enumerate() {
                    assert!(
                        (f64::from(got) - want).abs() <= 2e-2 * want.abs().max(1.0),
                        "{sm:?} {decay:?} O[{index}] = {got}, float64 {want}"
                    );
                }
            }
        }
    }

    /// A chunk's WY form in float64 (`W = T diag(beta) K 2^g`, `U = T diag(beta) V`, `T = (I + M)^-1`), a chunk at a
    /// time from `start` of `n` tokens of one head: `(w [n, dk], u [n, dv])`.
    #[allow(clippy::too_many_arguments)]
    fn wy64(k: &[f64], v: &[f64], beta: &[f64], g: &[f64], n: usize, dk: usize, dv: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut inv = vec![0.0f64; n * n];
        for i in 0..n {
            inv[i * n + i] = 1.0;
            for j in 0..i {
                let m = |a: usize, b: usize| beta[a] * (0..dk).map(|d| k[a * dk + d] * k[b * dk + d]).sum::<f64>() * (g[a] - g[b]).exp2();
                inv[i * n + j] = -(m(i, j) + (j + 1..i).map(|l| m(i, l) * inv[l * n + j]).sum::<f64>());
            }
        }
        let mut w = vec![0.0f64; n * dk];
        let mut u = vec![0.0f64; n * dv];
        for i in 0..n {
            for j in 0..=i {
                let t = inv[i * n + j];
                for d in 0..dk {
                    w[i * dk + d] += t * beta[j] * k[j * dk + d] * g[j].exp2();
                }
                for e in 0..dv {
                    u[i * dv + e] += t * beta[j] * v[j * dv + e];
                }
            }
        }
        (w, u, inv)
    }

    /// The WY form's gradients in float64 of `<dW, W> + <dU, U>` over one chunk: `(dk, dv, dbeta, dg)`.
    #[allow(clippy::too_many_arguments)]
    fn wy64_grad(
        k: &[f64], v: &[f64], beta: &[f64], g: &[f64], dw: &[f64], du: &[f64], n: usize, dk: usize, dv: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (_, _, t) = wy64(k, v, beta, g, n, dk, dv);
        let kb = |j: usize, d: usize| beta[j] * k[j * dk + d] * g[j].exp2();
        let vb = |j: usize, e: usize| beta[j] * v[j * dv + e];
        let (mut gk, mut gv, mut gb, mut gg) = (vec![0.0; n * dk], vec![0.0; n * dv], vec![0.0; n], vec![0.0; n]);
        // Through `KB` and `VB`: `dKB = T^T dW`, `dVB = T^T dU`.
        for j in 0..n {
            for d in 0..dk {
                let dkb: f64 = (j..n).map(|i| t[i * n + j] * dw[i * dk + d]).sum();
                gk[j * dk + d] += dkb * beta[j] * g[j].exp2();
                gb[j] += dkb * k[j * dk + d] * g[j].exp2();
                gg[j] += dkb * kb(j, d) * std::f64::consts::LN_2;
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
                let gram: f64 = (0..dk).map(|d| k[i * dk + d] * k[j * dk + d]).sum();
                let e = (g[i] - g[j]).exp2();
                let m = beta[i] * gram * e;
                gb[i] += dm * gram * e;
                gg[i] += dm * m * std::f64::consts::LN_2;
                gg[j] -= dm * m * std::f64::consts::LN_2;
                for d in 0..dk {
                    gk[i * dk + d] += dm * beta[i] * e * k[j * dk + d];
                    gk[j * dk + d] += dm * beta[i] * e * k[i * dk + d];
                }
            }
        }
        (gk, gv, gb, gg)
    }

    /// The float64 WY gradient checked against central differences of `<dW, W> + <dU, U>` at a few coordinates,
    /// then a chunk's WY backward on every family against it: two heads over 100 tokens (a chunk and a tail of 36),
    /// keys of 32, values of 48, each chunk's cumulative decays a head's or none, `T` the WY launch's own; each
    /// gradient within the bf16 rounding the launch's tensor cores read, relative to its largest entry.
    #[test]
    fn a_chunks_wy_backward_matches_float64_on_every_family() {
        let (heads, t, dk, dv) = (2usize, 100usize, 32usize, 48usize);
        let c = CHUNK as usize;
        let nc = t.div_ceil(c);
        let mut state = 0xbb67_ae85u32;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        let mut k: Vec<f32> = (0..heads * t * dk).map(|_| (draw() - 0.5) as f32).collect();
        for row in k.chunks_mut(dk) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x = bf16(f64::from(*x / norm)) as f32);
        }
        let v: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() * 2.0 - 1.0) as f32).collect();
        let beta: Vec<f32> = (0..heads * t).map(|_| (0.1 + 0.8 * draw()) as f32).collect();
        let dw: Vec<f32> = (0..heads * t * dk).map(|_| bf16(draw() - 0.5) as f32).collect();
        let du: Vec<f32> = (0..heads * t * dv).map(|_| bf16(draw() - 0.5) as f32).collect();
        for (decay, decays) in [(DecayKind::None, false), (DecayKind::PerHead, true)] {
            let mut g = vec![0.0f32; heads * t];
            if decays {
                for h in 0..heads {
                    let mut sum = 0.0f32;
                    for i in 0..t {
                        if i % c == 0 {
                            sum = 0.0;
                        }
                        sum -= (0.02 + 0.1 * draw()) as f32;
                        g[h * t + i] = sum;
                    }
                }
            }
            // Float64 gradients a chunk at a time, the first checked against central differences.
            let wide = |x: &[f32]| x.iter().map(|&y| f64::from(y)).collect::<Vec<f64>>();
            let (k64, v64, b64, g64, dw64, du64) = (wide(&k), wide(&v), wide(&beta), wide(&g), wide(&dw), wide(&du));
            let (mut want_dk, mut want_dv, mut want_db, mut want_dg) =
                (vec![0.0; heads * t * dk], vec![0.0; heads * t * dv], vec![0.0; heads * t], vec![0.0; heads * t]);
            for h in 0..heads {
                for chunk in 0..nc {
                    let (start, n) = (h * t + chunk * c, c.min(t - chunk * c));
                    let span = |x: &[f64], width: usize| x[start * width..(start + n) * width].to_vec();
                    let (kc, vc, bc, gc, dwc, duc) = (span(&k64, dk), span(&v64, dv), span(&b64, 1), span(&g64, 1), span(&dw64, dk), span(&du64, dv));
                    let (gk, gv, gb, gg) = wy64_grad(&kc, &vc, &bc, &gc, &dwc, &duc, n, dk, dv);
                    if h == 0 && chunk == 0 {
                        let loss = |kc: &[f64], vc: &[f64], bc: &[f64], gc: &[f64]| {
                            let (w, u, _) = wy64(kc, vc, bc, gc, n, dk, dv);
                            w.iter().zip(&dwc).map(|(a, b)| a * b).sum::<f64>() + u.iter().zip(&duc).map(|(a, b)| a * b).sum::<f64>()
                        };
                        let step = 1e-6;
                        let central = |which: usize, at: usize| {
                            let mut parts = [kc.clone(), vc.clone(), bc.clone(), gc.clone()];
                            parts[which][at] += step;
                            let up = loss(&parts[0], &parts[1], &parts[2], &parts[3]);
                            parts[which][at] -= 2.0 * step;
                            let down = loss(&parts[0], &parts[1], &parts[2], &parts[3]);
                            (up - down) / (2.0 * step)
                        };
                        for (which, at, analytic) in [(0, 7, gk[7]), (0, 40 * dk + 3, gk[40 * dk + 3]), (1, 11, gv[11]), (2, 5, gb[5]), (2, 50, gb[50]), (3, 9, gg[9]), (3, 60, gg[60])] {
                            if which == 3 && !decays {
                                continue;
                            }
                            let numeric = central(which, at);
                            assert!((numeric - analytic).abs() <= 1e-5 * numeric.abs().max(1.0), "{decay:?} part {which}[{at}]: {analytic} vs {numeric}");
                        }
                    }
                    want_dk[start * dk..][..n * dk].copy_from_slice(&gk);
                    want_dv[start * dv..][..n * dv].copy_from_slice(&gv);
                    want_db[start..][..n].copy_from_slice(&gb);
                    want_dg[start..][..n].copy_from_slice(&gg);
                }
            }

            let gates: Vec<Vec<u8>> = if decays { vec![f32_bytes(&g)] } else { Vec::new() };
            let spec = |kind: RecurrenceKernelKind, sm: TargetSm| {
                let mut spec = wu_spec(sm, decay, heads as u32, t as u32, dk as u32, dv as u32);
                spec.req.kind = kind;
                spec
            };
            let wu = emit_recurrence_chunk_fwd_wu_ptx(spec(RecurrenceKernelKind::ChunkIntra, TargetSm::Sm80)).unwrap();
            let mut buffers = vec![bf16_bytes(&k), bf16_bytes(&v), f32_bytes(&beta)];
            buffers.extend(gates.clone());
            buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * c * 2]]);
            let mut names = vec!["p_k", "p_v", "p_beta"];
            if decays {
                names.push("p_g");
            }
            names.extend(["p_w", "p_u", "p_a"]);
            let ran = launch(&wu, [nc as u32, heads as u32, 1], &names, buffers, heads, t);
            let a = ran[ran.len() - 1].clone();
            for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm103a] {
                let kernel = emit_recurrence_chunk_wu_bwd_ptx(spec(RecurrenceKernelKind::ChunkIntra, sm))
                    .unwrap_or_else(|e| panic!("{sm:?} {decay:?}: {e:?}"));
                let mut buffers = vec![bf16_bytes(&k), bf16_bytes(&v), f32_bytes(&beta)];
                buffers.extend(gates.clone());
                buffers.extend([a.clone(), bf16_bytes(&dw), bf16_bytes(&du)]);
                buffers.extend([vec![0u8; heads * t * dk * 2], vec![0u8; heads * t * dv * 2], vec![0u8; heads * t * 4]]);
                let mut names = vec!["p_k", "p_v", "p_beta"];
                if decays {
                    names.push("p_g");
                }
                names.extend(["p_a", "p_dw", "p_du", "p_dk", "p_dv", "p_dbeta"]);
                if decays {
                    names.push("p_dg");
                    buffers.push(vec![0u8; heads * t * 4]);
                }
                let ran = launch(&kernel, [nc as u32, heads as u32, 1], &names, buffers, heads, t);
                let at = names.iter().position(|&name| name == "p_dk").unwrap();
                let mut results = vec![
                    ("dK", read_bf16s(&ran[at]), &want_dk),
                    ("dV", read_bf16s(&ran[at + 1]), &want_dv),
                    ("dbeta", read_f32s(&ran[at + 2]), &want_db),
                ];
                if decays {
                    results.push(("dg", read_f32s(&ran[at + 3]), &want_dg));
                }
                for (name, got, want) in results {
                    let scale = want.iter().fold(1.0f64, |m, x| m.max(x.abs()));
                    for (index, (&got, &want)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (f64::from(got) - want).abs() <= 3e-2 * scale,
                            "{sm:?} {decay:?} {name}[{index}] = {got}, float64 {want} (largest {scale})"
                        );
                    }
                }
            }
        }
    }
}
