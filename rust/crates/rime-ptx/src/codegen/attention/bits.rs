//! A selection's keys packed as bits: QSA's `selected_bits`, Dew's `packed_bits` (row 20095), `#![forbid(unsafe_code)]`.
//!
//! The words `[B, W, Q]` (bit `b` of word `w` key `32 w + b`) of a selection `chosen [B, Q, T]` (a byte a choice, not 0
//! where chosen): key `k`'s bit is its entry's choice (`entry [B, 32 W]`, an entry outside `[0, T)` none's), or that
//! `k` lies in its query's own run (`own [B, Q, 2]`, `[start, end)`, where given); and where the documents of queries
//! and keys are given (`[B, Q]`, `[B, 32 W]`), only for the queries of its id, a key of id 0 for none.
//!
//! A CTA of 128 threads takes a row's 64 queries and 8 words: thread `t` the query `t mod 64` and four of the words,
//! the first four or the last. The 256 keys' entries (and ids) come into shared memory once; each thread then gathers
//! its query's choice of each of its 128 keys from the query's row of the selection, sets the bits of a word in a
//! register, and stores its words, consecutive threads consecutive queries. With documents, a CTA whose queries' ids
//! and keys' ids share no id (by the bounds of the ids that are not 0) stores zeros without reading the selection.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;
use rime_facts::work::{Work, launch_seconds};

use crate::codegen::abi::{DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, dtype_bit};
use crate::codegen::attention::decode::{PlannedAttentionKernel, legalize_attention_request};
use crate::codegen::attention::plan::{AttentionLaunchPlan, AttentionPlanError, CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cost;
use crate::codegen::ir::{GeneratedKernel, MmaDType, PtxParam, PtxParamKind, PtxRegDecl, PtxType, SwizzleMode};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::ratchet::Emitter;
use crate::codegen::tma::BufferDType;

/// The queries a CTA packs.
pub const BITS_QUERIES: u32 = 64;
/// The words a CTA packs for each of its queries, 32 keys each.
pub const BITS_WORDS: u32 = 8;
const THREADS: u32 = 128;
/// A CTA's keys, whose entries (and ids) shared memory holds.
const BLOCK_KEYS: u32 = BITS_WORDS * 32;
/// The words of a thread, of a query's in its CTA.
const THREAD_WORDS: u32 = BITS_WORDS * BITS_QUERIES / THREADS;

/// One packing: `rows` rows of `queries` queries, each over `entries` entries of its selection and `words` words of
/// keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedBitsSpec {
    pub target_sm: TargetSm,
    pub rows: u32,
    pub queries: u32,
    pub entries: u32,
    pub words: u32,
    /// Each query's own run of keys sets their bits too (`own [B, Q, 2]`).
    pub own: bool,
    /// The ids of queries' and keys' documents (`[B, Q]`, `[B, 32 W]`) keep a key's bit to the queries of its id.
    pub documents: bool,
    pub uses_pdl: bool,
}

/// Staged entry span (`e_max - e_min < 256`) and bank-conflict-free row stride (`260 = 256 + 4 B`).
const CHOSEN_SPAN: u32 = 256;
const CHOSEN_STRIDE: u32 = 260;

impl PackedBitsSpec {
    fn keys(self) -> u32 {
        self.words * 32
    }

    fn bounds_off(self) -> u32 {
        if self.documents { 2 * BLOCK_KEYS * 4 } else { BLOCK_KEYS * 4 }
    }

    fn chosen_off(self) -> u32 {
        let header = self.bounds_off() + (THREADS / 32) * 32;
        header.next_multiple_of(128)
    }

    /// The keys' entries, optional ids, warp bounds, and padded `[64, 260]` staged `chosen` tile.
    fn smem_bytes(self) -> u32 {
        self.chosen_off() + BITS_QUERIES * CHOSEN_STRIDE
    }
}

fn bits_launch_seconds(
    work: &Work,
    (rows, queries, words): (u32, u32, u32),
    smem_bytes: u32,
    live_regs: u32,
    facts: NvidiaTargetFacts,
) -> Option<f64> {
    let priced = cost::priced_target(&facts).ok()?;
    let q_tiles = queries.div_ceil(BITS_QUERIES);
    let w_tiles = words.div_ceil(BITS_WORDS);
    let programs = i64::from(rows)
        .saturating_mul(i64::from(q_tiles))
        .saturating_mul(i64::from(w_tiles))
        .max(1);
    let cta_regs = u64::from(THREADS).saturating_mul(u64::from(live_regs.min(facts.thread_registers)));
    let by_regs = u64::from(facts.block_registers)
        .checked_div(cta_regs)
        .map_or(u32::MAX, |v| v.min(u64::from(u32::MAX)) as u32);
    let resident = cost::attention_cta_resident(THREADS, smem_bytes, 0, &facts)
        .min(facts.resident_blocks)
        .min(by_regs)
        .max(1);
    let sec = launch_seconds(work, programs, &priced, i64::from(resident), f64::from(THREADS) / 32.0, None);
    (sec.is_finite() && sec >= 0.0).then_some(sec)
}

/// Shared cost accounting for [`emit_cta_minmax_bounds`] (`pairs` `(lo, hi)` signed-integer bound pairs
/// reduced across `THREADS` threads and `THREADS / 32` warps via one `bar.sync 0`).
/// Returns `(shuffles, integer_operations, shared_bytes, control)`.
fn cta_minmax_bounds_work(ctas: f64, pairs: u32) -> (f64, f64, f64, f64) {
    let warps = f64::from(THREADS / 32);
    let threads = f64::from(THREADS);
    let p = f64::from(pairs);
    let shuffles = ctas * threads * (10.0 * p);
    let int_ops = ctas * threads * ((10.0 + (warps - 1.0) * 2.0) * p);
    let shared_bytes = ctas * (warps + threads * warps) * (8.0 * p);
    let control = ctas * threads;
    (shuffles, int_ops, shared_bytes, control)
}

/// Hardware physics runtime quote in seconds for one [`PackedBitsSpec`] launch on `facts`.
pub fn packed_bits_seconds(spec: PackedBitsSpec, facts: NvidiaTargetFacts) -> Option<f64> {
    let r = f64::from(spec.rows);
    let q = f64::from(spec.queries);
    let e = f64::from(spec.entries);
    let w = f64::from(spec.words);
    let k = f64::from(spec.keys());
    let q_tiles = f64::from(spec.queries.div_ceil(BITS_QUERIES));
    let w_tiles = f64::from(spec.words.div_ceil(BITS_WORDS));
    let ctas = r * q_tiles * w_tiles;
    let chosen_bytes = r * q * e;
    let entry_bytes = r * k * 4.0;
    let own_bytes = if spec.own { r * q * 8.0 } else { 0.0 };
    let qid_bytes = if spec.documents { r * q * 4.0 } else { 0.0 };
    let kid_bytes = if spec.documents { r * k * 4.0 } else { 0.0 };
    let out_bytes = r * w * q * 4.0;
    let staged_chosen = f64::from(spec.entries.min(CHOSEN_SPAN));
    let (red_shfl, red_int, red_smem, red_ctrl) = cta_minmax_bounds_work(ctas, if spec.documents { 3 } else { 1 });
    let work = Work {
        device_bytes: chosen_bytes + entry_bytes + own_bytes + qid_bytes + kid_bytes + out_bytes,
        l2_bytes: (ctas * f64::from(BITS_QUERIES) * staged_chosen).max(chosen_bytes)
            + entry_bytes * q_tiles
            + own_bytes * w_tiles
            + qid_bytes * w_tiles
            + kid_bytes * q_tiles
            + out_bytes,
        shared_bytes: red_smem
            + ctas
                * (f64::from(BLOCK_KEYS) * if spec.documents { 8.0 } else { 4.0 }
                    + f64::from(BITS_QUERIES) * staged_chosen
                    + f64::from(THREADS * THREAD_WORDS * 32) * if spec.documents { 9.0 } else { 5.0 }),
        integer_operations: red_int
            + r * q * k * (8.0 + if spec.documents { 4.0 } else { 0.0 } + if spec.own { 4.0 } else { 0.0 }),
        shuffles: red_shfl,
        control: red_ctrl + ctas * f64::from(THREADS) * if spec.documents { 3.0 } else { 2.0 },
        kernels: 1.0,
        ..Work::default()
    };
    bits_launch_seconds(&work, (spec.rows, spec.queries, spec.words), spec.smem_bytes(), 64, facts)
}

/// Hardware physics runtime quote in seconds for one [`PackedSlotBitsSpec`] launch on `facts`.
pub fn packed_slot_bits_seconds(spec: PackedSlotBitsSpec, facts: NvidiaTargetFacts) -> Option<f64> {
    let words = spec.words();
    let r = f64::from(spec.rows);
    let q = f64::from(spec.queries);
    let kept = f64::from(spec.kept);
    let k = f64::from(spec.keys);
    let w = f64::from(words);
    let q_tiles = f64::from(spec.queries.div_ceil(BITS_QUERIES));
    let w_tiles = f64::from(words.div_ceil(BITS_WORDS));
    let ctas = r * q_tiles * w_tiles;
    let steps = f64::from(u32::BITS - spec.kept.leading_zeros());
    let slots_bytes = r * q * kept * 4.0;
    let meta_q_bytes = r * q * 8.0;
    let kid_bytes = r * k * 4.0;
    let out_bytes = r * w * q * 4.0;
    let bsearch_bytes = ctas * f64::from(THREADS) * (2.0 * steps) * 4.0;
    let (red_shfl, red_int, red_smem, red_ctrl) = cta_minmax_bounds_work(ctas, 2);
    let work = Work {
        device_bytes: slots_bytes + meta_q_bytes + kid_bytes + out_bytes,
        l2_bytes: slots_bytes + bsearch_bytes + meta_q_bytes * 2.0 * w_tiles + kid_bytes * q_tiles + out_bytes,
        shared_bytes: red_smem + ctas * f64::from(BLOCK_KEYS) * 4.0 + slots_bytes,
        integer_operations: red_int + ctas * f64::from(THREADS) * (17.0 * steps) + r * q * kept * 18.0,
        shuffles: red_shfl,
        control: red_ctrl + ctas * f64::from(THREADS),
        kernels: 1.0,
        ..Work::default()
    };
    bits_launch_seconds(&work, (spec.rows, spec.queries, words), spec.smem_bytes(), 48, facts)
}

/// An S32 or U8 buffer of fixed `dims`.
fn fixed_buffer(dtype: BufferDType, dims: &[u32]) -> FormalBufferSpec {
    let mut all = [DimConstraint::AnyPos; 5];
    dims.iter().zip(&mut all).for_each(|(dim, at)| *at = DimConstraint::Fixed((*dim).into()));
    FormalBufferSpec { dtype_mask: dtype_bit(dtype), rank: Some(dims.len() as u8), dims: all, same_dtype_as_arg: None }
}

/// A packing's kernel: `operands` named and laid as given, its words `[rows, words, queries]` the one result, a CTA of
/// 128 threads each 64 queries and 8 words of a row, along `x` a row's word blocks of its query tiles, along `y` rows.
fn packing_plan(
    (target_sm, uses_pdl): (TargetSm, bool),
    kernel_name: String,
    operands: Vec<(&str, FormalBufferSpec)>,
    (rows, queries, words): (u32, u32, u32),
    smem_bytes: u32,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let ctas = queries.div_ceil(BITS_QUERIES).checked_mul(words.div_ceil(BITS_WORDS));
    let ctas = ctas.filter(|ctas| *ctas <= CUDA_MAX_GRID_X && rows <= CUDA_MAX_GRID_YZ);
    let ctas = ctas.ok_or(AttentionPlanError::InvalidDimensions)?;
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params: Vec<PtxParam> = operands.iter().map(|(name, _)| pointer(name)).collect();
    params.push(pointer("p_out"));
    let mut param_roles: Vec<FormalParamRole> = (0..operands.len() as u8).map(FormalParamRole::DeviceArg).collect();
    param_roles.push(FormalParamRole::DeviceRet(0));
    let formal_abi = FormalKernelAbi {
        scalar_rules: vec![crate::codegen::abi::ScalarParamRule::Any; param_roles.len()],
        param_roles,
        arg_specs: operands.into_iter().map(|(_, spec)| spec).collect(),
        ret_specs: vec![fixed_buffer(BufferDType::S32, &[rows, words, queries])],
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [THREADS, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::Fixed(ctas), GridDimRule::Fixed(rows), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let legalize_req = IsaRequest {
        target_sm,
        mma_dtype: MmaDType::Bf16,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block: THREADS,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl,
    };
    let isa_plan = legalize_attention_request(legalize_req, facts)?;
    let launch_plan = AttentionLaunchPlan {
        family: facts.family,
        block_q: BITS_QUERIES,
        block_kv: BLOCK_KEYS,
        head_dim: 0,
        value_dim: 0,
        gqa_ratio: 1,
        gqa_packed_q: false,
        gqa_group_tile: 1,
        uses_tensor_core: false,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: THREADS,
        smem_bytes,
        tmem_columns: 0,
        kv_splits: 1,
        page_size: 0,
        swizzle: SwizzleMode::None,
    };
    Ok(PlannedAttentionKernel {
        target_sm,
        isa_plan,
        launch_plan,
        tmem_columns: 0,
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Plans `spec` on `facts` (`packing_plan`).
pub fn plan_packed_bits_with_facts(
    spec: PackedBitsSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let PackedBitsSpec { rows, queries, entries, words, .. } = spec;
    // Entries compare as signed 32-bit integers.
    if rows == 0 || queries == 0 || entries == 0 || entries > i32::MAX as u32 || words == 0 || words.checked_mul(32).is_none() {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_packed_bits_b{rows}_q{queries}_t{entries}_w{words}{}{}{}_{arch}",
        if spec.own { "_own" } else { "" },
        if spec.documents { "_docs" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_packed_bits", &spec_key);
    let keys = spec.keys();
    let mut operands = vec![
        ("p_chosen", fixed_buffer(BufferDType::U8, &[rows, queries, entries])),
        ("p_entry", fixed_buffer(BufferDType::S32, &[rows, keys])),
    ];
    if spec.own {
        operands.push(("p_own", fixed_buffer(BufferDType::S32, &[rows, queries, 2])));
    }
    if spec.documents {
        operands.push(("p_qid", fixed_buffer(BufferDType::S32, &[rows, queries])));
        operands.push(("p_kid", fixed_buffer(BufferDType::S32, &[rows, keys])));
    }
    let shape = (rows, queries, words);
    packing_plan((spec.target_sm, spec.uses_pdl), kernel_name, operands, shape, spec.smem_bytes(), facts)
}

fn merge_key_bounds(body: &mut Vec<Line>, nth: u32, value: &str, lo: &str, hi: &str) {
    for (dst, op, identity) in [(lo, Alu::MinS32, 0x7fff_ffff), (hi, Alu::MaxS32, 0x8000_0000)] {
        body.emit(Line::scalar(Alu::SelpB32, "%r_t", [
            vreg_op(value), ins::Operand::Imm(ins::Imm::Hex(identity)), vreg_op("%p_live"),
        ]));
        body.emit(if nth == 0 {
            Line::scalar(Alu::MovU32, dst, [vreg_op("%r_t")])
        } else {
            Line::scalar(op, dst, [vreg_op(dst), vreg_op("%r_t")])
        });
    }
}

/// What every packing does first: its pointers (to global memory), its CTA's row, query tile and word block, the
/// thread's query (`%r_q`, `%p_held` where within the row, `%rd_rq` its place among all of them), its CTA's first key
/// (`%r_key0`) and the first of its words (`%r_w0`).
fn emit_preamble(body: &mut Vec<Line>, pointers: &[(&str, &str)], queries: u32, uses_pdl: bool) {
    if uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    for (reg, param) in pointers {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
    }
    let tiles = queries.div_ceil(BITS_QUERIES);
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cta", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::RemU32, "%r_tile", [vreg_op("%r_cta"), imm(tiles as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_blk", [vreg_op("%r_cta"), imm(tiles as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_ql", [vreg_op("%r_tid"), imm((BITS_QUERIES - 1) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_half", [vreg_op("%r_tid"), imm(BITS_QUERIES.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_q", [vreg_op("%r_tile"), imm(BITS_QUERIES as u64), vreg_op("%r_ql")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_held", [vreg_op("%r_q"), imm(queries as u64)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_key0", [vreg_op("%r_blk"), imm(BLOCK_KEYS.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_rq", [vreg_op("%r_row"), imm(queries as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_t", [vreg_op("%r_q")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_rq", [vreg_op("%rd_rq"), vreg_op("%rd_t")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_w0", [vreg_op("%r_blk"), imm(BITS_WORDS as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_w0", [vreg_op("%r_half"), imm(THREAD_WORDS as u64), vreg_op("%r_w0")]));
}

/// A store of the thread's word `nth`, `value`, where the word lies within the row and the query is held.
fn emit_store(body: &mut Vec<Line>, (nth, value): (u32, &str), (queries, words): (u32, u32)) {
    body.emit(Line::scalar(Alu::AddU32, "%r_w", [vreg_op("%r_w0"), imm(nth.into())]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_st", [vreg_op("%r_w"), imm(words as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_st", [vreg_op("%p_st"), vreg_op("%p_held")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_t", [vreg_op("%r_row"), imm(words as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_w")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_t", [vreg_op("%rd_t"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_t", [vreg_op("%rd_t"), imm(queries.into())]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_q")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_t", [vreg_op("%rd_t"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_t", [vreg_op("%rd_t"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out"), vreg_op("%rd_t")]));
    body.emit(Line::guarded("%p_st", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op(&value)], addr: ins::Addr::from("%rd_ptr") }));
}

/// Reduces one or more `(lo, hi)` signed-integer bound pairs across the 128-thread CTA via warp butterfly
/// shuffles and a single `bar.sync 0` through `[%r_sm + off ..)` (16 B/warp per pair-of-pairs, 8 B/warp
/// for an odd trailing pair).
fn emit_cta_minmax_bounds(body: &mut Vec<Line>, pairs: &[(&str, &str)], off: u32) {
    debug_assert!(!pairs.is_empty());
    for delta in [16u32, 8, 4, 2, 1] {
        for &(lo, hi) in pairs {
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_t".into(), src: lo.to_string().into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MinS32, &lo, [vreg_op(&lo), vreg_op("%r_t")]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_t".into(), src: hi.to_string().into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MaxS32, &hi, [vreg_op(&hi), vreg_op("%r_t")]));
        }
    }
    body.emit(Line::scalar(Alu::AndB32, "%r_t", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lead", [vreg_op("%r_t"), imm(0)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_t", [vreg_op("%r_tid"), imm(5)]));
    let mut chunk_off = off;
    let mut i = 0usize;
    while i < pairs.len() {
        if i + 2 <= pairs.len() {
            let ((lo0, hi0), (lo1, hi1)) = (pairs[i], pairs[i + 1]);
            body.emit(Line::scalar(Alu::ShlB32, "%r_b0", [vreg_op("%r_t"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_b0", [vreg_op("%r_b0"), vreg_op("%r_sm")]));
            body.emit(Line::guarded("%p_lead", false, Typed::write(ins::Space::Shared, PtxTy::U32, ("%r_b0", chunk_off), &[lo0, hi0, lo1, hi1])));
            chunk_off += (THREADS / 32) * 16;
            i += 2;
        } else {
            let (lo0, hi0) = pairs[i];
            body.emit(Line::scalar(Alu::ShlB32, "%r_b0", [vreg_op("%r_t"), imm(3)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_b0", [vreg_op("%r_b0"), vreg_op("%r_sm")]));
            body.emit(Line::guarded("%p_lead", false, Typed::write(ins::Space::Shared, PtxTy::U32, ("%r_b0", chunk_off), &[lo0, hi0])));
            chunk_off += (THREADS / 32) * 8;
            i += 1;
        }
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    let mut chunk_off = off;
    let mut i = 0usize;
    while i < pairs.len() {
        if i + 2 <= pairs.len() {
            let ((lo0, hi0), (lo1, hi1)) = (pairs[i], pairs[i + 1]);
            for warp in 0..THREADS / 32 {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_b0".into(), "%r_b1".into(), "%r_b2".into(), "%r_b3".into()], addr: ins::Addr { base: vreg_op("%r_sm"), offset: (chunk_off + warp * 16) as i64 } }));
                if warp == 0 {
                    body.emit(Line::scalar(Alu::MovU32, lo0, [vreg_op("%r_b0")]));
                    body.emit(Line::scalar(Alu::MovU32, hi0, [vreg_op("%r_b1")]));
                    body.emit(Line::scalar(Alu::MovU32, lo1, [vreg_op("%r_b2")]));
                    body.emit(Line::scalar(Alu::MovU32, hi1, [vreg_op("%r_b3")]));
                } else {
                    body.emit(Line::scalar(Alu::MinS32, &lo0, [vreg_op(&lo0), vreg_op("%r_b0")]));
                    body.emit(Line::scalar(Alu::MaxS32, &hi0, [vreg_op(&hi0), vreg_op("%r_b1")]));
                    body.emit(Line::scalar(Alu::MinS32, &lo1, [vreg_op(&lo1), vreg_op("%r_b2")]));
                    body.emit(Line::scalar(Alu::MaxS32, &hi1, [vreg_op(&hi1), vreg_op("%r_b3")]));
                }
            }
            chunk_off += (THREADS / 32) * 16;
            i += 2;
        } else {
            let (lo0, hi0) = pairs[i];
            for warp in 0..THREADS / 32 {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_b0".into(), "%r_b1".into()], addr: ins::Addr { base: vreg_op("%r_sm"), offset: (chunk_off + warp * 8) as i64 } }));
                if warp == 0 {
                    body.emit(Line::scalar(Alu::MovU32, lo0, [vreg_op("%r_b0")]));
                    body.emit(Line::scalar(Alu::MovU32, hi0, [vreg_op("%r_b1")]));
                } else {
                    body.emit(Line::scalar(Alu::MinS32, &lo0, [vreg_op(&lo0), vreg_op("%r_b0")]));
                    body.emit(Line::scalar(Alu::MaxS32, &hi0, [vreg_op(&hi0), vreg_op("%r_b1")]));
                }
            }
            chunk_off += (THREADS / 32) * 8;
            i += 1;
        }
    }
}

/// Branches CTA-uniformly to `zero_lbl` when live query doc bounds `[qlo, qhi]` and key doc bounds
/// `[dlo, dhi]` are empty or disjoint.
fn emit_doc_bounds_meet(body: &mut Vec<Line>, (qlo, qhi): (&str, &str), (dlo, dhi): (&str, &str), zero_lbl: &str) {
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_meet", [vreg_op(&qlo), vreg_op(&qhi)]));
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_t", [vreg_op(&dlo), vreg_op(&dhi)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_meet", [vreg_op("%p_meet"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_t", [vreg_op(&qlo), vreg_op(&dhi)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_meet", [vreg_op("%p_meet"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_t", [vreg_op(&dlo), vreg_op(&qhi)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_meet", [vreg_op("%p_meet"), vreg_op("%p_t")]));
    body.emit(Line::guarded("%p_meet", true, Typed::Bra { target: zero_lbl.to_string() }));
}

/// Branches per-thread (after all CTA barriers) to `zero_lbl` when the thread's query is out of
/// bounds, padded (`%r_qid == 0`), or outside the CTA's key document-ID interval `[dlo, dhi]`.
fn emit_query_doc_in_key_bounds(body: &mut Vec<Line>, (dlo, dhi): (&str, &str), zero_lbl: &str) {
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_live", [vreg_op("%r_qid"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_held")]));
    body.emit(Line::scalar(Alu::SetpGeS32, "%p_t", [vreg_op("%r_qid"), vreg_op(&dlo)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_t", [vreg_op("%r_qid"), vreg_op(&dhi)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_t")]));
    body.emit(Line::guarded("%p_live", true, Typed::Bra { target: zero_lbl.to_string() }));
}

fn certify_packing_kernel(
    facts: NvidiaTargetFacts,
    planned: PlannedAttentionKernel,
    reg_decls: Vec<PtxRegDecl>,
    body: Vec<Line>,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let kernel = block_kernel(
        planned.kernel_name, planned.params, [THREADS, 1, 1],
        (None, None), Some("smem_bits".into()),
        reg_decls, body.into(),
    );
    certify_kernel(Emitter::PackedBits, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

/// The registers of a packing, its own (`own`) beside those every packing has.
fn packing_registers(own: (&[&str], &[&str], &[&str])) -> Vec<PtxRegDecl> {
    let preds = ["%p_held", "%p_t", "%p_st"].iter().chain(own.0).copied().collect::<Vec<_>>();
    let words = ["%r_tid", "%r_cta", "%r_row", "%r_tile", "%r_blk", "%r_ql", "%r_half", "%r_q", "%r_key0", "%r_w0", "%r_w"];
    let words = words.iter().chain(own.1).copied().collect::<Vec<_>>();
    let wide = ["%rd_out", "%rd_rq", "%rd_t", "%rd_ptr"].iter().chain(own.2).copied().collect::<Vec<_>>();
    vec![PtxRegDecl::named(PtxType::Pred, &preds), PtxRegDecl::named(PtxType::U32, &words), PtxRegDecl::named(PtxType::U64, &wide)]
}

pub fn emit_packed_bits_ptx(spec: PackedBitsSpec) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_packed_bits_ptx_with_facts(spec, facts)
}

/// Emits `spec` on `facts` (the module's layout).
pub fn emit_packed_bits_ptx_with_facts(
    spec: PackedBitsSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_packed_bits_with_facts(spec, facts)?;
    let PackedBitsSpec { queries, entries, words, .. } = spec;
    let keys = spec.keys();
    let mut body: Vec<Line> = Vec::with_capacity(256);
    let mut pointers = vec![("%rd_chosen", "p_chosen"), ("%rd_entry", "p_entry"), ("%rd_out", "p_out")];
    if spec.own {
        pointers.push(("%rd_own", "p_own"));
    }
    if spec.documents {
        pointers.extend([("%rd_qid", "p_qid"), ("%rd_kid", "p_kid")]);
    }
    emit_preamble(&mut body, &pointers, queries, spec.uses_pdl);
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_bits".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_sm", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_t", [vreg_op("%rd_rq"), imm(entries.into())]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sel", [vreg_op("%rd_chosen"), vreg_op("%rd_t")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_krow", [vreg_op("%r_row")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_krow", [vreg_op("%rd_krow"), imm(u64::from(keys) * 4)]));
    // The CTA's keys' entries (and ids) into shared memory, `THREADS` apart: past the last key, an entry of none's.
    // Track CTA-wide valid `[e_lo, e_hi]` so contiguous entry spans (`<= 256`) stage `chosen` coalesced in SMEM.
    for nth in 0..BLOCK_KEYS / THREADS {
        let local = nth * THREADS;
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_tid"), imm(local as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kg", [vreg_op("%r_key0"), vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k", [vreg_op("%r_kg"), imm(keys.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_t", [vreg_op("%r_kg"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_t", [vreg_op("%rd_t"), vreg_op("%rd_krow")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_entry"), vreg_op("%rd_t")]));
        body.emit(Line::guarded("%p_k", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_e".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_ka", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ka", [vreg_op("%r_ka"), vreg_op("%r_sm")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_e")], addr: ins::Addr::from("%r_ka") }));
        body.emit(Line::scalar(Alu::SetpGeS32, "%p_live", [vreg_op("%r_e"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpLtS32, "%p_t", [vreg_op("%r_e"), imm(entries.into())]));
        body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_t")]));
        merge_key_bounds(&mut body, nth, "%r_e", "%r_elo", "%r_ehi");
        if spec.documents {
            // The bounds of the thread's keys' ids that are not 0.
    body.emit(Line::scalar(Alu::MovU32, "%r_kid", [imm(0)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_kid"), vreg_op("%rd_t")]));
    body.emit(Line::guarded("%p_k", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_kid".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_kid")], addr: ins::Addr { base: vreg_op("%r_ka"), offset: (BLOCK_KEYS * 4) as i64 } }));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_live", [vreg_op("%r_kid"), imm(0)]));
            merge_key_bounds(&mut body, nth, "%r_kid", "%r_klo", "%r_khi");
        }
    }
    if spec.own {
        body.emit(Line::scalar(Alu::MovU32, "%r_rs", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_re", [imm(0)]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_t", [vreg_op("%rd_rq"), imm(8)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_own"), vreg_op("%rd_t")]));
        body.emit(Line::guarded("%p_held", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_rs".into(), "%r_re".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    let bounds = spec.bounds_off();
    if spec.documents {
        body.emit(Line::scalar(Alu::MovU32, "%r_qid", [imm(0)]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_t", [vreg_op("%rd_rq"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qid"), vreg_op("%rd_t")]));
        body.emit(Line::guarded("%p_held", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_qid".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_live", [vreg_op("%r_qid"), imm(0)]));
        body.emit(Line::scalar(Alu::SelpB32, "%r_qlo", [vreg_op("%r_qid"), ins::Operand::Imm(ins::Imm::Hex(0x7FFFFFFF)), vreg_op("%p_live")]));
        body.emit(Line::scalar(Alu::SelpB32, "%r_qhi", [vreg_op("%r_qid"), ins::Operand::Imm(ins::Imm::Hex(0x80000000)), vreg_op("%p_live")]));
        emit_cta_minmax_bounds(
            &mut body,
            &[("%r_qlo", "%r_qhi"), ("%r_klo", "%r_khi"), ("%r_elo", "%r_ehi")],
            bounds,
        );
        // Some live query, some live key, and their bounds meet.
        emit_doc_bounds_meet(&mut body, ("%r_qlo", "%r_qhi"), ("%r_klo", "%r_khi"), "L_ZERO");
    } else {
        emit_cta_minmax_bounds(&mut body, &[("%r_elo", "%r_ehi")], bounds);
    }
    // Stage `chosen[q_tile..+64, e_lo..=e_hi]` coalesced into padded SMEM when valid entries span `<= 256` bytes.
    let chosen_off = spec.chosen_off();
    // Each of the 4 warps cooperatively loads 16 query rows, 32 contiguous entry bytes per warp step.
    body.emit(Line::scalar(Alu::AddU32, "%r_cs", [vreg_op("%r_sm"), imm(chosen_off as u64)]));
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_span", [vreg_op("%r_elo"), vreg_op("%r_ehi")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_espan", [vreg_op("%r_ehi"), vreg_op("%r_elo")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_t", [vreg_op("%r_espan"), imm(CHOSEN_SPAN as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_span", [vreg_op("%p_span"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_espan", [vreg_op("%r_espan"), imm(1)]));
    body.emit(Line::guarded("%p_span", true, Typed::Bra { target: "L_NO_STAGE".into() }));
    body.emit(Line::scalar(Alu::ShrU32, "%r_sq", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_slane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_qbase", [vreg_op("%r_tile"), imm(BITS_QUERIES as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_rowq", [vreg_op("%r_row"), imm(queries.into())]));
    body.emit(Line::Label("L_STG_Q".into()));
    body.emit_all([
        Line::scalar(Alu::SetpGeU32, "%p_t", [vreg_op("%r_sq"), imm(BITS_QUERIES as u64)]),
        Line::guarded("%p_t", false, Typed::Bra { target: "L_STG_DONE".into() }),
    ]);
    body.emit(Line::scalar(Alu::AddU32, "%r_gq", [vreg_op("%r_qbase"), vreg_op("%r_sq")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_t", [vreg_op("%r_gq"), imm(queries.into())]));
    body.emit(Line::guarded("%p_t", false, Typed::Bra { target: "L_STG_DONE".into() }));
    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_t", [vreg_op("%r_gq")]),
        Line::scalar(Alu::AddU64, "%rd_t", [vreg_op("%rd_rowq"), vreg_op("%rd_t")]),
    ]);
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_t", [vreg_op("%rd_t"), imm(entries.into())]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_qsel", [vreg_op("%rd_chosen"), vreg_op("%rd_t")]));
    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_t", [vreg_op("%r_elo")]),
        Line::scalar(Alu::AddU64, "%rd_qsel", [vreg_op("%rd_qsel"), vreg_op("%rd_t")]),
    ]);
    body.emit(Line::scalar(Alu::MadLoU32, "%r_qs", [vreg_op("%r_sq"), imm(CHOSEN_STRIDE as u64), vreg_op("%r_cs")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_se", [vreg_op("%r_slane")]));
    body.emit(Line::Label("L_STG_E".into()));
    body.emit_all([
        Line::scalar(Alu::SetpGeU32, "%p_t", [vreg_op("%r_se"), vreg_op("%r_espan")]),
        Line::guarded("%p_t", false, Typed::Bra { target: "L_STG_QN".into() }),
    ]);
    body.emit_all([
        Line::scalar(Alu::CvtU64U32, "%rd_t", [vreg_op("%r_se")]),
        Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qsel"), vreg_op("%rd_t")]),
    ]);
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_c".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_ca", [vreg_op("%r_qs"), vreg_op("%r_se")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![vreg_op("%r_c")], addr: ins::Addr::from("%r_ca") }));
    body.emit_all([
        Line::scalar(Alu::AddU32, "%r_se", [vreg_op("%r_se"), imm(32)]),
        Line::instruction(Typed::Bra { target: "L_STG_E".into() }),
    ]);
    body.emit(Line::Label("L_STG_QN".into()));
    body.emit_all([
        Line::scalar(Alu::AddU32, "%r_sq", [vreg_op("%r_sq"), imm((THREADS / 32) as u64)]),
        Line::instruction(Typed::Bra { target: "L_STG_Q".into() }),
    ]);
    body.emit(Line::Label("L_STG_DONE".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::Label("L_NO_STAGE".into()));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_qsm", [vreg_op("%r_ql"), imm(CHOSEN_STRIDE as u64), vreg_op("%r_cs")]));
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_pe", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        Line::scalar(Alu::MovU32, "%r_pc", [imm(0)]),
    ]);
    if spec.documents {
        emit_query_doc_in_key_bounds(&mut body, ("%r_klo", "%r_khi"), "L_ZERO");
    }
    for nth in 0..THREAD_WORDS {
        let label = format!("L_BIT{nth}");
        body.emit(Line::scalar(Alu::MovU32, "%r_acc", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bit", [imm(0)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kl", [vreg_op("%r_half"), imm((THREAD_WORDS * 32) as u64), imm((nth * 32) as u64)]));
        body.emit(Line::Label(label.to_string()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_kl"), vreg_op("%r_bit")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_ka", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ka", [vreg_op("%r_ka"), vreg_op("%r_sm")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_e".into()], addr: ins::Addr::from("%r_ka") }));
        body.emit(Line::scalar(Alu::SetpGeS32, "%p_named", [vreg_op("%r_e"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpLtS32, "%p_t", [vreg_op("%r_e"), imm(entries.into())]));
        body.emit(Line::scalar(Alu::AndPred, "%p_named", [vreg_op("%p_named"), vreg_op("%p_t")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_named", [vreg_op("%p_named"), vreg_op("%p_held")]));
        if spec.documents {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_kid".into()], addr: ins::Addr { base: vreg_op("%r_ka"), offset: (BLOCK_KEYS * 4) as i64 } }));
            body.emit(Line::scalar(Alu::SetpEqS32, "%p_same", [vreg_op("%r_kid"), vreg_op("%r_qid")]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_t", [vreg_op("%r_kid"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_same", [vreg_op("%p_same"), vreg_op("%p_t")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_named", [vreg_op("%p_named"), vreg_op("%p_same")]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_c", [imm(0)]));
        body.emit(Line::guarded("%p_named", true, Typed::Bra { target: format!("{label}_DONE") }));
        body.emit(Line::guarded("%p_span", true, Typed::Bra { target: format!("{label}_GLB") }));
        body.emit(Line::scalar(Alu::SubU32, "%r_t", [vreg_op("%r_e"), vreg_op("%r_elo")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ca", [vreg_op("%r_qsm"), vreg_op("%r_t")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_c".into()], addr: ins::Addr::from("%r_ca") }));
        body.emit(Line::instruction(Typed::Bra { target: format!("{label}_DONE") }));
        body.emit(Line::Label(format!("{label}_GLB")));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t", [vreg_op("%r_e"), vreg_op("%r_pe")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_c", [vreg_op("%r_pc")]));
        body.emit(Line::guarded("%p_t", false, Typed::Bra { target: format!("{label}_DONE") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_t", [vreg_op("%r_e")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sel"), vreg_op("%rd_t")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_c".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::MovU32, "%r_pe", [vreg_op("%r_e")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_pc", [vreg_op("%r_c")]));
        body.emit(Line::Label(format!("{label}_DONE")));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_seen", [vreg_op("%r_c"), imm(0)]));
        if spec.own {
            body.emit(Line::scalar(Alu::AddU32, "%r_kg", [vreg_op("%r_key0"), vreg_op("%r_k")]));
            body.emit(Line::scalar(Alu::SetpGeS32, "%p_t", [vreg_op("%r_kg"), vreg_op("%r_rs")]));
            body.emit(Line::scalar(Alu::SetpLtS32, "%p_run", [vreg_op("%r_kg"), vreg_op("%r_re")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_run", [vreg_op("%p_run"), vreg_op("%p_t")]));
            if spec.documents {
                body.emit(Line::scalar(Alu::AndPred, "%p_run", [vreg_op("%p_run"), vreg_op("%p_same")]));
            }
            body.emit(Line::scalar(Alu::OrPred, "%p_seen", [vreg_op("%p_seen"), vreg_op("%p_run")]));
        }
        body.emit(Line::scalar(Alu::SelpB32, "%r_t", [imm(1), imm(0), vreg_op("%p_seen")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_t", [vreg_op("%r_t"), vreg_op("%r_bit")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_acc", [vreg_op("%r_acc"), vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bit", [vreg_op("%r_bit"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_t", [vreg_op("%r_bit"), imm(32)]));
        body.emit(Line::guarded("%p_t", false, Typed::Bra { target: label.to_string() }));
        emit_store(&mut body, (nth, "%r_acc"), (queries, words));
    }
    if spec.documents {
        body.emit(Line::instruction(Typed::Bra { target: "L_END".into() }));
        body.emit(Line::Label("L_ZERO".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_acc", [imm(0)]));
        for nth in 0..THREAD_WORDS {
            emit_store(&mut body, (nth, "%r_acc"), (queries, words));
        }
        body.emit(Line::Label("L_END".into()));
    }
    body.emit(Line::instruction(Typed::Ret));
    let reg_decls = packing_registers((
        &["%p_k", "%p_live", "%p_lead", "%p_meet", "%p_named", "%p_same", "%p_seen", "%p_run", "%p_span"],
        &[
            "%r_k", "%r_kg", "%r_e", "%r_ka", "%r_kid", "%r_klo", "%r_khi", "%r_qid", "%r_qlo", "%r_qhi",
            "%r_elo", "%r_ehi", "%r_espan", "%r_cs", "%r_sq", "%r_slane", "%r_qbase", "%r_gq", "%r_qs",
            "%r_se", "%r_ca", "%r_qsm", "%r_pe", "%r_pc", "%r_t", "%r_b0", "%r_b1", "%r_b2", "%r_b3",
            "%r_rs", "%r_re", "%r_acc", "%r_bit", "%r_kl", "%r_c", "%r_sm",
        ],
        &["%rd_chosen", "%rd_entry", "%rd_own", "%rd_qid", "%rd_kid", "%rd_sel", "%rd_krow", "%rd_smem", "%rd_rowq", "%rd_qsel"],
    ));
    certify_packing_kernel(facts, planned, reg_decls, body)
}

/// One packing of kept slots: `rows` rows of `queries` queries, each the first `count [B, Q]` of its `kept` ascending
/// slots `slots [B, Q, kept]`, over `keys` keys whose documents' ids `[B, keys]` and the queries' `[B, Q]` keep a slot's
/// bit to the queries of its id, never id 0 (Dew's `packed_slot_bits`, `selected_slot_bits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedSlotBitsSpec {
    pub target_sm: TargetSm,
    pub rows: u32,
    pub queries: u32,
    pub kept: u32,
    pub keys: u32,
    pub uses_pdl: bool,
}

impl PackedSlotBitsSpec {
    fn words(self) -> u32 {
        self.keys.div_ceil(32)
    }

    /// Cooperative SMEM: `BLOCK_KEYS` key document IDs (`1024 B`) plus 4-warp `[qlo, qhi, dlo, dhi]` bounds (`64 B`).
    fn smem_bytes(self) -> u32 {
        BLOCK_KEYS * 4 + (THREADS / 32) * 16
    }
}

/// Plans `spec` on `facts` (`packing_plan`): cooperates to stage the block's 256 key document IDs in `1 KiB` of
/// shared memory with CTA-wide document-interval rejection, then binary-searches each surviving query's kept slots.
pub fn plan_packed_slot_bits_with_facts(
    spec: PackedSlotBitsSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let PackedSlotBitsSpec { rows, queries, kept, keys, .. } = spec;
    // Slots and keys compare as signed 32-bit integers.
    if rows == 0 || queries == 0 || kept == 0 || kept > i32::MAX as u32 || keys == 0 || keys > i32::MAX as u32 {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let pdl = if spec.uses_pdl { "_pdl" } else { "" };
    let spec_key = format!("rime_packed_slot_bits_b{rows}_q{queries}_k{kept}_n{keys}{pdl}_{arch}");
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_packed_slot_bits", &spec_key);
    let operands = vec![
        ("p_slots", fixed_buffer(BufferDType::S32, &[rows, queries, kept])),
        ("p_count", fixed_buffer(BufferDType::S32, &[rows, queries])),
        ("p_qid", fixed_buffer(BufferDType::S32, &[rows, queries])),
        ("p_kid", fixed_buffer(BufferDType::S32, &[rows, keys])),
    ];
    packing_plan((spec.target_sm, spec.uses_pdl), kernel_name, operands, (rows, queries, spec.words()), spec.smem_bytes(), facts)
}

pub fn emit_packed_slot_bits_ptx(spec: PackedSlotBitsSpec) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_packed_slot_bits_ptx_with_facts(spec, facts)
}

/// Emits `spec` on `facts`: cooperatively stages the CTA's 256 key document IDs into `1 KiB` shared memory,
/// skips disjoint-document CTAs and queries before touching `slots`, tightens `L_HIGH` from `L_LOW`'s result
/// (peeking `slots[ilo]` to skip empty intersections), and reads `key_docs` from shared memory inside `L_SLOT`.
pub fn emit_packed_slot_bits_ptx_with_facts(
    spec: PackedSlotBitsSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_packed_slot_bits_with_facts(spec, facts)?;
    let PackedSlotBitsSpec { queries, kept, keys, .. } = spec;
    let words = spec.words();
    let mut body: Vec<Line> = Vec::with_capacity(256);
    let pointers = [("%rd_slots", "p_slots"), ("%rd_count", "p_count"), ("%rd_qid", "p_qid"), ("%rd_kid", "p_kid"), ("%rd_out", "p_out")];
    emit_preamble(&mut body, &pointers, queries, spec.uses_pdl);
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_bits".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_sm", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_krow", [vreg_op("%r_row")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_krow", [vreg_op("%rd_krow"), imm(u64::from(keys) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_krow", [vreg_op("%rd_kid"), vreg_op("%rd_krow")]));
    // Cooperatively load the CTA's 256 key document IDs into SMEM (`[0..1024)`) and bound non-zero key docs.
    for nth in 0..BLOCK_KEYS / THREADS {
        let local = nth * THREADS;
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_tid"), imm(local as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kg", [vreg_op("%r_key0"), vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k", [vreg_op("%r_kg"), imm(keys.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_kid", [imm(0)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_t", [vreg_op("%r_kg"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_krow"), vreg_op("%rd_t")]));
        body.emit(Line::guarded("%p_k", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_kid".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_ka", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ka", [vreg_op("%r_ka"), vreg_op("%r_sm")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_kid")], addr: ins::Addr::from("%r_ka") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_live", [vreg_op("%r_kid"), imm(0)]));
        merge_key_bounds(&mut body, nth, "%r_kid", "%r_dlo", "%r_dhi");
    }
    // The thread's keys `[%r_klo, %r_khi)`, its query's live slot count and document ID.
    body.emit(Line::scalar(Alu::MadLoU32, "%r_klo", [vreg_op("%r_half"), imm((THREAD_WORDS * 32) as u64), vreg_op("%r_key0")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_khi", [vreg_op("%r_klo"), imm((THREAD_WORDS * 32) as u64)]));
    body.emit(Line::scalar(Alu::MinU32, "%r_khi", [vreg_op("%r_khi"), imm(keys.into())]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cnt", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_qid", [imm(0)]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_t", [vreg_op("%rd_rq"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_count"), vreg_op("%rd_t")]));
    body.emit(Line::guarded("%p_held", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_cnt".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qid"), vreg_op("%rd_t")]));
    body.emit(Line::guarded("%p_held", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_qid".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::MinS32, "%r_cnt", [vreg_op("%r_cnt"), imm(kept.into())]));
    body.emit(Line::scalar(Alu::MaxS32, "%r_cnt", [vreg_op("%r_cnt"), imm(0)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_live", [vreg_op("%r_qid"), imm(0)]));
    body.emit(Line::scalar(Alu::SelpB32, "%r_qlo", [vreg_op("%r_qid"), ins::Operand::Imm(ins::Imm::Hex(0x7FFFFFFF)), vreg_op("%p_live")]));
    body.emit(Line::scalar(Alu::SelpB32, "%r_qhi", [vreg_op("%r_qid"), ins::Operand::Imm(ins::Imm::Hex(0x80000000)), vreg_op("%p_live")]));
    emit_cta_minmax_bounds(&mut body, &[("%r_qlo", "%r_qhi"), ("%r_dlo", "%r_dhi")], BLOCK_KEYS * 4);
    emit_doc_bounds_meet(&mut body, ("%r_qlo", "%r_qhi"), ("%r_dlo", "%r_dhi"), "L_ZERO");
    emit_query_doc_in_key_bounds(&mut body, ("%r_dlo", "%r_dhi"), "L_ZERO");
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t", [vreg_op("%r_cnt"), imm(0)]));
    body.emit(Line::guarded("%p_t", false, Typed::Bra { target: "L_ZERO".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_t", [vreg_op("%r_klo"), vreg_op("%r_khi")]));
    body.emit(Line::guarded("%p_t", false, Typed::Bra { target: "L_ZERO".into() }));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_t", [vreg_op("%rd_rq"), imm(u64::from(kept) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_srow", [vreg_op("%rd_slots"), vreg_op("%rd_t")]));
    // Lower-bound binary search over `[lo_init, %r_cnt)` for `target`: `lo < hi` strictly shrinks `hi - lo`
    // each step (`lo <= mid < hi`), so `%r_lo == %r_hi` terminates cleanly with no separate step counter.
    let emit_bsearch = |body: &mut Vec<Line>, lo_init: Line, target: &str, found: &str, label: &str| {
        body.emit(lo_init);
        body.emit(Line::scalar(Alu::MovU32, "%r_hi", [vreg_op("%r_cnt")]));
        body.emit(Line::Label(label.to_string()));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_act", [vreg_op("%r_lo"), vreg_op("%r_hi")]));
        body.emit(Line::guarded("%p_act", true, Typed::Bra { target: format!("{label}_DONE") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_mid", [vreg_op("%r_lo"), vreg_op("%r_hi")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_mid", [vreg_op("%r_mid"), imm(1)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_t", [vreg_op("%r_mid"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_srow"), vreg_op("%rd_t")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_v".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpLtS32, "%p_less", [vreg_op("%r_v"), vreg_op(target)]));
        body.emit(Line::guarded("%p_less", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_lo".into(), srcs: vec![vreg_op("%r_mid"), imm(1)] }));
        body.emit(Line::guarded("%p_less", true, Typed::Scalar { op: Alu::MovU32, dst: "%r_hi".into(), srcs: vec![vreg_op("%r_mid")] }));
        body.emit(Line::instruction(Typed::Bra { target: label.to_string() }));
        body.emit(Line::Label(format!("{label}_DONE")));
        body.emit(Line::scalar(Alu::MovU32, found, [vreg_op("%r_lo")]));
    };
    emit_bsearch(&mut body, Line::scalar(Alu::MovU32, "%r_lo", [imm(0)]), "%r_klo", "%r_ilo", "L_LOW");
    // Peek `slots[%r_ilo]`: since slots are ascending, `slots[ilo] >= khi` proves zero slots in `[klo, khi)`.
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_t", [vreg_op("%r_ilo"), vreg_op("%r_cnt")]));
    body.emit(Line::guarded("%p_t", false, Typed::Bra { target: "L_ZERO".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_t", [vreg_op("%r_ilo"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_srow"), vreg_op("%rd_t")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_v".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::SetpGeS32, "%p_t", [vreg_op("%r_v"), vreg_op("%r_khi")]));
    body.emit(Line::guarded("%p_t", false, Typed::Bra { target: "L_ZERO".into() }));
    emit_bsearch(&mut body, Line::scalar(Alu::AddU32, "%r_lo", [vreg_op("%r_ilo"), imm(1)]), "%r_khi", "%r_ihi", "L_HIGH");
    for nth in 0..THREAD_WORDS {
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_acc{nth}"), [imm(0)]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_ilo")]));
    body.emit(Line::Label("L_SLOT".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_t", [vreg_op("%r_i"), vreg_op("%r_ihi")]));
    body.emit(Line::guarded("%p_t", false, Typed::Bra { target: "L_SLOTS".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_t", [vreg_op("%r_i"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_srow"), vreg_op("%rd_t")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_v".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::SetpGeS32, "%p_live", [vreg_op("%r_v"), vreg_op("%r_klo")]));
    body.emit(Line::scalar(Alu::SetpLtS32, "%p_t", [vreg_op("%r_v"), vreg_op("%r_khi")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_kid", [imm(0)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ka", [vreg_op("%r_v"), vreg_op("%r_key0")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_ka", [vreg_op("%r_ka"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ka", [vreg_op("%r_ka"), vreg_op("%r_sm")]));
    body.emit(Line::guarded("%p_live", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_kid".into()], addr: ins::Addr::from("%r_ka") }));
    body.emit(Line::scalar(Alu::SetpEqS32, "%p_t", [vreg_op("%r_kid"), vreg_op("%r_qid")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_t", [vreg_op("%r_kid"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_live", [vreg_op("%p_live"), vreg_op("%p_t")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_rel", [vreg_op("%r_v"), vreg_op("%r_klo")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_bit", [vreg_op("%r_rel"), imm(31)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_one", [imm(1)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_one", [vreg_op("%r_one"), vreg_op("%r_bit")]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_rel", [vreg_op("%r_rel"), imm(5)]));
    for nth in 0..THREAD_WORDS {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t", [vreg_op("%r_rel"), imm(nth as u64)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_t", [vreg_op("%p_t"), vreg_op("%p_live")]));
        body.emit(Line::scalar(Alu::SelpB32, "%r_v", [vreg_op("%r_one"), imm(0), vreg_op("%p_t")]));
        body.emit(Line::scalar(Alu::OrB32, &format!("%r_acc{nth}"), [vreg_op(&format!("%r_acc{nth}")), vreg_op("%r_v")]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_SLOT".into() }));
    body.emit(Line::Label("L_SLOTS".into()));
    for nth in 0..THREAD_WORDS {
        emit_store(&mut body, (nth, &format!("%r_acc{nth}")), (queries, words));
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_END".into() }));
    body.emit(Line::Label("L_ZERO".into()));
    body.emit(Line::scalar(Alu::MovU32, "%r_acc0", [imm(0)]));
    for nth in 0..THREAD_WORDS {
        emit_store(&mut body, (nth, "%r_acc0"), (queries, words));
    }
    body.emit(Line::Label("L_END".into()));
    body.emit(Line::instruction(Typed::Ret));
    let accumulators: Vec<String> = (0..THREAD_WORDS).map(|nth| format!("%r_acc{nth}")).collect();
    let mut words_own = vec![
        "%r_k", "%r_kg", "%r_ka", "%r_sm", "%r_klo", "%r_khi", "%r_qlo", "%r_qhi", "%r_dlo", "%r_dhi", "%r_t",
        "%r_b0", "%r_b1", "%r_b2", "%r_b3", "%r_cnt", "%r_qid", "%r_lo", "%r_hi", "%r_mid", "%r_v",
        "%r_ilo", "%r_ihi", "%r_i", "%r_kid", "%r_rel", "%r_bit", "%r_one",
    ];
    words_own.extend(accumulators.iter().map(String::as_str));
    let reg_decls = packing_registers((
        &["%p_k", "%p_live", "%p_lead", "%p_meet", "%p_act", "%p_less"],
        &words_own,
        &["%rd_slots", "%rd_count", "%rd_qid", "%rd_kid", "%rd_srow", "%rd_krow", "%rd_smem"],
    ));
    certify_packing_kernel(facts, planned, reg_decls, body)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::codegen::machine::numbers::{self, Argument};

    const TARGETS: [TargetSm; 5] = [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm120a];

    struct Packing {
        chosen: Vec<u8>,
        entry: Vec<i32>,
        own: Option<Vec<i32>>,
        documents: Option<(Vec<i32>, Vec<i32>)>,
    }

    /// `sparse_selection._packed_xla`'s bits, word by word.
    fn expected(spec: PackedBitsSpec, packing: &Packing) -> Vec<i32> {
        let PackedBitsSpec { rows, queries, entries, words, .. } = spec;
        let (rows, queries, entries, words) = (rows as usize, queries as usize, entries as usize, words as usize);
        let keys = 32 * words;
        let mut out = vec![0i32; rows * words * queries];
        for row in 0..rows {
            for q in 0..queries {
                for key in 0..keys {
                    let at = packing.entry[row * keys + key];
                    let mut seen = (0..entries as i32).contains(&at)
                        && packing.chosen[(row * queries + q) * entries + at as usize] != 0;
                    if let Some(own) = &packing.own {
                        let (start, end) = (own[(row * queries + q) * 2], own[(row * queries + q) * 2 + 1]);
                        seen |= (start..end).contains(&(key as i32));
                    }
                    if let Some((qids, kids)) = &packing.documents {
                        let kid = kids[row * keys + key];
                        seen &= kid != 0 && kid == qids[row * queries + q];
                    }
                    if seen {
                        out[(row * words + key / 32) * queries + q] |= 1 << (key % 32);
                    }
                }
            }
        }
        out
    }

    fn bytes<T: Copy>(values: &[T], to: fn(T) -> [u8; 4]) -> Vec<u8> {
        values.iter().flat_map(|v| to(*v)).collect()
    }

    fn packed(spec: PackedBitsSpec, packing: &Packing) -> Vec<i32> {
        let kernel = emit_packed_bits_ptx(spec).unwrap_or_else(|e| panic!("{spec:?}: {e}"));
        let mut memory = vec![packing.chosen.clone(), bytes(&packing.entry, i32::to_le_bytes)];
        let mut names = vec!["p_chosen", "p_entry"];
        if let Some(own) = &packing.own {
            memory.push(bytes(own, i32::to_le_bytes));
            names.push("p_own");
        }
        if let Some((qids, kids)) = &packing.documents {
            memory.extend([bytes(qids, i32::to_le_bytes), bytes(kids, i32::to_le_bytes)]);
            names.extend(["p_qid", "p_kid"]);
        }
        memory.push(vec![0xa5; (spec.rows * spec.words * spec.queries * 4) as usize]);
        names.push("p_out");
        let places: HashMap<&str, usize> = names.iter().enumerate().map(|(nth, name)| (*name, nth)).collect();
        let arguments: Vec<(&str, Argument)> =
            places.iter().map(|(name, buffer)| (*name, Argument::Buffer { buffer: *buffer, first: 0 })).collect();
        let run = numbers::launch(&kernel, &arguments, memory).unwrap_or_else(|why| panic!("{spec:?}: {why}"));
        let out = &run.buffers[places["p_out"]];
        out.as_chunks::<4>().0.iter().map(|word| i32::from_le_bytes(*word)).collect()
    }

    /// Every bit is its key's choice by its query, its query's own run, and the documents of both, on every target,
    /// over queries and words that fill no whole CTA, entries outside the selection, and ids of 0.
    #[test]
    fn every_bit_is_its_keys_choice() {
        let (rows, queries, entries, words) = (2u32, 70u32, 9u32, 11u32);
        let keys = (32 * words) as usize;
        let n = |count: u32| count as usize;
        let chosen: Vec<u8> = (0..n(rows * queries * entries)).map(|i| u8::from(i * 7 % 5 < 2)).collect();
        let entry: Vec<i32> = (0..rows as usize * keys).map(|i| (i * 13 % 23) as i32 - 3).collect();
        let runs: Vec<i32> = (0..n(rows * queries)).flat_map(|i| [(i * 31 % 300) as i32, (i * 31 % 300 + i % 40) as i32]).collect();
        // Documents of three ids and none: the queries' in runs, the keys' too.
        let qids: Vec<i32> = (0..n(rows * queries)).map(|i| (i / 20 % 4) as i32).collect();
        // The last row's keys share no id with its queries, whose CTAs store zeros.
        let kids: Vec<i32> = (0..rows as usize * keys).map(|i| if i < keys { (i / 90 % 4) as i32 } else { 5 }).collect();
        for target_sm in TARGETS {
            for (own, documents) in [(false, false), (true, false), (false, true), (true, true)] {
                let spec = PackedBitsSpec { target_sm, rows, queries, entries, words, own, documents, uses_pdl: false };
                let packing = Packing {
                    chosen: chosen.clone(),
                    entry: entry.clone(),
                    own: own.then(|| runs.clone()),
                    documents: documents.then(|| (qids.clone(), kids.clone())),
                };
                assert_eq!(packed(spec, &packing), expected(spec, &packing), "{spec:?}");
            }
        }
    }

    /// `packed_slot_bits`' words: a query's first `count` slots (at most all), each within the keys and of its query's
    /// document (not 0).
    fn expected_slots(spec: PackedSlotBitsSpec, slots: &[i32], count: &[i32], (qids, kids): (&[i32], &[i32])) -> Vec<i32> {
        let PackedSlotBitsSpec { rows, queries, kept, keys, .. } = spec;
        let (rows, queries, kept, keys) = (rows as usize, queries as usize, kept as usize, keys as usize);
        let words = keys.div_ceil(32);
        let mut out = vec![0i32; rows * words * queries];
        for row in 0..rows {
            for q in 0..queries {
                let live = count[row * queries + q].clamp(0, kept as i32) as usize;
                for &slot in &slots[(row * queries + q) * kept..][..live] {
                    let Ok(slot) = usize::try_from(slot) else { continue };
                    let kid = if slot < keys { kids[row * keys + slot] } else { 0 };
                    if kid != 0 && kid == qids[row * queries + q] {
                        out[(row * words + slot / 32) * queries + q] |= 1 << (slot % 32);
                    }
                }
            }
        }
        out
    }

    /// Every bit is a live slot's of its query's document, on every target: counts past the slots and below 0, slots
    /// past the keys, keys that fill no whole word, disjoint-document CTAs, per-query document skips, peek-skipped
    /// empty intervals, and single-slot hits at `ilo + 1 == count`.
    #[test]
    fn every_bit_is_a_live_slots() {
        let (rows, queries, kept, keys) = (2u32, 70u32, 20u32, 330u32);
        let n = |count: u32| count as usize;
        // Row 0: mixed docs, ascending slots 0..400, counts -3..22, single-slot and empty-interval edge cases.
        // Row 1: disjoint docs on CTA block 0 (queries doc 3, keys[0..256] doc 1) + doc-3 keys in block 1 (`256..330`),
        // exercising both CTA-level `L_ZERO` fast-exit and SMEM key-doc matching across partial tail blocks.
        let mut slots: Vec<i32> = (0..n(rows * queries))
            .flat_map(|q| (0..kept as usize).scan(q % 7, move |at, nth| {
                *at += 1 + (q * 11 + nth * 17) % 39;
                Some(*at as i32)
            }))
            .collect();
        let mut count: Vec<i32> = (0..n(rows * queries)).map(|q| (q % 26) as i32 - 3).collect();
        let mut qids: Vec<i32> = (0..n(rows * queries)).map(|q| (q / 15 % 4) as i32).collect();
        let mut kids: Vec<i32> = (0..n(rows * keys)).map(|k| (k / 70 % 4) as i32).collect();
        // Force row 0 query 1 to hit exactly 1 slot at `ilo + 1 == count` (`slot[0] = 5`), query 2 to peek-skip
        // (`slot[0] = 200`), and query 3 to carry live negative + duplicate slots (`[-5, 12, 12, 129, 129]`).
        slots[n(kept)] = 5;
        count[1] = 1;
        qids[1] = kids[5].max(1);
        kids[5] = qids[1];
        slots[2 * n(kept)] = 200;
        count[2] = 1;
        qids[2] = kids[200].max(1);
        kids[200] = qids[2];
        for (i, val) in [-5, 12, 12, 129, 129].into_iter().enumerate() {
            slots[3 * n(kept) + i] = val;
        }
        count[3] = 5;
        qids[3] = 2;
        kids[12] = 2;
        kids[129] = 2;
        // Force row 1 block 0 (`keys[0..256]`) completely disjoint from row 1 queries (`qid=3` vs `kid=1`),
        // while `keys[256..330]` holds doc 3 (with doc 0 padding at `300..310`).
        for q in 0..n(queries) {
            qids[n(queries) + q] = if q == 5 { 0 } else { 3 };
        }
        for k in 0..n(keys) {
            kids[n(keys) + k] = if k < 256 { 1 } else if (300..310).contains(&k) { 0 } else { 3 };
        }
        let run_case = |spec: PackedSlotBitsSpec, s: &[i32], c: &[i32], (q, k): (&[i32], &[i32])| {
            let kernel = emit_packed_slot_bits_ptx(spec).unwrap_or_else(|e| panic!("{spec:?}: {e}"));
            let words = spec.words();
            let memory = vec![
                bytes(s, i32::to_le_bytes),
                bytes(c, i32::to_le_bytes),
                bytes(q, i32::to_le_bytes),
                bytes(k, i32::to_le_bytes),
                vec![0xa5; (spec.rows * words * spec.queries * 4) as usize],
            ];
            let names = ["p_slots", "p_count", "p_qid", "p_kid", "p_out"];
            let arguments: Vec<(&str, Argument)> =
                names.iter().enumerate().map(|(buffer, name)| (*name, Argument::Buffer { buffer, first: 0 })).collect();
            let run = numbers::launch(&kernel, &arguments, memory).unwrap_or_else(|why| panic!("{spec:?}: {why}"));
            let found: Vec<i32> = run.buffers[4].as_chunks::<4>().0.iter().map(|word| i32::from_le_bytes(*word)).collect();
            assert_eq!(found, expected_slots(spec, s, c, (q, k)), "{spec:?}");
        };
        for target_sm in TARGETS {
            run_case(PackedSlotBitsSpec { target_sm, rows, queries, kept, keys, uses_pdl: false }, &slots, &count, (&qids, &kids));
        }
        // `kept == 1` boundary (negative slot, hit at 7, live in-range doc mismatch at 130, zero count, and OOB slot).
        let k1_slots = [-3, 7, 130, 5, 200];
        let k1_count = [1, 1, 1, 0, 2];
        let k1_qids = [1, 1, 2, 1, 2];
        let k1_kids: Vec<i32> = (0..160).map(|k| if k == 7 || k == 130 { 1 } else { 2 }).collect();
        run_case(
            PackedSlotBitsSpec { target_sm: TargetSm::Sm100a, rows: 1, queries: 5, kept: 1, keys: 160, uses_pdl: false },
            &k1_slots,
            &k1_count,
            (&k1_qids, &k1_kids),
        );
    }
}
