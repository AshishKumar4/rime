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

use rime_facts::TargetSm;
use rime_facts::work::{Work, launch_seconds};

use crate::codegen::abi::{DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, dtype_bit};
use crate::codegen::attention::decode::{PlannedAttentionKernel, legalize_attention_request};
use crate::codegen::attention::plan::{AttentionLaunchPlan, AttentionPlanError, CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cost;
use crate::codegen::ir::{GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, SwizzleMode};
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
    let work = Work {
        device_bytes: chosen_bytes + entry_bytes + own_bytes + qid_bytes + kid_bytes + out_bytes,
        l2_bytes: (ctas * f64::from(BITS_QUERIES) * staged_chosen).max(chosen_bytes)
            + entry_bytes * q_tiles
            + own_bytes * w_tiles
            + qid_bytes * w_tiles
            + kid_bytes * q_tiles
            + out_bytes,
        shared_bytes: ctas
            * (f64::from(BLOCK_KEYS) * if spec.documents { 8.0 } else { 4.0 }
                + f64::from(BITS_QUERIES) * staged_chosen
                + f64::from(THREADS * THREAD_WORDS * 32) * if spec.documents { 9.0 } else { 5.0 }),
        operations: r * q * k * (8.0 + if spec.documents { 4.0 } else { 0.0 } + if spec.own { 4.0 } else { 0.0 }),
        control: ctas * f64::from(THREADS) * if spec.documents { 4.0 } else { 3.0 },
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
    let work = Work {
        device_bytes: slots_bytes + meta_q_bytes + kid_bytes + out_bytes,
        l2_bytes: slots_bytes
            + bsearch_bytes
            + meta_q_bytes * 2.0 * w_tiles
            + (slots_bytes + kid_bytes * q_tiles).min(slots_bytes * 2.0)
            + out_bytes,
        operations: ctas * f64::from(THREADS) * (20.0 * steps) + r * q * kept * 18.0,
        control: ctas * f64::from(THREADS),
        kernels: 1.0,
        ..Work::default()
    };
    bits_launch_seconds(&work, (spec.rows, spec.queries, words), 0, 48, facts)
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

/// What every packing does first: its pointers (to global memory), its CTA's row, query tile and word block, the
/// thread's query (`%r_q`, `%p_held` where within the row, `%rd_rq` its place among all of them), its CTA's first key
/// (`%r_key0`) and the first of its words (`%r_w0`).
fn emit_preamble(body: &mut Vec<String>, pointers: &[(&str, &str)], queries: u32, uses_pdl: bool) {
    if uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in pointers {
        body.extend([format!("ld.param.u64 {reg}, [{param}];"), format!("cvta.to.global.u64 {reg}, {reg};")]);
    }
    let tiles = queries.div_ceil(BITS_QUERIES);
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_cta, %ctaid.x;".into(),
        "mov.u32 %r_row, %ctaid.y;".into(),
        format!("rem.u32 %r_tile, %r_cta, {tiles};"),
        format!("div.u32 %r_blk, %r_cta, {tiles};"),
        format!("and.b32 %r_ql, %r_tid, {};", BITS_QUERIES - 1),
        format!("shr.u32 %r_half, %r_tid, {};", BITS_QUERIES.trailing_zeros()),
        format!("mad.lo.u32 %r_q, %r_tile, {BITS_QUERIES}, %r_ql;"),
        format!("setp.lt.u32 %p_held, %r_q, {queries};"),
        format!("shl.b32 %r_key0, %r_blk, {};", BLOCK_KEYS.trailing_zeros()),
        format!("mul.wide.u32 %rd_rq, %r_row, {queries};"),
        "cvt.u64.u32 %rd_t, %r_q;".into(),
        "add.u64 %rd_rq, %rd_rq, %rd_t;".into(),
        format!("mul.lo.u32 %r_w0, %r_blk, {BITS_WORDS};"),
        format!("mad.lo.u32 %r_w0, %r_half, {THREAD_WORDS}, %r_w0;"),
    ]);
}

/// A store of the thread's word `nth`, `value`, where the word lies within the row and the query is held.
fn emit_store(body: &mut Vec<String>, (nth, value): (u32, &str), (queries, words): (u32, u32)) {
    body.extend([
        format!("add.u32 %r_w, %r_w0, {nth};"),
        format!("setp.lt.u32 %p_st, %r_w, {words};"),
        "and.pred %p_st, %p_st, %p_held;".into(),
        format!("mul.wide.u32 %rd_t, %r_row, {words};"),
        "cvt.u64.u32 %rd_ptr, %r_w;".into(),
        "add.u64 %rd_t, %rd_t, %rd_ptr;".into(),
        format!("mul.lo.u64 %rd_t, %rd_t, {queries};"),
        "cvt.u64.u32 %rd_ptr, %r_q;".into(),
        "add.u64 %rd_t, %rd_t, %rd_ptr;".into(),
        "shl.b64 %rd_t, %rd_t, 2;".into(),
        "add.u64 %rd_ptr, %rd_out, %rd_t;".into(),
        format!("@%p_st st.global.u32 [%rd_ptr], {value};"),
    ]);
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
    let mut body: Vec<String> = Vec::with_capacity(256);
    let mut pointers = vec![("%rd_chosen", "p_chosen"), ("%rd_entry", "p_entry"), ("%rd_out", "p_out")];
    if spec.own {
        pointers.push(("%rd_own", "p_own"));
    }
    if spec.documents {
        pointers.extend([("%rd_qid", "p_qid"), ("%rd_kid", "p_kid")]);
    }
    emit_preamble(&mut body, &pointers, queries, spec.uses_pdl);
    body.extend([
        "mov.u64 %rd_smem, smem_bits;".into(),
        "cvt.u32.u64 %r_sm, %rd_smem;".into(),
        format!("mul.lo.u64 %rd_t, %rd_rq, {entries};"),
        "add.u64 %rd_sel, %rd_chosen, %rd_t;".into(),
        "cvt.u64.u32 %rd_krow, %r_row;".into(),
        format!("mul.lo.u64 %rd_krow, %rd_krow, {};", u64::from(keys) * 4),
    ]);
    // The CTA's keys' entries (and ids) into shared memory, `THREADS` apart: past the last key, an entry of none's.
    // Track CTA-wide valid `[e_lo, e_hi]` so contiguous entry spans (`<= 256`) stage `chosen` coalesced in SMEM.
    for nth in 0..BLOCK_KEYS / THREADS {
        let local = nth * THREADS;
        body.extend([
            format!("add.u32 %r_k, %r_tid, {local};"),
            "add.u32 %r_kg, %r_key0, %r_k;".into(),
            format!("setp.lt.u32 %p_k, %r_kg, {keys};"),
            "mov.u32 %r_e, 0xFFFFFFFF;".into(),
            "mul.wide.u32 %rd_t, %r_kg, 4;".into(),
            "add.u64 %rd_t, %rd_t, %rd_krow;".into(),
            "add.u64 %rd_ptr, %rd_entry, %rd_t;".into(),
            "@%p_k ld.global.u32 %r_e, [%rd_ptr];".into(),
            "shl.b32 %r_ka, %r_k, 2;".into(),
            "add.u32 %r_ka, %r_ka, %r_sm;".into(),
            "st.shared.u32 [%r_ka], %r_e;".into(),
            "setp.ge.s32 %p_live, %r_e, 0;".into(),
            format!("setp.lt.s32 %p_t, %r_e, {entries};"),
            "and.pred %p_live, %p_live, %p_t;".into(),
            "selp.b32 %r_t, %r_e, 0x7FFFFFFF, %p_live;".into(),
            if nth == 0 { "mov.u32 %r_elo, %r_t;".into() } else { "min.s32 %r_elo, %r_elo, %r_t;".into() },
            "selp.b32 %r_t, %r_e, 0x80000000, %p_live;".into(),
            if nth == 0 { "mov.u32 %r_ehi, %r_t;".into() } else { "max.s32 %r_ehi, %r_ehi, %r_t;".into() },
        ]);
        if spec.documents {
            body.extend([
                "mov.u32 %r_kid, 0;".into(),
                "add.u64 %rd_ptr, %rd_kid, %rd_t;".into(),
                "@%p_k ld.global.u32 %r_kid, [%rd_ptr];".into(),
                format!("st.shared.u32 [%r_ka+{}], %r_kid;", BLOCK_KEYS * 4),
                // The bounds of the thread's keys' ids that are not 0.
                "setp.ne.u32 %p_live, %r_kid, 0;".into(),
                "selp.b32 %r_t, %r_kid, 0x7FFFFFFF, %p_live;".into(),
                if nth == 0 { "mov.u32 %r_klo, %r_t;".into() } else { "min.s32 %r_klo, %r_klo, %r_t;".into() },
                "selp.b32 %r_t, %r_kid, 0x80000000, %p_live;".into(),
                if nth == 0 { "mov.u32 %r_khi, %r_t;".into() } else { "max.s32 %r_khi, %r_khi, %r_t;".into() },
            ]);
        }
    }
    if spec.own {
        body.extend([
            "mov.u32 %r_rs, 0;".into(),
            "mov.u32 %r_re, 0;".into(),
            "mul.lo.u64 %rd_t, %rd_rq, 8;".into(),
            "add.u64 %rd_ptr, %rd_own, %rd_t;".into(),
            "@%p_held ld.global.v2.u32 {%r_rs, %r_re}, [%rd_ptr];".into(),
        ]);
    }
    let bounds = spec.bounds_off();
    let ebounds = bounds + (THREADS / 32) * 16;
    if spec.documents {
        body.extend([
            "mov.u32 %r_qid, 0;".into(),
            "mul.lo.u64 %rd_t, %rd_rq, 4;".into(),
            "add.u64 %rd_ptr, %rd_qid, %rd_t;".into(),
            "@%p_held ld.global.u32 %r_qid, [%rd_ptr];".into(),
            "setp.ne.u32 %p_live, %r_qid, 0;".into(),
            "selp.b32 %r_qlo, %r_qid, 0x7FFFFFFF, %p_live;".into(),
            "selp.b32 %r_qhi, %r_qid, 0x80000000, %p_live;".into(),
        ]);
        for delta in [16, 8, 4, 2, 1] {
            for (reg, op) in [
                ("%r_qlo", "min"), ("%r_qhi", "max"), ("%r_klo", "min"), ("%r_khi", "max"),
                ("%r_elo", "min"), ("%r_ehi", "max"),
            ] {
                body.extend([
                    format!("shfl.sync.bfly.b32 %r_t, {reg}, {delta}, 31, 0xffffffff;"),
                    format!("{op}.s32 {reg}, {reg}, %r_t;"),
                ]);
            }
        }
        body.extend([
            "and.b32 %r_t, %r_tid, 31;".into(),
            "setp.eq.u32 %p_lead, %r_t, 0;".into(),
            "shr.u32 %r_t, %r_tid, 5;".into(),
            "shl.b32 %r_b0, %r_t, 4;".into(),
            "add.u32 %r_b0, %r_b0, %r_sm;".into(),
            format!("@%p_lead st.shared.v4.u32 [%r_b0+{bounds}], {{%r_qlo, %r_qhi, %r_klo, %r_khi}};"),
            "shl.b32 %r_b0, %r_t, 3;".into(),
            "add.u32 %r_b0, %r_b0, %r_sm;".into(),
            format!("@%p_lead st.shared.v2.u32 [%r_b0+{ebounds}], {{%r_elo, %r_ehi}};"),
            "bar.sync 0;".into(),
        ]);
        for warp in 0..THREADS / 32 {
            body.push(format!("ld.shared.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%r_sm+{}];", bounds + warp * 16));
            if warp == 0 {
                body.extend(["mov.u32 %r_qlo, %r_b0;", "mov.u32 %r_qhi, %r_b1;", "mov.u32 %r_klo, %r_b2;", "mov.u32 %r_khi, %r_b3;"].map(String::from));
            } else {
                body.extend(["min.s32 %r_qlo, %r_qlo, %r_b0;", "max.s32 %r_qhi, %r_qhi, %r_b1;", "min.s32 %r_klo, %r_klo, %r_b2;", "max.s32 %r_khi, %r_khi, %r_b3;"].map(String::from));
            }
            body.push(format!("ld.shared.v2.u32 {{%r_b0, %r_b1}}, [%r_sm+{}];", ebounds + warp * 8));
            if warp == 0 {
                body.extend(["mov.u32 %r_elo, %r_b0;", "mov.u32 %r_ehi, %r_b1;"].map(String::from));
            } else {
                body.extend(["min.s32 %r_elo, %r_elo, %r_b0;", "max.s32 %r_ehi, %r_ehi, %r_b1;"].map(String::from));
            }
        }
        // Some live query, some live key, and their bounds meet.
        body.extend([
            "setp.le.s32 %p_meet, %r_qlo, %r_qhi;".into(),
            "setp.le.s32 %p_t, %r_klo, %r_khi;".into(),
            "and.pred %p_meet, %p_meet, %p_t;".into(),
            "setp.le.s32 %p_t, %r_qlo, %r_khi;".into(),
            "and.pred %p_meet, %p_meet, %p_t;".into(),
            "setp.le.s32 %p_t, %r_klo, %r_qhi;".into(),
            "and.pred %p_meet, %p_meet, %p_t;".into(),
            "@!%p_meet bra L_ZERO;".into(),
        ]);
    } else {
        for delta in [16, 8, 4, 2, 1] {
            for (reg, op) in [("%r_elo", "min"), ("%r_ehi", "max")] {
                body.extend([
                    format!("shfl.sync.bfly.b32 %r_t, {reg}, {delta}, 31, 0xffffffff;"),
                    format!("{op}.s32 {reg}, {reg}, %r_t;"),
                ]);
            }
        }
        body.extend([
            "and.b32 %r_t, %r_tid, 31;".into(),
            "setp.eq.u32 %p_lead, %r_t, 0;".into(),
            "shr.u32 %r_t, %r_tid, 5;".into(),
            "shl.b32 %r_b0, %r_t, 3;".into(),
            "add.u32 %r_b0, %r_b0, %r_sm;".into(),
            format!("@%p_lead st.shared.v2.u32 [%r_b0+{ebounds}], {{%r_elo, %r_ehi}};"),
            "bar.sync 0;".into(),
        ]);
        for warp in 0..THREADS / 32 {
            body.push(format!("ld.shared.v2.u32 {{%r_b0, %r_b1}}, [%r_sm+{}];", ebounds + warp * 8));
            if warp == 0 {
                body.extend(["mov.u32 %r_elo, %r_b0;", "mov.u32 %r_ehi, %r_b1;"].map(String::from));
            } else {
                body.extend(["min.s32 %r_elo, %r_elo, %r_b0;", "max.s32 %r_ehi, %r_ehi, %r_b1;"].map(String::from));
            }
        }
    }
    // Stage `chosen[q_tile..+64, e_lo..=e_hi]` coalesced into padded SMEM when valid entries span `<= 256` bytes.
    let chosen_off = spec.chosen_off();
    body.extend([
        format!("add.u32 %r_cs, %r_sm, {chosen_off};"),
        "setp.le.s32 %p_span, %r_elo, %r_ehi;".into(),
        "sub.u32 %r_espan, %r_ehi, %r_elo;".into(),
        format!("setp.lt.u32 %p_t, %r_espan, {CHOSEN_SPAN};"),
        "and.pred %p_span, %p_span, %p_t;".into(),
        "add.u32 %r_espan, %r_espan, 1;".into(),
        "@!%p_span bra L_NO_STAGE;".into(),
        // Each of the 4 warps cooperatively loads 16 query rows, 32 contiguous entry bytes per warp step.
        "shr.u32 %r_sq, %r_tid, 5;".into(),
        "and.b32 %r_slane, %r_tid, 31;".into(),
        format!("mul.lo.u32 %r_qbase, %r_tile, {BITS_QUERIES};"),
        format!("mul.wide.u32 %rd_rowq, %r_row, {queries};"),
        "L_STG_Q:".into(),
        format!("setp.ge.u32 %p_t, %r_sq, {BITS_QUERIES}; @%p_t bra L_STG_DONE;"),
        "add.u32 %r_gq, %r_qbase, %r_sq;".into(),
        format!("setp.ge.u32 %p_t, %r_gq, {queries}; @%p_t bra L_STG_DONE;"),
        "cvt.u64.u32 %rd_t, %r_gq; add.u64 %rd_t, %rd_rowq, %rd_t;".into(),
        format!("mul.lo.u64 %rd_t, %rd_t, {entries}; add.u64 %rd_qsel, %rd_chosen, %rd_t;"),
        "cvt.u64.u32 %rd_t, %r_elo; add.u64 %rd_qsel, %rd_qsel, %rd_t;".into(),
        format!("mad.lo.u32 %r_qs, %r_sq, {CHOSEN_STRIDE}, %r_cs;"),
        "mov.u32 %r_se, %r_slane;".into(),
        "L_STG_E:".into(),
        "setp.ge.u32 %p_t, %r_se, %r_espan; @%p_t bra L_STG_QN;".into(),
        "cvt.u64.u32 %rd_t, %r_se; add.u64 %rd_ptr, %rd_qsel, %rd_t;".into(),
        "ld.global.u8 %r_c, [%rd_ptr];".into(),
        "add.u32 %r_ca, %r_qs, %r_se;".into(),
        "st.shared.u8 [%r_ca], %r_c;".into(),
        "add.u32 %r_se, %r_se, 32; bra L_STG_E;".into(),
        "L_STG_QN:".into(),
        format!("add.u32 %r_sq, %r_sq, {}; bra L_STG_Q;", THREADS / 32),
        "L_STG_DONE:".into(),
        "bar.sync 0;".into(),
        "L_NO_STAGE:".into(),
        format!("mad.lo.u32 %r_qsm, %r_ql, {CHOSEN_STRIDE}, %r_cs;"),
        "mov.u32 %r_pe, 0xFFFFFFFF; mov.u32 %r_pc, 0;".into(),
    ]);
    for nth in 0..THREAD_WORDS {
        let label = format!("L_BIT{nth}");
        body.extend([
            "mov.u32 %r_acc, 0;".into(),
            "mov.u32 %r_bit, 0;".into(),
            format!("mad.lo.u32 %r_kl, %r_half, {}, {};", THREAD_WORDS * 32, nth * 32),
            format!("{label}:"),
            "add.u32 %r_k, %r_kl, %r_bit;".into(),
            "shl.b32 %r_ka, %r_k, 2;".into(),
            "add.u32 %r_ka, %r_ka, %r_sm;".into(),
            "ld.shared.u32 %r_e, [%r_ka];".into(),
            "setp.ge.s32 %p_named, %r_e, 0;".into(),
            format!("setp.lt.s32 %p_t, %r_e, {entries};"),
            "and.pred %p_named, %p_named, %p_t;".into(),
            "and.pred %p_named, %p_named, %p_held;".into(),
        ]);
        if spec.documents {
            body.extend([
                format!("ld.shared.u32 %r_kid, [%r_ka+{}];", BLOCK_KEYS * 4),
                "setp.eq.s32 %p_same, %r_kid, %r_qid;".into(),
                "setp.ne.u32 %p_t, %r_kid, 0;".into(),
                "and.pred %p_same, %p_same, %p_t;".into(),
                "and.pred %p_named, %p_named, %p_same;".into(),
            ]);
        }
        body.extend([
            "mov.u32 %r_c, 0;".into(),
            format!("@!%p_named bra {label}_DONE;"),
            format!("@!%p_span bra {label}_GLB;"),
            "sub.u32 %r_t, %r_e, %r_elo;".into(),
            "add.u32 %r_ca, %r_qsm, %r_t;".into(),
            "ld.shared.u8 %r_c, [%r_ca];".into(),
            format!("bra {label}_DONE;"),
            format!("{label}_GLB:"),
            "setp.eq.u32 %p_t, %r_e, %r_pe;".into(),
            "mov.u32 %r_c, %r_pc;".into(),
            format!("@%p_t bra {label}_DONE;"),
            "cvt.u64.u32 %rd_t, %r_e;".into(),
            "add.u64 %rd_ptr, %rd_sel, %rd_t;".into(),
            "ld.global.u8 %r_c, [%rd_ptr];".into(),
            "mov.u32 %r_pe, %r_e; mov.u32 %r_pc, %r_c;".into(),
            format!("{label}_DONE:"),
            "setp.ne.u32 %p_seen, %r_c, 0;".into(),
        ]);
        if spec.own {
            body.extend([
                "add.u32 %r_kg, %r_key0, %r_k;".into(),
                "setp.ge.s32 %p_t, %r_kg, %r_rs;".into(),
                "setp.lt.s32 %p_run, %r_kg, %r_re;".into(),
                "and.pred %p_run, %p_run, %p_t;".into(),
            ]);
            if spec.documents {
                body.push("and.pred %p_run, %p_run, %p_same;".into());
            }
            body.push("or.pred %p_seen, %p_seen, %p_run;".into());
        }
        body.extend([
            "selp.b32 %r_t, 1, 0, %p_seen;".into(),
            "shl.b32 %r_t, %r_t, %r_bit;".into(),
            "or.b32 %r_acc, %r_acc, %r_t;".into(),
            "add.u32 %r_bit, %r_bit, 1;".into(),
            "setp.lt.u32 %p_t, %r_bit, 32;".into(),
            format!("@%p_t bra {label};"),
        ]);
        emit_store(&mut body, (nth, "%r_acc"), (queries, words));
    }
    if spec.documents {
        body.push("bra L_END;".into());
        body.extend(["L_ZERO:".into(), "mov.u32 %r_acc, 0;".into()]);
        for nth in 0..THREAD_WORDS {
            emit_store(&mut body, (nth, "%r_acc"), (queries, words));
        }
        body.push("L_END:".into());
    }
    body.push("ret;".into());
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
    let kernel = PtxKernel {
        name: planned.kernel_name.clone(),
        params: planned.params.clone(),
        directives: KernelDirectives { reqntid: Some([THREADS, 1, 1]), maxntid: None, minnctapersm: None, reqnctapercluster: None },
        extern_shared_sym: Some("smem_bits".into()),
        reg_decls,
        body: body.into(),
    };
    certify_kernel(Emitter::PackedBits, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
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
}

/// Plans `spec` on `facts` (`packing_plan`): each thread finds where its query's slots enter and leave its 128 keys by
/// two binary searches, and needs no shared memory.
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
    packing_plan((spec.target_sm, spec.uses_pdl), kernel_name, operands, (rows, queries, spec.words()), 0, facts)
}

pub fn emit_packed_slot_bits_ptx(spec: PackedSlotBitsSpec) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_packed_slot_bits_ptx_with_facts(spec, facts)
}

/// Emits `spec` on `facts`: each thread takes its query's first `count` slots between the bounds of its 128 keys,
/// found by binary search, and sets each one's bit in the one of its four words it falls in where its key's document
/// is its query's.
pub fn emit_packed_slot_bits_ptx_with_facts(
    spec: PackedSlotBitsSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_packed_slot_bits_with_facts(spec, facts)?;
    let PackedSlotBitsSpec { queries, kept, keys, .. } = spec;
    let words = spec.words();
    let mut body: Vec<String> = Vec::with_capacity(192);
    let pointers = [("%rd_slots", "p_slots"), ("%rd_count", "p_count"), ("%rd_qid", "p_qid"), ("%rd_kid", "p_kid"), ("%rd_out", "p_out")];
    emit_preamble(&mut body, &pointers, queries, spec.uses_pdl);
    body.extend([
        // The thread's keys `[%r_klo, %r_khi)`, its query's live slots and document.
        format!("mad.lo.u32 %r_klo, %r_half, {}, %r_key0;", THREAD_WORDS * 32),
        format!("add.u32 %r_khi, %r_klo, {};", THREAD_WORDS * 32),
        format!("min.u32 %r_khi, %r_khi, {keys};"),
        "mov.u32 %r_cnt, 0;".into(),
        "mov.u32 %r_qid, 0;".into(),
        "shl.b64 %rd_t, %rd_rq, 2;".into(),
        "add.u64 %rd_ptr, %rd_count, %rd_t;".into(),
        "@%p_held ld.global.u32 %r_cnt, [%rd_ptr];".into(),
        "add.u64 %rd_ptr, %rd_qid, %rd_t;".into(),
        "@%p_held ld.global.u32 %r_qid, [%rd_ptr];".into(),
        format!("min.s32 %r_cnt, %r_cnt, {kept};"),
        "max.s32 %r_cnt, %r_cnt, 0;".into(),
        format!("mul.lo.u64 %rd_t, %rd_rq, {};", u64::from(kept) * 4),
        "add.u64 %rd_srow, %rd_slots, %rd_t;".into(),
        "cvt.u64.u32 %rd_krow, %r_row;".into(),
        format!("mul.lo.u64 %rd_krow, %rd_krow, {};", u64::from(keys) * 4),
        "add.u64 %rd_krow, %rd_kid, %rd_krow;".into(),
    ]);
    // The first of the live slots not below `target`, in as many halvings as `kept` has bits.
    let steps = u32::BITS - kept.leading_zeros();
    for (target, found, label) in [("%r_klo", "%r_ilo", "L_LOW"), ("%r_khi", "%r_ihi", "L_HIGH")] {
        body.extend([
            "mov.u32 %r_lo, 0;".into(),
            "mov.u32 %r_hi, %r_cnt;".into(),
            "mov.u32 %r_step, 0;".into(),
            format!("{label}:"),
            "setp.lt.u32 %p_act, %r_lo, %r_hi;".into(),
            "add.u32 %r_mid, %r_lo, %r_hi;".into(),
            "shr.u32 %r_mid, %r_mid, 1;".into(),
            "mul.wide.u32 %rd_t, %r_mid, 4;".into(),
            "add.u64 %rd_ptr, %rd_srow, %rd_t;".into(),
            "mov.u32 %r_v, 0;".into(),
            "@%p_act ld.global.u32 %r_v, [%rd_ptr];".into(),
            format!("setp.lt.s32 %p_less, %r_v, {target};"),
            "and.pred %p_up, %p_act, %p_less;".into(),
            "not.pred %p_less, %p_less;".into(),
            "and.pred %p_down, %p_act, %p_less;".into(),
            "@%p_up add.u32 %r_lo, %r_mid, 1;".into(),
            "@%p_down mov.u32 %r_hi, %r_mid;".into(),
            "add.u32 %r_step, %r_step, 1;".into(),
            format!("setp.lt.u32 %p_t, %r_step, {steps};"),
            format!("@%p_t bra {label};"),
            format!("mov.u32 {found}, %r_lo;"),
        ]);
    }
    body.extend((0..THREAD_WORDS).map(|nth| format!("mov.u32 %r_acc{nth}, 0;")));
    body.extend([
        "mov.u32 %r_i, %r_ilo;".into(),
        "L_SLOT:".into(),
        "setp.ge.u32 %p_t, %r_i, %r_ihi;".into(),
        "@%p_t bra L_SLOTS;".into(),
        "mul.wide.u32 %rd_t, %r_i, 4;".into(),
        "add.u64 %rd_ptr, %rd_srow, %rd_t;".into(),
        "ld.global.u32 %r_v, [%rd_ptr];".into(),
        "setp.ge.s32 %p_live, %r_v, %r_klo;".into(),
        "setp.lt.s32 %p_t, %r_v, %r_khi;".into(),
        "and.pred %p_live, %p_live, %p_t;".into(),
        "mov.u32 %r_kid, 0;".into(),
        "mul.wide.u32 %rd_t, %r_v, 4;".into(),
        "add.u64 %rd_ptr, %rd_krow, %rd_t;".into(),
        "@%p_live ld.global.u32 %r_kid, [%rd_ptr];".into(),
        "setp.eq.s32 %p_t, %r_kid, %r_qid;".into(),
        "and.pred %p_live, %p_live, %p_t;".into(),
        "setp.ne.u32 %p_t, %r_kid, 0;".into(),
        "and.pred %p_live, %p_live, %p_t;".into(),
        "sub.u32 %r_rel, %r_v, %r_klo;".into(),
        "and.b32 %r_bit, %r_rel, 31;".into(),
        "mov.u32 %r_one, 1;".into(),
        "shl.b32 %r_one, %r_one, %r_bit;".into(),
        "shr.u32 %r_rel, %r_rel, 5;".into(),
    ]);
    for nth in 0..THREAD_WORDS {
        body.extend([
            format!("setp.eq.u32 %p_t, %r_rel, {nth};"),
            "and.pred %p_t, %p_t, %p_live;".into(),
            "selp.b32 %r_v, %r_one, 0, %p_t;".into(),
            format!("or.b32 %r_acc{nth}, %r_acc{nth}, %r_v;"),
        ]);
    }
    body.extend(["add.u32 %r_i, %r_i, 1;".into(), "bra L_SLOT;".into(), "L_SLOTS:".into()]);
    for nth in 0..THREAD_WORDS {
        emit_store(&mut body, (nth, &format!("%r_acc{nth}")), (queries, words));
    }
    body.push("ret;".into());
    let accumulators: Vec<String> = (0..THREAD_WORDS).map(|nth| format!("%r_acc{nth}")).collect();
    let mut words_own = vec![
        "%r_klo", "%r_khi", "%r_cnt", "%r_qid", "%r_lo", "%r_hi", "%r_step", "%r_mid", "%r_v", "%r_ilo", "%r_ihi", "%r_i",
        "%r_kid", "%r_rel", "%r_bit", "%r_one",
    ];
    words_own.extend(accumulators.iter().map(String::as_str));
    let reg_decls = packing_registers((
        &["%p_act", "%p_less", "%p_up", "%p_down", "%p_live"],
        &words_own,
        &["%rd_slots", "%rd_count", "%rd_qid", "%rd_kid", "%rd_srow", "%rd_krow"],
    ));
    let kernel = PtxKernel {
        name: planned.kernel_name.clone(),
        params: planned.params.clone(),
        directives: KernelDirectives { reqntid: Some([THREADS, 1, 1]), maxntid: None, minnctapersm: None, reqnctapercluster: None },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    certify_kernel(Emitter::PackedBits, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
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
    /// past the keys, and keys that fill no whole word.
    #[test]
    fn every_bit_is_a_live_slots() {
        let (rows, queries, kept, keys) = (2u32, 70u32, 20u32, 330u32);
        let n = |count: u32| count as usize;
        // Each query's slots ascending, 0 to 400 apart by 1 to 39.
        let slots: Vec<i32> = (0..n(rows * queries))
            .flat_map(|q| (0..kept as usize).scan(q % 7, move |at, nth| {
                *at += 1 + (q * 11 + nth * 17) % 39;
                Some(*at as i32)
            }))
            .collect();
        let count: Vec<i32> = (0..n(rows * queries)).map(|q| (q % 26) as i32 - 3).collect();
        let qids: Vec<i32> = (0..n(rows * queries)).map(|q| (q / 15 % 4) as i32).collect();
        let kids: Vec<i32> = (0..n(rows * keys)).map(|k| (k / 70 % 4) as i32).collect();
        for target_sm in TARGETS {
            let spec = PackedSlotBitsSpec { target_sm, rows, queries, kept, keys, uses_pdl: false };
            let kernel = emit_packed_slot_bits_ptx(spec).unwrap_or_else(|e| panic!("{spec:?}: {e}"));
            let words = spec.words();
            let memory = vec![
                bytes(&slots, i32::to_le_bytes),
                bytes(&count, i32::to_le_bytes),
                bytes(&qids, i32::to_le_bytes),
                bytes(&kids, i32::to_le_bytes),
                vec![0xa5; (rows * words * queries * 4) as usize],
            ];
            let names = ["p_slots", "p_count", "p_qid", "p_kid", "p_out"];
            let arguments: Vec<(&str, Argument)> =
                names.iter().enumerate().map(|(buffer, name)| (*name, Argument::Buffer { buffer, first: 0 })).collect();
            let run = numbers::launch(&kernel, &arguments, memory).unwrap_or_else(|why| panic!("{spec:?}: {why}"));
            let found: Vec<i32> = run.buffers[4].as_chunks::<4>().0.iter().map(|word| i32::from_le_bytes(*word)).collect();
            assert_eq!(found, expected_slots(spec, &slots, &count, (&qids, &kids)), "{spec:?}");
        }
    }
}
