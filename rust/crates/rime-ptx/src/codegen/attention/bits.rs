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

use crate::codegen::abi::{DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, dtype_bit};
use crate::codegen::attention::decode::{PlannedAttentionKernel, legalize_attention_request};
use crate::codegen::attention::plan::{AttentionLaunchPlan, AttentionPlanError, CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ};
use crate::codegen::certify::{EmitError, certify_kernel};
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

impl PackedBitsSpec {
    fn keys(self) -> u32 {
        self.words * 32
    }

    fn tiles(self) -> u32 {
        self.queries.div_ceil(BITS_QUERIES)
    }

    fn blocks(self) -> u32 {
        self.words.div_ceil(BITS_WORDS)
    }

    /// The keys' entries, then (with documents) their ids, then four bounds of ids a warp.
    fn smem_bytes(self) -> u32 {
        if self.documents { 2 * BLOCK_KEYS * 4 + THREADS / 32 * 16 } else { BLOCK_KEYS * 4 }
    }
}

/// Plans `spec` on `facts`: a CTA of 128 threads a row's 64 queries and 8 words, the CTAs of a row's words and queries
/// along `x` (its queries first) and its rows along `y`.
pub fn plan_packed_bits_with_facts(
    spec: PackedBitsSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let PackedBitsSpec { rows, queries, entries, words, .. } = spec;
    let ctas = spec.tiles().checked_mul(spec.blocks()).filter(|ctas| *ctas <= CUDA_MAX_GRID_X);
    // Entries compare as signed 32-bit integers.
    if rows == 0 || queries == 0 || entries == 0 || entries > i32::MAX as u32 || words == 0 || words.checked_mul(32).is_none() {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let (Some(ctas), true) = (ctas, rows <= CUDA_MAX_GRID_YZ) else {
        return Err(AttentionPlanError::InvalidDimensions);
    };
    let smem_bytes = spec.smem_bytes();
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_packed_bits_b{rows}_q{queries}_t{entries}_w{words}{}{}{}_{arch}",
        if spec.own { "_own" } else { "" },
        if spec.documents { "_docs" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let any = DimConstraint::AnyPos;
    let buffer = |dtype: BufferDType, dims: &[u32]| {
        let mut all = [any; 5];
        dims.iter().zip(&mut all).for_each(|(dim, at)| *at = DimConstraint::Fixed(*dim));
        FormalBufferSpec { dtype_mask: dtype_bit(dtype), rank: Some(dims.len() as u8), dims: all, same_dtype_as_arg: None }
    };
    let keys = spec.keys();
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = vec![pointer("p_chosen"), pointer("p_entry")];
    let mut arg_specs = vec![buffer(BufferDType::U8, &[rows, queries, entries]), buffer(BufferDType::S32, &[rows, keys])];
    if spec.own {
        params.push(pointer("p_own"));
        arg_specs.push(buffer(BufferDType::S32, &[rows, queries, 2]));
    }
    if spec.documents {
        params.extend([pointer("p_qid"), pointer("p_kid")]);
        arg_specs.extend([buffer(BufferDType::S32, &[rows, queries]), buffer(BufferDType::S32, &[rows, keys])]);
    }
    let mut param_roles: Vec<FormalParamRole> = (0..arg_specs.len() as u8).map(FormalParamRole::DeviceArg).collect();
    params.push(pointer("p_out"));
    param_roles.push(FormalParamRole::DeviceRet(0));
    let formal_abi = FormalKernelAbi {
        scalar_rules: vec![crate::codegen::abi::ScalarParamRule::Any; param_roles.len()],
        param_roles,
        arg_specs,
        ret_specs: vec![buffer(BufferDType::S32, &[rows, words, queries])],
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
        target_sm: spec.target_sm,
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
        uses_pdl: spec.uses_pdl,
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
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan,
        tmem_columns: 0,
        threads_per_block: THREADS,
        formal_abi,
        kernel_name,
        params,
    })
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
    let (keys, tiles) = (spec.keys(), spec.tiles());
    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let mut pointers = vec![("%rd_chosen", "p_chosen"), ("%rd_entry", "p_entry"), ("%rd_out", "p_out")];
    if spec.own {
        pointers.push(("%rd_own", "p_own"));
    }
    if spec.documents {
        pointers.extend([("%rd_qid", "p_qid"), ("%rd_kid", "p_kid")]);
    }
    for (reg, param) in pointers {
        body.extend([format!("ld.param.u64 {reg}, [{param}];"), format!("cvta.to.global.u64 {reg}, {reg};")]);
    }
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
        // The query's place among all of them, and the words' first a thread stores.
        format!("mul.wide.u32 %rd_rq, %r_row, {queries};"),
        "cvt.u64.u32 %rd_t, %r_q;".into(),
        "add.u64 %rd_rq, %rd_rq, %rd_t;".into(),
        format!("mul.lo.u64 %rd_t, %rd_rq, {entries};"),
        "add.u64 %rd_sel, %rd_chosen, %rd_t;".into(),
        format!("mul.lo.u32 %r_w0, %r_blk, {BITS_WORDS};"),
        format!("mad.lo.u32 %r_w0, %r_half, {THREAD_WORDS}, %r_w0;"),
        "mov.u64 %rd_smem, smem_bits;".into(),
        "cvt.u32.u64 %r_sm, %rd_smem;".into(),
        "cvt.u64.u32 %rd_krow, %r_row;".into(),
        format!("mul.lo.u64 %rd_krow, %rd_krow, {};", u64::from(keys) * 4),
    ]);
    // The CTA's keys' entries (and ids) into shared memory, `THREADS` apart: past the last key, an entry of none's.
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
    if spec.documents {
        let bounds = BLOCK_KEYS * 8;
        body.extend([
            "mov.u32 %r_qid, 0;".into(),
            "mul.lo.u64 %rd_t, %rd_rq, 4;".into(),
            "add.u64 %rd_ptr, %rd_qid, %rd_t;".into(),
            "@%p_held ld.global.u32 %r_qid, [%rd_ptr];".into(),
            "setp.ne.u32 %p_live, %r_qid, 0;".into(),
            "selp.b32 %r_qlo, %r_qid, 0x7FFFFFFF, %p_live;".into(),
            "selp.b32 %r_qhi, %r_qid, 0x80000000, %p_live;".into(),
        ]);
        // The warp's bounds, then the CTA's, from each warp's in shared memory.
        for delta in [16, 8, 4, 2, 1] {
            for (reg, op) in [("%r_qlo", "min"), ("%r_qhi", "max"), ("%r_klo", "min"), ("%r_khi", "max")] {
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
            "shl.b32 %r_t, %r_t, 4;".into(),
            "add.u32 %r_t, %r_t, %r_sm;".into(),
            format!("@%p_lead st.shared.v4.u32 [%r_t+{bounds}], {{%r_qlo, %r_qhi, %r_klo, %r_khi}};"),
            "bar.sync 0;".into(),
        ]);
        for warp in 0..THREADS / 32 {
            body.push(format!("ld.shared.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%r_sm+{}];", bounds + warp * 16));
            if warp == 0 {
                body.extend(["mov.u32 %r_qlo, %r_b0;", "mov.u32 %r_qhi, %r_b1;", "mov.u32 %r_klo, %r_b2;", "mov.u32 %r_khi, %r_b3;"].map(String::from));
            } else {
                body.extend(["min.s32 %r_qlo, %r_qlo, %r_b0;", "max.s32 %r_qhi, %r_qhi, %r_b1;", "min.s32 %r_klo, %r_klo, %r_b2;", "max.s32 %r_khi, %r_khi, %r_b3;"].map(String::from));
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
        body.push("bar.sync 0;".into());
    }
    // A store of each word the thread holds whose word is within the row.
    let store = |body: &mut Vec<String>, nth: u32, value: &str| {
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
    };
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
            "cvt.u64.u32 %rd_t, %r_e;".into(),
            "add.u64 %rd_ptr, %rd_sel, %rd_t;".into(),
            "@%p_named ld.global.u8 %r_c, [%rd_ptr];".into(),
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
        store(&mut body, nth, "%r_acc");
    }
    if spec.documents {
        body.push("bra L_END;".into());
        body.extend(["L_ZERO:".into(), "mov.u32 %r_acc, 0;".into()]);
        for nth in 0..THREAD_WORDS {
            store(&mut body, nth, "%r_acc");
        }
        body.push("L_END:".into());
    }
    body.push("ret;".into());
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_held", "%p_k", "%p_live", "%p_lead", "%p_meet", "%p_t", "%p_st", "%p_named", "%p_same", "%p_seen", "%p_run"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_tid", "%r_cta", "%r_row", "%r_tile", "%r_blk", "%r_ql", "%r_half", "%r_q", "%r_key0", "%r_w0", "%r_sm", "%r_k",
                "%r_kg", "%r_e", "%r_ka", "%r_kid", "%r_klo", "%r_khi", "%r_qid", "%r_qlo", "%r_qhi", "%r_t", "%r_b0", "%r_b1",
                "%r_b2", "%r_b3", "%r_rs", "%r_re", "%r_w", "%r_acc", "%r_bit", "%r_kl", "%r_c",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_chosen", "%rd_entry", "%rd_out", "%rd_own", "%rd_qid", "%rd_kid", "%rd_rq", "%rd_t", "%rd_sel", "%rd_smem", "%rd_krow", "%rd_ptr"],
        ),
    ];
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
}
