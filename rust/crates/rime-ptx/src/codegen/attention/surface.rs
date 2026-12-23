//! What a prefill attention call states beyond its tiles: how its operands lie, which keys each query sees, the state its
//! softmax starts from, a gate on its output and which gradients its backward makes; and the PTX that every family's
//! forward and backward share to read them.
//!
//! Visibility is Dew's `KeySpans` as given: per batch row and query, `runs` intervals `[start, end)` of keys, document ids
//! a key has to share, and packed bits a key has to have set, on top of the static mask. A forward walks the key tiles from
//! the least start of its rows to their greatest end; a backward walks the query tiles whose rows' intervals meet its keys.

use crate::codegen::ir::{PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::emit_scalar_load_to_f32;
use crate::codegen::tma::TileRows;

use super::{AttentionCodegenSpec, AttentionDirection};

/// How a call lays out its queries, keys, values and outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttentionLayout {
    /// `[BH, S, D]`: the rows of each head together.
    #[default]
    Bhsd,
    /// `[B, S, H, D]`: the heads of each token together, as a model's projections lay them.
    Bshd,
}

/// Which keys each query sees, read from operands (Dew's `KeySpans`): per batch row and query, `runs` intervals
/// `[start, end)` (`i32 [B, Sq]`, or `[B, Sq, runs]`); with `ids`, document ids of the queries (`i32 [B, Sq]`) and keys
/// (`i32 [B, Skv]`) that a key has to share; with `bits`, packed words (`i32 [B, ceil(Skv / 32), Sq]`) in which bit
/// `k % 32` of word `k / 32` has to be set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeySpans {
    pub runs: u32,
    pub ids: bool,
    pub bits: bool,
}

/// The online softmax's state before the first key, in logits as the softmax takes them (after the scale and cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InitialState {
    /// A logit that a query sees beside its keys, of no value: one a query head (`f32 [Hq]`) or, `per_query`, one a
    /// query and head (`f32 [B, Sq, Hq]`).
    Sinks { per_query: bool },
    /// A state carried from before: its peak and total (`f32 [B, Hq, Sq]`, the statistics' layout) and, with `values`,
    /// its sum of weighted values (`f32`, the output's layout).
    Carried { values: bool },
}

/// The function an output gate applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateActivation {
    Sigmoid,
    Silu,
    /// `log(1 + e^x)`.
    Softplus,
    /// `log2(1 + 2^x)`: torch's softplus at `beta = log 2`, over `log 2`.
    Softplus2,
}

/// A forward's output times `activation(gate)`, entry by entry: `gate` lies as the output does, `Dv` wide or, without
/// `per_channel`, one wide, in `dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutputGate {
    pub activation: GateActivation,
    pub per_channel: bool,
    pub dtype: ReductionIoDType,
}

/// Everything a prefill call states beyond its tiles. The default is the rank-3 call of one batch row a head that sees
/// its static mask, starts empty, writes its output as it is, and goes back to every operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionSurface {
    pub layout: AttentionLayout,
    /// Query heads of a batch row: `B = BH / heads` indexes the operands that each batch row has.
    pub heads: u32,
    pub spans: Option<KeySpans>,
    pub initial: Option<InitialState>,
    /// Forward only.
    pub gate: Option<OutputGate>,
    /// The values are the leading `value_dim` columns of the keys, which the call passes alone.
    pub values_in_key: bool,
    /// IEEE division for the output's normalization and the gate, and the cap's exact form.
    pub accurate: bool,
    /// Backward only: the gradient of the queries alone.
    pub dq_only: bool,
}

impl Default for AttentionSurface {
    fn default() -> Self {
        Self {
            layout: AttentionLayout::Bhsd,
            heads: 1,
            spans: None,
            initial: None,
            gate: None,
            values_in_key: false,
            accurate: false,
            dq_only: false,
        }
    }
}

/// `log2(e)` as an `f32` immediate.
const LOG2E: &str = "0f3FB8AA3B";
/// `ln(2)` as an `f32` immediate.
const LN2: &str = "0f3F317218";

/// Which operands' rows an address names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    Query,
    Key,
}

impl AttentionCodegenSpec {
    fn kv_heads(&self) -> u32 {
        (self.surface.heads / self.gqa_ratio.max(1)).max(1)
    }

    /// Whether some operand gives each batch row its own: its index is then needed.
    pub(super) fn reads_rows(&self) -> bool {
        let s = &self.surface;
        s.layout == AttentionLayout::Bshd || s.spans.is_some() || s.initial.is_some()
    }

    /// Whether a tile that each row sees whole can skip the mask: ids and bits cut any tile.
    pub(super) fn tiles_may_be_whole(&self) -> bool {
        self.surface.spans.is_none_or(|spans| !spans.ids && !spans.bits)
    }

    /// The columns of a tile of keys that one 32-bit word of bits covers, then one past, as the bit masks hold them.
    fn bit_words(&self) -> u32 {
        self.block_kv.div_ceil(32)
    }
}

/// The device pointers the surface adds, after the outputs and before the scalars.
pub(super) fn surface_params(spec: &AttentionCodegenSpec) -> Vec<PtxParam> {
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = Vec::new();
    if let Some(spans) = spec.surface.spans {
        params.extend([pointer("ptr_span_start"), pointer("ptr_span_end")]);
        if spans.ids {
            params.extend([pointer("ptr_query_ids"), pointer("ptr_key_ids")]);
        }
        if spans.bits {
            params.push(pointer("ptr_key_bits"));
        }
    }
    let forward = spec.direction == AttentionDirection::Forward;
    match spec.surface.initial {
        Some(InitialState::Sinks { .. }) if forward => params.push(pointer("ptr_sinks")),
        Some(InitialState::Carried { values }) if forward => {
            params.extend([pointer("ptr_initial_m"), pointer("ptr_initial_l")]);
            if values {
                params.push(pointer("ptr_initial_acc"));
            }
        }
        _ => {}
    }
    if spec.surface.gate.is_some() && forward {
        params.push(pointer("ptr_gate"));
    }
    params
}

/// The registers the surface's PTX uses, for row slots `slots` (`"0"`, or `"0"` and `"1"` for two-row fragments).
pub(super) fn surface_registers(spec: &AttentionCodegenSpec, slots: &[&str]) -> Vec<PtxRegDecl> {
    let mut u32s: Vec<String> = ["%r_batch", "%r_q_head", "%r_kv_head"].map(String::from).to_vec();
    // The spans' registers hold signed bounds: `.b32` goes with signed and unsigned instructions alike.
    let mut b32s: Vec<String> = Vec::new();
    let mut u64s: Vec<String> = vec!["%rd_sf".into(), "%rd_sf_ptr".into()];
    let mut preds: Vec<String> = Vec::new();
    let mut f32s: Vec<String> = Vec::new();
    if let Some(spans) = spec.surface.spans {
        b32s.extend(
            [
                "%r_sf_q", "%r_sf_lo", "%r_sf_hi", "%r_sf_a", "%r_sf_b", "%r_sf_w", "%r_sf_l", "%r_sf_t", "%r_sf_kid",
                "%r_sf_kv0",
            ]
            .map(String::from),
        );
        b32s.extend((0..4).flat_map(|j| [format!("%r_sf_a{j}"), format!("%r_sf_b{j}")]));
        u64s.extend(["%rd_sf_start", "%rd_sf_end"].map(String::from));
        preds.extend((0..4).map(|j| format!("%p_sf{j}")));
        preds.extend(["%p_sf", "%p_sf_run", "%p_sf_cut"].map(String::from));
        for slot in slots {
            b32s.extend((0..spans.runs).flat_map(|r| [format!("%r_sf_lo{slot}_{r}"), format!("%r_sf_hi{slot}_{r}")]));
            if spans.ids {
                b32s.push(format!("%r_sf_id{slot}"));
            }
            if spans.bits {
                b32s.extend((0..spec.bit_words()).map(|j| format!("%r_sf_m{slot}_{j}")));
                u64s.push(format!("%rd_sf_bits{slot}"));
            }
        }
        if spans.ids {
            u64s.extend(["%rd_sf_qids", "%rd_sf_kids"].map(String::from));
            b32s.push("%r_sf_kv_last".into());
        }
        if spans.bits {
            u64s.push("%rd_sf_bits".into());
            b32s.extend(["%r_sf_words", "%r_sf_shift", "%r_sf_word0"].map(String::from));
            b32s.extend((0..=spec.bit_words()).map(|j| format!("%r_sf_v{j}")));
        }
    }
    if spec.surface.gate.is_some() {
        f32s.extend(["%f_sf_g", "%f_sf_e"].map(String::from));
        u64s.push("%rd_sf_gate".into());
        u32s.push("%r_cvt".into());
    }
    if spec.surface.initial.is_some() {
        f32s.push("%f_sf_init".into());
    }
    if spec.surface.spans.is_some() || spec.surface.initial.is_some() {
        preds.push("%p_sf_in".into());
    }
    if spec.surface.accurate && spec.softcap {
        // The cap's exact form (`emit_softcap_from_z_f32`), whose scratch a backward has already.
        preds.push("%p_tmp".into());
        if spec.direction == AttentionDirection::Forward {
            f32s.extend(["%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t"].map(String::from));
        }
    }
    let named = |ty: PtxType, names: &[String]| {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        PtxRegDecl::named(ty, &names)
    };
    let mut decls = vec![named(PtxType::U32, &u32s), named(PtxType::U64, &u64s)];
    if !b32s.is_empty() {
        decls.push(named(PtxType::B32, &b32s));
    }
    if !preds.is_empty() {
        decls.push(named(PtxType::Pred, &preds));
    }
    if !f32s.is_empty() {
        decls.push(named(PtxType::F32, &f32s));
    }
    if spec.surface.gate.is_some() {
        decls.push(PtxRegDecl::named(PtxType::U16, &["%uh0"]));
        decls.push(PtxRegDecl::named(PtxType::B16, &["%h0"]));
    }
    decls
}

/// Emits `%r_bid_bh`, `%r_bid_kv`, `%r_batch`, `%r_q_head` and `%r_kv_head` of a forward CTA, whose grid is
/// `(query tiles, BH)` for `[BH, S, D]` and `(query tiles, B, Hq)` for `[B, S, H, D]`.
pub(super) fn emit_forward_heads(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    let heads = spec.surface.heads.max(1);
    match spec.surface.layout {
        AttentionLayout::Bhsd => {
            body.push("mov.u32 %r_bid_bh, %ctaid.y;".into());
            if spec.reads_rows() {
                emit_divide(body, "%r_batch", "%r_bid_bh", heads);
                body.push(format!("mul.lo.u32 %r_q_head, %r_batch, {heads};"));
                body.push("sub.u32 %r_q_head, %r_bid_bh, %r_q_head;".into());
            }
        }
        AttentionLayout::Bshd => body.extend([
            "mov.u32 %r_batch, %ctaid.y;".into(),
            "mov.u32 %r_q_head, %ctaid.z;".into(),
            format!("mad.lo.u32 %r_bid_bh, %r_batch, {heads}, %r_q_head;"),
        ]),
    }
    emit_divide(body, "%r_bid_kv", "%r_bid_bh", spec.gqa_ratio.max(1));
    if spec.surface.layout == AttentionLayout::Bshd {
        emit_divide(body, "%r_kv_head", "%r_q_head", spec.gqa_ratio.max(1));
    }
}

/// Emits `%r_bid_kv`, `%r_batch` and `%r_kv_head` of a backward CTA, whose grid is `(key tiles, BH_kv)` for `[BH, S, D]`
/// and `(key tiles, B, Hkv)` for `[B, S, H, D]`.
pub(super) fn emit_backward_heads(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    let kv_heads = spec.kv_heads();
    match spec.surface.layout {
        AttentionLayout::Bhsd => {
            body.push("mov.u32 %r_bid_kv, %ctaid.y;".into());
            if spec.reads_rows() {
                emit_divide(body, "%r_batch", "%r_bid_kv", kv_heads);
                body.push(format!("mul.lo.u32 %r_kv_head, %r_batch, {kv_heads};"));
                body.push("sub.u32 %r_kv_head, %r_bid_kv, %r_kv_head;".into());
            }
        }
        AttentionLayout::Bshd => body.extend([
            "mov.u32 %r_batch, %ctaid.y;".into(),
            "mov.u32 %r_kv_head, %ctaid.z;".into(),
            format!("mad.lo.u32 %r_bid_kv, %r_batch, {kv_heads}, %r_kv_head;"),
        ]),
    }
}

/// `dst = src / by` for a constant `by`.
fn emit_divide(body: &mut Vec<String>, dst: &str, src: &str, by: u32) {
    if by == 1 {
        body.push(format!("mov.u32 {dst}, {src};"));
    } else if by.is_power_of_two() {
        body.push(format!("shr.u32 {dst}, {src}, {};", by.trailing_zeros()));
    } else {
        body.push(format!("div.u32 {dst}, {src}, {by};"));
    }
}

/// Where the rows of a tile from token `row` on lie in a tensor map: head `bh` (flattened) of `[BH, S, D]`, or head
/// `head` of batch row `%r_batch` of `[B, S, H, D]`.
pub(super) fn tile_rows<'a>(spec: &AttentionCodegenSpec, row: &'a str, bh: &'a str, head: &'a str) -> TileRows<'a> {
    match spec.surface.layout {
        AttentionLayout::Bhsd => TileRows::Heads { row, bh },
        AttentionLayout::Bshd => TileRows::Tokens { head, row, batch: "%r_batch" },
    }
}

/// Emits `dst = base + (row of token `token`) * row_bytes`: of head `bh` (flattened) of `[BH, S, W]`, or of head `head`
/// of batch row `%r_batch` of `[B, S, H, W]`, `H` the heads of `side`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_row_address(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    dst: &str,
    base: &str,
    (token, seq): (&str, &str),
    (bh, head): (&str, &str),
    row_bytes: u32,
) {
    match spec.surface.layout {
        AttentionLayout::Bhsd => body.push(format!("mul.wide.u32 {dst}, {bh}, {seq};")),
        AttentionLayout::Bshd => body.push(format!("mul.wide.u32 {dst}, %r_batch, {seq};")),
    }
    body.extend([format!("cvt.u64.u32 %rd_sf, {token};"), format!("add.u64 {dst}, {dst}, %rd_sf;")]);
    if spec.surface.layout == AttentionLayout::Bshd {
        let heads = match side {
            Side::Query => spec.surface.heads.max(1),
            Side::Key => spec.kv_heads(),
        };
        body.extend([
            format!("mul.lo.u64 {dst}, {dst}, {heads};"),
            format!("cvt.u64.u32 %rd_sf, {head};"),
            format!("add.u64 {dst}, {dst}, %rd_sf;"),
        ]);
    }
    body.extend([format!("mul.lo.u64 {dst}, {dst}, {row_bytes};"), format!("add.u64 {dst}, {dst}, {base};")]);
}

/// Emits the pointers that the spans read, at batch row `%r_batch`: `%rd_sf_start` and `%rd_sf_end` at its first query,
/// `%rd_sf_qids` and `%rd_sf_kids` at its first query and key, `%rd_sf_bits` at its first word; `%r_sf_words` words a
/// row, and `%r_sf_kv_last`, the last key.
pub(super) fn emit_span_setup(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    let at_row = |body: &mut Vec<String>, dst: &str, param: &str, seq: &str, elems: u32| {
        body.extend([
            format!("ld.param.u64 {dst}, [{param}];"),
            format!("cvta.to.global.u64 {dst}, {dst};"),
            format!("mul.wide.u32 %rd_sf, %r_batch, {seq};"),
            format!("mul.lo.u64 %rd_sf, %rd_sf, {};", 4 * elems),
            format!("add.u64 {dst}, {dst}, %rd_sf;"),
        ]);
    };
    at_row(body, "%rd_sf_start", "ptr_span_start", "%r_seq_q", spans.runs);
    at_row(body, "%rd_sf_end", "ptr_span_end", "%r_seq_q", spans.runs);
    if spans.ids {
        at_row(body, "%rd_sf_qids", "ptr_query_ids", "%r_seq_q", 1);
        at_row(body, "%rd_sf_kids", "ptr_key_ids", "%r_seq_kv", 1);
        body.push("sub.u32 %r_sf_kv_last, %r_seq_kv, 1;".into());
    }
    if spans.bits {
        body.extend([
            "add.u32 %r_sf_words, %r_seq_kv, 31;".into(),
            "shr.u32 %r_sf_words, %r_sf_words, 5;".into(),
            "mul.lo.u32 %r_sf_w, %r_sf_words, %r_seq_q;".into(),
        ]);
        at_row(body, "%rd_sf_bits", "ptr_key_bits", "%r_sf_w", 1);
    }
}

/// Emits the spans of row `q_tok` into slot `slot`: its runs `%r_sf_lo{slot}_{r}..%r_sf_hi{slot}_{r}`, its id and its
/// bits' address. A row past the queries sees no key.
pub(super) fn emit_span_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, q_tok: &str, tag: &str) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    for r in 0..spans.runs {
        body.extend([format!("mov.u32 %r_sf_lo{slot}_{r}, 0;"), format!("mov.u32 %r_sf_hi{slot}_{r}, 0;")]);
    }
    // A row past the queries reads the first row's bits, which its empty runs leave unread.
    if spans.ids {
        body.push(format!("mov.u32 %r_sf_id{slot}, 0;"));
    }
    if spans.bits {
        body.push(format!("mov.u64 %rd_sf_bits{slot}, %rd_sf_bits;"));
    }
    body.extend([
        format!("setp.lt.u32 %p_sf, {q_tok}, %r_seq_q;"),
        format!("@!%p_sf bra L_SF_ROW_{tag};"),
        format!("mul.wide.u32 %rd_sf, {q_tok}, {};", 4 * spans.runs),
    ]);
    for (bank, base) in [("lo", "%rd_sf_start"), ("hi", "%rd_sf_end")] {
        body.push(format!("add.u64 %rd_sf_ptr, {base}, %rd_sf;"));
        for r in 0..spans.runs {
            // Bounds below the first key are the first key's, so that keys compare with them unsigned.
            body.extend([
                format!("ld.global.nc.u32 %r_sf_{bank}{slot}_{r}, [%rd_sf_ptr + {}];", 4 * r),
                format!("max.s32 %r_sf_{bank}{slot}_{r}, %r_sf_{bank}{slot}_{r}, 0;"),
            ]);
        }
    }
    body.push(format!("mul.wide.u32 %rd_sf, {q_tok}, 4;"));
    if spans.ids {
        body.extend([
            "add.u64 %rd_sf_ptr, %rd_sf_qids, %rd_sf;".into(),
            format!("ld.global.nc.u32 %r_sf_id{slot}, [%rd_sf_ptr];"),
        ]);
    }
    if spans.bits {
        body.push(format!("add.u64 %rd_sf_bits{slot}, %rd_sf_bits, %rd_sf;"));
    }
    body.push(format!("L_SF_ROW_{tag}:"));
}

/// Emits the bits of slot `slot`'s row over the tile of keys from `kv0` on, as `bit_words` masks
/// `%r_sf_m{slot}_{j}` of 32 keys from `kv0 + 32 j` on, shifted right by `col` where a thread's columns start there. A
/// word past the row's holds no key.
pub(super) fn emit_span_bits(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv0: &str, col: Option<&str>) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    if !spans.bits {
        return;
    }
    let words = spec.bit_words();
    body.extend([
        format!("shr.u32 %r_sf_word0, {kv0}, 5;"),
        format!("and.b32 %r_sf_shift, {kv0}, 31;"),
        "mul.wide.u32 %rd_sf, %r_sf_word0, %r_seq_q;".into(),
        "shl.b64 %rd_sf, %rd_sf, 2;".into(),
        format!("add.u64 %rd_sf_ptr, %rd_sf_bits{slot}, %rd_sf;"),
        "mul.wide.u32 %rd_sf, %r_seq_q, 4;".into(),
    ]);
    for j in 0..=words {
        body.extend([
            format!("mov.u32 %r_sf_v{j}, 0;"),
            format!("add.u32 %r_sf_t, %r_sf_word0, {j};"),
            "setp.lt.u32 %p_sf, %r_sf_t, %r_sf_words;".into(),
            format!("@%p_sf ld.global.nc.u32 %r_sf_v{j}, [%rd_sf_ptr];"),
            "add.u64 %rd_sf_ptr, %rd_sf_ptr, %rd_sf;".into(),
        ]);
    }
    for j in 0..words {
        body.push(format!("shf.r.clamp.b32 %r_sf_m{slot}_{j}, %r_sf_v{j}, %r_sf_v{}, %r_sf_shift;", j + 1));
        if let Some(col) = col {
            body.push(format!("shr.b32 %r_sf_m{slot}_{j}, %r_sf_m{slot}_{j}, {col};"));
        }
    }
}

/// Emits `dst`, the id of key `kv_tok` (the last key's past the keys, which no query sees anyway).
pub(super) fn emit_key_id(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv_tok: &str) {
    if !spec.surface.spans.is_some_and(|spans| spans.ids) {
        return;
    }
    body.extend([
        format!("min.u32 %r_sf_kid, {kv_tok}, %r_sf_kv_last;"),
        "mul.wide.u32 %rd_sf, %r_sf_kid, 4;".into(),
        "add.u64 %rd_sf_ptr, %rd_sf_kids, %rd_sf;".into(),
        "ld.global.nc.u32 %r_sf_kid, [%rd_sf_ptr];".into(),
    ]);
}

/// Ands into `%p_mask` whether slot `slot`'s row sees key `kv_tok` by its spans: in one of its runs, of its document (the
/// key's id in `%r_sf_kid`, from `emit_key_id`) and with its bit set, bit `bit` of mask `chunk` (`emit_span_bits`).
pub(super) fn emit_span_pred(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slot: &str,
    kv_tok: &str,
    (chunk, bit): (u32, u32),
) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    for r in 0..spans.runs {
        body.extend([
            format!("setp.le.u32 %p_sf, %r_sf_lo{slot}_{r}, {kv_tok};"),
            format!("setp.lt.u32 %p_sf_in, {kv_tok}, %r_sf_hi{slot}_{r};"),
            "and.pred %p_sf, %p_sf, %p_sf_in;".into(),
        ]);
        body.push(if r == 0 { "mov.pred %p_sf_run, %p_sf;".into() } else { "or.pred %p_sf_run, %p_sf_run, %p_sf;".into() });
    }
    body.push("and.pred %p_mask, %p_mask, %p_sf_run;".into());
    if spans.ids {
        body.extend([
            format!("setp.eq.u32 %p_sf, %r_sf_id{slot}, %r_sf_kid;"),
            "and.pred %p_mask, %p_mask, %p_sf;".into(),
        ]);
    }
    if spans.bits {
        body.extend([
            format!("and.b32 %r_sf_t, %r_sf_m{slot}_{chunk}, {};", 1u32 << bit),
            "setp.ne.u32 %p_sf, %r_sf_t, 0;".into(),
            "and.pred %p_mask, %p_mask, %p_sf;".into(),
        ]);
    }
}

/// Ors into `%p_mask` whether slot `slot`'s row misses some key of the tile `[kv0, kv0 + block_kv)` by its runs: none of
/// them holds the whole tile. Ids and bits cut every tile (`tiles_may_be_whole`).
pub(super) fn emit_span_cut(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv0: &str) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    body.push(format!("add.u32 %r_sf_t, {kv0}, {};", spec.block_kv));
    for r in 0..spans.runs {
        body.extend([
            format!("setp.le.u32 %p_sf, %r_sf_lo{slot}_{r}, {kv0};"),
            format!("setp.ge.u32 %p_sf_in, %r_sf_hi{slot}_{r}, %r_sf_t;"),
            "and.pred %p_sf, %p_sf, %p_sf_in;".into(),
        ]);
        body.push(if r == 0 { "mov.pred %p_sf_run, %p_sf;".into() } else { "or.pred %p_sf_run, %p_sf_run, %p_sf;".into() });
    }
    body.push("not.pred %p_sf_cut, %p_sf_run;".into());
    body.push("or.pred %p_mask, %p_mask, %p_sf_cut;".into());
}

/// Reduces `%r_sf_lo` (least) and `%r_sf_hi` (greatest) over the CTA's `threads` through `slots_off` and a barrier.
fn emit_cta_range(body: &mut Vec<String>, threads: u32, slots_off: u32) {
    body.extend([
        "redux.sync.min.s32 %r_sf_lo, %r_sf_lo, 0xffffffff;".into(),
        "redux.sync.max.s32 %r_sf_hi, %r_sf_hi, 0xffffffff;".into(),
        "shr.u32 %r_sf_w, %r_tid, 5;".into(),
        "and.b32 %r_sf_l, %r_tid, 31;".into(),
        "setp.eq.u32 %p_sf, %r_sf_l, 0;".into(),
        "mad.lo.u32 %r_sf_w, %r_sf_w, 8, %r_smem32;".into(),
        format!("@%p_sf st.shared.v2.u32 [%r_sf_w + {slots_off}], {{%r_sf_lo, %r_sf_hi}};"),
        "bar.sync 0;".into(),
    ]);
    for warp in 0..threads / 32 {
        body.extend([
            format!("ld.shared.v2.u32 {{%r_sf_a, %r_sf_b}}, [%r_smem32 + {}];", slots_off + 8 * warp),
            "min.s32 %r_sf_lo, %r_sf_lo, %r_sf_a;".into(),
            "max.s32 %r_sf_hi, %r_sf_hi, %r_sf_b;".into(),
        ]);
    }
}

/// `dst = src` rounded down to a multiple of `by`.
fn emit_round_down(body: &mut Vec<String>, dst: &str, src: &str, by: u32) {
    if by.is_power_of_two() {
        body.push(format!("and.b32 {dst}, {src}, {};", !(by - 1)));
    } else {
        body.push(format!("div.u32 {dst}, {src}, {by};"));
        body.push(format!("mul.lo.u32 {dst}, {dst}, {by};"));
    }
}

/// Narrows a forward's keys `[%r_kv, %r_kv_end)` to the tiles that its block of queries (from `%r_q_row_base`) sees by
/// their spans: from the tile of the least start of a row's run to the greatest end. Every thread of the CTA runs it.
pub(super) fn emit_key_range(body: &mut Vec<String>, spec: &AttentionCodegenSpec, threads: u32, slots_off: u32) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    body.extend(["mov.u32 %r_sf_lo, 2147483647;".into(), "mov.u32 %r_sf_hi, 2147483648;".into()]);
    for pass in 0..spec.block_q.div_ceil(threads) {
        let label = format!("L_SF_KEYS_{pass}");
        body.push(format!("add.u32 %r_sf_q, %r_tid, {};", pass * threads));
        if (pass + 1) * threads > spec.block_q {
            body.extend([format!("setp.ge.u32 %p_sf, %r_sf_q, {};", spec.block_q), format!("@%p_sf bra {label};")]);
        }
        body.extend([
            "add.u32 %r_sf_q, %r_sf_q, %r_q_row_base;".into(),
            "setp.ge.u32 %p_sf, %r_sf_q, %r_seq_q;".into(),
            format!("@%p_sf bra {label};"),
            format!("mul.wide.u32 %rd_sf, %r_sf_q, {};", 4 * spans.runs),
        ]);
        for r in 0..spans.runs {
            body.extend([
                "add.u64 %rd_sf_ptr, %rd_sf_start, %rd_sf;".into(),
                format!("ld.global.nc.u32 %r_sf_a, [%rd_sf_ptr + {}];", 4 * r),
                "add.u64 %rd_sf_ptr, %rd_sf_end, %rd_sf;".into(),
                format!("ld.global.nc.u32 %r_sf_b, [%rd_sf_ptr + {}];", 4 * r),
                "setp.lt.s32 %p_sf, %r_sf_a, %r_sf_b;".into(),
                "@%p_sf min.s32 %r_sf_lo, %r_sf_lo, %r_sf_a;".into(),
                "@%p_sf max.s32 %r_sf_hi, %r_sf_hi, %r_sf_b;".into(),
            ]);
        }
        body.push(format!("{label}:"));
    }
    emit_cta_range(body, threads, slots_off);
    // Within the keys; a block that sees none walks none.
    body.extend([
        "max.s32 %r_sf_lo, %r_sf_lo, 0;".into(),
        "mov.b32 %r_sf_t, %r_seq_kv;".into(),
        "min.s32 %r_sf_hi, %r_sf_hi, %r_sf_t;".into(),
        "setp.le.s32 %p_sf, %r_sf_hi, %r_sf_lo;".into(),
        "@%p_sf mov.u32 %r_sf_lo, 0;".into(),
        "@%p_sf mov.u32 %r_sf_hi, 0;".into(),
    ]);
    emit_round_down(body, "%r_sf_lo", "%r_sf_lo", spec.block_kv);
    body.extend([
        "max.u32 %r_kv, %r_kv, %r_sf_lo;".into(),
        "min.u32 %r_kv_end, %r_kv_end, %r_sf_hi;".into(),
        "max.u32 %r_kv_end, %r_kv_end, %r_kv;".into(),
    ]);
}

/// Narrows a backward's queries `[%r_q, %r_q_end)` to the tiles of the rows whose runs meet its keys
/// `[%r_kv_base, %r_kv_base + block_kv)`: from the tile of the first such row to the last. Every thread of the CTA runs it.
pub(super) fn emit_query_range(body: &mut Vec<String>, spec: &AttentionCodegenSpec, threads: u32, slots_off: u32) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    // Rows four at a time, their loads in flight together.
    let unroll = 4;
    body.extend([
        "mov.u32 %r_sf_lo, 2147483647;".into(),
        "mov.u32 %r_sf_hi, 4294967295;".into(),
        "mov.b32 %r_sf_kv0, %r_kv_base;".into(),
        format!("add.u32 %r_sf_t, %r_kv_base, {};", spec.block_kv),
        "mov.u32 %r_sf_q, %r_tid;".into(),
        "L_SF_QUERIES:".into(),
        "setp.ge.u32 %p_sf, %r_sf_q, %r_seq_q;".into(),
        "@%p_sf bra L_SF_QUERIES_DONE;".into(),
    ]);
    for j in 0..unroll {
        body.extend([
            format!("add.u32 %r_sf_l, %r_sf_q, {};", j * threads),
            format!("setp.lt.u32 %p_sf{j}, %r_sf_l, %r_seq_q;"),
            format!("mul.wide.u32 %rd_sf, %r_sf_l, {};", 4 * spans.runs),
        ]);
        for r in 0..spans.runs {
            // Each run of each row in turn: the last run's loads stand for the row's while the others' compare.
            body.extend([
                format!("mov.u32 %r_sf_a{j}, 0;"),
                format!("mov.u32 %r_sf_b{j}, 0;"),
                "add.u64 %rd_sf_ptr, %rd_sf_start, %rd_sf;".into(),
                format!("@%p_sf{j} ld.global.nc.u32 %r_sf_a{j}, [%rd_sf_ptr + {}];", 4 * r),
                "add.u64 %rd_sf_ptr, %rd_sf_end, %rd_sf;".into(),
                format!("@%p_sf{j} ld.global.nc.u32 %r_sf_b{j}, [%rd_sf_ptr + {}];", 4 * r),
            ]);
            if r + 1 < spans.runs {
                emit_meets(body, j, threads);
            }
        }
    }
    for j in 0..unroll {
        emit_meets(body, j, threads);
    }
    body.extend([
        format!("add.u32 %r_sf_q, %r_sf_q, {};", unroll * threads),
        "bra L_SF_QUERIES;".into(),
        "L_SF_QUERIES_DONE:".into(),
    ]);
    // The least row in `%r_sf_lo`, the greatest in `%r_sf_hi` (-1 for none), each as unsigned.
    body.extend([
        "redux.sync.min.u32 %r_sf_lo, %r_sf_lo, 0xffffffff;".into(),
        "add.u32 %r_sf_hi, %r_sf_hi, 1;".into(),
        "redux.sync.max.u32 %r_sf_hi, %r_sf_hi, 0xffffffff;".into(),
        "shr.u32 %r_sf_w, %r_tid, 5;".into(),
        "and.b32 %r_sf_l, %r_tid, 31;".into(),
        "setp.eq.u32 %p_sf, %r_sf_l, 0;".into(),
        "mad.lo.u32 %r_sf_w, %r_sf_w, 8, %r_smem32;".into(),
        format!("@%p_sf st.shared.v2.u32 [%r_sf_w + {slots_off}], {{%r_sf_lo, %r_sf_hi}};"),
        "bar.sync 0;".into(),
    ]);
    for warp in 0..threads / 32 {
        body.extend([
            format!("ld.shared.v2.u32 {{%r_sf_a, %r_sf_b}}, [%r_smem32 + {}];", slots_off + 8 * warp),
            "min.u32 %r_sf_lo, %r_sf_lo, %r_sf_a;".into(),
            "max.u32 %r_sf_hi, %r_sf_hi, %r_sf_b;".into(),
        ]);
    }
    // `%r_sf_hi` is one past the last row; none leaves the tiles empty.
    body.extend([
        "setp.le.u32 %p_sf, %r_sf_hi, %r_sf_lo;".into(),
        "@%p_sf mov.u32 %r_sf_lo, 0;".into(),
        "@%p_sf mov.u32 %r_sf_hi, 0;".into(),
    ]);
    emit_round_down(body, "%r_sf_lo", "%r_sf_lo", spec.block_q);
    body.extend([
        "max.u32 %r_q, %r_q, %r_sf_lo;".into(),
        "min.u32 %r_q_end, %r_q_end, %r_sf_hi;".into(),
        "max.u32 %r_q_end, %r_q_end, %r_q;".into(),
    ]);
}

/// Takes row `%r_sf_q + j * threads` (its run in `%r_sf_a{j}..%r_sf_b{j}`, none past the queries) into the least
/// (`%r_sf_lo`) and greatest (`%r_sf_hi`, signed) rows whose runs meet the keys `[%r_sf_kv0, %r_sf_t)`.
fn emit_meets(body: &mut Vec<String>, j: u32, threads: u32) {
    body.extend([
        format!("setp.lt.s32 %p_sf, %r_sf_a{j}, %r_sf_b{j};"),
        format!("setp.lt.s32 %p_sf_in, %r_sf_a{j}, %r_sf_t;"),
        "and.pred %p_sf, %p_sf, %p_sf_in;".into(),
        format!("setp.gt.s32 %p_sf_in, %r_sf_b{j}, %r_sf_kv0;"),
        "and.pred %p_sf, %p_sf, %p_sf_in;".into(),
        format!("add.u32 %r_sf_l, %r_sf_q, {};", j * threads),
        "@%p_sf min.u32 %r_sf_lo, %r_sf_lo, %r_sf_l;".into(),
        "@%p_sf max.s32 %r_sf_hi, %r_sf_hi, %r_sf_l;".into(),
    ]);
}

/// Emits the state row `q_tok` of query head `%r_q_head` (flattened `bh`) starts from: its peak in `m` (as the kernel weighs,
/// by powers of 2) and total in `l`; `-inf` and `0`, no state, without one.
pub(super) fn emit_initial_row(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (q_tok, bh): (&str, &str),
    (m, l): (&str, &str),
    tag: &str,
) {
    body.extend([format!("mov.f32 {m}, 0fFF800000;"), format!("mov.f32 {l}, 0f00000000;")]);
    let Some(initial) = spec.surface.initial else {
        return;
    };
    let heads = spec.surface.heads.max(1);
    let load_into = |body: &mut Vec<String>, reg: &str, param: &str| {
        body.extend([
            format!("ld.param.u64 %rd_sf_ptr, [{param}];"),
            "cvta.to.global.u64 %rd_sf_ptr, %rd_sf_ptr;".into(),
            "add.u64 %rd_sf_ptr, %rd_sf_ptr, %rd_sf;".into(),
            format!("ld.global.nc.f32 {reg}, [%rd_sf_ptr];"),
        ]);
    };
    body.extend([format!("setp.lt.u32 %p_sf_in, {q_tok}, %r_seq_q;"), format!("@!%p_sf_in bra L_SF_INIT_{tag};")]);
    match initial {
        InitialState::Sinks { per_query: false } => body.push("mul.wide.u32 %rd_sf, %r_q_head, 4;".into()),
        InitialState::Sinks { per_query: true } => body.extend([
            "mul.wide.u32 %rd_sf, %r_batch, %r_seq_q;".into(),
            format!("cvt.u64.u32 %rd_sf_ptr, {q_tok};"),
            "add.u64 %rd_sf, %rd_sf, %rd_sf_ptr;".into(),
            format!("mul.lo.u64 %rd_sf, %rd_sf, {heads};"),
            "cvt.u64.u32 %rd_sf_ptr, %r_q_head;".into(),
            "add.u64 %rd_sf, %rd_sf, %rd_sf_ptr;".into(),
            "shl.b64 %rd_sf, %rd_sf, 2;".into(),
        ]),
        InitialState::Carried { .. } => body.extend([
            format!("mul.wide.u32 %rd_sf, {bh}, %r_seq_q;"),
            format!("cvt.u64.u32 %rd_sf_ptr, {q_tok};"),
            "add.u64 %rd_sf, %rd_sf, %rd_sf_ptr;".into(),
            "shl.b64 %rd_sf, %rd_sf, 2;".into(),
        ]),
    }
    match initial {
        InitialState::Sinks { .. } => {
            load_into(body, "%f_sf_init", "ptr_sinks");
            body.push(format!("mov.f32 {l}, 0f3F800000;"));
        }
        InitialState::Carried { .. } => {
            load_into(body, "%f_sf_init", "ptr_initial_m");
            load_into(body, l, "ptr_initial_l");
        }
    }
    body.extend([format!("mul.f32 {m}, %f_sf_init, {LOG2E};"), format!("L_SF_INIT_{tag}:")]);
}

/// Whether the forward's output starts from a carried sum of values.
pub(super) fn starts_with_values(spec: &AttentionCodegenSpec) -> bool {
    matches!(spec.surface.initial, Some(InitialState::Carried { values: true }))
}

/// Emits `dst = 1 / src`: IEEE where the call is accurate.
pub(super) fn emit_reciprocal(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, src: &str) {
    body.push(if spec.surface.accurate {
        format!("div.rn.f32 {dst}, 0f3F800000, {src};")
    } else {
        format!("rcp.approx.f32 {dst}, {src};")
    });
}

/// Emits `%rd_sf_gate`, the gate's row of query `token` of head `bh` (flattened; `%r_q_head` of `%r_batch` for
/// `[B, S, H, D]`).
pub(super) fn emit_gate_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, token: &str, bh: &str) {
    let Some(gate) = spec.surface.gate else {
        return;
    };
    let width = if gate.per_channel { spec.value_dim } else { 1 };
    body.extend(["ld.param.u64 %rd_sf_ptr, [ptr_gate];".into(), "cvta.to.global.u64 %rd_sf_ptr, %rd_sf_ptr;".into()]);
    emit_row_address(
        body,
        spec,
        Side::Query,
        "%rd_sf_gate",
        "%rd_sf_ptr",
        (token, "%r_seq_q"),
        (bh, "%r_q_head"),
        width * gate.dtype.element_bytes(),
    );
    if !gate.per_channel {
        emit_scalar_load_to_f32(body, "%f_sf_g", "%rd_sf_gate", gate.dtype);
        emit_activation(body, spec, "%f_sf_g");
    }
}

/// A column of the output: in a register, or the same for every thread.
#[derive(Debug, Clone, Copy)]
pub(super) enum Column<'a> {
    At(&'a str),
    Fixed(u32),
}

/// Multiplies `value`, the output of column `col` of the row `emit_gate_row` found, by its gate.
pub(super) fn emit_gate(body: &mut Vec<String>, spec: &AttentionCodegenSpec, value: &str, col: Column<'_>) {
    let Some(gate) = spec.surface.gate else {
        return;
    };
    if gate.per_channel {
        let bytes = gate.dtype.element_bytes();
        match col {
            Column::At(col) => body.extend([
                format!("mul.wide.u32 %rd_sf, {col}, {bytes};"),
                "add.u64 %rd_sf_ptr, %rd_sf_gate, %rd_sf;".into(),
            ]),
            Column::Fixed(col) => body.push(format!("add.u64 %rd_sf_ptr, %rd_sf_gate, {};", col * bytes)),
        }
        emit_scalar_load_to_f32(body, "%f_sf_g", "%rd_sf_ptr", gate.dtype);
        emit_activation(body, spec, "%f_sf_g");
    }
    body.push(format!("mul.f32 {value}, {value}, %f_sf_g;"));
}

/// Emits `x = activation(x)` in place (`%f_sf_e` scratch).
fn emit_activation(body: &mut Vec<String>, spec: &AttentionCodegenSpec, x: &str) {
    let Some(gate) = spec.surface.gate else {
        return;
    };
    let sigmoid = |body: &mut Vec<String>, dst: &str| {
        body.extend([
            format!("mul.f32 %f_sf_e, {x}, 0fBFB8AA3B;"),
            "ex2.approx.f32 %f_sf_e, %f_sf_e;".into(),
            "add.f32 %f_sf_e, %f_sf_e, 0f3F800000;".into(),
        ]);
        emit_reciprocal(body, spec, dst, "%f_sf_e");
    };
    // `log(1 + e^x) = max(x, 0) + log(1 + e^-|x|)`, with no overflow; `scale` takes `x` to powers of 2 first.
    let softplus = |body: &mut Vec<String>, scale: Option<&str>| {
        if let Some(scale) = scale {
            body.push(format!("mul.f32 {x}, {x}, {scale};"));
        }
        body.extend([
            format!("abs.f32 %f_sf_e, {x};"),
            "neg.f32 %f_sf_e, %f_sf_e;".into(),
            "ex2.approx.f32 %f_sf_e, %f_sf_e;".into(),
            "add.f32 %f_sf_e, %f_sf_e, 0f3F800000;".into(),
            "lg2.approx.f32 %f_sf_e, %f_sf_e;".into(),
            format!("max.f32 {x}, {x}, 0f00000000;"),
            format!("add.f32 {x}, {x}, %f_sf_e;"),
        ]);
        if scale.is_some() {
            body.push(format!("mul.f32 {x}, {x}, {LN2};"));
        }
    };
    match gate.activation {
        GateActivation::Sigmoid => sigmoid(body, x),
        GateActivation::Silu => {
            sigmoid(body, "%f_sf_e");
            body.push(format!("mul.f32 {x}, {x}, %f_sf_e;"));
        }
        GateActivation::Softplus => softplus(body, Some(LOG2E)),
        GateActivation::Softplus2 => softplus(body, None),
    }
}

/// Emits `dst`, the carried sum of values' row of query `token` of head `bh` (flattened; `%r_q_head` of `%r_batch` for
/// `[B, S, H, D]`).
pub(super) fn emit_initial_values_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, token: &str, bh: &str) {
    body.extend(["ld.param.u64 %rd_sf_ptr, [ptr_initial_acc];".into(), "cvta.to.global.u64 %rd_sf_ptr, %rd_sf_ptr;".into()]);
    emit_row_address(
        body,
        spec,
        Side::Query,
        dst,
        "%rd_sf_ptr",
        (token, "%r_seq_q"),
        (bh, "%r_q_head"),
        4 * spec.value_dim,
    );
}
