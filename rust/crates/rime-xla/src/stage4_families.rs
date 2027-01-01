//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 `reduction` and `attention` (FlashAttention Fwd &
//! Bwd with Hopper/Blackwell 3D TMA descriptors + backward `dQ` aliasing), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_canon::framing::{DigestWriter, to_hex};
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::FormalKernelAbi;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionLaunchPlan, AttentionLayout, AttentionMask,
    AttentionPlanError, AttentionPlanRequest, BackwardMakes, GRADIENTS_MADE,
    AttentionScheduleKind, AttentionSurface, Bias, CUDA_MAX_GRID_YZ, Carried, CodeKind, CodeScales, Codes, Dropout, Gate,
    GateAct, KeyCache, KeySpans, Pages, PrefillTileConfig, QueryPrologue, Rope, RopePullback,
    Rounds, Sinks, checked_tile_cols, decode_runs_on_forward, tensor_cores_take_decode, derive_prefill_resources,
    emit_attention_ptx_with_facts, emit_attention_row_support_ptx, emit_gathered_bias_sum, output_delta_resources, output_over_scores, passes_take, plan_attention_with_facts,
    products_facts, products_family, caller_two_passes, supports_persistent_blackwell_decode_surface, two_passes,
    validate_prefill_tiles,
};
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::cost::{
    AttentionCostSurface, attention_analytic_seconds_with_grid, attention_plan_seconds_with_surface,
    cheapest_attention_request_with_surface_admit, cheapest_decode_attention_plan, persistent_decode_batch_ctas,
};
#[cfg(test)]
use rime_ptx::codegen::cost::cheapest_attention_request_with_admit;
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts, isa_family_for};
use rime_ptx::codegen::tma::KernelParamBinding;
use rime_ptx::codegen::reduction::{
    ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec,
    emit_reduction_kernel_with_facts, plan_reduction_kernel_with_facts,
};

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, Stage4LaunchInput, Stage4LaunchPlan, WireTag, attention_mask_from_wire,
    attention_mask_to_wire, check_compile_target, check_plan_target, device_facts,
    emission_failure, emit_reason, finalize_stage4_compile, finalize_stage4_compile_launches,
    finalize_stage4_plan_abi, finalize_stage4_plan_launches_with_prices, pack_flags_u8,
    parse_attention_mask_attr, parse_attention_scale_softcap_attrs, parse_swizzle_str,
    required_output_aliases,
    validate_attention_scale_softcap_bits, wire_dtype_to_io_dtype, wire_dtype_to_mma_dtype,
    wire_enum,
};
use crate::wire::{
    AttrValue, CompileKernelRequest, DeviceTarget, Dtype, OutputAlias, RegionPlanRequest, ScratchBufferSpec, ScratchZeroRegion,
    TensorDesc,
};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

wire_enum!(ReductionKind, "ReductionKind" => {
    0 => ReductionKind::RmsNorm,
    1 => ReductionKind::LayerNorm,
    2 => ReductionKind::RowSoftmax,
    3 => ReductionKind::RowSum,
    4 => ReductionKind::RowMax,
});
wire_enum!(ReductionEpilogue, "ReductionEpilogue" => {
    0 => ReductionEpilogue::Plain,
    1 => ReductionEpilogue::SiluGate,
    2 => ReductionEpilogue::RowQuantizeFp8E4M3,
});

const TAG_REDUCTION: u8 = 1;
const TAG_ATTENTION: u8 = 2;

fn validate_reduction_param_bits(kind: ReductionKind, bits: u32) -> Result<(), String> {
    let val = f32::from_bits(bits);
    match kind {
        ReductionKind::RmsNorm | ReductionKind::LayerNorm => {
            if !val.is_finite() || val < 0.0 {
                return Err("Reduction norm eps must be finite and non-negative".into());
            }
        }
        ReductionKind::RowSoftmax => {
            if !val.is_finite() {
                return Err("Reduction softmax scale must be finite f32".into());
            }
        }
        ReductionKind::RowSum | ReductionKind::RowMax => {
            if bits != 0 {
                return Err("Reduction rowsum/rowmax scalar param must be canonical zero".into());
            }
        }
    }
    Ok(())
}

/// Binary magic header for encoded Stage 4 family kernel plans (`"RXF4"`).
pub const MAGIC_STAGE4_FAMILIES_PLAN: &[u8; 4] = b"RXF4";

/// The form a `rime.attention` call's `bias` attribute names; its operands' shapes give the rest (`attention_shape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BiasForm {
    Key,
    Dense,
    Separable,
    Band,
}

/// What a `rime.attention` call states beyond its tiles, as its attributes give it.
struct ParsedSurface {
    surface: AttentionSurface,
    bias: Option<BiasForm>,
    fill: Option<f32>,
}

/// Where a `rime.attention` call's operands and results lie and how wide its heads are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AttentionShape {
    bh_q: u32,
    bh_kv: u32,
    seq_q: u32,
    seq_kv: u32,
    head_dim: u32,
    value_dim: u32,
    /// Query heads of a batch row.
    heads: u32,
    key_id_heads: Option<u32>,
    /// The bias, with the batch rows, heads and queries its operands have.
    bias: Option<Bias>,
    /// The gate, the query prologue and the pullback of rotations, with what their operands give them.
    gate: Option<Gate>,
    query_prologue: Option<QueryPrologue>,
    rope_pullback: Option<RopePullback>,
}

/// What a `rime.attention` call states beyond its tiles: `layout` (`"bhsd"`, `"bshd"`), `heads`, `spans` with `runs`,
/// `ids` and `bits`, `sinks` (`"head"`, `"query"`) or `initial` (`"carried"`, `"carried_values"`), `values` (`"key"`: the
/// keys' leading `value_dim` columns), `accurate`, `grads` (`"dq"`), `bias` (`"key"`, `"dense"`, `"separable"`,
/// `"band"`) with `bias_grads`, `fill` (the hidden keys' logit), `dropout` (its rate, in `[0, 1)`) with
/// `drop_queries` and `drop_keys` (whether the call passes the places of its queries and keys), and a quantized
/// forward's `query_scales`, `key_scales` (whether it passes them) and `rounds` (the bound of its weights' codes), and the
/// products' `precision` (`"default"`, `"highest"`).
fn parse_attention_surface(
    attrs: &mut AttrMap<'_>,
    direction: AttentionDirection,
) -> Result<Result<ParsedSurface, String>, XlaError> {
    let forward = direction == AttentionDirection::Forward;
    let layout = match attrs.take_str("layout")? {
        None | Some("bhsd") => AttentionLayout::Bhsd,
        Some("bshd") => AttentionLayout::Bshd,
        Some(other) => return Ok(Err(format!("unsupported attention layout {other:?}"))),
    };
    let heads = attrs.take_u32("heads", 0)?;
    let spans = attrs.take_bool("spans", false)?;
    let runs = attrs.take_u32("runs", 1)?;
    let ids = attrs.take_bool("ids", false)?;
    let bits = attrs.take_bool("bits", false)?;
    if !spans && (runs != 1 || ids || bits) {
        return Ok(Err("rime.attention runs, ids and bits describe spans: set spans".into()));
    }
    let sinks = match attrs.take_str("sinks")? {
        None => None,
        Some("head") => Some(Sinks::Head),
        Some("query") => Some(Sinks::Query),
        Some(other) => return Ok(Err(format!("unsupported attention sinks {other:?}"))),
    };
    let carried = match attrs.take_str("initial")? {
        None => None,
        Some("carried") => Some(Carried { values: false }),
        Some("carried_values") => Some(Carried { values: true }),
        Some(other) => return Ok(Err(format!("unsupported attention initial state {other:?}"))),
    };
    let values_in_key = match attrs.take_str("values")? {
        None | Some("value") => false,
        Some("key") => true,
        Some(other) => return Ok(Err(format!("unsupported attention values {other:?}"))),
    };
    let accurate = attrs.take_bool("accurate", false)?;
    let dq_only = match attrs.take_str("grads")? {
        None | Some("all") => false,
        Some("dq") if !forward => true,
        Some(other) => return Ok(Err(format!("unsupported attention grads {other:?} for {direction:?}"))),
    };
    if !forward && (sinks.is_some() || carried.is_some()) {
        return Ok(Err("a backward takes no initial state: its LSE holds it".into()));
    }
    let bias = match attrs.take_str("bias")? {
        None => None,
        Some("key") => Some(BiasForm::Key),
        Some("dense") => Some(BiasForm::Dense),
        Some("separable") => Some(BiasForm::Separable),
        Some("band") => Some(BiasForm::Band),
        Some(other) => return Ok(Err(format!("unsupported attention bias {other:?}"))),
    };
    let bias_grads = attrs.take_bool("bias_grads", false)?;
    if bias_grads && (forward || bias.is_none()) {
        return Ok(Err("rime.attention bias_grads is a backward's of a stated bias".into()));
    }
    let fill = attrs.take_opt_f32("fill")?;
    let rate = attrs.take_opt_f64("dropout")?;
    let (drop_queries, drop_keys) = (attrs.take_bool("drop_queries", false)?, attrs.take_bool("drop_keys", false)?);
    if rate.is_some_and(|rate| !(0.0..1.0).contains(&rate)) {
        return Ok(Err(format!("rime.attention dropout is a rate in [0, 1), got {rate:?}")));
    }
    if rate.is_none() && (drop_queries || drop_keys) {
        return Ok(Err("rime.attention drop_queries and drop_keys describe a dropout: set dropout".into()));
    }
    let (gate, query_prologue, rope_pullback) = match parse_attention_edges(attrs, forward)? {
        Ok(edges) => edges,
        Err(reason) => return Ok(Err(reason)),
    };
    // The products' precision as JAX states it: TF32 for fp32 operands by default, three of their TF32 parts at
    // `"highest"` (`AttentionSurface::highest`).
    let highest = match attrs.take_str("precision")? {
        None | Some("default") => false,
        Some("highest") => true,
        Some(other) => return Ok(Err(format!("unsupported attention precision {other:?}: \"default\" or \"highest\""))),
    };
    let surface = AttentionSurface {
        layout,
        heads,
        spans: spans.then_some(KeySpans { runs, ids, bits }),
        key_id_heads: None,
        sinks,
        carried,
        cache: None,
        values_in_key,
        accurate,
        dq_only,
        bias: None,
        bias_grads,
        fill: fill.is_some(),
        dropout: rate.map(|rate| Dropout::of_rate(rate, drop_queries, drop_keys)),
        query_scales: attrs.take_bool("query_scales", false)?,
        key_scales: attrs.take_bool("key_scales", false)?,
        rounds: attrs.take_opt_f64("rounds")?.map(Rounds::of),
        delta: false,
        delta_products: false,
        output_only: false,
        gate,
        query_prologue,
        rope_pullback,
        deterministic: attrs.take_bool("deterministic", false)?,
        highest,
        ..AttentionSurface::default()
    };
    Ok(Ok(ParsedSurface { surface, bias, fill }))
}

/// A call's edges: the output's `gate` (`"sigmoid"`, `"silu"`, `"softplus"`, `"softplus2"`) with `output_scale` and
/// `keeps_ungated`; a forward's query prologue, `query_norm` with `query_norm_eps` and the rotation `rope`
/// (`"interleaved"`, `"half"`) with `rotary_dim` (0: the head's), `rope_span` (`"leading"`, `"trailing"`),
/// `prologue_order` (`"norm_rope"`, `"rope_norm"`), `query_rope` and `keeps_prologued`; a backward's pullback of its
/// rotations, `query_rope` and `key_rope`. Keys come prologued, and the norms' pullbacks are the caller's. A gate of each
/// head and the tables' batch rows follow from the operands (`attention_shape`).
#[allow(clippy::type_complexity)]
fn parse_attention_edges(
    attrs: &mut AttrMap<'_>,
    forward: bool,
) -> Result<Result<(Option<Gate>, Option<QueryPrologue>, Option<RopePullback>), String>, XlaError> {
    let act = match attrs.take_str("gate")? {
        None => None,
        Some("sigmoid") => Some(GateAct::Sigmoid),
        Some("silu") => Some(GateAct::Silu),
        Some("softplus") => Some(GateAct::Softplus),
        Some("softplus2") => Some(GateAct::Softplus2),
        Some(other) => return Ok(Err(format!("unsupported attention gate {other:?}"))),
    };
    let scale = attrs.take_opt_f32("output_scale")?;
    let keeps_ungated = attrs.take_bool("keeps_ungated", false)?;
    if act.is_none() && (scale.is_some() || keeps_ungated) {
        return Ok(Err("rime.attention output_scale and keeps_ungated describe a gate: set gate".into()));
    }
    let gate = act.map(|act| Gate {
        act,
        per_head: false,
        scale: scale.unwrap_or(1.0).to_bits(),
        keeps_ungated,
        dtype: ReductionIoDType::Bf16,
    });
    let query_norm = attrs.take_bool("query_norm", false)?;
    let eps = attrs.take_opt_f32("query_norm_eps")?;
    let pairing = match attrs.take_str("rope")? {
        None => None,
        Some("interleaved") => Some(true),
        Some("half") => Some(false),
        Some(other) => return Ok(Err(format!("unsupported attention rope {other:?}"))),
    };
    let rotary_dim = attrs.take_u32("rotary_dim", 0)?;
    let trailing = match attrs.take_str("rope_span")? {
        None | Some("leading") => false,
        Some("trailing") => true,
        Some(other) => return Ok(Err(format!("unsupported attention rope_span {other:?}"))),
    };
    let rope_first = match attrs.take_str("prologue_order")? {
        None | Some("norm_rope") => false,
        Some("rope_norm") => true,
        Some(other) => return Ok(Err(format!("unsupported attention prologue_order {other:?}"))),
    };
    let query_rope = attrs.take_bool("query_rope", pairing.is_some())?;
    let key_rope = attrs.take_bool("key_rope", pairing.is_some() && !forward)?;
    let keeps = attrs.take_bool("keeps_prologued", false)?;
    if attrs.take_bool("key_norm", false)? || forward && key_rope {
        return Ok(Err("rime.attention takes its keys prologued: the caller normalizes and rotates them".into()));
    }
    if pairing.is_none() && (query_rope || key_rope || rotary_dim > 0 || trailing) || !query_norm && eps.is_some() {
        return Ok(Err("rime.attention rotary_dim, rope_span, query_rope and key_rope describe rope, query_norm_eps query_norm".into()));
    }
    let rope = pairing.map(|interleaved| Rope { rotary_dim, interleaved, trailing, rows: false });
    // `Q'` is the queries as their prologue leaves them: a forward keeps it only where it has one.
    if forward && keeps && !(query_norm || query_rope) {
        return Ok(Err("keeps_prologued keeps the queries' prologue: set query_norm or a rope that turns the queries".into()));
    }
    if forward {
        let prologue = (query_norm || query_rope).then(|| QueryPrologue {
            norm_eps: query_norm.then(|| eps.unwrap_or(1e-6).to_bits()),
            rope: rope.filter(|_| query_rope),
            rope_first,
            keeps,
        });
        return Ok(Ok((gate, prologue, None)));
    }
    if query_norm || keeps {
        return Ok(Err("a backward takes the prologued queries; the norm's pullback is the caller's".into()));
    }
    Ok(Ok((gate, None, rope.filter(|_| query_rope || key_rope).map(|rope| RopePullback { rope, query: query_rope, key: key_rope }))))
}

/// The spans' fourth operand can state the ID of each key for each
/// query head. A length-one head axis broadcasts like a shared row.
fn key_id_heads(spans: Option<KeySpans>, operands: &[TensorDesc], end: usize, heads: u32) -> Result<Option<u32>, String> {
    let Some(spans) = spans.filter(|s| s.ids) else { return Ok(None) };
    match operands.get(end - 1 - usize::from(spans.bits)).map(|t| t.dims.as_slice()) {
        Some([_, _]) => Ok(None),
        Some([_, 1, _]) => Ok(Some(1)),
        Some([_, h, _]) if *h == u64::from(heads) => Ok(Some(heads)),
        _ => Err(format!("key IDs need [B,K] or [B,1 or {heads},K] for {heads} query heads")),
    }
}

struct AttentionOperands {
    grads_at: usize,
    delta_o_at: usize,
    spans_at: usize,
    bias_at: usize,
    count: usize,
}

/// The shape of a `rime.attention` call from its operands, laid out as `surface` states, with the bias of form `bias`.
/// Validates explicit BSHD `heads` and optional `gqa_ratio` assertions against rank-4
/// `Q [B, S, Hq, D]` (and optional `kv_heads`) dimensions. Zero means omitted (derived from
/// the operand shape). Shared by Stage 4 attention/decode planners and Stage 6 partitioning.
pub fn validate_bshd_head_contract(
    name: &str,
    explicit_heads: u64,
    explicit_gqa_ratio: u64,
    q_dims: &[u64],
    kv_heads: Option<u64>,
) -> Result<(), String> {
    if explicit_heads > 0 && q_dims.len() == 4 && explicit_heads != q_dims[2] {
        return Err(format!("{name} heads={explicit_heads} is not the queries' {}", q_dims[2]));
    }
    if explicit_gqa_ratio > 0
        && q_dims.len() == 4
        && let Some(kh) = kv_heads
        && kh.checked_mul(explicit_gqa_ratio) != Some(q_dims[2])
    {
        return Err(format!(
            "{name} gqa_ratio={explicit_gqa_ratio} disagrees with Q/KV heads ({}/{kh})",
            q_dims[2]
        ));
    }
    Ok(())
}

/// Validates an explicit `key_heads` attribute against rank-4 `Q [B, S, Hk, Dk]` on no-conv staged
/// recurrence steps. Zero means omitted (derived from `q_dims[2]`).
pub fn validate_rank4_key_heads(
    name: &str,
    explicit_key_heads: u64,
    q_dims: &[u64],
) -> Result<(), String> {
    if explicit_key_heads > 0 && q_dims.len() == 4 && explicit_key_heads != q_dims[2] {
        return Err(format!(
            "{name} key_heads={explicit_key_heads} does not match key heads {}",
            q_dims[2]
        ));
    }
    Ok(())
}

fn attention_shape(
    operands: &[TensorDesc],
    surface: &AttentionSurface,
    bias: Option<BiasForm>,
    direction: AttentionDirection,
    value_dim_attr: u32,
) -> Result<AttentionShape, String> {
    let rank = match surface.layout {
        AttentionLayout::Bhsd => 3,
        AttentionLayout::Bshd => 4,
    };
    let terms = bias_terms(bias);
    let AttentionOperands { bias_at, count, .. } = operand_layout(surface, direction, (terms, bias == Some(BiasForm::Band)));
    if operands.len() != count {
        return Err(format!("rime.attention takes {count} operands as its attributes state, got {}", operands.len()));
    }
    let dims = |at: usize| -> Result<Vec<u32>, String> {
        let t = &operands[at];
        if t.dims.len() != rank {
            return Err(format!("rime.attention operand {at} is rank {}, its layout rank {rank}", t.dims.len()));
        }
        t.dims.iter().map(|&d| u32::try_from(d).ok().filter(|&d| d > 0)).collect::<Option<Vec<u32>>>()
            .ok_or_else(|| format!("rime.attention operand {at} has a zero or too large dimension"))
    };
    let (q, k) = (dims(0)?, dims(1)?);
    let head_dim = q[rank - 1];
    let value_dim = if surface.values_in_key {
        if value_dim_attr == 0 || value_dim_attr > head_dim {
            return Err(format!("rime.attention values=key takes value_dim in 1..={head_dim}, got {value_dim_attr}"));
        }
        value_dim_attr
    } else {
        if value_dim_attr != 0 {
            return Err("rime.attention takes value_dim only with values=key".into());
        }
        dims(2)?[rank - 1]
    };
    let (bh_q, bh_kv, heads) = match surface.layout {
        AttentionLayout::Bhsd => (q[0], k[0], surface.heads.max(1)),
        AttentionLayout::Bshd => {
            validate_bshd_head_contract(
                "rime.attention",
                u64::from(surface.heads),
                0,
                &operands[0].dims,
                None,
            )?;
            let bh = |rows: &[u32]| rows[0].checked_mul(rows[2]).ok_or("rime.attention B * H exceeds u32");
            (bh(&q)?, bh(&k)?, q[2])
        }
    };
    let batch = match surface.layout {
        AttentionLayout::Bhsd => bh_q / heads,
        AttentionLayout::Bshd => q[0],
    };
    let bias = match bias {
        None => None,
        Some(form) => Some(bias_of(form, &operands[bias_at..], (batch, heads, q[1], k[1]))?),
    };
    // A gate of each head is one wide (with its own dtype independent of Q/K/V); the tables' rows are each batch row's
    // or one; a rotation of 0 channels is the head's.
    let gate = match surface.gate {
        None => None,
        Some(gate) => {
            let gate_op = &operands[2 + usize::from(!surface.values_in_key)];
            let Some(dtype) = crate::stage4_bridge::wire_dtype_to_io_dtype(gate_op.dtype) else {
                return Err(format!("rime.attention unsupported gate dtype {:?}", gate_op.dtype));
            };
            Some(Gate { per_head: value_dim != 1 && gate_op.dims.last() == Some(&1), dtype, ..gate })
        }
    };
    let tables_at = count - prologue_operands(surface) - if surface.bias_grads { terms } else { 0 } + usize::from(surface.query_prologue.is_some_and(|p| p.norm_eps.is_some()));
    let shaped = |rope: Rope| Rope {
        rotary_dim: if rope.rotary_dim == 0 { head_dim } else { rope.rotary_dim },
        rows: operands.get(tables_at).is_some_and(|table| table.dims.first() == Some(&u64::from(batch)) && batch > 1),
        ..rope
    };
    let query_prologue = surface.query_prologue.map(|prologue| QueryPrologue { rope: prologue.rope.map(shaped), ..prologue });
    let rope_pullback = surface.rope_pullback.map(|back| RopePullback { rope: shaped(back.rope), ..back });
    let key_id_heads = key_id_heads(surface.spans, operands, bias_at, heads)?;
    Ok(AttentionShape { bh_q, bh_kv, seq_q: q[1], seq_kv: k[1], head_dim, value_dim, heads, key_id_heads, bias, gate, query_prologue, rope_pullback })
}

/// Where a `rime.attention` call of `surface` in `direction` with a bias of `terms` operands of terms (and a `band`'s
/// origins) takes its bias's first operand, and how many operands it takes: queries, keys, values (unless the keys hold
/// them), a backward's output gradient, LSE and its `lse_tail`, `D` and `dQ`'s zeros (but a call of two passes',
/// `two_passes`), the spans', the bias's, the dropout's seed and places, a quantized call's scales, the initial state's,
/// and a backward's zeros for the bias's gradients.
fn decode_operand_flags(
    surface: &AttentionSurface,
    direct: bool,
    (has_page_table, has_sources, has_codes): (bool, bool, bool),
    (bias_terms, has_band_origin): (usize, bool),
) -> crate::schema::DecodeOperandFlags {
    crate::schema::DecodeOperandFlags {
        is_direct: direct,
        values_in_key: surface.values_in_key,
        has_spans: surface.spans.is_some(),
        span_ids: surface.spans.is_some_and(|s| s.ids),
        span_bits: surface.spans.is_some_and(|s| s.bits),
        has_page_table,
        has_sources,
        has_codes,
        bias_terms,
        has_band_origin,
        has_sinks: surface.sinks.is_some(),
        carried_values: surface.carried.map(|c| c.values),
        has_gate: surface.gate.is_some(),
        has_query_norm: surface.query_prologue.is_some_and(|p| p.norm_eps.is_some()),
        has_query_rope: surface.query_prologue.is_some_and(|p| p.rope.is_some()),
    }
}

fn operand_layout(surface: &AttentionSurface, direction: AttentionDirection, (terms, band): (usize, bool)) -> AttentionOperands {
    if let Some(cache) = surface.cache {
        let decode = crate::schema::DecodeOperandLayout::resolve(decode_operand_flags(
            surface,
            !cache.partials,
            (cache.pages.is_some(), cache.sources, cache.codes.is_some()),
            (terms, band),
        ));
        return AttentionOperands {
            grads_at: decode.spans_at,
            delta_o_at: decode.spans_at + 3,
            spans_at: decode.spans_at,
            bias_at: decode.bias_at,
            count: decode.count,
        };
    }
    let mut count = 2 + usize::from(!surface.values_in_key);
    count += usize::from(surface.gate.is_some());
    let grads_at = count;
    // Output-form delta places `O` right after `dO`, `LSE`, and `lse_tail` (matches `build_attention_formal_abi`).
    let delta_o_at = grads_at + 3;
    // A backward's output gradient, LSE and its tail (`AttentionCodegenSpec::keeps_tail`: a call of no cache's), `D` and
    // `dQ`'s zeros (none of a call of two passes, whose pass of the queries' gradient writes `dQ` whole), then a
    // deterministic delta call's zeros of its turns and of its ticket, which it returns after `D`'s, as it does `D`.
    if direction == AttentionDirection::BackwardDkvDq {
        // A products-form delta call takes no `O` where `D` would lie.
        count += 3 + usize::from(!(surface.delta && surface.delta_products)) + usize::from(!caller_two_passes(surface));
        count += 2 * usize::from(surface.deterministic && surface.delta);
    }
    let spans_at = count;
    if let Some(spans) = surface.spans {
        count += 2 + 2 * usize::from(spans.ids) + usize::from(spans.bits);
    }
    let bias_at = count;
    count += terms + usize::from(band);
    if let Some(dropout) = surface.dropout {
        count += 3 + usize::from(dropout.queries) + usize::from(dropout.keys);
    }
    count += usize::from(surface.query_scales) + usize::from(surface.key_scales);
    count += usize::from(surface.sinks.is_some()) + surface.carried.map_or(0, |carried| 2 + usize::from(carried.values));
    count += prologue_operands(surface);
    if surface.bias_grads {
        count += terms;
    }
    AttentionOperands { grads_at, delta_o_at, spans_at, bias_at, count }
}

/// The operands of a query prologue (its norm's weight and its tables) or of a backward's pullback of its rotations (the
/// tables of each side), after the initial state.
fn prologue_operands(surface: &AttentionSurface) -> usize {
    let prologue = surface.query_prologue.map_or(0, |prologue| usize::from(prologue.norm_eps.is_some()) + 2 * usize::from(prologue.rope.is_some()));
    prologue + surface.rope_pullback.map_or(0, |back| 2 * (usize::from(back.query) + usize::from(back.key)))
}

/// The results of a backward of `spec` that are its bias's gradients: after `dQ`, and `dK` and `dV` where it makes them.
fn bias_results(spec: &AttentionCodegenSpec) -> std::ops::Range<u32> {
    let terms = match spec.surface.bias.filter(|_| spec.surface.bias_grads) {
        Some(Bias::Separable) => 2,
        Some(_) => 1,
        None => 0,
    };
    let first = if spec.surface.dq_only { 1 } else { 3 };
    first..first + terms
}

/// The passes of a backward (`attention_passes`): each pass's kernel and the results it writes, by their indices.
type Passes = Vec<(AttentionCodegenSpec, Vec<u32>)>;

/// A backward that gathers its bias's gradient (`AttentionSurface::gathers_bias_grads`): the scratch its passes add each
/// batch row's and query head's terms into (`gathered_bias_grads`), and the launch after them that sums those into the
/// gradient (`emit_gathered_bias_sum`).
struct GatheredBias {
    bytes: u64,
    sum: GeneratedKernel,
    /// The call's operand of the gradient's zeros (`dbias_init`, its last), which the sum updates into the result.
    operand: u32,
    result: u32,
}

impl GatheredBias {
    fn scratch(&self) -> Vec<ScratchBufferSpec> {
        vec![ScratchBufferSpec { size_bytes: self.bytes, align_bytes: 16 }]
    }

    /// The zeros the first pass starts the scratch from.
    fn zeroed(&self) -> ScratchZeroRegion {
        ScratchZeroRegion { scratch_index: 0, offset_bytes: 0, size_bytes: self.bytes }
    }

    /// The composite operand indices forwarded to each pass of a two-pass backward: omits the caller's
    /// unused `dQ_zeros` operand when `separate_dq` was cost-selected on a one-pass signature, and omits
    /// `gathered.operand` when bias gradients are gathered through scratch.
    fn pass_operand_indices(
        spec: &AttentionCodegenSpec,
        total_operands: usize,
        gathered: Option<&GatheredBias>,
    ) -> Vec<u32> {
        let unused_dq_zeros = (spec.surface.separate_dq && !caller_two_passes(&spec.surface)).then(|| {
            (2 + usize::from(!spec.surface.values_in_key) + usize::from(spec.surface.gate.is_some()) + 4) as u32
        });
        let gathered_op = gathered.map(|g| g.operand);
        (0..total_operands as u32)
            .filter(|op| Some(*op) != unused_dq_zeros && Some(*op) != gathered_op)
            .collect()
    }

    /// The sum's aliases of its result to its operand, as the call's.
    fn aliases(&self) -> Vec<OutputAlias> {
        let (results, operands) = ([self.result], [self.operand]);
        required_output_aliases(&self.sum.formal_abi)
            .into_iter()
            .map(|alias| OutputAlias {
                result_index: results[alias.result_index as usize],
                operand_index: operands[alias.operand_index as usize],
            })
            .collect()
    }
}

/// Precomputed per-row `at_most_one` support scratch launch for sparse `output_only` backward,
/// avoiding per-KV-tile whole-row serial scans (`emit_attention_row_support_ptx`).
struct RowSupport {
    bytes: u64,
    scan: GeneratedKernel,
    operands: Vec<u32>,
    free_scalars: Vec<KernelParamBinding>,
}

impl RowSupport {
    fn scratch(&self) -> ScratchBufferSpec {
        ScratchBufferSpec { size_bytes: self.bytes, align_bytes: 16 }
    }

    fn zeroed(&self, scratch_index: u32) -> ScratchZeroRegion {
        ScratchZeroRegion { scratch_index, offset_bytes: 0, size_bytes: self.bytes }
    }
}

fn row_support(spec: &AttentionCodegenSpec, operands: &[TensorDesc]) -> Result<Option<RowSupport>, EmitError<String>> {
    if spec.direction == AttentionDirection::Forward || !spec.surface.needs_precomputed_support(spec.mask) {
        return Ok(None);
    }
    let Some(spans) = spec.surface.spans else {
        return Ok(None);
    };
    let spans_at = operand_layout(&spec.surface, AttentionDirection::BackwardDkvDq, (0, false)).spans_at;
    let n_span_ops = 2 + 2 * usize::from(spans.ids) + usize::from(spans.bits);
    let op_end = spans_at + n_span_ops;
    if op_end > operands.len() {
        return Err(EmitError::Internal(format!(
            "rime.attention row_support span operands [{spans_at}..{op_end}) exceed {}",
            operands.len()
        )));
    }
    let starts_dims = &operands[spans_at].dims;
    let (batch, seq_q) = match (starts_dims.first().copied(), starts_dims.get(1).copied()) {
        (Some(b), Some(q)) => (b, q),
        _ => return Err(EmitError::Internal("rime.attention span starts missing [B, Sq] dims".into())),
    };
    let seq_kv_u64 = operands
        .get(1)
        .and_then(|t| t.dims.get(1).copied())
        .ok_or_else(|| EmitError::Internal("rime.attention K operand missing seq_kv axis".into()))?;
    let seq_kv = u32::try_from(seq_kv_u64)
        .map_err(|_| EmitError::Plan(format!("rime.attention seq_kv {seq_kv_u64} past u32")))?;
    let h_eff = spec.surface.support_heads();
    let bytes = 4u64
        .checked_mul(u64::from(h_eff))
        .and_then(|v| v.checked_mul(batch))
        .and_then(|v| v.checked_mul(seq_q))
        .ok_or_else(|| EmitError::Plan("rime.attention row_support scratch size overflow".into()))?;
    let scan = emit_attention_row_support_ptx(
        spec.mask,
        spans,
        spec.surface.key_id_heads,
        spec.surface.heads,
        spec.target_sm,
    )
    .map_err(emit_reason)?;
    let op_indices: Vec<u32> = (spans_at as u32..op_end as u32).collect();
    let free_scalars = if spans.ids {
        Vec::new()
    } else {
        vec![KernelParamBinding::ScalarU32(seq_kv)]
    };
    Ok(Some(RowSupport { bytes, scan, operands: op_indices, free_scalars }))
}

/// What gathers the bias's gradient of a backward pass of `spec` over the call's `operands`: nothing unless it does.
fn gathered_bias(spec: &AttentionCodegenSpec, operands: &[TensorDesc]) -> Result<Option<GatheredBias>, EmitError<String>> {
    let Some(bias) = spec.surface.bias.filter(|_| spec.surface.gathers_bias_grads()) else {
        return Ok(None);
    };
    let dim = |operand: usize, axis: usize| {
        operands.get(operand).and_then(|tensor| tensor.dims.get(axis)).copied().ok_or_else(|| {
            EmitError::Internal(format!("rime.attention operand {operand} has no axis {axis}"))
        })
    };
    let extent = |dim: u64| u32::try_from(dim).map_err(|_| EmitError::Plan(format!("rime.attention extent {dim} past u32")));
    let heads = spec.surface.heads;
    // `[B, Sq, Hq, D]` queries hold a batch row's heads apart from it, `[BH, Sq, D]` both in their first axis.
    let batch = if spec.surface.layout == AttentionLayout::Bshd { extent(dim(0, 0)?)? } else { extent(dim(0, 0)?)? / heads };
    let (seq_q, seq_kv) = (extent(dim(0, 1)?)?, extent(dim(1, 1)?)?);
    // Each batch row's and head's rows of terms: a dense bias's and a band's of each query; a deterministic
    // query-shared band gathers one slice per key-tile CTA (`ceil(seq_kv / block_kv)`).
    let (queries, slices, terms) = match bias {
        Bias::Key { .. } => (1, 1, seq_kv),
        Bias::Dense { .. } => (seq_q, 1, seq_kv),
        Bias::Band { width, queries: true, .. } => (seq_q, 1, width),
        Bias::Band { width, queries: false, .. } => (1, seq_kv.div_ceil(spec.block_kv), width),
        Bias::Separable => return Err(EmitError::Internal("a separable bias's terms are each row's and head's own".into())),
    };
    let operand = operands.len().checked_sub(1).and_then(|last| u32::try_from(last).ok());
    let operand = operand.ok_or_else(|| EmitError::Internal("rime.attention of no operands".into()))?;
    let dims = &operands[operand as usize].dims;
    let sum = emit_gathered_bias_sum(bias, (batch, heads), (queries, slices, terms), dims, spec.target_sm).map_err(emit_reason)?;
    let bytes = 4 * u64::from(batch) * u64::from(heads) * u64::from(queries) * u64::from(slices) * u64::from(terms);
    Ok(Some(GatheredBias { bytes, sum, operand, result: bias_results(spec).start }))
}

/// The operands of a bias's terms, which a band's origins follow.
const fn bias_terms(bias: Option<BiasForm>) -> usize {
    match bias {
        None => 0,
        Some(BiasForm::Key | BiasForm::Dense | BiasForm::Band) => 1,
        Some(BiasForm::Separable) => 2,
    }
}

/// Validates and extracts a [`BandBias`] descriptor from `[values, origins]` operands (`f32` or `bf16`
/// values `[B|1, H|1, Sq|1, width]` and `s32` origins `[B|1, Sq]`). Shared by `stage4_families` (`rime.attention`)
/// and `stage4_attention` (vector FlashDecoding) so both enforce the exact same operand contract.
pub(crate) fn parse_band_bias_operands(
    operands: &[TensorDesc],
    (batch, heads, seq_q): (u64, u64, u64),
    context: &str,
) -> Result<rime_ptx::codegen::attention::BandBias, String> {
    if operands.len() < 2 {
        return Err(format!("{context}: bias=\"band\" requires values and origins operands"));
    }
    let (v_op, o_op) = (&operands[0], &operands[1]);
    if v_op.dims.len() != 4 || o_op.dims.len() != 2 {
        return Err(format!("{context}: bias=\"band\" requires rank-4 values and rank-2 origins"));
    }
    if o_op.dtype != Dtype::S32 {
        return Err(format!("{context}: bias=\"band\" origins dtype {:?} must be s32", o_op.dtype));
    }
    let bf16 = match v_op.dtype {
        Dtype::F32 => false,
        Dtype::Bf16 => true,
        other => return Err(format!("{context}: bias=\"band\" dtype {other:?} must be f32 or bf16")),
    };
    if o_op.dims[1] != seq_q {
        return Err(format!("{context}: band origins hold {} queries, not {seq_q}", o_op.dims[1]));
    }
    let own = |extent: u64, full: u64, what: &str| -> Result<bool, String> {
        if extent == full {
            Ok(true)
        } else if extent == 1 {
            Ok(false)
        } else {
            Err(format!("{context}: band bias {what} extent {extent} is neither {full} nor 1"))
        }
    };
    let width = u32::try_from(v_op.dims[3]).map_err(|_| format!("{context}: band too wide"))?;
    if width == 0 {
        return Err(format!("{context}: band width must be positive"));
    }
    Ok(rime_ptx::codegen::attention::BandBias {
        width,
        rows: own(v_op.dims[0], batch, "batch")?,
        heads: own(v_op.dims[1], heads, "head")?,
        queries: own(v_op.dims[2], seq_q, "query")?,
        origin_rows: own(o_op.dims[0], batch, "origin batch")?,
        bf16,
    })
}

/// The bias of form `form` that `operands` (its terms, then a band's origins) hold for a call of `batch` rows of `heads`
/// query heads, `seq_q` queries and `seq_kv` keys: an extent of 1 shares its terms over that axis.
fn bias_of(form: BiasForm, operands: &[TensorDesc], (batch, heads, seq_q, seq_kv): (u32, u32, u32, u32)) -> Result<Bias, String> {
    let dims = |at: usize| -> Vec<u64> { operands[at].dims.clone() };
    let (b, h, q, k) = (u64::from(batch), u64::from(heads), u64::from(seq_q), u64::from(seq_kv));
    // Whether an extent is the axis's own (`own`) or shared (1); either where the axis is 1.
    let own = |extent: u64, full: u64, what: &str| -> Result<bool, String> {
        match extent {
            e if e == full => Ok(true),
            1 => Ok(false),
            e => Err(format!("rime.attention bias {what} extent {e} is neither {full} nor 1")),
        }
    };
    let ranked = |at: usize, rank: usize| -> Result<Vec<u64>, String> {
        let d = dims(at);
        if d.len() == rank { Ok(d) } else { Err(format!("rime.attention bias operand {at} is rank {}, not {rank}", d.len())) }
    };
    match form {
        BiasForm::Key => {
            let d = ranked(0, 3)?;
            if d[2] != k {
                return Err(format!("rime.attention key bias holds {} keys, not {k}", d[2]));
            }
            Ok(Bias::Key { rows: own(d[0], b, "batch")?, heads: own(d[1], h, "head")? })
        }
        BiasForm::Dense => {
            let d = ranked(0, 4)?;
            if d[2] != q || d[3] != k {
                return Err(format!("rime.attention dense bias is {:?}, not [.., {q}, {k}]", d));
            }
            Ok(Bias::Dense { rows: own(d[0], b, "batch")?, heads: own(d[1], h, "head")? })
        }
        BiasForm::Separable => {
            let (r, c) = (ranked(0, 3)?, ranked(1, 3)?);
            if r != [b, h, q] || c != [b, h, k] {
                return Err(format!("rime.attention separable bias is {r:?} and {c:?}, not [{b}, {h}, {q}] and [{b}, {h}, {k}]"));
            }
            Ok(Bias::Separable)
        }
        BiasForm::Band => {
            Ok(parse_band_bias_operands(operands, (b, h, q), "rime.attention")?.into_bias())
        }
    }
}

/// `surface` on the wire, after the plan's fixed fields.
/// Encodes `surface` as a v4 plan holds it: its starting state in one byte (none, sinks of each head or query, a carried
/// state with or without values, then those of sinks beside a carried state), whose high bit says that the plan's
/// extensions follow it (`encode_attention_extensions`), which the cache is one of.
fn encode_attention_surface(out: &mut Vec<u8>, surface: AttentionSurface, extended: bool) {
    out.push(match surface.layout {
        AttentionLayout::Bhsd => 0,
        AttentionLayout::Bshd => 1,
    });
    out.extend_from_slice(&surface.heads.to_le_bytes());
    match surface.spans {
        None => out.push(0),
        Some(spans) => {
            let axis = match surface.key_id_heads { None => 0, Some(1) => 1, Some(_) => 2 };
            out.push(1 | (u8::from(spans.ids) << 1) | (u8::from(spans.bits) << 2) | (axis << 3));
            out.extend_from_slice(&spans.runs.to_le_bytes());
        }
    }
    let start: u8 = match (surface.sinks, surface.carried) {
        (None, None) => 0,
        (Some(Sinks::Head), None) => 1,
        (Some(Sinks::Query), None) => 2,
        (None, Some(Carried { values: false })) => 3,
        (None, Some(Carried { values: true })) => 4,
        (Some(Sinks::Head), Some(Carried { values })) => 5 + u8::from(values),
        (Some(Sinks::Query), Some(Carried { values })) => 7 + u8::from(values),
    };
    out.push(start | (u8::from(surface.output_only) << 6) | (u8::from(extended) << 7));
    out.push(
        u8::from(surface.values_in_key)
            | (u8::from(surface.accurate) << 1)
            | (u8::from(surface.dq_only) << 2)
            | (u8::from(surface.bias_grads) << 3)
            | (u8::from(surface.fill) << 4)
            | (u8::from(surface.dropout.is_some()) << 5)
            | (u8::from(surface.query_scales) << 6)
            | (u8::from(surface.key_scales) << 7),
    );
    // The bias's form, then which of its axes are its own, then a band's width.
    let own = |rows: bool, heads: bool, queries: bool, origins: bool| {
        u8::from(rows) | (u8::from(heads) << 1) | (u8::from(queries) << 2) | (u8::from(origins) << 3)
    };
    match surface.bias {
        None => out.push(0),
        Some(Bias::Key { rows, heads }) => out.extend([1, own(rows, heads, false, false)]),
        Some(Bias::Dense { rows, heads }) => out.extend([2, own(rows, heads, false, false)]),
        Some(Bias::Separable) => out.extend([3, 0]),
        Some(Bias::Band { width, rows, heads, queries, origin_rows, bf16 }) => {
            let axes = rime_ptx::codegen::attention::BandBias { width, rows, heads, queries, origin_rows, bf16 }.encode_axes();
            out.extend([4, axes]);
            out.extend_from_slice(&width.to_le_bytes());
        }
    }
    // The dropout's places, threshold and weight.
    if let Some(dropout) = surface.dropout {
        out.push(u8::from(dropout.queries) | (u8::from(dropout.keys) << 1));
        out.extend_from_slice(&dropout.keep_above.to_le_bytes());
        out.extend_from_slice(&dropout.scale.to_le_bytes());
    }
    // The bound of a rounded call's codes, 0 where it rounds none (no bound is 0).
    out.extend_from_slice(&surface.rounds.map_or(0, |rounds| rounds.bound).to_le_bytes());
}

/// Whether an attention plan carries extensions past a v4 plan's last field: a cache, splits or packed heads, a gate, a
/// query prologue, a pullback of rotations, ordered adds, products at the highest precision or an fp32 output gradient.
fn attention_extended(surface: &AttentionSurface, kv_splits: u32, packed_heads: u32) -> bool {
    surface.cache.is_some()
        || kv_splits != 1
        || packed_heads != 1
        || surface.gate.is_some()
        || surface.query_prologue.is_some()
        || surface.rope_pullback.is_some()
        || surface.deterministic
        || surface.highest
        || surface.split_grads
}

/// Encodes an attention plan's extensions (`attention_extended`), after its last v4 field: a byte of which follow (bit 0
/// the cache, bit 1 the splits and packed heads, bit 2 the gate, bit 3 the query prologue, bit 4 the pullback of
/// rotations, bit 5 ordered adds, bit 6 products at the highest precision, bit 7 an fp32 output gradient), then each that does: the cache (whether the batch rows choose its rows, its pages'
/// size and order, whether it writes partials); the splits and packed heads; the gate (its activation, each head's and
/// kept ungated, and its scale); the query prologue (whether it norms, rotates, rotates first and keeps, the norm's
/// epsilon and the rotation); the pullback (of which sides, and the rotation).
/// Canonical 2-bit gate dtype tag shared by `RXA4` and `RXF4`: `0` means the legacy default
/// (`legacy_dtype`, keeping all pre-existing wire records compatible for BF16/F16/F32), while
/// `1 = Bf16`, `2 = F16`, `3 = F32` encode an explicit override strictly distinct from `legacy_dtype`.
pub(crate) const fn encode_gate_dtype_bits(gate_dtype: ReductionIoDType, legacy_dtype: ReductionIoDType) -> u8 {
    if matches!(
        (gate_dtype, legacy_dtype),
        (ReductionIoDType::Bf16, ReductionIoDType::Bf16)
            | (ReductionIoDType::F16, ReductionIoDType::F16)
            | (ReductionIoDType::F32, ReductionIoDType::F32)
    ) {
        0
    } else {
        match gate_dtype {
            ReductionIoDType::Bf16 => 1,
            ReductionIoDType::F16 => 2,
            ReductionIoDType::F32 => 3,
        }
    }
}

pub(crate) fn decode_gate_dtype_bits(dt_bits: u8, legacy_dtype: ReductionIoDType) -> Result<ReductionIoDType, XlaError> {
    match dt_bits {
        0 => Ok(legacy_dtype),
        1..=3 => {
            let explicit = [ReductionIoDType::Bf16, ReductionIoDType::F16, ReductionIoDType::F32][usize::from(dt_bits - 1)];
            if explicit == legacy_dtype {
                Err(XlaError::Wire(format!(
                    "non-canonical gate dtype tag {dt_bits} duplicates legacy dtype {legacy_dtype:?}"
                )))
            } else {
                Ok(explicit)
            }
        }
        other => Err(XlaError::Wire(format!("unknown gate dtype tag {other}"))),
    }
}

const fn legacy_gate_dtype_for_mma(dtype: MmaDType) -> ReductionIoDType {
    match dtype {
        MmaDType::F16 => ReductionIoDType::F16,
        MmaDType::Tf32 => ReductionIoDType::F32,
        _ => ReductionIoDType::Bf16,
    }
}

fn encode_attention_extensions(out: &mut Vec<u8>, q_dtype: MmaDType, surface: &AttentionSurface, kv_splits: u32, packed_heads: u32) {
    let tiles = kv_splits != 1 || packed_heads != 1;
    out.push(
        u8::from(surface.cache.is_some())
            | (u8::from(tiles) << 1)
            | (u8::from(surface.gate.is_some()) << 2)
            | (u8::from(surface.query_prologue.is_some()) << 3)
            | (u8::from(surface.rope_pullback.is_some()) << 4)
            | (u8::from(surface.deterministic) << 5)
            | (u8::from(surface.highest) << 6)
            | (u8::from(surface.split_grads) << 7),
    );
    if let Some(cache) = surface.cache {
        let pages = cache.pages;
        out.push(
            u8::from(cache.sources)
                | (u8::from(pages.is_some()) << 1)
                | (u8::from(pages.is_some_and(|p| p.head_major)) << 2)
                | (u8::from(cache.partials) << 3)
                | (u8::from(cache.codes.is_some()) << 4)
                | (u8::from(cache.codes.is_some_and(|codes| codes.kind == CodeKind::E4m3)) << 5)
                | (u8::from(cache.codes.is_some_and(|codes| codes.scales == CodeScales::Block32)) << 6)
                | (u8::from(cache.codes.is_some_and(|codes| codes.kind == CodeKind::E5m2)) << 7),
        );
        if let Some(pages) = pages {
            out.extend_from_slice(&pages.size.to_le_bytes());
        }
    }
    if tiles {
        out.extend_from_slice(&kv_splits.to_le_bytes());
        out.extend_from_slice(&packed_heads.to_le_bytes());
    }
    if let Some(gate) = surface.gate {
        let dt_bits = encode_gate_dtype_bits(gate.dtype, legacy_gate_dtype_for_mma(q_dtype));
        out.push(match gate.act {
            GateAct::Sigmoid => 1,
            GateAct::Silu => 2,
            GateAct::Softplus => 3,
            GateAct::Softplus2 => 4,
        } | (u8::from(gate.per_head) << 4) | (u8::from(gate.keeps_ungated) << 5) | (dt_bits << 6));
        out.extend_from_slice(&gate.scale.to_le_bytes());
    }
    let rope = |out: &mut Vec<u8>, rope: Rope| {
        out.push(u8::from(rope.interleaved) | (u8::from(rope.trailing) << 1) | (u8::from(rope.rows) << 2));
        out.extend_from_slice(&rope.rotary_dim.to_le_bytes());
    };
    if let Some(prologue) = surface.query_prologue {
        out.push(
            u8::from(prologue.norm_eps.is_some())
                | (u8::from(prologue.rope.is_some()) << 1)
                | (u8::from(prologue.rope_first) << 2)
                | (u8::from(prologue.keeps) << 3),
        );
        if let Some(eps) = prologue.norm_eps {
            out.extend_from_slice(&eps.to_le_bytes());
        }
        if let Some(r) = prologue.rope {
            rope(out, r);
        }
    }
    if let Some(back) = surface.rope_pullback {
        out.push(u8::from(back.query) | (u8::from(back.key) << 1));
        rope(out, back.rope);
    }
}

/// Decodes what `encode_attention_extensions` encodes into `surface`, and the splits and packed heads: each present only
/// where it differs from a v4 plan's.
fn decode_attention_extensions(cur: &mut PlanCursor<'_>, q_dtype: MmaDType, surface: &mut AttentionSurface) -> Result<(u32, u32), XlaError> {
    let wire = |what: &str, v: u8| XlaError::Wire(format!("unknown attention {what} {v}"));
    let present = cur.read_u8()?;
    if present == 0 {
        return Err(wire("extensions", present));
    }
    surface.highest = present & 64 != 0;
    surface.split_grads = present & 128 != 0;
    if present & 1 != 0 {
        let v = cur.read_u8()?;
        // Bits 0-3 the cache's rows, pages and partials; 4 its codes, 5 and 7 their kind (`e4m3`, `e5m2`, else `int8`)
        // and 6 their scales.
        if v & 160 == 160 || v & 16 == 0 && v & 224 != 0 {
            return Err(wire("cache", v));
        }
        surface.cache = Some(KeyCache {
            sources: v & 1 != 0,
            pages: if v & 2 != 0 { Some(Pages { size: cur.read_u32()?, head_major: v & 4 != 0 }) } else { None },
            partials: v & 8 != 0,
            codes: (v & 16 != 0).then_some(Codes {
                kind: match v & 160 {
                    32 => CodeKind::E4m3,
                    128 => CodeKind::E5m2,
                    _ => CodeKind::S8,
                },
                scales: if v & 64 != 0 { CodeScales::Block32 } else { CodeScales::Token },
            }),
        });
    }
    let tiles = if present & 2 != 0 {
        let (kv_splits, packed_heads) = (cur.read_u32()?, cur.read_u32()?);
        if kv_splits == 1 && packed_heads == 1 {
            return Err(XlaError::Wire("non-canonical attention plan: splits and packed heads of a v4 plan".into()));
        }
        (kv_splits, packed_heads)
    } else {
        (1, 1)
    };
    if present & 4 != 0 {
        let v = cur.read_u8()?;
        if !(1..=4).contains(&(v & 15)) {
            return Err(wire("gate", v));
        }
        let act = [GateAct::Sigmoid, GateAct::Silu, GateAct::Softplus, GateAct::Softplus2][usize::from(v & 15) - 1];
        let dtype = decode_gate_dtype_bits((v >> 6) & 3, legacy_gate_dtype_for_mma(q_dtype))?;
        surface.gate = Some(Gate { act, per_head: v & 16 != 0, keeps_ungated: v & 32 != 0, scale: cur.read_u32()?, dtype });
    }
    let rope = |cur: &mut PlanCursor<'_>| -> Result<Rope, XlaError> {
        let v = cur.read_u8()?;
        if v >> 3 != 0 {
            return Err(wire("rope", v));
        }
        Ok(Rope { interleaved: v & 1 != 0, trailing: v & 2 != 0, rows: v & 4 != 0, rotary_dim: cur.read_u32()? })
    };
    if present & 8 != 0 {
        let v = cur.read_u8()?;
        if v >> 4 != 0 {
            return Err(wire("query prologue", v));
        }
        surface.query_prologue = Some(QueryPrologue {
            norm_eps: if v & 1 != 0 { Some(cur.read_u32()?) } else { None },
            rope: if v & 2 != 0 { Some(rope(cur)?) } else { None },
            rope_first: v & 4 != 0,
            keeps: v & 8 != 0,
        });
    }
    if present & 16 != 0 {
        let v = cur.read_u8()?;
        if v >> 2 != 0 {
            return Err(wire("rope pullback", v));
        }
        surface.rope_pullback = Some(RopePullback { query: v & 1 != 0, key: v & 2 != 0, rope: rope(cur)? });
    }
    surface.deterministic = present & 32 != 0;
    Ok(tiles)
}

/// Decodes what `encode_attention_surface` encodes, and whether the plan's extensions follow it; its cache is the
/// extensions'.
fn decode_attention_surface(cur: &mut PlanCursor<'_>) -> Result<(AttentionSurface, bool), XlaError> {
    let wire = |what: &str, v: u8| XlaError::Wire(format!("unknown attention {what} {v}"));
    let layout = match cur.read_u8()? {
        0 => AttentionLayout::Bhsd,
        1 => AttentionLayout::Bshd,
        v => return Err(wire("layout", v)),
    };
    let heads = cur.read_u32()?;
    let (spans, key_id_heads) = match cur.read_u8()? {
        0 => (None, None),
        v if v & 1 == 1 => {
            let ids = v & 2 != 0;
            let axis = match v >> 3 {
                0 => None,
                1 if ids => Some(1),
                2 if ids => Some(heads),
                _ => return Err(wire("key ID axis", v)),
            };
            (Some(KeySpans { runs: cur.read_u32()?, ids, bits: v & 4 != 0 }), axis)
        }
        v => return Err(wire("spans", v)),
    };
    let start = cur.read_u8()?;
    let extended = start & 0x80 != 0;
    let (sinks, carried) = match start & 0x3f {
        0 => (None, None),
        1 => (Some(Sinks::Head), None),
        2 => (Some(Sinks::Query), None),
        3 => (None, Some(Carried { values: false })),
        4 => (None, Some(Carried { values: true })),
        v @ 5..=8 => (
            Some(if v < 7 { Sinks::Head } else { Sinks::Query }),
            Some(Carried { values: (v - 5) % 2 == 1 }),
        ),
        v => return Err(wire("starting state", v)),
    };
    let flags = cur.read_u8()?;
    let form = cur.read_u8()?;
    let axes = if form == 0 { 0 } else { cur.read_u8()? };
    if form != 4 && axes >> 4 != 0 {
        return Err(wire("bias axes", axes));
    }
    let (rows, heads_own) = (axes & 1 != 0, axes & 2 != 0);
    let bias = match form {
        0 => None,
        1 => Some(Bias::Key { rows, heads: heads_own }),
        2 => Some(Bias::Dense { rows, heads: heads_own }),
        3 => Some(Bias::Separable),
        4 => {
            let width = cur.read_u32()?;
            let bb = rime_ptx::codegen::attention::BandBias::decode_axes(axes, width)
                .map_err(|bad| wire("bias axes", bad))?;
            Some(bb.into_bias())
        }
        v => return Err(wire("bias", v)),
    };
    let dropout = if flags & 32 != 0 {
        let places = cur.read_u8()?;
        if places >> 2 != 0 {
            return Err(wire("dropout places", places));
        }
        let (keep_above, scale) = (cur.read_u32()?, cur.read_u32()?);
        if !f32::from_bits(scale).is_finite() {
            return Err(XlaError::Wire("attention dropout weight must be finite f32".into()));
        }
        Some(Dropout { keep_above, scale, queries: places & 1 != 0, keys: places & 2 != 0 })
    } else {
        None
    };
    let rounds = match cur.read_u32()? {
        0 => None,
        bound => Some(Rounds { bound }),
    };
    Ok((AttentionSurface {
        layout,
        heads,
        spans,
        key_id_heads,
        sinks,
        carried,
        cache: None,
        values_in_key: flags & 1 != 0,
        accurate: flags & 2 != 0,
        dq_only: flags & 4 != 0,
        bias,
        bias_grads: flags & 8 != 0,
        fill: flags & 16 != 0,
        dropout,
        query_scales: flags & 64 != 0,
        key_scales: flags & 128 != 0,
        rounds,
        output_only: start & 0x40 != 0,
        ..AttentionSurface::default()
    }, extended))
}

pub use crate::schema::{COMPOSITE_ATTENTION, COMPOSITE_REDUCTION};

/// Returns whether `composite_name` belongs to the Stage 4 reduction/attention/recurrence family.
pub fn is_stage4_family_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name).is_some_and(|s| {
        matches!(
            s.family,
            crate::schema::CompositeFamily::Reduction
                | crate::schema::CompositeFamily::AttentionPrefill
                | crate::schema::CompositeFamily::AttentionDecodeQsa
                | crate::schema::CompositeFamily::RecurrenceStep
        )
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage4FamilyPlan {
    Reduction {
        target_sm: TargetSm,
        kind: ReductionKind,
        io_dtype: ReductionIoDType,
        epilogue: ReductionEpilogue,
        has_weight: bool,
        has_bias: bool,
        has_residual: bool,
        accurate: bool,
        uses_pdl: bool,
        threads_per_block: u32,
        row_width_hint: u32,
        param_f32_bits: u32,
    },
    Attention {
        target_sm: TargetSm,
        direction: AttentionDirection,
        dtype: MmaDType,
        block_q: u32,
        block_kv: u32,
        head_dim: u32,
        value_dim: u32,
        surface: AttentionSurface,
        stages: u32,
        cluster_ctas: u32,
        allow_nonportable_cluster: bool,
        uses_cta_group_2: bool,
        uses_pdl: bool,
        mask: AttentionMask,
        softcap: bool,
        gqa_ratio: u32,
        swizzle: SwizzleMode,
        scale_log2e_bits: u32,
        softcap_val_bits: Option<u32>,
        /// The hidden keys' logit where `surface.fill`.
        fill_bits: Option<u32>,
        /// The parts a forward splits its keys into (`AttentionCodegenSpec::kv_splits`).
        kv_splits: u32,
        /// The query heads a tile packs (`AttentionCodegenSpec::packed_heads`).
        packed_heads: u32,
        /// Independent `(block_q, block_kv, stages)` for Pass 0 (`BackwardDq`) of a two-pass backward.
        dq_tile: Option<(u32, u32, u32)>,
    },
}

struct PlannedFamilyAbi {
    formal_abi: FormalKernelAbi,
    ptx_version: (u32, u32),
    attention_launch: Option<AttentionLaunchPlan>,
}

enum Stage4FamilySpec {
    Reduction(ReductionSpec),
    Attention(Box<AttentionCodegenSpec>),
}

impl Stage4FamilyPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self {
            Self::Reduction { .. } => COMPOSITE_REDUCTION,
            Self::Attention { .. } => COMPOSITE_ATTENTION,
        }
    }

    pub const fn target_sm(&self) -> TargetSm {
        match self {
            Self::Reduction { target_sm, .. } | Self::Attention { target_sm, .. } => *target_sm,
        }
    }

    pub const fn uses_pdl(&self) -> bool {
        match self {
            Self::Reduction { uses_pdl, .. } | Self::Attention { uses_pdl, .. } => *uses_pdl,
        }
    }

    fn scalar_f32_bits(&self) -> Vec<u32> {
        match self {
            Self::Reduction { param_f32_bits, .. } => vec![*param_f32_bits],
            Self::Attention {
                scale_log2e_bits,
                softcap_val_bits,
                fill_bits,
                ..
            } => {
                let mut v = vec![*scale_log2e_bits];
                v.extend(*softcap_val_bits);
                v.extend(*fill_bits);
                v
            }
        }
    }

    fn canonical_symbol(&self, encoded_plan: &[u8]) -> String {
        let mut dw = DigestWriter::new(b"rime.xla.stage4_family_sym.v1");
        dw.write_bytes(encoded_plan);
        let hex = to_hex(&dw.finalize().0);
        let prefix = match self {
            Self::Reduction { .. } => "rime_s4_red",
            Self::Attention { surface: AttentionSurface { delta: true, .. }, .. } => "rime_s4_attn_delta",
            Self::Attention {
                direction: AttentionDirection::Forward,
                ..
            } => "rime_s4_attn_fwd",
            Self::Attention {
                direction: AttentionDirection::BackwardDkvDq,
                ..
            } => "rime_s4_attn_bwd",
            Self::Attention {
                direction: AttentionDirection::BackwardDq,
                ..
            } => "rime_s4_attn_dq",
        };
        format!("{prefix}_{}", &hex[..12])
    }

    fn spec(&self, encoded_plan: &[u8]) -> Stage4FamilySpec {
        match *self {
            Self::Reduction {
                target_sm,
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                ..
            } => Stage4FamilySpec::Reduction(ReductionSpec {
                target_sm,
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
            }),
            Self::Attention {
                target_sm,
                direction,
                dtype,
                block_q,
                block_kv,
                head_dim,
                value_dim,
                surface,
                stages,
                cluster_ctas,
                allow_nonportable_cluster,
                uses_cta_group_2,
                uses_pdl,
                mask,
                softcap,
                gqa_ratio,
                swizzle,
                kv_splits,
                packed_heads,
                ..
            } => Stage4FamilySpec::Attention(Box::new(AttentionCodegenSpec {
                symbol: self.canonical_symbol(encoded_plan),
                target_sm,
                direction,
                dtype,
                block_q,
                block_kv,
                head_dim,
                value_dim,
                stages,
                cluster_ctas,
                allow_nonportable_cluster,
                uses_cta_group_2,
                uses_pdl,
                mask,
                softcap,
                gqa_ratio,
                swizzle,
                surface,
                kv_splits,
                packed_heads,
            })),
        }
    }

    fn plan_abi(
        &self,
        encoded_plan: &[u8],
        device: &DeviceTarget,
    ) -> Result<PlannedFamilyAbi, EmitError<String>> {
        let facts = device_facts(self.target_sm(), device.smem_per_block_optin, device.sm_count)
            .map_err(EmitError::Plan)?;
        match self.spec(encoded_plan) {
            Stage4FamilySpec::Reduction(s) => {
                let planned = plan_reduction_kernel_with_facts(s, facts)
                    .map_err(|reason| EmitError::Plan(format!("{reason:?}")))?;
                Ok(PlannedFamilyAbi {
                    formal_abi: planned.formal_abi,
                    ptx_version: planned.isa_plan.ptx_version,
                    attention_launch: None,
                })
            }
            Stage4FamilySpec::Attention(s) => {
                let planned = plan_attention_with_facts(&s, facts).map_err(emit_reason)?;
                let launch = planned.to_launch_plan();
                Ok(PlannedFamilyAbi {
                    formal_abi: planned.formal_abi,
                    ptx_version: planned.isa_plan.ptx_version,
                    attention_launch: Some(launch),
                })
            }
        }
    }

    fn emit_kernel(
        &self,
        encoded_plan: &[u8],
        device: &DeviceTarget,
    ) -> Result<GeneratedKernel, EmitError<String>> {
        let facts = device_facts(self.target_sm(), device.smem_per_block_optin, device.sm_count)
            .map_err(EmitError::Plan)?;
        match self.spec(encoded_plan) {
            Stage4FamilySpec::Reduction(s) => {
                emit_reduction_kernel_with_facts(s, facts).map_err(emit_reason)
            }
            Stage4FamilySpec::Attention(s) => {
                emit_attention_ptx_with_facts(&s, facts).map_err(emit_reason)
            }
        }
    }

    fn attention_spec(&self, encoded_plan: &[u8]) -> Option<AttentionCodegenSpec> {
        match self.spec(encoded_plan) {
            Stage4FamilySpec::Attention(spec) => Some(*spec),
            _ => None,
        }
    }

    /// Whether the plan lowers through multi-launch `attention_launches` (two-pass backward, gathered bias,
    /// or precomputed per-row sparse `output_only` support).
    fn uses_attention_launches(&self) -> bool {
        matches!(
            self,
            Self::Attention { direction: AttentionDirection::BackwardDkvDq, surface, mask, .. }
                if two_passes(surface) || surface.needs_precomputed_support(*mask)
        )
    }

    /// The backward pass kernels, each with the call's results it writes.
    fn attention_passes(&self, encoded_plan: &[u8], facts: NvidiaTargetFacts) -> Result<Passes, EmitError<String>> {
        let spec = self
            .attention_spec(encoded_plan)
            .ok_or_else(|| EmitError::Internal("Stage4FamilyPlan::Attention spec missing".into()))?;
        let bias = bias_results(&spec);
        if !two_passes(&spec.surface) {
            let results = if spec.surface.dq_only {
                std::iter::once(0).chain(bias).collect()
            } else {
                [0, 1, 2].into_iter().chain(bias).collect()
            };
            return Ok(vec![(spec, results)]);
        }
        let dq_tile = match *self {
            Self::Attention { dq_tile, .. } => dq_tile,
            _ => None,
        };
        let keys = !spec.surface.dq_only || spec.surface.bias_grads;
        // Pass 0 (`BackwardDq`) never writes gathered bias gradients (only Pass 1 `BackwardDkvDq` writes scratch),
        // so clear `bias_grads` on `dq_surface` whenever gathered to avoid sizing scratch off `dq_tile.block_kv`.
        let dq_gathers = spec.surface.gathers_bias_grads();
        let dq_surface = AttentionSurface {
            dq_only: false,
            bias_grads: spec.surface.bias_grads && !dq_gathers,
            gqa_splits: 0,
            ..spec.surface
        };
        let queries = if let Some((dq_bq, dq_bkv, dq_st)) = dq_tile {
            let q_spec = AttentionCodegenSpec {
                symbol: format!("{}_dq", spec.symbol),
                direction: AttentionDirection::BackwardDq,
                block_q: dq_bq,
                block_kv: dq_bkv,
                stages: dq_st,
                cluster_ctas: 1,
                uses_cta_group_2: false,
                surface: dq_surface,
                ..spec.clone()
            };
            plan_attention_with_facts(&q_spec, facts).map_err(emit_reason)?;
            q_spec
        } else {
            // Only derive a wider (128, 64) dQ tile when falling back from a 2-pass plan without a stored `dq_tile`;
            // a single-pass `dQ`-only launch (`!keys`) already carries its exact planned `(block_q, block_kv, stages)`.
            let tile_order: &[(u32, u32)] = if keys
                && matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                && !spec.surface.split_grads
                && spec.head_dim <= 256
                && spec.value_dim <= 256
                && (spec.block_q != 128 || spec.block_kv != 64)
            {
                &[(128, 64), (spec.block_q, spec.block_kv)]
            } else {
                &[(spec.block_q, spec.block_kv)]
            };
            let max_stages = if keys { spec.stages.max(2) } else { spec.stages };
            let mut found = None;
            'search: for &(block_q, block_kv) in tile_order {
                for stages in (1..=max_stages).rev() {
                    let q_spec = AttentionCodegenSpec {
                        symbol: format!("{}_dq", spec.symbol),
                        direction: AttentionDirection::BackwardDq,
                        block_q,
                        block_kv,
                        stages,
                        cluster_ctas: 1,
                        uses_cta_group_2: false,
                        surface: dq_surface,
                        ..spec.clone()
                    };
                    match plan_attention_with_facts(&q_spec, facts) {
                        Ok(_) => {
                            found = Some(q_spec);
                            break 'search;
                        }
                        Err(EmitError::Plan(_)) => {}
                        Err(internal) => return Err(emit_reason(internal)),
                    }
                }
            }
            found.ok_or_else(|| {
                EmitError::Plan(format!(
                    "the pass of the queries' gradient holds no stage of {} keys beside {} queries",
                    spec.block_kv, spec.block_q
                ))
            })?
        };
        let dq_results = if dq_gathers {
            vec![0]
        } else {
            std::iter::once(0).chain(bias.clone()).collect()
        };
        let mut passes = vec![(queries, dq_results)];
        if keys {
            let key_results = if spec.surface.dq_only {
                bias.collect()
            } else {
                [1, 2].into_iter().chain(bias).collect()
            };
            passes.push((spec, key_results));
        }
        Ok(passes)
    }

    /// The launches of a multi-launch backward over `operands`: optional precomputed `RowSupport` prep scan,
    /// backward pass(es), and optional `GatheredBias` reduction sum after them.
    fn attention_launches(
        &self,
        encoded_plan: &[u8],
        facts: NvidiaTargetFacts,
        operands: &[TensorDesc],
    ) -> Result<(Passes, Option<GatheredBias>, Option<RowSupport>), EmitError<String>> {
        let mut passes = self.attention_passes(encoded_plan, facts)?;
        let Some((spec, _)) = passes.last() else {
            return Err(EmitError::Internal("a backward of two passes of no pass".into()));
        };
        let support = row_support(spec, operands)?;
        let gathered = gathered_bias(spec, operands)?;
        if support.is_some() {
            for (pass_spec, _) in &mut passes {
                pass_spec.surface.precomputed_support = true;
            }
        }
        if let Some(gathered) = &gathered {
            // Its passes add into the scratch, not into the gradient's storage, which the sum alone takes.
            for (_, results) in &mut passes {
                results.retain(|result| *result != gathered.result);
            }
        }
        Ok((passes, gathered, support))
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(MAGIC_STAGE4_FAMILIES_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm().as_u16().to_le_bytes());
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        match *self {
            Self::Reduction {
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                param_f32_bits,
                ..
            } => {
                out.push(TAG_REDUCTION);
                out.push(kind.wire_tag());
                out.push(io_dtype.wire_tag());
                out.push(epilogue.wire_tag());
                out.push(pack_flags_u8(&[has_weight, has_bias, has_residual, accurate, uses_pdl]));
                push_u32(&mut out, threads_per_block);
                push_u32(&mut out, row_width_hint);
                push_u32(&mut out, param_f32_bits);
            }
            Self::Attention {
                direction,
                dtype,
                block_q,
                block_kv,
                head_dim,
                stages,
                cluster_ctas,
                allow_nonportable_cluster,
                uses_cta_group_2,
                uses_pdl,
                mask,
                softcap,
                gqa_ratio,
                swizzle,
                scale_log2e_bits,
                softcap_val_bits,
                fill_bits,
                value_dim,
                surface,
                kv_splits,
                packed_heads,
                dq_tile,
                ..
            } => {
                out.push(TAG_ATTENTION);
                out.push(match direction {
                    AttentionDirection::Forward => if surface.persistent_batch_ctas > 0 {
                        7
                    } else if surface.narrow_output {
                        5
                    } else {
                        0
                    },
                    // A delta call's form after the backward's: 2 of f32 `O`, 3 of the walk's products, 6 of narrow `O`.
                    AttentionDirection::BackwardDkvDq => if surface.delta && !surface.delta_products && surface.narrow_output {
                        6
                    } else {
                        1 + u8::from(surface.delta) + u8::from(surface.delta_products)
                    },
                    AttentionDirection::BackwardDq => 4,
                });
                out.push(dtype.wire_tag());
                let (mask_tag, win_size) = attention_mask_to_wire(mask);
                out.push(mask_tag);
                out.push(swizzle.wire_tag());
                out.push(pack_flags_u8(&[
                    allow_nonportable_cluster,
                    uses_cta_group_2,
                    uses_pdl,
                    softcap,
                    surface.separate_dq,
                    dq_tile.is_some(),
                    surface.batch_on_x,
                    surface.gqa_splits > 1,
                ]));
                push_u32(&mut out, block_q);
                push_u32(&mut out, block_kv);
                push_u32(&mut out, head_dim);
                push_u32(&mut out, stages);
                push_u32(&mut out, cluster_ctas);
                push_u32(&mut out, win_size);
                push_u32(&mut out, gqa_ratio);
                push_u32(&mut out, scale_log2e_bits);
                if let Some(sc) = softcap_val_bits {
                    push_u32(&mut out, sc);
                }
                push_u32(&mut out, value_dim);
                let extended = attention_extended(&surface, kv_splits, packed_heads);
                encode_attention_surface(&mut out, surface, extended);
                if let Some(fill) = fill_bits {
                    push_u32(&mut out, fill);
                }
                if extended {
                    encode_attention_extensions(&mut out, dtype, &surface, kv_splits, packed_heads);
                }
                if let Some((dq_bq, dq_bkv, dq_st)) = dq_tile {
                    push_u32(&mut out, dq_bq);
                    push_u32(&mut out, dq_bkv);
                    push_u32(&mut out, dq_st);
                }
                if surface.gqa_splits > 1 {
                    push_u32(&mut out, surface.gqa_splits);
                }
                if surface.persistent_batch_ctas > 0 {
                    push_u32(&mut out, surface.persistent_batch_ctas);
                }
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_FAMILIES_PLAN, "Stage4FamilyPlan")?;
        let target_sm: TargetSm = cur.read_wire()?;
        let tag = cur.read_u8()?;
        let plan = match tag {
            TAG_REDUCTION => {
                let kind: ReductionKind = cur.read_wire()?;
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let epilogue: ReductionEpilogue = cur.read_wire()?;
                let flags = cur.read_flags_u8(5, "Reduction")?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let param_f32_bits = cur.read_u32()?;
                validate_reduction_param_bits(kind, param_f32_bits).map_err(XlaError::Wire)?;
                Self::Reduction {
                    target_sm,
                    kind,
                    io_dtype,
                    epilogue,
                    has_weight: (flags & 1) != 0,
                    has_bias: (flags & (1 << 1)) != 0,
                    has_residual: (flags & (1 << 2)) != 0,
                    accurate: (flags & (1 << 3)) != 0,
                    uses_pdl: (flags & (1 << 4)) != 0,
                    threads_per_block,
                    row_width_hint,
                    param_f32_bits,
                }
            }
            TAG_ATTENTION => {
                let (direction, delta, delta_products, narrow_output, has_persistent_batch) = match cur.read_u8()? {
                    0 => (AttentionDirection::Forward, false, false, false, false),
                    1 => (AttentionDirection::BackwardDkvDq, false, false, false, false),
                    2 => (AttentionDirection::BackwardDkvDq, true, false, false, false),
                    3 => (AttentionDirection::BackwardDkvDq, true, true, false, false),
                    4 => (AttentionDirection::BackwardDq, false, false, false, false),
                    5 => (AttentionDirection::Forward, false, false, true, false),
                    6 => (AttentionDirection::BackwardDkvDq, true, false, true, false),
                    7 => (AttentionDirection::Forward, false, false, false, true),
                    v => return Err(XlaError::Wire(format!("unknown AttentionDirection {v}"))),
                };
                let dtype: MmaDType = cur.read_wire()?;
                if narrow_output && !matches!(dtype, MmaDType::Bf16 | MmaDType::F16) {
                    return Err(XlaError::Wire(
                        "Attention narrow_output is only valid for BF16/F16 forward or output-delta plans".into(),
                    ));
                }
                let mask_tag = cur.read_u8()?;
                let swizzle: SwizzleMode = cur.read_wire()?;
                let flags = cur.read_flags_u8(8, "Attention")?;
                let separate_dq = (flags & (1 << 4)) != 0;
                let has_dq_tile = (flags & (1 << 5)) != 0;
                let batch_on_x = (flags & (1 << 6)) != 0;
                let has_gqa_splits = (flags & (1 << 7)) != 0;
                if separate_dq && (direction != AttentionDirection::BackwardDkvDq || delta) {
                    return Err(XlaError::Wire(
                        "Attention separate_dq is only valid on non-delta BackwardDkvDq plans".into(),
                    ));
                }
                if has_gqa_splits && (direction != AttentionDirection::BackwardDkvDq || delta) {
                    return Err(XlaError::Wire(
                        "Attention gqa_splits is only valid on non-delta BackwardDkvDq plans".into(),
                    ));
                }
                if batch_on_x && direction != AttentionDirection::Forward {
                    return Err(XlaError::Wire(
                        "Attention batch_on_x is only valid on Forward cache decode plans".into(),
                    ));
                }
                let uses_cta_group_2 = (flags & (1 << 1)) != 0;
                let block_q = cur.read_u32()?;
                let block_kv = cur.read_u32()?;
                let head_dim = cur.read_u32()?;
                let stages = cur.read_u32()?;
                let cluster_ctas = cur.read_u32()?;
                if direction != AttentionDirection::Forward
                    && cluster_ctas > 1
                    && !(direction == AttentionDirection::BackwardDkvDq && uses_cta_group_2 && cluster_ctas == 2)
                {
                    return Err(XlaError::Wire(
                        "Attention backward only supports cluster_ctas=2 with uses_cta_group_2=true".into(),
                    ));
                }
                let win_size = cur.read_u32()?;
                let gqa_ratio = cur.read_u32()?;
                let scale_log2e_bits = cur.read_u32()?;
                let mask = attention_mask_from_wire(mask_tag, win_size)?;
                let softcap = (flags & (1 << 3)) != 0;
                let softcap_val_bits = if softcap { Some(cur.read_u32()?) } else { None };
                validate_attention_scale_softcap_bits(scale_log2e_bits, softcap, softcap_val_bits)?;
                let value_dim = cur.read_u32()?;
                let (mut surface, extended) = decode_attention_surface(&mut cur)?;
                surface.delta = delta;
                surface.delta_products = delta_products;
                let fill_bits = if surface.fill { Some(cur.read_u32()?) } else { None };
                if fill_bits.is_some_and(|bits| !f32::from_bits(bits).is_finite()) {
                    return Err(XlaError::Wire("Attention fill must be finite f32".into()));
                }
                let (kv_splits, packed_heads) =
                    if extended { decode_attention_extensions(&mut cur, dtype, &mut surface)? } else { (1, 1) };
                if batch_on_x && surface.cache.is_none() {
                    return Err(XlaError::Wire(
                        "Attention batch_on_x requires a cache decode surface".into(),
                    ));
                }
                if narrow_output && surface.cache.is_some() {
                    return Err(XlaError::Wire(
                        "Attention narrow_output is only valid on non-cache prefill forward or output-delta plans".into(),
                    ));
                }
                surface.narrow_output = narrow_output;
                surface.separate_dq = separate_dq;
                surface.batch_on_x = batch_on_x;
                let dq_tile = if has_dq_tile {
                    if direction != AttentionDirection::BackwardDkvDq || !two_passes(&surface) {
                        return Err(XlaError::Wire(
                            "Attention dq_tile is only valid on two-pass BackwardDkvDq plans".into(),
                        ));
                    }
                    let (dq_bq, dq_bkv, dq_st) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
                    if dq_bq == 0 || dq_bkv == 0 || dq_st == 0 {
                        return Err(XlaError::Wire("Attention dq_tile extents must be positive".into()));
                    }
                    Some((dq_bq, dq_bkv, dq_st))
                } else {
                    None
                };
                if has_gqa_splits {
                    let splits = cur.read_u32()?;
                    if splits <= 1
                        || surface.deterministic
                        || surface.bias_grads
                        || surface.dq_only
                        || gqa_ratio == 0
                        || !gqa_ratio.is_multiple_of(splits)
                    {
                        return Err(XlaError::Wire(format!(
                            "invalid Attention gqa_splits={splits} for gqa_ratio={gqa_ratio}"
                        )));
                    }
                    surface.gqa_splits = splits;
                }
                if has_persistent_batch {
                    let ctas = cur.read_u32()?;
                    if ctas == 0 || ctas > CUDA_MAX_GRID_YZ || surface.cache.is_none() || batch_on_x {
                        return Err(XlaError::Wire(format!(
                            "invalid Attention persistent_batch_ctas={ctas}"
                        )));
                    }
                    surface.persistent_batch_ctas = ctas;
                }
                Self::Attention {
                    target_sm,
                    direction,
                    dtype,
                    block_q,
                    block_kv,
                    head_dim,
                    value_dim,
                    surface,
                    stages,
                    cluster_ctas,
                    allow_nonportable_cluster: (flags & 1) != 0,
                    uses_cta_group_2: (flags & (1 << 1)) != 0,
                    uses_pdl: (flags & (1 << 2)) != 0,
                    mask,
                    softcap,
                    gqa_ratio,
                    swizzle,
                    scale_log2e_bits,
                    softcap_val_bits,
                    fill_bits,
                    kv_splits,
                    packed_heads,
                    dq_tile,
                }
            }
            v => return Err(XlaError::Wire(format!("unknown Stage4FamilyPlan tag {v}"))),
        };
        cur.finish()?;
        Ok(plan)
    }
}

fn build_family_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<(Stage4FamilyPlan, Option<f64>), String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let plan = match req.composite_name.as_str() {
        COMPOSITE_REDUCTION => {
            let Some(io_dtype) = req.operands.first().and_then(|t| wire_dtype_to_io_dtype(t.dtype))
            else {
                return Ok(Err("unsupported operand 0 dtype for rime.reduction".into()));
            };
            let kind = match attrs.take_req_str("kind")? {
                "rmsnorm" => ReductionKind::RmsNorm,
                "layernorm" => ReductionKind::LayerNorm,
                "softmax" | "row_softmax" => ReductionKind::RowSoftmax,
                "rowsum" | "row_sum" => ReductionKind::RowSum,
                "rowmax" | "row_max" => ReductionKind::RowMax,
                other => return Ok(Err(format!("unsupported reduction kind {other:?}"))),
            };
            let epilogue = match attrs.take_str("epilogue")? {
                None | Some("plain") => ReductionEpilogue::Plain,
                Some("silu_gate") => ReductionEpilogue::SiluGate,
                Some("fp8_e4m3") | Some("row_quantize_fp8_e4m3") => {
                    ReductionEpilogue::RowQuantizeFp8E4M3
                }
                Some(other) => return Ok(Err(format!("unsupported reduction epilogue {other:?}"))),
            };
            let default_weight = matches!(kind, ReductionKind::RmsNorm | ReductionKind::LayerNorm);
            let has_weight = attrs.take_bool("has_weight", default_weight)?;
            let has_bias = attrs.take_bool("has_bias", false)?;
            let has_residual = attrs.take_bool("has_residual", false)?;
            let accurate = attrs.take_bool("accurate", false)?;
            let threads_per_block = attrs.take_u32("threads_per_block", 256)?;
            let explicit_hint = attrs.take_u32("row_width_hint", 0)?;
            let row_width_hint = if explicit_hint > 0 {
                explicit_hint
            } else {
                req.operands
                    .first()
                    .and_then(|t| t.dims.last().copied())
                    .map(|c| c.min(u64::from(u32::MAX)) as u32)
                    .unwrap_or(0)
            };
            let param_f32 = match kind {
                ReductionKind::RmsNorm | ReductionKind::LayerNorm => attrs.take_req_f32("eps")?,
                ReductionKind::RowSoftmax => attrs.take_req_f32("scale")?,
                ReductionKind::RowSum | ReductionKind::RowMax => 0.0f32,
            };
            let param_f32_bits = param_f32.to_bits();
            validate_reduction_param_bits(kind, param_f32_bits).map_err(|detail| {
                XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail,
                }
            })?;
            Stage4FamilyPlan::Reduction {
                target_sm,
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                param_f32_bits,
            }
        }
        COMPOSITE_ATTENTION => {
            let Some(dtype) = req.operands.first().and_then(|t| wire_dtype_to_mma_dtype(t.dtype))
            else {
                return Ok(Err("unsupported operand 0 dtype for rime.attention".into()));
            };
            // `delta`: the backward's `D` pre-pass, planned as the backward it serves.
            let (direction, delta) = match attrs.take_req_str("direction")? {
                "forward" | "fwd" => (AttentionDirection::Forward, false),
                "backward" | "bwd" => (AttentionDirection::BackwardDkvDq, false),
                "delta" => (AttentionDirection::BackwardDkvDq, true),
                other => return Ok(Err(format!("unsupported attention direction {other:?}"))),
            };
            // A delta call's form: of `O` or of the walk's products (`AttentionSurface::delta_products`), where stated.
            let products_asked = match (delta, attrs.take_str("delta_form")?) {
                (_, None) => None,
                (true, Some("output")) => Some(false),
                (true, Some("products")) => Some(true),
                (true, Some(other)) => return Ok(Err(format!("unsupported attention delta_form {other:?}"))),
                (false, Some(_)) => return Ok(Err("delta_form describes a delta call".into())),
            };

            let mask = match parse_attention_mask_attr(&mut attrs, &req.composite_name)? {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let req_block_q = attrs.take_u32("block_q", 0)?;
            let req_block_kv = attrs.take_u32("block_kv", 0)?;
            let req_head_dim = attrs.take_u32("head_dim", 0)?;
            let req_stages = attrs.take_u32("stages", 0)?;
            let cluster_pinned = attrs.contains("cluster_ctas") || attrs.contains("uses_cta_group_2");
            let mut cluster_ctas = attrs.take_u32("cluster_ctas", 1)?;
            let allow_nonportable_cluster = attrs.take_bool("allow_nonportable_cluster", false)?;
            let mut uses_cta_group_2 = attrs.take_bool("uses_cta_group_2", false)?;
            let req_gqa_ratio = attrs.take_u32("gqa_ratio", 0)?;
            let req_swizzle = match attrs.take_str("swizzle")? {
                None => None,
                Some(s) => match parse_swizzle_str(s) {
                    Ok(sw) => Some(sw),
                    Err(msg) => return Ok(Err(msg)),
                },
            };
            let (softcap, scale_log2e_bits, softcap_val_bits) =
                parse_attention_scale_softcap_attrs(&mut attrs, &req.composite_name)?;
            let ParsedSurface { surface, bias: bias_form, fill } = match parse_attention_surface(&mut attrs, direction)? {
                Ok(parsed) => parsed,
                Err(reason) => return Ok(Err(reason)),
            };
            let req_value_dim = attrs.take_u32("value_dim", 0)?;
            let output_only = attrs.take_bool("output_only", false)?;
            let req_output_dtype = attrs.take_str("output_dtype")?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let q_wire_dtype = req.operands.first().map(|t| t.dtype);
            let narrow_output = match (direction, req_output_dtype) {
                (AttentionDirection::Forward, Some("f32")) => false,
                (AttentionDirection::Forward, Some("bf16")) => {
                    if q_wire_dtype != Some(Dtype::Bf16) {
                        return Ok(Err("rime.attention output_dtype=\"bf16\" requires BF16 queries".into()));
                    }
                    true
                }
                (AttentionDirection::Forward, Some("f16")) => {
                    if q_wire_dtype != Some(Dtype::F16) {
                        return Ok(Err("rime.attention output_dtype=\"f16\" requires F16 queries".into()));
                    }
                    true
                }
                (AttentionDirection::Forward, Some(other)) => {
                    return Ok(Err(format!("unsupported rime.attention output_dtype {other:?}: \"f32\", \"bf16\" or \"f16\"")));
                }
                (_, Some(_)) => {
                    return Ok(Err("rime.attention output_dtype is only valid for forward".into()));
                }
                (AttentionDirection::Forward, None) => {
                    matches!(q_wire_dtype, Some(Dtype::Bf16 | Dtype::F16))
                        && req.results.first().is_some_and(|r| Some(r.dtype) == q_wire_dtype)
                }
                (_, None) => false,
            };
            if direction != AttentionDirection::Forward
                && cluster_ctas > 1
                && !(direction == AttentionDirection::BackwardDkvDq && uses_cta_group_2 && cluster_ctas == 2)
            {
                return Ok(Err(
                    "Attention backward only supports cluster_ctas=2 with uses_cta_group_2=true".into(),
                ));
            }
            // A delta call makes `D` alone, on the backward's layout (`AttentionSurface::delta`): from `O`, or by the walk's
            // products (`delta_form`), a dropout's form.
            let delta_products = match (products_asked, surface.dropout.is_some()) {
                (None, dropout) => delta && dropout,
                (Some(false), true) => return Ok(Err("a dropout's D takes its draws, which only the walk's products see: delta_form products".into())),
                (Some(products), _) => products,
            };
            let surface = AttentionSurface { delta, delta_products, output_only, dq_only: surface.dq_only || delta, narrow_output, ..surface };
            let shape = match attention_shape(&req.operands, &surface, bias_form, direction, req_value_dim) {
                Ok(shape) => shape,
                Err(reason) => return Ok(Err(reason)),
            };
            let AttentionShape { bh_q, bh_kv, seq_q, seq_kv, head_dim: q_head_dim, value_dim, heads, key_id_heads, bias, gate, query_prologue, rope_pullback } = shape;
            // A backward's output gradient in fp32 beside 16-bit operands (`AttentionSurface::split_grads`) and
            // output-form delta's `O` operand position are both derived from `operand_layout`.
            let op_layout = operand_layout(&surface, direction, (0, false));
            let split_grads = direction == AttentionDirection::BackwardDkvDq
                && passes_take(dtype)
                && req.operands.get(op_layout.grads_at).is_some_and(|t| t.dtype == Dtype::F32);
            let narrow_output = narrow_output
                || (delta
                    && !delta_products
                    && matches!(q_wire_dtype, Some(Dtype::Bf16 | Dtype::F16))
                    && req.operands.get(op_layout.delta_o_at).is_some_and(|t| Some(t.dtype) == q_wire_dtype));
            let surface = AttentionSurface { heads, key_id_heads, bias, gate, query_prologue, rope_pullback, split_grads, narrow_output, ..surface };
            // A fill walks every key, whatever the static mask hides.
            let walk_mask = if surface.fill { AttentionMask::Full } else { mask };
            let fill_bits = fill.map(f32::to_bits);
            let head_dim = if req_head_dim > 0 {
                if req_head_dim != q_head_dim {
                    return Ok(Err(format!(
                        "rime.attention head_dim={req_head_dim} does not match the queries' width ({q_head_dim})"
                    )));
                }
                req_head_dim
            } else {
                q_head_dim
            };
            let gqa_ratio = if req_gqa_ratio > 0 {
                if bh_kv.checked_mul(req_gqa_ratio) != Some(bh_q) {
                    return Ok(Err(format!(
                        "rime.attention gqa_ratio={req_gqa_ratio} disagrees with Q/KV batch-heads ({bh_q}/{bh_kv})"
                    )));
                }
                req_gqa_ratio
            } else if bh_q.is_multiple_of(bh_kv) {
                bh_q / bh_kv
            } else {
                return Ok(Err(format!(
                    "rime.attention Q batch-heads {bh_q} not divisible by KV batch-heads {bh_kv}"
                )));
            };

            let make_admit_spec = |symbol: &str,
                                   (bq, bkv, st): (u32, u32, u32),
                                   (cl, cg2): (u32, bool),
                                   sw: SwizzleMode,
                                   surf: AttentionSurface,
                                   pk: u32| {
                AttentionCodegenSpec {
                    symbol: symbol.into(), target_sm, direction, dtype,
                    block_q: bq, block_kv: bkv, head_dim, value_dim, stages: st,
                    cluster_ctas: cl, allow_nonportable_cluster, uses_cta_group_2: cg2, uses_pdl,
                    mask, softcap, gqa_ratio, swizzle: sw, surface: surf, kv_splits: 1, packed_heads: pk,
                }
            };
            let mut surface = surface;
            let mut dq_tile: Option<(u32, u32, u32)> = None;
            let mut packed_heads = 1u32;
            let sparse_packed_eligible = |pass_dir: AttentionDirection, pass_surface: &AttentionSurface, family: NvidiaIsaFamily| -> u32 {
                if pass_surface.spans.is_some_and(|s| s.bits)
                    && !pass_surface.key_id_heads.is_some_and(|n| n > 1)
                    && pass_surface.layout == AttentionLayout::Bshd
                    && gqa_ratio > 1
                    && matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                    && (pass_dir == AttentionDirection::Forward || two_passes(pass_surface))
                {
                    gqa_ratio
                } else {
                    1
                }
            };
            let mut ranked_packed_resolved = false;
            let (block_q, block_kv, stages, swizzle) = if cluster_ctas == 1 && !uses_cta_group_2 {
                if let (Some(sw), false) = (
                    req_swizzle,
                    req_block_q == 0
                        || req_block_kv == 0
                        || req_stages == 0
                        || (direction == AttentionDirection::BackwardDkvDq
                            && (two_passes(&surface) || caller_two_passes(&surface))),
                ) {
                    (req_block_q, req_block_kv, req_stages, sw)
                } else {
                    let facts = match device_facts(
                        target_sm,
                        req.target.smem_per_block_optin,
                        req.target.sm_count,
                    ) {
                        Ok(f) => f,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    // The planner checks the grid's rows as `batch * heads`. Flattened `[BH, S, D]` factors
                    // `BH_q = BH_kv * gqa_ratio` as `batch = BH_kv`, `num_q_heads = gqa_ratio`, `num_kv_heads = 1`,
                    // so forward (`BH_q`) and backward (`BH_kv`) rows stay exact; `[B, S, H, D]` launches its batch
                    // rows on the grid's rows and its heads on the third axis, which takes them whole.
                    let (plan_batch, plan_q_heads, grid_z) = match surface.layout {
                        AttentionLayout::Bhsd => (bh_kv, gqa_ratio, (1, 1)),
                        AttentionLayout::Bshd => (bh_q / heads, 1, (heads, heads / gqa_ratio)),
                    };
                    if surface.layout == AttentionLayout::Bshd && heads > CUDA_MAX_GRID_YZ {
                        return Ok(Err(format!("rime.attention {heads} heads exceed the grid's {CUDA_MAX_GRID_YZ}")));
                    }
                    let make_plan_req = |pass_dir: AttentionDirection, pass_surface: AttentionSurface, pass_makes: BackwardMakes, pinned: bool| {
                        prefill_attention_plan_req(
                            (pass_dir, dtype, walk_mask, softcap, uses_pdl),
                            (plan_batch, plan_q_heads, seq_q, seq_kv, head_dim, value_dim),
                            if pinned { (req_block_q, req_block_kv, req_stages) } else { (0, 0, 0) },
                            pass_surface,
                            pass_makes,
                        )
                    };
                    let bwd_split_cands = |pass_dir: AttentionDirection, pass_surface: AttentionSurface, pass_makes: BackwardMakes, pinned: bool, pass_req: &AttentionPlanRequest| {
                        let mut split_cands = vec![1u32];
                        let can_split_gqa = pass_dir == AttentionDirection::BackwardDkvDq
                            && pass_makes.key_grads
                            && !pass_surface.delta
                            && !pass_surface.deterministic
                            && !pass_surface.bias_grads
                            && gqa_ratio > 1
                            && (!pinned || (req_block_q == 0 && req_block_kv == 0 && req_stages == 0));
                        if can_split_gqa {
                            let kv_axis = if pass_surface.layout == AttentionLayout::Bshd {
                                u64::from(pass_surface.heads / gqa_ratio)
                            } else {
                                u64::from(pass_req.batch) * u64::from(pass_req.num_kv_heads)
                            };
                            for s in 2..=gqa_ratio {
                                if gqa_ratio.is_multiple_of(s) && kv_axis.saturating_mul(u64::from(s)) <= 65535 {
                                    split_cands.push(s);
                                }
                            }
                        }
                        split_cands
                    };
                    let score_bwd_candidate = |r: &AttentionPlanRequest, p: &AttentionLaunchPlan, cost_surface: AttentionCostSurface| {
                        if rime_ptx::codegen::cost::attention_uses_analytic_ranking(
                            r.kind,
                            products_facts(facts, dtype).family,
                            cost_surface.has_spans,
                        ) {
                            attention_analytic_seconds_with_grid(r, p, grid_z, cost_surface, &facts)
                        } else {
                            attention_plan_seconds_with_surface(r, p, grid_z, cost_surface, &facts)
                        }
                    };
                    let bw_family = products_facts(facts, dtype).family;
                    let rank_pass = |pass_dir: AttentionDirection, pass_surface: AttentionSurface, pass_makes: BackwardMakes, pinned: bool, packed_cand: u32| {
                        let pass_req = make_plan_req(pass_dir, pass_surface, pass_makes, pinned);
                        let split_cands = if packed_cand > 1 {
                            vec![1u32]
                        } else {
                            bwd_split_cands(pass_dir, pass_surface, pass_makes, pinned, &pass_req)
                        };
                        let admit_for = |cand_surface: AttentionSurface| {
                            move |plan: &AttentionLaunchPlan| {
                                let spec = AttentionCodegenSpec {
                                    symbol: "rime_attn_admit".into(),
                                    target_sm,
                                    direction: pass_dir,
                                    dtype,
                                    block_q: plan.block_q,
                                    block_kv: plan.block_kv,
                                    head_dim,
                                    value_dim,
                                    stages: plan.stages,
                                    cluster_ctas,
                                    allow_nonportable_cluster,
                                    uses_cta_group_2,
                                    uses_pdl,
                                    mask,
                                    softcap,
                                    gqa_ratio,
                                    swizzle: req_swizzle.unwrap_or(plan.swizzle),
                                    surface: cand_surface,
                                    kv_splits: 1,
                                    packed_heads: packed_cand,
                                };
                                plan_attention_with_facts(&spec, facts).map(|_| ())
                            }
                        };
                        let cost_surface_of = |s: &AttentionSurface, splits: u32| {
                            AttentionCostSurface::from_surface(s, dtype, splits).with_packed_heads(packed_cand)
                        };
                        if split_cands.len() == 1 {
                            let cost_surface = cost_surface_of(&pass_surface, 1);
                            return cheapest_attention_request_with_surface_admit(
                                pass_req,
                                grid_z,
                                cost_surface,
                                &facts,
                                admit_for(pass_surface),
                            )
                            .map(|(req_ok, plan_ok)| (0u32, req_ok, plan_ok));
                        }
                        let mut best: Option<(f64, u32, AttentionPlanRequest, AttentionLaunchPlan)> = None;
                        let mut first_err: Option<EmitError<AttentionPlanError>> = None;
                        for s in split_cands {
                            let cand_surface = AttentionSurface {
                                gqa_splits: if s > 1 { s } else { 0 },
                                ..pass_surface
                            };
                            let cost_surface = cost_surface_of(&cand_surface, s);
                            match cheapest_attention_request_with_surface_admit(
                                pass_req,
                                grid_z,
                                cost_surface,
                                &facts,
                                admit_for(cand_surface),
                            ) {
                                Ok((req_ok, plan_ok)) => {
                                    let secs = match score_bwd_candidate(&req_ok, &plan_ok, cost_surface) {
                                        Ok(Some(secs)) => secs,
                                        Ok(None) => {
                                            if first_err.is_none() {
                                                first_err = Some(EmitError::Plan(AttentionPlanError::TileUnsupportedOnFamily));
                                            }
                                            continue;
                                        }
                                        Err(err) => {
                                            if first_err.is_none() {
                                                first_err = Some(EmitError::Plan(err));
                                            }
                                            continue;
                                        }
                                    };
                                    if best.as_ref().is_none_or(|&(best_s, _, _, _)| secs < best_s) {
                                        best = Some((secs, if s > 1 { s } else { 0 }, req_ok, plan_ok));
                                    }
                                }
                                Err(EmitError::Internal(msg)) => return Err(EmitError::Internal(msg)),
                                Err(err) => {
                                    if first_err.is_none() {
                                        first_err = Some(err);
                                    }
                                }
                            }
                        }
                        match best {
                            Some((_, splits, req_ok, plan_ok)) => Ok((splits, req_ok, plan_ok)),
                            None => Err(first_err.unwrap_or(EmitError::Plan(AttentionPlanError::TileUnsupportedOnFamily))),
                        }
                    };
                    let stationary_dq_makes = BackwardMakes {
                        key_grads: false,
                        query_grads: true,
                        bias_grads: surface.bias_grads && !surface.gathers_bias_grads(),
                        delta_of_output: false,
                        adds_query_grads: false,
                        ordered_band: false,
                    };
                    // A backward makes what its surface asks (the queries' gradient alone, or a delta call's `D` by either form).
                    let makes = match direction {
                        AttentionDirection::Forward => GRADIENTS_MADE,
                        AttentionDirection::BackwardDkvDq => BackwardMakes {
                            key_grads: !surface.dq_only,
                            query_grads: !surface.delta,
                            bias_grads: surface.bias_grads,
                            delta_of_output: surface.delta && !surface.delta_products,
                            adds_query_grads: !surface.delta && !two_passes(&surface),
                            ordered_band: surface.orders_band_grads(),
                        },
                        AttentionDirection::BackwardDq => stationary_dq_makes,
                    };
                    let two_pass_key_makes = |pass_surface: AttentionSurface| BackwardMakes {
                        key_grads: !pass_surface.dq_only,
                        query_grads: false,
                        bias_grads: pass_surface.bias_grads,
                        delta_of_output: false,
                        adds_query_grads: false,
                        ordered_band: pass_surface.orders_band_grads(),
                    };
                    let can_compete_two_pass = direction == AttentionDirection::BackwardDkvDq
                        && !surface.delta
                        && !two_passes(&surface)
                        && req_block_q == 0
                        && req_block_kv == 0
                        && req_stages == 0;
                    let try_rank = |res| match res {
                        Ok(p) => Ok(Ok(p)),
                        Err(EmitError::Plan(err)) => Ok(Err(err)),
                        Err(internal) => Err(emission_failure(COMPOSITE_ATTENTION, emit_reason(internal))),
                    };
                    type RankedPass = (u32, u32, AttentionPlanRequest, AttentionLaunchPlan);
                    type RankedTwoPass = (u32, u32, Option<(u32, u32, u32)>, AttentionLaunchPlan);
                    let rank_pass_sparse = |pass_dir: AttentionDirection, pass_surface: AttentionSurface, pass_makes: BackwardMakes, pinned: bool|
                        -> Result<Result<RankedPass, AttentionPlanError>, XlaError>
                    {
                        let pk = sparse_packed_eligible(pass_dir, &pass_surface, bw_family);
                        if pk > 1
                            && let Ok((splits, req_ok, plan_ok)) =
                                try_rank(rank_pass(pass_dir, pass_surface, pass_makes, pinned, pk))?
                        {
                            return Ok(Ok((pk, splits, req_ok, plan_ok)));
                        }
                        Ok(try_rank(rank_pass(pass_dir, pass_surface, pass_makes, pinned, 1))?
                            .map(|(splits, req_ok, plan_ok)| (1, splits, req_ok, plan_ok)))
                    };
                    let rank_two_pass_pair = |pass_surface: AttentionSurface, pinned: bool|
                        -> Result<Result<RankedTwoPass, AttentionPlanError>, XlaError>
                    {
                        let surface_dq = AttentionSurface {
                            dq_only: false,
                            bias_grads: pass_surface.bias_grads && !pass_surface.gathers_bias_grads(),
                            gqa_splits: 0,
                            ..pass_surface
                        };
                        let needs_key_walk = !pass_surface.dq_only || pass_surface.bias_grads;
                        let pk_try = sparse_packed_eligible(AttentionDirection::BackwardDkvDq, &pass_surface, bw_family);
                        let pk_buf = [pk_try, 1];
                        let pks = if pk_try > 1 { &pk_buf[..] } else { &pk_buf[1..] };
                        let mut last_err = AttentionPlanError::TileUnsupportedOnFamily;
                        for &pk in pks {
                            let dq_surf = if pk > 1 { AttentionSurface { gqa_splits: 0, ..surface_dq } } else { surface_dq };
                            let plan_dq = match try_rank(rank_pass(
                                AttentionDirection::BackwardDq,
                                dq_surf,
                                stationary_dq_makes,
                                pinned,
                                pk,
                            ))? {
                                Ok((_, _, p)) => p,
                                Err(err) => {
                                    last_err = err;
                                    continue;
                                }
                            };
                            if !needs_key_walk {
                                return Ok(Ok((pk, 0, None, plan_dq)));
                            }
                            let dkv_surf = if pk > 1 { AttentionSurface { gqa_splits: 0, ..pass_surface } } else { pass_surface };
                            match try_rank(rank_pass(
                                AttentionDirection::BackwardDkvDq,
                                dkv_surf,
                                two_pass_key_makes(dkv_surf),
                                pinned,
                                pk,
                            ))? {
                                Ok((dkv_splits, _, plan_dkv)) => {
                                    return Ok(Ok((
                                        pk,
                                        dkv_splits,
                                        Some((plan_dq.block_q, plan_dq.block_kv, plan_dq.stages)),
                                        plan_dkv,
                                    )));
                                }
                                Err(err) => last_err = err,
                            }
                        }
                        Ok(Err(last_err))
                    };
                    ranked_packed_resolved = true;
                    // Rank only the actual required passes: Pass 0 (`BackwardDq`) always honors caller pins and
                    // persists its admitted `dq_tile` whenever a key walk (`!dq_only || bias_grads`) follows;
                    // `dq_only && bias_grads` runs bias-only Pass 1 without `dK`/`dV`/`dQ` stores.
                    let final_plan = if direction == AttentionDirection::BackwardDkvDq && two_passes(&surface) {
                        match rank_two_pass_pair(surface, true)? {
                            Ok((pk, dkv_splits, dq_t, plan)) => {
                                packed_heads = pk;
                                surface.gqa_splits = if pk > 1 { 0 } else { dkv_splits };
                                dq_tile = dq_t;
                                plan
                            }
                            Err(err) => {
                                return Ok(Err(format!("Stage 4 prefill attention planner declined: {err:?}")));
                            }
                        }
                    } else if can_compete_two_pass {
                        // R10 + Blackwell pair competition: rank 1-CTA one-pass, 1-CTA two-pass, and
                        // Blackwell `cta_group::2` 128x128 single-pass backward on the same CM02 price
                        // (propagating fatal internal errors) so the fastest legal schedule wins.
                        let one_res = try_rank(rank_pass(direction, surface, makes, true, 1))?;
                        let surface_two = AttentionSurface { separate_dq: true, ..surface };
                        let surface_dq = AttentionSurface {
                            dq_only: false,
                            bias_grads: surface_two.bias_grads && !surface_two.gathers_bias_grads(),
                            gqa_splits: 0,
                            ..surface_two
                        };
                        let needs_key_walk = !surface.dq_only || surface.bias_grads;
                        let rank_bw_pair = |tag: &str,
                                            surf: AttentionSurface,
                                            pass_makes: BackwardMakes,
                                            bq: u32,
                                            stages_list: &[u32],
                                            packed_cand: u32|
                         -> Result<Option<(f64, u32, AttentionLaunchPlan)>, XlaError> {
                            if cluster_pinned
                                || !matches!(bw_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                            {
                                return Ok(None);
                            }
                            let base_req = make_plan_req(direction, surf, pass_makes, false);
                            let splits = if packed_cand > 1 {
                                vec![1u32]
                            } else {
                                bwd_split_cands(direction, surf, pass_makes, false, &base_req)
                            };
                            let swz = req_swizzle.unwrap_or(SwizzleMode::B128);
                            let mut best_p: Option<(f64, u32, AttentionLaunchPlan)> = None;
                            for &st in stages_list {
                                for &s in &splits {
                                    let cand_surface = AttentionSurface {
                                        gqa_splits: if s > 1 { s } else { 0 },
                                        ..surf
                                    };
                                    let cand_spec = make_admit_spec(
                                        tag, (bq, 128, st), (2, true), swz, cand_surface, packed_cand,
                                    );
                                    let planned = match plan_attention_with_facts(&cand_spec, facts) {
                                        Ok(p) => p,
                                        Err(EmitError::Plan(_)) => continue,
                                        Err(internal) => {
                                            return Err(emission_failure(COMPOSITE_ATTENTION, emit_reason(internal)));
                                        }
                                    };
                                    let pair_plan = planned.to_launch_plan();
                                    let pair_req = AttentionPlanRequest {
                                        requested_block_q: pair_plan.block_q,
                                        requested_block_kv: pair_plan.block_kv,
                                        requested_stages: pair_plan.stages,
                                        ..base_req
                                    };
                                    let cost_surface = AttentionCostSurface::from_surface(&cand_surface, dtype, s)
                                        .with_packed_heads(packed_cand);
                                    if let Ok(Some(secs)) = score_bwd_candidate(&pair_req, &pair_plan, cost_surface)
                                        && best_p.as_ref().is_none_or(|&(best_s, _, _)| secs < best_s)
                                    {
                                        best_p = Some((secs, if s > 1 { s } else { 0 }, pair_plan));
                                    }
                                }
                            }
                            Ok(best_p)
                        };
                        let pair_res = rank_bw_pair("rime_attn_pair_bwd_admit", surface, makes, 128, &[2, 1], 1)?;
                        enum BwdWinner {
                            OnePass { splits: u32, plan: AttentionLaunchPlan },
                            TwoPass { packed: u32, dq: AttentionLaunchPlan, dkv: Option<(u32, AttentionLaunchPlan, bool)> },
                            BlackwellPair { splits: u32, plan: AttentionLaunchPlan },
                        }
                        let base_surface = AttentionCostSurface::from_surface(&surface, dtype, 1);
                        let quote_secs = |label: &str, r: &AttentionPlanRequest, p: &AttentionLaunchPlan, splits: u32, pk: u32| -> Result<f64, String> {
                            let surf = AttentionCostSurface { gqa_splits: splits.max(1), ..base_surface }.with_packed_heads(pk);
                            match score_bwd_candidate(r, p, surf) {
                                Ok(Some(secs)) => Ok(secs),
                                Ok(None) => Err(format!("Stage 4 prefill attention planner declined: unpriced {label}")),
                                Err(err) => Err(format!("Stage 4 prefill attention planner declined: {err:?}")),
                            }
                        };
                        let mut best: Option<(f64, BwdWinner)> = None;
                        let mut decline_reason: Option<String> = None;
                        match one_res {
                            Ok((one_splits, req_one, plan_one)) => match quote_secs("one-pass backward", &req_one, &plan_one, one_splits, 1) {
                                Ok(t_one) => best = Some((t_one, BwdWinner::OnePass { splits: one_splits, plan: plan_one })),
                                Err(reason) => decline_reason = Some(reason),
                            },
                            Err(err) => decline_reason = Some(format!("Stage 4 prefill attention planner declined: {err:?}")),
                        }
                        let pk_two_try = sparse_packed_eligible(AttentionDirection::BackwardDkvDq, &surface_two, bw_family);
                        let two_pk_buf = [pk_two_try, 1];
                        let two_pks = if pk_two_try > 1 { &two_pk_buf[..] } else { &two_pk_buf[1..] };
                        for &pk in two_pks {
                            let dq_surf = if pk > 1 { AttentionSurface { gqa_splits: 0, ..surface_dq } } else { surface_dq };
                            let Ok((_, req_dq, plan_dq)) = try_rank(rank_pass(
                                AttentionDirection::BackwardDq,
                                dq_surf,
                                stationary_dq_makes,
                                false,
                                pk,
                            ))? else {
                                continue;
                            };
                            let dkv_surf = if pk > 1 { AttentionSurface { gqa_splits: 0, ..surface_two } } else { surface_two };
                            let dkv_res = if !needs_key_walk {
                                Ok(None)
                            } else {
                                try_rank(rank_pass(
                                    AttentionDirection::BackwardDkvDq,
                                    dkv_surf,
                                    two_pass_key_makes(dkv_surf),
                                    false,
                                    pk,
                                ))?
                                .map(Some)
                            };
                            let pk64_allowed = pk == 1
                                || (surface_two.spans.is_some_and(|s| s.bits && s.runs == 1 && !s.ids)
                                    && 64u32.is_multiple_of(pk)
                                    && (64 / pk) >= 2
                                    && (64 / pk).is_multiple_of(2));
                            let pk64_res = if needs_key_walk && pk64_allowed {
                                rank_bw_pair(
                                    "rime_attn_pk64_bwd_admit",
                                    dkv_surf,
                                    two_pass_key_makes(dkv_surf),
                                    64,
                                    &[3, 2],
                                    pk,
                                )?
                            } else {
                                None
                            };
                            match quote_secs("dQ pass", &req_dq, &plan_dq, 1, pk).and_then(|t_dq| {
                                let dkv_best = if !needs_key_walk {
                                    (0.0, None)
                                } else {
                                    let c1 = match &dkv_res {
                                        Ok(Some((dkv_splits, req_dkv, plan_dkv))) => {
                                            quote_secs("dKV pass", req_dkv, plan_dkv, *dkv_splits, pk)
                                                .map(|t| (t, (*dkv_splits, *plan_dkv, false)))
                                        }
                                        Ok(None) => Err("Stage 4 prefill attention planner declined: missing dKV pass".into()),
                                        Err(e) => Err(format!("Stage 4 prefill attention planner declined: {e:?}")),
                                    };
                                    match (c1, pk64_res) {
                                        (Ok((t1, w1)), Some((t2, s2, p2))) => {
                                            if t2 < t1 { (t2, Some((s2, p2, true))) } else { (t1, Some(w1)) }
                                        }
                                        (Ok((t1, w1)), None) => (t1, Some(w1)),
                                        (Err(_), Some((t2, s2, p2))) => (t2, Some((s2, p2, true))),
                                        (Err(e), None) => return Err(e),
                                    }
                                };
                                Ok((t_dq + dkv_best.0, dkv_best.1))
                            }) {
                                Ok((t_two, dkv_win)) => {
                                    if best.as_ref().is_none_or(|&(b, _)| t_two < b) {
                                        best = Some((t_two, BwdWinner::TwoPass { packed: pk, dq: plan_dq, dkv: dkv_win }));
                                    }
                                    break;
                                }
                                Err(reason) if decline_reason.is_none() => decline_reason = Some(reason),
                                Err(_) => {}
                            }
                        }
                        if let Some((t_pair, pair_splits, pair_plan)) = pair_res
                            && best.as_ref().is_none_or(|&(b, _)| t_pair < b)
                        {
                            best = Some((t_pair, BwdWinner::BlackwellPair { splits: pair_splits, plan: pair_plan }));
                        }
                        match best {
                            Some((_, BwdWinner::OnePass { splits, plan })) => {
                                surface.gqa_splits = splits;
                                plan
                            }
                            Some((_, BwdWinner::TwoPass { packed, dq, dkv })) => {
                                packed_heads = packed;
                                surface = surface_two;
                                if let Some((dkv_splits, plan_dkv, dkv_pair)) = dkv {
                                    surface.gqa_splits = if packed > 1 { 0 } else { dkv_splits };
                                    if dkv_pair {
                                        cluster_ctas = 2;
                                        uses_cta_group_2 = true;
                                    }
                                    dq_tile = Some((dq.block_q, dq.block_kv, dq.stages));
                                    plan_dkv
                                } else {
                                    dq
                                }
                            }
                            Some((_, BwdWinner::BlackwellPair { splits, plan })) => {
                                cluster_ctas = 2;
                                uses_cta_group_2 = true;
                                surface.gqa_splits = splits;
                                plan
                            }
                            None => {
                                return Ok(Err(decline_reason.unwrap_or_else(|| {
                                    "Stage 4 prefill attention planner declined: no legal backward plan".into()
                                })));
                            }
                        }
                    } else {
                        match rank_pass_sparse(direction, surface, makes, true)? {
                            Ok((win_pk, win_splits, req_1cta, plan_1cta)) => {
                                packed_heads = win_pk;
                                surface.gqa_splits = if win_pk > 1 { 0 } else { win_splits };
                                let mut winner = plan_1cta;
                                if direction == AttentionDirection::Forward
                                    && !cluster_pinned
                                    && req_block_q == 0
                                    && req_block_kv == 0
                                    && req_stages == 0
                                    && !surface.spans.is_some_and(|s| {
                                        s.bits && !surface.fill && surface.rounds.is_none() && surface.codes().is_none()
                                    })
                                    && matches!(bw_family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                                {
                                    // Compare 1-CTA vs 2-CTA Blackwell forward pairs using pure physics
                                    // (`attention_analytic_seconds_with_grid`), avoiding the 1-CTA GBDT
                                    // residual's out-of-distribution `smem_pressure ~ 0.99` penalty on
                                    // `225 KiB` `cta_group::2` `3K+2V` tiles.
                                    let win_cost_surface = AttentionCostSurface::from_surface(&surface, dtype, 1)
                                        .with_packed_heads(win_pk);
                                    let pair_cost_surface = AttentionCostSurface::from_surface(&surface, dtype, 1);
                                    let mut best_secs = attention_analytic_seconds_with_grid(
                                        &req_1cta,
                                        &winner,
                                        grid_z,
                                        win_cost_surface,
                                        &facts,
                                    )
                                    .ok()
                                    .flatten()
                                    .unwrap_or(f64::INFINITY);
                                    let tile_head = checked_tile_cols(dtype, head_dim).unwrap_or(head_dim);
                                    let pair_swizzle = req_swizzle.unwrap_or_else(|| {
                                        derive_gemm_swizzle(NvidiaIsaFamily::BlackwellTcgen05Tmem, dtype, tile_head)
                                    });
                                    for &(bq, bkv, st) in &[
                                        (512u32, 128u32, 4u32),
                                        (512, 128, 3),
                                        (512, 128, 2),
                                        (256, 128, 4),
                                        (256, 128, 3),
                                        (256, 128, 2),
                                        (256, 64, 4),
                                        (256, 64, 3),
                                        (256, 64, 2),
                                    ] {
                                        let cand_spec = make_admit_spec(
                                            "rime_attn_pair_fwd_admit",
                                            (bq, bkv, st),
                                            (2, true),
                                            pair_swizzle,
                                            surface,
                                            1,
                                        );
                                        let planned = match plan_attention_with_facts(&cand_spec, facts) {
                                            Ok(p) => p,
                                            Err(EmitError::Plan(_)) => continue,
                                            Err(internal) => {
                                                return Err(emission_failure(
                                                    COMPOSITE_ATTENTION,
                                                    emit_reason(internal),
                                                ));
                                            }
                                        };
                                        let pair_plan = planned.to_launch_plan();
                                        let pair_req = AttentionPlanRequest {
                                            requested_block_q: pair_plan.block_q,
                                            requested_block_kv: pair_plan.block_kv,
                                            requested_stages: pair_plan.stages,
                                            ..req_1cta
                                        };
                                        if let Ok(Some(secs)) = attention_analytic_seconds_with_grid(
                                            &pair_req,
                                            &pair_plan,
                                            grid_z,
                                            pair_cost_surface,
                                            &facts,
                                        ) && secs < best_secs
                                        {
                                            best_secs = secs;
                                            cluster_ctas = 2;
                                            uses_cta_group_2 = true;
                                            packed_heads = 1;
                                            winner = pair_plan;
                                        }
                                    }
                                }
                                winner
                            }
                            Err(err)
                                if direction == AttentionDirection::BackwardDkvDq
                                    && !surface.delta
                                    && surface.rope_pullback.is_some_and(|b| b.query) =>
                            {
                                // Pinned query-RoPE call whose one-pass tile crosses register chunks: fall back to
                                // two-pass `separate_dq` with the caller's pins.
                                let surface_two = AttentionSurface { separate_dq: true, ..surface };
                                match rank_two_pass_pair(surface_two, true)? {
                                    Ok((pk, dkv_splits, dq_t, plan)) => {
                                        packed_heads = pk;
                                        surface = AttentionSurface {
                                            gqa_splits: if pk > 1 { 0 } else { dkv_splits },
                                            ..surface_two
                                        };
                                        dq_tile = dq_t;
                                        plan
                                    }
                                    Err(_) => {
                                        return Ok(Err(format!("Stage 4 prefill attention planner declined: {err:?}")));
                                    }
                                }
                            }
                            Err(err) => {
                                return Ok(Err(format!("Stage 4 prefill attention planner declined: {err:?}")));
                            }
                        }
                    };
                    (
                        final_plan.block_q,
                        final_plan.block_kv,
                        final_plan.stages,
                        req_swizzle.unwrap_or(final_plan.swizzle),
                    )
                }
            } else {
                let is_bwd = direction != AttentionDirection::Forward;
                // The device as the products in the call's type take it (`products_facts`).
                let facts = match device_facts(
                    target_sm,
                    req.target.smem_per_block_optin,
                    req.target.sm_count,
                ) {
                    Ok(f) => products_facts(f, dtype),
                    Err(reason) => return Ok(Err(reason)),
                };
                let is_blackwell_dc =
                    matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
                if is_bwd && uses_cta_group_2 && !(is_blackwell_dc && direction == AttentionDirection::BackwardDkvDq && cluster_ctas == 2) {
                    return Ok(Err(
                        "Attention backward uses_cta_group_2 requires Blackwell BackwardDkvDq with cluster_ctas=2".into(),
                    ));
                }
                let cta_div = if is_blackwell_dc && uses_cta_group_2 {
                    2u32
                } else {
                    1u32
                };
                // The tiles take the heads as wide as whole steps of the products (`checked_tile_cols`), as the
                // planner's own tiles do; the spec keeps the heads' widths, its loads filling the columns past them.
                let (Some(tile_head), Some(tile_value)) =
                    (checked_tile_cols(dtype, head_dim), checked_tile_cols(dtype, value_dim))
                else {
                    return Ok(Err(format!("rime.attention heads {head_dim} and {value_dim} past u32 as whole tiles")));
                };
                let sw = req_swizzle
                    .unwrap_or_else(|| derive_gemm_swizzle(facts.family, dtype, tile_head));
                if req_block_q > 0 && req_block_kv > 0 && req_stages > 0 {
                    (req_block_q, req_block_kv, req_stages, sw)
                } else {
                    let stage_cands: &[u32] = if req_stages > 0 {
                        std::slice::from_ref(&req_stages)
                    } else {
                        &[2, 1]
                    };
                    let bq_cands: &[u32] = if req_block_q > 0 {
                        std::slice::from_ref(&req_block_q)
                    } else if is_blackwell_dc && uses_cta_group_2 {
                        if is_bwd { &[128] } else { &[256, 128] }
                    } else if is_blackwell_dc && !is_bwd {
                        &[256, 128, 64]
                    } else {
                        &[64]
                    };
                    let bkv_cands: &[u32] = if req_block_kv > 0 {
                        std::slice::from_ref(&req_block_kv)
                    } else if is_bwd {
                        if is_blackwell_dc && uses_cta_group_2 { &[128] } else { &[64] }
                    } else {
                        &[64, 32, 16]
                    };
                    let mut picked: Option<(u32, u32, u32)> = None;
                    'search: for &st in stage_cands {
                        for &bq in bq_cands {
                            for &bkv in bkv_cands {
                                if cluster_ctas > 1 {
                                    let grid_tiles = if is_bwd { seq_kv.div_ceil(bkv) } else { seq_q.div_ceil(bq) };
                                    let grid_x =
                                        u64::from(grid_tiles).saturating_mul(u64::from(cta_div));
                                    if !grid_x.is_multiple_of(u64::from(cluster_ctas)) {
                                        continue;
                                    }
                                }
                                if !bq.is_multiple_of(cta_div)
                                    || !bkv.is_multiple_of(cta_div)
                                    || !tile_head.is_multiple_of(cta_div)
                                    || !tile_value.is_multiple_of(cta_div)
                                {
                                    continue;
                                }
                                let local_q = bq / cta_div;
                                if validate_prefill_tiles(
                                    facts.family,
                                    is_bwd,
                                    dtype,
                                    local_q,
                                    bkv,
                                    tile_head,
                                    tile_value,
                                    uses_cta_group_2,
                                )
                                .is_err()
                                {
                                    continue;
                                }
                                if is_bwd && uses_cta_group_2 {
                                    let cand = make_admit_spec(
                                        "rime_attn_pair_bwd_admit",
                                        (bq, bkv, st),
                                        (cluster_ctas, uses_cta_group_2),
                                        sw,
                                        surface,
                                        1,
                                    );
                                    match plan_attention_with_facts(&cand, facts) {
                                        Ok(planned) => {
                                            picked = Some((bq, bkv, planned.to_launch_plan().stages));
                                            break 'search;
                                        }
                                        Err(EmitError::Plan(_)) => continue,
                                        Err(internal) => {
                                            return Err(emission_failure(COMPOSITE_ATTENTION, emit_reason(internal)));
                                        }
                                    }
                                }
                                // A delta of the output runs a kernel of its own (`output_delta_resources`).
                                let resources = if is_bwd && surface.delta && !surface.delta_products {
                                    output_delta_resources(facts.family, dtype, bq, bkv, tile_value, surface.split_grads, surface.accurate)
                                } else {
                                    derive_prefill_resources(PrefillTileConfig {
                                        family: facts.family,
                                        is_bwd,
                                        dtype,
                                        block_q: bq,
                                        block_kv: bkv,
                                        head_dim: tile_head,
                                        value_dim: tile_value,
                                        stages: st,
                                        cta_div,
                                        one_tile: output_over_scores(is_bwd, walk_mask, (bq, bkv), &surface),
                                        one_walk_tile: rime_ptx::codegen::attention::plan::walks_one_key_tile(
                                            is_bwd, walk_mask, bq, bkv,
                                        ),
                                        walks_keys: matches!(direction, AttentionDirection::BackwardDq),
                                        key_grads: !surface.dq_only,
                                        query_grads: !surface.delta,
                                        adds_query_grads: matches!(direction, AttentionDirection::BackwardDkvDq)
                                            && !surface.delta
                                            && !two_passes(&surface),
                                        keeps_probabilities: surface.keeps_probabilities(),
                                        staged_key_bytes: 0,
                                        values_in_key: surface.values_in_key,
                                        split_grads: surface.split_grads,
                                        ordered_band: surface.orders_band_grads(),
                                        max_smem_bytes: facts.max_smem_bytes,
                                    })
                                };
                                let Ok(res) = resources else {
                                    continue;
                                };
                                if res.smem_bytes <= facts.max_smem_bytes
                                    && res.tmem_columns <= facts.max_tmem_columns
                                    && res.threads_per_block <= facts.max_threads_per_block
                                {
                                    picked = Some((bq, bkv, st));
                                    break 'search;
                                }
                            }
                        }
                    }
                    let Some((bq, bkv, st)) = picked else {
                        return Ok(Err(format!(
                            "Stage 4 clustered prefill attention planner found no legal tiles within SMEM {} B for {target_sm}",
                            facts.max_smem_bytes
                        )));
                    };
                    (bq, bkv, st, sw)
                }
            };
            // Unranked caller-pinned paths (all 4 tile/swizzle attrs pinned or explicit cluster_ctas > 1)
            // still admit bitmask-sparse GQA packing via the same eligibility rule used during ranking.
            let paired_pk64_ok = direction == AttentionDirection::BackwardDkvDq
                && two_passes(&surface)
                && cluster_ctas == 2
                && uses_cta_group_2
                && block_q == 64
                && block_kv == 128;
            if !ranked_packed_resolved
                && ((cluster_ctas == 1 && !uses_cta_group_2) || paired_pk64_ok)
                && block_q >= gqa_ratio
                && block_q.is_multiple_of(gqa_ratio)
                && dq_tile.is_none_or(|(dq_bq, _, _)| dq_bq >= gqa_ratio && dq_bq.is_multiple_of(gqa_ratio))
                && let Ok(base_facts) =
                    device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count)
                && sparse_packed_eligible(direction, &surface, products_facts(base_facts, dtype).family) > 1
            {
                let packed_surface = if direction == AttentionDirection::BackwardDkvDq {
                    AttentionSurface { gqa_splits: 0, ..surface }
                } else {
                    surface
                };
                let cand = make_admit_spec(
                    "rime_attn_sparse_packed_admit",
                    (block_q, block_kv, stages),
                    (cluster_ctas, uses_cta_group_2),
                    swizzle,
                    packed_surface,
                    gqa_ratio,
                );
                let admit_spec = |spec: &AttentionCodegenSpec| match plan_attention_with_facts(spec, base_facts) {
                    Ok(_) => Ok(true),
                    Err(EmitError::Plan(_)) => Ok(false),
                    Err(internal) => Err(emission_failure(COMPOSITE_ATTENTION, emit_reason(internal))),
                };
                let dq_ok = if direction == AttentionDirection::BackwardDkvDq && two_passes(&surface) {
                    let (dq_bq, dq_bkv, dq_st) = dq_tile.unwrap_or((block_q, block_kv, stages));
                    let dq_cand = AttentionCodegenSpec {
                        symbol: "rime_attn_sparse_packed_dq_admit".into(),
                        direction: AttentionDirection::BackwardDq,
                        block_q: dq_bq,
                        block_kv: dq_bkv,
                        stages: dq_st,
                        cluster_ctas: 1,
                        uses_cta_group_2: false,
                        surface: AttentionSurface { dq_only: false, gqa_splits: 0, ..surface },
                        ..cand.clone()
                    };
                    admit_spec(&dq_cand)?
                } else {
                    true
                };
                if dq_ok && admit_spec(&cand)? {
                    packed_heads = gqa_ratio;
                    surface = packed_surface;
                }
            }
            return Ok(Ok((
                Stage4FamilyPlan::Attention {
                    target_sm,
                    direction,
                    dtype,
                    block_q,
                    block_kv,
                    head_dim,
                    value_dim,
                    surface,
                    stages,
                    cluster_ctas,
                    allow_nonportable_cluster,
                    uses_cta_group_2,
                    uses_pdl,
                    mask,
                    softcap,
                    gqa_ratio,
                    swizzle,
                    scale_log2e_bits,
                    softcap_val_bits,
                    fill_bits,
                    kv_splits: 1,
                    packed_heads,
                    dq_tile,
                },
                None,
            )));
        }
        name @ (crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT
        | crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_SPLIT_KV) => {
            return decode_on_forward(req, target_sm, &mut attrs, (name == crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT, uses_pdl));
        }
        other => return Ok(Err(format!("unsupported Stage 4 family composite {other:?}"))),
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok((plan, None)))
}

/// Whether a decode composite should try the FP32-accumulating vector decode planner (`RXA4`,
/// `stage4_attention.rs`) before tensor-core forward decode (`RXF4`), falling through to `RXF4`
/// whenever unsupported:
/// 1. Float32 decode explicitly requesting `"highest"` precision (24-bit IEEE FP32 vs 2-part TF32).
/// 2. Underfilled 16-bit decode (`seq_q * gqa_ratio < 4`) without an explicit tile override
///    (`requested_block_kv == 0`): a 64-row MMA tile wastes >=95% of its rows on zero padding
///    and quantizes `P` to 16-bit before `P @ V`, whereas vector decode streams K/V once via
///    `LDG.E.128` with full FP32 `P @ V` accumulation.
pub(crate) fn prefers_vector_decode(req: &RegionPlanRequest) -> bool {
    if !matches!(
        req.composite_name.as_str(),
        crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT
            | crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_SPLIT_KV
    ) {
        return false;
    }
    let Some(q) = req.operands.first().filter(|t| t.dims.len() == 4) else {
        return false;
    };
    if q.dtype == Dtype::F32
        && req
            .attrs
            .iter()
            .any(|(k, v)| k == "precision" && matches!(v, AttrValue::Str(s) if s == "highest"))
    {
        return true;
    }
    if !matches!(q.dtype, Dtype::Bf16 | Dtype::F16) {
        return false;
    }
    if req
        .attrs
        .iter()
        .any(|(k, v)| k == "requested_block_kv" && matches!(*v, AttrValue::I64(n) if n > 0))
    {
        return false;
    }
    // Vector decode loads relative band bias per key scalarly (`ld.global.u16`), whereas TC forward
    // decode streams aligned 64-bit chunks with zero warp divergence (`surface.rs`).
    if req
        .attrs
        .iter()
        .any(|(k, v)| k == "bias" && matches!(v, AttrValue::Str(s) if s == "band"))
    {
        return false;
    }
    let Some(k) = req.operands.get(1).filter(|t| t.dims.len() == 4) else {
        return false;
    };
    let head_major = req
        .attrs
        .iter()
        .any(|(k, v)| k == "kv_head_major_pages" && matches!(v, AttrValue::Bool(true)));
    let batch = q.dims[0];
    let h_q = q.dims[2];
    let h_kv = if head_major { k.dims[0] } else { k.dims[2] };
    let seq_q = q.dims[1];
    // Multi-wave Blackwell Datacenter (`sm_100a`/`sm_103a`) direct decode (`batch * h_kv >= sms`)
    // saturates HBM bandwidth via hardware 3D TMA on the TC forward route (`RXF4`) faster than
    // vector `LDG.E.128`. Resolve missing `sm_count == 0` through `stage4_bridge::device_facts`.
    if req.composite_name == crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT
        && let Some(target_sm) = req.target.to_target_sm()
        && matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a)
        && let Ok(facts) = crate::stage4_bridge::device_facts(
            target_sm,
            req.target.smem_per_block_optin,
            req.target.sm_count,
        )
        && batch.saturating_mul(h_kv) >= u64::from(facts.multiprocessors.max(1))
    {
        return false;
    }
    h_kv > 0 && h_q.is_multiple_of(h_kv) && seq_q.saturating_mul(h_q / h_kv) < 4
}

/// Whether a decode composite (`rime.attention_decode_direct` or `_split_kv`) decodes on the prefill forward, as
/// `derive_attention_plan` routes it (`decode_runs_on_forward`): where tensor cores take its queries' type and heads and a
/// tile of the forward fits the target. The vector kernels take the rest. A call the forward's reading refuses stays with
/// it where tensor cores take its type and heads (`tensor_cores_take_decode`), so that it names what it does not take.
pub(crate) fn decodes_on_forward(req: &RegionPlanRequest) -> bool {
    let direct = match req.composite_name.as_str() {
        crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT => true,
        crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_SPLIT_KV => false,
        _ => return false,
    };
    let call = check_plan_target(req).ok().and_then(|target_sm| {
        let mut attrs = AttrMap::build(&req.composite_name, &req.attrs).ok()?;
        let uses_pdl = attrs.take_bool("uses_pdl", false).ok()?;
        decode_forward_call(req, target_sm, &mut attrs, (direct, uses_pdl)).ok()?.ok()
    });
    if let Some(call) = call {
        let ratio = call.plan_req.num_q_heads / call.plan_req.num_kv_heads;
        return decode_runs_on_forward(call.plan_req, call.facts, ratio);
    }
    let head = |at: usize| req.operands.get(at).and_then(|t| t.dims.get(3)).and_then(|&d| u32::try_from(d).ok());
    // Values in the keys are their leading columns, no wider than the keys.
    let values_in_key = req.attrs.iter().any(|(key, value)| key == "values" && matches!(value, AttrValue::Str(s) if s == "key"));
    let (Some(dtype), Some(head_dim), Some(value_dim), Some(family)) = (
        req.operands.first().and_then(|t| wire_dtype_to_mma_dtype(t.dtype)),
        head(0),
        if values_in_key { head(0) } else { head(2) },
        check_plan_target(req).ok().and_then(|sm| isa_family_for(sm).ok()),
    ) else {
        return false;
    };
    tensor_cores_take_decode(products_family(family, dtype), dtype, head_dim, value_dim)
}

/// A decode composite as the prefill forward over a cache (`AttentionSurface::cache`): the queries `[B, T, Hq, D]`, the
/// cache's keys (a pool of pages `[P, page, Hkv, D]` or head-major `[Hkv, P, page, D]` with `page_size` and
/// `kv_head_major_pages`, else rows `[R, S, Hkv, D]`, `sources` choosing them), its values unless `values` is `"key"`
/// (`value_dim` of the keys' columns), the spans (`spans`, `runs`, `ids`, `bits`), `kv_lens` (`i32 [B]`), the table or
/// sources, the bias (`bias`: its terms, a band's `[B|1, Hq|1, T|1, width]` beside its origins `i32 [B|1, T]`) and,
/// direct, the sinks (`sinks`: `"head"` `[Hq]`, `"query"` `[B, T, Hq]`) and the carried state (`initial`), as
/// `rime.attention` takes them;
/// `requested_splits` on a split (`0` derives them), `requested_block_kv`, the scale, cap, mask, `accurate` and
/// `uses_pdl`. Direct, the output in the queries' type `[B, T, Hq, Dv]` and the LSE `[B, Hq, T]`; split, partials
/// `[B * Hq, T, splits, Dv]` and their LSEs `[B * Hq, T, splits]`, which `rime.attention_decode_merge` folds with the
/// sinks and carried state.
fn decode_on_forward(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    attrs: &mut AttrMap<'_>,
    (direct, uses_pdl): (bool, bool),
) -> Result<Result<(Stage4FamilyPlan, Option<f64>), String>, XlaError> {
    let name = req.composite_name.as_str();
    let call = match decode_forward_call(req, target_sm, attrs, (direct, uses_pdl))? {
        Ok(call) => call,
        Err(reason) => return Ok(Err(reason)),
    };
    let DecodeForwardCall { plan_req, facts, mut surface, mask, softcap, scale_log2e_bits, softcap_val_bits } = call;
    let persistent_surface = direct
        && supports_persistent_blackwell_decode_surface(&AttentionSurface { batch_on_x: false, ..surface });
    let cost_surface = AttentionCostSurface {
        narrow_output: direct,
        persistent_decode: persistent_surface,
        ..AttentionCostSurface::from_surface(&surface, plan_req.dtype, 1)
    };
    let plan = match cheapest_decode_attention_plan(plan_req, cost_surface, &facts) {
        Ok(plan) if plan.uses_tensor_core => plan,
        Ok(_) => return Ok(Err(format!("{name}: the planner put it on the vector kernels"))),
        Err(err) => return Ok(Err(format!("{name} planner declined: {err:?}"))),
    };
    let quoted_seconds = unwrap_attention_quote(attention_analytic_seconds_with_grid(
        &plan_req,
        &plan,
        (1, 1),
        cost_surface,
        &facts,
    ))?;
    let p_ctas = persistent_decode_batch_ctas(&plan_req, &plan, persistent_surface, &facts);
    if p_ctas > 0 {
        surface.batch_on_x = false;
        surface.persistent_batch_ctas = p_ctas;
    }
    Ok(Ok((
        Stage4FamilyPlan::Attention {
            target_sm,
            direction: AttentionDirection::Forward,
            dtype: plan_req.dtype,
            block_q: plan.block_q,
            block_kv: plan.block_kv,
            head_dim: plan_req.head_dim,
            value_dim: plan_req.value_dim,
            surface,
            stages: plan.stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: plan_req.uses_pdl,
            mask,
            softcap,
            gqa_ratio: plan.gqa_ratio,
            swizzle: plan.swizzle,
            scale_log2e_bits,
            softcap_val_bits,
            fill_bits: None,
            kv_splits: plan.kv_splits,
            packed_heads: plan.gqa_group_tile,
            dq_tile: None,
        },
        quoted_seconds,
    )))
}

/// A decode composite's call on the prefill forward (`decode_forward_call`): its plan's request and target, and what its
/// kernel takes beside them.
struct DecodeForwardCall {
    plan_req: AttentionPlanRequest,
    facts: NvidiaTargetFacts,
    surface: AttentionSurface,
    mask: AttentionMask,
    softcap: bool,
    scale_log2e_bits: u32,
    softcap_val_bits: Option<u32>,
}

/// Reads a decode composite as the prefill forward's call (`decode_on_forward`), its attributes taken from `attrs`.
fn decode_forward_call(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    attrs: &mut AttrMap<'_>,
    (direct, uses_pdl): (bool, bool),
) -> Result<Result<DecodeForwardCall, String>, XlaError> {
    let name = req.composite_name.as_str();
    let Some(dtype) = req.operands.first().and_then(|t| wire_dtype_to_mma_dtype(t.dtype)) else {
        return Ok(Err(format!("unsupported operand 0 dtype for {name}")));
    };
    let mask = match parse_attention_mask_attr(attrs, name)? {
        Ok(m) => m,
        Err(reason) => return Ok(Err(reason)),
    };
    let (softcap, scale_log2e_bits, softcap_val_bits) = parse_attention_scale_softcap_attrs(attrs, name)?;
    let page_size = attrs.take_u32("page_size", 0)?;
    let head_major = attrs.take_bool("kv_head_major_pages", false)?;
    let sources = attrs.take_bool("sources", false)?;
    let requested_block_kv = attrs.take_u32("requested_block_kv", 0)?;
    // A split call's count of parts, and the keys it plans them over (`seq_kv`, the cache's capacity where 0); each part's
    // keys follow at run time from the row's own.
    let (requested_splits, planned_keys) =
        if direct { (1, 0) } else { (attrs.take_u32("requested_splits", 0)?, attrs.take_u32("seq_kv", 0)?) };
    // A cache of codes (`codes`, its keys' and values' bytes `"s8"` on `u8`, `"e4m3"` or `"e5m2"`) and its scales (`kv_scales`,
    // `"token"` of `f32` or `"block32"` of `e8m0` bytes), the keys' then the values', after the table or sources.
    let codes = match (attrs.take_str("codes")?, attrs.take_str("kv_scales")?) {
        (None, None) => None,
        (Some(kind), Some(scales)) => {
            let kind = match kind {
                "s8" => CodeKind::S8,
                "e4m3" => CodeKind::E4m3,
                "e5m2" => CodeKind::E5m2,
                other => return Ok(Err(format!("{name} codes {other:?}: \"s8\", \"e4m3\" or \"e5m2\""))),
            };
            let scales = match scales {
                "token" => CodeScales::Token,
                "block32" => CodeScales::Block32,
                other => return Ok(Err(format!("{name} kv_scales {other:?}: \"token\" or \"block32\""))),
            };
            Some(Codes { kind, scales })
        }
        _ => return Ok(Err(format!("{name}: codes and kv_scales describe a cache of codes together"))),
    };
    let value_dim_attr = attrs.take_u32("value_dim", 0)?;
    // `has_sinks` spells `sinks="head"` as the vector kernels took it.
    let has_sinks = attrs.take_bool("has_sinks", false)?;
    let ParsedSurface { mut surface, bias, fill } = match parse_attention_surface(attrs, AttentionDirection::Forward)? {
        Ok(parsed) => parsed,
        Err(reason) => return Ok(Err(reason)),
    };
    match (has_sinks, surface.sinks) {
        (false, _) => {}
        (true, None) => surface.sinks = Some(Sinks::Head),
        (true, Some(_)) => return Ok(Err(format!("{name} takes has_sinks or sinks, not both"))),
    }
    if fill.is_some() || surface.dropout.is_some() || surface.quantized() || head_major && page_size == 0 || sources && page_size > 0 {
        return Ok(Err(format!("{name} takes no fill, dropout or scales, head-major pages without a page size, or sources with pages")));
    }
    if !direct && (surface.starts_with_state() || surface.gate.is_some()) {
        return Ok(Err(format!("{name}: a split call's sinks, carried state and gate go to its merge")));
    }
    if surface.gate.is_some_and(|gate| gate.keeps_ungated) || surface.query_prologue.is_some_and(|prologue| prologue.keeps) {
        return Ok(Err(format!("{name} keeps neither the ungated output nor its queries: a decode has no backward")));
    }
    let pages = (page_size > 0).then_some(Pages { size: page_size, head_major });
    let cache = KeyCache { pages, sources, partials: !direct, codes };
    let dims = |at: usize| -> Option<&[u64]> { req.operands.get(at).map(|t| t.dims.as_slice()) };
    let (Some(q), Some(k)) = (dims(0), dims(1)) else {
        return Ok(Err(format!("{name} takes the queries and the cache's keys")));
    };
    if q.len() != 4 || k.len() != 4 {
        return Ok(Err(format!("{name} takes rank-4 queries and keys")));
    }
    if let Err(reason) = validate_bshd_head_contract(name, u64::from(surface.heads), 0, q, None) {
        return Ok(Err(reason));
    }
    // Derive every decode operand offset from `schema::DecodeOperandLayout` so schema and both planners stay in lockstep.
    let op_layout = crate::schema::DecodeOperandLayout::resolve(decode_operand_flags(
        &surface,
        direct,
        (pages.is_some(), sources, codes.is_some()),
        (bias_terms(bias), bias == Some(BiasForm::Band)),
    ));
    let table_at = op_layout.table_at;
    let u32_of = |v: u64| u32::try_from(v).ok().filter(|&v| v > 0);
    let kv_heads_raw = if head_major { k[0] } else { k[2] };
    let capacity_raw = match pages {
        Some(pages) => match dims(table_at) {
            Some([_, max_pages]) => max_pages.checked_mul(u64::from(pages.size)),
            _ => return Ok(Err(format!("{name} takes a page table [B, pages] after the spans"))),
        },
        None => Some(k[1]),
    };
    let value_dim_raw = if surface.values_in_key {
        u64::from(value_dim_attr)
    } else {
        match dims(2) {
            Some(v) if v.len() == 4 => v[3],
            _ => return Ok(Err(format!("{name} takes rank-4 values"))),
        }
    };
    let (Some(batch), Some(seq_q), Some(heads), Some(head_dim), Some(kv_heads), Some(seq_kv), Some(value_dim)) = (
        u32_of(q[0]),
        u32_of(q[1]),
        u32_of(q[2]),
        u32_of(q[3]),
        u32_of(kv_heads_raw),
        capacity_raw.and_then(u32_of),
        u32_of(value_dim_raw),
    ) else {
        return Ok(Err(format!("{name} dimensions exceed u32 or are zero")));
    };
    if !heads.is_multiple_of(kv_heads) || surface.values_in_key && value_dim > head_dim {
        return Ok(Err(format!("{name}: {heads} query heads over {kv_heads} key heads, value_dim {value_dim} of {head_dim}")));
    }
    let capacity = seq_kv;
    let seq_kv = if planned_keys > 0 { planned_keys } else { seq_kv };
    // A gate of each head is one wide (with its own dtype, placed last before any query prologue); the query tables'
    // rows are each batch row's or one; a rotation of 0 channels is the head's.
    if req.operands.len() < op_layout.count && prologue_operands(&surface) > 0 {
        return Ok(Err(format!("{name} takes its query prologue's operands last")));
    }
    let gate = match surface.gate {
        None => None,
        Some(gate) => {
            let Some(gate_op) = req.operands.get(op_layout.gate_at) else {
                return Ok(Err(format!("{name} takes its gate operand after sinks and carried state")));
            };
            let Some(gate_dtype) = crate::stage4_bridge::wire_dtype_to_io_dtype(gate_op.dtype) else {
                return Ok(Err(format!("{name}: unsupported gate dtype {:?}", gate_op.dtype)));
            };
            Some(Gate { per_head: value_dim != 1 && gate_op.dims.last() == Some(&1), dtype: gate_dtype, ..gate })
        }
    };
    let tables_at = op_layout.prologue_at + usize::from(surface.query_prologue.is_some_and(|p| p.norm_eps.is_some()));
    let query_prologue = surface.query_prologue.map(|prologue| QueryPrologue {
        rope: prologue.rope.map(|rope| Rope {
            rotary_dim: if rope.rotary_dim == 0 { head_dim } else { rope.rotary_dim },
            rows: dims(tables_at).and_then(<[u64]>::first) == Some(&u64::from(batch)) && batch > 1,
            ..rope
        }),
        ..prologue
    });
    let key_id_heads = match key_id_heads(surface.spans, &req.operands, op_layout.spans_end, heads) {
        Ok(axis) => axis,
        Err(reason) => return Ok(Err(reason)),
    };
    let surface = AttentionSurface {
        layout: AttentionLayout::Bshd,
        heads,
        key_id_heads,
        cache: Some(cache),
        gate,
        query_prologue,
        batch_on_x: batch > CUDA_MAX_GRID_YZ,
        ..surface
    };
    // The bias's terms and a band's origins, after the table or sources and a cache's scales, as `rime.attention` takes
    // them: of the batch rows, query heads and queries, and the keys a row's cache holds.
    let (bias_at, bias_end) = (op_layout.bias_at, op_layout.bias_end);
    let bias = match bias {
        None => None,
        Some(_) if req.operands.len() < bias_end => {
            return Ok(Err(format!("{name} takes its bias's operands after the table or sources")));
        }
        Some(form) => match bias_of(form, &req.operands[bias_at..], (batch, heads, seq_q, capacity)) {
            Ok(bias) => Some(bias),
            Err(reason) => return Ok(Err(format!("{name}: {reason}"))),
        },
    };
    let surface = AttentionSurface { bias, ..surface };
    // The device as the products in the call's type take it (`products_facts`): fp32 as TF32 on `mma.sync`.
    let facts = match device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count) {
        Ok(f) => products_facts(f, dtype),
        Err(reason) => return Ok(Err(reason)),
    };
    let plan_req = AttentionPlanRequest {
        kind: if direct { AttentionScheduleKind::DecodeDirect } else { AttentionScheduleKind::DecodeSplitKv },
        dtype,
        batch,
        seq_q,
        seq_kv,
        num_q_heads: heads,
        num_kv_heads: kv_heads,
        head_dim,
        value_dim,
        page_size,
        mask,
        softcap,
        has_sinks: surface.sinks.is_some(),
        has_doc_ids: false,
        accurate: surface.accurate,
        uses_pdl,
        requested_block_q: 0,
        requested_block_kv,
        requested_stages: 0,
        requested_splits,
        keeps_probabilities: false,
        staged_key_bytes: surface.staged_key_bytes(head_dim, value_dim),
        values_in_key: surface.values_in_key,
        makes: GRADIENTS_MADE,
        split_grads: false,
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok(DecodeForwardCall { plan_req, facts, surface, mask, softcap, scale_log2e_bits, softcap_val_bits }))
}

/// Plans one Stage 4 `reduction` / `attention` / `recurrence` `stablehlo.composite` request.
pub fn plan_stage4_family_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_stage4_family_composite_detailed(req, false)?.outcome)
}

/// Single dispatch for `AttentionDecodeQsa` (`plan.rs` and direct family callers):
/// calls where `prefers_vector_decode` holds try the FP32-accumulating vector planner
/// (`stage4_attention.rs`) first and fall through to `RXF4` whenever unsupported; all other
/// decode/QSA requests follow `decodes_on_forward`.
pub(crate) fn plan_stage4_decode_qsa_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    if prefers_vector_decode(req) {
        let vector = crate::stage4_attention::plan_stage4_attention_composite_detailed(
            req,
            results_optional,
        );
        if matches!(&vector, Ok(res) if matches!(res.outcome, PlanOutcome::Accepted(_)))
            || !decodes_on_forward(req)
        {
            return vector;
        }
        return plan_stage4_family_composite_inner(req, results_optional);
    }
    if decodes_on_forward(req) {
        plan_stage4_family_composite_inner(req, results_optional)
    } else {
        crate::stage4_attention::plan_stage4_attention_composite_detailed(req, results_optional)
    }
}

pub(crate) fn plan_stage4_family_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    if crate::stage4_attention::is_stage4_attention_composite(&req.composite_name) {
        return plan_stage4_decode_qsa_detailed(req, results_optional);
    }
    plan_stage4_family_composite_inner(req, results_optional)
}

fn prefill_attention_plan_req(
    (direction, dtype, mask, softcap, uses_pdl): (AttentionDirection, MmaDType, AttentionMask, bool, bool),
    (batch, num_q_heads, seq_q, seq_kv, head_dim, value_dim): (u32, u32, u32, u32, u32, u32),
    (requested_block_q, requested_block_kv, requested_stages): (u32, u32, u32),
    surface: AttentionSurface,
    makes: BackwardMakes,
) -> AttentionPlanRequest {
    AttentionPlanRequest {
        kind: match direction {
            AttentionDirection::Forward => AttentionScheduleKind::PrefillForward,
            AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq => {
                AttentionScheduleKind::PrefillBackward
            }
        },
        dtype,
        batch,
        seq_q,
        seq_kv,
        num_q_heads,
        num_kv_heads: 1,
        head_dim,
        value_dim,
        page_size: 0,
        mask,
        softcap,
        has_sinks: false,
        has_doc_ids: false,
        accurate: surface.accurate,
        uses_pdl,
        requested_block_q,
        requested_block_kv,
        requested_stages,
        requested_splits: 1,
        keeps_probabilities: surface.keeps_probabilities(),
        staged_key_bytes: surface.staged_key_bytes(head_dim, value_dim),
        values_in_key: surface.values_in_key,
        makes,
        split_grads: surface.split_grads,
    }
}

fn unwrap_attention_quote(res: Result<Option<f64>, AttentionPlanError>) -> Result<Option<f64>, XlaError> {
    match res {
        Ok(secs) => Ok(secs),
        Err(AttentionPlanError::Legalize(rime_ptx::codegen::legalize::IsaLegalityError::CatalogFactUnavailable)) => {
            Ok(None)
        }
        Err(err) => Err(XlaError::Verification(format!("Stage 4 attention cost quote failed: {err:?}"))),
    }
}

fn quote_prefill_attention_pass_seconds(
    spec: &AttentionCodegenSpec,
    launch_plan: &AttentionLaunchPlan,
    operands: &[TensorDesc],
    facts: NvidiaTargetFacts,
) -> Result<Option<f64>, XlaError> {
    if spec.surface.cache.is_some() {
        return Ok(None);
    }
    let (Some(q), Some(k)) = (operands.first(), operands.get(1)) else {
        return Ok(None);
    };
    let (plan_batch, plan_q_heads, seq_q, seq_kv, grid_z) = match spec.surface.layout {
        AttentionLayout::Bhsd if q.dims.len() == 3 && k.dims.len() == 3 => {
            let (Ok(bh_kv), Ok(sq), Ok(skv)) =
                (u32::try_from(k.dims[0]), u32::try_from(q.dims[1]), u32::try_from(k.dims[1]))
            else {
                return Ok(None);
            };
            (bh_kv, spec.gqa_ratio, sq, skv, (1u32, 1u32))
        }
        AttentionLayout::Bshd if q.dims.len() == 4 && k.dims.len() == 4 => {
            let (Ok(b), Ok(sq), Ok(heads), Ok(skv)) = (
                u32::try_from(q.dims[0]),
                u32::try_from(q.dims[1]),
                u32::try_from(q.dims[2]),
                u32::try_from(k.dims[1]),
            ) else {
                return Ok(None);
            };
            (b, 1u32, sq, skv, (heads, heads / spec.gqa_ratio.max(1)))
        }
        _ => return Ok(None),
    };
    let makes = match spec.direction {
        AttentionDirection::Forward => GRADIENTS_MADE,
        AttentionDirection::BackwardDq => BackwardMakes {
            key_grads: false,
            query_grads: true,
            bias_grads: spec.surface.bias_grads,
            delta_of_output: false,
            adds_query_grads: false,
            ordered_band: false,
        },
        AttentionDirection::BackwardDkvDq => BackwardMakes {
            key_grads: !spec.surface.dq_only,
            query_grads: !spec.surface.delta && !two_passes(&spec.surface),
            bias_grads: spec.surface.bias_grads,
            delta_of_output: spec.surface.delta && !spec.surface.delta_products,
            adds_query_grads: !spec.surface.delta && !two_passes(&spec.surface),
            ordered_band: spec.surface.orders_band_grads(),
        },
    };
    let req = prefill_attention_plan_req(
        (
            spec.direction,
            spec.dtype,
            if spec.surface.fill { AttentionMask::Full } else { spec.mask },
            spec.softcap,
            spec.uses_pdl,
        ),
        (plan_batch, plan_q_heads, seq_q, seq_kv, spec.head_dim, spec.value_dim),
        (launch_plan.block_q, launch_plan.block_kv, launch_plan.stages),
        spec.surface,
        makes,
    );
    let cost_surface = AttentionCostSurface::from_surface(&spec.surface, spec.dtype, spec.bwd_gqa_splits())
        .with_packed_heads(spec.packed_heads);
    let res = if spec.direction == AttentionDirection::Forward && spec.uses_cta_group_2 {
        attention_analytic_seconds_with_grid(&req, launch_plan, grid_z, cost_surface, &facts)
    } else {
        attention_plan_seconds_with_surface(&req, launch_plan, grid_z, cost_surface, &facts)
    };
    unwrap_attention_quote(res)
}

fn plan_stage4_family_composite_inner(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    if crate::stage4_recurrence::is_stage4_recurrence_composite(&req.composite_name) {
        return crate::stage4_recurrence::plan_stage4_recurrence_composite_detailed(
            req,
            results_optional,
        );
    }
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(
            "Stage 4 family composites declare their own alias contracts without external accumulator".into(),
        ));
    }
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let (plan, quoted_seconds) = match build_family_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let backend_config = plan.encode();
    let scalar_f32_bits = plan.scalar_f32_bits();
    // Multi-launch backward: optional `RowSupport` pre-scan, pass(es), and optional `GatheredBias` sum.
    if plan.uses_attention_launches() {
        let facts = match device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count) {
            Ok(facts) => facts,
            Err(reason) => return Ok(PlanResult::declined(reason)),
        };
        let planned = plan.attention_launches(&backend_config, facts, &req.operands).and_then(
            |(passes, gathered, support)| {
                let passes = passes
                    .into_iter()
                    .map(|(spec, results)| {
                        plan_attention_with_facts(&spec, facts)
                            .map(|planned| (spec, planned, results))
                            .map_err(emit_reason)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((passes, gathered, support))
            },
        );
        let (planned, gathered, support) = match planned {
            Ok(planned) => planned,
            Err(EmitError::Plan(reason)) => {
                return Ok(PlanResult::declined(format!("Stage 4 {} kernel rejected: {reason}", plan.composite_name())));
            }
            Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
        };
        let spec = plan
            .attention_spec(&backend_config)
            .ok_or_else(|| EmitError::Internal("Stage4FamilyPlan::Attention spec missing".into()))
            .map_err(|err| emission_failure(plan.composite_name(), err))?;
        let operands = GatheredBias::pass_operand_indices(&spec, req.operands.len(), gathered.as_ref());
        let free_scalars: Vec<KernelParamBinding> = scalar_f32_bits.iter().map(|&bits| KernelParamBinding::ScalarF32Bits(bits)).collect();
        let mut aliases: Vec<OutputAlias> = Vec::new();
        for (_, kernel, results) in &planned {
            for alias in required_output_aliases(&kernel.formal_abi) {
                let alias = OutputAlias {
                    result_index: results[alias.result_index as usize],
                    operand_index: operands[alias.operand_index as usize],
                };
                if !aliases.contains(&alias) {
                    aliases.push(alias);
                }
            }
        }
        let support_scratch_idx = u32::from(gathered.is_some());
        let zeroed: Vec<ScratchZeroRegion> = gathered.iter().map(GatheredBias::zeroed).collect();
        let gathered_bind: [(u32, u64); 1] = [(0, 0)];
        let support_bind: [(u32, u64); 1] = [(support_scratch_idx, 0)];
        let both_bind: [(u32, u64); 2] = [(0, 0), (support_scratch_idx, 0)];
        let mut launch_plans: Vec<Stage4LaunchPlan<'_>> = Vec::with_capacity(
            usize::from(support.is_some()) + planned.len() + usize::from(gathered.is_some()),
        );
        let support_zeroed: Vec<ScratchZeroRegion> =
            support.iter().map(|s| s.zeroed(support_scratch_idx)).collect();
        if let Some(support) = &support {
            launch_plans.push(Stage4LaunchPlan {
                formal_abi: &support.scan.formal_abi,
                ptx_version: support.scan.plan.ptx_version,
                operand_indices: &support.operands,
                result_indices: &[],
                scratch_bindings: &support_bind,
                free_scalars: &support.free_scalars,
                zeroed_scratch_regions: &support_zeroed,
            });
        }
        for (pass_spec, kernel, results) in &planned {
            let uses_gathered = pass_spec.surface.gathers_bias_grads();
            let uses_support = pass_spec.surface.precomputed_support;
            let pass_binds: &[(u32, u64)] = match (uses_gathered, uses_support) {
                (true, true) => &both_bind,
                (true, false) => &gathered_bind,
                (false, true) => &support_bind,
                (false, false) => &[],
            };
            launch_plans.push(Stage4LaunchPlan {
                formal_abi: &kernel.formal_abi,
                ptx_version: kernel.isa_plan.ptx_version,
                operand_indices: &operands,
                result_indices: results,
                scratch_bindings: pass_binds,
                free_scalars: &free_scalars,
                zeroed_scratch_regions: if uses_gathered { &zeroed } else { &[] },
            });
        }
        if let Some(gathered) = &gathered {
            aliases.extend(gathered.aliases());
            launch_plans.push(Stage4LaunchPlan {
                formal_abi: &gathered.sum.formal_abi,
                ptx_version: gathered.sum.plan.ptx_version,
                operand_indices: std::slice::from_ref(&gathered.operand),
                result_indices: std::slice::from_ref(&gathered.result),
                scratch_bindings: &gathered_bind,
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            });
        }
        let mut scratch_buffers: Vec<ScratchBufferSpec> = gathered.iter().flat_map(GatheredBias::scratch).collect();
        if let Some(support) = &support {
            scratch_buffers.push(support.scratch());
        }
        let mut launch_prices: Vec<Option<f64>> = Vec::with_capacity(launch_plans.len());
        if support.is_some() {
            // Priced directly from certified `XlaLaunch` (grid, operands, scratch, and clear).
            launch_prices.push(None);
        }
        for (pass_spec, kernel, _) in &planned {
            let pass_sec = match quoted_seconds.filter(|_| planned.len() == 1) {
                Some(secs) => Some(secs),
                None => quote_prefill_attention_pass_seconds(
                    pass_spec,
                    &kernel.to_launch_plan(),
                    &req.operands,
                    facts,
                )?,
            };
            launch_prices.push(pass_sec);
        }
        if gathered.is_some() {
            // Priced directly from certified `XlaLaunch` (grid, scratch read, and bias operands/results).
            launch_prices.push(None);
        }
        return finalize_stage4_plan_launches_with_prices(
            req,
            target_sm,
            aliases,
            scratch_buffers,
            &launch_plans,
            &launch_prices,
            backend_config,
            b"rime.xla.plan.stage4_families.v1",
            plan.composite_name(),
            results_optional,
        );
    }
    let PlannedFamilyAbi { formal_abi, ptx_version, attention_launch } = match plan.plan_abi(&backend_config, &req.target) {
        Ok(planned) => planned,
        Err(EmitError::Plan(reason)) => {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    };
    let seconds = match quoted_seconds {
        Some(secs) => Some(secs),
        None => match (attention_launch.as_ref(), plan.attention_spec(&backend_config)) {
            (Some(launch), Some(spec)) => {
                let facts = device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count)
                    .map_err(|reason| emission_failure(plan.composite_name(), EmitError::Plan(reason)))?;
                quote_prefill_attention_pass_seconds(&spec, launch, &req.operands, facts)?
            }
            _ => None,
        },
    };
    Ok(finalize_stage4_plan_abi(
        req,
        target_sm,
        &formal_abi,
        ptx_version,
        required_output_aliases(&formal_abi),
        &scalar_f32_bits,
        backend_config,
        b"rime.xla.plan.stage4_families.v1",
        plan.composite_name(),
        results_optional,
    )?
    .with_seconds(seconds))
}

/// Compiles a planned Stage 4 `reduction` / `attention` / `recurrence` `"__rime$kernel"` custom call
/// after XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_family_kernel(
    req: &CompileKernelRequest,
) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4FamilyPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm(), plan.composite_name())?;
    let scalar_f32_bits = plan.scalar_f32_bits();
    // Multi-launch backward: optional `RowSupport` pre-scan, pass(es), and optional `GatheredBias` sum.
    if plan.uses_attention_launches() {
        let facts = device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count)
            .map_err(|reason| emission_failure(plan.composite_name(), EmitError::Plan(reason)))?;
        let (passes, gathered, support) = plan
            .attention_launches(&req.backend_config, facts, &req.operands)
            .map_err(|err| emission_failure(plan.composite_name(), err))?;
        let spec = plan
            .attention_spec(&req.backend_config)
            .ok_or_else(|| EmitError::Internal("Stage4FamilyPlan::Attention spec missing".into()))
            .map_err(|err| emission_failure(plan.composite_name(), err))?;
        let operands = GatheredBias::pass_operand_indices(&spec, req.operands.len(), gathered.as_ref());
        let support_scratch_idx = u32::from(gathered.is_some());
        let mut scratch: Vec<ScratchBufferSpec> = gathered.iter().flat_map(GatheredBias::scratch).collect();
        let mut launches = Vec::with_capacity(
            usize::from(support.is_some()) + passes.len() + usize::from(gathered.is_some()),
        );
        if let Some(support) = support {
            let sup_zero = vec![support.zeroed(support_scratch_idx)];
            scratch.push(support.scratch());
            launches.push(Stage4LaunchInput {
                emitted: support.scan,
                operand_indices: support.operands,
                result_indices: Vec::new(),
                scratch_bindings: vec![(support_scratch_idx, 0)],
                free_scalars: support.free_scalars,
                zeroed_scratch_regions: sup_zero,
                use_pdl: false,
            });
        }
        for (pass_spec, results) in passes {
            let emitted = emit_attention_ptx_with_facts(&pass_spec, facts)
                .map_err(|err| emission_failure(plan.composite_name(), emit_reason(err)))?;
            let uses_gathered = pass_spec.surface.gathers_bias_grads();
            let mut pass_binds = Vec::new();
            if uses_gathered {
                pass_binds.push((0u32, 0u64));
            }
            if pass_spec.surface.precomputed_support {
                pass_binds.push((support_scratch_idx, 0u64));
            }
            launches.push(Stage4LaunchInput {
                emitted,
                operand_indices: operands.clone(),
                result_indices: results,
                scratch_bindings: pass_binds,
                free_scalars: scalar_f32_bits.iter().map(|&bits| KernelParamBinding::ScalarF32Bits(bits)).collect(),
                zeroed_scratch_regions: if uses_gathered {
                    gathered.iter().map(GatheredBias::zeroed).collect()
                } else {
                    Vec::new()
                },
                use_pdl: plan.uses_pdl(),
            });
        }
        if let Some(gathered) = gathered {
            launches.push(Stage4LaunchInput {
                emitted: gathered.sum,
                operand_indices: vec![gathered.operand],
                result_indices: vec![gathered.result],
                scratch_bindings: vec![(0, 0)],
                free_scalars: Vec::new(),
                zeroed_scratch_regions: Vec::new(),
                use_pdl: false,
            });
        }
        return finalize_stage4_compile_launches(req, target_sm, scratch, launches, plan.composite_name());
    }
    let emitted = plan
        .emit_kernel(&req.backend_config, &req.target)
        .map_err(|err| emission_failure(plan.composite_name(), err))?;
    finalize_stage4_compile(
        req,
        target_sm,
        emitted,
        &scalar_f32_bits,
        plan.uses_pdl(),
        plan.composite_name(),
    )
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test`;
// skip under Miri so `rime-xla` Miri UB checks focus on the `c_api`/`wire` boundary within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::wire::CompileKernelResponse;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::row_major_layout;
    use crate::wire::{ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding, OutputAlias, TensorDesc};

    fn target(sm_major: u16, sm_minor: u16, accel: bool, smem: u32, ptx_min: u16) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: if accel {
                ArchSuffix::Accelerated
            } else {
                ArchSuffix::Base
            },
            sm_count: 132,
            clock_mhz: 1980,
            smem_per_block_optin: smem,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: ptx_min,
        }
    }

    fn assert_row_support_launches(resp: &CompileKernelResponse, min_bwd: usize, max_bwd: usize, bytes: u64) {
        assert!(
            (1 + min_bwd..=1 + max_bwd).contains(&resp.launches.len()),
            "expected 1 row_support prep + {min_bwd}..={max_bwd} bwd launches, got {}",
            resp.launches.len()
        );
        let prep = &resp.launches[0];
        assert_eq!(
            prep.zeroed_scratch_regions,
            vec![ScratchZeroRegion { scratch_index: 0, offset_bytes: 0, size_bytes: bytes }]
        );
        assert!(prep.arg_bindings.contains(&KernelArgBinding::Scratch { index: 0, byte_offset: 0 }));
        assert!(!prep.arg_bindings.iter().any(|a| matches!(a, KernelArgBinding::Result(_))));
        for bwd in &resp.launches[1..] {
            assert!(bwd.zeroed_scratch_regions.is_empty());
            assert!(bwd.arg_bindings.contains(&KernelArgBinding::Scratch { index: 0, byte_offset: 0 }));
            assert!(bwd.arg_bindings.iter().any(|a| matches!(a, KernelArgBinding::Result(_))));
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64], with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if with_layout {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    /// A decode's plan over a cache of codes of each kind and scale comes back from its wire as it went.
    #[test]
    fn a_cache_of_codes_of_each_kind_comes_back_from_the_wire() {
        for kind in [CodeKind::S8, CodeKind::E4m3, CodeKind::E5m2] {
            for scales in [CodeScales::Token, CodeScales::Block32] {
                let cache = KeyCache {
                    sources: false,
                    pages: Some(Pages { size: 64, head_major: true }),
                    partials: true,
                    codes: Some(Codes { kind, scales }),
                };
                let plan = Stage4FamilyPlan::Attention {
                    target_sm: TargetSm::Sm90a,
                    direction: AttentionDirection::Forward,
                    dtype: MmaDType::Bf16,
                    block_q: 64,
                    block_kv: 64,
                    head_dim: 128,
                    value_dim: 128,
                    surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: 16, cache: Some(cache), ..AttentionSurface::default() },
                    stages: 2,
                    cluster_ctas: 1,
                    allow_nonportable_cluster: false,
                    uses_cta_group_2: false,
                    uses_pdl: false,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    gqa_ratio: 8,
                    swizzle: SwizzleMode::B128,
                    scale_log2e_bits: 0.125f32.to_bits(),
                    softcap_val_bits: None,
                    fill_bits: None,
                    kv_splits: 2,
                    packed_heads: 8,
                    dq_tile: None,
                };
                assert_eq!(Stage4FamilyPlan::decode(&plan.encode()).unwrap(), plan, "{kind:?} {scales:?}");
            }
        }
    }

    #[test]
    fn stage4_reduction_softmax_sum_max_roundtrip() {
        let h100 = target(9, 0, true, 232_448, 8);
        let scale: f32 = 0.125;
        let sm_req = RegionPlanRequest {
            composite_name: COMPOSITE_REDUCTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![tensor(Dtype::Bf16, &[32, 1024], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 1024], false)],
            attrs: vec![
                ("kind".into(), AttrValue::Str("softmax".into())),
                ("scale".into(), AttrValue::F64(f64::from(scale))),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&sm_req).unwrap() else {
            panic!("expected softmax accepted");
        };
        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config,
            target: h100,
            operands: vec![tensor(Dtype::Bf16, &[32, 1024], true)],
            results: vec![tensor(Dtype::Bf16, &[32, 1024], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(compiled.launches.len(), 1);
        let compiled_launch = &compiled.launches[0];
        assert!(compiled_launch.tma_descriptors.is_empty());
        assert_eq!(compiled_launch.arg_bindings.len(), 5);
        assert_eq!(compiled_launch.arg_bindings[2], KernelArgBinding::ScalarU32(32));
        assert_eq!(compiled_launch.arg_bindings[3], KernelArgBinding::ScalarU32(1024));
        assert_eq!(
            compiled_launch.arg_bindings[4],
            KernelArgBinding::ScalarF32Bits(scale.to_bits())
        );

        // RowSum -> rank-1 output [rows].
        let sum_req = RegionPlanRequest {
            composite_name: COMPOSITE_REDUCTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![tensor(Dtype::F32, &[16, 256], false)],
            results: vec![tensor(Dtype::F32, &[16], false)],
            attrs: vec![("kind".into(), AttrValue::Str("rowsum".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(sum_plan) = plan_region(&sum_req).unwrap() else {
            panic!("expected rowsum accepted");
        };
        let sum_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: sum_plan.backend_config.clone(),
            target: h100,
            operands: vec![tensor(Dtype::F32, &[16, 256], true)],
            results: vec![tensor(Dtype::F32, &[16], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(sum_compiled.launches.len(), 1);
        assert_eq!(sum_compiled.launches[0].grid_dims, [16, 1, 1]);

        // Tampered non-zero scalar on RowSum plan is rejected on decode/compile.
        let mut bad_sum_plan = sum_plan.backend_config;
        let slen = bad_sum_plan.len();
        bad_sum_plan[slen - 4..].copy_from_slice(&(1.0f32).to_bits().to_le_bytes());
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: bad_sum_plan,
            target: h100,
            operands: vec![tensor(Dtype::F32, &[16, 256], true)],
            results: vec![tensor(Dtype::F32, &[16], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // RmsNorm with explicit eps + weight + FP8 row-quantize epilogue on H100.
        let rms_req = RegionPlanRequest {
            composite_name: COMPOSITE_REDUCTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[256], false),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256], false),
                tensor(Dtype::F32, &[16], false),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("epilogue".into(), AttrValue::Str("fp8_e4m3".into())),
                ("eps".into(), AttrValue::F64(1e-5)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(rms_plan) = plan_region(&rms_req).unwrap() else {
            panic!("expected rmsnorm+fp8 accepted");
        };
        let rms_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: rms_plan.backend_config.clone(),
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], true),
                tensor(Dtype::Bf16, &[256], true),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256], true),
                tensor(Dtype::F32, &[16], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(rms_compiled.launches.len(), 1);
        assert_eq!(rms_compiled.launches[0].block_dims, [256, 1, 1]);
        assert_eq!(
            rms_compiled.launches[0].arg_bindings.last(),
            Some(&KernelArgBinding::ScalarF32Bits((1e-5f32).to_bits()))
        );

        // Tampered negative eps in RmsNorm plan is rejected by shared decoder validation.
        let mut neg_eps_plan = rms_plan.backend_config;
        let rlen = neg_eps_plan.len();
        neg_eps_plan[rlen - 4..].copy_from_slice(&(-1.0f32).to_bits().to_le_bytes());
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: neg_eps_plan,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], true),
                tensor(Dtype::Bf16, &[256], true),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256], true),
                tensor(Dtype::F32, &[16], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // Missing required eps on rmsnorm fails InvalidContract.
        let mut missing_eps = rms_req;
        missing_eps.attrs.retain(|(k, _)| k != "eps");
        assert!(matches!(
            plan_region(&missing_eps),
            Err(XlaError::InvalidContract { .. })
        ));
    }

    #[test]
    fn stage4_attention_fwd_and_bwd_tma_hopper_blackwell_and_ampere() {
        let scale: f32 = 0.125;
        for (dev, expect_tma, block_q, block_kv) in [
            (target(9, 0, true, 232_448, 8), true, 64, 64),
            (target(10, 3, true, 232_448, 8), true, 128, 64),
            (target(8, 0, false, 166_912, 8), false, 64, 64),
        ] {
            let fwd_req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[4, 256, 64], false),
                    tensor(Dtype::Bf16, &[4, 256, 64], false),
                    tensor(Dtype::Bf16, &[4, 256, 64], false),
                ],
                results: vec![
                    tensor(Dtype::F32, &[4, 256, 64], false),
                    tensor(Dtype::F32, &[4, 256], false),
                    tensor(Dtype::F32, &[4, 256], false),
                ],
                attrs: vec![
                    ("direction".into(), AttrValue::Str("forward".into())),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("block_q".into(), AttrValue::I64(i64::from(block_q))),
                    ("block_kv".into(), AttrValue::I64(i64::from(block_kv))),
                    ("head_dim".into(), AttrValue::I64(64)),
                    ("scale".into(), AttrValue::F64(f64::from(scale))),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&fwd_req).unwrap() else {
                panic!("expected attention fwd accepted on sm_{}.{}", dev.sm_major, dev.sm_minor);
            };
            assert!(plan.output_aliases.is_empty());
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[4, 256, 64], true),
                    tensor(Dtype::Bf16, &[4, 256, 64], true),
                    tensor(Dtype::Bf16, &[4, 256, 64], true),
                ],
                results: vec![
                    tensor(Dtype::F32, &[4, 256, 64], true),
                    tensor(Dtype::F32, &[4, 256], true),
                    tensor(Dtype::F32, &[4, 256], true),
                ],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(compiled.launches.len(), 1);
            let launch = &compiled.launches[0];
            assert!(matches!(launch.payload, CompiledKernelPayload::Ptx(ref s) if !s.is_empty()));
            let expected_scale_log2e = (f64::from(scale) * std::f64::consts::LOG2_E) as f32;
            assert_eq!(
                launch.arg_bindings.last(),
                Some(&KernelArgBinding::ScalarF32Bits(
                    expected_scale_log2e.to_bits()
                ))
            );
            if expect_tma {
                assert_eq!(launch.tma_descriptors.len(), 3);
                for (i, td) in launch.tma_descriptors.iter().enumerate() {
                    assert!(!td.is_result && td.buffer_index == i as u32);
                    assert_eq!(td.rank, 3);
                    assert_eq!(td.element_byte_width, 2);
                    assert_eq!(&td.global_dims[..3], &[64, 256, 4]);
                    assert_eq!(&td.global_strides[..2], &[128, 32_768]);
                }
            } else {
                assert!(launch.tma_descriptors.is_empty());
            }
            // Wire roundtrip of CompileKernelResponse preserves TMA descriptors byte-exact.
            let wire = compiled.encode().unwrap();
            let decoded = CompileKernelResponse::decode(&wire).unwrap();
            assert_eq!(decoded, compiled);

            // Values the keys' leading 32 columns: XLA passes the keys once, so one map of them serves both.
            let in_key = |laid: bool| {
                (
                    vec![tensor(Dtype::Bf16, &[4, 256, 64], laid), tensor(Dtype::Bf16, &[4, 256, 64], laid)],
                    vec![tensor(Dtype::F32, &[4, 256, 32], laid), tensor(Dtype::F32, &[4, 256], laid), tensor(Dtype::F32, &[4, 256], laid)],
                )
            };
            let (operands, results) = in_key(false);
            let mut attrs = fwd_req.attrs.clone();
            attrs.extend([("values".into(), AttrValue::Str("key".into())), ("value_dim".into(), AttrValue::I64(32))]);
            let PlanOutcome::Accepted(plan) = plan_region(&RegionPlanRequest { operands, results, attrs, ..fwd_req }).unwrap() else {
                panic!("expected attention fwd of values in the keys accepted on sm_{}.{}", dev.sm_major, dev.sm_minor);
            };
            let (operands, results) = in_key(true);
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands,
                results,
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(compiled.launches[0].tma_descriptors.len(), if expect_tma { 2 } else { 0 });
        }

        // Backward attention on Hopper sm_90a: 4 TMA inputs (Q, K, V, dO) + required alias (ret 0 -> op 6).
        let h100 = target(9, 0, true, 232_448, 8);
        let bwd_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256, 64], laid),
            ]
        };
        let bwd_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256, 64], laid),
            ]
        };
        let bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: bwd_ops(false),
            results: bwd_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(64)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
                ("scale".into(), AttrValue::F64(f64::from(scale))),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(bwd_plan) = plan_region(&bwd_req).unwrap() else {
            panic!("expected attention bwd accepted on Hopper");
        };
        assert_eq!(
            bwd_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 7,
            }]
        );
        let bwd_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: bwd_plan.backend_config.clone(),
            target: h100,
            operands: bwd_ops(true),
            results: bwd_rets(true),
            output_aliases: bwd_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(bwd_compiled.launches.len(), 1);
        // Q, K, V and dO come by TMA, and the walk adds its tiles of dQ into the result by TMA, a map of fp32 words.
        let maps = &bwd_compiled.launches[0].tma_descriptors;
        assert_eq!(maps.len(), 5);
        assert!(maps[4].is_result && maps[4].buffer_index == 0 && maps[4].element_byte_width == 4, "{:?}", maps[4]);
        // Omitting the required dQ alias at compile time must be rejected.
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: bwd_plan.backend_config,
            target: h100,
            operands: bwd_ops(true),
            results: bwd_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // A deterministic backward takes no zeros of `dQ` and aliases nothing: its pass of the queries' gradient writes
        // `dQ` whole, then its walk of the queries `dK` and `dV`, one launch each, on Hopper and Blackwell.
        for dev in [h100, target(10, 0, true, 232_448, 8)] {
            let operands = |laid: bool| bwd_ops(laid)[..7].to_vec();
            let mut attrs = bwd_req.attrs.clone();
            attrs.push(("deterministic".into(), AttrValue::Bool(true)));
            let req = RegionPlanRequest { target: dev, operands: operands(false), attrs, ..bwd_req.clone() };
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("expected a deterministic attention bwd accepted on sm_{}.{}", dev.sm_major, dev.sm_minor);
            };
            assert!(plan.output_aliases.is_empty());
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: operands(true),
                results: bwd_rets(true),
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            let written: Vec<Vec<u32>> = compiled
                .launches
                .iter()
                .map(|launch| {
                    let results = launch.arg_bindings.iter().filter_map(|arg| match arg {
                        KernelArgBinding::Result(index) => Some(*index),
                        _ => None,
                    });
                    results.collect()
                })
                .collect();
            assert_eq!(written, [vec![0], vec![1, 2]]);
        }

        // Backward attention with cluster_ctas > 1 is declined consistently instead of dropping cluster.
        let mut clustered_bwd = bwd_req;
        clustered_bwd
            .attrs
            .push(("cluster_ctas".into(), AttrValue::I64(2)));
        assert!(matches!(
            plan_region(&clustered_bwd),
            Ok(PlanOutcome::Declined(_))
        ));
    }

    /// A deterministic backward of a key's bias that the batch rows share gathers each batch row's and head's part of its
    /// gradient in a scratch of the call's, from zeros its first pass starts it from, and a third launch adds those into
    /// the gradient's zeros, whose result it is: its passes take neither, on Hopper and Blackwell.
    #[test]
    fn a_deterministic_backward_sums_a_shared_bias_gradient_after_its_passes() {
        let (bh, seq, heads) = (4u64, 256u64, 2u64);
        let ops = |laid: bool| {
            let mut ops: Vec<TensorDesc> = (0..4).map(|_| tensor(Dtype::Bf16, &[bh, seq, 64], laid)).collect();
            ops.extend((0..3).map(|_| tensor(Dtype::F32, &[bh, seq], laid)));
            // The bias of each head's keys, then its gradient's zeros.
            ops.extend((0..2).map(|_| tensor(Dtype::F32, &[1, heads, seq], laid)));
            ops
        };
        let rets = |laid: bool| {
            let mut rets: Vec<TensorDesc> = (0..3).map(|_| tensor(Dtype::F32, &[bh, seq, 64], laid)).collect();
            rets.push(tensor(Dtype::F32, &[1, heads, seq], laid));
            rets
        };
        for dev in [target(9, 0, true, 232_448, 8), target(10, 0, true, 232_448, 8)] {
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: dev,
                operands: ops(false),
                results: rets(false),
                attrs: vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("block_q".into(), AttrValue::I64(64)),
                    ("block_kv".into(), AttrValue::I64(64)),
                    ("head_dim".into(), AttrValue::I64(64)),
                    ("scale".into(), AttrValue::F64(0.125)),
                    ("heads".into(), AttrValue::I64(heads as i64)),
                    ("bias".into(), AttrValue::Str("key".into())),
                    ("bias_grads".into(), AttrValue::Bool(true)),
                    ("deterministic".into(), AttrValue::Bool(true)),
                ],
                has_inplace_accumulator: false,
            };
            let what = format!("sm_{}.{}", dev.sm_major, dev.sm_minor);
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("{what}: a deterministic backward of a shared key bias declined");
            };
            // A row of the keys' terms for each batch row and head.
            assert_eq!(plan.scratch_buffers, [ScratchBufferSpec { size_bytes: 4 * bh * seq, align_bytes: 16 }], "{what}");
            assert_eq!(plan.output_aliases, [OutputAlias { result_index: 3, operand_index: 8 }], "{what}");
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: ops(true),
                results: rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            let bound = |launch: &crate::wire::KernelLaunchSpec, of: fn(&KernelArgBinding) -> Option<u32>| {
                launch.arg_bindings.iter().filter_map(of).collect::<Vec<u32>>()
            };
            let results = |arg: &KernelArgBinding| if let KernelArgBinding::Result(index) = arg { Some(*index) } else { None };
            let zeros = |arg: &KernelArgBinding| (*arg == KernelArgBinding::Operand(8)).then_some(8);
            let scratch = |arg: &KernelArgBinding| matches!(arg, KernelArgBinding::Scratch { index: 0, byte_offset: 0 }).then_some(0);
            let launches = &compiled.launches;
            assert_eq!(launches.iter().map(|launch| bound(launch, results)).collect::<Vec<_>>(), [vec![0], vec![1, 2], vec![3]], "{what}");
            assert_eq!(launches.iter().map(|launch| bound(launch, zeros)).collect::<Vec<_>>(), [vec![], vec![], vec![8]], "{what}");
            // Launch 0 (`BackwardDq`) never touches gathered bias scratch; Launch 1 (`BackwardDkvDq`) zeroes and writes
            // scratch, and Launch 2 (`gathered.sum`) reads scratch into the bias gradient result.
            assert_eq!(launches.iter().map(|launch| bound(launch, scratch)).collect::<Vec<_>>(), [vec![], vec![0], vec![0]], "{what}");
            let zeroed = ScratchZeroRegion { scratch_index: 0, offset_bytes: 0, size_bytes: 4 * bh * seq };
            let starts: Vec<&[ScratchZeroRegion]> = launches.iter().map(|launch| launch.zeroed_scratch_regions.as_slice()).collect();
            assert_eq!(starts, [&[][..], &[zeroed][..], &[]], "{what}");
        }
    }

    #[test]
    fn stage4_attention_contract_rejections() {
        let b300 = target(10, 3, true, 232_448, 8);
        // Missing required semantic attr (`scale`) fails with InvalidContract.
        let missing_scale = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64], false),
                tensor(Dtype::Bf16, &[4, 256, 64], false),
                tensor(Dtype::Bf16, &[4, 256, 64], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64], false),
                tensor(Dtype::F32, &[4, 256], false),
                tensor(Dtype::F32, &[4, 256], false),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(128)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(
            plan_region(&missing_scale),
            Err(XlaError::InvalidContract { .. })
        ));

        // Tight SMEM limit declines attention cleanly at plan time.
        let tight_b300 = target(10, 3, true, 1024, 8);
        let mut tight_req = missing_scale;
        tight_req.target = tight_b300;
        tight_req
            .attrs
            .push(("scale".into(), AttrValue::F64(0.125)));
        assert!(matches!(
            plan_region(&tight_req),
            Ok(PlanOutcome::Declined(_))
        ));
    }

    /// Dew's decoder of heads 16 and 24 wide (eight rows, causal) on B300 compiles, its emission audited: CM02 ranks tiles
    /// and not rings, so a tile of 1 KiB a stage no longer takes hundreds of stages for its walk of one tile, whose refills
    /// no audited launch reaches (`rank_prefill_attention_tiles`).
    #[test]
    fn a_narrow_headed_causal_forward_compiles_on_b300() {
        let b300 = target(10, 3, true, 232_448, 8);
        for head in [16u64, 24] {
            let ops = |laid: bool| vec![tensor(Dtype::Bf16, &[8, 8, head], laid); 3];
            let rets = |laid: bool| {
                vec![
                    tensor(Dtype::F32, &[8, 8, head], laid),
                    tensor(Dtype::F32, &[8, 8], laid),
                    tensor(Dtype::F32, &[8, 8], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: b300,
                operands: ops(false),
                results: rets(false),
                attrs: vec![
                    ("direction".into(), AttrValue::Str("forward".into())),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(0.25)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("head {head}: expected the forward accepted");
            };
            compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b300,
                operands: ops(true),
                results: rets(true),
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap_or_else(|e| panic!("head {head}: {e:?}"));
        }
    }

    #[test]
    fn stage4_attention_autoderives_tiles_gqa_swizzle_and_tight_smem() {
        let b300 = target(10, 3, true, 232_448, 8);
        let h100 = target(9, 0, true, 232_448, 6);
        let a100 = target(8, 0, false, 166_912, 4);

        // 1. Zero manual tile/swizzle/gqa attrs on B300 GQA-4x forward attention.
        let gqa_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[8, 256, 64], laid),
                tensor(Dtype::Bf16, &[2, 256, 64], laid),
                tensor(Dtype::Bf16, &[2, 256, 64], laid),
            ]
        };
        let gqa_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[8, 256, 64], laid),
                tensor(Dtype::F32, &[8, 256], laid),
                tensor(Dtype::F32, &[8, 256], laid),
            ]
        };
        let b300_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: gqa_ops(false),
            results: gqa_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(b300_plan) = plan_region(&b300_req).unwrap() else {
            panic!("expected auto-derived B300 GQA-4x attention accepted");
        };
        let Stage4FamilyPlan::Attention {
            block_q,
            block_kv,
            head_dim,
            stages,
            gqa_ratio,
            swizzle,
            ..
        } = Stage4FamilyPlan::decode(&b300_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        let b300_facts = device_facts(TargetSm::Sm103a, b300.smem_per_block_optin, b300.sm_count).unwrap();
        let (_, expected_b300) = cheapest_attention_request_with_admit(
            AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                dtype: MmaDType::Bf16,
                batch: 2,
                seq_q: 256,
                seq_kv: 256,
                num_q_heads: 4,
                num_kv_heads: 1,
                head_dim: 64,
                value_dim: 64,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 1,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            },
            (1, 1),
            &b300_facts,
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(
            (block_q, block_kv, head_dim, stages, gqa_ratio, swizzle),
            (expected_b300.block_q, expected_b300.block_kv, 64, expected_b300.stages, 4, SwizzleMode::B128)
        );
        let b300_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: b300_plan.backend_config,
            target: b300,
            operands: gqa_ops(true),
            results: gqa_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(b300_compiled.launches.len(), 1);
        assert_eq!(b300_compiled.launches[0].tma_descriptors.len(), 3);

        // 1b. Bshd layout scales CM02 pricing by grid_z=(heads, heads/gqa_ratio) and picks the
        //     exact same tile as the equivalent flattened Bhsd problem.
        let bshd_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 256, 8, 64], false),
                tensor(Dtype::Bf16, &[1, 256, 2, 64], false),
                tensor(Dtype::Bf16, &[1, 256, 2, 64], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[1, 256, 8, 64], false),
                tensor(Dtype::F32, &[1, 8, 256], false),
                tensor(Dtype::F32, &[1, 8, 256], false),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(bshd_plan) = plan_region(&bshd_req).unwrap() else {
            panic!("expected Bshd GQA-4x attention accepted");
        };
        let Stage4FamilyPlan::Attention {
            block_q: bshd_bq,
            block_kv: bshd_bkv,
            stages: bshd_st,
            ..
        } = Stage4FamilyPlan::decode(&bshd_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        assert_eq!((bshd_bq, bshd_bkv, bshd_st), (block_q, block_kv, stages));

        // 2. Zero manual tile/swizzle attrs on A100 derives SwizzleMode::None (no TMA).
        let mut a100_req = b300_req.clone();
        a100_req.target = a100;
        let PlanOutcome::Accepted(a100_plan) = plan_region(&a100_req).unwrap() else {
            panic!("expected auto-derived A100 GQA-4x attention accepted");
        };
        let Stage4FamilyPlan::Attention {
            block_q: a_bq,
            block_kv: a_bkv,
            gqa_ratio: a_gqa,
            swizzle: a_sw,
            ..
        } = Stage4FamilyPlan::decode(&a100_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        let a100_facts = device_facts(TargetSm::Sm80, a100.smem_per_block_optin, a100.sm_count).unwrap();
        let (_, expected_a100) = cheapest_attention_request_with_admit(
            AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                dtype: MmaDType::Bf16,
                batch: 2,
                seq_q: 256,
                seq_kv: 256,
                num_q_heads: 4,
                num_kv_heads: 1,
                head_dim: 64,
                value_dim: 64,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 1,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            },
            (1, 1),
            &a100_facts,
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!((a_bq, a_bkv, a_gqa, a_sw), (expected_a100.block_q, expected_a100.block_kv, 4, SwizzleMode::None));
        let a100_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: a100_plan.backend_config,
            target: a100,
            operands: gqa_ops(true),
            results: gqa_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(a100_compiled.launches.len(), 1);
        assert!(a100_compiled.launches[0].tma_descriptors.is_empty());

        // fp32 operands at the highest precision (`precision = "highest"`): the plan carries it on its wire, and the A100
        // kernel multiplies three TF32 parts of each.
        let f32_ops = |laid: bool| gqa_ops(laid).into_iter().map(|t| tensor(Dtype::F32, &t.dims, laid)).collect::<Vec<_>>();
        let highest_req = RegionPlanRequest {
            operands: f32_ops(false),
            attrs: [a100_req.attrs.clone(), vec![("precision".into(), AttrValue::Str("highest".into()))]].concat(),
            ..a100_req.clone()
        };
        let PlanOutcome::Accepted(highest_plan) = plan_region(&highest_req).unwrap() else {
            panic!("expected fp32 attention at the highest precision accepted on A100");
        };
        let decoded = Stage4FamilyPlan::decode(&highest_plan.backend_config).unwrap();
        let Stage4FamilyPlan::Attention { surface, .. } = &decoded else {
            panic!("expected Attention plan");
        };
        assert!(surface.highest);
        assert_eq!(decoded.encode(), highest_plan.backend_config);
        let highest_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: highest_plan.backend_config,
            target: a100,
            operands: f32_ops(true),
            results: gqa_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(highest_compiled.launches.len(), 1);
        // fp32 on Hopper and Blackwell multiplies TF32 on `mma.sync`, its tiles loaded by TMA (`products_facts`), at either
        // precision.
        for (device, precision) in [(h100, "default"), (h100, "highest"), (b300, "default"), (b300, "highest")] {
            let req = RegionPlanRequest {
                target: device,
                operands: f32_ops(false),
                attrs: [a100_req.attrs.clone(), vec![("precision".into(), AttrValue::Str(precision.into()))]].concat(),
                ..a100_req.clone()
            };
            let plan = match plan_region(&req).unwrap() {
                PlanOutcome::Accepted(plan) => plan,
                other => panic!("fp32 attention ({precision}) on sm_{}{} declined: {other:?}", device.sm_major, device.sm_minor),
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: device,
                operands: f32_ops(true),
                results: gqa_rets(true),
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(compiled.launches[0].tma_descriptors.len(), 3);
            assert!(
                compiled.launches[0].tma_descriptors.iter().all(|d| d.data_type == 7),
                "fp32 attention ({precision}) on sm_{}{} must use exact Float32 (7) TMA descriptors, never lossy TFloat32 (11): {:?}",
                device.sm_major,
                device.sm_minor,
                compiled.launches[0].tma_descriptors.iter().map(|d| d.data_type).collect::<Vec<_>>(),
            );
        }

        // 3. Feasible tight SMEM budget on H100 D=128 automatically steps down stages/block_kv
        //    instead of failing on default 2-stage 64x64 SMEM.
        let d128_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[4, 256, 128], laid),
                tensor(Dtype::Bf16, &[4, 256, 128], laid),
                tensor(Dtype::Bf16, &[4, 256, 128], laid),
            ]
        };
        let d128_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[4, 256, 128], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256], laid),
            ]
        };
        let h100_full = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: d128_ops(false),
            results: d128_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.088_388_35)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(full_plan) = plan_region(&h100_full).unwrap() else {
            panic!("expected full H100 D=128 accepted");
        };
        let full_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: full_plan.backend_config,
            target: h100,
            operands: d128_ops(true),
            results: d128_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        // Tighten opt-in SMEM strictly below the full-budget plan's SMEM so the auto-planner
        // must step down (e.g. smaller block_kv or stages=1) and still succeed.
        let tighter_limit = full_compiled.launches[0].shared_memory_bytes - 4096;
        let h100_tight = target(9, 0, true, tighter_limit, 6);
        let mut tight_req = h100_full;
        tight_req.target = h100_tight;
        let PlanOutcome::Accepted(tight_plan) = plan_region(&tight_req).unwrap() else {
            panic!("expected H100 D=128 under tighter SMEM {tighter_limit} B to step down and succeed");
        };
        let tight_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: tight_plan.backend_config,
            target: h100_tight,
            operands: d128_ops(true),
            results: d128_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert!(tight_compiled.launches[0].shared_memory_bytes <= tighter_limit);
        assert!(tight_compiled.launches[0].shared_memory_bytes < full_compiled.launches[0].shared_memory_bytes);

        // 4. High-batch GQA backward (`B=1024, Hq=64, Hkv=8` => `BH_q=65536, BH_kv=8192`) must
        //    succeed with `grid.y = 8192 <= 65535` instead of failing on `BH_q > 65535`.
        let big_bwd_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[65_536, 64, 64], laid),
                tensor(Dtype::Bf16, &[8_192, 64, 64], laid),
                tensor(Dtype::Bf16, &[8_192, 64, 64], laid),
                tensor(Dtype::Bf16, &[65_536, 64, 64], laid),
                tensor(Dtype::F32, &[65_536, 64], laid),
                tensor(Dtype::F32, &[65_536, 64], laid),
                tensor(Dtype::F32, &[65_536, 64], laid),
                tensor(Dtype::F32, &[65_536, 64, 64], laid),
            ]
        };
        let big_bwd_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[65_536, 64, 64], laid),
                tensor(Dtype::F32, &[8_192, 64, 64], laid),
                tensor(Dtype::F32, &[8_192, 64, 64], laid),
            ]
        };
        let big_bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: big_bwd_ops(false),
            results: big_bwd_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(big_bwd_plan) = plan_region(&big_bwd_req).unwrap() else {
            panic!("expected BH_q=65536/BH_kv=8192 GQA backward accepted");
        };
        let big_bwd_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: big_bwd_plan.backend_config,
            target: b300,
            operands: big_bwd_ops(true),
            results: big_bwd_rets(true),
            output_aliases: big_bwd_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(big_bwd_compiled.launches[0].grid_dims[1], 8_192);

        // 5. Clustered H100 forward (`cluster_ctas=2`, NO manual tile attrs) derives `64x64, stages=2`.
        let cl_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
            ]
        };
        let cl_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256], laid),
            ]
        };
        let h100_cluster_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: cl_ops(false),
            results: cl_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("cluster_ctas".into(), AttrValue::I64(2)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(h100_cl_plan) = plan_region(&h100_cluster_req).unwrap() else {
            panic!("expected clustered H100 forward without manual tiles accepted");
        };
        let Stage4FamilyPlan::Attention {
            block_q: cl_bq,
            block_kv: cl_bkv,
            stages: cl_st,
            ..
        } = Stage4FamilyPlan::decode(&h100_cl_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        assert_eq!((cl_bq, cl_bkv, cl_st), (64, 64, 2));
        let h100_cl_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: h100_cl_plan.backend_config,
            target: h100,
            operands: cl_ops(true),
            results: cl_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(h100_cl_compiled.launches[0].cluster_dims, [2, 1, 1]);

        // 6. B300 2-CTA `256x64, D=256` under `131_072 B` opt-in SMEM without explicit `stages`
        //    steps down from 2 stages (`148_480 B`) to 1 stage (`115_712 B <= 131_072 B`).
        let b300_tight_2cta = target(10, 3, true, 131_072, 8);
        let d256_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[2, 256, 256], laid),
                tensor(Dtype::Bf16, &[2, 256, 256], laid),
                tensor(Dtype::Bf16, &[2, 256, 256], laid),
            ]
        };
        let d256_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[2, 256, 256], laid),
                tensor(Dtype::F32, &[2, 256], laid),
                tensor(Dtype::F32, &[2, 256], laid),
            ]
        };
        let b300_2cta_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300_tight_2cta,
            operands: d256_ops(false),
            results: d256_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.0625)),
                ("block_q".into(), AttrValue::I64(256)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("cluster_ctas".into(), AttrValue::I64(2)),
                ("uses_cta_group_2".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(b300_2cta_plan) = plan_region(&b300_2cta_req).unwrap() else {
            panic!("expected B300 2-CTA 256x64 D=256 under 131072 B opt-in to step down to 1 stage");
        };
        let Stage4FamilyPlan::Attention { stages: st_2cta, .. } =
            Stage4FamilyPlan::decode(&b300_2cta_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        assert_eq!(st_2cta, 1);
        let b300_2cta_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: b300_2cta_plan.backend_config,
            target: b300_tight_2cta,
            operands: d256_ops(true),
            results: d256_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(b300_2cta_compiled.launches[0].cluster_dims, [2, 1, 1]);
        assert!(b300_2cta_compiled.launches[0].shared_memory_bytes <= 131_072);

        // Heads 88 wide, two CTAs a cluster, the tiles left to the picker: tiles of 96 columns, whose loads fill the 8 past
        // each head, each CTA's half of the values' 48 a swizzled row. The picker sizes the tiles, not the heads.
        let b300 = target(10, 3, true, 232_448, 8);
        let d88 = |laid: bool| -> (Vec<TensorDesc>, Vec<TensorDesc>) {
            let rows = |width: u64, dtype: Dtype| tensor(dtype, &[2, 512, width], laid);
            (
                vec![rows(88, Dtype::Bf16), rows(88, Dtype::Bf16), rows(88, Dtype::Bf16)],
                vec![rows(88, Dtype::F32), tensor(Dtype::F32, &[2, 512], laid), tensor(Dtype::F32, &[2, 512], laid)],
            )
        };
        let (operands, results) = d88(false);
        let d88_req = RegionPlanRequest {
            target: b300,
            operands,
            results,
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.10660035817780521)),
                ("cluster_ctas".into(), AttrValue::I64(2)),
                ("uses_cta_group_2".into(), AttrValue::Bool(true)),
            ],
            ..b300_2cta_req
        };
        let d88_plan = match plan_region(&d88_req).unwrap() {
            PlanOutcome::Accepted(plan) => plan,
            other => panic!("a 2-CTA forward of heads 88 wide declined: {other:?}"),
        };
        let Stage4FamilyPlan::Attention { head_dim: 88, value_dim: 88, .. } = Stage4FamilyPlan::decode(&d88_plan.backend_config).unwrap() else {
            panic!("expected an attention plan of heads 88 wide");
        };
        let (operands, results) = d88(true);
        let d88_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: d88_plan.backend_config,
            target: b300,
            operands,
            results,
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(d88_compiled.launches[0].cluster_dims, [2, 1, 1]);
    }

    #[test]
    fn attention_plan_abi_matches_emitted_and_omitted_results_enforce_grid_and_c96() {
        let b300 = target(10, 3, true, 232_448, 160);
        let h100 = target(9, 0, true, 232_448, 132);
        let facts = device_facts(TargetSm::Sm103a, b300.smem_per_block_optin, b300.sm_count).unwrap();

        // 1. Emission-free prefill attention planner matches emitted FormalKernelAbi (fwd, bwd, delta).
        for (direction, delta, dq_only) in [
            (AttentionDirection::Forward, false, false),
            (AttentionDirection::BackwardDkvDq, false, false),
            (AttentionDirection::BackwardDkvDq, true, true),
        ] {
            let spec = AttentionCodegenSpec {
                symbol: "rime_test_attn_abi_parity".into(),
                target_sm: TargetSm::Sm103a,
                direction,
                dtype: MmaDType::Bf16,
                block_q: 64,
                block_kv: 64,
                head_dim: 64,
                value_dim: 64,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Causal,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface {
                    heads: 4,
                    dq_only,
                    delta,
                    ..AttentionSurface::default()
                },
                kv_splits: 1,
                packed_heads: 1,
            };
            let planned = plan_attention_with_facts(&spec, facts).unwrap();
            let emitted = emit_attention_ptx_with_facts(&spec, facts).unwrap();
            let mut norm_emitted = emitted.formal_abi.clone();
            norm_emitted.starts = Default::default();
            norm_emitted.ptx_blake3 = [0u8; 32];
            assert_eq!(planned.formal_abi, norm_emitted);
            assert_eq!(planned.isa_plan.ptx_version, emitted.module.ptx_version);
        }

        // 3. H100 cluster_ctas=2 with Sq=192 and explicit block_q=64 produces grid.x=3 which
        // splits the 2-CTA cluster; omitted-results planning must decline via abi.rs grid check.
        let split_cluster_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 192, 64], false),
                tensor(Dtype::Bf16, &[4, 192, 64], false),
                tensor(Dtype::Bf16, &[4, 192, 64], false),
            ],
            results: Vec::new(),
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("none".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("block_q".into(), AttrValue::I64(64)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("stages".into(), AttrValue::I64(2)),
                ("cluster_ctas".into(), AttrValue::I64(2)),
            ],
            has_inplace_accumulator: false,
        };
        assert_eq!(
            crate::plan::plan_composite_output_dims(&split_cluster_req).unwrap(),
            None,
            "omitted-results plan must reject split cluster grid.x=3 for cluster_ctas=2"
        );

        // 4. Quantized attention decode accepts native S8 keys/values and native F8E8M0Fnu block32 scales.
        for (codes, kv_scales, kv_dt, sc_dt, sc_dims) in [
            ("s8", "token", Dtype::S8, Dtype::F32, vec![4, 2, 16]),
            ("e4m3", "block32", Dtype::F8E4M3Fn, Dtype::F8E8M0Fnu, vec![4, 2, 16, 4]),
        ] {
            let req = RegionPlanRequest {
                composite_name: crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                composite_version: 1,
                target: h100,
                operands: vec![
                    tensor(Dtype::Bf16, &[1, 1, 16, 128], false),
                    tensor(kv_dt, &[4, 2, 16, 128], false),
                    tensor(kv_dt, &[4, 2, 16, 128], false),
                    tensor(Dtype::S32, &[1], false),
                    tensor(Dtype::S32, &[1, 2], false),
                    tensor(sc_dt, &sc_dims, false),
                    tensor(sc_dt, &sc_dims, false),
                ],
                results: vec![
                    tensor(Dtype::Bf16, &[1, 1, 16, 128], false),
                    tensor(Dtype::F32, &[1, 16, 1], false),
                ],
                attrs: vec![
                    ("scale".into(), AttrValue::F64(0.08838834764831845)),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("page_size".into(), AttrValue::I64(16)),
                    ("kv_head_major_pages".into(), AttrValue::Bool(true)),
                    ("codes".into(), AttrValue::Str(codes.into())),
                    ("kv_scales".into(), AttrValue::Str(kv_scales.into())),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("quantized decode plan") else {
                panic!("quantized decode ({codes}, {kv_scales}) must accept native {kv_dt:?}/{sc_dt:?}");
            };
            if codes == "s8" {
                let mut ok_heads = req.clone();
                ok_heads.attrs.push(("heads".into(), AttrValue::I64(16)));
                assert!(
                    matches!(plan_region(&ok_heads).expect("matching heads"), PlanOutcome::Accepted(_)),
                    "paged s8 decode must accept explicit heads=16 matching Q[2]=16"
                );
                let mut bad_heads = req.clone();
                bad_heads.attrs.push(("heads".into(), AttrValue::I64(8)));
                assert!(
                    matches!(plan_region(&bad_heads).expect("mismatched heads"), PlanOutcome::Declined(_)),
                    "paged s8 decode must decline explicit heads=8 when Q[2]=16"
                );
            }
            let compile_req = CompileKernelRequest {
                backend_config: plan.backend_config,
                target: h100,
                operands: req
                    .operands
                    .into_iter()
                    .map(|t| tensor(t.dtype, &t.dims, true))
                    .collect(),
                results: req
                    .results
                    .into_iter()
                    .map(|t| tensor(t.dtype, &t.dims, true))
                    .collect(),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            };
            compile_kernel(&compile_req).expect("quantized decode compile");
        }
    }

    #[test]
    fn stage4_attention_bwd_d256_split_grads_packed_rope_admitted_on_hopper_and_blackwell() {
        // Exact packed gated wide-head (D=256, BF16 Q/K/V, F32 dO, spans+ids, query+key RoPE pullback)
        // two-pass backward that previously declined with SmemBudgetExceeded when halves took a separate 64 KiB slot.
        for (sm_major, sm_minor) in [(9u16, 0u16), (10, 0)] {
            let target = target(sm_major, sm_minor, true, 232_448, 8);
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[4, 6144, 16, 256], laid),
                    tensor(Dtype::Bf16, &[4, 6144, 4, 256], laid),
                    tensor(Dtype::Bf16, &[4, 6144, 4, 256], laid),
                    tensor(Dtype::F32, &[4, 6144, 16, 256], laid),
                    tensor(Dtype::F32, &[4, 16, 6144], laid),
                    tensor(Dtype::F32, &[4, 16, 6144], laid),
                    tensor(Dtype::F32, &[4, 16, 6144], laid),
                    tensor(Dtype::S32, &[4, 6144], laid),
                    tensor(Dtype::S32, &[4, 6144], laid),
                    tensor(Dtype::S32, &[4, 6144], laid),
                    tensor(Dtype::S32, &[4, 6144], laid),
                    tensor(Dtype::F32, &[4, 6144, 32], laid),
                    tensor(Dtype::F32, &[4, 6144, 32], laid),
                    tensor(Dtype::F32, &[4, 6144, 32], laid),
                    tensor(Dtype::F32, &[4, 6144, 32], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::F32, &[4, 6144, 16, 256], laid),
                    tensor(Dtype::F32, &[4, 6144, 4, 256], laid),
                    tensor(Dtype::F32, &[4, 6144, 4, 256], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("accurate".into(), AttrValue::Bool(false)),
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("heads".into(), AttrValue::I64(16)),
                    ("ids".into(), AttrValue::Bool(true)),
                    ("key_rope".into(), AttrValue::Bool(true)),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("output_only".into(), AttrValue::Bool(true)),
                    ("query_rope".into(), AttrValue::Bool(true)),
                    ("rope".into(), AttrValue::Str("half".into())),
                    ("rope_span".into(), AttrValue::Str("leading".into())),
                    ("rotary_dim".into(), AttrValue::I64(64)),
                    ("scale".into(), AttrValue::F64(0.0625)),
                    ("softcap".into(), AttrValue::Bool(false)),
                    ("spans".into(), AttrValue::Bool(true)),
                    ("uses_pdl".into(), AttrValue::Bool(false)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("d256 split_grads plan") else {
                panic!("sm_{sm_major}{sm_minor} must admit D=256 BF16 split_grads packed RoPE backward");
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("d256 split_grads compile");
            // P1-8 + precomputed row support: 1 prep launch + CM02-selected 1 or 2 backward passes (`B=4, Sq=6144`).
            assert_row_support_launches(&compiled, 1, 2, 4 * 4 * 6144);
            assert!(
                compiled.launches.iter().all(|launch| {
                    launch
                        .tma_descriptors
                        .iter()
                        .filter(|d| d.element_byte_width == 4)
                        .all(|d| d.data_type == 7)
                }),
                "FP32 dO/dQ TMA descriptors on sm_{sm_major}{sm_minor} must use exact Float32 (7), never lossy TFloat32 (11)"
            );

            // Full-occupancy causal D=256 split_grads RoPE (`B=8, S=512, Hq=16, Hkv=4` -> 256 CTAs):
            // pricing the 64 MiB `dQ` `zeroed_ret_indices[0]` clear lets 1-pass and 2-pass compete cleanly
            // on both Hopper and Blackwell, while pinning 1-pass (`64x64 st=1`) always emits `zeroed_output_indices = [0]`.
            let make_short_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[8, 512, 16, 256], laid),
                    tensor(Dtype::Bf16, &[8, 512, 4, 256], laid),
                    tensor(Dtype::Bf16, &[8, 512, 4, 256], laid),
                    tensor(Dtype::F32, &[8, 512, 16, 256], laid),
                    tensor(Dtype::F32, &[8, 16, 512], laid),
                    tensor(Dtype::F32, &[8, 16, 512], laid),
                    tensor(Dtype::F32, &[8, 16, 512], laid),
                    tensor(Dtype::S32, &[8, 512], laid),
                    tensor(Dtype::S32, &[8, 512], laid),
                    tensor(Dtype::S32, &[8, 512], laid),
                    tensor(Dtype::S32, &[8, 512], laid),
                    tensor(Dtype::F32, &[8, 512, 32], laid),
                    tensor(Dtype::F32, &[8, 512, 32], laid),
                    tensor(Dtype::F32, &[8, 512, 32], laid),
                    tensor(Dtype::F32, &[8, 512, 32], laid),
                ]
            };
            let make_short_rets = |laid: bool| {
                vec![
                    tensor(Dtype::F32, &[8, 512, 16, 256], laid),
                    tensor(Dtype::F32, &[8, 512, 4, 256], laid),
                    tensor(Dtype::F32, &[8, 512, 4, 256], laid),
                ]
            };
            let mut short_req = req.clone();
            short_req.operands = make_short_ops(false);
            short_req.results = make_short_rets(false);
            for (k, v) in &mut short_req.attrs {
                if k == "mask" {
                    *v = AttrValue::Str("causal".into());
                }
            }
            let PlanOutcome::Accepted(short_plan) = plan_region(&short_req).expect("short d256 rope plan") else {
                panic!("sm_{sm_major}{sm_minor} must admit causal S=512 D=256 split_grads RoPE backward");
            };
            let Stage4FamilyPlan::Attention { surface: short_surf, .. } =
                Stage4FamilyPlan::decode(&short_plan.backend_config).unwrap()
            else {
                panic!("expected Attention plan");
            };
            let short_compiled = compile_kernel(&CompileKernelRequest {
                backend_config: short_plan.backend_config,
                target,
                operands: make_short_ops(true),
                results: make_short_rets(true),
                output_aliases: short_plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("short d256 rope compile");
            let want_bwd = if short_surf.separate_dq { 2 } else { 1 };
            assert_row_support_launches(&short_compiled, want_bwd, want_bwd, 4 * 8 * 512);
            if short_surf.separate_dq {
                assert!(short_compiled.launches[1].zeroed_output_indices.is_empty());
                let want_dkv_zeroed = if short_surf.gqa_splits > 1 { vec![1, 2] } else { vec![] };
                assert_eq!(short_compiled.launches[2].zeroed_output_indices, want_dkv_zeroed);
            } else {
                let want_zeroed = if short_surf.gqa_splits > 1 { vec![0, 1, 2] } else { vec![0] };
                assert_eq!(short_compiled.launches[1].zeroed_output_indices, want_zeroed);
            }
            let mut pin1_req = short_req.clone();
            pin1_req.attrs.extend([
                ("block_q".into(), AttrValue::I64(64)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("stages".into(), AttrValue::I64(1)),
            ]);
            let PlanOutcome::Accepted(pin1_plan) = plan_region(&pin1_req).expect("pinned 1-pass plan") else {
                panic!("sm_{sm_major}{sm_minor} pinned 1-pass causal S=512 D=256 split_grads RoPE must be admitted");
            };
            let pin1_compiled = compile_kernel(&CompileKernelRequest {
                backend_config: pin1_plan.backend_config,
                target,
                operands: make_short_ops(true),
                results: make_short_rets(true),
                output_aliases: pin1_plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("pinned 1-pass compile");
            assert_row_support_launches(&pin1_compiled, 1, 1, 4 * 8 * 512);
            assert_eq!(pin1_compiled.launches[1].zeroed_output_indices, vec![0]);

            // Deterministic mode keeps prep + two passes (`BackwardDq` + `BackwardDkvDq`) with zero atomics.
            let mut det_req = req;
            det_req.attrs.push(("deterministic".into(), AttrValue::Bool(true)));
            let PlanOutcome::Accepted(det_plan) = plan_region(&det_req).expect("d256 det plan") else {
                panic!("sm_{sm_major}{sm_minor} must admit deterministic D=256 BF16 split_grads packed RoPE backward");
            };
            let det_compiled = compile_kernel(&CompileKernelRequest {
                backend_config: det_plan.backend_config,
                target,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: det_plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("d256 det compile");
            assert_row_support_launches(&det_compiled, 2, 2, 4 * 4 * 6144);

            // Per-head `[B, Hq, K]` and broadcast `[B, 1, K]` key_ids roundtrip through XLA plan/compile,
            // while mismatched head counts `[B, 3, K]` decline cleanly.
            for (head_axis, want_ok) in [(16u64, true), (1u64, true), (3u64, false)] {
                let mut kh_ops = make_short_ops(false);
                kh_ops[10] = tensor(Dtype::S32, &[8, head_axis, 512], false);
                let mut kh_req = short_req.clone();
                kh_req.operands = kh_ops;
                match plan_region(&kh_req).expect("key_id_heads plan") {
                    PlanOutcome::Accepted(kh_plan) if want_ok => {
                        let Stage4FamilyPlan::Attention { surface: kh_surf, .. } =
                            Stage4FamilyPlan::decode(&kh_plan.backend_config).unwrap()
                        else {
                            panic!("expected Attention plan");
                        };
                        assert_eq!(kh_surf.key_id_heads, Some(head_axis as u32));
                        let mut kh_laid = make_short_ops(true);
                        kh_laid[10] = tensor(Dtype::S32, &[8, head_axis, 512], true);
                        let kh_compiled = compile_kernel(&CompileKernelRequest {
                            backend_config: kh_plan.backend_config,
                            target,
                            operands: kh_laid,
                            results: make_short_rets(true),
                            output_aliases: kh_plan.output_aliases,
                            ptxas_path: None,
                            scratch_dir: None,
                        })
                        .expect("key_id_heads compile");
                        assert!(!kh_compiled.launches.is_empty());
                    }
                    PlanOutcome::Declined(_) if !want_ok => {}
                    other => panic!("key_id_heads={head_axis} want_ok={want_ok}: unexpected {other:?}"),
                }
            }
        }
    }

    /// P1-5 & P1-6: decode forward supports `batch = 65_536` flattened queries via `grid.x = batch`,
    /// and packs non-power-of-2 GQA ratios (Qwen `28/4`, GQA=7) into one KV walk (`grid.z = 4`, `packed_heads = 7`).
    #[test]
    fn stage4_decode_supports_65536_batch_and_gqa7_partial_pack() {
        let a100 = target(8, 0, false, 166_912, 108);
        let h100 = target(9, 0, true, 232_448, 132);
        let b200 = target(10, 0, true, 232_448, 148);

        // P1-5: 65,536 flattened batch rows on decode direct (`grid.x = 65536`, `grid.y = 1`).
        for dev in [a100, h100, b200] {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[65_536, 1, 8, 128], laid),
                    tensor(Dtype::Bf16, &[65_536, 64, 1, 128], laid),
                    tensor(Dtype::Bf16, &[65_536, 64, 1, 128], laid),
                    tensor(Dtype::S32, &[65_536], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[65_536, 1, 8, 128], laid),
                    tensor(Dtype::F32, &[65_536, 8, 1], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                composite_version: 1,
                target: dev,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("scale".into(), AttrValue::F64(0.08838834764831845)),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("softcap".into(), AttrValue::Bool(false)),
                    ("accurate".into(), AttrValue::Bool(false)),
                    ("uses_pdl".into(), AttrValue::Bool(false)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("65536 batch decode plan") else {
                panic!("P1-5: decode direct must admit batch=65536 on sm_{}{}", dev.sm_major, dev.sm_minor);
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("65536 batch decode compile");
            if dev.sm_major >= 10 {
                // Blackwell direct decode clamps grid.y persistently across resident SM slots (2 * sm_count).
                assert_eq!(compiled.launches[0].grid_dims, [1, 2 * dev.sm_count, 1]);
            } else {
                assert_eq!(compiled.launches[0].grid_dims, [65_536, 1, 1]);
            }
        }

        // P1-6: Qwen 28/4 (GQA=7) packs all 7 query heads per KV head (`grid.z = 4`, single KV walk).
        for dev in [a100, h100, b200] {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[4, 10, 28, 128], laid),
                    tensor(Dtype::Bf16, &[4, 128, 4, 128], laid),
                    tensor(Dtype::Bf16, &[4, 128, 4, 128], laid),
                    tensor(Dtype::S32, &[4], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[4, 10, 28, 128], laid),
                    tensor(Dtype::F32, &[4, 28, 10], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                composite_version: 1,
                target: dev,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("scale".into(), AttrValue::F64(0.08838834764831845)),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("softcap".into(), AttrValue::Bool(false)),
                    ("accurate".into(), AttrValue::Bool(false)),
                    ("uses_pdl".into(), AttrValue::Bool(false)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("gqa7 decode plan") else {
                panic!("P1-6: Qwen 28/4 GQA=7 decode must admit on sm_{}{}", dev.sm_major, dev.sm_minor);
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).expect("decode plan");
            let Stage4FamilyPlan::Attention { packed_heads, block_q, .. } = decoded else {
                panic!("expected Stage4FamilyPlan::Attention");
            };
            assert_eq!(packed_heads, 7, "Qwen 28/4 must pack all 7 heads per KV head");
            let expected_q_tiles = 10u32.div_ceil(block_q / 7);
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("gqa7 decode compile");
            assert_eq!(compiled.launches[0].grid_dims, [expected_q_tiles, 4, 4]);
        }

        // P1-5 orientation preservation: large `seq_q = 131_072` with `batch = 1, Hq = 64, Hkv = 1, D = 64`
        // keeps natural `[q_blks >= 65536, batch = 1, hkv = 1]` (`batch_on_x = false`) on `Sm80` instead of
        // overflowing `grid.y` even when `block_q = 128` packs 2 query tokens per CTA.
        {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[1, 131_072, 64, 64], laid),
                    tensor(Dtype::Bf16, &[1, 65_536, 1, 64], laid),
                    tensor(Dtype::Bf16, &[1, 65_536, 1, 64], laid),
                    tensor(Dtype::S32, &[1], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[1, 131_072, 64, 64], laid),
                    tensor(Dtype::F32, &[1, 64, 131_072], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                composite_version: 1,
                target: a100,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("scale".into(), AttrValue::F64(0.125)),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("softcap".into(), AttrValue::Bool(false)),
                    ("accurate".into(), AttrValue::Bool(false)),
                    ("uses_pdl".into(), AttrValue::Bool(false)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("131072 seq_q decode plan") else {
                panic!("Sm80 B=1 Hq=64/1 Sq=131072 Skv=65536 D=64 decode must remain accepted");
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).expect("decode plan");
            let Stage4FamilyPlan::Attention { surface, packed_heads, block_q, .. } = decoded else {
                panic!("expected Stage4FamilyPlan::Attention");
            };
            assert!(!surface.batch_on_x);
            assert_eq!(packed_heads, 64);
            let expected_q_tiles = 131_072u32.div_ceil(block_q / packed_heads);
            assert!(expected_q_tiles > 65_535, "fixture must exceed 16-bit grid.y");
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: a100,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("131072 seq_q decode compile");
            assert_eq!(compiled.launches[0].grid_dims, [expected_q_tiles, 1, 1]);
        }

        // P1-5 sparse latent prefill shape (`sm90 B=65536 Sq=1 Hq=16 Hkv=1 D=192 V=128`):
        // admits with `batch_on_x = true` (`grid.x = 65536`).
        {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[65_536, 1, 16, 192], laid),
                    tensor(Dtype::Bf16, &[65_536, 64, 1, 192], laid),
                    tensor(Dtype::Bf16, &[65_536, 64, 1, 128], laid),
                    tensor(Dtype::S32, &[65_536], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[65_536, 1, 16, 128], laid),
                    tensor(Dtype::F32, &[65_536, 16, 1], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: crate::stage4_attention::COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                composite_version: 1,
                target: h100,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("scale".into(), AttrValue::F64(0.07216878364870323)),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("softcap".into(), AttrValue::Bool(false)),
                    ("accurate".into(), AttrValue::Bool(false)),
                    ("uses_pdl".into(), AttrValue::Bool(false)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("sm90 sparse latent decode plan") else {
                panic!("sm90 B=65536 Sq=1 Hq=16/1 D=192 V=128 decode must be accepted");
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).expect("decode plan");
            let Stage4FamilyPlan::Attention { surface, .. } = decoded else {
                panic!("expected Stage4FamilyPlan::Attention");
            };
            assert!(surface.batch_on_x);
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: h100,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("sm90 sparse latent decode compile");
            assert_eq!(compiled.launches[0].grid_dims, [65_536, 1, 1]);
        }

        // P1-8 full-pin rescue: `Sm80 D=Dv=64, Q=KV=32, stages=1, swizzle=none, half-split rotary_dim=64`
        // launches 128 threads (`WarpGrid 2x2`, splitting D=64 into 32+32), so single-pass query RoPE
        // declines and full-pin rescue cleanly selects two-pass (`separate_dq = true`, 2 launches).
        {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[1, 64, 4, 64], laid),
                    tensor(Dtype::Bf16, &[1, 64, 4, 64], laid),
                    tensor(Dtype::Bf16, &[1, 64, 4, 64], laid),
                    tensor(Dtype::Bf16, &[1, 64, 4, 64], laid),
                    tensor(Dtype::F32, &[1, 4, 64], laid),
                    tensor(Dtype::F32, &[1, 4, 64], laid),
                    tensor(Dtype::F32, &[1, 4, 64], laid),
                    tensor(Dtype::F32, &[1, 64, 32], laid),
                    tensor(Dtype::F32, &[1, 64, 32], laid),
                    tensor(Dtype::F32, &[1, 64, 32], laid),
                    tensor(Dtype::F32, &[1, 64, 32], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::F32, &[1, 64, 4, 64], laid),
                    tensor(Dtype::F32, &[1, 64, 4, 64], laid),
                    tensor(Dtype::F32, &[1, 64, 4, 64], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: a100,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(4)),
                    ("mask".into(), AttrValue::Str("full".into())),
                    ("scale".into(), AttrValue::F64(0.125)),
                    ("rope".into(), AttrValue::Str("half".into())),
                    ("rotary_dim".into(), AttrValue::I64(64)),
                    ("query_rope".into(), AttrValue::Bool(true)),
                    ("key_rope".into(), AttrValue::Bool(true)),
                    ("block_q".into(), AttrValue::I64(32)),
                    ("block_kv".into(), AttrValue::I64(32)),
                    ("stages".into(), AttrValue::I64(2)),
                    ("swizzle".into(), AttrValue::Str("none".into())),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("sm80 full-pin rope rescue plan") else {
                panic!("Sm80 full-pin Q=KV=32 D=64 half-split rotary_dim=64 must rescue to two-pass");
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: a100,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("sm80 full-pin rope rescue compile");
            assert_eq!(compiled.launches.len(), 2, "cross-part Sm80 32x32 D=64 RoPE must rescue to 2 passes");
        }

        let compile_b200 = |plan: crate::wire::RegionPlanResponse, operands, results| {
            compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b200,
                operands,
                results,
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("b200 attention compile")
        };

        // Blackwell `cta_group::2` single-pass 128x128 backward (`D=256 st=1` and `D=128 st=2`):
        // plans, wire round-trips, and compiles with `required_cluster == [2, 1, 1]`.
        let make_bwd_io = |b: u64, s: u64, hq: u64, hkv: u64, hd_u: u64, laid: bool| {
            let ops = vec![
                tensor(Dtype::Bf16, &[b, s, hq, hd_u], laid),
                tensor(Dtype::Bf16, &[b, s, hkv, hd_u], laid),
                tensor(Dtype::Bf16, &[b, s, hkv, hd_u], laid),
                tensor(Dtype::Bf16, &[b, s, hq, hd_u], laid),
                tensor(Dtype::F32, &[b, hq, s], laid),
                tensor(Dtype::F32, &[b, hq, s], laid),
                tensor(Dtype::F32, &[b, hq, s], laid),
                tensor(Dtype::F32, &[b, s, hq, hd_u], laid),
            ];
            let rets = vec![
                tensor(Dtype::F32, &[b, s, hq, hd_u], laid),
                tensor(Dtype::F32, &[b, s, hkv, hd_u], laid),
                tensor(Dtype::F32, &[b, s, hkv, hd_u], laid),
            ];
            (ops, rets)
        };
        for (hd, want_st) in [(256u32, 1u32), (128, 2)] {
            let hd_u = u64::from(hd);
            let (ops0, rets0) = make_bwd_io(1, 256, 8, 2, hd_u, false);
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: b200,
                operands: ops0,
                results: rets0,
                attrs: vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(8)),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(1.0 / f64::from(hd).sqrt())),
                    ("cluster_ctas".into(), AttrValue::I64(2)),
                    ("uses_cta_group_2".into(), AttrValue::Bool(true)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("b200 pair bwd plan") else {
                panic!("B200 cta_group::2 backward D={hd} must be accepted");
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).expect("decode pair bwd plan");
            let Stage4FamilyPlan::Attention { block_q, block_kv, stages, cluster_ctas, uses_cta_group_2, .. } = decoded else {
                panic!("expected Attention plan");
            };
            assert_eq!((block_q, block_kv, stages, cluster_ctas, uses_cta_group_2), (128, 128, want_st, 2, true));
            let (ops1, rets1) = make_bwd_io(1, 256, 8, 2, hd_u, true);
            let compiled = compile_b200(plan, ops1, rets1);
            assert_eq!(compiled.launches.len(), 1);
            assert_eq!(compiled.launches[0].cluster_dims, [2, 1, 1]);

            // Unpinned Blackwell training backward automatically selects `cta_group::2` 128x128 via CM02,
            // while an explicit `cluster_ctas=1` or `uses_cta_group_2=false` pin stays on 1-CTA.
            let (auto_ops0, auto_rets0) = make_bwd_io(2, 2048, 32, 8, hd_u, false);
            let auto_req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: b200,
                operands: auto_ops0,
                results: auto_rets0,
                attrs: vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(32)),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(1.0 / f64::from(hd).sqrt())),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(auto_plan) = plan_region(&auto_req).expect("auto b200 pair bwd plan") else {
                panic!("auto B200 backward D={hd} must be accepted");
            };
            let Stage4FamilyPlan::Attention {
                block_q: abq,
                block_kv: abkv,
                stages: ast,
                cluster_ctas: actas,
                uses_cta_group_2: acg2,
                ..
            } = Stage4FamilyPlan::decode(&auto_plan.backend_config).unwrap()
            else {
                panic!("expected Attention plan");
            };
            let want_auto = if hd == 256 { (128, 128, 1, 2, true) } else { (128, 128, 1, 1, false) };
            assert_eq!(
                (abq, abkv, ast, actas, acg2),
                want_auto,
                "unpinned B200 D={hd} backward schedule mismatch"
            );
            let (auto_ops1, auto_rets1) = make_bwd_io(2, 2048, 32, 8, hd_u, true);
            let auto_compiled = compile_b200(auto_plan, auto_ops1, auto_rets1);
            assert_eq!(auto_compiled.launches.len(), 1);
            assert_eq!(
                auto_compiled.launches[0].cluster_dims,
                if want_auto.3 > 1 { [want_auto.3, 1, 1] } else { [0, 0, 0] }
            );

            for pin in [("cluster_ctas", AttrValue::I64(1)), ("uses_cta_group_2", AttrValue::Bool(false))] {
                let mut pinned_req = auto_req.clone();
                pinned_req.attrs.push((pin.0.into(), pin.1));
                let PlanOutcome::Accepted(pinned_plan) = plan_region(&pinned_req).expect("pinned 1-cta bwd plan") else {
                    panic!("pinned 1-CTA B200 backward D={hd} must be accepted");
                };
                let Stage4FamilyPlan::Attention { cluster_ctas: pctas, uses_cta_group_2: pcg2, .. } =
                    Stage4FamilyPlan::decode(&pinned_plan.backend_config).unwrap()
                else {
                    panic!("expected Attention plan");
                };
                assert_eq!((pctas, pcg2), (1, false), "explicit {} pin must stay on 1-CTA", pin.0);
            }
        }

        // Blackwell sparse `spans.bits` D=256 forward auto-selects `128x64 st=2` (`split_kv_d256` + `fwd_sparse_meta`)
        // via pure cost-model ranking at saturated QSA geometry (`B=1, S=1024, Hq=32, Hkv=8, D=256`).
        {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[1, 1024, 32, 256], laid),
                    tensor(Dtype::Bf16, &[1, 1024, 8, 256], laid),
                    tensor(Dtype::Bf16, &[1, 1024, 8, 256], laid),
                    tensor(Dtype::S32, &[1, 1024], laid),
                    tensor(Dtype::S32, &[1, 1024], laid),
                    tensor(Dtype::S32, &[1, 1024], laid),
                    tensor(Dtype::S32, &[1, 1024], laid),
                    tensor(Dtype::S32, &[1, 32, 1024], laid),
                ]
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::F32, &[1, 1024, 32, 256], laid),
                    tensor(Dtype::F32, &[1, 32, 1024], laid),
                    tensor(Dtype::F32, &[1, 32, 1024], laid),
                ]
            };
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: b200,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("direction".into(), AttrValue::Str("forward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(32)),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(0.0625)),
                    ("spans".into(), AttrValue::Bool(true)),
                    ("runs".into(), AttrValue::I64(1)),
                    ("ids".into(), AttrValue::Bool(true)),
                    ("bits".into(), AttrValue::Bool(true)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("b200 sparse d256 fwd plan") else {
                panic!("B200 sparse D=256 forward must be accepted");
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).expect("decode sparse fwd plan");
            let Stage4FamilyPlan::Attention { block_q, block_kv, stages, .. } = decoded else {
                panic!("expected Attention plan");
            };
            assert_eq!((block_q, block_kv, stages), (128, 64, 2));
            let compiled = compile_b200(plan, make_ops(true), make_rets(true));
            assert_eq!(compiled.launches[0].shared_memory_bytes, 227 * 1024);
        }

        // Sparse `output_only=true` backward prepends warp-parallel `row_support` scratch launch and reads
        // `ptr_row_support` in `O(1)` inside every backward pass (zero `L_SUPPORT_FIND_` per-KV-tile scan).
        for (ids, kid_heads, want_h_eff) in [(true, None, 1u64), (true, Some(8i64), 8u64), (false, None, 1u64)] {
            let make_ops = |laid: bool| {
                let mut ops = vec![
                    tensor(Dtype::Bf16, &[2, 256, 8, 64], laid),
                    tensor(Dtype::Bf16, &[2, 256, 2, 64], laid),
                    tensor(Dtype::Bf16, &[2, 256, 2, 64], laid),
                    tensor(Dtype::Bf16, &[2, 256, 8, 64], laid),
                    tensor(Dtype::F32, &[2, 8, 256], laid),
                    tensor(Dtype::F32, &[2, 8, 256], laid),
                    tensor(Dtype::F32, &[2, 8, 256], laid),
                    tensor(Dtype::F32, &[2, 256, 8, 64], laid),
                    tensor(Dtype::S32, &[2, 256], laid),
                    tensor(Dtype::S32, &[2, 256], laid),
                ];
                if ids {
                    ops.push(tensor(Dtype::S32, &[2, 256], laid));
                    if let Some(h) = kid_heads {
                        ops.push(tensor(Dtype::S32, &[2, h as u64, 256], laid));
                    } else {
                        ops.push(tensor(Dtype::S32, &[2, 256], laid));
                    }
                }
                ops.push(tensor(Dtype::S32, &[2, 8, 256], laid));
                ops
            };
            let make_rets = |laid: bool| {
                vec![
                    tensor(Dtype::F32, &[2, 256, 8, 64], laid),
                    tensor(Dtype::F32, &[2, 256, 2, 64], laid),
                    tensor(Dtype::F32, &[2, 256, 2, 64], laid),
                ]
            };
            let attrs = vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(8)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("output_only".into(), AttrValue::Bool(true)),
                ("spans".into(), AttrValue::Bool(true)),
                ("runs".into(), AttrValue::I64(1)),
                ("ids".into(), AttrValue::Bool(ids)),
                ("bits".into(), AttrValue::Bool(true)),
            ];
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(), composite_version: 1, target: b200,
                operands: make_ops(false), results: make_rets(false), attrs, has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("b200 output_only sparse bwd plan") else {
                panic!("B200 sparse output_only backward must be accepted");
            };
            let want_bytes = 4 * want_h_eff * 2 * 256;
            assert_eq!(plan.scratch_buffers.len(), 1);
            assert_eq!(plan.scratch_buffers[0].size_bytes, want_bytes);
            if !ids {
                let with_abi = crate::compile::compile_kernel_with_abi(&CompileKernelRequest {
                    backend_config: plan.backend_config.clone(),
                    target: b200,
                    operands: make_ops(true),
                    results: make_rets(true),
                    output_aliases: plan.output_aliases.clone(),
                    ptxas_path: None,
                    scratch_dir: None,
                })
                .expect("bits-only sparse output_only backward with ScalarU32 row_support");
                assert_eq!(with_abi.emitted[0].scalars, vec![KernelParamBinding::ScalarU32(256)]);
                crate::compile::certify_compiled_pipelines(&[(&[&with_abi], 1.0)], 0)
                    .expect("certify_compiled_pipelines must accept ScalarU32 EmittedKernel");
            }
            let compiled = compile_b200(plan, make_ops(true), make_rets(true));
            assert_row_support_launches(&compiled, 1, 2, want_bytes);
        }
    }

    /// R10: CM02 compares the actual admitted one-pass atomic backward against the admitted stationary-`dQ`
    /// schedule and propagates the chosen ownership (`separate_dq` + independent `dq_tile`) through wire encoding,
    /// ABI operand projection, output aliases, and compilation.
    #[test]
    fn stage4_attention_bwd_r10_cost_selected_separate_dq_plans_and_compiles() {
        let h100 = target(9, 0, true, 232_448, 132);
        let b200 = target(10, 0, true, 232_448, 148);

        // 1. Ordinary `grads="dq"` (dq_only) backward on H100 & B200: stationary BackwardDq matches FLOPs while
        //    eliminating global dQ atomic reductions, so CM02 selects `separate_dq = true` (1 launch, 0 aliases,
        //    dropping the caller's unused `dQ_zeros` operand via `pass_operand_indices`).
        for dev in [h100, b200] {
            let make_ops = |laid: bool| {
                vec![
                    tensor(Dtype::Bf16, &[2, 2048, 8, 128], laid),
                    tensor(Dtype::Bf16, &[2, 2048, 2, 128], laid),
                    tensor(Dtype::Bf16, &[2, 2048, 2, 128], laid),
                    tensor(Dtype::Bf16, &[2, 2048, 8, 128], laid),
                    tensor(Dtype::F32, &[2, 8, 2048], laid),
                    tensor(Dtype::F32, &[2, 8, 2048], laid),
                    tensor(Dtype::F32, &[2, 8, 2048], laid),
                    tensor(Dtype::F32, &[2, 2048, 8, 128], laid), // caller's dQ_zeros
                ]
            };
            let make_rets = |laid: bool| vec![tensor(Dtype::F32, &[2, 2048, 8, 128], laid)];
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: dev,
                operands: make_ops(false),
                results: make_rets(false),
                attrs: vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("grads".into(), AttrValue::Str("dq".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(8)),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&req).expect("R10 dq_only plan") else {
                panic!("expected R10 dq_only backward accepted on sm_{}{}", dev.sm_major, dev.sm_minor);
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).unwrap();
            let Stage4FamilyPlan::Attention { surface, .. } = &decoded else {
                panic!("expected Attention plan");
            };
            assert!(surface.separate_dq, "CM02 must pick stationary BackwardDq for dq_only on sm_{}{}", dev.sm_major, dev.sm_minor);
            assert!(plan.output_aliases.is_empty(), "stationary BackwardDq needs zero dQ_zeros alias");
            assert_eq!(decoded.encode(), plan.backend_config);

            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: make_ops(true),
                results: make_rets(true),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("R10 dq_only compile");
            assert_eq!(compiled.launches.len(), 1);
        }

        // 2. Two-pass `separate_dq = true` with independent `dq_tile` AND dense `bias_grads = true` remaps
        //    `dbias_zeros` alias past the omitted `dQ_zeros` slot cleanly across wire roundtrip, planning, and compile.
        let make_bias_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[1, 128, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 128, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 128, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 128, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 128], laid),
                tensor(Dtype::F32, &[1, 4, 128], laid),
                tensor(Dtype::F32, &[1, 4, 128], laid),
                tensor(Dtype::F32, &[1, 128, 4, 64], laid), // 7: caller's unused dQ_zeros
                tensor(Dtype::F32, &[1, 4, 128, 128], laid), // 8: dense bias
                tensor(Dtype::F32, &[1, 4, 128, 128], laid), // 9: dbias_zeros
            ]
        };
        let make_bias_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[1, 128, 4, 64], laid),
                tensor(Dtype::F32, &[1, 128, 4, 64], laid),
                tensor(Dtype::F32, &[1, 128, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 128, 128], laid),
            ]
        };
        let two_pass_plan = Stage4FamilyPlan::Attention {
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 4,
                bias: Some(Bias::Dense { rows: true, heads: true }),
                bias_grads: true,
                separate_dq: true,
                ..AttentionSurface::default()
            },
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            scale_log2e_bits: (0.125f32 * std::f32::consts::LOG2_E).to_bits(),
            softcap_val_bits: None,
            fill_bits: None,
            kv_splits: 1,
            packed_heads: 1,
            dq_tile: Some((64, 64, 2)),
        };
        let encoded = two_pass_plan.encode();
        assert_eq!(Stage4FamilyPlan::decode(&encoded).unwrap(), two_pass_plan);
        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: encoded,
            target: h100,
            operands: make_bias_ops(true),
            results: make_bias_rets(true),
            output_aliases: vec![OutputAlias { result_index: 3, operand_index: 9 }],
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("R10 two-pass with remapped dbias alias compiles cleanly");
        assert_eq!(compiled.launches.len(), 2);

        // 3. Negative wire checks: reject `separate_dq` on Forward and reject `dq_tile` on one-pass plans.
        let mut bad_fwd = two_pass_plan.clone();
        if let Stage4FamilyPlan::Attention { direction, .. } = &mut bad_fwd {
            *direction = AttentionDirection::Forward;
        }
        assert!(Stage4FamilyPlan::decode(&bad_fwd.encode()).is_err());
        let mut bad_dq_tile = two_pass_plan;
        if let Stage4FamilyPlan::Attention { surface, .. } = &mut bad_dq_tile {
            surface.separate_dq = false;
        }
        assert!(Stage4FamilyPlan::decode(&bad_dq_tile.encode()).is_err());

        // 4. `grads="dq"` + `bias="separable", bias_grads=true`: automatic R10 stays one-pass (1 launch owning dQ +
        //    both separable bias grads); forced two-pass (`deterministic=true`) is accepted and splits ownership cleanly
        //    across Pass 0 (`BackwardDq`: dQ + row bias grads) and bias-only Pass 1 (`BackwardDkvDq`: col bias grads,
        //    zero dK/dV/dQ outputs).
        let sep_ops = |laid: bool, deterministic: bool| {
            let mut ops = vec![
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
            ];
            if !deterministic {
                ops.push(tensor(Dtype::F32, &[1, 256, 4, 64], laid)); // dQ_zeros
            }
            ops.extend([
                tensor(Dtype::F32, &[1, 4, 256], laid), // bias_rows
                tensor(Dtype::F32, &[1, 4, 256], laid), // bias_cols
                tensor(Dtype::F32, &[1, 4, 256], laid), // dbias_rows_zeros
                tensor(Dtype::F32, &[1, 4, 256], laid), // dbias_cols_zeros
            ]);
            ops
        };
        let sep_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
            ]
        };
        let sep_auto = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: sep_ops(false, false),
            results: sep_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("grads".into(), AttrValue::Str("dq".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(4)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("bias".into(), AttrValue::Str("separable".into())),
                ("bias_grads".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(sep_plan) = plan_region(&sep_auto).expect("sep dq_only auto plan") else {
            panic!("expected dq_only + separable bias_grads accepted");
        };
        let Stage4FamilyPlan::Attention { surface: sep_surf, dq_tile: sep_auto_dq, .. } =
            Stage4FamilyPlan::decode(&sep_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        if sep_surf.separate_dq {
            assert!(sep_auto_dq.is_some());
            assert_eq!(
                sep_plan.output_aliases,
                vec![
                    OutputAlias { result_index: 1, operand_index: 10 },
                    OutputAlias { result_index: 2, operand_index: 11 },
                ],
                "two-pass winner owns dbias_rows + dbias_cols aliases (omitting unused dQ_zeros)"
            );
        } else {
            assert!(sep_auto_dq.is_none());
            assert_eq!(
                sep_plan.output_aliases,
                vec![
                    OutputAlias { result_index: 0, operand_index: 7 },
                    OutputAlias { result_index: 1, operand_index: 10 },
                    OutputAlias { result_index: 2, operand_index: 11 },
                ],
                "one-pass winner owns dQ + dbias_rows + dbias_cols aliases"
            );
        }
        let sep_auto_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: sep_plan.backend_config,
            target: h100,
            operands: sep_ops(true, false),
            results: sep_rets(true),
            output_aliases: sep_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("sep dq_only auto compile");
        assert_eq!(sep_auto_compiled.launches.len(), if sep_surf.separate_dq { 2 } else { 1 });

        let mut sep_det = sep_auto;
        sep_det.operands = sep_ops(false, true);
        sep_det.attrs.push(("deterministic".into(), AttrValue::Bool(true)));
        let PlanOutcome::Accepted(sep_det_plan) = plan_region(&sep_det).expect("det sep dq_only plan") else {
            panic!("forced deterministic dq_only + separable bias_grads must accept via BackwardDq + bias-only key walk");
        };
        assert_eq!(sep_det_plan.output_aliases.len(), 2, "two-pass owns dbias_rows + dbias_cols aliases (no dQ_zeros)");
        let sep_det_decoded = Stage4FamilyPlan::decode(&sep_det_plan.backend_config).unwrap();
        let Stage4FamilyPlan::Attention { dq_tile: sep_dq_tile, .. } = sep_det_decoded else {
            panic!("expected Attention plan");
        };
        assert!(sep_dq_tile.is_some(), "two-pass with key walk persists admitted dq_tile");
        let sep_det_facts = device_facts(TargetSm::Sm90a, h100.smem_per_block_optin, h100.sm_count).unwrap();
        let sep_det_passes = sep_det_decoded.attention_passes(&sep_det_plan.backend_config, sep_det_facts).unwrap();
        assert_eq!(sep_det_passes.len(), 2);
        assert_eq!(sep_det_passes[0].0.direction, AttentionDirection::BackwardDq);
        assert_eq!(sep_det_passes[0].1, vec![0, 1, 2]);
        assert_eq!(sep_det_passes[1].0.direction, AttentionDirection::BackwardDkvDq);
        assert!(sep_det_passes[1].0.surface.dq_only && sep_det_passes[1].0.surface.bias_grads);
        assert_eq!(sep_det_passes[1].1, vec![1, 2], "bias-only key walk writes no dK/dV/dQ");
        let sep_det_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: sep_det_plan.backend_config,
            target: h100,
            operands: sep_ops(true, true),
            results: sep_rets(true),
            output_aliases: sep_det_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("det sep dq_only compile");
        assert_eq!(sep_det_compiled.launches.len(), 2);

        // 5. Forced two-pass `grads="dq", deterministic=true` (no bias_grads) ranks `BackwardDq` directly
        //    instead of hitting `BackwardDkvDq && dq_only && two_passes`, emits 1 launch and compiles cleanly.
        let det_dq_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
            ]
        };
        let det_dq_rets = |laid: bool| vec![tensor(Dtype::F32, &[1, 256, 4, 64], laid)];
        let det_dq_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: det_dq_ops(false),
            results: det_dq_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("grads".into(), AttrValue::Str("dq".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(4)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("deterministic".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(det_dq_plan) = plan_region(&det_dq_req).expect("det dq_only plan") else {
            panic!("forced deterministic dq_only (no bias_grads) must plan via BackwardDq directly");
        };
        assert!(det_dq_plan.output_aliases.is_empty());
        let det_dq_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: det_dq_plan.backend_config,
            target: h100,
            operands: det_dq_ops(true),
            results: det_dq_rets(true),
            output_aliases: det_dq_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("det dq_only compile");
        assert_eq!(det_dq_compiled.launches.len(), 1);

        // 6. Ordered query-shared band bias (`deterministic=true, Band{queries:false}`): when `dq_tile.block_kv`
        //    is smaller than `dkv.block_kv` (64 vs 128), Pass 0 (`BackwardDq`) carries zero scratch specs and Pass 1
        //    (`BackwardDkvDq`, the actual bias writer) owns the scratch binding cleanly.
        let band_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::Bf16, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 256], laid),
                tensor(Dtype::F32, &[1, 4, 1, 32], laid), // query-shared band bias
                tensor(Dtype::S32, &[1, 256], laid),       // band origins
                tensor(Dtype::F32, &[1, 4, 1, 32], laid), // dbias_zeros
            ]
        };
        let band_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 256, 4, 64], laid),
                tensor(Dtype::F32, &[1, 4, 1, 32], laid),
            ]
        };
        let band_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: band_ops(false),
            results: band_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(4)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("bias".into(), AttrValue::Str("band".into())),
                ("bias_grads".into(), AttrValue::Bool(true)),
                ("deterministic".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(band_plan) = plan_region(&band_req).expect("ordered band two-pass plan") else {
            panic!("expected deterministic query-shared band backward accepted");
        };
        let band_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: band_plan.backend_config,
            target: h100,
            operands: band_ops(true),
            results: band_rets(true),
            output_aliases: band_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("ordered band two-pass compile with independent dq_tile");
        assert_eq!(band_compiled.launches.len(), 3, "BackwardDq + BackwardDkvDq + gathered_bias_sum");

        // Explicitly pin mismatched `dq_tile.block_kv = 64` vs `dkv.block_kv = 128` on ordered shared-band bias:
        // verifies Pass 0 has zero scratch specs and does not demand `ceil(seq_kv / 64)` against dKV's `ceil(seq_kv / 128)`.
        let mismatched_band = Stage4FamilyPlan::Attention {
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 128,
            head_dim: 64,
            value_dim: 64,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 4,
                bias: Some(Bias::Band { width: 32, rows: true, heads: true, queries: false, origin_rows: true, bf16: false }),
                bias_grads: true,
                deterministic: true,
                ..AttentionSurface::default()
            },
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            scale_log2e_bits: (0.125f32 * std::f32::consts::LOG2_E).to_bits(),
            softcap_val_bits: None,
            fill_bits: None,
            kv_splits: 1,
            packed_heads: 1,
            dq_tile: Some((64, 64, 2)),
        };
        let mb_facts = device_facts(TargetSm::Sm90a, h100.smem_per_block_optin, h100.sm_count).unwrap();
        let mb_cfg = mismatched_band.encode();
        let (mb_passes, mb_gathered, _) = mismatched_band.attention_launches(&mb_cfg, mb_facts, &band_ops(true)).unwrap();
        assert_eq!(mb_passes.len(), 2);
        let mb_dq_abi = plan_attention_with_facts(&mb_passes[0].0, mb_facts).unwrap().formal_abi;
        let mb_dkv_abi = plan_attention_with_facts(&mb_passes[1].0, mb_facts).unwrap().formal_abi;
        // Wire round-trip for BF16 `Bias::Band` (bit 4 of bias axes, zero new HLO attributes).
        let bf16_band = Stage4FamilyPlan::Attention {
            target_sm: TargetSm::Sm103a, direction: AttentionDirection::Forward, dtype: MmaDType::Bf16,
            block_q: 64, block_kv: 64, head_dim: 128, value_dim: 128,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd, heads: 24,
                bias: Some(Bias::Band { width: 1024, rows: true, heads: true, queries: true, origin_rows: true, bf16: true }),
                ..AttentionSurface::default()
            },
            stages: 2, cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false,
            uses_pdl: true, mask: AttentionMask::Full, softcap: false, gqa_ratio: 3,
            swizzle: SwizzleMode::B128, scale_log2e_bits: (0.08838835f32 * std::f32::consts::LOG2_E).to_bits(),
            softcap_val_bits: None, fill_bits: None, kv_splits: 1, packed_heads: 3, dq_tile: None,
        };
        assert_eq!(Stage4FamilyPlan::decode(&bf16_band.encode()).unwrap(), bf16_band);
        assert!(mb_dq_abi.scratch_specs.is_empty(), "Pass 0 BackwardDq must bind no gathered-bias scratch");
        assert_eq!(mb_dkv_abi.scratch_specs.len(), 1);
        let mb_gathered = mb_gathered.expect("ordered band gathers bias grads");
        let mb_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: crate::stage4_bridge::encode_scratch_envelope(&mb_gathered.scratch(), &mb_cfg).unwrap(),
            target: h100,
            operands: band_ops(true),
            results: band_rets(true),
            output_aliases: mb_gathered.aliases(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("mismatched dq_bkv=64 / dkv_bkv=128 ordered band compiles cleanly");
        assert_eq!(mb_compiled.launches.len(), 3);

        // 7. Forced full deterministic backward with partial `block_q = 64` pin: Pass 0 (`BackwardDq`) honors
        //    the caller's partial pin and persists its admitted `dq_tile` (`Some((64, ..))`).
        let mut partial_pin = band_req;
        partial_pin.operands = det_dq_ops(false);
        partial_pin.results = vec![
            tensor(Dtype::F32, &[1, 256, 4, 64], false),
            tensor(Dtype::F32, &[1, 256, 4, 64], false),
            tensor(Dtype::F32, &[1, 256, 4, 64], false),
        ];
        partial_pin.attrs = vec![
            ("direction".into(), AttrValue::Str("backward".into())),
            ("layout".into(), AttrValue::Str("bshd".into())),
            ("heads".into(), AttrValue::I64(4)),
            ("mask".into(), AttrValue::Str("causal".into())),
            ("scale".into(), AttrValue::F64(0.125)),
            ("deterministic".into(), AttrValue::Bool(true)),
            ("block_q".into(), AttrValue::I64(64)),
        ];
        let PlanOutcome::Accepted(pp_plan) = plan_region(&partial_pin).expect("partial pin det plan") else {
            panic!("expected partial-pinned deterministic backward accepted");
        };
        let Stage4FamilyPlan::Attention { block_q: pp_bq, dq_tile: pp_dq_tile, .. } =
            Stage4FamilyPlan::decode(&pp_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        assert_eq!(pp_bq, 64);
        let (pp_dq_bq, _, _) = pp_dq_tile.expect("partial-pinned forced two-pass must persist admitted dq_tile");
        assert_eq!(pp_dq_bq, 64, "BackwardDq must honor caller's partial block_q pin");

        // 8. FP8 (`F8E4M3Fn`) two-pass deterministic backward on `sm_103a`: key pass (`query_grads=false`,
        //    `key_grads=true`) is a gradient pass (`makes_gradients`), NOT a delta, and must plan cleanly.
        let b300 = target(10, 3, true, 232_448, 148);
        let fp8_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], false),
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], false),
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], false),
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], false),
                tensor(Dtype::F32, &[1, 4, 256], false),
                tensor(Dtype::F32, &[1, 4, 256], false),
                tensor(Dtype::F32, &[1, 4, 256], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[1, 256, 4, 128], false),
                tensor(Dtype::F32, &[1, 256, 4, 128], false),
                tensor(Dtype::F32, &[1, 256, 4, 128], false),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(4)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("deterministic".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(fp8_plan) = plan_region(&fp8_req).expect("fp8 det bwd plan") else {
            panic!("two-pass deterministic FP8 backward on sm_103a must be accepted");
        };
        let fp8_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: fp8_plan.backend_config,
            target: b300,
            operands: vec![
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], true),
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], true),
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], true),
                tensor(Dtype::F8E4M3Fn, &[1, 256, 4, 128], true),
                tensor(Dtype::F32, &[1, 4, 256], true),
                tensor(Dtype::F32, &[1, 4, 256], true),
                tensor(Dtype::F32, &[1, 4, 256], true),
            ],
            results: vec![
                tensor(Dtype::F32, &[1, 256, 4, 128], true),
                tensor(Dtype::F32, &[1, 256, 4, 128], true),
                tensor(Dtype::F32, &[1, 256, 4, 128], true),
            ],
            output_aliases: fp8_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("two-pass deterministic FP8 backward compiles through both launches on sm_103a");
        assert_eq!(fp8_compiled.launches.len(), 2);

        // 9. `S=4096, Hq=16, Hkv=4, D=128, BF16, Causal, rope=half` on `sm_103a`: `BackwardDkvDq` at
        //    `128x128` fits only 1 stage (`P+dS = 64 KiB`), while `BackwardDq` (no `P`) fits 2 stages and
        //    must NOT inherit `stages=1` (which trips `OverlapRule::LoadsInFlight` on 65536 B KV loads).
        let rope_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 4096, 16, 128], false),
                tensor(Dtype::Bf16, &[1, 4096, 4, 128], false),
                tensor(Dtype::Bf16, &[1, 4096, 4, 128], false),
                tensor(Dtype::Bf16, &[1, 4096, 16, 128], false),
                tensor(Dtype::F32, &[1, 16, 4096], false),
                tensor(Dtype::F32, &[1, 16, 4096], false),
                tensor(Dtype::F32, &[1, 16, 4096], false),
                tensor(Dtype::F32, &[1, 4096, 64], false),
                tensor(Dtype::F32, &[1, 4096, 64], false),
                tensor(Dtype::F32, &[1, 4096, 64], false),
                tensor(Dtype::F32, &[1, 4096, 64], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[1, 4096, 16, 128], false),
                tensor(Dtype::F32, &[1, 4096, 4, 128], false),
                tensor(Dtype::F32, &[1, 4096, 4, 128], false),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(16)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("rope".into(), AttrValue::Str("half".into())),
                ("deterministic".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(rope_plan) = plan_region(&rope_req).expect("sm103 d128 rope bwd plan") else {
            panic!("sm_103a B=1 S=4096 H16/4 D=128 BF16 RoPE backward must be accepted");
        };
        let Stage4FamilyPlan::Attention { dq_tile: Some((_, _, dq_st)), .. } =
            Stage4FamilyPlan::decode(&rope_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan with independent dq_tile");
        };
        assert!(dq_st >= 2, "BackwardDq must keep >=2 stages when 2 stages fit in SMEM (got {dq_st})");
        let rope_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: rope_plan.backend_config,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 4096, 16, 128], true),
                tensor(Dtype::Bf16, &[1, 4096, 4, 128], true),
                tensor(Dtype::Bf16, &[1, 4096, 4, 128], true),
                tensor(Dtype::Bf16, &[1, 4096, 16, 128], true),
                tensor(Dtype::F32, &[1, 16, 4096], true),
                tensor(Dtype::F32, &[1, 16, 4096], true),
                tensor(Dtype::F32, &[1, 16, 4096], true),
                tensor(Dtype::F32, &[1, 4096, 64], true),
                tensor(Dtype::F32, &[1, 4096, 64], true),
                tensor(Dtype::F32, &[1, 4096, 64], true),
                tensor(Dtype::F32, &[1, 4096, 64], true),
            ],
            results: vec![
                tensor(Dtype::F32, &[1, 4096, 16, 128], true),
                tensor(Dtype::F32, &[1, 4096, 4, 128], true),
                tensor(Dtype::F32, &[1, 4096, 4, 128], true),
            ],
            output_aliases: rope_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("sm_103a B=1 S=4096 H16/4 D=128 BF16 RoPE backward must compile cleanly through both launches");
        assert_eq!(rope_compiled.launches.len(), 2);

        // 10. Non-8-aligned head/value widths (`D=8, V=4` and `D=12, V=12` F32/TF32 BSHD): tail-group lanes
        //     with `col >= width` must be predicated out so `st.global.v2.f32` / `red.global.add` stays in bounds.
        for (d, v) in [(8u64, 4u64), (12, 12)] {
            for dev in [
                target(8, 0, false, 166_912, 108),
                target(9, 0, true, 232_448, 132),
                target(10, 0, true, 232_448, 148),
                target(12, 0, true, 101_376, 170),
            ] {
                let narrow_req = RegionPlanRequest {
                    composite_name: COMPOSITE_ATTENTION.into(),
                    composite_version: 1,
                    target: dev,
                    operands: vec![
                        tensor(Dtype::F32, &[1, 1, 2, d], false),
                        tensor(Dtype::F32, &[1, 1, 2, d], false),
                        tensor(Dtype::F32, &[1, 1, 2, v], false),
                        tensor(Dtype::F32, &[1, 1, 2, v], false),
                        tensor(Dtype::F32, &[1, 2, 1], false),
                        tensor(Dtype::F32, &[1, 2, 1], false),
                        tensor(Dtype::F32, &[1, 2, 1], false),
                        tensor(Dtype::F32, &[1, 1, 2, d], false),
                    ],
                    results: vec![
                        tensor(Dtype::F32, &[1, 1, 2, d], false),
                        tensor(Dtype::F32, &[1, 1, 2, d], false),
                        tensor(Dtype::F32, &[1, 1, 2, v], false),
                    ],
                    attrs: vec![
                        ("direction".into(), AttrValue::Str("backward".into())),
                        ("layout".into(), AttrValue::Str("bshd".into())),
                        ("heads".into(), AttrValue::I64(2)),
                        ("mask".into(), AttrValue::Str("causal".into())),
                        ("scale".into(), AttrValue::F64(0.3535533905932738)),
                    ],
                    has_inplace_accumulator: false,
                };
                let PlanOutcome::Accepted(narrow_plan) = plan_region(&narrow_req).expect("narrow bwd plan") else {
                    panic!("F32 D={d} V={v} backward on sm_{}{} must be accepted", dev.sm_major, dev.sm_minor);
                };
                compile_kernel(&CompileKernelRequest {
                    backend_config: narrow_plan.backend_config,
                    target: dev,
                    operands: vec![
                        tensor(Dtype::F32, &[1, 1, 2, d], true),
                        tensor(Dtype::F32, &[1, 1, 2, d], true),
                        tensor(Dtype::F32, &[1, 1, 2, v], true),
                        tensor(Dtype::F32, &[1, 1, 2, v], true),
                        tensor(Dtype::F32, &[1, 2, 1], true),
                        tensor(Dtype::F32, &[1, 2, 1], true),
                        tensor(Dtype::F32, &[1, 2, 1], true),
                        tensor(Dtype::F32, &[1, 1, 2, d], true),
                    ],
                    results: vec![
                        tensor(Dtype::F32, &[1, 1, 2, d], true),
                        tensor(Dtype::F32, &[1, 1, 2, d], true),
                        tensor(Dtype::F32, &[1, 1, 2, v], true),
                    ],
                    output_aliases: narrow_plan.output_aliases,
                    ptxas_path: None,
                    scratch_dir: None,
                })
                .unwrap_or_else(|e| panic!("F32 D={d} V={v} sm_{}{} must compile cleanly: {e}", dev.sm_major, dev.sm_minor));
            }
        }
    }

    #[test]
    fn stage4_attention_selects_gqa_splits_on_underfilled_bwd_and_128x64_on_hopper_d256_fwd() {
        let h100 = target(9, 0, true, 232_448, 132);
        let b200 = target(10, 0, true, 232_448, 148);
        let (b, s, hq, hkv, d) = (2u64, 1024u64, 8u64, 2u64, 256u64);

        // 1. Saturated Hopper D=256 forward (2x1024 Hq=8 -> 128 CTAs in 1 wave at 128x64 st=2 vs 2 waves at 64x64).
        let fwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[b, s, hq, d], false),
                tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                tensor(Dtype::Bf16, &[b, s, hkv, d], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[b, s, hq, d], false),
                tensor(Dtype::F32, &[b, hq, s], false),
                tensor(Dtype::F32, &[b, hq, s], false),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(hq as i64)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.0625)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(fwd_plan) = plan_region(&fwd_req).expect("h100 d256 fwd plan") else {
            panic!("H100 D=256 forward must be accepted");
        };
        let Stage4FamilyPlan::Attention { block_q, block_kv, stages, .. } =
            Stage4FamilyPlan::decode(&fwd_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        assert_eq!(
            (block_q, block_kv, stages),
            (128, 64, 2),
            "H100 2x1024 D=256 fwd must select 2-WG ping-pong 128x64 st=2"
        );

        // 2. Underfilled causal GQA=4 backward on both H100 (`2x1024 D=256`, 64 CTAs on 132 SMs) and
        //    B200 (`2x1024 D=128`, 64 CTAs on 148 SMs) must pick `gqa_splits > 1`, pre-zero `dK`/`dV`,
        //    and pass full compile+protocol audit cleanly.
        let b200 = DeviceTarget { sm_count: 148, ..b200 };
        for (dev, d_bwd) in [(h100, 256u64), (b200, 128u64)] {
            let bwd_req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[b, s, hq, d_bwd], false),
                    tensor(Dtype::Bf16, &[b, s, hkv, d_bwd], false),
                    tensor(Dtype::Bf16, &[b, s, hkv, d_bwd], false),
                    tensor(Dtype::Bf16, &[b, s, hq, d_bwd], false),
                    tensor(Dtype::F32, &[b, hq, s], false),
                    tensor(Dtype::F32, &[b, hq, s], false),
                    tensor(Dtype::F32, &[b, hq, s], false),
                    tensor(Dtype::F32, &[b, s, hq, d_bwd], false),
                ],
                results: vec![
                    tensor(Dtype::F32, &[b, s, hq, d_bwd], false),
                    tensor(Dtype::F32, &[b, s, hkv, d_bwd], false),
                    tensor(Dtype::F32, &[b, s, hkv, d_bwd], false),
                ],
                attrs: vec![
                    ("direction".into(), AttrValue::Str("backward".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(hq as i64)),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(1.0 / (d_bwd as f64).sqrt())),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(bwd_plan) = plan_region(&bwd_req).expect("gqa_splits bwd plan") else {
                panic!("sm_{}{} 2x1024 GQA=4 D={d_bwd} bwd must be accepted", dev.sm_major, dev.sm_minor);
            };
            let decoded = Stage4FamilyPlan::decode(&bwd_plan.backend_config).unwrap();
            let Stage4FamilyPlan::Attention { surface, .. } = decoded else {
                panic!("expected Attention plan");
            };
            assert!(
                surface.gqa_splits > 1,
                "sm_{}{} underfilled 2x1024 GQA=4 D={d_bwd} bwd must select gqa_splits > 1, got {}",
                dev.sm_major,
                dev.sm_minor,
                surface.gqa_splits
            );
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: bwd_plan.backend_config,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[b, s, hq, d_bwd], true),
                    tensor(Dtype::Bf16, &[b, s, hkv, d_bwd], true),
                    tensor(Dtype::Bf16, &[b, s, hkv, d_bwd], true),
                    tensor(Dtype::Bf16, &[b, s, hq, d_bwd], true),
                    tensor(Dtype::F32, &[b, hq, s], true),
                    tensor(Dtype::F32, &[b, hq, s], true),
                    tensor(Dtype::F32, &[b, hq, s], true),
                    tensor(Dtype::F32, &[b, s, hq, d_bwd], true),
                ],
                results: vec![
                    tensor(Dtype::F32, &[b, s, hq, d_bwd], true),
                    tensor(Dtype::F32, &[b, s, hkv, d_bwd], true),
                    tensor(Dtype::F32, &[b, s, hkv, d_bwd], true),
                ],
                output_aliases: bwd_plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap_or_else(|e| panic!("sm_{}{} gqa_splits bwd compile failed: {e}", dev.sm_major, dev.sm_minor));
            let dkv_launch = compiled.launches.last().unwrap();
            assert!(
                dkv_launch.zeroed_output_indices.contains(&1) && dkv_launch.zeroed_output_indices.contains(&2),
                "sm_{}{} gqa_splits bwd must pre-zero dK/dV outputs (1, 2), got {:?}",
                dev.sm_major,
                dev.sm_minor,
                dkv_launch.zeroed_output_indices
            );
        }

        // Prefill `rime.attention(direction="forward")` infers `narrow_output = true` from BF16 result[0]
        // (and accepts explicit `output_dtype="bf16"`), round-tripping wire tag 5 and emitting BF16 `O`.
        let qkv = |aligned: bool| {
            vec![
                tensor(Dtype::Bf16, &[2, 256, 8, 128], aligned),
                tensor(Dtype::Bf16, &[2, 256, 2, 128], aligned),
                tensor(Dtype::Bf16, &[2, 256, 2, 128], aligned),
            ]
        };
        let fwd_rets = |aligned: bool| {
            vec![
                tensor(Dtype::Bf16, &[2, 256, 8, 128], aligned),
                tensor(Dtype::F32, &[2, 8, 256], aligned),
                tensor(Dtype::F32, &[2, 8, 256], aligned),
            ]
        };
        let narrow_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b200,
            operands: qkv(false),
            results: fwd_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(8)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(1.0 / 128.0_f64.sqrt())),
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
            ],
            has_inplace_accumulator: false,
        };
        let narrow_plan = match plan_region(&narrow_req).expect("narrow fwd plan") {
            PlanOutcome::Accepted(p) => p,
            other => panic!("narrow BF16 prefill forward declined: {other:?}"),
        };
        let Stage4FamilyPlan::Attention { surface: narrow_surf, .. } =
            Stage4FamilyPlan::decode(&narrow_plan.backend_config).unwrap()
        else {
            panic!("expected Attention plan");
        };
        assert!(narrow_surf.narrow_output, "BF16 result[0] must set surface.narrow_output=true");
        let compiled_narrow = compile_kernel(&CompileKernelRequest {
            backend_config: narrow_plan.backend_config,
            target: b200,
            operands: qkv(true),
            results: fwd_rets(true),
            output_aliases: narrow_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("narrow BF16 prefill forward must compile cleanly");
        assert_eq!(compiled_narrow.launches.len(), 1);

        // Output-form `rime.attention(direction="delta")` auto-detects narrow BF16 `O`, round-trips wire tag 6,
        // and compiles cleanly for both default vector delta and accurate tensor-core delta.
        let delta_ops = |aligned: bool| {
            let mut ops = qkv(aligned);
            ops.extend([
                tensor(Dtype::Bf16, &[2, 256, 8, 128], aligned),
                tensor(Dtype::F32, &[2, 8, 256], aligned),
                tensor(Dtype::F32, &[2, 8, 256], aligned),
                tensor(Dtype::Bf16, &[2, 256, 8, 128], aligned),
                tensor(Dtype::F32, &[2, 8, 256], aligned),
            ]);
            ops
        };
        for accurate in [false, true] {
            let delta_req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: b200,
                operands: delta_ops(false),
                results: vec![tensor(Dtype::F32, &[2, 8, 256], false)],
                attrs: vec![
                    ("direction".into(), AttrValue::Str("delta".into())),
                    ("layout".into(), AttrValue::Str("bshd".into())),
                    ("heads".into(), AttrValue::I64(8)),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(1.0 / 128.0_f64.sqrt())),
                    ("accurate".into(), AttrValue::Bool(accurate)),
                ],
                has_inplace_accumulator: false,
            };
            let delta_plan = match plan_region(&delta_req).expect("narrow delta plan") {
                PlanOutcome::Accepted(p) => p,
                other => panic!("narrow BF16 delta accurate={accurate} declined: {other:?}"),
            };
            let Stage4FamilyPlan::Attention { surface: delta_surf, .. } =
                Stage4FamilyPlan::decode(&delta_plan.backend_config).unwrap()
            else {
                panic!("expected Attention plan");
            };
            assert!(delta_surf.delta && !delta_surf.delta_products && delta_surf.narrow_output);
            let compiled_delta = compile_kernel(&CompileKernelRequest {
                backend_config: delta_plan.backend_config,
                target: b200,
                operands: delta_ops(true),
                results: vec![tensor(Dtype::F32, &[2, 8, 256], true)],
                output_aliases: delta_plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("narrow BF16 delta must compile cleanly");
            assert_eq!(compiled_delta.launches.len(), 1);
        }
    }

    #[test]
    fn stage4_attention_sparse_gqa_packing_and_blackwell_pair_fwd_select_and_compile() {
        let b300 = DeviceTarget { sm_count: 148, ..target(10, 3, true, 232_448, 8) };
        let (b, s, hq, hkv, d) = (1u64, 4096u64, 32u64, 4u64, 256u64);
        let words = s.div_ceil(32);
        let run_case = |dir: &str, heads_q: u64, extra_attrs: &[(&str, AttrValue)], ops: Vec<TensorDesc>, res: Vec<TensorDesc>| {
            let mut attrs = vec![
                ("direction".into(), AttrValue::Str(dir.into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("heads".into(), AttrValue::I64(heads_q as i64)),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(1.0 / (d as f64).sqrt())),
            ];
            attrs.extend(extra_attrs.iter().map(|(k, v)| ((*k).into(), v.clone())));
            let req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: b300,
                operands: ops.clone(),
                results: res.clone(),
                attrs,
                has_inplace_accumulator: false,
            };
            let plan = match plan_region(&req).expect("plan") {
                PlanOutcome::Accepted(plan) => plan,
                declined => panic!("declined {dir}: {declined:?}"),
            };
            let decoded = Stage4FamilyPlan::decode(&plan.backend_config).unwrap();
            let with_layout = |v: Vec<TensorDesc>| {
                v.into_iter().map(|t| tensor(t.dtype, &t.dims, true)).collect()
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b300,
                operands: with_layout(ops),
                results: with_layout(res),
                output_aliases: plan.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap_or_else(|e| panic!("compile {dir} failed: {e:?}"));
            (decoded, compiled)
        };

        // 1. Dense causal D=256 on B300 automatically selects Blackwell `cta_group::2` 256x128 (`3K+2V` 225 KiB).
        let dense_ops = vec![
            tensor(Dtype::Bf16, &[b, s, hq, d], false),
            tensor(Dtype::Bf16, &[b, s, hkv, d], false),
            tensor(Dtype::Bf16, &[b, s, hkv, d], false),
        ];
        let fwd_res = vec![
            tensor(Dtype::Bf16, &[b, s, hq, d], false),
            tensor(Dtype::F32, &[b, hq, s], false),
            tensor(Dtype::F32, &[b, hq, s], false),
        ];
        let (dense_plan, dense_comp) = run_case(
            "forward",
            hq,
            &[("output_dtype", AttrValue::Str("bf16".into()))],
            dense_ops.clone(),
            fwd_res.clone(),
        );
        let Stage4FamilyPlan::Attention { cluster_ctas, uses_cta_group_2, block_q, block_kv, packed_heads, .. } = dense_plan else {
            panic!("expected Attention");
        };
        assert_eq!((cluster_ctas, uses_cta_group_2, block_q, block_kv, packed_heads), (2, true, 256, 128, 1));
        assert_eq!(dense_comp.launches.len(), 1);

        // 1b. Dense causal `2x8192x256` (`GQA=4`) backward on B300 automatically selects two-pass
        //     (`BackwardDq` 1-CTA + `Tcgen05PairedKeys64` 2-CTA `64x128 st=2` `384t/CTA`) over `st=1`
        //     single-pass `pair_bwd`.
        let (b2, s2, hkv2) = (2u64, 8192u64, 8u64);
        let dense_bwd_ops = vec![
            tensor(Dtype::Bf16, &[b2, s2, hq, d], false),
            tensor(Dtype::Bf16, &[b2, s2, hkv2, d], false),
            tensor(Dtype::Bf16, &[b2, s2, hkv2, d], false),
            tensor(Dtype::Bf16, &[b2, s2, hq, d], false),
            tensor(Dtype::F32, &[b2, hq, s2], false),
            tensor(Dtype::F32, &[b2, hq, s2], false),
            tensor(Dtype::F32, &[b2, hq, s2], false),
            tensor(Dtype::F32, &[b2, s2, hq, d], false),
        ];
        let dense_bwd_res = vec![
            tensor(Dtype::F32, &[b2, s2, hq, d], false),
            tensor(Dtype::F32, &[b2, s2, hkv2, d], false),
            tensor(Dtype::F32, &[b2, s2, hkv2, d], false),
        ];
        let (bwd256_plan, bwd256_comp) = run_case(
            "backward",
            hq,
            &[("output_only", AttrValue::Bool(true))],
            dense_bwd_ops,
            dense_bwd_res,
        );
        let Stage4FamilyPlan::Attention {
            cluster_ctas: b_ctas,
            uses_cta_group_2: b_cg2,
            block_q: b_bq,
            block_kv: b_bkv,
            stages: b_st,
            surface: b_surf,
            dq_tile: b_dq_tile,
            ..
        } = bwd256_plan
        else {
            panic!("expected Attention");
        };
        assert_eq!((b_ctas, b_cg2, b_bq, b_bkv, b_st, b_surf.separate_dq), (2, true, 64, 128, 2, true));
        assert!(b_dq_tile.is_some(), "two-pass B300 D=256 backward must store BackwardDq tile");
        assert!(bwd256_comp.launches.len() >= 2, "two-pass B300 D=256 backward must emit dQ + paired dKV launches");

        // 2. Bitmask-sparse GQA=8 QSA on B300 selects `packed_heads = 8` on forward (128x64 `fwd_sparse_meta`)
        //    and two-pass backward (`dQ` + `dKV`, 2 launches).
        let span_attrs = [
            ("spans", AttrValue::Bool(true)),
            ("runs", AttrValue::I64(1)),
            ("ids", AttrValue::Bool(true)),
            ("bits", AttrValue::Bool(true)),
        ];
        let span_ops = [
            tensor(Dtype::S32, &[b, s], false),
            tensor(Dtype::S32, &[b, s], false),
            tensor(Dtype::S32, &[b, s], false),
            tensor(Dtype::S32, &[b, s], false),
            tensor(Dtype::S32, &[b, words, s], false),
        ];
        let mut qsa_fwd_ops = dense_ops.clone();
        qsa_fwd_ops.extend_from_slice(&span_ops);
        let (qsa_fwd_plan, qsa_fwd_comp) = run_case("forward", hq, &span_attrs, qsa_fwd_ops, fwd_res);
        let Stage4FamilyPlan::Attention { packed_heads: fwd_pk, cluster_ctas: fwd_cl, .. } = qsa_fwd_plan else {
            panic!("expected Attention");
        };
        assert_eq!((fwd_pk, fwd_cl), (8, 1), "sparse QSA GQA=8 forward must pack 8 heads on 1-CTA fwd_sparse_meta");
        assert_eq!(qsa_fwd_comp.launches.len(), 1);

        let mut qsa_bwd_ops = dense_ops;
        qsa_bwd_ops.extend([
            tensor(Dtype::Bf16, &[b, s, hq, d], false),
            tensor(Dtype::F32, &[b, hq, s], false),
            tensor(Dtype::F32, &[b, hq, s], false),
            tensor(Dtype::F32, &[b, hq, s], false),
            tensor(Dtype::F32, &[b, s, hq, d], false),
        ]);
        qsa_bwd_ops.extend_from_slice(&span_ops);
        let qsa_bwd_res = vec![
            tensor(Dtype::F32, &[b, s, hq, d], false),
            tensor(Dtype::F32, &[b, s, hkv, d], false),
            tensor(Dtype::F32, &[b, s, hkv, d], false),
        ];
        let (qsa_bwd_plan, qsa_bwd_comp) = run_case("backward", hq, &span_attrs, qsa_bwd_ops, qsa_bwd_res);
        let Stage4FamilyPlan::Attention { packed_heads: bwd_pk, surface: bwd_surf, .. } = qsa_bwd_plan else {
            panic!("expected Attention");
        };
        assert!(bwd_surf.separate_dq, "B300 QSA D=256 backward uses two-pass separate_dq");
        assert_eq!(bwd_pk, 8, "sparse QSA GQA=8 two-pass backward must pack all 8 heads");
        assert_eq!(qsa_bwd_comp.launches.len(), 2);

        // 2b. Long-context B300 QSA (`B=2, S=32768, Hq=16, Hkv=2, D=256`, `spans.bits` without `ids`,
        //     `query_prologue` norm+rope + `gate` on forward, `rope_pullback` query+key on backward):
        //     forward selects `128x64` `packed_heads=8` `3K+2V` (`232,448 B`), backward selects two-pass
        //     `packed_heads=8` with 1-CTA `BackwardDq` + 2-CTA `Tcgen05PairedKeys64` (`384t`, `231,424 B`).
        let (bl, sl, hql, hkvl) = (2u64, 32_768u64, 16u64, 2u64);
        let wordsl = sl.div_ceil(32);
        let qsa_long_qkv = [
            tensor(Dtype::Bf16, &[bl, sl, hql, d], false),
            tensor(Dtype::Bf16, &[bl, sl, hkvl, d], false),
            tensor(Dtype::Bf16, &[bl, sl, hkvl, d], false),
        ];
        let qsa_long_spans = [
            tensor(Dtype::S32, &[bl, sl], false),
            tensor(Dtype::S32, &[bl, sl], false),
            tensor(Dtype::S32, &[bl, wordsl, sl], false),
        ];
        let qsa_long_fwd_attrs = [
            ("output_dtype", AttrValue::Str("bf16".into())),
            ("spans", AttrValue::Bool(true)),
            ("runs", AttrValue::I64(1)),
            ("ids", AttrValue::Bool(false)),
            ("bits", AttrValue::Bool(true)),
            ("gate", AttrValue::Str("sigmoid".into())),
            ("query_norm", AttrValue::Bool(true)),
            ("query_norm_eps", AttrValue::F64(1e-6)),
            ("rope", AttrValue::Str("half".into())),
            ("rotary_dim", AttrValue::I64(64)),
        ];
        let mut qsa_long_fwd_ops = qsa_long_qkv.to_vec();
        qsa_long_fwd_ops.push(tensor(Dtype::Bf16, &[bl, sl, hql, d], false));
        qsa_long_fwd_ops.extend_from_slice(&qsa_long_spans);
        qsa_long_fwd_ops.extend([
            tensor(Dtype::F32, &[d], false),
            tensor(Dtype::F32, &[bl, sl, 32], false),
            tensor(Dtype::F32, &[bl, sl, 32], false),
        ]);
        let qsa_long_fwd_res = vec![
            tensor(Dtype::Bf16, &[bl, sl, hql, d], false),
            tensor(Dtype::F32, &[bl, hql, sl], false),
            tensor(Dtype::F32, &[bl, hql, sl], false),
        ];
        let (ql_fwd_plan, ql_fwd_comp) = run_case(
            "forward",
            hql,
            &qsa_long_fwd_attrs,
            qsa_long_fwd_ops,
            qsa_long_fwd_res,
        );
        let Stage4FamilyPlan::Attention { packed_heads: ql_fpk, block_q: ql_fbq, block_kv: ql_fbkv, .. } = ql_fwd_plan else {
            panic!("expected Attention");
        };
        assert_eq!((ql_fpk, ql_fbq, ql_fbkv), (8, 128, 64));
        assert_eq!(ql_fwd_comp.launches[0].shared_memory_bytes, 232_448, "B300 QSA fwd prologue+bits must use 3K+2V");

        let qsa_long_bwd_attrs = [
            ("spans", AttrValue::Bool(true)),
            ("runs", AttrValue::I64(1)),
            ("ids", AttrValue::Bool(false)),
            ("bits", AttrValue::Bool(true)),
            ("rope", AttrValue::Str("half".into())),
            ("rotary_dim", AttrValue::I64(64)),
            ("query_rope", AttrValue::Bool(true)),
            ("key_rope", AttrValue::Bool(true)),
        ];
        let mut qsa_long_bwd_ops = qsa_long_qkv.to_vec();
        qsa_long_bwd_ops.extend([
            tensor(Dtype::Bf16, &[bl, sl, hql, d], false),
            tensor(Dtype::F32, &[bl, hql, sl], false),
            tensor(Dtype::F32, &[bl, hql, sl], false),
            tensor(Dtype::F32, &[bl, hql, sl], false),
        ]);
        qsa_long_bwd_ops.extend_from_slice(&qsa_long_spans);
        qsa_long_bwd_ops.extend([
            tensor(Dtype::F32, &[bl, sl, 32], false),
            tensor(Dtype::F32, &[bl, sl, 32], false),
            tensor(Dtype::F32, &[bl, sl, 32], false),
            tensor(Dtype::F32, &[bl, sl, 32], false),
        ]);
        let qsa_long_bwd_res = vec![
            tensor(Dtype::F32, &[bl, sl, hql, d], false),
            tensor(Dtype::F32, &[bl, sl, hkvl, d], false),
            tensor(Dtype::F32, &[bl, sl, hkvl, d], false),
        ];
        let (ql_bwd_plan, ql_bwd_comp) = run_case(
            "backward",
            hql,
            &qsa_long_bwd_attrs,
            qsa_long_bwd_ops.clone(),
            qsa_long_bwd_res.clone(),
        );
        let Stage4FamilyPlan::Attention {
            cluster_ctas: ql_cl,
            uses_cta_group_2: ql_cg2,
            block_q: ql_bq,
            block_kv: ql_bkv,
            stages: ql_st,
            packed_heads: ql_bpk,
            surface: ql_bsurf,
            ..
        } = ql_bwd_plan
        else {
            panic!("expected Attention");
        };
        assert_eq!((ql_cl, ql_cg2, ql_bq, ql_bkv, ql_st, ql_bpk, ql_bsurf.separate_dq), (2, true, 64, 128, 2, 8, true));
        assert_eq!(ql_bwd_comp.launches.len(), 2);
        assert_eq!(ql_bwd_comp.launches[0].cluster_dims, [0, 0, 0], "BackwardDq stays 1-CTA");
        assert_eq!(ql_bwd_comp.launches[1].cluster_dims, [2, 1, 1], "dKV uses 2-CTA Tcgen05PairedKeys64");
        assert_eq!(ql_bwd_comp.launches[1].block_dims, [384, 1, 1]);
        assert_eq!(ql_bwd_comp.launches[1].shared_memory_bytes, 231_424);

        // Deterministic sparse backward cannot pack heads and cleanly falls back to `packed_heads = 1`
        // during pre-ranking admission without declining or mismatching passes.
        let mut det_attrs = qsa_long_bwd_attrs.to_vec();
        det_attrs.push(("deterministic", AttrValue::Bool(true)));
        let (det_plan, _) = run_case(
            "backward",
            hql,
            &det_attrs,
            qsa_long_bwd_ops,
            qsa_long_bwd_res,
        );
        let Stage4FamilyPlan::Attention { packed_heads: det_pk, .. } = det_plan else {
            panic!("expected Attention");
        };
        assert_eq!(det_pk, 1, "deterministic sparse backward must fall back to unpacked during ranking");
    }

    #[test]
    fn b300_and_h100_causal_prefill_and_bwd_select_overlapped_non_spilling_plans() {
        let devs = [
            ("B300", DeviceTarget { sm_count: 148, ..target(10, 3, true, 232_448, 8) }),
            ("H100", DeviceTarget { sm_count: 132, ..target(9, 0, true, 232_448, 8) }),
        ];
        let (hq, hkv) = (32u64, 8u64);
        for (gpu, dev) in devs {
            for (b, s) in [(1u64, 4096u64), (2, 8192)] {
                for d in [64u64, 128, 256] {
                    let scale = 1.0f64 / (d as f64).sqrt();
                    let qkv = vec![
                        tensor(Dtype::Bf16, &[b, s, hq, d], false),
                        tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                        tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                    ];
                    let fwd_req = RegionPlanRequest {
                        composite_name: COMPOSITE_ATTENTION.into(),
                        composite_version: 1,
                        target: dev,
                        operands: qkv.clone(),
                        results: vec![
                            tensor(Dtype::Bf16, &[b, s, hq, d], false),
                            tensor(Dtype::F32, &[b, hq, s], false),
                            tensor(Dtype::F32, &[b, hq, s], false),
                        ],
                        attrs: vec![
                            ("direction".into(), AttrValue::Str("forward".into())),
                            ("layout".into(), AttrValue::Str("bshd".into())),
                            ("mask".into(), AttrValue::Str("causal".into())),
                            ("scale".into(), AttrValue::F64(scale)),
                            ("output_dtype".into(), AttrValue::Str("bf16".into())),
                        ],
                        has_inplace_accumulator: false,
                    };
                    let PlanOutcome::Accepted(f_acc) = plan_region(&fwd_req).unwrap() else {
                        panic!("{gpu} {b}x{s} d{d} fwd declined");
                    };
                    let Stage4FamilyPlan::Attention {
                        block_q: fbq, block_kv: fbkv, stages: fst, cluster_ctas: fcl, ..
                    } = Stage4FamilyPlan::decode(&f_acc.backend_config).unwrap() else {
                        unreachable!();
                    };
                    if gpu == "B300" {
                        assert!(
                            !(fcl == 2 && fst < 3 && d < 256),
                            "B300 {b}x{s} d{d} fwd must not select phantom-occupancy st={fst} pair ({fbq}x{fbkv})"
                        );
                        assert!(fbkv <= 128, "B300 {b}x{s} d{d} fwd must avoid !in_regs bkv={fbkv}");
                        if d == 256 {
                            assert_eq!((fbq, fbkv, fcl), (256, 128, 2), "B300 {b}x{s} d256 fwd must keep 3K+2V pair");
                        }
                    } else {
                        assert!(fbkv >= 64, "H100 {b}x{s} d{d} fwd must not pick narrow bkv={fbkv} ({fbq}x{fbkv} st={fst})");
                        assert!(fst >= 2, "H100 {b}x{s} d{d} fwd must not pick unoverlapped st=1 ({fbq}x{fbkv})");
                        if d == 128 {
                            assert!(fbkv <= 128 && fst >= 3, "H100 {b}x{s} d128 fwd must pick overlapped 128x64..128 st>=3, got {fbq}x{fbkv} st={fst}");
                        }
                    }
                    let mut bwd_ops = qkv;
                    bwd_ops.extend([
                        tensor(Dtype::Bf16, &[b, s, hq, d], false),
                        tensor(Dtype::F32, &[b, hq, s], false),
                        tensor(Dtype::F32, &[b, hq, s], false),
                        tensor(Dtype::F32, &[b, hq, s], false),
                        tensor(Dtype::F32, &[b, s, hq, d], false),
                    ]);
                    let bwd_res = vec![
                        tensor(Dtype::F32, &[b, s, hq, d], false),
                        tensor(Dtype::F32, &[b, s, hkv, d], false),
                        tensor(Dtype::F32, &[b, s, hkv, d], false),
                    ];
                    let bwd_req = RegionPlanRequest {
                        composite_name: COMPOSITE_ATTENTION.into(),
                        composite_version: 1,
                        target: dev,
                        operands: bwd_ops.clone(),
                        results: bwd_res.clone(),
                        attrs: vec![
                            ("direction".into(), AttrValue::Str("backward".into())),
                            ("layout".into(), AttrValue::Str("bshd".into())),
                            ("mask".into(), AttrValue::Str("causal".into())),
                            ("scale".into(), AttrValue::F64(scale)),
                            ("output_only".into(), AttrValue::Bool(true)),
                        ],
                        has_inplace_accumulator: false,
                    };
                    let PlanOutcome::Accepted(b_acc) = plan_region(&bwd_req).unwrap() else {
                        panic!("{gpu} {b}x{s} d{d} bwd declined");
                    };
                    let laid = |t: &TensorDesc| tensor(t.dtype, &t.dims, true);
                    let comp = compile_kernel(&CompileKernelRequest {
                        backend_config: b_acc.backend_config.clone(),
                        target: dev,
                        operands: bwd_ops.iter().map(laid).collect(),
                        results: bwd_res.iter().map(laid).collect(),
                        output_aliases: b_acc.output_aliases.clone(),
                        ptxas_path: None,
                        scratch_dir: None,
                    })
                    .unwrap();
                    if gpu == "B300" && d == 64 {
                        let bl = comp.launches.last().unwrap();
                        assert_eq!(bl.block_dims, [512, 1, 1], "B300 {b}x{s} d64 bwd must select 512t Tcgen05KeysFirst");
                    }
                    if gpu == "B300" && d == 128 {
                        let bl = comp.launches.last().unwrap();
                        assert_eq!(bl.cluster_dims, [0, 0, 0], "B300 {b}x{s} d128 bwd must select 1-CTA 128x128 tiled bwd");
                        assert_eq!(bl.block_dims, [512, 1, 1], "B300 {b}x{s} d128 bwd must select 512t 4-WG kernel");
                        assert_eq!(bl.shared_memory_bytes, 232_320, "B300 {b}x{s} d128 bwd must emit 128x128 overlay layout");
                    }
                    if gpu == "B300" && d == 256 {
                        let bl = comp.launches.last().unwrap();
                        assert_eq!(bl.cluster_dims, [2, 1, 1], "B300 {b}x{s} d256 bwd must use pair_bwd");
                        assert_eq!(bl.block_dims, [384, 1, 1], "B300 {b}x{s} d256 pair_bwd must use 384t 3-WG warp specialization");
                    }
                }
            }
        }
    }
}
