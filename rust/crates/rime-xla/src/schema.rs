//! Single source of truth for all `stablehlo.composite` contracts lowered by `librime_xla.so`.
//!
//! Every composite's canonical name, version, owning family, typed attribute schema (including
//! static defaults and allowed enum values), and operand/result slot layout live here once,
//! consumed both by `rime-xla`'s `plan_region` / `AttrMap` parsers and by `rime-py`'s Python
//! schema binding (`xla_composite_schema`).

#![forbid(unsafe_code)]

use crate::wire::Dtype;

/// Canonical `stablehlo.composite` version lowered by `librime_xla.so`.
pub const COMPOSITE_VERSION: u32 = 1;

// Stage 4 rows family.
pub const COMPOSITE_ROW_NORM_FWD: &str = "rime.row_norm_fwd";
pub const COMPOSITE_ROW_NORM_BWD: &str = "rime.row_norm_bwd";
pub const COMPOSITE_SWIGLU: &str = "rime.swiglu";
pub const COMPOSITE_MHC_COLLAPSED_NORM: &str = "rime.mhc_collapsed_norm";
pub const COMPOSITE_MHC_STREAM_MIX: &str = "rime.mhc_stream_mix";
pub const COMPOSITE_SINKHORN: &str = "rime.sinkhorn";
pub const COMPOSITE_MIXED_SOURCES: &str = "rime.mixed_sources";
pub const COMPOSITE_GATED_READ: &str = "rime.gated_read";
pub const COMPOSITE_BLOCK_QUANTIZE: &str = "rime.block_quantize";
pub const COMPOSITE_ROUTER: &str = "rime.router";
pub const COMPOSITE_GATHER_ROW: &str = "rime.gather_row";
pub const COMPOSITE_TOP_K_MASK: &str = "rime.top_k_mask";
pub const COMPOSITE_CHUNKED_PREFIX_SCAN: &str = "rime.chunked_prefix_scan";
pub const COMPOSITE_ROW_CHAIN: &str = "rime.row_chain";
pub const COMPOSITE_ROW_MAP: &str = "rime.row_map";

// Stage 4 reduction / attention prefill / chunked recurrence families.
pub const COMPOSITE_REDUCTION: &str = "rime.reduction";
pub const COMPOSITE_ATTENTION: &str = "rime.attention";

// Stage 4 FlashDecoding attention family.
pub const COMPOSITE_ATTENTION_DECODE_SPLIT_KV: &str = "rime.attention_decode_split_kv";
pub const COMPOSITE_ATTENTION_DECODE_MERGE: &str = "rime.attention_decode_merge";
pub const COMPOSITE_ATTENTION_DECODE_DIRECT: &str = "rime.attention_decode_direct";

// Stage 4 GEMM / grouped GEMM / Split-K GEMV / Linear-CE family.
pub const COMPOSITE_STAGE4_GEMM: &str = "rime.gemm";
pub const COMPOSITE_GROUPED_GMM: &str = "rime.grouped_gmm";
pub const COMPOSITE_GROUPED_TGMM: &str = "rime.grouped_tgmm";
pub const COMPOSITE_SPLITK_GEMV: &str = "rime.splitk_gemv";
pub const COMPOSITE_SPLITK_GEMV_MERGE: &str = "rime.splitk_gemv_merge";
pub const COMPOSITE_LINEAR_CE: &str = "rime.linear_ce";
pub const COMPOSITE_LINEAR_CE_MERGE: &str = "rime.linear_ce_merge";

/// The composites whose kernels may sum a product's depth in parts (`requested_splits`, 0 where the planner chooses),
/// each adding its own into the output as it ends, in whatever order they end: in one part, each sum has one order.
pub const SUMMED_IN_PARTS: [&str; 2] = [COMPOSITE_STAGE4_GEMM, COMPOSITE_GROUPED_TGMM];

// Stage 4 specialized GEMM family.
pub const COMPOSITE_SYRK: &str = "rime.syrk";
pub const COMPOSITE_CHAINED_GEMM: &str = "rime.chained_gemm";
pub const COMPOSITE_BATCHED_GEMM: &str = "rime.batched_gemm";

// Stage 4 quantized projection & gated chain family.
pub const COMPOSITE_PROJ_FWD: &str = "rime.proj_fwd";
pub const COMPOSITE_PROJ_BWD: &str = "rime.proj_bwd";

// Stage 4 recurrence step / backward / depthwise conv1d family.
pub const COMPOSITE_RECURRENCE_STEP: &str = "rime.recurrence_step";
pub const COMPOSITE_RECURRENCE_STEP_POOL: &str = "rime.recurrence_step_pool";
pub const COMPOSITE_RECURRENCE_STEP_STAGED: &str = "rime.recurrence_step_staged";
pub const COMPOSITE_RECURRENCE_BWD: &str = "rime.recurrence_bwd";
pub const COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH: &str = "rime.recurrence_chunk_bwd_dq_dh";
pub const COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY: &str = "rime.recurrence_chunk_bwd_wy_key";
pub const COMPOSITE_RECURRENCE_CHUNK_WU: &str = "rime.recurrence_chunk_wu";
pub const COMPOSITE_RECURRENCE_CHUNK_H: &str = "rime.recurrence_chunk_h";
pub const COMPOSITE_RECURRENCE_CHUNK_O: &str = "rime.recurrence_chunk_o";
pub const COMPOSITE_RECURRENCE_CHUNK_WU_BWD: &str = "rime.recurrence_chunk_wu_bwd";
pub const COMPOSITE_DEPTHWISE_CONV1D_FWD: &str = "rime.depthwise_conv1d_fwd";
pub const COMPOSITE_DEPTHWISE_CONV1D_BWD: &str = "rime.depthwise_conv1d_bwd";

// Stage 4 channel walks.
pub const COMPOSITE_DIAGONAL_SCAN: &str = "rime.diagonal_scan";
pub const COMPOSITE_PACKED_BITS: &str = "rime.packed_bits";
pub const COMPOSITE_PACKED_SLOT_BITS: &str = "rime.packed_slot_bits";
pub const COMPOSITE_INDEXER_SCORES: &str = "rime.indexer_scores";
pub const COMPOSITE_DIAGONAL_SCAN_BWD: &str = "rime.diagonal_scan_bwd";
pub const COMPOSITE_SELECTIVE_SCAN: &str = "rime.selective_scan";
pub const COMPOSITE_SELECTIVE_SCAN_BWD: &str = "rime.selective_scan_bwd";
pub const COMPOSITE_WKV4: &str = "rime.wkv4";
pub const COMPOSITE_WKV4_BWD: &str = "rime.wkv4_bwd";

// Unified cross-template Tile-Graph fusion (`TiledFusedDag`, Stage 5 + Stage 6).
pub const COMPOSITE_TILED_FUSED: &str = "rime.tiled_fused";

/// Dispatch family owning planning and compilation for a `stablehlo.composite`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompositeFamily {
    Rows,
    Reduction,
    AttentionPrefill,
    AttentionDecodeQsa,
    Gemm,
    GemmExt,
    Proj,
    RecurrenceStep,
    ChannelWalk,
    BitPacking,
    IndexerScores,
    TiledFused,
}

impl CompositeFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rows => "rows",
            Self::Reduction => "reduction",
            Self::AttentionPrefill => "attention_prefill",
            Self::AttentionDecodeQsa => "attention_decode_qsa",
            Self::Gemm => "gemm",
            Self::GemmExt => "gemm_ext",
            Self::Proj => "proj",
            Self::RecurrenceStep => "recurrence_step",
            Self::ChannelWalk => "channel_walk",
            Self::BitPacking => "bit_packing",
            Self::IndexerScores => "indexer_scores",
            Self::TiledFused => "tiled_fused",
        }
    }
}

/// Wire value kind of a composite attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttrKind {
    Bool,
    I64,
    F64,
    Str,
    I64List,
}

impl AttrKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Str => "str",
            Self::I64List => "i64_list",
        }
    }
}

/// Static default value of an optional composite attribute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttrDefault {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(&'static str),
}

/// Typed declaration of one composite attribute.
#[derive(Debug, Clone, Copy)]
pub struct AttrSpec {
    pub name: &'static str,
    pub kind: AttrKind,
    pub required: bool,
    pub default: Option<AttrDefault>,
    pub allowed_values: &'static [&'static str],
}

/// Positional operand or result slot of a composite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotSpec {
    pub name: &'static str,
    pub optional: bool,
    /// True when this trailing slot matches zero or more positional values (e.g. `rime.tiled_fused`).
    pub variadic: bool,
    /// Attribute expression indicating when an optional slot is present (informational for emitters).
    pub guard: Option<&'static str>,
}

/// Complete schema of one `rime.*` StableHLO composite.
#[derive(Debug, Clone, Copy)]
pub struct CompositeSchema {
    pub name: &'static str,
    pub family: CompositeFamily,
    pub version: u32,
    pub attrs: &'static [AttrSpec],
    pub operands: &'static [SlotSpec],
    pub results: &'static [SlotSpec],
}

impl CompositeSchema {
    pub fn attr(&self, name: &str) -> Option<&'static AttrSpec> {
        self.attrs.iter().find(|a| a.name == name)
    }
}

const fn req_str(name: &'static str, allowed_values: &'static [&'static str]) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::Str, required: true, default: None, allowed_values }
}
const fn opt_str(name: &'static str, default: &'static str, allowed_values: &'static [&'static str]) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::Str, required: false, default: Some(AttrDefault::Str(default)), allowed_values }
}
const fn opt_str_none(name: &'static str, allowed_values: &'static [&'static str]) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::Str, required: false, default: None, allowed_values }
}
const fn req_bool(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::Bool, required: true, default: None, allowed_values: &[] }
}
const fn opt_bool(name: &'static str, default: bool) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::Bool, required: false, default: Some(AttrDefault::Bool(default)), allowed_values: &[] }
}
const fn opt_bool_inferred(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::Bool, required: false, default: None, allowed_values: &[] }
}
const fn req_u32(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::I64, required: true, default: None, allowed_values: &[] }
}
const fn opt_u32(name: &'static str, default: u32) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::I64, required: false, default: Some(AttrDefault::I64(default as i64)), allowed_values: &[] }
}
const fn opt_u32_inferred(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::I64, required: false, default: None, allowed_values: &[] }
}
const fn req_f64(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::F64, required: true, default: None, allowed_values: &[] }
}
const fn opt_f64(name: &'static str, default: f64) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::F64, required: false, default: Some(AttrDefault::F64(default)), allowed_values: &[] }
}
const fn opt_f64_none(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::F64, required: false, default: None, allowed_values: &[] }
}
const fn opt_i64_list(name: &'static str) -> AttrSpec {
    AttrSpec { name, kind: AttrKind::I64List, required: false, default: None, allowed_values: &[] }
}

const fn req_slot(name: &'static str) -> SlotSpec {
    SlotSpec { name, optional: false, variadic: false, guard: None }
}
const fn opt_slot(name: &'static str, guard: &'static str) -> SlotSpec {
    SlotSpec { name, optional: true, variadic: false, guard: Some(guard) }
}
const fn variadic_slot(name: &'static str, guard: &'static str) -> SlotSpec {
    SlotSpec { name, optional: true, variadic: true, guard: Some(guard) }
}

const IO_DTYPE_NAMES: &[&str] = &["bf16", "bfloat16", "f16", "float16", "f32", "float32"];
const SWIZZLE_NAMES: &[&str] = &["none", "b32", "32", "b64", "64", "b128", "128"];
const DECAY_NAMES: &[&str] = &["none", "per_head", "per_key_dim"];
const MASK_NAMES: &[&str] = &["full", "causal", "sliding_window"];
const CONV_ORDER_NAMES: &[&str] = &["qkv", "vqk", "kqv", "qvk", "kvq", "vkq"];
/// The state a query reads: after its token's update, before it, or apart from its own write (a staged step's) or
/// its group's (a chunk's, `ranks`).
const READOUT_NAMES: &[&str] = &["after", "before", "apart"];
const STEP_GATES_NAMES: &[&str] = &["given", "law", "rated"];
const GEMM_SCALE_MODES: &[&str] = &[
    "none", "unscaled", "step_scales", "step_scales_1x128", "step128",
    "mxfp8", "block_scaled_mxfp8", "nvfp4", "block_scaled_nvfp4", "mxfp8_w", "weight_only_mxfp8",
    "nvfp4_w", "weight_only_nvfp4",
];
const GEMM_OUT_DTYPES: &[&str] = &[
    "f32", "float32", "bf16", "bfloat16", "f16", "float16",
    "f8e4m3", "fp8_e4m3", "f8e4m3fn", "float8_e4m3fn", "mxfp8", "nvfp4",
];
const GEMM_EPILOGUES: &[&str] = &[
    "plain", "none", "bias", "residual", "residual_add", "bias_residual", "bias_residual_add",
    "silu", "gelu", "relu_sq", "relusq", "swiglu", "swiglu_packed", "geglu", "geglu_packed",
];
const GEMM_GATHER_MODES: &[&str] =
    &["none", "gathered_rows", "rows", "gathered_steps", "steps", "gathered_both", "both"];
const PROJ_RECIPES: &[&str] = &["blockwise_fp8", "mxfp8", "nvfp4"];
const PROJ_FORMS: &[&str] = &["single", "gated_chain"];
const PROJ_ACTIVATIONS: &[&str] = &["swiglu", "geglu", "relu_sq_glu"];

const PROJ_FWD_ATTRS: &[AttrSpec] = &[
    req_str("recipe", PROJ_RECIPES),
    opt_str("form", "single", PROJ_FORMS),
    opt_str("activation", "swiglu", PROJ_ACTIVATIONS),
    req_str("out_dtype", IO_DTYPE_NAMES),
    opt_bool("grouped", false),
    opt_u32_inferred("banks"),
    opt_str_none("rounded_to", IO_DTYPE_NAMES),
    opt_bool("save_codes", true),
    opt_bool("keep_activation", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const PROJ_BWD_ATTRS: &[AttrSpec] = &[
    req_str("recipe", PROJ_RECIPES),
    opt_str("form", "single", PROJ_FORMS),
    opt_str("activation", "swiglu", PROJ_ACTIVATIONS),
    req_str("out_dtype", IO_DTYPE_NAMES),
    req_str("grad_dtype", IO_DTYPE_NAMES),
    opt_str_none("grad_dtype_up", IO_DTYPE_NAMES),
    opt_str_none("grad_dtype_down", IO_DTYPE_NAMES),
    opt_str_none("x_dtype", IO_DTYPE_NAMES),
    opt_bool("grouped", false),
    opt_u32_inferred("banks"),
    opt_str_none("rounded_to", IO_DTYPE_NAMES),
    opt_bool("save_codes", true),
    opt_bool("keep_activation", false),
    opt_bool("want_dx", true),
    opt_bool("want_dw", true),
    opt_bool_inferred("want_dw_up"),
    opt_bool_inferred("want_dw_down"),
    opt_bool("quantized_cotangent", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const ROW_NORM_ATTRS: &[AttrSpec] = &[
    req_str("kind", &["rmsnorm", "layernorm"]),
    opt_str("residual", "none", &["none", "add", "stream", "injected"]),
    opt_str("gate_form", "none", &["none", "gate_after", "gate_after_rounded", "gate_first", "gate_first_rounded"]),
    opt_str("gate_activation", "silu", &["silu", "sigmoid"]),
    opt_str("epilogue", "plain", &["plain", "fp8_e4m3", "row_quantize_fp8_e4m3", "stats_only"]),
    opt_bool("has_weight", true),
    opt_bool("has_bias", false),
    opt_bool("weight_offset", false),
    opt_bool("after_cast", false),
    opt_bool("inverse_rounded", false),
    opt_bool("weight_first", false),
    opt_u32("weight_period", 1),
    opt_u32("inject_group_size", 1),
    opt_bool("has_stream_cotangent", false),
    opt_bool("has_total", false),
    opt_bool("emit_msq", false),
    opt_str_none("hook", &[]),
    opt_f64("eps", 1e-6),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const ROW_NORM_BWD_ATTRS: &[AttrSpec] = &[
    req_str("kind", &["rmsnorm", "layernorm"]),
    opt_str("residual", "none", &["none", "add", "stream", "injected"]),
    opt_str("gate_form", "none", &["none", "gate_after", "gate_after_rounded", "gate_first", "gate_first_rounded"]),
    opt_str("gate_activation", "silu", &["silu", "sigmoid"]),
    opt_str("epilogue", "plain", &["plain", "fp8_e4m3", "row_quantize_fp8_e4m3", "stats_only"]),
    opt_bool("has_weight", true),
    opt_bool("has_bias", false),
    opt_bool("weight_offset", false),
    opt_bool("after_cast", false),
    opt_bool("inverse_rounded", false),
    opt_bool("weight_first", false),
    opt_u32("weight_period", 1),
    opt_u32("inject_group_size", 1),
    opt_bool("has_stream_cotangent", false),
    opt_bool("stat_is_inv", false),
    opt_str_none("epilogue_hook", &[]),
    opt_str_none("hook", &[]),
    opt_bool("omit_dx", false),
    opt_f64("eps", 1e-6),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const SWIGLU_ATTRS: &[AttrSpec] = &[
    req_str("layout", &["apart", "packed"]),
    req_bool("backward"),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const MHC_COLLAPSED_ATTRS: &[AttrSpec] = &[
    req_u32("streams"),
    req_bool("backward"),
    opt_bool("has_weight", true),
    opt_bool("weight_offset", false),
    opt_bool("after_cast", false),
    opt_bool("weight_first", false),
    opt_bool("inverse_rounded", false),
    opt_bool("has_read_cotangent", false),
    opt_str_none("formed", &[]),
    opt_str_none("epilogue_hook", &[]),
    opt_str_none("hook", &[]),
    opt_str_none("hook_outs", &[]),
    opt_str_none("io_dtype", IO_DTYPE_NAMES),
    opt_str_none("out_dtype", IO_DTYPE_NAMES),
    opt_str_none("weight_dtype", IO_DTYPE_NAMES),
    opt_f64("eps", 1e-6),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const MHC_STREAM_MIX_ATTRS: &[AttrSpec] = &[
    req_str("kind", &["memory_blend", "mhc_residual_mix", "mhc"]),
    req_u32("streams"),
    req_bool("backward"),
    opt_bool("emit_squares", false),
    opt_bool("transpose_mix", false),
    opt_bool("emit_param_grads", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const SINKHORN_ATTRS: &[AttrSpec] = &[
    req_u32("dim"),
    req_u32("iters"),
    req_bool("backward"),
    opt_f64("eps", 1e-6),
    opt_bool("accurate", false),
    opt_bool("transpose_output", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
];

const MIXED_SOURCES_ATTRS: &[AttrSpec] = &[
    req_str("kind", &["anchored", "mixture"]),
    req_u32("sources"),
    req_bool("scaled"),
    opt_bool("backward", false),
    opt_bool("last_partial", false),
    opt_bool("emit_stream", false),
    opt_u32("table_rows", 0),
    opt_bool("want_dweights", false),
    opt_bool("has_known", false),
    opt_bool("has_valid", false),
    opt_bool("shifted", false),
    opt_f64("eps", 1e-6),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const GATED_READ_ATTRS: &[AttrSpec] = &[
    req_u32("ways"),
    req_bool("backward"),
    opt_u32("run_cols", 0),
    opt_bool("has_other", false),
    opt_str_none("streams_prologue", &[]),
    opt_str_none("hook", &[]),
    opt_str_none("hook_outs", &[]),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const BLOCK_QUANTIZE_ATTRS: &[AttrSpec] = &[
    req_str("format", &["mxfp8", "nvfp4"]),
    opt_bool("transpose", false),
    opt_bool("tiled_scales", false),
    opt_bool("dual_orientation", false),
    opt_bool("tiled_scales_col", false),
    opt_bool_inferred("batched"),
    opt_bool("has_live", false),
    opt_str_none("rounded_to", IO_DTYPE_NAMES),
    opt_bool("dynamic_tensor_scale", false),
    opt_f64_none("tensor_scale"),
    opt_bool("fused_gated_swiglu", false),
    opt_bool("keep_activation", false),
    opt_str_none("prologue", &[]),
    opt_u32("input_parts", 1),
    opt_str_none("decoded_dtype", IO_DTYPE_NAMES),
    opt_str_none("kept_dtype", IO_DTYPE_NAMES),
    opt_u32("scale_group_blocks", 1),
    opt_bool("ceil_pow2_scale", false),
    opt_bool("block_2d_128", false),
    opt_i64_list("slices"),
    opt_bool("per_row_46_mae", false),
    opt_bool("slice_planes", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
];

const ROUTER_ATTRS: &[AttrSpec] = &[
    req_u32("top_k"),
    req_bool("renormalize"),
    opt_bool("emit_counts", false),
    opt_str("score_function", "softmax", &["softmax", "sigmoid", "sqrtsoftplus"]),
    opt_bool("has_bias", false),
    opt_bool("bias_in_weights", false),
    opt_u32("expert_groups", 1),
    opt_u32("groups_per_token", 1),
    opt_str("group_score", "top2", &["top2", "max"]),
    opt_f64_none("excluded_group_score"),
    opt_f64("weight_sum_epsilon", 0.0),
    opt_f64("weight_sum_min", 0.0),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
];

const GATHER_ROW_ATTRS: &[AttrSpec] = &[
    req_str("kind", &["gather_sum", "gather_dot"]),
    req_u32("routes"),
    opt_str_none("output_dtype", IO_DTYPE_NAMES),
    opt_bool("has_weights", true),
    opt_bool("has_initial", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const TOP_K_MASK_ATTRS: &[AttrSpec] = &[
    req_u32("top_k"),
    opt_bool_inferred("has_keep"),
    opt_bool_inferred("mask_output"),
    opt_bool("emit_indices", false),
    opt_bool("emit_values", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
];

const CHUNKED_PREFIX_SCAN_ATTRS: &[AttrSpec] = &[
    req_str("op", &["add", "mul", "max", "min", "logsumexp", "lse", "affine"]),
    opt_bool("exclusive", false),
    opt_bool("reverse", false),
    opt_bool("emit_chunk_totals", false),
    opt_bool("has_carry_in", false),
    opt_f64("input_scale", 1.0),
    opt_bool("has_addend", false),
    opt_bool("has_zero_mask", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
];

const ROW_CHAIN_ATTRS: &[AttrSpec] = &[
    opt_str_none("out_dtype", IO_DTYPE_NAMES),
    opt_str("reduce", "none", &["none", "sum", "max", "mean", "softmax", "rmsnorm", "layernorm"]),
    opt_bool("has_weight", true),
    opt_bool("has_bias", false),
    opt_bool("weight_offset", false),
    opt_f64("eps", 1e-6),
    opt_u32_inferred("num_sides"),
    opt_u32_inferred("num_aux_outs"),
    opt_str_none("pre_ops", &[]),
    opt_str_none("post_ops", &[]),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const ROW_MAP_ATTRS: &[AttrSpec] = &[
    req_str("program", &[]),
    opt_str_none("outputs", &[]),
    opt_str_none("aliases", &[]),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 0),
    opt_u32("row_width_hint", 0),
];

const REDUCTION_ATTRS: &[AttrSpec] = &[
    req_str("kind", &["rmsnorm", "layernorm", "softmax", "row_softmax", "rowsum", "row_sum", "rowmax", "row_max"]),
    opt_str("epilogue", "plain", &["plain", "silu_gate", "fp8_e4m3", "row_quantize_fp8_e4m3"]),
    opt_bool_inferred("has_weight"),
    opt_bool("has_bias", false),
    opt_bool("has_residual", false),
    opt_f64_none("eps"),
    opt_f64_none("scale"),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_u32("threads_per_block", 256),
    opt_u32("row_width_hint", 0),
];

/// Shared attention attributes carried by `rime.attention` prefill/backward and both decode calls,
/// extended with each call's own deltas.
macro_rules! attention_attrs {
    ($($own:expr),* $(,)?) => {
        &[
            req_str("mask", MASK_NAMES),
            opt_u32_inferred("window_size"),
            req_f64("scale"),
            opt_bool("softcap", false),
            opt_f64_none("softcap_val"),
            opt_u32("value_dim", 0),
            opt_str("layout", "bhsd", &["bhsd", "bshd"]),
            opt_u32("heads", 0),
            opt_bool("spans", false),
            opt_u32("runs", 1),
            opt_bool("ids", false),
            opt_bool("bits", false),
            opt_str_none("sinks", &["head", "query"]),
            opt_str_none("initial", &["carried", "carried_values"]),
            opt_str("values", "value", &["value", "key"]),
            opt_bool("accurate", false),
            opt_str("precision", "default", &["default", "highest"]),
            opt_str("grads", "all", &["all", "dq"]),
            opt_str_none("bias", &["key", "dense", "separable", "band"]),
            opt_bool("bias_grads", false),
            opt_f64_none("fill"),
            opt_f64_none("dropout"),
            opt_bool("drop_queries", false),
            opt_bool("drop_keys", false),
            opt_bool("query_scales", false),
            opt_bool("key_scales", false),
            opt_f64_none("rounds"),
            // The edges (`stage4_families::parse_attention_edges`): the output's gate, the queries' prologue, the pullback of
            // their rotations, and a deterministic backward.
            opt_str_none("gate", &["sigmoid", "silu", "softplus", "softplus2"]),
            opt_f64_none("output_scale"),
            opt_bool("keeps_ungated", false),
            opt_bool("query_norm", false),
            opt_f64_none("query_norm_eps"),
            opt_bool("key_norm", false),
            opt_str_none("rope", &["half", "interleaved"]),
            opt_str_none("rope_span", &["leading", "trailing"]),
            opt_u32("rotary_dim", 0),
            opt_bool_inferred("query_rope"),
            opt_bool_inferred("key_rope"),
            opt_str_none("prologue_order", &["norm_rope", "rope_norm"]),
            opt_bool("keeps_prologued", false),
            opt_bool("deterministic", false),
            opt_bool("uses_pdl", false),
            $($own,)*
        ]
    };
}

const ATTENTION_PREFILL_ATTRS: &[AttrSpec] = attention_attrs!(
    req_str("direction", &["forward", "fwd", "backward", "bwd", "delta"]),
    opt_str_none("delta_form", &["output", "products"]),
    opt_bool("output_only", false),
    opt_u32("block_q", 0),
    opt_u32("block_kv", 0),
    opt_u32("head_dim", 0),
    opt_u32("stages", 0),
    opt_u32("cluster_ctas", 1),
    opt_bool("allow_nonportable_cluster", false),
    opt_bool("uses_cta_group_2", false),
    opt_u32("gqa_ratio", 0),
    opt_str_none("swizzle", SWIZZLE_NAMES),
    opt_str_none("output_dtype", &["f32", "bf16", "f16"]),
);

/// The attributes of a decode on the prefill forward (`stage4_families::decode_on_forward`) or the vector kernels: the
/// cache (its pages, rows the batch rows choose, values in the keys, codes), the surface `rime.attention` takes, and the
/// split call's own after them.
macro_rules! decode_attrs {
    ($($own:expr),* $(,)?) => {
        attention_attrs!(
            opt_u32("page_size", 0),
            opt_bool("kv_head_major_pages", false),
            opt_bool("sources", false),
            opt_bool("has_sinks", false),
            opt_u32("requested_block_kv", 0),
            opt_str_none("codes", &["s8", "e4m3", "e5m2"]),
            opt_str_none("kv_scales", &["token", "block32"]),
            $($own,)*
        )
    };
}

/// A direct decode's.
const ATTENTION_DECODE_DIRECT_ATTRS: &[AttrSpec] = decode_attrs!();

/// A split decode's: its count of parts and the keys it plans them over. Its sinks and carried state are its merge's.
const ATTENTION_DECODE_SPLIT_ATTRS: &[AttrSpec] = decode_attrs!(opt_u32("requested_splits", 0), opt_u32("seq_kv", 0));

/// A merge's: the sinks and carried state it folds in, and the gate of its output.
const ATTENTION_DECODE_MERGE_ATTRS: &[AttrSpec] = &[
    opt_str_none("sinks", &["head", "query"]),
    opt_str_none("initial", &["carried", "carried_values"]),
    opt_str_none("gate", &["sigmoid", "silu", "softplus", "softplus2"]),
    opt_f64_none("output_scale"),
    opt_bool("accurate", false),
    opt_str("precision", "default", &["default", "highest"]),
    opt_bool("uses_pdl", false),
];

/// Shared GEMM attributes across dense, grouped GMM, and grouped TGMM calls, extended with per-form deltas.
macro_rules! gemm_attrs {
    ($($own:expr),* $(,)?) => {
        &[
            opt_str_none("hook", &[]),
            opt_str_none("prologue_a", &[]),
            opt_str_none("prologue_b", &[]),
            opt_str_none("prologue_a_packing", &[]),
            opt_str_none("prologue_b_packing", &[]),
            opt_bool("first", false),
            opt_bool("scatter", false),
            opt_str("scale_mode", "none", GEMM_SCALE_MODES),
            opt_str_none("input_dtype", &["nvfp4", "mxfp4"]),
            opt_str_none("output_dtype", GEMM_OUT_DTYPES),
            opt_str("epilogue", "plain", GEMM_EPILOGUES),
            opt_str("gather_mode", "none", GEMM_GATHER_MODES),
            opt_bool_inferred("accumulate"),
            opt_bool("inplace", false),
            opt_u32_inferred("inplace_side"),
            opt_bool("tiled_scales", false),
            opt_bool("persistent", true),
            opt_bool("uses_clc", false),
            opt_u32("requested_tile_m", 0),
            opt_u32("requested_tile_n", 0),
            opt_u32("requested_tile_k", 0),
            opt_u32("requested_stages", 0),
            opt_str("b_layout", "nk", &["nk", "kn"]),
            // B in parts side by side, each its own operand after A (`Stage4GemmPlan::b_parts`); a kernel
            // gradient's one (any other refused, `validate_kind_fields`).
            opt_u32("b_parts", 1),
            opt_bool("has_a_tensor_scale", false),
            opt_bool("has_b_tensor_scale", false),
            opt_bool("has_b_column_scales", false),
            opt_bool("has_out_tensor_scale_buf", false),
            opt_bool("round_pre_act", false),
            opt_bool("accurate", false),
            opt_bool("uses_pdl", false),
            $($own,)*
        ]
    };
}

const GEMM_DENSE_ATTRS: &[AttrSpec] = gemm_attrs!(
    opt_u32("requested_splits", 0),
    opt_f64_none("out_tensor_scale"),
    opt_bool("deterministic", false),
    opt_bool("explicit", false),
);

const GEMM_GROUPED_GMM_ATTRS: &[AttrSpec] = gemm_attrs!(
    opt_bool("routed_prologue_a", false),
    opt_u32("k_parts", 1),
);

const GEMM_GROUPED_TGMM_ATTRS: &[AttrSpec] = gemm_attrs!(opt_u32("requested_splits", 0));

const SPLITK_GEMV_ATTRS: &[AttrSpec] = &[
    opt_str_none("prologue_b", &[]),
    opt_str_none("prologue_b_packing", &[]),
    opt_str("scale_mode", "none", GEMM_SCALE_MODES),
    opt_f64_none("w_tensor_scale"),
    opt_str("epilogue", "plain", GEMM_EPILOGUES),
    opt_str_none("output_dtype", GEMM_OUT_DTYPES),
    opt_str_none("gather_mode", GEMM_GATHER_MODES),
    opt_bool_inferred("routed"),
    opt_bool_inferred("accumulate"),
    opt_bool("round_pre_act", false),
    opt_u32("requested_splits", 0),
    opt_u32("requested_tile_k", 0),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const SPLITK_GEMV_MERGE_ATTRS: &[AttrSpec] = &[
    opt_str("epilogue", "plain", GEMM_EPILOGUES),
    opt_u32("requested_splits", 0),
    opt_str_none("output_dtype", GEMM_OUT_DTYPES),
    opt_str_none("io_dtype", IO_DTYPE_NAMES),
    opt_str_none("gather_mode", GEMM_GATHER_MODES),
    opt_bool_inferred("routed"),
    opt_u32("groups", 0),
    opt_bool_inferred("accumulate"),
    opt_bool("round_pre_act", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const LINEAR_CE_ATTRS: &[AttrSpec] = &[
    opt_bool_inferred("has_bias"),
    opt_bool("round_logits", false),
    opt_bool_inferred("emit_best"),
    opt_bool("store_logits", false),
    opt_u32("requested_tile_m", 0),
    opt_u32("requested_tile_n", 0),
    opt_u32("requested_tile_k", 0),
    opt_u32("requested_stages", 0),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const LINEAR_CE_MERGE_ATTRS: &[AttrSpec] = &[
    req_u32("vocab_size"),
    opt_bool_inferred("emit_best"),
    opt_bool("keep_oob_logsumexp", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const SYRK_ATTRS: &[AttrSpec] = &[
    opt_str_none("output_dtype", IO_DTYPE_NAMES),
    opt_str("a_layout", "mk", &["mk", "km"]),
    opt_bool_inferred("accumulate"),
    opt_bool("inplace", false),
    opt_u32("requested_tile", 0),
    opt_bool("uses_pdl", false),
];

const CHAINED_GEMM_ATTRS: &[AttrSpec] = &[
    opt_str_none("output_dtype", IO_DTYPE_NAMES),
    opt_bool_inferred("has_bias"),
    opt_bool("uses_pdl", false),
];

const BATCHED_GEMM_ATTRS: &[AttrSpec] = &[
    opt_str_none("output_dtype", GEMM_OUT_DTYPES),
    opt_str("epilogue", "plain", GEMM_EPILOGUES),
    opt_str("a_layout", "mk", &["mk", "km"]),
    opt_str("b_layout", "nk", &["nk", "kn"]),
    opt_bool_inferred("accumulate"),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
    opt_bool("deterministic", false),
];

const RECURRENCE_STEP_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    req_bool("delta_rule"),
    opt_bool("has_skip", false),
    opt_bool("has_active", false),
    opt_bool("has_state_in", true),
    opt_bool_inferred("has_state_out"),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const RECURRENCE_STEP_POOL_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    req_bool("delta_rule"),
    opt_bool("has_skip", false),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const RECURRENCE_STEP_STAGED_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    req_bool("delta_rule"),
    opt_u32("conv_width", 0),
    opt_bool("has_bias", false),
    opt_bool("has_silu", false),
    opt_bool("has_skip", false),
    opt_bool("has_active", false),
    opt_bool("qk_l2norm", false),
    opt_f64("q_scale", 1.0),
    opt_bool("has_gated_rmsnorm", false),
    opt_bool("gate_first", false),
    opt_f64("norm_eps", 1e-6),
    opt_bool("norm_round_in", false),
    opt_bool("stochastic_bf16_state", false),
    opt_bool("last_only", false),
    opt_bool("has_output", true),
    opt_bool("has_write_gate", false),
    opt_bool("has_own", false),
    opt_bool("norm_rounded", false),
    opt_str("readout", "after", READOUT_NAMES),
    opt_str("gate_activation", "silu", &["silu", "sigmoid"]),
    opt_str("conv_order", "vqk", CONV_ORDER_NAMES),
    opt_u32("key_heads", 0),
    opt_str("gates", "given", STEP_GATES_NAMES),
    opt_f64_none("gate_bound"),
    opt_f64_none("gate_limit_lo"),
    opt_f64_none("gate_limit_hi"),
    opt_bool("write_step", false),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const RECURRENCE_BWD_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    req_bool("delta_rule"),
    opt_bool("has_skip", false),
    opt_bool("has_state_in", true),
    opt_bool("has_state_out", false),
    opt_u32("num_heads", 0),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

/// The states' gradient's walk's attributes: the decay and rule, the final state's gradient, the chunk size and value
/// block a caller asks for, a packed row's chunk table and a forked call's table of memories (`slots_given`,
/// `slots_held`: its forks table after the chunk table, its given memories' gradient in the entering state's place
/// and its held ones' after its results), its documents' entry writes' gradients (`slots_entries`, after the
/// held ones'), and whether `dv_new` is written unrounded in fp32 (`wide`, `ChunkRecurrenceBwdSpec::wide`).
const RECURRENCE_CHUNK_BWD_DQ_DH_ATTRS: &[AttrSpec] = &[
    opt_bool("score_tape", false),
    opt_bool("key_tape", false),
    opt_bool("query_tape", false),
    opt_f64("q_scale", 1.0),
    req_str("decay", DECAY_NAMES),
    req_bool("delta_rule"),
    opt_bool("has_state_out", false),
    opt_u32("requested_chunk_size", 0),
    opt_u32("requested_value_block", 0),
    opt_bool("has_chunks", false),
    opt_u32("slots_given", 0),
    opt_u32("slots_held", 0),
    opt_u32("slots_entries", 0),
    opt_u32("slots_turns", 0),
    opt_str("readout", "after", READOUT_NAMES),
    opt_u32("ranks", 1),
    opt_bool("wide", false),
    opt_bool("whole", false),
    opt_bool("step_exponents", false),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

/// The output launch's attributes: the decay, the chunk size and value block a caller asks for, a packed row's chunk
/// table (`has_chunks`, the launch's last operand), the state its queries read (`readout`, apart from each group
/// of `ranks` tokens' writes; `ChunkRecurrenceBwdSpec::readout`), whether it writes its output in fp32 (`wide`,
/// `ChunkRecurrenceBwdSpec::wide`), its caller reading it wider than the tokens, and whether it weighs each token's
/// own write (`has_own`, `F32 [Hv, Dk]` after the decays; `ChunkRecurrenceBwdSpec::own`).
const RECURRENCE_CHUNK_O_ATTRS: &[AttrSpec] = &[
    opt_bool("score_tape", false),
    opt_bool("query_tape", false),
    opt_bool("tapes_only", false),
    req_str("decay", DECAY_NAMES),
    opt_bool("delta_rule", true),
    opt_bool("has_write_gate", false),
    opt_bool("has_state_in", false),
    opt_bool("has_state_out", false),
    opt_u32("requested_chunk_size", 0),
    opt_u32("requested_value_block", 0),
    opt_bool("has_chunks", false),
    opt_str("readout", "after", READOUT_NAMES),
    opt_u32("ranks", 1),
    opt_bool("wide", false),
    opt_bool("whole", false),
    opt_bool("step_exponents", false),
    opt_bool("has_own", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

/// The states' launch's attributes: the chunked forward's, the rule (`delta_rule`: the delta rule's `W` and `V_new`,
/// the linear rule's values as they come, its write gate scaling its decayed keys where `has_write_gate`) and a forked
/// call's table of memories (`slots_given`, `slots_held`: its given memories in the entering state's place, its forks
/// table after the chunk table and its held memories after its results) and its documents' entry writes
/// (`slots_entries`, an operand after the forks table). For `independent`, documents enter only given
/// slots and the last chunk of each document writes the held slot with that chunk's index.
const RECURRENCE_CHUNK_H_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    opt_bool("delta_rule", true),
    opt_bool("key_tape", false),
    opt_bool("has_write_gate", false),
    opt_bool("has_state_in", false),
    opt_bool("has_state_out", false),
    opt_u32("requested_chunk_size", 0),
    opt_u32("requested_value_block", 0),
    opt_bool("has_chunks", false),
    opt_u32("slots_given", 0),
    opt_u32("slots_held", 0),
    opt_u32("slots_entries", 0),
    opt_u32("slots_turns", 0),
    opt_bool("independent", false),
    opt_bool("whole", false),
    opt_bool("step_exponents", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

/// The forward WY launch's attributes (`rime.recurrence_chunk_wu`).
const RECURRENCE_CHUNK_WU_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    opt_bool("has_state_in", false),
    opt_bool("has_state_out", false),
    opt_u32("requested_chunk_size", 0),
    opt_u32("requested_value_block", 0),
    opt_bool("has_chunks", false),
    opt_bool("has_reads", false),
    opt_bool("key_tape", false),
    opt_bool("step_exponents", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

/// The WY backward launch's attributes (`rime.recurrence_chunk_wu_bwd`).
const RECURRENCE_CHUNK_WY_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    opt_bool("has_state_in", false),
    opt_bool("has_state_out", false),
    opt_u32("requested_chunk_size", 0),
    opt_u32("requested_value_block", 0),
    opt_bool("has_chunks", false),
    opt_bool("has_reads", false),
    opt_bool("step_decay", false),
    opt_bool("step_exponents", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const RECURRENCE_CHUNK_BWD_WY_KEY_ATTRS: &[AttrSpec] = &[
    req_str("decay", DECAY_NAMES),
    req_bool("delta_rule"),
    opt_bool("has_write_gate", false),
    opt_u32("requested_chunk_size", 0),
    opt_u32("requested_value_block", 0),
    opt_bool("has_chunks", false),
    opt_str("readout", "after", READOUT_NAMES),
    opt_u32("ranks", 1),
    opt_bool("step_decay", false),
    opt_bool("whole", false),
    opt_bool("step_exponents", false),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const DEPTHWISE_CONV1D_FWD_ATTRS: &[AttrSpec] = &[
    opt_bool("has_bias", false),
    opt_bool("has_silu", false),
    opt_bool("has_state_in", false),
    opt_bool("has_state_out", false),
    opt_bool("has_valid", false),
    opt_bool("has_documents", false),
    opt_f64("norm_eps", 1e-6),
    opt_i64_list("piece_heads"),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const DEPTHWISE_CONV1D_BWD_ATTRS: &[AttrSpec] = &[
    opt_bool("has_bias", false),
    opt_bool("has_silu", false),
    opt_bool("has_state_in", false),
    opt_bool("has_state_out", false),
    opt_bool("has_valid", false),
    opt_bool("has_documents", false),
    opt_f64("norm_eps", 1e-6),
    opt_i64_list("piece_heads"),
    opt_bool("inplace", false),
    opt_bool("accurate", false),
    opt_bool("uses_pdl", false),
];

const CHANNEL_WALK_ATTRS: &[AttrSpec] = &[opt_u32("span_tokens", 0), opt_bool("uses_pdl", false)];
/// A selective scan's: the channel walk's, whether its step is `softplus(dt + bias)` of a `bias` operand, and a
/// forked call's table of states (`slots_given`, `slots_held`: its given states in the state's place, its forks
/// table after the starts, its held states the forward's result and the backward's operand after the given ones,
/// their gradient the backward's last result).
const SELECTIVE_SCAN_ATTRS: &[AttrSpec] = &[
    opt_u32("span_tokens", 0),
    opt_bool("uses_pdl", false),
    opt_bool("biased", false),
    opt_u32("slots_given", 0),
    opt_u32("slots_held", 0),
];

/// QSA's packing: whether it launches as its grid's dependent.
const PACKED_BITS_ATTRS: &[AttrSpec] = &[opt_bool("uses_pdl", false)];

const INDEXER_SCORES_ATTRS: &[AttrSpec] = &[
    req_f64("scale"),
    opt_bool("paged", false),
    opt_u32("per", 0),
    opt_u32("size", 0),
    opt_bool("has_live", false),
    opt_bool("has_offset", false),
    opt_u32("total_keys", 0),
    opt_bool("uses_pdl", false),
];

const TILED_FUSED_ATTRS: &[AttrSpec] = &[
    req_str("dag_hex", &[]),
    opt_bool("accurate", false),
    opt_bool("deterministic", false),
    opt_bool("uses_pdl", false),
];

macro_rules! decode_kv_operands {
    ($($extra:expr),* $(,)?) => {
        &[
            req_slot("q"),
            req_slot("k"),
            opt_slot("v", "values != key"),
            opt_slot("span_starts", "spans"),
            opt_slot("span_ends", "spans"),
            opt_slot("query_ids", "spans && ids"),
            opt_slot("key_ids", "spans && ids"),
            opt_slot("key_bits", "spans && bits"),
            req_slot("kv_lens"),
            opt_slot("page_table", "page_size > 0"),
            opt_slot("sources", "sources"),
            opt_slot("key_code_scales", "codes != none"),
            opt_slot("value_code_scales", "codes != none"),
            $($extra,)*
            opt_slot("query_norm", "query_norm"),
            opt_slot("query_cos", "rope != none && query_rope != false"),
            opt_slot("query_sin", "rope != none && query_rope != false"),
        ]
    };
}

/// Complete catalog of every `rime.*` composite lowered by `librime_xla.so`.
pub const COMPOSITE_SCHEMAS: &[CompositeSchema] = &[
    // --- Stage 4 rows ---
    CompositeSchema {
        name: COMPOSITE_ROW_NORM_FWD,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: ROW_NORM_ATTRS,
        operands: &[
            req_slot("x"),
            opt_slot("weight", "has_weight"),
            opt_slot("bias", "has_bias"),
            opt_slot("branch", "residual != none"),
            opt_slot("inject", "residual == injected"),
            opt_slot("gate", "gate_form != none"),
            opt_slot("total", "has_total"),
            opt_slot("hook_sides", "hook != none"),
        ],
        results: &[
            opt_slot("out", "epilogue != stats_only"),
            opt_slot("stream_out", "residual != none"),
            req_slot("stat0"),
            opt_slot("stat1", "kind == layernorm || emit_msq"),
            opt_slot("scale_out", "epilogue == fp8_e4m3 || epilogue == row_quantize_fp8_e4m3"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_ROW_NORM_BWD,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: ROW_NORM_BWD_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("dy"),
            req_slot("stat0"),
            opt_slot("stat1", "kind == layernorm"),
            opt_slot("weight", "has_weight"),
            opt_slot("bias", "has_bias && epilogue_hook != none"),
            opt_slot("gate", "gate_form != none"),
            opt_slot("d_stream", "has_stream_cotangent"),
            opt_slot("branch", "residual == injected"),
            opt_slot("epilogue_hook_sides", "epilogue_hook != none"),
            opt_slot("hook_sides", "hook != none"),
        ],
        results: &[
            opt_slot("dx", "!omit_dx"),
            opt_slot("dgate", "gate_form != none"),
            opt_slot("dinject", "residual == injected"),
            opt_slot("dw_partials", "has_weight"),
            opt_slot("db_partials", "has_bias"),
            opt_slot("hook_outs", "hook != none"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_SWIGLU,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: SWIGLU_ATTRS,
        operands: &[
            req_slot("gate_or_packed"),
            opt_slot("up", "layout == apart"),
            opt_slot("dy", "backward"),
        ],
        results: &[
            req_slot("out_or_dgate"),
            opt_slot("dup", "backward && layout == apart"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_MHC_COLLAPSED_NORM,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: MHC_COLLAPSED_ATTRS,
        operands: &[
            opt_slot("streams", "formed == none"),
            req_slot("pre"),
            opt_slot("dy", "backward"),
            opt_slot("msq", "backward"),
            opt_slot("weight", "has_weight"),
            opt_slot("dread", "backward && has_read_cotangent"),
            opt_slot("formed_sides", "formed != none"),
            opt_slot("hook_sides", "hook != none"),
            opt_slot("epilogue_sides", "epilogue_hook != none"),
        ],
        results: &[
            opt_slot("y_or_dstreams", "!backward || hook == none"),
            req_slot("read_or_dpre"),
            opt_slot("msq_or_dw_partials", "!backward || has_weight"),
            opt_slot("hook_outs", "backward && hook != none"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_MHC_STREAM_MIX,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: MHC_STREAM_MIX_ATTRS,
        operands: &[
            req_slot("lanes_or_dout"),
            req_slot("mix"),
            req_slot("rate"),
            opt_slot("lanes", "backward && emit_param_grads"),
            opt_slot("branch", "!backward || emit_param_grads"),
        ],
        results: &[
            req_slot("out_or_dlanes"),
            opt_slot("dbranch", "backward"),
            opt_slot("squares", "!backward && emit_squares"),
            opt_slot("dmix", "backward && emit_param_grads"),
            opt_slot("drate", "backward && emit_param_grads"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_SINKHORN,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: SINKHORN_ATTRS,
        operands: &[req_slot("logits"), opt_slot("cotangent", "backward")],
        results: &[req_slot("out")],
    },
    CompositeSchema {
        name: COMPOSITE_MIXED_SOURCES,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: MIXED_SOURCES_ATTRS,
        operands: &[
            opt_slot("sources", "!last_partial || sources > 1"),
            opt_slot("weights", "table_rows > 0"),
            req_slot("query"),
            req_slot("starts"),
            opt_slot("bias", "kind == anchored"),
            opt_slot("known", "has_known"),
            opt_slot("valid", "has_valid"),
            opt_slot("state", "shifted || last_partial"),
            opt_slot("anchor", "last_partial"),
            opt_slot("d_out", "backward"),
            opt_slot("d_stream", "backward && emit_stream"),
        ],
        results: &[
            opt_slot("out", "!backward"),
            opt_slot("stream_out", "!backward && emit_stream"),
            opt_slot("d_sources", "backward && (!last_partial || sources > 1)"),
            opt_slot("d_query", "backward"),
            opt_slot("d_starts", "backward"),
            opt_slot("d_bias", "backward && kind == anchored"),
            opt_slot("d_known", "backward && has_known"),
            opt_slot("d_state", "backward && (shifted || last_partial)"),
            opt_slot("d_anchor", "backward && last_partial"),
            opt_slot("d_weights", "backward && table_rows > 0 && want_dweights"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_GATED_READ,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: GATED_READ_ATTRS,
        operands: &[
            req_slot("up"),
            req_slot("streams"),
            opt_slot("streams_prologue_sides", "!backward && streams_prologue != none"),
            opt_slot("d_read", "backward"),
            opt_slot("other", "backward && has_other"),
            opt_slot("hook_sides", "backward && hook != none"),
        ],
        results: &[
            req_slot("out_or_d_up"),
            opt_slot("d_streams", "backward && hook == none"),
            opt_slot("hook_outs", "backward && hook != none"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_BLOCK_QUANTIZE,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: BLOCK_QUANTIZE_ATTRS,
        operands: &[
            req_slot("x"),
            opt_slot("live", "has_live"),
            opt_slot("tensor_scale_buf", "dynamic_tensor_scale"),
            opt_slot("prologue_sides", "prologue != none"),
        ],
        results: &[
            opt_slot("codes", "decoded_dtype == none"),
            opt_slot("scales", "decoded_dtype == none"),
            opt_slot("decoded", "decoded_dtype != none"),
            opt_slot("codes_col", "dual_orientation"),
            opt_slot("scales_col", "dual_orientation"),
            opt_slot("row_scales", "per_row_46_mae"),
            opt_slot("activation", "keep_activation || kept_dtype != none"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_ROUTER,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: ROUTER_ATTRS,
        operands: &[req_slot("logits"), opt_slot("bias", "has_bias")],
        results: &[
            req_slot("weights"),
            req_slot("indices"),
            req_slot("scores"),
            opt_slot("counts", "emit_counts"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_GATHER_ROW,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: GATHER_ROW_ATTRS,
        operands: &[
            req_slot("rows"),
            req_slot("table"),
            opt_slot("against", "kind == gather_dot"),
            opt_slot("weights", "kind == gather_sum && has_weights"),
            opt_slot("initial", "kind == gather_sum && has_initial"),
        ],
        results: &[req_slot("out")],
    },
    CompositeSchema {
        name: COMPOSITE_TOP_K_MASK,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: TOP_K_MASK_ATTRS,
        operands: &[req_slot("values"), opt_slot("keep", "has_keep")],
        results: &[
            req_slot("masked_or_mask"),
            opt_slot("indices", "emit_indices"),
            opt_slot("top_values", "emit_values"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_CHUNKED_PREFIX_SCAN,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: CHUNKED_PREFIX_SCAN_ATTRS,
        operands: &[
            opt_slot("a", "op == affine"),
            req_slot("b"),
            opt_slot("carry_a_in", "has_carry_in && op == affine"),
            opt_slot("carry_b_in", "has_carry_in"),
            opt_slot("addend", "has_addend"),
            opt_slot("zero_mask", "has_zero_mask"),
        ],
        results: &[
            opt_slot("out_a", "op == affine"),
            req_slot("out_b"),
            opt_slot("chunk_totals_a", "emit_chunk_totals && op == affine"),
            opt_slot("chunk_totals_b", "emit_chunk_totals"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_ROW_CHAIN,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: ROW_CHAIN_ATTRS,
        operands: &[
            req_slot("x"),
            opt_slot("sides", "num_sides > 0"),
            opt_slot("weight", "has_weight && (reduce == rmsnorm || reduce == layernorm)"),
            opt_slot("bias", "has_bias && reduce == layernorm"),
        ],
        results: &[req_slot("out"), opt_slot("aux_outs", "num_aux_outs > 0")],
    },
    CompositeSchema {
        name: COMPOSITE_ROW_MAP,
        family: CompositeFamily::Rows,
        version: COMPOSITE_VERSION,
        attrs: ROW_MAP_ATTRS,
        operands: &[req_slot("sides")],
        results: &[req_slot("outputs")],
    },
    // --- Stage 4 reduction / prefill attention / chunked recurrence ---
    CompositeSchema {
        name: COMPOSITE_REDUCTION,
        family: CompositeFamily::Reduction,
        version: COMPOSITE_VERSION,
        attrs: REDUCTION_ATTRS,
        operands: &[
            req_slot("x"),
            opt_slot("weight", "has_weight"),
            opt_slot("bias", "has_bias"),
            opt_slot("residual", "has_residual"),
            opt_slot("gate", "epilogue == silu_gate"),
        ],
        results: &[
            req_slot("out"),
            opt_slot("scales", "epilogue == fp8_e4m3 || epilogue == row_quantize_fp8_e4m3"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_ATTENTION,
        family: CompositeFamily::AttentionPrefill,
        version: COMPOSITE_VERSION,
        attrs: ATTENTION_PREFILL_ATTRS,
        // The guards read `direction` as the bridge does (`fwd` and `bwd` its aliases; `delta` the backward's `D` alone, on
        // its layout), and `query_rope`/`key_rope` as inferred where unset (on with a rope: the queries', and a
        // backward's keys').
        operands: &[
            req_slot("q"),
            req_slot("k"),
            opt_slot("v", "values != key"),
            opt_slot("gate", "gate != none"),
            opt_slot("dout", "(direction == backward || direction == bwd || direction == delta)"),
            opt_slot("lse", "(direction == backward || direction == bwd || direction == delta)"),
            opt_slot("lse_tail", "(direction == backward || direction == bwd || direction == delta)"),
            // `D`, or a delta's `O` where it is of the output form (a dropout's is of the products form, unless stated).
            opt_slot("d_scratch", "(direction == backward || direction == bwd) || direction == delta && delta_form == output || direction == delta && delta_form == none && dropout == none"),
            // `dQ`'s zeros (a delta's `D`'s terms), but of a backward of two passes (deterministic, or turning the queries'
            // rotations back), whose pass of the queries' gradient writes `dQ` whole (`two_passes`).
            opt_slot("dq_init", "direction == delta || (direction == backward || direction == bwd) && !deterministic && (rope == none || query_rope == false)"),
            // A deterministic delta's turns at its partials of `D`, and the ticket its CTAs draw their tiles by.
            opt_slot("turns_init", "direction == delta && deterministic"),
            opt_slot("ticket_init", "direction == delta && deterministic"),
            opt_slot("span_starts", "spans"),
            opt_slot("span_ends", "spans"),
            opt_slot("span_q_ids", "spans && ids"),
            opt_slot("span_k_ids", "spans && ids"),
            opt_slot("span_bits", "spans && bits"),
            opt_slot("bias", "bias != none"),
            opt_slot("bias_k", "bias == separable"),
            opt_slot("band_origin", "bias == band"),
            opt_slot("dropout_seed", "dropout != none"),
            opt_slot("dropout_rows", "dropout != none"),
            opt_slot("dropout_heads", "dropout != none"),
            opt_slot("dropout_queries", "dropout != none && drop_queries"),
            opt_slot("dropout_keys", "dropout != none && drop_keys"),
            opt_slot("query_scales", "query_scales"),
            opt_slot("key_scales", "key_scales"),
            opt_slot("sinks", "(direction == forward || direction == fwd) && sinks != none"),
            opt_slot("initial_m", "(direction == forward || direction == fwd) && initial != none"),
            opt_slot("initial_l", "(direction == forward || direction == fwd) && initial != none"),
            opt_slot("initial_o", "(direction == forward || direction == fwd) && initial == carried_values"),
            opt_slot("query_norm", "(direction == forward || direction == fwd) && query_norm"),
            opt_slot("query_cos", "rope != none && query_rope != false"),
            opt_slot("query_sin", "rope != none && query_rope != false"),
            opt_slot("key_cos", "(direction == backward || direction == bwd) && rope != none && key_rope != false"),
            opt_slot("key_sin", "(direction == backward || direction == bwd) && rope != none && key_rope != false"),
            opt_slot("dbias_init", "(direction == backward || direction == bwd) && bias_grads"),
            opt_slot("dbias_k_init", "(direction == backward || direction == bwd) && bias_grads && bias == separable"),
        ],
        results: &[
            req_slot("out_or_dq"),
            opt_slot("lse_or_dk", "(direction == forward || direction == fwd) || (direction == backward || direction == bwd) && grads != dq"),
            opt_slot("dv_or_lse_tail", "(direction == forward || direction == fwd) || (direction == backward || direction == bwd) && grads != dq"),
            opt_slot("ungated", "(direction == forward || direction == fwd) && keeps_ungated"),
            opt_slot("q_prologued", "(direction == forward || direction == fwd) && keeps_prologued"),
            opt_slot("dout_ungated", "direction == delta && gate != none"),
            opt_slot("dgate", "direction == delta && gate != none"),
            opt_slot("turns", "direction == delta && deterministic"),
            opt_slot("ticket", "direction == delta && deterministic"),
            opt_slot("dbias", "(direction == backward || direction == bwd) && bias_grads"),
            opt_slot("dbias_k", "(direction == backward || direction == bwd) && bias_grads && bias == separable"),
        ],
    },
    // --- Stage 4 FlashDecoding / QSA attention ---
    CompositeSchema {
        name: COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
        family: CompositeFamily::AttentionDecodeQsa,
        version: COMPOSITE_VERSION,
        attrs: ATTENTION_DECODE_SPLIT_ATTRS,
        operands: decode_kv_operands!(),
        results: &[req_slot("partial_o"), req_slot("partial_lse")],
    },
    CompositeSchema {
        name: COMPOSITE_ATTENTION_DECODE_MERGE,
        family: CompositeFamily::AttentionDecodeQsa,
        version: COMPOSITE_VERSION,
        attrs: ATTENTION_DECODE_MERGE_ATTRS,
        operands: &[
            req_slot("partial_o"),
            req_slot("partial_lse"),
            opt_slot("sinks", "sinks != none"),
            opt_slot("carried_m", "initial != none"),
            opt_slot("carried_l", "initial != none"),
            opt_slot("carried_acc", "initial == carried_values"),
            opt_slot("gate", "gate != none"),
        ],
        results: &[req_slot("out"), req_slot("lse")],
    },
    CompositeSchema {
        name: COMPOSITE_ATTENTION_DECODE_DIRECT,
        family: CompositeFamily::AttentionDecodeQsa,
        version: COMPOSITE_VERSION,
        attrs: ATTENTION_DECODE_DIRECT_ATTRS,
        operands: decode_kv_operands!(
            opt_slot("sinks", "sinks != none || has_sinks"),
            opt_slot("carried_m", "initial != none"),
            opt_slot("carried_l", "initial != none"),
            opt_slot("carried_acc", "initial == carried_values"),
            opt_slot("gate", "gate != none"),
        ),
        // A decode keeps neither the ungated output nor its prologued queries (`stage4_families::decode_on_forward`).
        results: &[req_slot("out"), req_slot("lse")],
    },
    // --- Stage 4 GEMM / grouped GEMM / Split-K GEMV / Linear-CE ---
    CompositeSchema {
        name: COMPOSITE_STAGE4_GEMM,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: GEMM_DENSE_ATTRS,
        operands: &[
            req_slot("a"),
            req_slot("b"),
            opt_slot("scales_and_epilogue", "scale_mode / epilogue / accumulate"),
        ],
        results: &[req_slot("out"), opt_slot("out_scales", "output_dtype in {mxfp8, nvfp4}")],
    },
    CompositeSchema {
        name: COMPOSITE_GROUPED_GMM,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: GEMM_GROUPED_GMM_ATTRS,
        operands: &[
            req_slot("a"),
            req_slot("b"),
            req_slot("offsets"),
            opt_slot("scales_gather_epilogue", "scale_mode / gather_mode / epilogue / accumulate"),
        ],
        results: &[req_slot("out"), opt_slot("out_scales", "output_dtype in {mxfp8, nvfp4}")],
    },
    CompositeSchema {
        name: COMPOSITE_GROUPED_TGMM,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: GEMM_GROUPED_TGMM_ATTRS,
        operands: &[
            req_slot("lhs"),
            req_slot("rhs"),
            req_slot("offsets"),
            opt_slot("scales_epilogue", "scale_mode / epilogue / accumulate"),
        ],
        results: &[req_slot("out"), opt_slot("out_scales", "output_dtype in {mxfp8, nvfp4}")],
    },
    CompositeSchema {
        name: COMPOSITE_SPLITK_GEMV,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: SPLITK_GEMV_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("w"),
            opt_slot("routes_scales_epilogue", "gather_mode / scale_mode / epilogue / accumulate"),
        ],
        results: &[req_slot("out_or_partials")],
    },
    CompositeSchema {
        name: COMPOSITE_SPLITK_GEMV_MERGE,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: SPLITK_GEMV_MERGE_ATTRS,
        operands: &[
            req_slot("partials"),
            opt_slot("routes_epilogue", "gather_mode / epilogue / accumulate"),
        ],
        results: &[req_slot("out")],
    },
    CompositeSchema {
        name: COMPOSITE_LINEAR_CE,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: LINEAR_CE_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("w"),
            req_slot("targets"),
            opt_slot("bias", "has_bias"),
        ],
        results: &[
            req_slot("tile_max"),
            req_slot("tile_sum_exp"),
            req_slot("tile_target_logit"),
            req_slot("tile_rest"),
            opt_slot("tile_best_idx", "emit_best"),
            opt_slot("logits", "store_logits"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_LINEAR_CE_MERGE,
        family: CompositeFamily::Gemm,
        version: COMPOSITE_VERSION,
        attrs: LINEAR_CE_MERGE_ATTRS,
        operands: &[
            req_slot("tile_max"),
            req_slot("tile_sum_exp"),
            req_slot("tile_target_logit"),
            req_slot("tile_rest"),
            opt_slot("tile_best_idx", "emit_best"),
            req_slot("targets"),
        ],
        results: &[
            req_slot("loss"),
            req_slot("peak"),
            req_slot("mass"),
            req_slot("rest"),
            opt_slot("best_idx", "emit_best"),
        ],
    },
    // --- Stage 4 specialized GEMM ---
    CompositeSchema {
        name: COMPOSITE_SYRK,
        family: CompositeFamily::GemmExt,
        version: COMPOSITE_VERSION,
        attrs: SYRK_ATTRS,
        operands: &[req_slot("a"), opt_slot("acc", "accumulate")],
        results: &[req_slot("c")],
    },
    CompositeSchema {
        name: COMPOSITE_CHAINED_GEMM,
        family: CompositeFamily::GemmExt,
        version: COMPOSITE_VERSION,
        attrs: CHAINED_GEMM_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("w0"),
            req_slot("w1"),
            opt_slot("w2..", "num_outputs > 2"),
            opt_slot("biases", "has_bias"),
        ],
        results: &[req_slot("y0"), req_slot("y1"), opt_slot("y2..", "num_outputs > 2")],
    },
    CompositeSchema {
        name: COMPOSITE_BATCHED_GEMM,
        family: CompositeFamily::GemmExt,
        version: COMPOSITE_VERSION,
        attrs: BATCHED_GEMM_ATTRS,
        operands: &[
            req_slot("a"),
            req_slot("b"),
            opt_slot("epilogue_and_acc", "epilogue / accumulate"),
        ],
        results: &[req_slot("c")],
    },
    // --- Stage 4 quantized projection & gated chain ---
    CompositeSchema {
        name: COMPOSITE_PROJ_FWD,
        family: CompositeFamily::Proj,
        version: COMPOSITE_VERSION,
        attrs: PROJ_FWD_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("w"),
            opt_slot("w_up", "form == gated_chain || banks == 2"),
            opt_slot("w_down", "form == gated_chain"),
            opt_slot("group_offsets", "grouped"),
            opt_slot("x_tensor_scale", "recipe == nvfp4"),
            opt_slot("w_tensor_scale", "recipe == nvfp4"),
        ],
        results: &[
            req_slot("y"),
            opt_slot("joined", "form == gated_chain"),
            opt_slot("kept", "form == gated_chain && keep_activation"),
            req_slot("x_codes"),
            req_slot("x_scales"),
            opt_slot("x_t_codes", "save_codes"),
            opt_slot("x_t_scales", "save_codes"),
            req_slot("w_codes"),
            req_slot("w_scales"),
            opt_slot("w_w_codes", "save_codes"),
            opt_slot("w_w_scales", "save_codes"),
            opt_slot("w_up_codes", "form == gated_chain || banks == 2"),
            opt_slot("w_up_scales", "form == gated_chain || banks == 2"),
            opt_slot("w_up_w_codes", "(form == gated_chain || banks == 2) && save_codes"),
            opt_slot("w_up_w_scales", "(form == gated_chain || banks == 2) && save_codes"),
            opt_slot("hidden_codes", "form == gated_chain"),
            opt_slot("hidden_scales", "form == gated_chain"),
            opt_slot("w_down_codes", "form == gated_chain"),
            opt_slot("w_down_scales", "form == gated_chain"),
            opt_slot("w_down_w_codes", "form == gated_chain && save_codes"),
            opt_slot("w_down_w_scales", "form == gated_chain && save_codes"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_PROJ_BWD,
        family: CompositeFamily::Proj,
        version: COMPOSITE_VERSION,
        attrs: PROJ_BWD_ATTRS,
        operands: &[
            opt_slot(
                "w_down_w_codes",
                "form == gated_chain && (want_dx || want_dw || want_dw_up == true) || form == gated_chain && want_dw_up == none && want_dw",
            ),
            opt_slot(
                "w_down_w_scales",
                "form == gated_chain && (want_dx || want_dw || want_dw_up == true) || form == gated_chain && want_dw_up == none && want_dw",
            ),
            opt_slot("w_w_codes", "want_dx"),
            opt_slot("w_w_scales", "want_dx"),
            opt_slot("w_up_w_codes", "want_dx && (form == gated_chain || banks == 2)"),
            opt_slot("w_up_w_scales", "want_dx && (form == gated_chain || banks == 2)"),
            opt_slot(
                "x_t_codes",
                "want_dw || want_dw_up == true || want_dw_up == none && (banks == 2 || form == gated_chain) && want_dw",
            ),
            opt_slot(
                "x_t_scales",
                "want_dw || want_dw_up == true || want_dw_up == none && (banks == 2 || form == gated_chain) && want_dw",
            ),
            opt_slot(
                "joined",
                "form == gated_chain && (want_dx || want_dw || want_dw_up == true) || form == gated_chain && want_dw_down == true && !keep_activation || form == gated_chain && want_dw_down == none && want_dw && !keep_activation",
            ),
            opt_slot(
                "kept",
                "form == gated_chain && want_dw_down == true && keep_activation || form == gated_chain && want_dw_down == none && want_dw && keep_activation",
            ),
            opt_slot("dy", "!quantized_cotangent"),
            opt_slot("dy_up", "form == single && !quantized_cotangent && banks == 2"),
            opt_slot("dy_codes", "form == single && quantized_cotangent && want_dx"),
            opt_slot("dy_scales", "form == single && quantized_cotangent && want_dx"),
            opt_slot("dy_up_codes", "form == single && quantized_cotangent && want_dx && banks == 2"),
            opt_slot("dy_up_scales", "form == single && quantized_cotangent && want_dx && banks == 2"),
            opt_slot("dy_t_codes", "form == single && quantized_cotangent && want_dw"),
            opt_slot("dy_t_scales", "form == single && quantized_cotangent && want_dw"),
            opt_slot(
                "dy_up_t_codes",
                "form == single && quantized_cotangent && banks == 2 && want_dw_up == true || form == single && quantized_cotangent && banks == 2 && want_dw_up == none && want_dw",
            ),
            opt_slot(
                "dy_up_t_scales",
                "form == single && quantized_cotangent && banks == 2 && want_dw_up == true || form == single && quantized_cotangent && banks == 2 && want_dw_up == none && want_dw",
            ),
            opt_slot("group_offsets", "grouped"),
            opt_slot("dy_tensor_scale", "recipe == nvfp4"),
            opt_slot("w_tensor_scale", "recipe == nvfp4 && want_dx"),
            opt_slot("x_tensor_scale", "recipe == nvfp4 && want_dw"),
        ],
        results: &[
            opt_slot("dx", "want_dx"),
            opt_slot("dw", "want_dw"),
            opt_slot(
                "dw_up",
                "want_dw_up == true || want_dw_up == none && (banks == 2 || form == gated_chain) && want_dw",
            ),
            opt_slot(
                "dw_down",
                "want_dw_down == true || want_dw_down == none && form == gated_chain && want_dw",
            ),
        ],
    },
    // --- Stage 4 recurrence step / backward / depthwise conv1d ---
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_STEP,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_STEP_ATTRS,
        operands: &[
            req_slot("q"),
            req_slot("k"),
            req_slot("v"),
            opt_slot("state_in", "has_state_in"),
            opt_slot("decay", "decay != none"),
            opt_slot("beta", "delta_rule"),
            opt_slot("skip", "has_skip"),
            opt_slot("active", "has_active"),
        ],
        results: &[req_slot("out"), opt_slot("state_out", "has_state_out")],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_STEP_POOL,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_STEP_POOL_ATTRS,
        operands: &[
            req_slot("q"),
            req_slot("k"),
            req_slot("v"),
            req_slot("state_pool"),
            req_slot("src_slots"),
            req_slot("dst_slots"),
            opt_slot("decay", "decay != none"),
            opt_slot("beta", "delta_rule"),
            opt_slot("skip", "has_skip"),
        ],
        results: &[req_slot("out"), req_slot("state_pool_out")],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_STEP_STAGED,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_STEP_STAGED_ATTRS,
        operands: &[
            req_slot("x_or_q"),
            req_slot("held_or_k"),
            req_slot("taps_or_v"),
            opt_slot("conv_bias", "conv_width >= 2 && has_bias"),
            req_slot("state_in"),
            opt_slot("decay", "decay != none && gates == given"),
            opt_slot("gate_preact", "decay != none && gates == law"),
            opt_slot("log_a", "decay != none && gates == law"),
            opt_slot("gate_bias", "decay != none && gates == law"),
            opt_slot("rate", "decay != none && gates == rated"),
            opt_slot("beta", "(delta_rule || has_write_gate) && !write_step"),
            opt_slot("skip", "has_skip"),
            opt_slot("own", "has_own"),
            opt_slot("active", "has_active"),
            opt_slot("gate", "has_gated_rmsnorm"),
            opt_slot("out_weight", "has_gated_rmsnorm"),
        ],
        results: &[
            opt_slot("out", "has_output"),
            req_slot("state_out"),
            opt_slot("held_out", "conv_width >= 2"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_BWD,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_BWD_ATTRS,
        operands: &[
            req_slot("q"),
            req_slot("k"),
            req_slot("v"),
            req_slot("do"),
            req_slot("h_states"),
            opt_slot("dh_final", "has_state_out"),
            opt_slot("decay", "decay != none"),
            opt_slot("beta", "delta_rule"),
            opt_slot("skip", "has_skip"),
        ],
        results: &[
            req_slot("dq"),
            req_slot("dk"),
            req_slot("dv"),
            req_slot("dh_init"),
            opt_slot("ddecay", "decay != none"),
            opt_slot("dbeta", "delta_rule"),
            opt_slot("dskip", "has_skip"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_CHUNK_BWD_DQ_DH_ATTRS,
        operands: &[
            req_slot("q"),
            req_slot("k"),
            req_slot("do"),
            opt_slot("w_wy", "delta_rule"),
            opt_slot("decay", "decay != none"),
            opt_slot("dh_final", "has_state_out"),
            opt_slot("scores", "score_tape"),
            opt_slot("chunks", "has_chunks"),
            opt_slot("forks", "slots_given > 0"),
            opt_slot("turns", "slots_turns > 0"),
        ],
        results: &[
            req_slot("dh_chunks"),
            req_slot("dh0"),
            req_slot("dv_new"),
            opt_slot("dheld", "slots_held > 0"),
            opt_slot("dentries", "slots_entries > 0"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_CHUNK_BWD_WY_KEY_ATTRS,
        operands: &[
            req_slot("q"),
            req_slot("k"),
            req_slot("v_new"),
            req_slot("do"),
            req_slot("h_chunks"),
            req_slot("dh_chunks"),
            opt_slot("dv_new", "delta_rule"),
            opt_slot("beta", "has_write_gate"),
            opt_slot("decay", "decay != none"),
            opt_slot("chunks", "has_chunks"),
        ],
        results: &[
            req_slot("dq"),
            req_slot("dk"),
            opt_slot("dw", "delta_rule"),
            opt_slot("ddecay", "decay != none"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_CHUNK_WU,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_CHUNK_WU_ATTRS,
        operands: &[
            req_slot("k"),
            req_slot("v"),
            req_slot("beta"),
            opt_slot("decay", "decay != none"),
            opt_slot("reads", "has_reads"),
            opt_slot("chunks", "has_chunks"),
        ],
        results: &[req_slot("w"), req_slot("u"), req_slot("inverse"), opt_slot("kg", "key_tape")],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_CHUNK_H,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_CHUNK_H_ATTRS,
        operands: &[
            req_slot("k"),
            opt_slot("w", "delta_rule"),
            req_slot("u"),
            opt_slot("beta", "has_write_gate"),
            opt_slot("decay", "decay != none"),
            opt_slot("h0", "has_state_in"),
            opt_slot("chunks", "has_chunks"),
            opt_slot("forks", "slots_given > 0"),
            opt_slot("turns", "slots_turns > 0"),
            opt_slot("entries", "slots_entries > 0"),
        ],
        results: &[
            req_slot("h_chunks"),
            opt_slot("v_new", "delta_rule"),
            opt_slot("h_final", "has_state_out"),
            opt_slot("held", "slots_held > 0"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_CHUNK_O,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_CHUNK_O_ATTRS,
        operands: &[
            req_slot("q"),
            req_slot("k"),
            opt_slot("v_new", "!tapes_only"),
            opt_slot("h_chunks", "!tapes_only"),
            opt_slot("beta", "has_write_gate"),
            opt_slot("decay", "decay != none"),
            opt_slot("own", "has_own"),
            opt_slot("chunks", "has_chunks"),
        ],
        results: &[
            opt_slot("out", "!tapes_only"),
            opt_slot("scores", "score_tape"),
            opt_slot("qg", "query_tape"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: RECURRENCE_CHUNK_WY_ATTRS,
        operands: &[
            req_slot("k"),
            req_slot("v"),
            req_slot("beta"),
            opt_slot("decay", "decay != none"),
            opt_slot("reads", "has_reads"),
            req_slot("inverse"),
            req_slot("dw"),
            req_slot("du"),
            opt_slot("chunks", "has_chunks"),
        ],
        results: &[
            req_slot("dk"),
            req_slot("dv"),
            req_slot("dbeta"),
            opt_slot("ddecay", "decay != none"),
            opt_slot("dreads", "has_reads"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_DEPTHWISE_CONV1D_FWD,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: DEPTHWISE_CONV1D_FWD_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("weight"),
            opt_slot("bias", "has_bias"),
            opt_slot("state_in", "has_state_in"),
            opt_slot("valid", "has_valid"),
            opt_slot("documents", "has_documents"),
        ],
        results: &[req_slot("out_or_pieces"), opt_slot("state_out", "has_state_out")],
    },
    CompositeSchema {
        name: COMPOSITE_DEPTHWISE_CONV1D_BWD,
        family: CompositeFamily::RecurrenceStep,
        version: COMPOSITE_VERSION,
        attrs: DEPTHWISE_CONV1D_BWD_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("weight"),
            // Each piece's output gradient, as many as `piece_heads` names (one without it).
            req_slot("dy"),
            opt_slot("bias", "has_bias"),
            opt_slot("state_in", "has_state_in"),
            opt_slot("dstate_out", "has_state_out"),
            opt_slot("valid", "has_valid"),
            opt_slot("documents", "has_documents"),
        ],
        results: &[
            req_slot("dx"),
            req_slot("dweight"),
            opt_slot("dbias", "has_bias"),
            opt_slot("dstate_in", "has_state_in"),
        ],
    },
    // --- Stage 4 channel walks: whether a call packs documents is its operands' count ---
    CompositeSchema {
        name: COMPOSITE_WKV4,
        family: CompositeFamily::ChannelWalk,
        version: COMPOSITE_VERSION,
        attrs: CHANNEL_WALK_ATTRS,
        operands: &[
            req_slot("key"), req_slot("value"), req_slot("decay"), req_slot("bonus"),
            req_slot("state"), opt_slot("starts", "packed documents"),
        ],
        results: &[req_slot("y"), req_slot("final"), req_slot("entering")],
    },
    CompositeSchema {
        name: COMPOSITE_WKV4_BWD,
        family: CompositeFamily::ChannelWalk,
        version: COMPOSITE_VERSION,
        attrs: CHANNEL_WALK_ATTRS,
        operands: &[
            req_slot("key"), req_slot("value"), req_slot("decay"), req_slot("bonus"),
            req_slot("entering"), opt_slot("starts", "packed documents"), req_slot("dy"), req_slot("dfinal"),
        ],
        results: &[
            req_slot("dkey"), req_slot("dvalue"), req_slot("ddecay"), req_slot("dbonus"), req_slot("dstate"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_DIAGONAL_SCAN,
        family: CompositeFamily::ChannelWalk,
        version: COMPOSITE_VERSION,
        attrs: CHANNEL_WALK_ATTRS,
        operands: &[req_slot("x"), req_slot("g"), req_slot("state"), opt_slot("starts", "packed documents")],
        results: &[req_slot("y"), req_slot("final"), req_slot("entering")],
    },
    CompositeSchema {
        name: COMPOSITE_DIAGONAL_SCAN_BWD,
        family: CompositeFamily::ChannelWalk,
        version: COMPOSITE_VERSION,
        attrs: CHANNEL_WALK_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("g"),
            req_slot("entering"),
            opt_slot("starts", "packed documents"),
            req_slot("dy"),
            req_slot("dfinal"),
        ],
        results: &[req_slot("dx"), req_slot("dg"), req_slot("dstate")],
    },
    CompositeSchema {
        name: COMPOSITE_SELECTIVE_SCAN,
        family: CompositeFamily::ChannelWalk,
        version: COMPOSITE_VERSION,
        attrs: SELECTIVE_SCAN_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("dt"),
            req_slot("A"),
            req_slot("B"),
            req_slot("C"),
            req_slot("D"),
            req_slot("state"),
            opt_slot("bias", "biased"),
            opt_slot("starts", "packed documents"),
            opt_slot("forks", "slots_given > 0"),
        ],
        results: &[
            req_slot("y"),
            req_slot("final"),
            opt_slot("entering", "slots_given == 0"),
            opt_slot("held", "slots_held > 0"),
        ],
    },
    CompositeSchema {
        name: COMPOSITE_SELECTIVE_SCAN_BWD,
        family: CompositeFamily::ChannelWalk,
        version: COMPOSITE_VERSION,
        attrs: SELECTIVE_SCAN_ATTRS,
        operands: &[
            req_slot("x"),
            req_slot("dt"),
            req_slot("A"),
            req_slot("B"),
            req_slot("C"),
            req_slot("D"),
            req_slot("entering"),
            opt_slot("held", "slots_held > 0"),
            opt_slot("bias", "biased"),
            opt_slot("starts", "packed documents"),
            opt_slot("forks", "slots_given > 0"),
            req_slot("dy"),
            req_slot("dfinal"),
        ],
        results: &[
            req_slot("dx"),
            req_slot("ddt"),
            req_slot("dA"),
            req_slot("dB"),
            req_slot("dC"),
            req_slot("dD"),
            req_slot("dstate"),
            opt_slot("dbias", "biased"),
            opt_slot("dheld", "slots_held > 0"),
        ],
    },
    // --- QSA's selection packed as bits: what a call states is its operands' count ---
    CompositeSchema {
        name: COMPOSITE_PACKED_BITS,
        family: CompositeFamily::BitPacking,
        version: COMPOSITE_VERSION,
        attrs: PACKED_BITS_ATTRS,
        operands: &[
            req_slot("chosen"),
            req_slot("entry"),
            opt_slot("own", "three or five operands"),
            opt_slot("query_ids", "four or five operands"),
            opt_slot("key_ids", "four or five operands"),
        ],
        results: &[req_slot("words")],
    },
    CompositeSchema {
        name: COMPOSITE_PACKED_SLOT_BITS,
        family: CompositeFamily::BitPacking,
        version: COMPOSITE_VERSION,
        attrs: PACKED_BITS_ATTRS,
        operands: &[req_slot("slots"), req_slot("count"), req_slot("query_ids"), req_slot("key_ids")],
        results: &[req_slot("words")],
    },
    CompositeSchema {
        name: COMPOSITE_INDEXER_SCORES,
        family: CompositeFamily::IndexerScores,
        version: COMPOSITE_VERSION,
        attrs: INDEXER_SCORES_ATTRS,
        operands: &[
            req_slot("query"),
            req_slot("keys_or_pool"),
            opt_slot("table", "paged"),
            opt_slot("live", "has_live"),
            opt_slot("offset", "has_offset"),
        ],
        results: &[req_slot("scores")],
    },
    CompositeSchema {
        name: COMPOSITE_TILED_FUSED,
        family: CompositeFamily::TiledFused,
        version: COMPOSITE_VERSION,
        attrs: TILED_FUSED_ATTRS,
        operands: &[req_slot("inputs"), variadic_slot("extra_inputs", "dag.inputs.len() > 1")],
        results: &[req_slot("outputs"), variadic_slot("extra_outputs", "dag.outputs.len() > 1")],
    },
];

/// Looks up the canonical schema of `composite_name`, or `None` if unregistered.
pub fn schema_for(composite_name: &str) -> Option<&'static CompositeSchema> {
    COMPOSITE_SCHEMAS.iter().find(|s| s.name == composite_name)
}

/// Canonical wire dtype tags accepted by `Dtype::from_tag` and exported to Python.
pub const WIRE_DTYPE_TAGS: &[(&str, Dtype)] = &[
    ("bf16", Dtype::Bf16),
    ("f16", Dtype::F16),
    ("f32", Dtype::F32),
    ("f64", Dtype::F64),
    ("f8e4m3fn", Dtype::F8E4M3Fn),
    ("f8e5m2", Dtype::F8E5M2),
    ("s32", Dtype::S32),
    ("u32", Dtype::U32),
    ("s64", Dtype::S64),
    ("u64", Dtype::U64),
    ("pred", Dtype::Pred),
    ("u8", Dtype::U8),
    ("s8", Dtype::S8),
    ("f8e8m0fnu", Dtype::F8E8M0Fnu),
    ("f4e2m1fn", Dtype::F4E2M1Fn),
];

/// Canonical floating IO dtype tags supported by Stage 4 rows/attention/recurrence kernels.
pub const IO_DTYPE_TAGS: &[&str] = &["f32", "bf16", "f16"];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn composite_schemas_are_unique_well_typed_and_consistent() {
        let mut names = BTreeSet::new();
        for schema in COMPOSITE_SCHEMAS {
            assert!(
                names.insert(schema.name),
                "duplicate composite schema {:?}",
                schema.name
            );
            assert_eq!(schema.version, COMPOSITE_VERSION);
            assert_eq!(schema_for(schema.name).map(|s| s.name), Some(schema.name));
            assert!(!schema.operands.is_empty(), "{} has no operands", schema.name);
            assert!(!schema.results.is_empty(), "{} has no results", schema.name);
            for slots in [schema.operands, schema.results] {
                for (si, slot) in slots.iter().enumerate() {
                    if slot.variadic {
                        assert!(slot.optional, "{} variadic slot {:?} must be optional", schema.name, slot.name);
                        assert_eq!(si + 1, slots.len(), "{} variadic slot {:?} must be trailing", schema.name, slot.name);
                    }
                }
            }

            let mut attr_names = BTreeSet::new();
            for attr in schema.attrs {
                assert!(
                    attr_names.insert(attr.name),
                    "duplicate attr {:?} in {}",
                    attr.name,
                    schema.name
                );
                if attr.required {
                    assert!(
                        attr.default.is_none(),
                        "required attr {:?} in {} must not declare a default",
                        attr.name,
                        schema.name
                    );
                }
                if let Some(def) = attr.default {
                    match (attr.kind, def) {
                        (AttrKind::Bool, AttrDefault::Bool(_))
                        | (AttrKind::I64, AttrDefault::I64(_))
                        | (AttrKind::F64, AttrDefault::F64(_)) => {}
                        (AttrKind::Str, AttrDefault::Str(s)) => {
                            if !attr.allowed_values.is_empty() {
                                assert!(
                                    attr.allowed_values.contains(&s),
                                    "default {:?} of {:?} in {} not in allowed_values",
                                    s,
                                    attr.name,
                                    schema.name
                                );
                            }
                        }
                        _ => panic!(
                            "mismatched kind {:?} vs default {:?} for {:?} in {}",
                            attr.kind, def, attr.name, schema.name
                        ),
                    }
                }
            }
        }
    }

    #[test]
    fn wire_dtype_tags_round_trip_canonical_names() {
        for &(tag, dt) in WIRE_DTYPE_TAGS {
            assert_eq!(dt.wire_tag(), tag);
            assert_eq!(Dtype::from_tag(tag), Some(dt));
        }
        for &tag in IO_DTYPE_TAGS {
            assert!(Dtype::from_tag(tag).is_some());
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn corrected_composite_slots_match_planner_contracts() {
        use std::collections::BTreeMap;
        use crate::plan::{PlanOutcome, plan_region};
        use crate::wire::{AttrValue, DeviceTarget, RegionPlanRequest, TensorDesc};

        let eval_atom = |atom: &str, vals: &BTreeMap<String, Option<AttrValue>>| -> bool {
            let atom = atom.trim();
            if let Some(rest) = atom.strip_prefix('!') {
                return match vals.get(rest.trim()).and_then(|v| v.as_ref()) {
                    Some(AttrValue::Bool(b)) => !*b,
                    other => panic!("unexpected !{rest}: {other:?}"),
                };
            }
            if let Some((lhs, rhs)) = atom.split_once("==") {
                let (k, want) = (lhs.trim(), rhs.trim());
                return match vals.get(k).and_then(|v| v.as_ref()) {
                    None => want == "none",
                    Some(AttrValue::Str(s)) => s == want,
                    Some(AttrValue::Bool(b)) => (*b && want == "true") || (!*b && want == "false"),
                    Some(AttrValue::I64(n)) => n.to_string() == want,
                    Some(AttrValue::F64(v)) => want.parse::<f64>().is_ok_and(|w| w == *v),
                    other => panic!("unexpected == {atom}: {other:?}"),
                };
            }
            if let Some((lhs, rhs)) = atom.split_once("!=") {
                let (k, want) = (lhs.trim(), rhs.trim());
                return match vals.get(k).and_then(|v| v.as_ref()) {
                    None => want != "none",
                    Some(AttrValue::Str(s)) => s != want,
                    Some(AttrValue::Bool(b)) => b.to_string() != want,
                    Some(AttrValue::F64(_)) => want == "none",
                    other => panic!("unexpected != {atom}: {other:?}"),
                };
            }
            if let Some((lhs, rhs)) = atom.split_once(">=") {
                let (k, want) = (lhs.trim(), rhs.trim().parse::<i64>().unwrap());
                return matches!(vals.get(k).and_then(|v| v.as_ref()), Some(AttrValue::I64(n)) if *n >= want);
            }
            if let Some((lhs, rhs)) = atom.split_once('>') {
                let (k, want) = (lhs.trim(), rhs.trim().parse::<i64>().unwrap());
                return matches!(vals.get(k).and_then(|v| v.as_ref()), Some(AttrValue::I64(n)) if *n > want);
            }
            match vals.get(atom).and_then(|v| v.as_ref()) {
                Some(AttrValue::Bool(b)) => *b,
                other => panic!("unexpected bool atom {atom:?}: {other:?}"),
            }
        };
        let eval_guard = |guard: &str, vals: &BTreeMap<String, Option<AttrValue>>| -> bool {
            let eval_conj = |expr: &str| -> bool {
                expr.split("&&").all(|part| {
                    let p = part.trim().trim_start_matches('(').trim_end_matches(')');
                    if p.contains("||") {
                        p.split("||").any(|a| eval_atom(a, vals))
                    } else {
                        eval_atom(p, vals)
                    }
                })
            };
            // Top-level OR split outside parentheses.
            let mut depth = 0usize;
            let mut start = 0usize;
            let bytes = guard.as_bytes();
            let mut branches = Vec::new();
            let mut i = 0;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => depth = depth.saturating_sub(1),
                    b'|' if depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'|' => {
                        branches.push(&guard[start..i]);
                        i += 2;
                        start = i;
                        continue;
                    }
                    _ => {}
                }
                i += 1;
            }
            branches.push(&guard[start..]);
            branches.into_iter().any(|b| {
                let b = b.trim().trim_start_matches('(').trim_end_matches(')');
                eval_conj(b)
            })
        };
        let resolve_arities = |name: &str, attrs: &[(String, AttrValue)]| -> (usize, usize) {
            let schema = schema_for(name).unwrap();
            let mut vals: BTreeMap<String, Option<AttrValue>> = BTreeMap::new();
            for a in schema.attrs {
                let d = a.default.map(|def| match def {
                    AttrDefault::Bool(v) => AttrValue::Bool(v),
                    AttrDefault::I64(v) => AttrValue::I64(v),
                    AttrDefault::F64(v) => AttrValue::F64(v),
                    AttrDefault::Str(v) => AttrValue::Str(v.to_string()),
                });
                vals.insert(a.name.to_string(), d);
            }
            for (k, v) in attrs {
                vals.insert(k.clone(), Some(v.clone()));
            }
            let count = |slots: &[SlotSpec]| {
                slots
                    .iter()
                    .filter(|s| !s.optional || s.guard.is_some_and(|g| eval_guard(g, &vals)))
                    .count()
            };
            (count(schema.operands), count(schema.results))
        };

        let b300 = DeviceTarget {
            sm_count: 160,
            clock_mhz: 1965,
            l2_bytes: 96 * 1024 * 1024,
            driver_ptx_major: 9,
            ..DeviceTarget::B300
        };
        let td = |dtype: Dtype, dims: &[u64]| TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: Vec::new(),
        };
        let check_admitted = |name: &str, attrs: Vec<(String, AttrValue)>, operands: Vec<TensorDesc>, results: Vec<TensorDesc>| {
            let (s_ops, s_rets) = resolve_arities(name, &attrs);
            assert_eq!(
                (s_ops, s_rets),
                (operands.len(), results.len()),
                "{name} schema slot arity ({s_ops}, {s_rets}) != call ({}, {})",
                operands.len(),
                results.len()
            );
            let req = RegionPlanRequest {
                composite_name: name.to_string(),
                composite_version: 1,
                target: b300,
                operands,
                results,
                attrs,
                has_inplace_accumulator: false,
            };
            assert!(
                matches!(plan_region(&req).unwrap(), PlanOutcome::Accepted(_)),
                "{name} call expected Accepted"
            );
        };

        // 1. chunked_prefix_scan takes/returns affine `a` before `b` on every slot pair.
        check_admitted(
            COMPOSITE_CHUNKED_PREFIX_SCAN,
            vec![
                ("op".into(), AttrValue::Str("affine".into())),
                ("has_carry_in".into(), AttrValue::Bool(true)),
                ("emit_chunk_totals".into(), AttrValue::Bool(true)),
            ],
            vec![
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 1]),
                td(Dtype::F32, &[4, 1]),
            ],
            vec![
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 1]),
                td(Dtype::F32, &[4, 1]),
            ],
        );

        // 2. row_chain default reduce=none takes no weight; row_norm_fwd & reduction accept
        // row_quantize_fp8_e4m3; linear_ce result 3 is tile_rest matching linear_ce_merge.
        check_admitted(
            COMPOSITE_ROW_CHAIN,
            vec![
                ("reduce".into(), AttrValue::Str("none".into())),
                ("pre_ops".into(), AttrValue::Str("silu".into())),
            ],
            vec![td(Dtype::Bf16, &[4, 128])],
            vec![td(Dtype::Bf16, &[4, 128])],
        );
        check_admitted(
            COMPOSITE_ROW_NORM_FWD,
            vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("epilogue".into(), AttrValue::Str("row_quantize_fp8_e4m3".into())),
            ],
            vec![td(Dtype::Bf16, &[4, 128]), td(Dtype::Bf16, &[128])],
            vec![
                td(Dtype::F8E4M3Fn, &[4, 128]),
                td(Dtype::F32, &[4]),
                td(Dtype::F32, &[4]),
            ],
        );
        check_admitted(
            COMPOSITE_REDUCTION,
            vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("epilogue".into(), AttrValue::Str("row_quantize_fp8_e4m3".into())),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
            ],
            vec![td(Dtype::Bf16, &[4, 128]), td(Dtype::Bf16, &[128])],
            vec![td(Dtype::F8E4M3Fn, &[4, 128]), td(Dtype::F32, &[4])],
        );
        let lce = schema_for(COMPOSITE_LINEAR_CE).unwrap();
        let lce_m = schema_for(COMPOSITE_LINEAR_CE_MERGE).unwrap();
        assert_eq!(lce.results[3].name, "tile_rest");
        assert_eq!(lce_m.operands[3].name, "tile_rest");

        // 3. recurrence_bwd mandatory dh_init with has_state_out=false;
        // recurrence_step_staged has no rng_keys with stochastic_bf16_state=true.
        check_admitted(
            COMPOSITE_RECURRENCE_BWD,
            vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(false)),
                ("has_state_out".into(), AttrValue::Bool(false)),
            ],
            vec![
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::F32, &[8, 32, 4096]),
                td(Dtype::F32, &[8, 32]),
            ],
            vec![
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::Bf16, &[8, 32, 64]),
                td(Dtype::F32, &[8, 4096]),
                td(Dtype::F32, &[8, 32]),
            ],
        );
        let staged = schema_for(COMPOSITE_RECURRENCE_STEP_STAGED).unwrap();
        assert!(!staged.operands.iter().any(|s| s.name == "rng_keys"));

        // 4. rime.attention fwd + bwd(grads=dq) + bwd(separable bias_grads) arities match planner.
        check_admitted(
            COMPOSITE_ATTENTION,
            vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("heads".into(), AttrValue::I64(4)),
                ("grads".into(), AttrValue::Str("dq".into())),
                ("bias".into(), AttrValue::Str("separable".into())),
                ("bias_grads".into(), AttrValue::Bool(true)),
            ],
            vec![
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::Bf16, &[4, 128, 64]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128, 64]),
                td(Dtype::F32, &[1, 4, 128]),
                td(Dtype::F32, &[1, 4, 128]),
                td(Dtype::F32, &[1, 4, 128]),
                td(Dtype::F32, &[1, 4, 128]),
            ],
            vec![
                td(Dtype::F32, &[4, 128, 64]),
                td(Dtype::F32, &[1, 4, 128]),
                td(Dtype::F32, &[1, 4, 128]),
            ],
        );
        // A forward by its alias, gated and prologued, keeping both; and a backward's `D` alone.
        let attention = |direction: &str, more: &[(&str, AttrValue)]| -> Vec<(String, AttrValue)> {
            let mut attrs: Vec<(String, AttrValue)> = vec![
                ("direction".into(), AttrValue::Str(direction.into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("heads".into(), AttrValue::I64(4)),
            ];
            attrs.extend(more.iter().map(|(k, v)| ((*k).to_string(), v.clone())));
            attrs
        };
        let rows = |dtype: Dtype| td(dtype, &[4, 128, 64]);
        check_admitted(
            COMPOSITE_ATTENTION,
            attention("fwd", &[
                ("gate", AttrValue::Str("sigmoid".into())),
                ("keeps_ungated", AttrValue::Bool(true)),
                ("query_norm", AttrValue::Bool(true)),
                ("rope", AttrValue::Str("half".into())),
                ("keeps_prologued", AttrValue::Bool(true)),
            ]),
            vec![
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                td(Dtype::F32, &[64]),
                td(Dtype::F32, &[1, 128, 32]),
                td(Dtype::F32, &[1, 128, 32]),
            ],
            vec![rows(Dtype::F32), td(Dtype::F32, &[4, 128]), td(Dtype::F32, &[4, 128]), rows(Dtype::F32), rows(Dtype::Bf16)],
        );
        check_admitted(
            COMPOSITE_ATTENTION,
            attention("delta", &[]),
            vec![
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                rows(Dtype::F32),
                td(Dtype::F32, &[4, 128]),
            ],
            vec![td(Dtype::F32, &[4, 128])],
        );
        // A dropout's delta, of the walk's products: no `O`.
        check_admitted(
            COMPOSITE_ATTENTION,
            attention("delta", &[("dropout", AttrValue::F64(0.1))]),
            vec![
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                rows(Dtype::Bf16),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::F32, &[4, 128]),
                td(Dtype::S32, &[2]),
                td(Dtype::S32, &[1]),
                td(Dtype::S32, &[4]),
            ],
            vec![td(Dtype::F32, &[4, 128])],
        );
        // 5. rime.proj_fwd & rime.proj_bwd arities match stage4_proj planner contracts.
        check_admitted(
            COMPOSITE_PROJ_FWD,
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
            ],
            vec![td(Dtype::Bf16, &[256, 256]), td(Dtype::F32, &[256, 256])],
            vec![
                td(Dtype::Bf16, &[256, 256]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
            ],
        );
        check_admitted(
            COMPOSITE_PROJ_BWD,
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype".into(), AttrValue::Str("f32".into())),
                ("quantized_cotangent".into(), AttrValue::Bool(true)),
            ],
            vec![
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
                td(Dtype::F8E4M3Fn, &[256, 256]),
                td(Dtype::F8E8M0Fnu, &[2, 2, 32, 16]),
            ],
            vec![td(Dtype::Bf16, &[256, 256]), td(Dtype::F32, &[256, 256])],
        );

        // `rime.mhc_stream_mix` forward, backward dx-only, and backward with `emit_param_grads=true`
        // (5 operands `[dout, mix, rate, lanes, branch]`, 4 results `[dlanes, dbranch, dmix, drate]`).
        let mhc_attrs = |bwd: bool, pg: bool, tr: bool| {
            vec![
                ("kind".into(), AttrValue::Str("mhc_residual_mix".into())),
                ("streams".into(), AttrValue::I64(4)),
                ("backward".into(), AttrValue::Bool(bwd)),
                ("emit_param_grads".into(), AttrValue::Bool(pg)),
                ("transpose_mix".into(), AttrValue::Bool(tr)),
            ]
        };
        check_admitted(
            COMPOSITE_MHC_STREAM_MIX,
            mhc_attrs(false, false, false),
            vec![
                td(Dtype::Bf16, &[8, 256]),
                td(Dtype::F32, &[8, 16]),
                td(Dtype::F32, &[8, 4]),
                td(Dtype::Bf16, &[8, 64]),
            ],
            vec![td(Dtype::Bf16, &[8, 256])],
        );
        check_admitted(
            COMPOSITE_MHC_STREAM_MIX,
            mhc_attrs(true, false, false),
            vec![
                td(Dtype::Bf16, &[8, 256]),
                td(Dtype::F32, &[8, 16]),
                td(Dtype::F32, &[8, 4]),
            ],
            vec![td(Dtype::Bf16, &[8, 256]), td(Dtype::Bf16, &[8, 64])],
        );
        check_admitted(
            COMPOSITE_MHC_STREAM_MIX,
            mhc_attrs(true, true, true),
            vec![
                td(Dtype::Bf16, &[8, 256]),
                td(Dtype::F32, &[8, 16]),
                td(Dtype::F32, &[8, 4]),
                td(Dtype::Bf16, &[8, 256]),
                td(Dtype::Bf16, &[8, 64]),
            ],
            vec![
                td(Dtype::Bf16, &[8, 256]),
                td(Dtype::Bf16, &[8, 64]),
                td(Dtype::F32, &[8, 16]),
                td(Dtype::F32, &[8, 4]),
            ],
        );
    }
}
