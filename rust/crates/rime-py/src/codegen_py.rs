//! PyO3 `abi3-py312` bindings for `rime-ptx::codegen` (Stage 4):
//! - Unified All-NVIDIA direct PTX emitters across `sm_80`/`sm_86`/`sm_89`, `sm_90a`,
//!   `sm_100a`/`sm_103a`, and `sm_120a` for GEMM, FlashAttention, Recurrence, and shared Reduction
//! - Pure-safe TMA 2D tiled descriptor derivation & validation (never exporting pointer-bound maps)
//! - Pure-safe NVIDIA ISA request legalizer

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyMapping, PySequence, PyString};

use rime_canon::framing::to_hex;
use rime_facts::TargetSm;
use rime_xla::plan::{
    OutputDims as XlaOutputDims, PlanOutcome, plan_composite_output_dims,
    plan_region_standalone_with_output_dims,
};
use rime_xla::schema::{
    AttrDefault as XlaAttrDefault, COMPOSITE_SCHEMAS, COMPOSITE_VERSION, IO_DTYPE_TAGS,
    WIRE_DTYPE_TAGS,
};
use rime_xla::wire::{
    ArchSuffix as XlaArchSuffix, AttrValue as XlaAttrValue, DeviceTarget as XlaDeviceTarget,
    Dtype as XlaDtype, RegionPlanRequest as XlaRegionPlanRequest, TensorDesc as XlaTensorDesc,
};
use rime_xla::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET};
use rime_ptx::codegen::abi::{
    compute_ptx_blake3, decode_formal_abi, encode_formal_abi, validate_stage4_launch_against_abi,
    verify_ptx_header_matches_abi,
};
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionMask, AttentionSurface, Bias, Dropout,
    Carried, Gate, GateAct, KeyCache, KeySpans, Pages, QueryPrologue, Rope, RopePullback, Sinks, AttentionPlanRequest, BackwardMakes, GRADIENTS_MADE,
    AttentionScheduleKind, FlashDecodeSpec, Rounds,
    derive_attention_plan, emit_attention_ptx, emit_flash_decode_direct_ptx,
    DecodeMergeSpec, emit_decode_merge_ptx, emit_flash_decode_split_kv_ptx,
    plan_attention_with_facts,
};
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::cost::{cheapest_attention_request_with_admit, gemm_product_seconds};
use rime_ptx::codegen::gemm::{
    GemmCodegenSpec, GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest, GemmReads, GemmScaleMode, GroupedGemmSpec, LinearCeSpec, SplitKGemvSpec, Stage4GemmSpec,
    derive_gemm_plan_for_layout, derive_gemm_tma_box_mn, emit_gemm_ptx, emit_grouped_gmm_ptx_with_facts,
    emit_grouped_tgmm_ptx_with_facts, emit_linear_ce_fwd_ptx,
    emit_linear_ce_merge_ptx, emit_splitk_gemv_merge_ptx, emit_splitk_gemv_ptx,
    emit_stage4_gemm_ptx_with_facts, plan_grouped_gmm_with_facts, plan_grouped_tgmm_with_facts,
    plan_stage4_gemm_with_facts, validate_gemm_round_pre_act,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::{
    IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts, legalize_nvidia_request,
};
use rime_ptx::codegen::recurrence::gates::StepGates;
use rime_ptx::codegen::recurrence::step::{
    ConvChannelOrder, RecurrenceStagedStepSpec, StagedReadout, emit_recurrence_step_staged_ptx,
    plan_recurrence_step_staged_with_facts,
};
use rime_ptx::codegen::recurrence::chunk_fwd::{
    emit_recurrence_chunk_fwd_h_ptx, emit_recurrence_chunk_fwd_o_ptx, emit_recurrence_chunk_fwd_wu_ptx,
    emit_recurrence_chunk_wu_bwd_ptx,
};
use rime_ptx::codegen::recurrence::walk::{
    ChannelWalk, ChannelWalkSpec, WalkKind, WalkSlots, emit_channel_walk_with_facts, plan_channel_walk_with_facts,
};
use rime_ptx::codegen::recurrence::conv1d::{
    ConvPiece, conv1d_scratch, derive_conv1d_layout, emit_depthwise_conv1d_bwd_sums_ptx_with_facts,
};
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, ChunkSlots, DecayKind, DepthwiseConv1dSpec,
    RecurrenceKernelKind, RecurrencePlanRequest,
    RecurrenceStepSpec, select_recurrence_tile, emit_depthwise_conv1d_bwd_ptx_with_facts,
    emit_depthwise_conv1d_fwd_ptx, emit_recurrence_bwd_ptx, emit_recurrence_chunk_bwd_dq_dh_ptx,
    emit_recurrence_chunk_bwd_wy_key_ptx, emit_recurrence_step_pool_ptx,
    emit_recurrence_step_ptx,
};
use rime_ptx::codegen::reduction::{
    ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
};
use rime_ptx::codegen::hooks::Program;
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeOptions, BlockQuantizeSpec, ChunkedPrefixScanSpec,
    CollapsedHookOut, CollapsedHooks, GateActivation, GateForm, GatedReadSpec, GatherRowKind,
    GatherRowSpec, MhcCollapsedNormSpec, MhcCollapsedOptions, MhcStreamMixOptions,
    MhcStreamMixSpec, MixedSourcesKind, MixedSourcesOptions, MixedSourcesSpec, PrefixScanOp,
    ResidualMode, RouterGroupScore, RouterOptions, RouterScore, RouterSpec, RowCacheTier,
    RowChainOp, RowChainReduce, RowChainSpec, RowMapOut,
    RowMapSpec, RowNormEpilogue, RowNormKind, RowNormOperands, RowNormSpec, SinkhornOptions,
    SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec, TopKMaskSpec, derive_persistent_ctas,
    derive_row_launch_plan, emit_block_quantize_ptx_with_options, emit_chunked_prefix_scan_ptx,
    emit_gated_read_ptx_with_facts, emit_gather_row_ptx,
    emit_mhc_collapsed_norm_ptx_with_options, emit_mhc_stream_mix_ptx_with_options,
    emit_mixed_sources_ptx_with_options, emit_router_ptx_with_options, emit_row_chain_ptx,
    emit_row_map_ptx_with_facts, emit_row_norm_bwd_ptx_with_operands,
    emit_row_norm_fwd_ptx_with_operands, emit_sinkhorn_ptx_with_options, emit_swiglu_ptx,
    emit_top_k_mask_ptx,
};
use rime_ptx::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaDataType, TmaInterleave, TmaL2Promotion,
    TmaOobFill, TmaSwizzle, TmaTiledSpec, derive_tma_2d_plan_with_swizzle,
    derive_tma_3d_plan_with_swizzle, encode_buffer_contracts, encode_param_bindings,
};
use crate::errors::val_err;

/// A request the planner rejects is the caller's `ValueError`; a kernel Rime's own audit rejects is a
/// defect in Rime, raised as `RuntimeError` so no caller falls back over it.
fn emit_err<P: std::fmt::Debug>(kernel: &str, err: EmitError<P>) -> PyErr {
    match err {
        EmitError::Plan(reason) => val_err(format!("{kernel} codegen rejected: {reason:?}")),
        EmitError::Internal(diagnosis) => PyRuntimeError::new_err(format!(
            "{kernel} codegen failed its own audit: {diagnosis}"
        )),
    }
}

fn parse_target_sm(s: &str) -> PyResult<TargetSm> {
    TargetSm::parse_exact(s).map_err(val_err)
}

fn parse_mma_dtype(s: &str) -> PyResult<MmaDType> {
    match s {
        "bf16" | "bfloat16" => Ok(MmaDType::Bf16),
        "f16" | "float16" => Ok(MmaDType::F16),
        "tf32" | "f32" | "float32" => Ok(MmaDType::Tf32),
        "f8e4m3" | "float8_e4m3fn" => Ok(MmaDType::F8E4M3),
        "f8e5m2" | "float8_e5m2" => Ok(MmaDType::F8E5M2),
        "nvfp4" => Ok(MmaDType::NvFp4),
        "mxfp4" => Ok(MmaDType::MxFp4),
        other => Err(val_err(format!("unsupported MMA dtype {other:?}"))),
    }
}

fn parse_b_layout(layout: &str) -> PyResult<bool> {
    match layout {
        "nk" => Ok(false),
        "kn" => Ok(true),
        other => Err(val_err(format!("unsupported b_layout {other:?} (expected 'nk' or 'kn')"))),
    }
}

fn parse_swizzle(s: &str) -> PyResult<SwizzleMode> {
    match s {
        "none" => Ok(SwizzleMode::None),
        "b32" | "32" => Ok(SwizzleMode::B32),
        "b64" | "64" => Ok(SwizzleMode::B64),
        "b128" | "128" => Ok(SwizzleMode::B128),
        other => Err(val_err(format!("unsupported SwizzleMode {other:?}"))),
    }
}

fn kernel_to_py<'py>(py: Python<'py>, k: &GeneratedKernel) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let symbol = k.module.kernels.first().map_or("", |kk| kk.name.as_str());
    let abi_bytes = encode_formal_abi(&k.formal_abi).map_err(val_err)?;
    let param_sig = k.formal_abi.param_signature();
    let ptx_blake3 = to_hex(&k.formal_abi.ptx_blake3);
    d.set_item("symbol", symbol)?;
    d.set_item("family", format!("{:?}", k.plan.family))?;
    d.set_item("ptx_version", k.plan.ptx_version)?;
    d.set_item("cta_group_size", k.plan.cta_group_size)?;
    d.set_item("max_smem_bytes", k.plan.max_smem_bytes)?;
    d.set_item("max_tmem_columns", k.plan.max_tmem_columns)?;
    d.set_item("smem_bytes", k.smem_bytes)?;
    d.set_item("tmem_columns", k.tmem_columns)?;
    d.set_item("threads_per_block", k.threads_per_block)?;
    d.set_item("uses_tma", k.uses_tma)?;
    d.set_item("param_signature", param_sig)?;
    d.set_item("abi_spec", PyBytes::new(py, &abi_bytes))?;
    let source = rime_ffi::bundle::CertifiedSource::from_kernel(k, abi_bytes).map_err(val_err)?;
    d.set_item("certified", crate::CertifiedKernel { source: source.into() })?;
    d.set_item(
        "zeroed_ret_indices",
        PyList::new(py, k.formal_abi.zeroed_ret_indices.iter().copied())?,
    )?;
    d.set_item(
        "required_block",
        (
            k.formal_abi.required_block[0],
            k.formal_abi.required_block[1],
            k.formal_abi.required_block[2],
        ),
    )?;
    d.set_item(
        "required_cluster",
        (
            k.formal_abi.required_cluster[0],
            k.formal_abi.required_cluster[1],
            k.formal_abi.required_cluster[2],
        ),
    )?;
    let defects = k.known_defects.iter().map(|defect| (defect.rule.to_string(), &defect.what));
    d.set_item("known_defects", PyList::new(py, defects.collect::<Vec<_>>())?)?;
    d.set_item("ptx_text", &k.ptx_text)?;
    d.set_item("ptx_blake3", ptx_blake3)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    symbol,
    target_sm,
    dtype="bf16",
    tile_m=128,
    tile_n=128,
    tile_k=64,
    stages=3,
    cluster_ctas=1,
    allow_nonportable_cluster=false,
    uses_cta_group_2=false,
    uses_pdl=false,
    swizzle="b128",
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_gemm_ptx<'py>(
    py: Python<'py>,
    symbol: String,
    target_sm: &str,
    dtype: &str,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u32,
    cluster_ctas: u32,
    allow_nonportable_cluster: bool,
    uses_cta_group_2: bool,
    uses_pdl: bool,
    swizzle: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = GemmCodegenSpec {
        symbol,
        target_sm: parse_target_sm(target_sm)?,
        dtype: parse_mma_dtype(dtype)?,
        tile_m,
        tile_n,
        tile_k,
        stages,
        cluster_ctas,
        allow_nonportable_cluster,
        uses_cta_group_2,
        uses_pdl,
        swizzle: parse_swizzle(swizzle)?,
    };
    let generated = emit_gemm_ptx(&spec).map_err(|err| emit_err("gemm", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    symbol,
    target_sm,
    direction="forward",
    dtype="bf16",
    block_q=128,
    block_kv=64,
    head_dim=128,
    stages=2,
    cluster_ctas=1,
    allow_nonportable_cluster=false,
    uses_cta_group_2=false,
    uses_pdl=false,
    mask="causal",
    window_size=0,
    softcap=false,
    gqa_ratio=1,
    swizzle="b128",
    value_dim=None,
    layout="bhsd",
    heads=1,
    spans=None,
    span_ids=false,
    span_bits=false,
    sinks=None,
    initial=None,
    values_in_key=false,
    accurate=false,
    dq_only=false,
    bias=None,
    bias_rows=true,
    bias_heads=true,
    band_width=0,
    band_queries=true,
    band_origin_rows=true,
    bias_grads=false,
    fill=false,
    dropout=None,
    drop_queries=false,
    drop_keys=false,
    query_scales=false,
    key_scales=false,
    rounds=None,
    page_size=0,
    head_major_pages=false,
    sources=false,
    cache=false,
    partials=false,
    kv_splits=1,
    packed_heads=1,
    gate=None,
    gate_per_head=false,
    gate_dtype=None,
    output_scale=1.0,
    keeps_ungated=false,
    query_norm_eps=None,
    rope=None,
    rotary_dim=0,
    rope_span="leading",
    rope_rows=false,
    prologue_order="norm_rope",
    query_rope=None,
    key_rope=None,
    keeps_prologued=false,
    deterministic=false,
    delta_form=None,
    precision="default",
    output_only=false,
    key_id_heads=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_attention_ptx<'py>(
    py: Python<'py>,
    symbol: String,
    target_sm: &str,
    direction: &str,
    dtype: &str,
    block_q: u32,
    block_kv: u32,
    head_dim: u32,
    stages: u32,
    cluster_ctas: u32,
    allow_nonportable_cluster: bool,
    uses_cta_group_2: bool,
    uses_pdl: bool,
    mask: &str,
    window_size: u32,
    softcap: bool,
    gqa_ratio: u32,
    swizzle: &str,
    value_dim: Option<u32>,
    layout: &str,
    heads: u32,
    spans: Option<u32>,
    span_ids: bool,
    span_bits: bool,
    sinks: Option<&str>,
    initial: Option<&str>,
    values_in_key: bool,
    accurate: bool,
    dq_only: bool,
    bias: Option<&str>,
    bias_rows: bool,
    bias_heads: bool,
    band_width: u32,
    band_queries: bool,
    band_origin_rows: bool,
    bias_grads: bool,
    fill: bool,
    dropout: Option<f64>,
    drop_queries: bool,
    drop_keys: bool,
    query_scales: bool,
    key_scales: bool,
    rounds: Option<f64>,
    page_size: u32,
    head_major_pages: bool,
    sources: bool,
    cache: bool,
    partials: bool,
    kv_splits: u32,
    packed_heads: u32,
    gate: Option<&str>,
    gate_per_head: bool,
    gate_dtype: Option<&str>,
    output_scale: f32,
    keeps_ungated: bool,
    query_norm_eps: Option<f32>,
    rope: Option<&str>,
    rotary_dim: u32,
    rope_span: &str,
    rope_rows: bool,
    prologue_order: &str,
    query_rope: Option<bool>,
    key_rope: Option<bool>,
    keeps_prologued: bool,
    deterministic: bool,
    delta_form: Option<&str>,
    precision: &str,
    output_only: bool,
    key_id_heads: Option<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    if !cache && (page_size > 0 || head_major_pages || sources || partials) {
        return Err(val_err("page_size, head_major_pages, sources and partials describe a cache: set cache"));
    }
    if spans.is_none() && (span_ids || span_bits) {
        return Err(val_err("span_ids and span_bits describe spans: set spans"));
    }
    if dropout.is_some_and(|rate| !(0.0..1.0).contains(&rate)) {
        return Err(val_err(format!("dropout is a rate in [0, 1), got {dropout:?}")));
    }
    if dropout.is_none() && (drop_queries || drop_keys) {
        return Err(val_err("drop_queries and drop_keys describe a dropout: set dropout"));
    }
    // Each axis flag describes a form that has the axis.
    let (axes, band_axes) = ((bias_rows, bias_heads) != (true, true), (band_width, band_queries, band_origin_rows) != (0, true, true));
    match bias {
        None | Some("separable") if axes || band_axes => {
            return Err(val_err(format!("bias {bias:?} takes no bias_rows, bias_heads or band arguments")));
        }
        Some("key" | "dense") if band_axes => return Err(val_err(format!("bias {bias:?} takes no band arguments"))),
        _ => {}
    }
    let surface = AttentionSurface {
        layout: match layout {
            "bhsd" => AttentionLayout::Bhsd,
            "bshd" => AttentionLayout::Bshd,
            other => return Err(val_err(format!("unknown attention layout {other:?}"))),
        },
        heads,
        spans: spans.map(|runs| KeySpans { runs, ids: span_ids, bits: span_bits }),
        key_id_heads,
        sinks: match sinks {
            None => None,
            Some("head") => Some(Sinks::Head),
            Some("query") => Some(Sinks::Query),
            Some(other) => return Err(val_err(format!("unknown attention sinks {other:?}"))),
        },
        carried: match initial {
            None => None,
            Some("carried") => Some(Carried { values: false }),
            Some("carried_values") => Some(Carried { values: true }),
            Some(other) => return Err(val_err(format!("unknown attention initial state {other:?}"))),
        },
        cache: cache.then_some(KeyCache {
            pages: (page_size > 0).then_some(Pages { size: page_size, head_major: head_major_pages }),
            sources,
            partials,
            codes: None,
        }),
        values_in_key,
        accurate,
        dq_only,
        output_only,
        bias: match bias {
            None => None,
            Some("key") => Some(Bias::Key { rows: bias_rows, heads: bias_heads }),
            Some("dense") => Some(Bias::Dense { rows: bias_rows, heads: bias_heads }),
            Some("separable") => Some(Bias::Separable),
            Some("band") => Some(Bias::Band {
                width: band_width,
                rows: bias_rows,
                heads: bias_heads,
                queries: band_queries,
                origin_rows: band_origin_rows,
                bf16: false,
            }),
            Some(other) => return Err(val_err(format!("unknown attention bias {other:?}"))),
        },
        bias_grads,
        fill,
        dropout: dropout.map(|rate| Dropout::of_rate(rate, drop_queries, drop_keys)),
        query_scales,
        key_scales,
        rounds: rounds.map(Rounds::of),
        gate: match gate {
            None => None,
            Some(act) => {
                let g_dt = match gate_dtype.unwrap_or(dtype) {
                    "bf16" => rime_ptx::codegen::reduction::ReductionIoDType::Bf16,
                    "f16" => rime_ptx::codegen::reduction::ReductionIoDType::F16,
                    "f32" | "tf32" => rime_ptx::codegen::reduction::ReductionIoDType::F32,
                    other => return Err(val_err(format!("unknown attention gate_dtype {other:?}"))),
                };
                Some(Gate {
                    act: match act {
                        "sigmoid" => GateAct::Sigmoid,
                        "silu" => GateAct::Silu,
                        "softplus" => GateAct::Softplus,
                        "softplus2" => GateAct::Softplus2,
                        other => return Err(val_err(format!("unknown attention gate {other:?}"))),
                    },
                    per_head: gate_per_head,
                    scale: output_scale.to_bits(),
                    keeps_ungated,
                    dtype: g_dt,
                })
            }
        },
        deterministic,
        // fp32 operands multiply as TF32, or as three products of their TF32 parts at the highest precision.
        highest: match precision {
            "default" => false,
            "highest" => true,
            other => return Err(val_err(format!("unknown attention precision {other:?}"))),
        },
        ..AttentionSurface::default()
    };
    // A forward's query prologue (its norm and rotation of the queries); a backward's pullback of the rotations.
    let rotation = match rope {
        None => None,
        Some(pairing) => Some(Rope {
            rotary_dim: if rotary_dim == 0 { head_dim } else { rotary_dim },
            interleaved: match pairing {
                "interleaved" => true,
                "half" => false,
                other => return Err(val_err(format!("unknown attention rope {other:?}"))),
            },
            trailing: match rope_span {
                "leading" => false,
                "trailing" => true,
                other => return Err(val_err(format!("unknown attention rope_span {other:?}"))),
            },
            rows: rope_rows,
        }),
    };
    let rope_first = match prologue_order {
        "norm_rope" => false,
        "rope_norm" => true,
        other => return Err(val_err(format!("unknown attention prologue_order {other:?}"))),
    };
    // As `rime.attention` reads them (`stage4_families::parse_attention_edges`): a rope turns the queries, and a backward's
    // keys too, unless told otherwise; a forward takes its keys prologued, and a backward its queries.
    let forward = direction == "forward" || direction == "fwd";
    let query_rope = query_rope.unwrap_or(rotation.is_some());
    let key_rope = key_rope.unwrap_or(rotation.is_some() && !forward);
    if rotation.is_none() && (query_rope || key_rope) {
        return Err(val_err("query_rope and key_rope describe rope"));
    }
    if forward && key_rope {
        return Err(val_err("a forward takes its keys prologued: the caller normalizes and rotates them"));
    }
    if !forward && (query_norm_eps.is_some() || keeps_prologued) {
        return Err(val_err("a backward takes the prologued queries; the norm's pullback is the caller's"));
    }
    if forward && keeps_prologued && query_norm_eps.is_none() && !query_rope {
        return Err(val_err("keeps_prologued keeps the queries' prologue: set query_norm_eps or a rope that turns the queries"));
    }
    if gate.is_none() && (gate_per_head || gate_dtype.is_some() || output_scale != 1.0 || keeps_ungated) {
        return Err(val_err("gate_per_head, gate_dtype, output_scale and keeps_ungated describe a gate: set gate"));
    }
    let surface = if forward {
        let query = query_norm_eps.is_some() || query_rope;
        AttentionSurface {
            query_prologue: query.then_some(QueryPrologue {
                norm_eps: query_norm_eps.map(f32::to_bits),
                rope: rotation.filter(|_| query_rope),
                rope_first,
                keeps: keeps_prologued,
            }),
            ..surface
        }
    } else {
        AttentionSurface {
            rope_pullback: rotation.filter(|_| query_rope || key_rope).map(|rope| RopePullback { rope, query: query_rope, key: key_rope }),
            ..surface
        }
    };
    // `delta`: the backward's `D` alone, of the backward these arguments state (`AttentionSurface::delta`); `queries`: its
    // pass of the queries' gradient (`AttentionDirection::BackwardDq`), which a backward of two passes (`two_passes`, a
    // deterministic one or one turning the queries' rotations back) runs before its walk of the queries, `backward`.
    let (dir, delta) = match direction {
        "forward" | "fwd" => (AttentionDirection::Forward, false),
        "backward" | "bwd" => (AttentionDirection::BackwardDkvDq, false),
        "queries" => (AttentionDirection::BackwardDq, false),
        "delta" => (AttentionDirection::BackwardDkvDq, true),
        other => return Err(val_err(format!("unknown AttentionDirection {other:?}"))),
    };
    // A delta call's form, as `rime.attention` reads it: of the walk's products where a dropout's draws need them.
    let delta_products = match (delta, delta_form, surface.dropout.is_some()) {
        (_, None, dropout) => delta && dropout,
        (true, Some("output"), false) => false,
        (true, Some("output"), true) => return Err(val_err("a dropout's D takes its draws, which only the walk's products see: delta_form products")),
        (true, Some("products"), _) => true,
        (true, Some(other), _) => return Err(val_err(format!("unknown attention delta_form {other:?}"))),
        (false, Some(_), _) => return Err(val_err("delta_form describes a delta call")),
    };

    let parsed_mask = parse_attention_mask_str(mask, window_size)?;
    if matches!(parsed_mask, AttentionMask::SlidingWindow { window_size: 0 }) {
        return Err(val_err("sliding_window mask requires window_size >= 1"));
    }
    let spec = AttentionCodegenSpec {
        symbol,
        target_sm: parse_target_sm(target_sm)?,
        direction: dir,
        dtype: parse_mma_dtype(dtype)?,
        block_q,
        block_kv,
        head_dim,
        value_dim: value_dim.unwrap_or(head_dim),
        stages,
        cluster_ctas,
        allow_nonportable_cluster,
        uses_cta_group_2,
        uses_pdl,
        mask: parsed_mask,
        softcap,
        gqa_ratio,
        swizzle: parse_swizzle(swizzle)?,
        surface: AttentionSurface { delta, delta_products, dq_only: surface.dq_only || delta, ..surface },
        kv_splits,
        packed_heads,
    };
    let generated = emit_attention_ptx(&spec).map_err(|err| emit_err("attention", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    kind="rmsnorm",
    io_dtype="bf16",
    epilogue="plain",
    has_weight=true,
    has_bias=false,
    has_residual=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=256,
    row_width_hint=4096,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_reduction_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    kind: &str,
    io_dtype: &str,
    epilogue: &str,
    has_weight: bool,
    has_bias: bool,
    has_residual: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let rk = match kind {
        "rmsnorm" => ReductionKind::RmsNorm,
        "layernorm" => ReductionKind::LayerNorm,
        "softmax" | "row_softmax" => ReductionKind::RowSoftmax,
        "rowsum" | "row_sum" => ReductionKind::RowSum,
        "rowmax" | "row_max" => ReductionKind::RowMax,
        other => return Err(val_err(format!("unknown ReductionKind {other:?}"))),
    };
    let dt = match io_dtype {
        "f32" | "float32" => ReductionIoDType::F32,
        "bf16" | "bfloat16" => ReductionIoDType::Bf16,
        "f16" | "float16" => ReductionIoDType::F16,
        other => return Err(val_err(format!("unknown ReductionIoDType {other:?}"))),
    };
    let epi = match epilogue {
        "plain" => ReductionEpilogue::Plain,
        "silu_gate" => ReductionEpilogue::SiluGate,
        "fp8_e4m3" | "row_quantize_fp8_e4m3" => ReductionEpilogue::RowQuantizeFp8E4M3,
        other => return Err(val_err(format!("unknown ReductionEpilogue {other:?}"))),
    };
    let spec = ReductionSpec {
        target_sm: parse_target_sm(target_sm)?,
        kind: rk,
        io_dtype: dt,
        epilogue: epi,
        has_weight,
        has_bias,
        has_residual,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_reduction_kernel(spec)
        .map_err(|err| emit_err("reduction", err))?;
    kernel_to_py(py, &generated)
}

fn parse_tma_dtype(s: &str) -> PyResult<TmaDataType> {
    match s {
        "u8" | "uint8" | "f8e4m3" | "float8_e4m3fn" | "f8e5m2" | "float8_e5m2" => {
            Ok(TmaDataType::Uint8)
        }
        "u16" | "uint16" => Ok(TmaDataType::Uint16),
        "u32" | "uint32" => Ok(TmaDataType::Uint32),
        "i32" | "int32" => Ok(TmaDataType::Int32),
        "u64" | "uint64" => Ok(TmaDataType::Uint64),
        "i64" | "int64" => Ok(TmaDataType::Int64),
        "f16" | "float16" => Ok(TmaDataType::Float16),
        "f32" | "float32" => Ok(TmaDataType::Float32),
        "f64" | "float64" => Ok(TmaDataType::Float64),
        "bf16" | "bfloat16" => Ok(TmaDataType::BFloat16),
        "tf32" => Ok(TmaDataType::TFloat32),
        "u4x16_align8" | "nvfp4" | "mxfp4" => Ok(TmaDataType::U4x16Align8B),
        "u4x16_align16" => Ok(TmaDataType::U4x16Align16B),
        "u6x16_align16" => Ok(TmaDataType::U6x16Align16B),
        other => Err(val_err(format!("unsupported TMA dtype {other:?}"))),
    }
}

fn tma_plan_to_py<'py>(
    py: Python<'py>,
    plan: &rime_ptx::codegen::tma::Tma2dPlan,
    dtype_tag: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = plan.spec;
    let d = PyDict::new(py);
    d.set_item("rank", spec.rank)?;
    d.set_item("dtype", dtype_tag)?;
    d.set_item("global_dim", spec.global_dim.to_vec())?;
    d.set_item("global_stride_bytes", spec.global_stride_bytes.to_vec())?;
    d.set_item("box_dim", spec.box_dim.to_vec())?;
    d.set_item("element_stride", spec.element_stride.to_vec())?;
    d.set_item("inner_subtiles", plan.inner_subtiles)?;
    d.set_item("swizzle", format!("{:?}", spec.swizzle))?;
    Ok(d)
}

/// The tiled layout of block scales Blackwell's tensor cores read (`rime_ptx::codegen::block_scales`), which kernels
/// that write and read scales share: the tile's sides (`rows`, `blocks`, `lines`, `line_bytes`) and, where `rows` and
/// `blocks` of a scale operand are given, its tiled `shape` (tiles down, tiles across, lines, bytes a line).
#[pyfunction]
#[pyo3(signature = (rows=None, blocks=None))]
fn codegen_block_scale_tiles<'py>(
    py: Python<'py>,
    rows: Option<u64>,
    blocks: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    use rime_ptx::codegen::block_scales::{BLOCKS, LINE_BYTES, LINES, ROWS, shape};
    let out = PyDict::new(py);
    out.set_item("rows", ROWS)?;
    out.set_item("blocks", BLOCKS)?;
    out.set_item("lines", LINES)?;
    out.set_item("line_bytes", LINE_BYTES)?;
    if let (Some(rows), Some(blocks)) = (rows, blocks) {
        out.set_item("shape", shape(rows, blocks).to_vec())?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (rows, cols, row_major, tile_rows, tile_cols, dtype, target_sm, swizzle=None))]
#[allow(clippy::too_many_arguments)]
fn codegen_derive_tma_2d<'py>(
    py: Python<'py>,
    rows: u64,
    cols: u64,
    row_major: bool,
    tile_rows: u32,
    tile_cols: u32,
    dtype: &str,
    target_sm: &str,
    swizzle: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = parse_tma_dtype(dtype)?;
    let swz_override = swizzle.map(parse_tma_swizzle_name).transpose()?;
    let plan = derive_tma_2d_plan_with_swizzle(
        [rows, cols],
        row_major,
        [tile_rows, tile_cols],
        dt,
        parse_target_sm(target_sm)?,
        swz_override,
    )
    .map_err(|err| val_err(format!("TMA 2D spec invalid: {err:?}")))?;
    tma_plan_to_py(py, &plan, dtype)
}

#[pyfunction]
#[pyo3(signature = (batch_heads, seq, dim, tile_seq, tile_dim, dtype, target_sm, swizzle=None))]
#[allow(clippy::too_many_arguments)]
fn codegen_derive_tma_3d<'py>(
    py: Python<'py>,
    batch_heads: u64,
    seq: u64,
    dim: u64,
    tile_seq: u32,
    tile_dim: u32,
    dtype: &str,
    target_sm: &str,
    swizzle: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = parse_tma_dtype(dtype)?;
    let swz_override = swizzle.map(parse_tma_swizzle_name).transpose()?;
    let plan = derive_tma_3d_plan_with_swizzle(
        [batch_heads, seq, dim],
        [tile_seq, tile_dim],
        dt,
        parse_target_sm(target_sm)?,
        swz_override,
    )
    .map_err(|err| val_err(format!("TMA 3D spec invalid: {err:?}")))?;
    tma_plan_to_py(py, &plan, dtype)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    mma_dtype,
    tile_m,
    tile_n,
    tile_k,
    stages,
    smem_bytes,
    tmem_columns,
    threads_per_block,
    cluster_ctas=1,
    allow_nonportable_cluster=false,
    uses_tma=false,
    uses_mma=true,
    uses_cta_group_2=false,
    uses_clc=false,
    uses_pdl=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_legalize_nvidia<'py>(
    py: Python<'py>,
    target_sm: &str,
    mma_dtype: &str,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u32,
    smem_bytes: u32,
    tmem_columns: u32,
    threads_per_block: u32,
    cluster_ctas: u32,
    allow_nonportable_cluster: bool,
    uses_tma: bool,
    uses_mma: bool,
    uses_cta_group_2: bool,
    uses_clc: bool,
    uses_pdl: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let req = IsaRequest {
        target_sm: parse_target_sm(target_sm)?,
        mma_dtype: parse_mma_dtype(mma_dtype)?,
        tile_m,
        tile_n,
        tile_k,
        stages,
        smem_bytes,
        tmem_columns,
        threads_per_block,
        cluster_ctas,
        allow_nonportable_cluster,
        uses_tma,
        uses_mma,
        uses_cta_group_2,
        uses_clc,
        uses_pdl,
    };
    let plan = legalize_nvidia_request(req)
        .map_err(|err| val_err(format!("NVIDIA ISA legalization rejected: {err:?}")))?;
    let d = PyDict::new(py);
    d.set_item("family", format!("{:?}", plan.family))?;
    d.set_item("ptx_version", plan.ptx_version)?;
    d.set_item("cta_group_size", plan.cta_group_size)?;
    d.set_item("max_smem_bytes", plan.max_smem_bytes)?;
    d.set_item("max_tmem_columns", plan.max_tmem_columns)?;
    Ok(d)
}

fn parse_tma_swizzle_name(s: &str) -> PyResult<TmaSwizzle> {
    match s {
        "None" | "none" => Ok(TmaSwizzle::None),
        "B32" | "b32" | "32" => Ok(TmaSwizzle::B32),
        "B64" | "b64" | "64" => Ok(TmaSwizzle::B64),
        "B128" | "b128" | "128" => Ok(TmaSwizzle::B128),
        "B128Atom32B" => Ok(TmaSwizzle::B128Atom32B),
        "B128Atom32BFlip8B" => Ok(TmaSwizzle::B128Atom32BFlip8B),
        "B128Atom64B" => Ok(TmaSwizzle::B128Atom64B),
        other => Err(val_err(format!("unsupported TmaSwizzle {other:?}"))),
    }
}

fn parse_tma_spec_dict(d: &Bound<'_, PyDict>) -> PyResult<TmaTiledSpec> {
    let req_item = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(k)?
            .ok_or_else(|| val_err(format!("TMA spec dict missing field {k:?}")))
    };
    let rank: u32 = req_item("rank")?.extract()?;
    let dt_str: String = req_item("dtype")?.extract()?;
    let data_type = parse_tma_dtype(&dt_str)?;
    let gd_vec: Vec<u64> = req_item("global_dim")?.extract()?;
    let gs_vec: Vec<u64> = req_item("global_stride_bytes")?.extract()?;
    let bd_vec: Vec<u32> = req_item("box_dim")?.extract()?;
    let es_vec: Vec<u32> = match d.get_item("element_stride")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => vec![1u32; 5],
    };
    if gd_vec.len() != 5 || gs_vec.len() != 4 || bd_vec.len() != 5 || es_vec.len() != 5 {
        return Err(val_err(
            "TMA spec requires global_dim[5], global_stride_bytes[4], box_dim[5], element_stride[5]",
        ));
    }
    let swz_str: String = match d.get_item("swizzle")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => "None".to_string(),
    };
    let mut global_dim = [1u64; 5];
    let mut global_stride_bytes = [0u64; 4];
    let mut box_dim = [1u32; 5];
    let mut element_stride = [1u32; 5];
    global_dim.copy_from_slice(&gd_vec);
    global_stride_bytes.copy_from_slice(&gs_vec);
    box_dim.copy_from_slice(&bd_vec);
    element_stride.copy_from_slice(&es_vec);
    Ok(TmaTiledSpec {
        rank,
        data_type,
        global_dim,
        global_stride_bytes,
        box_dim,
        element_stride,
        interleave: TmaInterleave::None,
        swizzle: parse_tma_swizzle_name(&swz_str)?,
        l2_promotion: TmaL2Promotion::B128,
        oob_fill: TmaOobFill::Zero,
    })
}

fn parse_param_bindings_list(bindings: &Bound<'_, PyList>) -> PyResult<Vec<KernelParamBinding>> {
    let mut parsed = Vec::with_capacity(bindings.len());
    for item in bindings.iter() {
        let d = item.downcast::<PyDict>()?;
        let kind: String = d
            .get_item("kind")?
            .ok_or_else(|| val_err("binding dict missing `kind`"))?
            .extract()?;
        let b = match kind.as_str() {
            "device_arg" => {
                let idx: u8 = d
                    .get_item("index")?
                    .ok_or_else(|| val_err("device_arg missing `index`"))?
                    .extract()?;
                KernelParamBinding::DeviceArg(idx)
            }
            "device_ret" => {
                let idx: u8 = d
                    .get_item("index")?
                    .ok_or_else(|| val_err("device_ret missing `index`"))?
                    .extract()?;
                KernelParamBinding::DeviceRet(idx)
            }
            "scratch" => {
                let idx: u8 = d
                    .get_item("index")?
                    .ok_or_else(|| val_err("scratch missing `index`"))?
                    .extract()?;
                KernelParamBinding::Scratch(idx)
            }
            "tma_input" => {
                let idx: u8 = d
                    .get_item("index")?
                    .ok_or_else(|| val_err("tma_input missing `index`"))?
                    .extract()?;
                let spec_any = d
                    .get_item("spec")?
                    .ok_or_else(|| val_err("tma_input missing `spec`"))?;
                let spec = parse_tma_spec_dict(spec_any.downcast::<PyDict>()?)?;
                KernelParamBinding::TmaInput {
                    arg_index: idx,
                    spec,
                }
            }
            "tma_output" => {
                let idx: u8 = d
                    .get_item("index")?
                    .ok_or_else(|| val_err("tma_output missing `index`"))?
                    .extract()?;
                let spec_any = d
                    .get_item("spec")?
                    .ok_or_else(|| val_err("tma_output missing `spec`"))?;
                let spec = parse_tma_spec_dict(spec_any.downcast::<PyDict>()?)?;
                KernelParamBinding::TmaOutput {
                    ret_index: idx,
                    spec,
                }
            }
            "u32" => {
                let v: u32 = d
                    .get_item("value")?
                    .ok_or_else(|| val_err("u32 binding missing `value`"))?
                    .extract()?;
                KernelParamBinding::ScalarU32(v)
            }
            "u64" => {
                let v: u64 = d
                    .get_item("value")?
                    .ok_or_else(|| val_err("u64 binding missing `value`"))?
                    .extract()?;
                KernelParamBinding::ScalarU64(v)
            }
            "f32" => {
                let v: f32 = d
                    .get_item("value")?
                    .ok_or_else(|| val_err("f32 binding missing `value`"))?
                    .extract()?;
                KernelParamBinding::ScalarF32Bits(v.to_bits())
            }
            "f64" => {
                let v: f64 = d
                    .get_item("value")?
                    .ok_or_else(|| val_err("f64 binding missing `value`"))?
                    .extract()?;
                KernelParamBinding::ScalarF64Bits(v.to_bits())
            }
            other => return Err(val_err(format!("unknown param binding kind {other:?}"))),
        };
        parsed.push(b);
    }
    Ok(parsed)
}

/// Encodes an ordered list of Stage 4 kernel parameter bindings into canonical hex-encoded
/// wire bytes suitable for the `rime_param_bindings` XLA FFI attribute.
#[pyfunction]
fn codegen_encode_param_bindings(bindings: &Bound<'_, PyList>) -> PyResult<String> {
    let parsed = parse_param_bindings_list(bindings)?;
    let raw = encode_param_bindings(&parsed)
        .map_err(|e| val_err(format!("encode_param_bindings failed: {e:?}")))?;
    Ok(bytes_to_hex(&raw))
}

fn bytes_to_hex(raw: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(raw.len() * 2);
    for &byte in raw {
        hex.push(HEX[(byte >> 4) as usize] as char);
        hex.push(HEX[(byte & 0xf) as usize] as char);
    }
    hex
}

fn parse_buffer_dtype(s: &str) -> PyResult<BufferDType> {
    match s {
        "bf16" | "bfloat16" => Ok(BufferDType::Bf16),
        "f16" | "float16" => Ok(BufferDType::F16),
        "f32" | "float32" | "tf32" => Ok(BufferDType::F32),
        "f64" | "float64" => Ok(BufferDType::F64),
        "f8e4m3" | "f8e4m3fn" | "float8_e4m3fn" => Ok(BufferDType::F8E4M3Fn),
        "f8e5m2" | "float8_e5m2" => Ok(BufferDType::F8E5M2),
        "f8e8m0" | "f8e8m0fnu" | "float8_e8m0fnu" => Ok(BufferDType::F8E8M0Fnu),
        "f4e2m1" | "f4e2m1fn" | "float4_e2m1fn" | "nvfp4" | "mxfp4" => Ok(BufferDType::F4E2M1Fn),
        "s8" | "i8" | "int8" => Ok(BufferDType::S8),
        "u8" | "uint8" => Ok(BufferDType::U8),
        "u16" | "uint16" => Ok(BufferDType::U16),
        "s32" | "i32" | "int32" => Ok(BufferDType::S32),
        "u32" | "uint32" => Ok(BufferDType::U32),
        "s64" | "i64" | "int64" => Ok(BufferDType::S64),
        "u64" | "uint64" => Ok(BufferDType::U64),
        other => Err(val_err(format!("unsupported BufferDType {other:?}"))),
    }
}

fn parse_buffer_contracts(list: &Bound<'_, PyList>) -> PyResult<Vec<BufferContract>> {
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let d = item.downcast::<PyDict>()?;
        let dt_str: String = d
            .get_item("dtype")?
            .ok_or_else(|| val_err("buffer contract missing `dtype`"))?
            .extract()?;
        let dims_vec: Vec<u64> = d
            .get_item("dims")?
            .ok_or_else(|| val_err("buffer contract missing `dims`"))?
            .extract()?;
        if dims_vec.len() > 5 {
            return Err(val_err(format!(
                "buffer contract rank {} exceeds max 5",
                dims_vec.len()
            )));
        }
        let mut dims = [0u64; 5];
        for (i, &dim) in dims_vec.iter().enumerate() {
            dims[i] = dim;
        }
        out.push(BufferContract {
            dtype: parse_buffer_dtype(&dt_str)?,
            rank: dims_vec.len() as u8,
            dims,
        });
    }
    Ok(out)
}

/// Encodes ordered operand and result buffer contracts into canonical hex wire bytes
/// for the `rime_buffer_contracts` XLA FFI attribute.
#[pyfunction]
fn codegen_encode_buffer_contracts(
    args: &Bound<'_, PyList>,
    rets: &Bound<'_, PyList>,
) -> PyResult<String> {
    let arg_contracts = parse_buffer_contracts(args)?;
    let ret_contracts = parse_buffer_contracts(rets)?;
    let raw = encode_buffer_contracts(&arg_contracts, &ret_contracts)
        .map_err(|e| val_err(format!("encode_buffer_contracts failed: {e:?}")))?;
    Ok(bytes_to_hex(&raw))
}

/// Validates actual `ptx_text` content against `symbol` and canonical `abi_spec`, deriving the
/// authoritative domain-separated `ptx_blake3`, canonical `param_signature`, and launch geometry.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn codegen_validate_generated_ptx(
    ptx_text: &str,
    symbol: &str,
    abi_spec: &[u8],
) -> PyResult<(String, Vec<String>, (u32, u32, u32), (u32, u32, u32), u32)> {
    let abi = decode_formal_abi(abi_spec).map_err(val_err)?;
    verify_ptx_header_matches_abi(ptx_text, symbol, &abi).map_err(val_err)?;
    let ptx_blake3 = to_hex(&compute_ptx_blake3(ptx_text));
    Ok((
        ptx_blake3,
        abi.param_signature(),
        (
            abi.required_block[0],
            abi.required_block[1],
            abi.required_block[2],
        ),
        (
            abi.required_cluster[0],
            abi.required_cluster[1],
            abi.required_cluster[2],
        ),
        abi.smem_bytes,
    ))
}

/// Validates a complete Stage 4 launch against its authenticated `FormalKernelAbi` through the
/// exact same Rust validator used by `rime-ffi` `INSTANTIATE`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (abi_spec, bindings, target_sm, args, rets, grid, block, cluster, smem_bytes, aliases=None))]
fn codegen_validate_stage4_launch(
    abi_spec: &[u8],
    bindings: &Bound<'_, PyList>,
    target_sm: &str,
    args: &Bound<'_, PyList>,
    rets: &Bound<'_, PyList>,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    cluster: (u32, u32, u32),
    smem_bytes: u32,
    aliases: Option<Vec<(u8, u8)>>,
) -> PyResult<()> {
    let abi = decode_formal_abi(abi_spec).map_err(val_err)?;
    let parsed_bindings = parse_param_bindings_list(bindings)?;
    let arg_contracts = parse_buffer_contracts(args)?;
    let ret_contracts = parse_buffer_contracts(rets)?;
    let sm = parse_target_sm(target_sm)?;
    validate_stage4_launch_against_abi(
        &abi,
        &parsed_bindings,
        sm,
        &arg_contracts,
        &ret_contracts,
        [grid.0, grid.1, grid.2],
        [block.0, block.1, block.2],
        [cluster.0, cluster.1, cluster.2],
        smem_bytes,
        aliases.as_deref(),
    )
    .map_err(val_err)
}

fn parse_io_dtype(s: &str) -> PyResult<ReductionIoDType> {
    match s {
        "f32" | "float32" => Ok(ReductionIoDType::F32),
        "bf16" | "bfloat16" => Ok(ReductionIoDType::Bf16),
        "f16" | "float16" => Ok(ReductionIoDType::F16),
        other => Err(val_err(format!("unknown ReductionIoDType {other:?}"))),
    }
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    width_hint=2560,
    staged_rows_count=1,
    gated=false,
    threads_per_block=0,
    rows=0,
    weight_period=1,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_row_launch<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    width_hint: u32,
    staged_rows_count: u32,
    gated: bool,
    threads_per_block: u32,
    rows: u32,
    weight_period: u32,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let dt = parse_io_dtype(io_dtype)?;
    let declined = |reason: String| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("admitted", false)?;
        d.set_item("reason", reason)?;
        d.set_item("threads_per_block", 0u32)?;
        d.set_item("warps_per_block", 0u32)?;
        d.set_item("vec_elems", 0u32)?;
        d.set_item("reduce_scratch_bytes", 0u32)?;
        d.set_item("stage_smem_bytes", 0u32)?;
        d.set_item("total_smem_bytes", 0u32)?;
        d.set_item("min_cta_per_sm", 0u32)?;
        d.set_item("cache_tier", py.None())?;
        d.set_item("persistent_ctas", py.None())?;
        Ok(d)
    };
    let facts = match rime_xla::device_facts(sm, smem_per_block_optin, sm_count) {
        Ok(facts) => facts,
        Err(reason) => return declined(reason),
    };
    let plan = match derive_row_launch_plan(
        dt,
        width_hint,
        staged_rows_count,
        gated,
        threads_per_block,
        facts,
    ) {
        Ok(plan) => plan,
        Err(e) => return declined(format!("row plan rejected: {e:?}")),
    };
    let persistent_ctas = if rows > 0 {
        match derive_persistent_ctas(rows, plan.warps_per_block, weight_period, facts) {
            Ok(ctas) => Some(ctas),
            Err(e) => return declined(format!("persistent CTA sizing rejected: {e:?}")),
        }
    } else {
        None
    };
    let d = PyDict::new(py);
    d.set_item("admitted", true)?;
    d.set_item("reason", py.None())?;
    d.set_item("threads_per_block", plan.threads_per_block)?;
    d.set_item("warps_per_block", plan.warps_per_block)?;
    d.set_item("vec_elems", plan.vec_elems)?;
    d.set_item("reduce_scratch_bytes", plan.reduce_scratch_bytes)?;
    d.set_item("stage_smem_bytes", plan.stage_smem_bytes)?;
    d.set_item("total_smem_bytes", plan.total_smem_bytes)?;
    d.set_item("min_cta_per_sm", plan.min_cta_per_sm)?;
    d.set_item(
        "cache_tier",
        match plan.cache_tier {
            RowCacheTier::SmemStaged { .. } => "smem_staged",
            RowCacheTier::Streaming => "streaming",
        },
    )?;
    d.set_item("persistent_ctas", persistent_ctas)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    kind="rmsnorm",
    io_dtype="bf16",
    backward=false,
    residual="none",
    gate_form="none",
    gate_activation="silu",
    epilogue="plain",
    has_weight=true,
    has_bias=false,
    weight_offset=false,
    after_cast=false,
    inverse_rounded=false,
    weight_first=false,
    weight_period=1,
    inject_group_size=1,
    has_stream_cotangent=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=2560,
    out_dtype=None,
    weight_dtype=None,
    gate_dtype=None,
    branch_dtype=None,
    has_total=false,
    stat_is_inv=false,
    epilogue_hook=None,
    hook=None,
    emit_msq=false,
    omit_dx=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_row_norm_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    kind: &str,
    io_dtype: &str,
    backward: bool,
    residual: &str,
    gate_form: &str,
    gate_activation: &str,
    epilogue: &str,
    has_weight: bool,
    has_bias: bool,
    weight_offset: bool,
    after_cast: bool,
    inverse_rounded: bool,
    weight_first: bool,
    weight_period: u32,
    inject_group_size: u32,
    has_stream_cotangent: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    out_dtype: Option<&str>,
    weight_dtype: Option<&str>,
    gate_dtype: Option<&str>,
    branch_dtype: Option<&str>,
    has_total: bool,
    stat_is_inv: bool,
    epilogue_hook: Option<&str>,
    hook: Option<&str>,
    emit_msq: bool,
    omit_dx: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let rk = match kind {
        "rmsnorm" => RowNormKind::RmsNorm,
        "layernorm" => RowNormKind::LayerNorm,
        other => return Err(val_err(format!("unknown RowNormKind {other:?}"))),
    };
    let res = match residual {
        "none" => ResidualMode::None,
        "add" | "stream" => ResidualMode::Add,
        "injected" | "inject" => ResidualMode::Injected,
        other => return Err(val_err(format!("unknown ResidualMode {other:?}"))),
    };
    let gf = match gate_form {
        "none" => GateForm::None,
        "gate_after" | "gate after" => GateForm::GateAfter,
        "gate_after_rounded" | "gate after, rounded" => GateForm::GateAfterRounded,
        "gate_first" | "gate first" => GateForm::GateFirst,
        "gate_first_rounded" | "gate first, rounded" => GateForm::GateFirstRounded,
        other => return Err(val_err(format!("unknown GateForm {other:?}"))),
    };
    let ga = GateActivation::from_str_name(gate_activation).map_err(val_err)?;
    let epi = match epilogue {
        "plain" => RowNormEpilogue::Plain,
        "fp8_e4m3" | "row_quantize_fp8_e4m3" => RowNormEpilogue::RowQuantizeFp8E4M3,
        "stats_only" => RowNormEpilogue::StatsOnly,
        other => return Err(val_err(format!("unknown RowNormEpilogue {other:?}"))),
    };
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let spec = RowNormSpec {
        target_sm: sm,
        kind: rk,
        io_dtype: parse_io_dtype(io_dtype)?,
        residual: res,
        gate_form: gf,
        gate_activation: ga,
        epilogue: epi,
        has_weight,
        has_bias,
        weight_offset,
        after_cast,
        inverse_rounded,
        weight_first,
        weight_period,
        inject_group_size,
        has_stream_cotangent,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let ep_prog = match epilogue_hook {
        Some(text) => Some(Program::parse(text).map_err(|e| val_err(format!("invalid epilogue_hook: {e}")))?),
        None => None,
    };
    let cot_prog = match hook {
        Some(text) => Some(Program::parse(text).map_err(|e| val_err(format!("invalid hook: {e}")))?),
        None => None,
    };
    if !backward && ep_prog.is_some() && cot_prog.is_some() {
        return Err(val_err(
            "forward row norm accepts at most one of epilogue_hook or hook",
        ));
    }
    let ops = RowNormOperands {
        out_dtype: out_dtype.map(parse_io_dtype).transpose()?,
        weight_dtype: weight_dtype.map(parse_io_dtype).transpose()?,
        gate_dtype: gate_dtype.map(parse_io_dtype).transpose()?,
        branch_dtype: branch_dtype.map(parse_io_dtype).transpose()?,
        has_total,
        emit_msq,
        stat_is_inv,
        epilogue_hook: if backward { ep_prog.as_ref() } else { ep_prog.as_ref().or(cot_prog.as_ref()) },
        cotangent_hook: if backward { cot_prog.as_ref() } else { None },
        omit_dx,
    };
    let generated = if backward {
        emit_row_norm_bwd_ptx_with_operands(spec, ops, facts)
    } else {
        emit_row_norm_fwd_ptx_with_operands(spec, ops, facts)
    }
    .map_err(|err| emit_err("row norm", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    packed=false,
    backward=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=4096,
    up_dtype=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_swiglu_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    packed: bool,
    backward: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    up_dtype: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let gate_dtype = parse_io_dtype(io_dtype)?;
    let up_dtype = match up_dtype {
        Some(dt) => parse_io_dtype(dt)?,
        None => gate_dtype,
    };
    let spec = SwigluSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: gate_dtype,
        up_dtype,
        layout: if packed {
            SwigluLayout::Packed
        } else {
            SwigluLayout::Apart
        },
        backward,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_swiglu_ptx(spec)
        .map_err(|err| emit_err("swiglu", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    streams=4,
    has_weight=true,
    weight_offset=false,
    after_cast=false,
    backward=false,
    has_read_cotangent=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=2560,
    out_dtype=None,
    weight_dtype=None,
    weight_first=false,
    inverse_rounded=false,
    formed=None,
    epilogue_hook=None,
    hook=None,
    hook_outs=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_mhc_collapsed_norm_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    streams: u32,
    has_weight: bool,
    weight_offset: bool,
    after_cast: bool,
    backward: bool,
    has_read_cotangent: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    out_dtype: Option<&str>,
    weight_dtype: Option<&str>,
    weight_first: bool,
    inverse_rounded: bool,
    formed: Option<&str>,
    epilogue_hook: Option<&str>,
    hook: Option<&str>,
    hook_outs: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let io_dt = parse_io_dtype(io_dtype)?;
    let formed_prog = formed
        .map(|s| Program::parse(s).map_err(|e| val_err(format!("invalid formed program: {e}"))))
        .transpose()?;
    let ep_prog = epilogue_hook
        .map(|s| Program::parse(s).map_err(|e| val_err(format!("invalid epilogue_hook: {e}"))))
        .transpose()?;
    let cotangent = match (hook, hook_outs) {
        (None, None) => None,
        (None, Some(_)) => return Err(val_err("mhc_collapsed_norm hook_outs requires hook")),
        (Some(_), None) => return Err(val_err("mhc_collapsed_norm hook requires hook_outs")),
        (Some(_), Some(_)) if !backward => {
            return Err(val_err("mhc_collapsed_norm cotangent hook is valid on backward only"));
        }
        (Some(text), Some(outs_str)) => {
            let prog = Program::parse(text)
                .map_err(|e| val_err(format!("invalid mhc_collapsed_norm hook: {e}")))?;
            let outs = CollapsedHookOut::parse_list(outs_str, &prog, streams).map_err(val_err)?;
            Some((prog, outs))
        }
    };
    let spec = MhcCollapsedNormSpec {
        target_sm: sm,
        io_dtype: io_dt,
        streams,
        has_weight,
        weight_offset,
        after_cast,
        backward,
        has_read_cotangent,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let opts = MhcCollapsedOptions {
        out_dtype: out_dtype.map(parse_io_dtype).transpose()?.filter(|&d| d != io_dt),
        weight_dtype: weight_dtype.map(parse_io_dtype).transpose()?.filter(|&d| d != io_dt),
        weight_first,
        inverse_rounded,
    };
    let hooks = CollapsedHooks {
        formed: formed_prog.as_ref(),
        epilogue: ep_prog.as_ref(),
        cotangent: cotangent.as_ref().map(|(p, o)| (p, o.as_slice())),
    };
    let generated = emit_mhc_collapsed_norm_ptx_with_options(spec, opts, hooks, facts)
        .map_err(|err| emit_err("mhc collapsed norm", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    kind="memory_blend",
    streams=4,
    backward=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=2560,
    branch_dtype=None,
    emit_squares=false,
    transpose_mix=false,
    emit_param_grads=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_mhc_stream_mix_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    kind: &str,
    streams: u32,
    backward: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    branch_dtype: Option<&str>,
    emit_squares: bool,
    transpose_mix: bool,
    emit_param_grads: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mk = match kind {
        "memory_blend" => StreamMixKind::MemoryBlend,
        "mhc_residual_mix" | "mhc" => StreamMixKind::MhcResidualMix,
        other => return Err(val_err(format!("unknown StreamMixKind {other:?}"))),
    };
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let io_dt = parse_io_dtype(io_dtype)?;
    let branch_dt = match branch_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => io_dt,
    };
    let spec = MhcStreamMixSpec {
        target_sm: sm,
        io_dtype: io_dt,
        branch_dtype: branch_dt,
        kind: mk,
        streams,
        backward,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_mhc_stream_mix_ptx_with_options(
        spec,
        MhcStreamMixOptions {
            emit_squares,
            transpose_mix,
            emit_param_grads,
        },
        facts,
    )
    .map_err(|err| emit_err("mhc stream mix", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    dim=4,
    iters=20,
    backward=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    transpose_output=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_sinkhorn_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    dim: u32,
    iters: u32,
    backward: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    transpose_output: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let spec = SinkhornSpec {
        target_sm: sm,
        io_dtype: parse_io_dtype(io_dtype)?,
        dim,
        iters,
        backward,
        accurate,
        uses_pdl,
        threads_per_block,
    };
    let generated =
        emit_sinkhorn_ptx_with_options(spec, SinkhornOptions { transpose_output }, facts)
            .map_err(|err| emit_err("sinkhorn", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    kind="anchored",
    sources=4,
    scaled=true,
    has_known=false,
    has_valid=false,
    shifted=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=2560,
    backward=false,
    last_partial=false,
    emit_stream=false,
    table_rows=0,
    want_dweights=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_mixed_sources_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    kind: &str,
    sources: u32,
    scaled: bool,
    has_known: bool,
    has_valid: bool,
    shifted: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    backward: bool,
    last_partial: bool,
    emit_stream: bool,
    table_rows: u32,
    want_dweights: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mk = match kind {
        "anchored" => MixedSourcesKind::Anchored,
        "mixture" => MixedSourcesKind::Mixture,
        other => return Err(val_err(format!("unknown MixedSourcesKind {other:?}"))),
    };
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let spec = MixedSourcesSpec {
        target_sm: sm,
        io_dtype: parse_io_dtype(io_dtype)?,
        kind: mk,
        sources,
        scaled,
        has_known,
        has_valid,
        shifted,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let opts = MixedSourcesOptions {
        backward,
        last_partial,
        emit_stream,
        table_rows,
        want_dweights,
    };
    let generated = emit_mixed_sources_ptx_with_options(spec, opts, facts)
        .map_err(|err| emit_err("mixed sources", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    ways=4,
    backward=false,
    run_cols=0,
    has_other=false,
    up_dtype=None,
    out_dtype=None,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=2048,
    hook=None,
    hook_outs=None,
    streams_prologue=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_gated_read_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    ways: u32,
    backward: bool,
    run_cols: u32,
    has_other: bool,
    up_dtype: Option<&str>,
    out_dtype: Option<&str>,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    hook: Option<&str>,
    hook_outs: Option<&str>,
    streams_prologue: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let io_dt = parse_io_dtype(io_dtype)?;
    let streams_prog = match streams_prologue {
        None => None,
        Some(_) if backward => {
            return Err(val_err("gated_read streams_prologue is valid on forward only"));
        }
        Some(text) => Some(
            Program::parse(text)
                .map_err(|e| val_err(format!("invalid gated_read streams_prologue: {e}")))?,
        ),
    };
    let cotangent = match (hook, hook_outs) {
        (None, None) => None,
        (None, Some(_)) => return Err(val_err("gated_read hook_outs requires hook")),
        (Some(_), None) => return Err(val_err("gated_read hook requires hook_outs")),
        (Some(_), Some(_)) if !backward => {
            return Err(val_err("gated_read cotangent hook is valid on backward only"));
        }
        (Some(text), Some(outs_str)) => {
            let prog = Program::parse(text)
                .map_err(|e| val_err(format!("invalid gated_read hook: {e}")))?;
            let outs = CollapsedHookOut::parse_list(outs_str, &prog, ways).map_err(val_err)?;
            Some((prog, outs))
        }
    };
    let spec = GatedReadSpec {
        target_sm: sm,
        io_dtype: io_dt,
        up_dtype: up_dtype.map(parse_io_dtype).transpose()?.unwrap_or(io_dt),
        out_dtype: out_dtype.map(parse_io_dtype).transpose()?.unwrap_or(io_dt),
        ways,
        run_cols,
        backward,
        has_other,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_gated_read_ptx_with_facts(
        spec,
        rime_ptx::codegen::rows::GatedReadHooks {
            streams_prologue: streams_prog.as_ref(),
            cotangent: cotangent.as_ref().map(|(p, o)| (p, o.as_slice())),
        },
        facts,
    )
    .map_err(|err| emit_err("gated read", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    format="mxfp8",
    transpose=false,
    tiled_scales=false,
    dual_orientation=false,
    tiled_scales_col=false,
    batched=false,
    has_live=false,
    rounded_to=None,
    dynamic_tensor_scale=false,
    fused_gated_swiglu=false,
    keep_activation=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=128,
    prologue=None,
    input_parts=1,
    decoded_dtype=None,
    kept_dtype=None,
    scale_group_blocks=1,
    slices=None,
    slice_planes=false,
    per_row_46_mae=false,
    row_width_hint=0,
    ceil_pow2_scale=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_block_quantize_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    format: &str,
    transpose: bool,
    tiled_scales: bool,
    dual_orientation: bool,
    tiled_scales_col: bool,
    batched: bool,
    has_live: bool,
    rounded_to: Option<&str>,
    dynamic_tensor_scale: bool,
    fused_gated_swiglu: bool,
    keep_activation: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    prologue: Option<&str>,
    input_parts: u32,
    decoded_dtype: Option<&str>,
    kept_dtype: Option<&str>,
    scale_group_blocks: u32,
    slices: Option<Vec<u8>>,
    slice_planes: bool,
    per_row_46_mae: bool,
    row_width_hint: u32,
    ceil_pow2_scale: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let fmt = match format {
        "mxfp8" => BlockQuantFormat::MxFp8,
        "nvfp4" => BlockQuantFormat::NvFp4,
        other => return Err(val_err(format!("unknown BlockQuantFormat {other:?}"))),
    };
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let rt = rounded_to.map(parse_io_dtype).transpose()?;
    let dec_dt = decoded_dtype.map(parse_io_dtype).transpose()?;
    let kept_dt = kept_dtype.map(parse_io_dtype).transpose()?;
    let pro_prog = prologue
        .map(|s| Program::parse(s).map_err(|e| val_err(format!("invalid block_quantize prologue: {e}"))))
        .transpose()?;
    let spec = BlockQuantizeSpec {
        target_sm: sm,
        io_dtype: parse_io_dtype(io_dtype)?,
        format: fmt,
        transpose,
        tiled_scales,
        dual_orientation,
        tiled_scales_col,
        batched,
        has_live,
        rounded_to: rt,
        dynamic_tensor_scale,
        fused_gated_swiglu,
        keep_activation,
        accurate,
        uses_pdl,
        threads_per_block,
    };
    let slice_vec = slices.unwrap_or_default();
    let opts = BlockQuantizeOptions {
        prologue: pro_prog.as_ref(),
        input_parts,
        decoded_dtype: dec_dt,
        kept_dtype: kept_dt,
        scale_group_blocks,
        slices: &slice_vec,
        slice_planes,
        per_row_46_mae,
        row_width_hint,
        ceil_pow2_scale,
    };
    let generated = emit_block_quantize_ptx_with_options(spec, opts, facts)
        .map_err(|err| emit_err("block quantize", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    program,
    outputs=None,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=2560,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_row_map_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    program: &str,
    outputs: Option<&str>,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let prog = Program::parse(program).map_err(|e| val_err(format!("invalid row_map program: {e}")))?;
    let outs = RowMapOut::parse_list(outputs, &prog).map_err(val_err)?;
    let spec = RowMapSpec {
        target_sm: sm,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_row_map_ptx_with_facts(spec, &prog, &outs, facts)
        .map_err(|err| emit_err("row map", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    top_k=8,
    renormalize=true,
    emit_counts=false,
    accurate=false,
    uses_pdl=false,
    threads_per_block=128,
    score_function="softmax",
    has_bias=false,
    bias_in_weights=false,
    expert_groups=1,
    groups_per_token=1,
    group_score="top2",
    excluded_group_score=None,
    weight_sum_epsilon=0.0,
    weight_sum_min=0.0,
    tokens=1,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_router_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    top_k: u32,
    renormalize: bool,
    emit_counts: bool,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    score_function: &str,
    has_bias: bool,
    bias_in_weights: bool,
    expert_groups: u32,
    groups_per_token: u32,
    group_score: &str,
    excluded_group_score: Option<f64>,
    weight_sum_epsilon: f64,
    weight_sum_min: f64,
    tokens: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = NvidiaTargetFacts::for_sm(sm).map_err(|e| val_err(format!("{e:?}")))?;
    let score_fn = match score_function {
        "softmax" => RouterScore::Softmax,
        "sigmoid" => RouterScore::Sigmoid,
        "sqrtsoftplus" => RouterScore::SqrtSoftplus,
        other => return Err(val_err(format!("unsupported router score_function {other:?}"))),
    };
    let gscore = match group_score {
        "top2" => RouterGroupScore::Top2,
        "max" => RouterGroupScore::Max,
        other => return Err(val_err(format!("unsupported router group_score {other:?}"))),
    };
    let spec = RouterSpec {
        target_sm: sm,
        top_k,
        renormalize,
        emit_counts,
        accurate,
        uses_pdl,
        threads_per_block,
    };
    let opts = RouterOptions {
        score_function: score_fn,
        has_bias,
        bias_in_weights,
        expert_groups,
        groups_per_token,
        group_score: gscore,
        excluded_group_score_bits: excluded_group_score.map(|v| (v as f32).to_bits()),
        weight_sum_epsilon_bits: (weight_sum_epsilon as f32).to_bits(),
        weight_sum_min_bits: (weight_sum_min as f32).to_bits(),
        atomic_counts: emit_counts && tokens > 1,
    };
    let generated = emit_router_ptx_with_options(spec, opts, facts)
        .map_err(|err| emit_err("router", err))?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    io_dtype="bf16",
    kind="gather_sum",
    routes=8,
    has_weights=true,
    has_initial=false,
    uses_pdl=false,
    threads_per_block=128,
    row_width_hint=2560,
    out_dtype=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_gather_row_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    kind: &str,
    routes: u32,
    has_weights: bool,
    has_initial: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    out_dtype: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let gk = match kind {
        "gather_sum" => GatherRowKind::GatherSum,
        "gather_dot" => GatherRowKind::GatherDot,
        other => return Err(val_err(format!("unknown GatherRowKind {other:?}"))),
    };
    let io_dt = parse_io_dtype(io_dtype)?;
    let out_dt = match out_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => match gk {
            GatherRowKind::GatherDot => ReductionIoDType::F32,
            GatherRowKind::GatherSum => io_dt,
        },
    };
    let spec = GatherRowSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io_dt,
        out_dtype: out_dt,
        kind: gk,
        routes,
        has_weights,
        has_initial,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_gather_row_ptx(spec)
        .map_err(|err| emit_err("gather row", err))?;
    kernel_to_py(py, &generated)
}

fn parse_gemm_kind(s: &str) -> PyResult<GemmKernelKind> {
    GemmKernelKind::from_str_name(s).map_err(val_err)
}

fn parse_gemm_output_dtype(s: &str) -> PyResult<GemmOutputDType> {
    GemmOutputDType::from_str_name(s).map_err(val_err)
}

fn parse_gemm_epilogue(s: &str) -> PyResult<GemmEpilogue> {
    GemmEpilogue::from_str_name(s).map_err(val_err)
}

fn parse_gemm_scale_mode(s: &str) -> PyResult<GemmScaleMode> {
    GemmScaleMode::from_str_name(s).map_err(val_err)
}

fn parse_gemm_gather_mode(s: &str) -> PyResult<GemmGatherMode> {
    GemmGatherMode::from_str_name(s).map_err(val_err)
}

#[allow(clippy::too_many_arguments)]
fn build_gemm_plan_request(
    kind: &str,
    dtype: &str,
    output_dtype: &str,
    epilogue: &str,
    scale_mode: &str,
    gather_mode: &str,
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
    accumulate: bool,
    tiled_scales: bool,
    persistent: bool,
    uses_pdl: bool,
    uses_clc: bool,
    accurate: bool,
    requested_tile_m: u32,
    requested_tile_n: u32,
    requested_tile_k: u32,
    requested_stages: u32,
    requested_splits: u32,
) -> PyResult<GemmPlanRequest> {
    Ok(GemmPlanRequest {
        kind: parse_gemm_kind(kind)?,
        dtype: parse_mma_dtype(dtype)?,
        output_dtype: parse_gemm_output_dtype(output_dtype)?,
        epilogue: parse_gemm_epilogue(epilogue)?,
        scale_mode: parse_gemm_scale_mode(scale_mode)?,
        gather_mode: parse_gemm_gather_mode(gather_mode)?,
        m,
        n,
        k,
        groups,
        accumulate,
        tiled_scales,
        persistent,
        uses_pdl,
        uses_clc,
        accurate,
        requested_tile_m,
        requested_tile_n,
        requested_tile_k,
        requested_stages,
        requested_splits,
    })
}

/// The splits of K to ask of a kernel whose parts add themselves to one output. The caller, who has to zero that output,
/// has to allow them.
fn splits_if_allowed(allow_split_k: bool, requested_splits: u32) -> PyResult<u32> {
    match requested_splits {
        splits if allow_split_k => Ok(splits),
        0 | 1 => Ok(1),
        splits => Err(val_err(format!("requested_splits={splits} needs allow_split_k=True"))),
    }
}

/// Hardware-derived Stage 4 GEMM & MoE grouped GEMM tile/schedule planner (`derive_gemm_plan`).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    m,
    n,
    k,
    *,
    kind="dense",
    dtype="bf16",
    output_dtype="bf16",
    epilogue="plain",
    scale_mode="none",
    gather_mode="none",
    groups=1,
    accumulate=false,
    tiled_scales=false,
    persistent=true,
    uses_pdl=false,
    uses_clc=false,
    accurate=false,
    requested_tile_m=0,
    requested_tile_n=0,
    requested_tile_k=0,
    requested_stages=0,
    b_layout="nk",
    allow_split_k=false,
    requested_splits=0,
    input_tiled_scales=false,
    round_pre_act=false,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_gemm_launch<'py>(
    py: Python<'py>,
    target_sm: &str,
    m: u32,
    n: u32,
    k: u32,
    kind: &str,
    dtype: &str,
    output_dtype: &str,
    epilogue: &str,
    scale_mode: &str,
    gather_mode: &str,
    groups: u32,
    accumulate: bool,
    tiled_scales: bool,
    persistent: bool,
    uses_pdl: bool,
    uses_clc: bool,
    accurate: bool,
    requested_tile_m: u32,
    requested_tile_n: u32,
    requested_tile_k: u32,
    requested_stages: u32,
    b_layout: &str,
    allow_split_k: bool,
    requested_splits: u32,
    input_tiled_scales: bool,
    round_pre_act: bool,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let b_kn = parse_b_layout(b_layout)?;
    let sm = parse_target_sm(target_sm)?;
    let facts = rime_xla::device_facts(sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    // The parts of a split vector product are summed by a launch of their own.
    let splits = if parse_gemm_kind(kind)?.is_gemv() {
        requested_splits
    } else {
        splits_if_allowed(allow_split_k, requested_splits)?
    };
    let req = build_gemm_plan_request(
        kind,
        dtype,
        output_dtype,
        epilogue,
        scale_mode,
        gather_mode,
        m,
        n,
        k,
        groups,
        accumulate,
        tiled_scales,
        persistent,
        uses_pdl,
        uses_clc,
        accurate,
        requested_tile_m,
        requested_tile_n,
        requested_tile_k,
        requested_stages,
        splits,
    )?;
    if b_kn && !matches!(req.kind, GemmKernelKind::Dense | GemmKernelKind::GroupedGmm) {
        return Err(val_err("b_layout='kn' is only supported for dense and grouped_gmm"));
    }
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    if input_tiled_scales && !is_block_scaled_in {
        return Err(val_err("input_tiled_scales requires scale_mode='mxfp8' or 'nvfp4'"));
    }
    if matches!(
        req.kind,
        GemmKernelKind::Dense | GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm
    ) && !validate_gemm_round_pre_act(req.epilogue, req.output_dtype, round_pre_act)
    {
        return Err(val_err(
            "round_pre_act requires swiglu_packed/geglu_packed epilogue with f32/bf16/f16 output",
        ));
    }
    if matches!(req.kind, GemmKernelKind::GroupedTgmm)
        && (round_pre_act
            || (is_block_scaled_in
                && (!matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
                    || !matches!(req.gather_mode, GemmGatherMode::None))))
    {
        return Err(val_err("grouped_tgmm spec unsupported on target"));
    }
    let plan = match req.kind {
        GemmKernelKind::Dense => {
            let spec = Stage4GemmSpec {
                target_sm: sm,
                req,
                b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales,
                round_pre_act,
            };
            plan_stage4_gemm_with_facts(spec, facts)
                .map_err(|err| val_err(format!("gemm launch plan rejected: {err:?}")))?
                .launch_plan
                .ok_or_else(|| val_err("dense gemm planner returned no launch plan"))?
        }
        GemmKernelKind::GroupedGmm | GemmKernelKind::GroupedTgmm => {
            let spec = GroupedGemmSpec {
                target_sm: sm,
                req,
                b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales,
                round_pre_act,
            };
            let planned = if matches!(req.kind, GemmKernelKind::GroupedGmm) {
                plan_grouped_gmm_with_facts(spec, facts)
            } else {
                plan_grouped_tgmm_with_facts(spec, facts)
            }
            .map_err(|err| val_err(format!("gemm launch plan rejected: {err:?}")))?;
            planned
                .launch_plan
                .ok_or_else(|| val_err("grouped gemm planner returned no launch plan"))?
        }
        _ => derive_gemm_plan_for_layout(req, facts, (b_kn, 1), GemmReads::NONE)
            .map_err(|err| val_err(format!("gemm launch plan rejected: {err:?}")))?
            .0,
    };
    let d = PyDict::new(py);
    d.set_item("admitted", true)?;
    d.set_item("family", format!("{:?}", plan.family))?;
    d.set_item("tile_m", plan.tile_m)?;
    d.set_item("tile_n", plan.tile_n)?;
    d.set_item("tile_k", plan.tile_k)?;
    d.set_item("stages", plan.stages)?;
    d.set_item("cluster_ctas", plan.cluster_ctas)?;
    d.set_item("uses_cta_group_2", plan.uses_cta_group_2)?;
    d.set_item("warpgroups", plan.warpgroups)?;
    d.set_item("threads_per_block", plan.threads_per_block)?;
    d.set_item("stage_stride_bytes", plan.stage_stride_bytes)?;
    d.set_item("smem_bytes", plan.smem_bytes)?;
    d.set_item("tmem_columns", plan.tmem_columns)?;
    d.set_item("tmem_turns", plan.tmem_turns)?;
    d.set_item("grid_block_n", plan.grid_block_n)?;
    d.set_item("pingpong", plan.pingpong)?;
    d.set_item("persistent", plan.persistent)?;
    d.set_item("uses_clc", plan.uses_clc)?;
    d.set_item("uses_tma", plan.uses_tma)?;
    d.set_item("b_uses_tma", plan.b_uses_tma)?;
    d.set_item("splits", plan.splits)?;
    d.set_item("swizzle", plan.swizzle.tag())?;
    d.set_item("active_ctas", plan.active_ctas)?;
    let (tma_box_m, tma_box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);
    d.set_item("tma_box_m", tma_box_m)?;
    d.set_item("tma_box_n", tma_box_n)?;
    let seconds = gemm_product_seconds(
        &req,
        &plan,
        &facts,
        b_kn,
        rime_ptx::codegen::gemm::Hooks::default(),
        false,
    )
        .map_err(|err| val_err(format!("gemm launch price: {err:?}")))?;
    d.set_item("seconds", seconds)?;
    Ok(d)
}

/// Emits Stage 4 dense/persistent/CLC/ping-pong/block-scaled GEMM PTX across `sm_80`..`sm_120a`.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    m,
    n,
    k,
    *,
    dtype="bf16",
    output_dtype="bf16",
    epilogue="plain",
    scale_mode="none",
    accumulate=false,
    tiled_scales=false,
    persistent=true,
    uses_pdl=false,
    uses_clc=false,
    accurate=false,
    requested_tile_m=0,
    requested_tile_n=0,
    requested_tile_k=0,
    requested_stages=0,
    b_layout="nk",
    has_a_tensor_scale=false,
    has_b_tensor_scale=false,
    has_b_column_scales=false,
    has_out_tensor_scale_buf=false,
    allow_split_k=false,
    requested_splits=0,
    input_tiled_scales=false,
    round_pre_act=false,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_stage4_gemm_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    m: u32,
    n: u32,
    k: u32,
    dtype: &str,
    output_dtype: &str,
    epilogue: &str,
    scale_mode: &str,
    accumulate: bool,
    tiled_scales: bool,
    persistent: bool,
    uses_pdl: bool,
    uses_clc: bool,
    accurate: bool,
    requested_tile_m: u32,
    requested_tile_n: u32,
    requested_tile_k: u32,
    requested_stages: u32,
    b_layout: &str,
    has_a_tensor_scale: bool,
    has_b_tensor_scale: bool,
    has_b_column_scales: bool,
    has_out_tensor_scale_buf: bool,
    allow_split_k: bool,
    requested_splits: u32,
    input_tiled_scales: bool,
    round_pre_act: bool,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let b_kn = parse_b_layout(b_layout)?;
    let req = build_gemm_plan_request(
        "dense",
        dtype,
        output_dtype,
        epilogue,
        scale_mode,
        "none",
        m,
        n,
        k,
        1,
        accumulate,
        tiled_scales,
        persistent,
        uses_pdl,
        uses_clc,
        accurate,
        requested_tile_m,
        requested_tile_n,
        requested_tile_k,
        requested_stages,
        splits_if_allowed(allow_split_k, requested_splits)?,
    )?;
    let sm = parse_target_sm(target_sm)?;
    let facts = rime_xla::device_facts(sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    let spec = Stage4GemmSpec {
        target_sm: sm,
        req,
        b_kn,
        b_parts: 1,
        epilogue_scales: GemmEpilogueScales {
            has_a_tensor_scale,
            has_b_tensor_scale,
            has_b_column_scales,
            has_out_tensor_scale_buf,
        },
        input_tiled_scales,
        round_pre_act,
    };
    let generated =
        emit_stage4_gemm_ptx_with_facts(spec, facts).map_err(|err| emit_err("stage4 gemm", err))?;
    kernel_to_py(py, &generated)
}

/// Emits Stage 4 MoE ragged grouped GEMM (`gmm`) with optional zero-copy token gather & epilogues.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    m,
    n,
    k,
    groups,
    *,
    dtype="bf16",
    output_dtype="bf16",
    epilogue="plain",
    scale_mode="none",
    gathered_rows=false,
    accumulate=false,
    uses_pdl=false,
    accurate=false,
    b_layout="nk",
    has_a_tensor_scale=false,
    has_b_tensor_scale=false,
    has_b_column_scales=false,
    input_tiled_scales=false,
    round_pre_act=false,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_grouped_gmm_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
    dtype: &str,
    output_dtype: &str,
    epilogue: &str,
    scale_mode: &str,
    gathered_rows: bool,
    accumulate: bool,
    uses_pdl: bool,
    accurate: bool,
    b_layout: &str,
    has_a_tensor_scale: bool,
    has_b_tensor_scale: bool,
    has_b_column_scales: bool,
    input_tiled_scales: bool,
    round_pre_act: bool,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let b_kn = parse_b_layout(b_layout)?;
    let req = build_gemm_plan_request(
        "gmm",
        dtype,
        output_dtype,
        epilogue,
        scale_mode,
        if gathered_rows { "rows" } else { "none" },
        m,
        n,
        k,
        groups,
        accumulate,
        false,
        true,
        uses_pdl,
        false,
        accurate,
        0,
        0,
        0,
        0,
        0,
    )?;
    let sm = parse_target_sm(target_sm)?;
    let facts = rime_xla::device_facts(sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    let generated = emit_grouped_gmm_ptx_with_facts(GroupedGemmSpec {
        target_sm: sm,
        req,
        b_kn,
        b_parts: 1,
        epilogue_scales: GemmEpilogueScales {
            has_a_tensor_scale,
            has_b_tensor_scale,
            has_b_column_scales,
            has_out_tensor_scale_buf: false,
        },
        input_tiled_scales,
        round_pre_act,
    }, facts)
    .map_err(|err| emit_err("grouped gmm", err))?;
    kernel_to_py(py, &generated)
}

/// Emits Stage 4 MoE split-K weight-gradient grouped GEMM (`tgmm`), its `dY` rows (`gathered_rows`, its tokens)
/// and its `X` rows (`gathered_steps`) each optionally gathered by a table.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    m,
    n,
    k,
    groups,
    *,
    dtype="bf16",
    output_dtype="f32",
    scale_mode="none",
    gathered_rows=false,
    gathered_steps=false,
    accumulate=false,
    uses_pdl=false,
    accurate=false,
    has_a_tensor_scale=false,
    has_b_tensor_scale=false,
    has_b_column_scales=false,
    input_tiled_scales=false,
    allow_split_k=false,
    requested_splits=0,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_grouped_tgmm_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
    dtype: &str,
    output_dtype: &str,
    scale_mode: &str,
    gathered_rows: bool,
    gathered_steps: bool,
    accumulate: bool,
    uses_pdl: bool,
    accurate: bool,
    has_a_tensor_scale: bool,
    has_b_tensor_scale: bool,
    has_b_column_scales: bool,
    input_tiled_scales: bool,
    allow_split_k: bool,
    requested_splits: u32,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = rime_xla::device_facts(sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    let req = build_gemm_plan_request(
        "tgmm",
        dtype,
        output_dtype,
        "plain",
        scale_mode,
        match (gathered_rows, gathered_steps) {
            (false, false) => "none",
            (true, false) => "rows",
            (false, true) => "steps",
            (true, true) => "both",
        },
        m,
        n,
        k,
        groups,
        accumulate,
        false,
        true,
        uses_pdl,
        false,
        accurate,
        0,
        0,
        0,
        0,
        splits_if_allowed(allow_split_k, requested_splits)?,
    )?;
    let generated = emit_grouped_tgmm_ptx_with_facts(
        GroupedGemmSpec {
            target_sm: sm,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales {
                has_a_tensor_scale,
                has_b_tensor_scale,
                has_b_column_scales,
                has_out_tensor_scale_buf: false,
            },
            input_tiled_scales,
            round_pre_act: false,
        },
        facts,
    )
    .map_err(|err| emit_err("grouped tgmm", err))?;
    kernel_to_py(py, &generated)
}

/// Emits Stage 4 skinny-M / decode Split-K GEMV (`merge=False`) or companion merge (`merge=True`)
/// with `(block_k=128, block_n=16, 2 warps)` unpaired / `(block_k=64, block_n=16, 2 warps)` paired
/// `SwiGLU`/`GeGLU`, `LDG.E.128` coalescing, routed active-expert banks, exact compute-dtype
/// pre-activation rounding, and direct narrow-dtype stores.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    m,
    n,
    k,
    *,
    io_dtype="bf16",
    output_dtype="bf16",
    epilogue="plain",
    scale_mode="none",
    groups=1,
    routed=false,
    merge=false,
    round_pre_act=false,
    accumulate=false,
    uses_pdl=false,
    accurate=false,
    requested_tile_k=0,
    requested_splits=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_splitk_gemv_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    m: u32,
    n: u32,
    k: u32,
    io_dtype: &str,
    output_dtype: &str,
    epilogue: &str,
    scale_mode: &str,
    groups: u32,
    routed: bool,
    merge: bool,
    round_pre_act: bool,
    accumulate: bool,
    uses_pdl: bool,
    accurate: bool,
    requested_tile_k: u32,
    requested_splits: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let io = parse_io_dtype(io_dtype)?;
    let req_dtype = match io {
        ReductionIoDType::Bf16 => "bf16",
        ReductionIoDType::F16 => "f16",
        ReductionIoDType::F32 => "tf32",
    };
    let req = build_gemm_plan_request(
        if merge { "gemv_merge" } else { "gemv" },
        req_dtype,
        output_dtype,
        epilogue,
        scale_mode,
        if routed { "rows" } else { "none" },
        m,
        n,
        k,
        groups,
        accumulate,
        false,
        false,
        uses_pdl,
        false,
        accurate,
        0,
        0,
        requested_tile_k,
        0,
        requested_splits,
    )?;
    let spec = SplitKGemvSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io,
        req,
        round_pre_act,
    };
    let generated = if merge {
        emit_splitk_gemv_merge_ptx(spec)
    } else {
        emit_splitk_gemv_ptx(spec)
    }
    .map_err(|err| emit_err("splitk gemv", err))?;
    kernel_to_py(py, &generated)
}

/// Emits Stage 4 vocab-tiled fused `linear_ce` forward (`merge=False`) or deterministic merge
/// (`merge=True`) across `sm_80`..`sm_120a` (Blackwell TMEM zero-shuffle / Hopper WGMMA / SM120-Ampere).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    m,
    v,
    k,
    *,
    dtype="bf16",
    has_bias=false,
    round_logits=false,
    emit_best=false,
    keep_oob_logsumexp=false,
    merge=false,
    uses_pdl=false,
    accurate=false,
    requested_tile_m=0,
    requested_tile_n=0,
    requested_tile_k=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_linear_ce_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    m: u32,
    v: u32,
    k: u32,
    dtype: &str,
    has_bias: bool,
    round_logits: bool,
    emit_best: bool,
    keep_oob_logsumexp: bool,
    merge: bool,
    uses_pdl: bool,
    accurate: bool,
    requested_tile_m: u32,
    requested_tile_n: u32,
    requested_tile_k: u32,
) -> PyResult<Bound<'py, PyDict>> {
    if merge && (has_bias || round_logits) {
        return Err(val_err(
            "linear_ce merge=True does not accept has_bias or round_logits",
        ));
    }
    if !merge && keep_oob_logsumexp {
        return Err(val_err(
            "linear_ce keep_oob_logsumexp=True is only supported for merge=True",
        ));
    }
    let req = build_gemm_plan_request(
        if merge { "linear_ce_merge" } else { "linear_ce" },
        dtype,
        "f32",
        if has_bias { "bias" } else { "plain" },
        "none",
        "none",
        m,
        v,
        k,
        1,
        false,
        false,
        false,
        uses_pdl,
        false,
        accurate,
        requested_tile_m,
        requested_tile_n,
        requested_tile_k,
        0,
        0,
    )?;
    let spec = LinearCeSpec {
        target_sm: parse_target_sm(target_sm)?,
        req,
        round_logits,
        emit_best,
        keep_oob_logsumexp,
        store_logits: false,
    };
    let generated = if merge {
        emit_linear_ce_merge_ptx(spec)
    } else {
        emit_linear_ce_fwd_ptx(spec)
    }
    .map_err(|err| emit_err("linear_ce", err))?;
    kernel_to_py(py, &generated)
}

fn parse_attention_schedule_kind(s: &str) -> PyResult<AttentionScheduleKind> {
    AttentionScheduleKind::from_str_name(s).map_err(val_err)
}

fn parse_attention_mask_str(mask: &str, window_size: u32) -> PyResult<AttentionMask> {
    AttentionMask::from_str_name(mask, window_size).map_err(val_err)
}

/// Hardware-derived Stage 4 attention / FlashDecoding / QSA launch planner.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_q,
    seq_kv,
    num_q_heads,
    num_kv_heads,
    head_dim,
    *,
    value_dim=0,
    kind="decode_split",
    dtype="bf16",
    page_size=0,
    mask="causal",
    window_size=0,
    softcap=false,
    has_sinks=false,
    has_doc_ids=false,
    accurate=false,
    uses_pdl=false,
    requested_block_q=0,
    requested_block_kv=0,
    requested_stages=0,
    requested_splits=0,
    keeps_probabilities=false,
    values_in_key=false,
    dq_only=false,
    delta_form=None,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_attention_launch<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_q: u32,
    seq_kv: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    value_dim: u32,
    kind: &str,
    dtype: &str,
    page_size: u32,
    mask: &str,
    window_size: u32,
    softcap: bool,
    has_sinks: bool,
    has_doc_ids: bool,
    accurate: bool,
    uses_pdl: bool,
    requested_block_q: u32,
    requested_block_kv: u32,
    requested_stages: u32,
    requested_splits: u32,
    keeps_probabilities: bool,
    values_in_key: bool,
    dq_only: bool,
    delta_form: Option<&str>,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = rime_xla::device_facts(sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    // What a backward makes (`BackwardMakes`): a delta call's `D` alone where it names its form, else the queries'
    // gradient alone or every gradient.
    let makes = match delta_form {
        None => BackwardMakes { key_grads: !dq_only, query_grads: true, bias_grads: false, delta_of_output: false, adds_query_grads: true, ordered_band: false },
        Some("products") => {
            BackwardMakes { key_grads: false, query_grads: false, bias_grads: false, delta_of_output: false, adds_query_grads: false, ordered_band: false }
        }
        Some("output") => BackwardMakes { key_grads: false, query_grads: false, bias_grads: false, delta_of_output: true, adds_query_grads: false, ordered_band: false },
        Some(other) => return Err(val_err(format!("unknown attention delta_form {other:?}"))),
    };
    let declined = |reason: String| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("admitted", false)?;
        d.set_item("reason", reason)?;
        d.set_item("family", py.None())?;
        d.set_item("block_q", 0u32)?;
        d.set_item("block_kv", 0u32)?;
        d.set_item("head_dim", 0u32)?;
        d.set_item("value_dim", 0u32)?;
        d.set_item("gqa_ratio", 0u32)?;
        d.set_item("gqa_packed_q", false)?;
        d.set_item("gqa_group_tile", 0u32)?;
        d.set_item("uses_tensor_core", false)?;
        d.set_item("stages", 0u32)?;
        d.set_item("threads_per_block", 0u32)?;
        d.set_item("smem_bytes", 0u32)?;
        d.set_item("tmem_columns", 0u32)?;
        d.set_item("kv_splits", 0u32)?;
        d.set_item("page_size", 0u32)?;
        d.set_item("swizzle", py.None())?;
        Ok(d)
    };
    let mma_dtype = match parse_mma_dtype(dtype) {
        Ok(dt) => dt,
        Err(_)
            if rime_facts::op_work::DtypeInfo::from_name(dtype).is_some()
                || parse_xla_dtype(dtype).is_ok() =>
        {
            return declined(format!("unsupported MMA dtype {dtype:?}"));
        }
        Err(err) => return Err(err),
    };
    let req = AttentionPlanRequest {
        kind: parse_attention_schedule_kind(kind)?,
        dtype: mma_dtype,
        batch,
        seq_q,
        seq_kv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        value_dim: if value_dim == 0 { head_dim } else { value_dim },
        page_size,
        mask: parse_attention_mask_str(mask, window_size)?,
        softcap,
        has_sinks,
        has_doc_ids,
        accurate,
        uses_pdl,
        requested_block_q,
        requested_block_kv,
        requested_stages,
        requested_splits,
        keeps_probabilities,
        staged_key_bytes: 0,
        values_in_key,
        makes,
        split_grads: false,
    };
    let is_prefill = matches!(
        req.kind,
        AttentionScheduleKind::PrefillForward | AttentionScheduleKind::PrefillBackward
    );
    let planned = cheapest_attention_request_with_admit(req, (1, 1), &facts, |candidate| {
        if !is_prefill {
            return Ok(());
        }
        let direction = if matches!(req.kind, AttentionScheduleKind::PrefillForward) {
            AttentionDirection::Forward
        } else {
            AttentionDirection::BackwardDkvDq
        };
        let spec = AttentionCodegenSpec {
            symbol: "rime_attn_py_plan".into(),
            target_sm: sm,
            direction,
            dtype: req.dtype,
            block_q: candidate.block_q,
            block_kv: candidate.block_kv,
            head_dim: req.head_dim,
            value_dim: req.value_dim,
            stages: candidate.stages,
            cluster_ctas: candidate.cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: candidate.uses_cta_group_2,
            uses_pdl: req.uses_pdl,
            mask: req.mask,
            softcap: req.softcap,
            gqa_ratio: candidate.gqa_ratio,
            swizzle: candidate.swizzle,
            surface: AttentionSurface {
                heads: req.num_q_heads,
                values_in_key: req.values_in_key,
                dq_only: dq_only || delta_form.is_some(),
                delta: delta_form.is_some(),
                delta_products: delta_form == Some("products"),
                accurate: req.accurate,
                ..AttentionSurface::default()
            },
            kv_splits: candidate.kv_splits,
            packed_heads: candidate.gqa_group_tile,
        };
        plan_attention_with_facts(&spec, facts).map(|_| ())
    });
    let d = PyDict::new(py);
    match planned {
        Ok((_, plan)) => {
            d.set_item("admitted", true)?;
            d.set_item("reason", py.None())?;
            d.set_item("family", format!("{:?}", plan.family))?;
            d.set_item("block_q", plan.block_q)?;
            d.set_item("block_kv", plan.block_kv)?;
            d.set_item("head_dim", plan.head_dim)?;
            d.set_item("value_dim", plan.value_dim)?;
            d.set_item("gqa_ratio", plan.gqa_ratio)?;
            d.set_item("gqa_packed_q", plan.gqa_packed_q)?;
            d.set_item("gqa_group_tile", plan.gqa_group_tile)?;
            d.set_item("uses_tensor_core", plan.uses_tensor_core)?;
            d.set_item("stages", plan.stages)?;
            d.set_item("threads_per_block", plan.threads_per_block)?;
            d.set_item("smem_bytes", plan.smem_bytes)?;
            d.set_item("tmem_columns", plan.tmem_columns)?;
            d.set_item("kv_splits", plan.kv_splits)?;
            d.set_item("page_size", plan.page_size)?;
            d.set_item("swizzle", plan.swizzle.tag())?;
        }
        Err(EmitError::Plan(reason)) => return declined(format!("{reason:?}")),
        Err(err @ EmitError::Internal(_)) => return Err(emit_err("attention launch plan", err)),
    }
    Ok(d)
}

/// Emits GQA-packed FlashDecoding Split-KV, Fused Direct, or Split-Merge direct PTX kernel.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_q,
    seq_kv,
    num_q_heads,
    num_kv_heads,
    head_dim,
    *,
    value_dim=0,
    merge=false,
    direct=false,
    io_dtype="bf16",
    page_size=0,
    kv_head_major_pages=false,
    mask="causal",
    window_size=0,
    softcap=false,
    has_sinks=false,
    accurate=false,
    uses_pdl=false,
    requested_block_kv=0,
    requested_splits=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_flash_decode_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_q: u32,
    seq_kv: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    value_dim: u32,
    merge: bool,
    direct: bool,
    io_dtype: &str,
    page_size: u32,
    kv_head_major_pages: bool,
    mask: &str,
    window_size: u32,
    softcap: bool,
    has_sinks: bool,
    accurate: bool,
    uses_pdl: bool,
    requested_block_kv: u32,
    requested_splits: u32,
) -> PyResult<Bound<'py, PyDict>> {
    if merge && direct {
        return Err(val_err("flash decode cannot set both merge=True and direct=True"));
    }
    let io = parse_io_dtype(io_dtype)?;
    let spec = FlashDecodeSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io,
        req: AttentionPlanRequest {
            kind: if merge {
                AttentionScheduleKind::DecodeMerge
            } else if direct {
                AttentionScheduleKind::DecodeDirect
            } else {
                AttentionScheduleKind::DecodeSplitKv
            },
            dtype: io.to_mma_dtype(),
            batch,
            seq_q,
            seq_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            value_dim: if value_dim == 0 { head_dim } else { value_dim },
            page_size,
            mask: parse_attention_mask_str(mask, window_size)?,
            softcap,
            has_sinks,
            has_doc_ids: false,
            accurate,
            uses_pdl,
            requested_block_q: 0,
            requested_block_kv,
            requested_stages: 0,
            requested_splits,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        },
        kv_head_major_pages,
        has_spans: false,
    };
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(|e| val_err(format!("{e:?}")))?;
    let generated = if merge {
        // `derive_attention_plan` plans `DecodeMerge` from the sink-free split count and validates merge limits.
        let splits = derive_attention_plan(spec.req, facts).map_err(|e| val_err(format!("{e:?}")))?.kv_splits;
        emit_decode_merge_ptx(DecodeMergeSpec {
            target_sm: spec.target_sm,
            io_dtype: io,
            splits,
            value_dim: spec.req.value_dim,
            heads: num_q_heads,
            sinks: has_sinks.then_some(Sinks::Head),
            carried: None,
            gate: None,
            accurate,
            uses_pdl,
        })
    } else {
        let plan = derive_attention_plan(spec.req, facts).map_err(|e| val_err(format!("{e:?}")))?;
        if plan.uses_tensor_core {
            // On the forward over the cache, as the bridge decodes it; a split's sinks are its merge's.
            if has_sinks && !direct {
                return Err(val_err("a split decode leaves its sinks to its merge: set has_sinks on the merge"));
            }
            let surface = AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: num_q_heads,
                sinks: has_sinks.then_some(Sinks::Head),
                cache: Some(KeyCache {
                    pages: (page_size > 0).then_some(Pages { size: page_size, head_major: kv_head_major_pages }),
                    sources: false,
                    partials: !direct,
                    codes: None,
                }),
                accurate,
                ..AttentionSurface::default()
            };
            let symbol = format!(
                "rime_attn_decode_{}_fwd_{io_dtype}_h{num_q_heads}_hkv{num_kv_heads}_d{head_dim}_dv{}_pg{page_size}{}_{}",
                if direct { "direct" } else { "split" },
                spec.req.value_dim,
                if kv_head_major_pages { "_hm" } else { "" },
                spec.target_sm.ptx_arch_name().unwrap_or("sm_80"),
            );
            emit_attention_ptx(&AttentionCodegenSpec::decoding(symbol, spec.target_sm, &spec.req, &plan, surface))
        } else if direct {
            emit_flash_decode_direct_ptx(spec)
        } else {
            emit_flash_decode_split_kv_ptx(spec)
        }
    }
    .map_err(|err| emit_err("flash decode", err))?;
    kernel_to_py(py, &generated)
}

fn parse_recurrence_kind(s: &str) -> PyResult<RecurrenceKernelKind> {
    match s {
        "chunk_intra" => Ok(RecurrenceKernelKind::ChunkIntra),
        "chunk_state" => Ok(RecurrenceKernelKind::ChunkState),
        "chunk_out" => Ok(RecurrenceKernelKind::ChunkOutput),
        "step" => Ok(RecurrenceKernelKind::RecurrentStep),
        "step_pool" => Ok(RecurrenceKernelKind::RecurrentStepPool),
        "bwd" => Ok(RecurrenceKernelKind::RecurrentBackward),
        "chunk_bwd_dq_dh" => Ok(RecurrenceKernelKind::ChunkBwdDqDh),
        "chunk_bwd_wy_key" => Ok(RecurrenceKernelKind::ChunkBwdWyKey),
        "conv1d_fwd" => Ok(RecurrenceKernelKind::DepthwiseConv1dFwd),
        "conv1d_bwd" => Ok(RecurrenceKernelKind::DepthwiseConv1dBwd),
        other => Err(val_err(format!("unknown RecurrenceKernelKind {other:?}"))),
    }
}

fn parse_decay_kind_str(s: &str) -> PyResult<DecayKind> {
    match s {
        "none" => Ok(DecayKind::None),
        "per_head" => Ok(DecayKind::PerHead),
        "per_key_dim" => Ok(DecayKind::PerKeyDim),
        other => Err(val_err(format!("unknown DecayKind {other:?}"))),
    }
}

/// Hardware-derived Stage 4 recurrence & depthwise conv1d launch planner.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    num_heads,
    key_dim,
    value_dim,
    *,
    kind="chunk_intra",
    dtype="bf16",
    decay=None,
    delta_rule=None,
    conv_width=0,
    has_skip=false,
    has_state_in=None,
    has_state_out=None,
    has_silu=false,
    has_bias=false,
    accurate=false,
    uses_pdl=false,
    requested_chunk_size=0,
    requested_value_block=0,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_recurrence_launch<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    kind: &str,
    dtype: &str,
    decay: Option<&str>,
    delta_rule: Option<bool>,
    conv_width: u32,
    has_skip: bool,
    has_state_in: Option<bool>,
    has_state_out: Option<bool>,
    has_silu: bool,
    has_bias: bool,
    accurate: bool,
    uses_pdl: bool,
    requested_chunk_size: u32,
    requested_value_block: u32,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let sm = parse_target_sm(target_sm)?;
    let facts = rime_xla::device_facts(sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    let parsed_kind = parse_recurrence_kind(kind)?;
    let is_conv = matches!(
        parsed_kind,
        RecurrenceKernelKind::DepthwiseConv1dFwd | RecurrenceKernelKind::DepthwiseConv1dBwd
    );
    let parsed_decay = match decay {
        Some(s) => parse_decay_kind_str(s)?,
        None if is_conv => DecayKind::None,
        None => DecayKind::PerHead,
    };
    let resolved_delta = delta_rule.unwrap_or(!is_conv);
    let resolved_state_in = has_state_in.unwrap_or(matches!(
        parsed_kind,
        RecurrenceKernelKind::RecurrentBackward | RecurrenceKernelKind::RecurrentStepPool
    ));
    let resolved_state_out =
        has_state_out.unwrap_or(matches!(parsed_kind, RecurrenceKernelKind::RecurrentStepPool));
    let req = RecurrencePlanRequest {
        kind: parsed_kind,
        dtype: parse_mma_dtype(dtype)?,
        decay: parsed_decay,
        delta_rule: resolved_delta,
        batch,
        seq_len,
        num_heads,
        key_dim,
        value_dim,
        conv_width,
        has_skip,
        has_state_in: resolved_state_in,
        has_state_out: resolved_state_out,
        has_silu,
        has_bias,
        accurate,
        uses_pdl,
        requested_chunk_size,
        requested_value_block,
    };
    let d = PyDict::new(py);
    match select_recurrence_tile(req, facts) {
        Ok(plan) => {
            d.set_item("admitted", true)?;
            d.set_item("reason", py.None())?;
            d.set_item("family", format!("{:?}", plan.family))?;
            d.set_item("chunk_size", plan.chunk_size)?;
            d.set_item("key_dim", if is_conv { plan.key_dim } else { req.key_dim })?;
            d.set_item("key_block", plan.key_dim)?;
            d.set_item("value_block", plan.value_block)?;
            d.set_item("conv_width", plan.conv_width)?;
            d.set_item("stages", plan.stages)?;
            d.set_item("threads_per_block", plan.threads_per_block)?;
            d.set_item("smem_bytes", plan.smem_bytes)?;
            d.set_item("tmem_columns", plan.tmem_columns)?;
            d.set_item("swizzle", plan.swizzle.tag())?;
            d.set_item("v_swizzle", plan.v_swizzle.tag())?;
            d.set_item("k_outer_box", plan.k_outer_box)?;
            d.set_item("v_outer_box", plan.v_outer_box)?;
        }
        Err(err) => {
            d.set_item("admitted", false)?;
            d.set_item("reason", format!("{err:?}"))?;
            d.set_item("family", py.None())?;
            d.set_item("chunk_size", 0u32)?;
            d.set_item("key_dim", 0u32)?;
            d.set_item("key_block", 0u32)?;
            d.set_item("value_block", 0u32)?;
            d.set_item("conv_width", 0u32)?;
            d.set_item("stages", 0u32)?;
            d.set_item("threads_per_block", 0u32)?;
            d.set_item("smem_bytes", 0u32)?;
            d.set_item("tmem_columns", 0u32)?;
            d.set_item("swizzle", py.None())?;
            d.set_item("v_swizzle", py.None())?;
            d.set_item("k_outer_box", 0u32)?;
            d.set_item("v_outer_box", 0u32)?;
        }
    }
    Ok(d)
}

/// Emits fused single-step recurrent decode (`backward=False`) or reverse state-carry backward
/// (`backward=True`) direct PTX kernel for GDN / KDA / SSD / GLA.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    num_heads,
    key_dim,
    value_dim,
    *,
    backward=false,
    io_dtype="bf16",
    decay="per_head",
    delta_rule=true,
    has_skip=false,
    has_active=false,
    has_state_in=true,
    has_state_out=None,
    accurate=false,
    uses_pdl=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_recurrence_step_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    backward: bool,
    io_dtype: &str,
    decay: &str,
    delta_rule: bool,
    has_skip: bool,
    has_active: bool,
    has_state_in: bool,
    has_state_out: Option<bool>,
    accurate: bool,
    uses_pdl: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let io = parse_io_dtype(io_dtype)?;
    let spec = RecurrenceStepSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io,
        req: build_recurrence_plan_request(
            if backward { RecurrenceKernelKind::RecurrentBackward } else { RecurrenceKernelKind::RecurrentStep },
            io, false, decay, delta_rule, (batch, seq_len, num_heads, key_dim, value_dim),
            (has_skip, has_state_in, has_state_out.unwrap_or(!backward), accurate, uses_pdl),
            (0, 0),
        )?,
        has_active,
    };
    let generated = if backward {
        emit_recurrence_bwd_ptx(spec)
    } else {
        emit_recurrence_step_ptx(spec)
    }
    .map_err(|err| emit_err("recurrence step/bwd", err))?;
    kernel_to_py(py, &generated)
}

/// Emits single-launch multi-token SMEM-resident speculative GDN verify PTX (`S >= 1`, optional
/// causal conv, active mask, Q/K L2 norm, and Gated RMSNorm epilogue).
#[allow(clippy::too_many_arguments)]
fn build_recurrence_step_staged_spec(
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    key_heads: u32,
    io_dtype: &str,
    state_dtype: &str,
    hist_dtype: &str,
    taps_dtype: Option<&str>,
    cbias_dtype: Option<&str>,
    out_weight_dtype: Option<&str>,
    decay: &str,
    delta_rule: bool,
    conv_width: u32,
    conv_order: &str,
    has_silu: bool,
    has_bias: bool,
    has_skip: bool,
    has_active: bool,
    qk_l2norm: bool,
    q_scale: f32,
    has_gated_rmsnorm: bool,
    gate_first: bool,
    norm_eps: f32,
    norm_round_in: bool,
    stochastic_bf16_state: bool,
    accurate: bool,
    uses_pdl: bool,
    last_only: bool,
    has_output: bool,
    out_dtype: Option<&str>,
    has_write_gate: bool,
    readout: &str,
    has_own: bool,
    gate_activation: &str,
    norm_rounded: bool,
    gates: &str,
    gate_bound: Option<f32>,
    gate_limit_lo: Option<f32>,
    gate_limit_hi: Option<f32>,
    write_step: bool,
    gate_dtype: Option<&str>,
) -> PyResult<RecurrenceStagedStepSpec> {
    let io = parse_io_dtype(io_dtype)?;
    let st = parse_io_dtype(state_dtype)?;
    let gates = StepGates::from_options(
        gates,
        gate_bound,
        gate_limit_lo,
        gate_limit_hi,
        write_step,
        gate_dtype.map(parse_io_dtype).transpose()?,
        io,
    )
    .map_err(val_err)?;
    let out = match out_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => io,
    };
    let gate_activation = GateActivation::from_str_name(gate_activation).map_err(val_err)?;
    let hd = parse_io_dtype(hist_dtype)?;
    let td = match taps_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => io,
    };
    let cd = match cbias_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => io,
    };
    let owd = match out_weight_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => io,
    };
    let order = ConvChannelOrder::from_str_name(conv_order).map_err(val_err)?;
    Ok(RecurrenceStagedStepSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io,
        state_dtype: st,
        hist_dtype: hd,
        taps_dtype: td,
        cbias_dtype: cd,
        out_weight_dtype: owd,
        req: RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStepStaged,
            dtype: io.to_mma_dtype(),
            decay: parse_decay_kind_str(decay)?,
            delta_rule,
            batch,
            seq_len,
            num_heads,
            key_dim,
            value_dim,
            conv_width,
            has_skip,
            has_state_in: true,
            has_state_out: true,
            has_silu,
            has_bias,
            accurate,
            uses_pdl,
            requested_chunk_size: 1,
            requested_value_block: value_dim,
        },
        key_heads,
        conv_order: order,
        has_active,
        qk_l2norm,
        q_scale_bits: q_scale.to_bits(),
        has_gated_rmsnorm,
        gate_first,
        norm_eps_bits: norm_eps.to_bits(),
        norm_round_in,
        stochastic_bf16_state,
        last_only,
        has_output,
        out_dtype: out,
        has_write_gate,
        readout: StagedReadout::from_str_name(readout).map_err(val_err)?,
        has_own,
        gate_activation,
        norm_rounded,
        gates,
    })
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    num_heads,
    key_dim,
    value_dim,
    *,
    key_heads=0,
    io_dtype="bf16",
    state_dtype="bf16",
    hist_dtype="bf16",
    taps_dtype=None,
    cbias_dtype=None,
    out_weight_dtype=None,
    decay="per_head",
    delta_rule=true,
    conv_width=0,
    conv_order="vqk",
    has_silu=false,
    has_bias=false,
    has_skip=false,
    has_active=false,
    qk_l2norm=false,
    q_scale=1.0,
    has_gated_rmsnorm=false,
    gate_first=false,
    norm_eps=1e-6,
    norm_round_in=false,
    stochastic_bf16_state=false,
    accurate=false,
    uses_pdl=false,
    last_only=false,
    has_output=true,
    out_dtype=None,
    has_write_gate=false,
    readout="after",
    has_own=false,
    gate_activation="silu",
    norm_rounded=false,
    gates="given",
    gate_bound=None,
    gate_limit_lo=None,
    gate_limit_hi=None,
    write_step=false,
    gate_dtype=None,
    sm_count=0,
    smem_per_block_optin=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_recurrence_step_staged<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    key_heads: u32,
    io_dtype: &str,
    state_dtype: &str,
    hist_dtype: &str,
    taps_dtype: Option<&str>,
    cbias_dtype: Option<&str>,
    out_weight_dtype: Option<&str>,
    decay: &str,
    delta_rule: bool,
    conv_width: u32,
    conv_order: &str,
    has_silu: bool,
    has_bias: bool,
    has_skip: bool,
    has_active: bool,
    qk_l2norm: bool,
    q_scale: f32,
    has_gated_rmsnorm: bool,
    gate_first: bool,
    norm_eps: f32,
    norm_round_in: bool,
    stochastic_bf16_state: bool,
    accurate: bool,
    uses_pdl: bool,
    last_only: bool,
    has_output: bool,
    out_dtype: Option<&str>,
    has_write_gate: bool,
    readout: &str,
    has_own: bool,
    gate_activation: &str,
    norm_rounded: bool,
    gates: &str,
    gate_bound: Option<f32>,
    gate_limit_lo: Option<f32>,
    gate_limit_hi: Option<f32>,
    write_step: bool,
    gate_dtype: Option<&str>,
    sm_count: u32,
    smem_per_block_optin: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = build_recurrence_step_staged_spec(
        target_sm,
        batch,
        seq_len,
        num_heads,
        key_dim,
        value_dim,
        key_heads,
        io_dtype,
        state_dtype,
        hist_dtype,
        taps_dtype,
        cbias_dtype,
        out_weight_dtype,
        decay,
        delta_rule,
        conv_width,
        conv_order,
        has_silu,
        has_bias,
        has_skip,
        has_active,
        qk_l2norm,
        q_scale,
        has_gated_rmsnorm,
        gate_first,
        norm_eps,
        norm_round_in,
        stochastic_bf16_state,
        accurate,
        uses_pdl,
        last_only,
        has_output,
        out_dtype,
        has_write_gate,
        readout,
        has_own,
        gate_activation,
        norm_rounded,
        gates,
        gate_bound,
        gate_limit_lo,
        gate_limit_hi,
        write_step,
        gate_dtype,
    )?;
    let facts = rime_xla::device_facts(spec.target_sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    let d = PyDict::new(py);
    match plan_recurrence_step_staged_with_facts(spec, facts) {
        Ok(_) => {
            d.set_item("admitted", true)?;
            d.set_item("reason", py.None())?;
        }
        Err(err) => {
            d.set_item("admitted", false)?;
            d.set_item("reason", format!("{err:?}"))?;
        }
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    num_heads,
    key_dim,
    value_dim,
    *,
    key_heads=0,
    io_dtype="bf16",
    state_dtype="bf16",
    hist_dtype="bf16",
    taps_dtype=None,
    cbias_dtype=None,
    out_weight_dtype=None,
    decay="per_head",
    delta_rule=true,
    conv_width=0,
    conv_order="vqk",
    has_silu=false,
    has_bias=false,
    has_skip=false,
    has_active=false,
    qk_l2norm=false,
    q_scale=1.0,
    has_gated_rmsnorm=false,
    gate_first=false,
    norm_eps=1e-6,
    norm_round_in=false,
    stochastic_bf16_state=false,
    accurate=false,
    uses_pdl=false,
    last_only=false,
    has_output=true,
    out_dtype=None,
    has_write_gate=false,
    readout="after",
    has_own=false,
    gate_activation="silu",
    norm_rounded=false,
    gates="given",
    gate_bound=None,
    gate_limit_lo=None,
    gate_limit_hi=None,
    write_step=false,
    gate_dtype=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_recurrence_step_staged_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    key_heads: u32,
    io_dtype: &str,
    state_dtype: &str,
    hist_dtype: &str,
    taps_dtype: Option<&str>,
    cbias_dtype: Option<&str>,
    out_weight_dtype: Option<&str>,
    decay: &str,
    delta_rule: bool,
    conv_width: u32,
    conv_order: &str,
    has_silu: bool,
    has_bias: bool,
    has_skip: bool,
    has_active: bool,
    qk_l2norm: bool,
    q_scale: f32,
    has_gated_rmsnorm: bool,
    gate_first: bool,
    norm_eps: f32,
    norm_round_in: bool,
    stochastic_bf16_state: bool,
    accurate: bool,
    uses_pdl: bool,
    last_only: bool,
    has_output: bool,
    out_dtype: Option<&str>,
    has_write_gate: bool,
    readout: &str,
    has_own: bool,
    gate_activation: &str,
    norm_rounded: bool,
    gates: &str,
    gate_bound: Option<f32>,
    gate_limit_lo: Option<f32>,
    gate_limit_hi: Option<f32>,
    write_step: bool,
    gate_dtype: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = build_recurrence_step_staged_spec(
        target_sm,
        batch,
        seq_len,
        num_heads,
        key_dim,
        value_dim,
        key_heads,
        io_dtype,
        state_dtype,
        hist_dtype,
        taps_dtype,
        cbias_dtype,
        out_weight_dtype,
        decay,
        delta_rule,
        conv_width,
        conv_order,
        has_silu,
        has_bias,
        has_skip,
        has_active,
        qk_l2norm,
        q_scale,
        has_gated_rmsnorm,
        gate_first,
        norm_eps,
        norm_round_in,
        stochastic_bf16_state,
        accurate,
        uses_pdl,
        last_only,
        has_output,
        out_dtype,
        has_write_gate,
        readout,
        has_own,
        gate_activation,
        norm_rounded,
        gates,
        gate_bound,
        gate_limit_lo,
        gate_limit_hi,
        write_step,
        gate_dtype,
    )?;
    let generated = emit_recurrence_step_staged_ptx(spec)
        .map_err(|err| emit_err("recurrence step staged", err))?;
    kernel_to_py(py, &generated)
}

/// A causal depthwise conv1d's spec (`DepthwiseConv1dSpec`) of `kind`, from its binding's arguments.
#[allow(clippy::too_many_arguments)]
fn conv1d_spec(
    kind: RecurrenceKernelKind,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    conv_width: u32,
    io_dtype: &str,
    flags: [bool; 8],
    pieces: Option<Vec<(u32, u32, String)>>,
    norm_eps: f32,
    (taps_dtype, bias_dtype): (&str, &str),
) -> PyResult<DepthwiseConv1dSpec> {
    let [has_bias, has_silu, has_state_in, has_state_out, accurate, uses_pdl, has_valid, has_documents] = flags;
    let io = parse_io_dtype(io_dtype)?;
    let mut spec = DepthwiseConv1dSpec::whole(parse_target_sm(target_sm)?, io, RecurrencePlanRequest {
        kind,
        dtype: io.to_mma_dtype(),
        decay: DecayKind::None,
        delta_rule: false,
        batch,
        seq_len,
        num_heads: 1,
        key_dim: 1,
        value_dim: channels,
        conv_width,
        has_skip: false,
        has_state_in,
        has_state_out,
        has_silu,
        has_bias,
        accurate,
        uses_pdl,
        requested_chunk_size: 0,
        requested_value_block: 0,
    });
    if let Some(pieces) = pieces {
        spec.pieces = pieces
            .iter()
            .map(|(width, head, out_dtype)| {
                Ok(ConvPiece { width: *width, head: *head, out_dtype: parse_io_dtype(out_dtype)? })
            })
            .collect::<PyResult<Vec<_>>>()?;
    }
    spec.has_valid = has_valid;
    spec.has_documents = has_documents;
    spec.norm_eps_bits = norm_eps.to_bits();
    spec.taps_dtype = parse_io_dtype(taps_dtype)?;
    spec.bias_dtype = parse_io_dtype(bias_dtype)?;
    Ok(spec)
}

/// Emits causal depthwise conv1d forward PTX with optional SiLU activation, bias, streaming state carry, pieces
/// of its output channels (normalized heads), a valid mask and packed documents.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    channels,
    conv_width,
    *,
    io_dtype="bf16",
    has_bias=true,
    has_silu=true,
    has_state_in=false,
    has_state_out=false,
    accurate=false,
    uses_pdl=false,
    pieces=None,
    has_valid=false,
    has_documents=false,
    norm_eps=1e-6,
    taps_dtype="f32",
    bias_dtype="f32",
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_depthwise_conv1d_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    conv_width: u32,
    io_dtype: &str,
    has_bias: bool,
    has_silu: bool,
    has_state_in: bool,
    has_state_out: bool,
    accurate: bool,
    uses_pdl: bool,
    pieces: Option<Vec<(u32, u32, String)>>,
    has_valid: bool,
    has_documents: bool,
    norm_eps: f32,
    taps_dtype: &str,
    bias_dtype: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let flags = [has_bias, has_silu, has_state_in, has_state_out, accurate, uses_pdl, has_valid, has_documents];
    let spec = conv1d_spec(RecurrenceKernelKind::DepthwiseConv1dFwd, target_sm, batch, seq_len, channels,
                           conv_width, io_dtype, flags, pieces, norm_eps, (taps_dtype, bias_dtype))?;
    let generated = emit_depthwise_conv1d_fwd_ptx(spec).map_err(|err| emit_err("depthwise conv1d", err))?;
    kernel_to_py(py, &generated)
}

/// Emits a causal depthwise conv1d backward's two launches through its scratch: `walk`, every
/// operand to the input's (and `state_in`'s) gradient and each program's tap and bias sums, then `sums`, those
/// added to the taps' and bias's gradients; `scratch`, its buffers' bytes (`sums_bytes` the walk writes and the
/// sums read, `slab_bytes` a streamed walk's slab, none where it holds its tokens' gradients in registers).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    channels,
    conv_width,
    *,
    io_dtype="bf16",
    has_bias=true,
    has_silu=true,
    has_state_in=false,
    has_state_out=false,
    accurate=false,
    uses_pdl=false,
    pieces=None,
    has_valid=false,
    has_documents=false,
    norm_eps=1e-6,
    taps_dtype="f32",
    bias_dtype="f32",
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_depthwise_conv1d_bwd_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    conv_width: u32,
    io_dtype: &str,
    has_bias: bool,
    has_silu: bool,
    has_state_in: bool,
    has_state_out: bool,
    accurate: bool,
    uses_pdl: bool,
    pieces: Option<Vec<(u32, u32, String)>>,
    has_valid: bool,
    has_documents: bool,
    norm_eps: f32,
    taps_dtype: &str,
    bias_dtype: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let flags = [has_bias, has_silu, has_state_in, has_state_out, accurate, uses_pdl, has_valid, has_documents];
    let spec = conv1d_spec(RecurrenceKernelKind::DepthwiseConv1dBwd, target_sm, batch, seq_len, channels,
                           conv_width, io_dtype, flags, pieces, norm_eps, (taps_dtype, bias_dtype))?;
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(|e| val_err(format!("{e:?}")))?;
    let refused = |err| emit_err("depthwise conv1d backward", EmitError::Plan(err));
    let layout = derive_conv1d_layout(&spec, facts, true).map_err(refused)?;
    let scratch = conv1d_scratch(spec.req, &layout).map_err(refused)?;
    let walk = emit_depthwise_conv1d_bwd_ptx_with_facts(spec.clone(), facts)
        .map_err(|err| emit_err("depthwise conv1d backward walk", err))?;
    let sums = emit_depthwise_conv1d_bwd_sums_ptx_with_facts(spec, facts)
        .map_err(|err| emit_err("depthwise conv1d backward sums", err))?;
    let d = PyDict::new(py);
    d.set_item("walk", kernel_to_py(py, &walk)?)?;
    d.set_item("sums", kernel_to_py(py, &sums)?)?;
    let bytes = PyDict::new(py);
    bytes.set_item("sums_bytes", scratch.sums_bytes)?;
    bytes.set_item("slab_bytes", scratch.slab_bytes)?;
    d.set_item("scratch", bytes)?;
    Ok(d)
}

/// Emits a channel walk's launches through its scratch: the diagonal recurrence `h_t = exp(g_t) h_{t-1} + x_t`
/// (HGRN's, RG-LRU's and MinGRU's carry), its forward (`x`, `g [B, T, C / gate_group]`, `state [B, C]` fp32 and
/// the optional `starts [B, T]` S32 to `y`, `final` and each span's entering state) or its `backward` (with the
/// forward's entering states in the state's place, `dy` and `dfinal`, to `dx`, `dg [B, T, C / gate_group]` and
/// `dstate`); `launches`, each its stage (`summary`, `join`, `walk` or, a group's parts summed, `reduce`), kernel and
/// composite bindings; `scratch`, its buffers' bytes; `layout`, its programs (`tokens`, the span the composites'
/// `span_tokens` names): at `span_tokens` where stated (whole turns, another part's layout), else those the
/// device's `sm_count` multiprocessors derive (zero: the target's catalog part's), as XLA's planner derives them
/// (`codegen_plan_xla_composite`'s `sm_count`).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    channels,
    *,
    io_dtype="bf16",
    gate_dtype=None,
    gate_group=1,
    has_starts=false,
    backward=false,
    uses_pdl=false,
    span_tokens=0,
    sm_count=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_diagonal_scan_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    io_dtype: &str,
    gate_dtype: Option<&str>,
    gate_group: u32,
    has_starts: bool,
    backward: bool,
    uses_pdl: bool,
    span_tokens: u32,
    sm_count: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let walk = WalkCall { target_sm, batch, seq_len, channels, io_dtype, gate_dtype, has_starts, uses_pdl, span_tokens };
    channel_walk_to_py(py, walk.spec(WalkShape::Diagonal { gate_group })?, backward, sm_count, "diagonal scan")
}

/// A channel walk call's arguments as the walk's bindings take them (`codegen_emit_diagonal_scan_ptx`'s,
/// `codegen_emit_selective_scan_ptx`'s, `codegen_plan_channel_walk`'s): its kind's own in `WalkShape`.
struct WalkCall<'a> {
    target_sm: &'a str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    io_dtype: &'a str,
    gate_dtype: Option<&'a str>,
    has_starts: bool,
    uses_pdl: bool,
    span_tokens: u32,
}

/// A channel walk's kind as its bindings name it: the diagonal recurrence's decays a group of `gate_group` channels
/// each, or Mamba's selective scan's `states` (`WalkKind::Selective`), forked where `slots_given` or `slots_held`
/// is past zero (`WalkSlots`).
enum WalkShape<'a> {
    Diagonal { gate_group: u32 },
    Wkv4,
    Selective { states: u32, rows_dtype: Option<&'a str>, biased: bool, slots_given: u32, slots_held: u32 },
}

impl WalkCall<'_> {
    /// The walk's spec of `shape`, its dtypes parsed (`g`'s, B's and C's `x`'s where unnamed).
    fn spec(&self, shape: WalkShape<'_>) -> PyResult<ChannelWalkSpec> {
        let io = parse_io_dtype(self.io_dtype)?;
        let (kind, gate_group) = match shape {
            WalkShape::Diagonal { gate_group } => (WalkKind::Diagonal, gate_group),
            WalkShape::Wkv4 => (WalkKind::Wkv4, 1),
            WalkShape::Selective { states, rows_dtype, biased, slots_given, slots_held } => {
                let slots = (slots_given > 0 || slots_held > 0)
                    .then_some(WalkSlots { given: slots_given, held: slots_held });
                let rows_dtype = rows_dtype.map_or(Ok(io), parse_io_dtype)?;
                (WalkKind::Selective { states, biased, rows_dtype, slots }, 1)
            }
        };
        Ok(ChannelWalkSpec {
            target_sm: parse_target_sm(self.target_sm)?,
            kind,
            io_dtype: io,
            gate_dtype: self.gate_dtype.map_or(Ok(io), parse_io_dtype)?,
            gate_group,
            batch: self.batch,
            seq_len: self.seq_len,
            channels: self.channels,
            has_starts: self.has_starts,
            uses_pdl: self.uses_pdl,
            span_tokens: self.span_tokens,
        })
    }
}

/// A channel walk of `spec` on `target_sm`'s part of `sm_count` multiprocessors (zero: its catalog part's),
/// emitted as a dict: `launches`, each its stage, kernel and composite bindings; `scratch`, its buffers' bytes;
/// `layout`, its programs.
fn channel_walk_to_py<'py>(
    py: Python<'py>,
    spec: ChannelWalkSpec,
    backward: bool,
    sm_count: u32,
    what: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let facts = rime_xla::device_facts(spec.target_sm, 0, sm_count).map_err(val_err)?;
    let walk = emit_channel_walk_with_facts(spec, facts, backward).map_err(|err| emit_err(what, err))?;
    walk_to_py(py, &walk, |launch, kernel| launch.set_item("kernel", kernel_to_py(py, kernel)?))
}

/// A channel walk's launches as a dict: `launches`, each its stage, its composite bindings and what `kernel` adds
/// of its kernel (an emitted walk's kernel, a planned one's nothing); `scratch`, its buffers' bytes; `layout`, its
/// programs.
fn walk_to_py<'py, K>(
    py: Python<'py>,
    walk: &ChannelWalk<K>,
    kernel: impl Fn(&Bound<'py, PyDict>, &K) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    let launches = PyList::empty(py);
    for launch in &walk.launches {
        let d = PyDict::new(py);
        d.set_item("stage", format!("{:?}", launch.stage).to_lowercase())?;
        kernel(&d, &launch.kernel)?;
        d.set_item("operands", launch.operands.clone())?;
        d.set_item("results", launch.results.clone())?;
        d.set_item("scratch", launch.scratch.clone())?;
        launches.append(d)?;
    }
    let d = PyDict::new(py);
    d.set_item("launches", launches)?;
    d.set_item("scratch", walk.scratch.buffers())?;
    let layout = PyDict::new(py);
    for (name, value) in [
        ("threads", walk.layout.threads),
        ("vec", walk.layout.vec),
        ("blocks", walk.layout.blocks),
        ("tokens", walk.layout.tokens),
        ("spans", walk.layout.spans),
        ("turn", walk.layout.turn),
    ] {
        layout.set_item(name, value)?;
    }
    d.set_item("layout", layout)?;
    Ok(d)
}

/// Emits Mamba's selective scan as a channel walk (`WalkKind::Selective`): a channel's `states` states `h_t =
/// exp(delta_t A) h_{t-1} + delta_t x_t B_t`, `y_t = C_t . h_t + D x_t`, its step `dt` or, `biased`, `softplus(dt +
/// bias)`; its forward (`x`, `dt`, `A [C, N]` fp32, `B` and `C [B, T, N]` in `rows_dtype`, `D [C]` fp32, `state [B,
/// C, N]` fp32, the optional `bias [C]` fp32 and `starts [B, T]` S32, to `y`, `final` and each span's entering
/// states) or its `backward` (with the forward's entering states in the state's place, `dy` and `dfinal`, to `dx`,
/// `ddt`, each span's share of `dA`, `dB`, `dC`, each span's share of `dD`, `dstate` and each span's share of
/// `dbias`): as `codegen_emit_diagonal_scan_ptx` returns them. A forked scan (`slots_given` and `slots_held` past
/// zero, `WalkSlots`) walks each row's documents in place in one span: its `state` the given states `[B, given, N,
/// C]`, its forks table `[B, T, 2]` S32 after the starts, its held states the forward's result and the backward's
/// operand after the given ones, the backward returning the given states' gradient in `dstate`'s place and the held
/// ones' last.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    channels,
    states,
    *,
    io_dtype="bf16",
    gate_dtype=None,
    rows_dtype=None,
    biased=false,
    has_starts=false,
    backward=false,
    uses_pdl=false,
    span_tokens=0,
    sm_count=0,
    slots_given=0,
    slots_held=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_selective_scan_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    states: u32,
    io_dtype: &str,
    gate_dtype: Option<&str>,
    rows_dtype: Option<&str>,
    biased: bool,
    has_starts: bool,
    backward: bool,
    uses_pdl: bool,
    span_tokens: u32,
    sm_count: u32,
    slots_given: u32,
    slots_held: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let walk = WalkCall { target_sm, batch, seq_len, channels, io_dtype, gate_dtype, has_starts, uses_pdl, span_tokens };
    let shape = WalkShape::Selective { states, rows_dtype, biased, slots_given, slots_held };
    channel_walk_to_py(py, walk.spec(shape)?, backward, sm_count, "selective scan")
}

/// Plans a channel walk's launches without emitting them: its stages and composite bindings, its scratch and its
/// layout as `codegen_emit_diagonal_scan_ptx` and `codegen_emit_selective_scan_ptx` return them, no kernel, the
/// plan XLA's lowering makes of the composite (`codegen_plan_xla_composite`); a `ValueError` where it refuses the
/// call. The diagonal recurrence's where `states` is zero (its decays a group of `gate_group` channels each),
/// Mamba's selective scan's of `states` states a channel past it (forked where `slots_given` or `slots_held` is).
/// With `wkv4`, keys and values take the two token dtypes and the checkpoint stride is the turn.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    channels,
    *,
    states=0,
    wkv4=false,
    io_dtype="bf16",
    gate_dtype=None,
    rows_dtype=None,
    gate_group=1,
    biased=false,
    has_starts=false,
    backward=false,
    uses_pdl=false,
    span_tokens=0,
    sm_count=0,
    smem_per_block_optin=0,
    slots_given=0,
    slots_held=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_channel_walk<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    channels: u32,
    states: u32,
    wkv4: bool,
    io_dtype: &str,
    gate_dtype: Option<&str>,
    rows_dtype: Option<&str>,
    gate_group: u32,
    biased: bool,
    has_starts: bool,
    backward: bool,
    uses_pdl: bool,
    span_tokens: u32,
    sm_count: u32,
    smem_per_block_optin: u32,
    slots_given: u32,
    slots_held: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let walk = WalkCall { target_sm, batch, seq_len, channels, io_dtype, gate_dtype, has_starts, uses_pdl, span_tokens };
    let shape = if wkv4 {
        if states != 0 || gate_group != 1 || biased || rows_dtype.is_some() || slots_given != 0 || slots_held != 0 {
            return Err(val_err("a WKV4 walk has one key and value per channel and no selective operands"));
        }
        WalkShape::Wkv4
    } else if states == 0 {
        WalkShape::Diagonal { gate_group }
    } else {
        WalkShape::Selective { states, rows_dtype, biased, slots_given, slots_held }
    };
    let spec = walk.spec(shape)?;
    let facts = rime_xla::device_facts(spec.target_sm, smem_per_block_optin, sm_count).map_err(val_err)?;
    // The planner's verdict, a refusal its reason, as the launch planners give theirs: no exception for a
    // call it declines.
    match plan_channel_walk_with_facts(spec, facts, backward) {
        Ok(planned) => {
            let d = walk_to_py(py, &planned, |_, _| Ok(()))?;
            d.set_item("admitted", true)?;
            d.set_item("reason", py.None())?;
            Ok(d)
        }
        Err(reason) => {
            let d = PyDict::new(py);
            d.set_item("admitted", false)?;
            d.set_item("reason", format!("channel walk plan rejected: {reason:?}"))?;
            d.set_item("launches", PyList::empty(py))?;
            d.set_item("scratch", PyList::empty(py))?;
            let layout = PyDict::new(py);
            for name in ["threads", "vec", "blocks", "tokens", "spans", "turn"] {
                layout.set_item(name, 0u32)?;
            }
            d.set_item("layout", layout)?;
            Ok(d)
        }
    }
}

/// Emits forked/checkpointed state-pool single-step recurrent decode (`RecurrentStepPool`) with
/// `src_slots`/`dst_slots` slot indirection and coalesced `LDG.E.128` state accesses.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    num_heads,
    key_dim,
    value_dim,
    *,
    io_dtype="bf16",
    decay="per_head",
    delta_rule=true,
    has_skip=false,
    accurate=false,
    uses_pdl=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_recurrence_step_pool_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    io_dtype: &str,
    decay: &str,
    delta_rule: bool,
    has_skip: bool,
    accurate: bool,
    uses_pdl: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let io = parse_io_dtype(io_dtype)?;
    let spec = RecurrenceStepSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io,
        req: RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStepPool,
            dtype: io.to_mma_dtype(),
            decay: parse_decay_kind_str(decay)?,
            delta_rule,
            batch,
            seq_len: 1,
            num_heads,
            key_dim,
            value_dim,
            conv_width: 0,
            has_skip,
            has_state_in: true,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate,
            uses_pdl,
            requested_chunk_size: 0,
            requested_value_block: 0,
        },
        has_active: false,
    };
    let generated = emit_recurrence_step_pool_ptx(spec)
        .map_err(|err| emit_err("recurrence step_pool", err))?;
    kernel_to_py(py, &generated)
}

/// A chunked launch's key heads as Python names them: None, the value heads'; a count of none is no heads.
fn key_heads_of(key_heads: Option<u32>, num_heads: u32) -> PyResult<u32> {
    match key_heads {
        None => Ok(num_heads),
        Some(0) => Err(val_err("key_heads names no heads: pass None for the value heads' own")),
        Some(heads) => Ok(heads),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_recurrence_plan_request(
    kind: RecurrenceKernelKind,
    io: ReductionIoDType,
    whole: bool,
    decay: &str,
    delta_rule: bool,
    (batch, seq_len, num_heads, key_dim, value_dim): (u32, u32, u32, u32, u32),
    (has_skip, has_state_in, has_state_out, accurate, uses_pdl): (bool, bool, bool, bool, bool),
    (requested_chunk_size, requested_value_block): (u32, u32),
) -> PyResult<RecurrencePlanRequest> {
    Ok(RecurrencePlanRequest {
        kind,
        dtype: if whole { MmaDType::Tf32 } else { io.to_mma_dtype() },
        decay: parse_decay_kind_str(decay)?,
        delta_rule, batch, seq_len, num_heads, key_dim, value_dim,
        conv_width: 0, has_skip, has_state_in, has_state_out,
        has_silu: false, has_bias: false, accurate, uses_pdl,
        requested_chunk_size, requested_value_block,
    })
}

/// Emits chunked GDN/KDA/SSD backward kernel (`stage="dq_dh"` reverse-chunk state adjoint carry,
/// or `stage="wy_key"` parallel per-chunk `vq=128` held-sum + WY/key backward) over the layer's
/// `[batch, seq_len, heads, dim]` operands, `num_heads` the values' and `key_heads` the keys' (each read by
/// `num_heads / key_heads` value heads; None, the values'), every gradient a value head's; `chunks` a packed
/// row's chunk table's chunks (its last operand, `int32 [batch, chunks, 4]`), zero its tokens in turn.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    num_heads,
    key_dim,
    value_dim,
    *,
    stage="wy_key",
    io_dtype="bf16",
    decay="per_head",
    delta_rule=true,
    has_state_out=false,
    accurate=false,
    uses_pdl=false,
    requested_chunk_size=0,
    requested_value_block=0,
    key_heads=None,
    chunks=0,
    slots_given=0,
    slots_held=0,
    slots_entries=0,
    slots_turns=0,
    score_tape=false,
    key_tape=false,
    query_tape=false,
    wide=false,
    step_decay=false,
    whole=false,
    step_exponents=false,
    gated=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_recurrence_chunk_bwd_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    stage: &str,
    io_dtype: &str,
    decay: &str,
    delta_rule: bool,
    has_state_out: bool,
    accurate: bool,
    uses_pdl: bool,
    requested_chunk_size: u32,
    requested_value_block: u32,
    key_heads: Option<u32>,
    chunks: u32,
    slots_given: u32,
    slots_held: u32,
    slots_entries: u32,
    slots_turns: u32,
    score_tape: bool,
    key_tape: bool,
    query_tape: bool,
    wide: bool,
    step_decay: bool,
    whole: bool,
    step_exponents: bool,
    gated: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let io = parse_io_dtype(io_dtype)?;
    let is_wy_key = match stage {
        "wy_key" | "chunk_bwd_wy_key" => true,
        "dq_dh" | "chunk_bwd_dq_dh" => false,
        other => return Err(val_err(format!("unknown chunk_bwd stage {other:?}"))),
    };
    let spec = ChunkRecurrenceBwdSpec {
        requested_key_heads: key_heads_of(key_heads, num_heads)?,
        requested_chunks: chunks,
        slots: ChunkSlots { entries: slots_entries, turns: slots_turns, ..ChunkSlots::of(slots_given, slots_held) },
        gated,
        score_tape,
        key_tape,
        query_tape,
        wide,
        step_decay,
        step_exponents,
        ..ChunkRecurrenceBwdSpec::plain(
            parse_target_sm(target_sm)?,
            io,
            build_recurrence_plan_request(
                if is_wy_key { RecurrenceKernelKind::ChunkBwdWyKey } else { RecurrenceKernelKind::ChunkBwdDqDh },
                io, whole, decay, delta_rule, (batch, seq_len, num_heads, key_dim, value_dim),
                (false, false, has_state_out, accurate, uses_pdl),
                (requested_chunk_size, requested_value_block),
            )?,
        )
    };
    let generated = if is_wy_key {
        emit_recurrence_chunk_bwd_wy_key_ptx(spec)
    } else {
        emit_recurrence_chunk_bwd_dq_dh_ptx(spec)
    }
    .map_err(|err| emit_err("recurrence chunk_bwd", err))?;
    kernel_to_py(py, &generated)
}

/// Emits a delta rule's chunked launch (`stage="wu"` the WY form, `"h"` the states with `V_new`, `"o"` the output,
/// `"wu_bwd"` the WY form's backward): its kernel, planned as `rime.recurrence_chunk_{stage}` plans it, its operands
/// `[batch, seq_len, heads, dim]`, `num_heads` the values' and `key_heads` the keys' (each read by `num_heads /
/// key_heads` value heads; None, the values'); `chunks` a packed row's chunk table's chunks (its last operand,
/// `int32 [batch, chunks, 4]`), zero its tokens in turn. A state walk's independent documents
/// enter given memories only, storing into the held slot of their final chunk.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    batch,
    seq_len,
    num_heads,
    key_dim,
    value_dim,
    *,
    stage="wu",
    io_dtype="bf16",
    decay="per_head",
    has_state_in=false,
    has_state_out=false,
    accurate=false,
    uses_pdl=false,
    requested_chunk_size=0,
    requested_value_block=0,
    key_heads=None,
    chunks=0,
    reads=false,
    slots_given=0,
    slots_held=0,
    slots_entries=0,
    slots_turns=0,
    independent=false,
    token_tape=false,
    score_tape=false,
    key_tape=false,
    query_tape=false,
    tapes_only=false,
    step_decay=false,
    whole=false,
    step_exponents=false,
    delta_rule=true,
    gated=false,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_recurrence_chunk_fwd_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    key_dim: u32,
    value_dim: u32,
    stage: &str,
    io_dtype: &str,
    decay: &str,
    has_state_in: bool,
    has_state_out: bool,
    accurate: bool,
    uses_pdl: bool,
    requested_chunk_size: u32,
    requested_value_block: u32,
    key_heads: Option<u32>,
    chunks: u32,
    reads: bool,
    slots_given: u32,
    slots_held: u32,
    slots_entries: u32,
    slots_turns: u32,
    independent: bool,
    token_tape: bool,
    score_tape: bool,
    key_tape: bool,
    query_tape: bool,
    tapes_only: bool,
    step_decay: bool,
    whole: bool,
    step_exponents: bool,
    delta_rule: bool,
    gated: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let io = parse_io_dtype(io_dtype)?;
    let kind = match stage {
        "wu" | "wu_bwd" => RecurrenceKernelKind::ChunkIntra,
        "h" => RecurrenceKernelKind::ChunkState,
        "o" => RecurrenceKernelKind::ChunkOutput,
        other => return Err(val_err(format!("unknown chunked forward stage {other:?}"))),
    };
    let spec = ChunkRecurrenceBwdSpec {
        requested_key_heads: key_heads_of(key_heads, num_heads)?,
        requested_chunks: chunks,
        reads,
        slots: ChunkSlots { given: slots_given, held: slots_held, entries: slots_entries, turns: slots_turns, independent },
        gated,
        token_tape,
        score_tape,
        key_tape,
        query_tape,
        tapes_only,
        step_decay,
        step_exponents,
        ..ChunkRecurrenceBwdSpec::plain(
            parse_target_sm(target_sm)?,
            io,
            build_recurrence_plan_request(
                kind, io, whole, decay, delta_rule, (batch, seq_len, num_heads, key_dim, value_dim),
                (false, has_state_in, has_state_out, accurate, uses_pdl),
                (requested_chunk_size, requested_value_block),
            )?,
        )
    };
    let generated = match stage {
        "h" => emit_recurrence_chunk_fwd_h_ptx(spec),
        "o" => emit_recurrence_chunk_fwd_o_ptx(spec),
        "wu_bwd" => emit_recurrence_chunk_wu_bwd_ptx(spec),
        _ => emit_recurrence_chunk_fwd_wu_ptx(spec),
    }
    .map_err(|err| emit_err("recurrence chunk_fwd", err))?;
    kernel_to_py(py, &generated)
}

fn parse_unary_row_chain_op(name: &str) -> Option<RowChainOp> {
    match name {
        "silu" => Some(RowChainOp::Silu),
        "sigmoid" => Some(RowChainOp::Sigmoid),
        "gelu" => Some(RowChainOp::Gelu),
        "tanh" => Some(RowChainOp::Tanh),
        "relu_sq" => Some(RowChainOp::ReluSq),
        "neg" => Some(RowChainOp::Neg),
        "abs" => Some(RowChainOp::Abs),
        "exp2" => Some(RowChainOp::Exp2),
        "cast_round_io" => Some(RowChainOp::CastRoundIo),
        "pre_sub_red" => Some(RowChainOp::PreSubRed),
        "pre_div_red" => Some(RowChainOp::PreDivRed),
        _ => None,
    }
}

fn parse_row_chain_op(item: &Bound<'_, PyAny>) -> PyResult<RowChainOp> {
    if let Ok(s) = item.extract::<String>() {
        return parse_unary_row_chain_op(s.as_str())
            .ok_or_else(|| val_err(format!("unknown RowChainOp {s:?}")));
    }
    let mapping = item
        .downcast::<PyMapping>()
        .map_err(|_| val_err("RowChainOp must be str or Mapping"))?;
    let op_name: String = mapping
        .get_item("op")
        .map_err(|_| val_err("RowChainOp mapping missing 'op'"))?
        .extract()?;
    if let Some(op) = parse_unary_row_chain_op(op_name.as_str()) {
        return Ok(op);
    }
    match op_name.as_str() {
        "add_side" => Ok(RowChainOp::AddSide(
            mapping.get_item("index").map_err(|_| val_err("missing 'index'"))?.extract()?,
        )),
        "sub_side" => Ok(RowChainOp::SubSide(
            mapping.get_item("index").map_err(|_| val_err("missing 'index'"))?.extract()?,
        )),
        "mul_side" => Ok(RowChainOp::MulSide(
            mapping.get_item("index").map_err(|_| val_err("missing 'index'"))?.extract()?,
        )),
        "scale_const" => {
            let v: f32 = mapping
                .get_item("value")
                .map_err(|_| val_err("missing 'value'"))?
                .extract()?;
            Ok(RowChainOp::ScaleConst(v.to_bits()))
        }
        "bias_const" => {
            let v: f32 = mapping
                .get_item("value")
                .map_err(|_| val_err("missing 'value'"))?
                .extract()?;
            Ok(RowChainOp::BiasConst(v.to_bits()))
        }
        "clamp" => {
            let lo: f32 = mapping
                .get_item("lo")
                .map_err(|_| val_err("missing 'lo'"))?
                .extract()?;
            let hi: f32 = mapping
                .get_item("hi")
                .map_err(|_| val_err("missing 'hi'"))?
                .extract()?;
            Ok(RowChainOp::Clamp { lo_bits: lo.to_bits(), hi_bits: hi.to_bits() })
        }
        "tee_aux_out" => Ok(RowChainOp::TeeAuxOut(
            mapping.get_item("index").map_err(|_| val_err("missing 'index'"))?.extract()?,
        )),
        other => Err(val_err(format!("unknown RowChainOp {other:?}"))),
    }
}

fn parse_row_chain_ops_seq(
    label: &str,
    seq: Option<&Bound<'_, PySequence>>,
) -> PyResult<Vec<RowChainOp>> {
    let mut ops = Vec::new();
    if let Some(s) = seq {
        if s.is_instance_of::<PyString>() || s.is_instance_of::<PyBytes>() {
            return Err(val_err(format!("{label} must be a sequence of ops, not str/bytes")));
        }
        let n = s.len()?;
        ops.reserve(n);
        for i in 0..n {
            ops.push(parse_row_chain_op(&s.get_item(i)?)?);
        }
    }
    Ok(ops)
}

/// Emits a generic composable fused pointwise + row-reduction chain kernel (`rows/chain.rs`).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    *,
    io_dtype="bf16",
    out_dtype=None,
    reduce="none",
    has_weight=None,
    has_bias=false,
    weight_offset=false,
    num_sides=0,
    num_aux_outs=0,
    eps=1e-6,
    accurate=false,
    uses_pdl=false,
    threads_per_block=0,
    row_width_hint=1024,
    pre_ops=None,
    post_ops=None,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_row_chain_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    io_dtype: &str,
    out_dtype: Option<&str>,
    reduce: &str,
    has_weight: Option<bool>,
    has_bias: bool,
    weight_offset: bool,
    num_sides: u32,
    num_aux_outs: u32,
    eps: f32,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
    pre_ops: Option<&Bound<'_, PySequence>>,
    post_ops: Option<&Bound<'_, PySequence>>,
) -> PyResult<Bound<'py, PyDict>> {
    let io = parse_io_dtype(io_dtype)?;
    let out = match out_dtype {
        Some(s) => parse_io_dtype(s)?,
        None => io,
    };
    let red = match reduce {
        "none" | "sum" | "max" | "mean" | "softmax" => {
            if has_weight == Some(true) || has_bias || weight_offset {
                return Err(val_err(format!(
                    "has_weight/has_bias/weight_offset are unsupported for reduce={reduce:?}"
                )));
            }
            match reduce {
                "none" => RowChainReduce::None,
                "sum" => RowChainReduce::Sum,
                "max" => RowChainReduce::Max,
                "mean" => RowChainReduce::Mean,
                _ => RowChainReduce::Softmax,
            }
        }
        "rmsnorm" => {
            if has_bias {
                return Err(val_err("has_bias is unsupported for reduce=\"rmsnorm\""));
            }
            let hw = has_weight.unwrap_or(true);
            if weight_offset && !hw {
                return Err(val_err("weight_offset requires has_weight=True for rmsnorm"));
            }
            RowChainReduce::RmsNorm { has_weight: hw, weight_offset }
        }
        "layernorm" => {
            if weight_offset {
                return Err(val_err("weight_offset is unsupported for reduce=\"layernorm\""));
            }
            RowChainReduce::LayerNorm { has_weight: has_weight.unwrap_or(true), has_bias }
        }
        other => return Err(val_err(format!("unknown RowChainReduce {other:?}"))),
    };
    let pre = parse_row_chain_ops_seq("pre_ops", pre_ops)?;
    let post = parse_row_chain_ops_seq("post_ops", post_ops)?;
    let spec = RowChainSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: io,
        out_dtype: out,
        reduce: red,
        num_sides,
        num_aux_outs,
        eps_bits: eps.to_bits(),
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    };
    let generated = emit_row_chain_ptx(spec, &pre, &post)
        .map_err(|err| emit_err("row chain", err))?;
    kernel_to_py(py, &generated)
}

/// Emits high-occupancy streaming Top-K logit masking (`top_k_mask`, deterministic lowest-index ties).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    top_k,
    *,
    io_dtype="bf16",
    emit_indices=false,
    emit_values=false,
    has_keep=false,
    mask_output=false,
    uses_pdl=false,
    threads_per_block=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_top_k_mask_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    top_k: u32,
    io_dtype: &str,
    emit_indices: bool,
    emit_values: bool,
    has_keep: bool,
    mask_output: bool,
    uses_pdl: bool,
    threads_per_block: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = TopKMaskSpec {
        target_sm: parse_target_sm(target_sm)?,
        io_dtype: parse_io_dtype(io_dtype)?,
        top_k,
        emit_indices,
        emit_values,
        has_keep,
        mask_output,
        uses_pdl,
        threads_per_block,
    };
    let generated = emit_top_k_mask_ptx(spec)
        .map_err(|err| emit_err("top_k_mask", err))?;
    kernel_to_py(py, &generated)
}

/// Emits high-occupancy 2-level hierarchical chunked prefix scan (`add`/`mul`/`logsumexp`/`affine`).
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    *,
    op="add",
    exclusive=false,
    reverse=false,
    emit_chunk_totals=false,
    has_carry_in=false,
    uses_pdl=false,
    threads_per_block=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_chunked_prefix_scan_ptx<'py>(
    py: Python<'py>,
    target_sm: &str,
    op: &str,
    exclusive: bool,
    reverse: bool,
    emit_chunk_totals: bool,
    has_carry_in: bool,
    uses_pdl: bool,
    threads_per_block: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_op = match op {
        "add" => PrefixScanOp::Add,
        "mul" => PrefixScanOp::Mul,
        "logsumexp" | "lse" => PrefixScanOp::LogSumExp,
        "affine" => PrefixScanOp::Affine,
        other => return Err(val_err(format!("unknown PrefixScanOp {other:?}"))),
    };
    let spec = ChunkedPrefixScanSpec {
        target_sm: parse_target_sm(target_sm)?,
        op: parsed_op,
        exclusive,
        reverse,
        emit_chunk_totals,
        has_carry_in,
        uses_pdl,
        threads_per_block,
    };
    let generated = emit_chunked_prefix_scan_ptx(spec)
        .map_err(|err| emit_err("chunked prefix scan", err))?;
    kernel_to_py(py, &generated)
}

fn parse_xla_dtype(tag: &str) -> PyResult<XlaDtype> {
    XlaDtype::from_tag(tag)
        .ok_or_else(|| val_err(format!("unknown XLA composite dtype {tag:?}")))
}

fn parse_xla_tensor_desc(item: &Bound<'_, PyAny>) -> PyResult<XlaTensorDesc> {
    if let Ok((dt, dims)) = item.extract::<(String, Vec<u64>)>() {
        return Ok(XlaTensorDesc {
            dtype: parse_xla_dtype(&dt)?,
            dims,
            minor_to_major: Vec::new(),
        });
    }
    if item.hasattr("dtype")? && item.hasattr("shape")? {
        let dt_str = item.getattr("dtype")?.str()?.to_string_lossy().into_owned();
        let dims = item.getattr("shape")?.extract::<Vec<u64>>()?;
        return Ok(XlaTensorDesc {
            dtype: parse_xla_dtype(&dt_str)?,
            dims,
            minor_to_major: Vec::new(),
        });
    }
    Err(val_err(
        "XLA composite tensor descriptor must be a (dtype, shape) tuple or an object with .dtype and .shape",
    ))
}

/// Returns the single Rust-owned typed schema of every `stablehlo.composite` lowered by `rime-xla`
/// (composite names, version, owning family, typed attribute defaults/enums, dtype tags, and
/// operand/result slot metadata).
#[pyfunction]
fn xla_composite_schema<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let root = PyDict::new(py);
    root.set_item("version", COMPOSITE_VERSION)?;
    root.set_item("abi_version", RIME_XLA_ABI_VERSION)?;
    root.set_item("custom_call_target", RIME_XLA_CUSTOM_CALL_TARGET)?;
    let dtype_tags: Vec<&str> = WIRE_DTYPE_TAGS.iter().map(|&(t, _)| t).collect();
    root.set_item("dtype_tags", dtype_tags)?;
    root.set_item("io_dtype_tags", IO_DTYPE_TAGS)?;
    root.set_item("scan_default_threads", rime_ptx::codegen::rows::DEFAULT_SCAN_THREADS)?;
    root.set_item("scan_items_per_thread", rime_ptx::codegen::rows::SCAN_ITEMS_PER_THREAD)?;
    root.set_item("recurrence_dim_quantum", rime_ptx::codegen::recurrence::CHUNK_DIM_QUANTUM)?;
    root.set_item("dropout_domain", rime_ptx::codegen::attention::DROP_DOMAIN)?;
    root.set_item("dropout_threshold_scale", rime_ptx::codegen::attention::DROP_THRESHOLD_SCALE)?;
    let composites = PyDict::new(py);
    for schema in COMPOSITE_SCHEMAS {
        let entry = PyDict::new(py);
        entry.set_item("name", schema.name)?;
        entry.set_item("family", schema.family.as_str())?;
        entry.set_item("version", schema.version)?;
        let attrs = PyList::empty(py);
        for attr in schema.attrs {
            let ad = PyDict::new(py);
            ad.set_item("name", attr.name)?;
            ad.set_item("kind", attr.kind.as_str())?;
            ad.set_item("required", attr.required)?;
            match attr.default {
                None => ad.set_item("default", py.None())?,
                Some(XlaAttrDefault::Bool(v)) => ad.set_item("default", v)?,
                Some(XlaAttrDefault::I64(v)) => ad.set_item("default", v)?,
                Some(XlaAttrDefault::F64(v)) => ad.set_item("default", v)?,
                Some(XlaAttrDefault::Str(v)) => ad.set_item("default", v)?,
            }
            ad.set_item("allowed_values", attr.allowed_values)?;
            attrs.append(ad)?;
        }
        entry.set_item("attrs", attrs)?;
        let to_slots = |slots: &[rime_xla::schema::SlotSpec]| -> PyResult<Bound<'py, PyList>> {
            let list = PyList::empty(py);
            for slot in slots {
                let sd = PyDict::new(py);
                sd.set_item("name", slot.name)?;
                sd.set_item("optional", slot.optional)?;
                sd.set_item("variadic", slot.variadic)?;
                match slot.guard {
                    Some(g) => sd.set_item("guard", g)?,
                    None => sd.set_item("guard", py.None())?,
                }
                list.append(sd)?;
            }
            Ok(list)
        };
        entry.set_item("operands", to_slots(schema.operands)?)?;
        entry.set_item("results", to_slots(schema.results)?)?;
        composites.set_item(schema.name, entry)?;
    }
    root.set_item("composites", composites)?;
    Ok(root)
}

fn parse_xla_attr_value(key: &str, val: &Bound<'_, PyAny>) -> PyResult<XlaAttrValue> {
    if val.is_instance_of::<PyBool>() {
        return Ok(XlaAttrValue::Bool(val.extract::<bool>()?));
    }
    if val.is_instance_of::<PyInt>() {
        return Ok(XlaAttrValue::I64(val.extract::<i64>()?));
    }
    if val.is_instance_of::<PyFloat>() {
        return Ok(XlaAttrValue::F64(val.extract::<f64>()?));
    }
    if val.is_instance_of::<PyString>() {
        return Ok(XlaAttrValue::Str(val.extract::<String>()?));
    }
    if val.is_instance_of::<PyBytes>() {
        return Err(val_err(format!(
            "unsupported XLA composite attr value type bytes for {key:?}"
        )));
    }
    if let Ok(seq) = val.downcast::<PySequence>() {
        let len = seq.len()?;
        let mut xs = Vec::with_capacity(len);
        for i in 0..len {
            let item = seq.get_item(i)?;
            if item.is_instance_of::<PyBool>() || !item.is_instance_of::<PyInt>() {
                return Err(val_err(format!(
                    "XLA composite attr {key:?} sequence element {i} must be an integer"
                )));
            }
            xs.push(item.extract::<i64>()?);
        }
        return Ok(XlaAttrValue::I64List(xs));
    }
    Err(val_err(format!(
        "unsupported XLA composite attr value type for {key:?}"
    )))
}

#[allow(clippy::too_many_arguments)]
fn build_xla_plan_request(
    target_sm: &str,
    composite_name: &str,
    operands: &[Bound<'_, PyAny>],
    results: &[Bound<'_, PyAny>],
    attrs: Option<&Bound<'_, PyDict>>,
    composite_version: u32,
    has_inplace_accumulator: bool,
    sm_count: u32,
    smem_per_block_optin: u32,
    driver_ptx_major: u16,
    driver_ptx_minor: u16,
) -> PyResult<XlaRegionPlanRequest> {
    let sm = parse_target_sm(target_sm)?;
    let (sm_major, sm_minor) = sm
        .compute_capability()
        .ok_or_else(|| val_err(format!("unsupported CUDA target {target_sm:?}")))?;
    let facts = NvidiaTargetFacts::for_sm(sm).ok();
    let target = XlaDeviceTarget {
        sm_major: sm_major as u16,
        sm_minor: sm_minor as u16,
        arch_suffix: if sm.is_arch_accelerated() {
            XlaArchSuffix::Accelerated
        } else {
            XlaArchSuffix::Base
        },
        sm_count: if sm_count > 0 {
            sm_count
        } else {
            facts.map_or(0, |f| f.multiprocessors)
        },
        clock_mhz: 0,
        smem_per_block_optin: if smem_per_block_optin > 0 {
            smem_per_block_optin
        } else {
            facts.map_or(0, |f| f.max_smem_bytes)
        },
        l2_bytes: 0,
        driver_ptx_major,
        driver_ptx_minor,
    };
    let mut parsed_operands = Vec::with_capacity(operands.len());
    for item in operands {
        parsed_operands.push(parse_xla_tensor_desc(item)?);
    }
    let mut parsed_results = Vec::with_capacity(results.len());
    for item in results {
        parsed_results.push(parse_xla_tensor_desc(item)?);
    }
    let mut parsed_attrs = Vec::new();
    if let Some(dict) = attrs {
        for (k, v) in dict.iter() {
            let key = k.extract::<String>()?;
            if v.is_none() {
                continue;
            }
            let val = parse_xla_attr_value(&key, &v)?;
            parsed_attrs.push((key, val));
        }
    }
    Ok(XlaRegionPlanRequest {
        composite_name: composite_name.to_string(),
        composite_version,
        target,
        operands: parsed_operands,
        results: parsed_results,
        attrs: parsed_attrs,
        has_inplace_accumulator,
    })
}

fn map_xla_plan_error(err: rime_xla::XlaError) -> PyErr {
    match err {
        rime_xla::XlaError::InvalidContract { .. }
        | rime_xla::XlaError::Wire(_)
        | rime_xla::XlaError::UnsupportedLayout(_) => val_err(err.to_string()),
        rime_xla::XlaError::Verification(_)
        | rime_xla::XlaError::Ptx(_)
        | rime_xla::XlaError::UnsupportedLoops(_) => {
            pyo3::exceptions::PyRuntimeError::new_err(err.to_string())
        }
    }
}

fn output_dims_to_py<'py>(py: Python<'py>, dims: &XlaOutputDims) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for entry in dims {
        match entry {
            None => out.append(py.None())?,
            Some(axes) => {
                let ax_list = PyList::empty(py);
                for dim in axes {
                    match dim {
                        None => ax_list.append(py.None())?,
                        Some(pairs) => {
                            let pair_list = PyList::empty(py);
                            for &(op, ax) in pairs {
                                pair_list.append(PyList::new(py, [op, ax])?)?;
                            }
                            ax_list.append(pair_list)?;
                        }
                    }
                }
                out.append(ax_list)?;
            }
        }
    }
    Ok(out)
}

/// Emission-free trace-time query deriving Dew's `OUTPUT_DIMS` provenance directly from each
/// composite's planned `FormalKernelAbi::ret_specs` (local kernel arg/ret indices mapped back to
/// composite operand/result indices). Returns `None` if the composite declines on `target_sm` and
/// raises `ValueError` on malformed contracts.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    composite_name,
    operands,
    attrs=None,
    *,
    results=None,
    composite_version=1,
    has_inplace_accumulator=false,
    sm_count=0,
    smem_per_block_optin=0,
    driver_ptx_major=0,
    driver_ptx_minor=0,
))]
#[allow(clippy::too_many_arguments)]
fn xla_composite_output_dims<'py>(
    py: Python<'py>,
    target_sm: &str,
    composite_name: &str,
    operands: Vec<Bound<'py, PyAny>>,
    attrs: Option<&Bound<'py, PyDict>>,
    results: Option<Vec<Bound<'py, PyAny>>>,
    composite_version: u32,
    has_inplace_accumulator: bool,
    sm_count: u32,
    smem_per_block_optin: u32,
    driver_ptx_major: u16,
    driver_ptx_minor: u16,
) -> PyResult<Py<PyAny>> {
    let results_slice = results.unwrap_or_default();
    let req = build_xla_plan_request(
        target_sm,
        composite_name,
        &operands,
        &results_slice,
        attrs,
        composite_version,
        has_inplace_accumulator,
        sm_count,
        smem_per_block_optin,
        driver_ptx_major,
        driver_ptx_minor,
    )?;
    match plan_composite_output_dims(&req) {
        Ok(Some(dims)) => Ok(output_dims_to_py(py, &dims)?.into_any().unbind()),
        Ok(None) => Ok(py.None()),
        Err(err) => Err(map_xla_plan_error(err)),
    }
}

/// Emission-free XLA composite admission query backed by `rime_xla::plan::plan_region_standalone_with_output_dims`.
///
/// Admits plain dense products at trace time so emitted `rime.gemm` composites remain eligible for
/// post-emission fusion (`rms_split_fusion`, `boundary_fusion`, `b_parts=2`, saved RMS stats);
/// unfused plain dense products on reference-deferred targets are handed back to XLA in
/// `rime_xla::plan::plan_region` unless explicitly requested (`explicit=true`).
///
/// Accepts concrete shape descriptors either as `(dtype, dims)` tuples or objects with `.dtype`
/// and `.shape` attributes (such as `jax.ShapeDtypeStruct` or array values). Returns
/// `admitted=True` on `PlanOutcome::Accepted`, `admitted=False` strictly on
/// `PlanOutcome::Declined`, and raises `ValueError`/`RuntimeError` on contract or internal
/// failures so defects never disguise themselves as declines.
#[pyfunction]
#[pyo3(signature = (
    target_sm,
    composite_name,
    operands,
    results,
    attrs=None,
    *,
    composite_version=1,
    has_inplace_accumulator=false,
    sm_count=0,
    smem_per_block_optin=0,
    driver_ptx_major=0,
    driver_ptx_minor=0,
))]
#[allow(clippy::too_many_arguments)]
fn codegen_plan_xla_composite<'py>(
    py: Python<'py>,
    target_sm: &str,
    composite_name: &str,
    operands: Vec<Bound<'py, PyAny>>,
    results: Vec<Bound<'py, PyAny>>,
    attrs: Option<&Bound<'py, PyDict>>,
    composite_version: u32,
    has_inplace_accumulator: bool,
    sm_count: u32,
    smem_per_block_optin: u32,
    driver_ptx_major: u16,
    driver_ptx_minor: u16,
) -> PyResult<Bound<'py, PyDict>> {
    let req = build_xla_plan_request(
        target_sm,
        composite_name,
        &operands,
        &results,
        attrs,
        composite_version,
        has_inplace_accumulator,
        sm_count,
        smem_per_block_optin,
        driver_ptx_major,
        driver_ptx_minor,
    )?;
    let out = PyDict::new(py);
    let res = plan_region_standalone_with_output_dims(&req).map_err(map_xla_plan_error)?;
    out.set_item("seconds", res.plan_seconds().map_err(map_xla_plan_error)?)?;
    match res.outcome {
        PlanOutcome::Accepted(resp) => {
            out.set_item("admitted", true)?;
            out.set_item("reason", py.None())?;
            out.set_item("plan_digest", to_hex(&resp.plan_digest))?;
            out.set_item("custom_call_target", resp.custom_call_target)?;
            out.set_item("operand_layouts", resp.operand_layouts)?;
            out.set_item("result_layouts", resp.result_layouts)?;
            let aliases: Vec<(u32, u32)> = resp
                .output_aliases
                .iter()
                .map(|a| (a.result_index, a.operand_index))
                .collect();
            out.set_item("output_aliases", aliases)?;
            match res.output_dims {
                Some(dims) => out.set_item("output_dims", output_dims_to_py(py, &dims)?)?,
                None => out.set_item("output_dims", py.None())?,
            }
            out.set_item("splits", res.splits)?;
        }
        PlanOutcome::Declined(reason) | PlanOutcome::Reference(reason) => {
            out.set_item("admitted", false)?;
            out.set_item("reason", reason)?;
            out.set_item("plan_digest", py.None())?;
            out.set_item("custom_call_target", py.None())?;
            out.set_item("operand_layouts", Vec::<Vec<u32>>::new())?;
            out.set_item("result_layouts", Vec::<Vec<u32>>::new())?;
            out.set_item("output_aliases", Vec::<(u32, u32)>::new())?;
            out.set_item("output_dims", py.None())?;
            out.set_item("splits", py.None())?;
        }
    }
    Ok(out)
}

pub fn register_codegen(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RECURRENCE_CHUNK", rime_ptx::codegen::recurrence::RECURRENCE_CHUNK)?;
    m.add("CHUNK_TABLE_WORDS", rime_ptx::codegen::recurrence::CHUNK_TABLE_WORDS)?;
    m.add_function(wrap_pyfunction!(xla_composite_schema, m)?)?;
    m.add_function(wrap_pyfunction!(xla_composite_output_dims, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_xla_composite, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_gemm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_block_scale_tiles, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_gemm_launch, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_stage4_gemm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_grouped_gmm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_grouped_tgmm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_splitk_gemv_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_linear_ce_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_attention_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_attention_launch, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_flash_decode_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_recurrence_launch, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_recurrence_step_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_recurrence_step_staged, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_recurrence_step_staged_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_recurrence_step_pool_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_recurrence_chunk_bwd_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_recurrence_chunk_fwd_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_depthwise_conv1d_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_depthwise_conv1d_bwd_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_diagonal_scan_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_selective_scan_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_channel_walk, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_reduction_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_plan_row_launch, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_row_norm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_swiglu_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_mhc_collapsed_norm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_mhc_stream_mix_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_sinkhorn_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_mixed_sources_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_gated_read_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_block_quantize_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_router_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_gather_row_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_row_chain_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_row_map_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_top_k_mask_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_chunked_prefix_scan_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_derive_tma_2d, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_derive_tma_3d, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_legalize_nvidia, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_encode_param_bindings, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_encode_buffer_contracts, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_validate_generated_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_validate_stage4_launch, m)?)?;
    Ok(())
}
