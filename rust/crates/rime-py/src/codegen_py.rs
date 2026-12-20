//! PyO3 `abi3-py312` bindings for `rime-ptx::codegen` (Stage 4):
//! - Unified All-NVIDIA direct PTX emitters across `sm_80`/`sm_86`/`sm_89`, `sm_90a`,
//!   `sm_100a`/`sm_103a`, and `sm_120a` for GEMM, FlashAttention, Recurrence, and shared Reduction
//! - Pure-safe TMA 2D tiled descriptor derivation & validation (never exporting pointer-bound maps)
//! - Pure-safe NVIDIA ISA request legalizer

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use rime_canon::framing::to_hex;
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{
    compute_ptx_blake3, decode_formal_abi, encode_formal_abi, validate_stage4_launch_against_abi,
    verify_ptx_header_matches_abi,
};
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, emit_attention_ptx,
};
use rime_ptx::codegen::gemm::{GemmCodegenSpec, emit_gemm_ptx};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::{IsaRequest, legalize_nvidia_request};
use rime_ptx::codegen::recurrence::{
    DecayKind, RecurrenceCodegenSpec, RecurrenceStage, emit_recurrence_ptx,
};
use rime_ptx::codegen::reduction::{
    ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
};
use rime_ptx::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaDataType, TmaInterleave, TmaL2Promotion,
    TmaOobFill, TmaSwizzle, TmaTiledSpec, derive_tma_2d_plan_with_swizzle,
    derive_tma_3d_plan_with_swizzle, encode_buffer_contracts, encode_param_bindings,
};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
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
    let generated = emit_gemm_ptx(&spec).map_err(val_err)?;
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
) -> PyResult<Bound<'py, PyDict>> {
    let dir = match direction {
        "forward" | "fwd" => AttentionDirection::Forward,
        "backward" | "bwd" => AttentionDirection::BackwardDkvDq,
        other => return Err(val_err(format!("unknown AttentionDirection {other:?}"))),
    };
    let parsed_mask = match mask {
        "full" => AttentionMask::Full,
        "causal" => AttentionMask::Causal,
        "sliding_window" => {
            if window_size == 0 {
                return Err(val_err("sliding_window mask requires window_size >= 1"));
            }
            AttentionMask::SlidingWindow { window_size }
        }
        other => return Err(val_err(format!("unknown AttentionMask {other:?}"))),
    };
    let spec = AttentionCodegenSpec {
        symbol,
        target_sm: parse_target_sm(target_sm)?,
        direction: dir,
        dtype: parse_mma_dtype(dtype)?,
        block_q,
        block_kv,
        head_dim,
        stages,
        cluster_ctas,
        allow_nonportable_cluster,
        uses_cta_group_2,
        uses_pdl,
        mask: parsed_mask,
        softcap,
        gqa_ratio,
        swizzle: parse_swizzle(swizzle)?,
    };
    let generated = emit_attention_ptx(&spec).map_err(val_err)?;
    kernel_to_py(py, &generated)
}

#[pyfunction]
#[pyo3(signature = (
    symbol,
    target_sm,
    stage="inter_chunk_state",
    decay="per_head",
    delta_rule=true,
    dtype="bf16",
    chunk_size=64,
    key_dim=64,
    value_block=64,
    stages=2,
    uses_pdl=false,
    swizzle="b128",
))]
#[allow(clippy::too_many_arguments)]
fn codegen_emit_recurrence_ptx<'py>(
    py: Python<'py>,
    symbol: String,
    target_sm: &str,
    stage: &str,
    decay: &str,
    delta_rule: bool,
    dtype: &str,
    chunk_size: u32,
    key_dim: u32,
    value_block: u32,
    stages: u32,
    uses_pdl: bool,
    swizzle: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let st = match stage {
        "intra_chunk_solve" => RecurrenceStage::IntraChunkSolve,
        "inter_chunk_state" => RecurrenceStage::InterChunkState,
        "chunk_output" => RecurrenceStage::ChunkOutput,
        other => return Err(val_err(format!("unknown RecurrenceStage {other:?}"))),
    };
    let dec = match decay {
        "none" => DecayKind::None,
        "per_head" => DecayKind::PerHead,
        "per_key_dim" => DecayKind::PerKeyDim,
        other => return Err(val_err(format!("unknown DecayKind {other:?}"))),
    };
    let spec = RecurrenceCodegenSpec {
        symbol,
        target_sm: parse_target_sm(target_sm)?,
        stage: st,
        decay: dec,
        delta_rule,
        dtype: parse_mma_dtype(dtype)?,
        chunk_size,
        key_dim,
        value_block,
        stages,
        uses_pdl,
        swizzle: parse_swizzle(swizzle)?,
    };
    let generated = emit_recurrence_ptx(&spec).map_err(val_err)?;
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
        .map_err(|err| val_err(format!("reduction codegen rejected: {err:?}")))?;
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
        "f4e2m1" | "f4e2m1fn" | "float4_e2m1fn" | "nvfp4" | "mxfp4" => Ok(BufferDType::F4E2M1Fn),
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
        if dims_vec.len() > 4 {
            return Err(val_err(format!(
                "buffer contract rank {} exceeds max 4",
                dims_vec.len()
            )));
        }
        let mut dims = [0u64; 4];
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

pub fn register_codegen(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(codegen_emit_gemm_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_attention_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_recurrence_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_emit_reduction_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_derive_tma_2d, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_derive_tma_3d, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_legalize_nvidia, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_encode_param_bindings, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_encode_buffer_contracts, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_validate_generated_ptx, m)?)?;
    m.add_function(wrap_pyfunction!(codegen_validate_stage4_launch, m)?)?;
    Ok(())
}
