//! Stage 4 composite planner and compiler for quantized projections and gated projection chains
//! (`rime.proj_fwd` / `rime.proj_bwd`, `#![forbid(unsafe_code)]`).
//!
//! Single composite pair covering all quantized projection recipes (`blockwise_fp8`, `mxfp8`,
//! `nvfp4`) across both single projections (`form = "single"`, `banks ∈ {1, 2}`) and gated MLP
//! chains (`form = "gated_chain"`), dense (`grouped = false`) and grouped MoE (`grouped = true`,
//! half-open `group_offsets: s32[G+1]`), with selective live cotangent flags (`want_dx`, `want_dw`,
//! `want_dw_up`, `want_dw_down`) so unrequested gradients form zero launches.
//!
//! Composes existing Stage 4 `block_quantize`, `row_map`, `gemm`, `grouped_gmm`, and `grouped_tgmm`
//! kernels through [`Stage4SlotPlan`] / [`LaunchSlot`] with zero duplicated PTX emitters:
//! - Forward (`rime.proj_fwd`) writes quantized codes/scales into `saved` `Result` slots and feeds
//!   them to the product launches via `Result`-backed `TmaInput` (`is_result: true`), compatible with
//!   both XLA ABI v6 and standalone `rime-pjrt`.
//! - Backward (`rime.proj_bwd`) supports both `quantized_cotangent = true` (graph-edge pre-quantized
//!   cotangents compatible with XLA ABI v6 on Hopper/Blackwell) and `quantized_cotangent = false`
//!   (bundled raw `dY` quantization + activation pullback + products using typed `Scratch` TMA in
//!   standalone `rime-pjrt`).

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest,
};
use rime_ptx::codegen::hooks::{
    Axis, Binary, Builder, Compare, Dtype as HookDtype, Index, Program, Unary,
};
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeOptions, BlockQuantizeSpec, RowMapOut, RowMapSpec,
    emit_block_quantize_ptx_with_options, emit_row_map_ptx_with_facts,
    plan_block_quantize_with_options, plan_row_map_with_facts,
};

use crate::compile::{CompiledKernel, LaunchSlot};
use crate::plan::PlanResult;
use crate::stage4_bridge::{
    AttrMap, Stage4SlotInput, Stage4SlotPlan, check_compile_target, check_plan_target,
    device_facts, emission_failure, emit_reason, finalize_stage4_compile_slots,
    finalize_stage4_plan_slots, pack_flags_u16, positive_u32_dim, read_plan_header,
    row_major_layout, wire_dtype_to_io_dtype, wire_enum, write_plan_header, write_wire,
};
use crate::stage4_gemm::Stage4GemmPlan;
use crate::stage4_rows::BlockQuantizePlanOpts;
use crate::wire::{
    CompileKernelRequest, Dtype, RegionPlanRequest, ScratchBufferSpec, ScratchZeroRegion,
    TensorDesc,
};
use crate::XlaError;

/// Binary magic header for serialized Stage 4 quantized-projection plans (`"RXP4"`).
pub const MAGIC_STAGE4_PROJ_PLAN: &[u8; 4] = b"RXP4";

pub use crate::schema::{COMPOSITE_PROJ_BWD, COMPOSITE_PROJ_FWD};

pub fn is_stage4_proj_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::Proj)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjDirection {
    Fwd,
    Bwd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjRecipe {
    BlockwiseFp8,
    MxFp8,
    NvFp4,
}

impl ProjRecipe {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "blockwise_fp8" => Ok(Self::BlockwiseFp8),
            "mxfp8" => Ok(Self::MxFp8),
            "nvfp4" => Ok(Self::NvFp4),
            other => Err(format!("unsupported proj recipe {other:?}")),
        }
    }

    pub const fn arithmetic(self) -> &'static str {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => "fp8",
            Self::NvFp4 => "nvfp4",
        }
    }

    const fn bq_format(self) -> BlockQuantFormat {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => BlockQuantFormat::MxFp8,
            Self::NvFp4 => BlockQuantFormat::NvFp4,
        }
    }

    const fn gemm_scale_mode(self) -> rime_ptx::codegen::gemm::GemmScaleMode {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => {
                rime_ptx::codegen::gemm::GemmScaleMode::BlockScaledMxFp8
            }
            Self::NvFp4 => rime_ptx::codegen::gemm::GemmScaleMode::BlockScaledNvFp4,
        }
    }

    const fn gemm_mma_dtype(self) -> MmaDType {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => MmaDType::F8E4M3,
            Self::NvFp4 => MmaDType::NvFp4,
        }
    }

    const fn code_dtype(self) -> Dtype {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => Dtype::F8E4M3Fn,
            Self::NvFp4 => Dtype::U8,
        }
    }

    const fn scale_dtype(self) -> Dtype {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => Dtype::F8E8M0Fnu,
            Self::NvFp4 => Dtype::F8E4M3Fn,
        }
    }

    const fn act_scale_group_blocks(self) -> u32 {
        match self {
            Self::BlockwiseFp8 => 4,
            Self::MxFp8 | Self::NvFp4 => 1,
        }
    }

    /// Elements per tiled 4-block scale group along the contraction axis (`128` for FP8, `64` for FP4).
    const fn scale_tile_along(self) -> u64 {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => 128,
            Self::NvFp4 => 64,
        }
    }

    const fn pack_div(self) -> u64 {
        match self {
            Self::BlockwiseFp8 | Self::MxFp8 => 1,
            Self::NvFp4 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjForm {
    Single,
    GatedChain,
}

impl ProjForm {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "single" => Ok(Self::Single),
            "gated_chain" => Ok(Self::GatedChain),
            other => Err(format!("unsupported proj form {other:?}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjActivation {
    Swiglu,
    Geglu,
    ReluSqGlu,
}

impl ProjActivation {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "swiglu" => Ok(Self::Swiglu),
            "geglu" => Ok(Self::Geglu),
            "relu_sq_glu" | "relusq_glu" => Ok(Self::ReluSqGlu),
            other => Err(format!("unsupported proj activation {other:?}")),
        }
    }
}

wire_enum!(ProjDirection, "ProjDirection" => {
    0 => ProjDirection::Fwd,
    1 => ProjDirection::Bwd,
});
wire_enum!(ProjRecipe, "ProjRecipe" => {
    0 => ProjRecipe::BlockwiseFp8,
    1 => ProjRecipe::MxFp8,
    2 => ProjRecipe::NvFp4,
});
wire_enum!(ProjForm, "ProjForm" => {
    0 => ProjForm::Single,
    1 => ProjForm::GatedChain,
});
wire_enum!(ProjActivation, "ProjActivation" => {
    0 => ProjActivation::Swiglu,
    1 => ProjActivation::Geglu,
    2 => ProjActivation::ReluSqGlu,
});

fn parse_io_dtype(s: &str) -> Result<ReductionIoDType, String> {
    match s {
        "bf16" | "bfloat16" => Ok(ReductionIoDType::Bf16),
        "f16" | "float16" => Ok(ReductionIoDType::F16),
        "f32" | "float32" => Ok(ReductionIoDType::F32),
        other => Err(format!("unsupported proj dtype {other:?}")),
    }
}

const fn io_to_wire_dtype(dt: ReductionIoDType) -> Dtype {
    match dt {
        ReductionIoDType::Bf16 => Dtype::Bf16,
        ReductionIoDType::F16 => Dtype::F16,
        ReductionIoDType::F32 => Dtype::F32,
    }
}

const fn io_to_gemm_out(dt: ReductionIoDType) -> GemmOutputDType {
    match dt {
        ReductionIoDType::Bf16 => GemmOutputDType::Bf16,
        ReductionIoDType::F16 => GemmOutputDType::F16,
        ReductionIoDType::F32 => GemmOutputDType::F32,
    }
}

const fn io_to_hook_dtype(dt: ReductionIoDType) -> HookDtype {
    match dt {
        ReductionIoDType::Bf16 => HookDtype::Bf16,
        ReductionIoDType::F16 => HookDtype::F16,
        ReductionIoDType::F32 => HookDtype::F32,
    }
}

/// Canonical 2-lane forward gated activation `Program` (`(gate, up) -> round(out_dt, round(out_dt, act(gate)) * up)`).
fn activation_fwd_program(act: ProjActivation, out_dtype: ReductionIoDType) -> Result<Program, String> {
    let dt = io_to_hook_dtype(out_dtype);
    let mut b = Builder::new(2);
    let g_in = b.lane(0).map_err(|e| e.to_string())?;
    let u_in = b.lane(1).map_err(|e| e.to_string())?;
    let g = if dt == HookDtype::F32 {
        g_in
    } else {
        b.round(dt, g_in).map_err(|e| e.to_string())?
    };
    let u = if dt == HookDtype::F32 {
        u_in
    } else {
        b.round(dt, u_in).map_err(|e| e.to_string())?
    };
    let act_f32 = match act {
        ProjActivation::Swiglu => b.unary(Unary::Silu, g).map_err(|e| e.to_string())?,
        ProjActivation::Geglu => b.unary(Unary::GeluTanh, g).map_err(|e| e.to_string())?,
        ProjActivation::ReluSqGlu => {
            let zero = b.constant(0.0).map_err(|e| e.to_string())?;
            let pos = b.binary(Binary::Max, g, zero).map_err(|e| e.to_string())?;
            b.binary(Binary::Mul, pos, pos).map_err(|e| e.to_string())?
        }
    };
    let act_r = if dt == HookDtype::F32 {
        act_f32
    } else {
        b.round(dt, act_f32).map_err(|e| e.to_string())?
    };
    let prod = b.binary(Binary::Mul, act_r, u).map_err(|e| e.to_string())?;
    let out = if dt == HookDtype::F32 {
        prod
    } else {
        b.round(dt, prod).map_err(|e| e.to_string())?
    };
    b.output(out, HookDtype::F32).map_err(|e| e.to_string())?;
    b.finish().map_err(|e| e.to_string())
}

/// Canonical backward gated activation `RowMap` program reading packed `joined [M, 2*H]`
/// (`Axis::Parts(2)`) and `d_act [M, H]` (`Axis::EACH`), outputting separate `d_gate [M, H]`
/// and/or `d_up [M, H]` in `out_dtype`.
fn activation_bwd_program(
    act: ProjActivation,
    out_dtype: ReductionIoDType,
    emit_dgate: bool,
    emit_dup: bool,
) -> Result<(Program, Vec<RowMapOut>), String> {
    let dt = io_to_hook_dtype(out_dtype);
    let mut b = Builder::new(0);
    let joined = b
        .declare(dt, Index { group: false, row: Axis::EACH, col: Axis::Parts(2) })
        .map_err(|e| e.to_string())?;
    let g = b.entry(joined, 0).map_err(|e| e.to_string())?;
    let u = b.entry(joined, 1).map_err(|e| e.to_string())?;
    let dy = b.side(dt, Index::ELEMENT).map_err(|e| e.to_string())?;

    let zero = b.constant(0.0).map_err(|e| e.to_string())?;
    let one = b.constant(1.0).map_err(|e| e.to_string())?;

    let (act_val, slope) = match act {
        ProjActivation::Swiglu => {
            let ninf = b.constant(f32::NEG_INFINITY).map_err(|e| e.to_string())?;
            let pinf = b.constant(f32::INFINITY).map_err(|e| e.to_string())?;
            let is_ninf = b.compare(Compare::Eq, g, ninf).map_err(|e| e.to_string())?;
            let is_pinf = b.compare(Compare::Eq, g, pinf).map_err(|e| e.to_string())?;
            let sig = b.unary(Unary::Sigmoid, g).map_err(|e| e.to_string())?;
            let raw_act = b.binary(Binary::Mul, g, sig).map_err(|e| e.to_string())?;
            let a = b.select(is_ninf, zero, raw_act).map_err(|e| e.to_string())?;
            let oms = b.binary(Binary::Sub, one, sig).map_err(|e| e.to_string())?;
            let g_oms = b.binary(Binary::Mul, g, oms).map_err(|e| e.to_string())?;
            let term = b.binary(Binary::Add, one, g_oms).map_err(|e| e.to_string())?;
            let raw_sl = b.binary(Binary::Mul, sig, term).map_err(|e| e.to_string())?;
            let no_ninf = b.select(is_ninf, zero, raw_sl).map_err(|e| e.to_string())?;
            let sl = b.select(is_pinf, one, no_ninf).map_err(|e| e.to_string())?;
            (a, sl)
        }
        ProjActivation::Geglu => {
            // `gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))`
            let half = b.constant(0.5).map_err(|e| e.to_string())?;
            let c0 = b.constant(0.797_884_6_f32).map_err(|e| e.to_string())?;
            let c1 = b.constant(0.044_715_f32).map_err(|e| e.to_string())?;
            let c3 = b.constant(3.0 * 0.044_715_f32).map_err(|e| e.to_string())?;
            let g2 = b.binary(Binary::Mul, g, g).map_err(|e| e.to_string())?;
            let g3 = b.binary(Binary::Mul, g2, g).map_err(|e| e.to_string())?;
            let c1_g3 = b.binary(Binary::Mul, c1, g3).map_err(|e| e.to_string())?;
            let inner = b.binary(Binary::Add, g, c1_g3).map_err(|e| e.to_string())?;
            let arg = b.binary(Binary::Mul, c0, inner).map_err(|e| e.to_string())?;
            let t = b.unary(Unary::Tanh, arg).map_err(|e| e.to_string())?;
            let one_p_t = b.binary(Binary::Add, one, t).map_err(|e| e.to_string())?;
            let half_opt = b.binary(Binary::Mul, half, one_p_t).map_err(|e| e.to_string())?;
            let a = b.binary(Binary::Mul, g, half_opt).map_err(|e| e.to_string())?;
            let t2 = b.binary(Binary::Mul, t, t).map_err(|e| e.to_string())?;
            let sech2 = b.binary(Binary::Sub, one, t2).map_err(|e| e.to_string())?;
            let c3_g2 = b.binary(Binary::Mul, c3, g2).map_err(|e| e.to_string())?;
            let dpoly = b.binary(Binary::Add, one, c3_g2).map_err(|e| e.to_string())?;
            let darg = b.binary(Binary::Mul, c0, dpoly).map_err(|e| e.to_string())?;
            let dt_dg = b.binary(Binary::Mul, sech2, darg).map_err(|e| e.to_string())?;
            let half_g = b.binary(Binary::Mul, half, g).map_err(|e| e.to_string())?;
            let second = b.binary(Binary::Mul, half_g, dt_dg).map_err(|e| e.to_string())?;
            let sl = b.binary(Binary::Add, half_opt, second).map_err(|e| e.to_string())?;
            (a, sl)
        }
        ProjActivation::ReluSqGlu => {
            let two = b.constant(2.0).map_err(|e| e.to_string())?;
            let pos = b.binary(Binary::Max, g, zero).map_err(|e| e.to_string())?;
            let a = b.binary(Binary::Mul, pos, pos).map_err(|e| e.to_string())?;
            let sl = b.binary(Binary::Mul, two, pos).map_err(|e| e.to_string())?;
            (a, sl)
        }
    };

    let mut outs = Vec::with_capacity(usize::from(emit_dgate) + usize::from(emit_dup));
    if emit_dgate {
        let dy_u = b.binary(Binary::Mul, dy, u).map_err(|e| e.to_string())?;
        let dgate = b.binary(Binary::Mul, dy_u, slope).map_err(|e| e.to_string())?;
        b.output(dgate, dt).map_err(|e| e.to_string())?;
        outs.push(RowMapOut::Row(dt));
    }
    if emit_dup {
        let act_r = if dt == HookDtype::F32 {
            act_val
        } else {
            b.round(dt, act_val).map_err(|e| e.to_string())?
        };
        let dup = b.binary(Binary::Mul, dy, act_r).map_err(|e| e.to_string())?;
        b.output(dup, dt).map_err(|e| e.to_string())?;
        outs.push(RowMapOut::Row(dt));
    }
    let prog = b.finish().map_err(|e| e.to_string())?;
    Ok((prog, outs))
}

/// Packs two `[M, H]` bank outputs into one contiguous `[M, 2*H]` parted buffer via vectorized
/// `RowMap` (`RowMapOut::Parted { parts: 2 }`), keeping dense 2-bank projections on XLA ABI v6
/// with zero `Scratch` TMA.
fn pack_two_banks_program(out_dtype: ReductionIoDType) -> Result<(Program, Vec<RowMapOut>), String> {
    let dt = io_to_hook_dtype(out_dtype);
    let mut b = Builder::new(0);
    let s0 = b.side(dt, Index::ELEMENT).map_err(|e| e.to_string())?;
    let s1 = b.side(dt, Index::ELEMENT).map_err(|e| e.to_string())?;
    b.output(s0, dt).map_err(|e| e.to_string())?;
    b.output(s1, dt).map_err(|e| e.to_string())?;
    let prog = b.finish().map_err(|e| e.to_string())?;
    Ok((prog, vec![RowMapOut::Parted { parts: 2, dtype: dt }]))
}

fn tensor_desc(dtype: Dtype, dims: Vec<u64>) -> TensorDesc {
    let minor_to_major = row_major_layout(dims.len());
    TensorDesc { dtype, dims, minor_to_major }
}

fn codes_desc(recipe: ProjRecipe, groups: Option<u32>, across: u32, along: u32) -> TensorDesc {
    let along_phys = u64::from(along) / recipe.pack_div();
    let dims = match groups {
        Some(g) => vec![u64::from(g), u64::from(across), along_phys],
        None => vec![u64::from(across), along_phys],
    };
    tensor_desc(recipe.code_dtype(), dims)
}

/// Canonical tiled scale shape (`[across/128, along/tile_along, 32, 16]` for 2D,
/// `[G, across/128, along/tile_along, 32, 16]` for 3D weights).
fn scales_desc(recipe: ProjRecipe, groups: Option<u32>, across: u32, along: u32) -> TensorDesc {
    let a_tiles = u64::from(across) / 128;
    let l_tiles = u64::from(along) / recipe.scale_tile_along();
    let dims = match groups {
        Some(g) => vec![u64::from(g), a_tiles, l_tiles, 32, 16],
        None => vec![a_tiles, l_tiles, 32, 16],
    };
    tensor_desc(recipe.scale_dtype(), dims)
}

/// Zero-copy 4D view `[G, across/128, along/tile_along, 512]` used when `BlockQuantize`
/// (`batched = true, tiled_scales = true`) writes into a canonical 5D grouped scale tensor.
fn batched_bq_scale_view(recipe: ProjRecipe, groups: u32, across: u32, along: u32) -> TensorDesc {
    let a_tiles = u64::from(across) / 128;
    let l_tiles = u64::from(along) / recipe.scale_tile_along();
    tensor_desc(recipe.scale_dtype(), vec![u64::from(groups), a_tiles, l_tiles, 512])
}

fn desc_bytes(desc: &TensorDesc) -> Result<u64, String> {
    let elems = desc
        .dims
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "proj tensor element count overflow".to_string())?;
    let width = match desc.dtype {
        Dtype::F8E4M3Fn | Dtype::F8E5M2 | Dtype::U8 | Dtype::S8 | Dtype::Pred | Dtype::F8E8M0Fnu => 1u64,
        Dtype::Bf16 | Dtype::F16 => 2,
        Dtype::F32 | Dtype::S32 | Dtype::U32 => 4,
        Dtype::F64 | Dtype::S64 | Dtype::U64 => 8,
        Dtype::F4E2M1Fn => {
            return Err("proj expects byte-packed U8 codes for nvfp4".into());
        }
    };
    elems.checked_mul(width).ok_or_else(|| "proj tensor byte size overflow".to_string())
}

/// Canonical serialized Stage 4 quantized-projection plan (`"RXP4"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4ProjPlan {
    pub target_sm: TargetSm,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
    pub direction: ProjDirection,
    pub recipe: ProjRecipe,
    pub form: ProjForm,
    pub activation: ProjActivation,
    pub io_dtype: ReductionIoDType,
    pub out_dtype: ReductionIoDType,
    pub grad_dtype: ReductionIoDType,
    pub grad_dtype_up: ReductionIoDType,
    pub grad_dtype_down: ReductionIoDType,
    pub rounded_to: Option<ReductionIoDType>,
    pub banks: u8,
    pub m: u32,
    pub k: u32,
    /// For `Single`: total output width `N` (`banks == 1` -> `N`, `banks == 2` -> `2 * H` with `H = N/2`).
    /// For `GatedChain`: hidden width `H` (each of gate and up has width `H`, joined has `2 * H`).
    pub n: u32,
    /// For `GatedChain`: final output width `N_down` (`0` for `Single`).
    pub n_down: u32,
    pub groups: u32,
    pub grouped: bool,
    pub save_codes: bool,
    pub keep_activation: bool,
    pub want_dx: bool,
    pub want_dw: bool,
    pub want_dw_up: bool,
    pub want_dw_down: bool,
    pub quantized_cotangent: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub standalone_scratch_tma: bool,
}

enum ProjKernelSpec {
    BlockQuantize(BlockQuantizeSpec, BlockQuantizePlanOpts),
    RowMap(RowMapSpec, Program, Vec<RowMapOut>),
    Gemm(Stage4GemmPlan),
}

struct ProjLaunch {
    kernel: ProjKernelSpec,
    args: Vec<LaunchSlot>,
    rets: Vec<LaunchSlot>,
    arg_views: Vec<Option<TensorDesc>>,
    ret_views: Vec<Option<TensorDesc>>,
    use_pdl: bool,
}

struct ProjPipeline {
    scratch_buffers: Vec<ScratchBufferSpec>,
    scratch_tensors: Vec<Option<TensorDesc>>,
    inferred_results: Vec<TensorDesc>,
    launches: Vec<ProjLaunch>,
}

impl ProjPipeline {
    fn new() -> Self {
        Self {
            scratch_buffers: Vec::new(),
            scratch_tensors: Vec::new(),
            inferred_results: Vec::new(),
            launches: Vec::new(),
        }
    }

    fn alloc_scratch(&mut self, desc: TensorDesc) -> Result<LaunchSlot, String> {
        let size_bytes = desc_bytes(&desc)?;
        let idx = u32::try_from(self.scratch_buffers.len())
            .map_err(|_| "proj scratch count overflow".to_string())?;
        self.scratch_buffers.push(ScratchBufferSpec { size_bytes, align_bytes: 256 });
        self.scratch_tensors.push(Some(desc));
        Ok(LaunchSlot::Scratch(idx))
    }

    fn push_result(&mut self, desc: TensorDesc) -> Result<LaunchSlot, String> {
        let idx = u32::try_from(self.inferred_results.len())
            .map_err(|_| "proj result count overflow".to_string())?;
        self.inferred_results.push(desc);
        Ok(LaunchSlot::Result(idx))
    }
}

impl Stage4ProjPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.direction {
            ProjDirection::Fwd => COMPOSITE_PROJ_FWD,
            ProjDirection::Bwd => COMPOSITE_PROJ_BWD,
        }
    }

    /// Exact matrix multiply-add count across all active projections in this plan.
    pub fn products(&self) -> f64 {
        let (m, k, n, nd) = (
            f64::from(self.m),
            f64::from(self.k),
            f64::from(self.n),
            f64::from(self.n_down),
        );
        match (self.direction, self.form) {
            (ProjDirection::Fwd, ProjForm::Single) => m * k * n,
            (ProjDirection::Fwd, ProjForm::GatedChain) => m * (k * 2.0 * n + n * nd),
            (ProjDirection::Bwd, ProjForm::Single) => {
                let bank_n = n / f64::from(self.banks.max(1));
                let dx = if self.want_dx { m * k * n } else { 0.0 };
                let dw0 = if self.want_dw { m * k * bank_n } else { 0.0 };
                let dw1 = if self.banks == 2 && self.want_dw_up { m * k * bank_n } else { 0.0 };
                dx + dw0 + dw1
            }
            (ProjDirection::Bwd, ProjForm::GatedChain) => {
                let need_first = self.want_dx || self.want_dw || self.want_dw_up;
                let down_dx = if need_first { m * n * nd } else { 0.0 };
                let down_dw = if self.want_dw_down { m * n * nd } else { 0.0 };
                let up_dx = if self.want_dx { m * k * 2.0 * n } else { 0.0 };
                let up_dw0 = if self.want_dw { m * k * n } else { 0.0 };
                let up_dw1 = if self.want_dw_up { m * k * n } else { 0.0 };
                down_dx + down_dw + up_dx + up_dw0 + up_dw1
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.target_sm,
            TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        ) {
            return Err(format!(
                "Stage 4 {} block-scaled recipes require Blackwell accelerated target (sm_100a/sm_103a/sm_120a), got {}",
                self.composite_name(),
                self.target_sm
            ));
        }
        if self.m == 0 || self.k == 0 || self.n == 0 {
            return Err("proj dimensions M, K, N must be positive".into());
        }
        if !self.m.is_multiple_of(128) || !self.k.is_multiple_of(128) {
            return Err("proj requires M and K to be multiples of 128 for tiled block scales".into());
        }
        match self.form {
            ProjForm::Single => {
                if !matches!(self.banks, 1 | 2) {
                    return Err(format!("proj single form requires banks in {{1, 2}}, got {}", self.banks));
                }
                let bank_n = self.n / u32::from(self.banks);
                if !self.n.is_multiple_of(u32::from(self.banks)) || !bank_n.is_multiple_of(128) {
                    return Err("proj per-bank width N/banks must be a positive multiple of 128".into());
                }
                if self.n_down != 0 || self.keep_activation {
                    return Err("proj single form forbids n_down and keep_activation".into());
                }
                if self.banks == 1 && self.want_dw_up {
                    return Err("proj banks=1 forbids want_dw_up".into());
                }
                if self.want_dw_down {
                    return Err("proj single form forbids want_dw_down".into());
                }
                if matches!(self.recipe, ProjRecipe::NvFp4) && self.banks == 2 {
                    return Err("proj nvfp4 currently requires banks=1".into());
                }
            }
            ProjForm::GatedChain => {
                if self.banks != 2 {
                    return Err("proj gated_chain requires banks == 2".into());
                }
                if !self.n.is_multiple_of(128) || self.n_down == 0 || !self.n_down.is_multiple_of(128) {
                    return Err("proj gated_chain requires hidden H and N_down to be positive multiples of 128".into());
                }
                if matches!(self.recipe, ProjRecipe::NvFp4) {
                    return Err("proj gated_chain requires blockwise_fp8 or mxfp8".into());
                }
            }
        }
        if self.grouped {
            if self.groups == 0 {
                return Err("grouped proj requires groups >= 1".into());
            }
        } else if self.groups != 1 {
            return Err("dense proj requires groups == 1".into());
        }
        if matches!(self.direction, ProjDirection::Bwd) {
            let any_live = self.want_dx || self.want_dw || self.want_dw_up || self.want_dw_down;
            if !any_live {
                return Err("rime.proj_bwd requires at least one of want_dx/want_dw* to be true".into());
            }
            if self.quantized_cotangent && matches!(self.form, ProjForm::GatedChain) {
                return Err(
                    "rime.proj_bwd form=gated_chain quantizes intermediate d_gate/d_up inside the chain; use quantized_cotangent=false on standalone runtime or compose single proj_bwd stages on XLA ABI v6"
                        .into(),
                );
            }
        }
        if matches!(self.direction, ProjDirection::Fwd) && self.quantized_cotangent {
            return Err("rime.proj_fwd forbids quantized_cotangent".into());
        }
        Ok(())
    }

    fn bq_spec(&self, io_dtype: ReductionIoDType, transpose: bool, dual: bool, batched: bool, rounded_to: Option<ReductionIoDType>) -> BlockQuantizeSpec {
        BlockQuantizeSpec {
            target_sm: self.target_sm,
            io_dtype,
            format: self.recipe.bq_format(),
            transpose: !dual && transpose,
            tiled_scales: true,
            dual_orientation: dual,
            tiled_scales_col: dual,
            batched,
            has_live: false,
            rounded_to,
            dynamic_tensor_scale: matches!(self.recipe, ProjRecipe::NvFp4),
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: self.accurate,
            uses_pdl: self.uses_pdl,
            threads_per_block: 0,
        }
    }

    fn gemm_plan(
        &self,
        kind: GemmKernelKind,
        m: u32,
        n: u32,
        k: u32,
        groups: u32,
        output_dtype: GemmOutputDType,
        b_parts: u8,
        accumulate: bool,
        has_tscales: bool,
    ) -> Stage4GemmPlan {
        let req = GemmPlanRequest {
            kind,
            dtype: self.recipe.gemm_mma_dtype(),
            output_dtype,
            epilogue: GemmEpilogue::Plain,
            scale_mode: self.recipe.gemm_scale_mode(),
            gather_mode: GemmGatherMode::None,
            m,
            n,
            k,
            groups,
            accumulate,
            tiled_scales: false,
            persistent: true,
            uses_pdl: self.uses_pdl,
            uses_clc: false,
            accurate: self.accurate,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let mut plan = Stage4GemmPlan::plain_defaults(
            self.target_sm,
            req,
            self.max_smem_bytes,
            self.sm_count,
        );
        plan.b_parts = b_parts;
        plan.input_tiled_scales = true;
        plan.epilogue_scales = GemmEpilogueScales {
            has_a_tensor_scale: has_tscales,
            has_b_tensor_scale: has_tscales,
            has_b_column_scales: false,
            has_out_tensor_scale_buf: false,
        };
        plan
    }

    /// Pushes quantization launch(es) for a 2D activation/cotangent tensor `[rows, cols]`:
    /// emits ONE single-read `dual_orientation` launch for `mxfp8` when both row and column
    /// orientations are needed, else separate single-orientation launch(es).
    #[allow(clippy::too_many_arguments)]
    fn push_quant_2d(
        &self,
        pipe: &mut ProjPipeline,
        src: LaunchSlot,
        src_dtype: ReductionIoDType,
        tscale: Option<LaunchSlot>,
        need_row: bool,
        need_col: bool,
        row_out: Option<(LaunchSlot, LaunchSlot)>,
        col_out: Option<(LaunchSlot, LaunchSlot)>,
    ) {
        let mut bq_args = vec![src];
        if let Some(ts) = tscale {
            bq_args.push(ts);
        }
        let sgb = self.recipe.act_scale_group_blocks();
        if need_row && need_col && matches!(self.recipe, ProjRecipe::MxFp8) {
            let (rc, rs) = row_out.expect("row output");
            let (cc, cs) = col_out.expect("col output");
            let spec = self.bq_spec(src_dtype, false, true, false, None);
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::BlockQuantize(spec, BlockQuantizePlanOpts::default()),
                args: bq_args,
                rets: vec![rc, rs, cc, cs],
                arg_views: Vec::new(),
                ret_views: Vec::new(),
                use_pdl: self.uses_pdl,
            });
            return;
        }
        if need_row {
            let (rc, rs) = row_out.expect("row output");
            let spec = self.bq_spec(src_dtype, false, false, false, None);
            let opts = BlockQuantizePlanOpts { scale_group_blocks: sgb, ..Default::default() };
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::BlockQuantize(spec, opts),
                args: bq_args.clone(),
                rets: vec![rc, rs],
                arg_views: Vec::new(),
                ret_views: Vec::new(),
                use_pdl: self.uses_pdl,
            });
        }
        if need_col {
            let (cc, cs) = col_out.expect("col output");
            let spec = self.bq_spec(src_dtype, true, false, false, None);
            let opts = BlockQuantizePlanOpts { scale_group_blocks: sgb, ..Default::default() };
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::BlockQuantize(spec, opts),
                args: bq_args,
                rets: vec![cc, cs],
                arg_views: Vec::new(),
                ret_views: Vec::new(),
                use_pdl: self.uses_pdl,
            });
        }
    }

    /// Pushes quantization launch(es) for a weight bank `[G?, rows, cols]` (`rows=K, cols=N_p`):
    /// - `k_major` (`transpose=true`, `[G?, cols, rows]`) feeds the forward GEMM;
    /// - `w_major` (`transpose=false`, `[G?, rows, cols]`) feeds the backward `dX` GEMM.
    /// Uses single-read `dual_orientation=true` for both `mxfp8` and `blockwise_fp8` (`block_2d_128`).
    #[allow(clippy::too_many_arguments)]
    fn push_quant_weight(
        &self,
        pipe: &mut ProjPipeline,
        src: LaunchSlot,
        src_dtype: ReductionIoDType,
        rows: u32,
        cols: u32,
        tscale: Option<LaunchSlot>,
        need_k_major: bool,
        need_w_major: bool,
        k_out: Option<(LaunchSlot, LaunchSlot)>,
        w_out: Option<(LaunchSlot, LaunchSlot)>,
    ) {
        let mut bq_args = vec![src];
        if let Some(ts) = tscale {
            bq_args.push(ts);
        }
        let grouped = self.grouped;
        let view_for = |across: u32, along: u32| -> Option<TensorDesc> {
            grouped.then(|| batched_bq_scale_view(self.recipe, self.groups, across, along))
        };
        let is_2d = matches!(self.recipe, ProjRecipe::BlockwiseFp8);
        let opts = BlockQuantizePlanOpts { block_2d_128: is_2d, ..Default::default() };

        if need_k_major && need_w_major && matches!(self.recipe, ProjRecipe::MxFp8 | ProjRecipe::BlockwiseFp8) {
            let (kc, ks) = k_out.expect("k-major weight output");
            let (wc, ws) = w_out.expect("w-major weight output");
            let spec = self.bq_spec(src_dtype, false, true, grouped, self.rounded_to);
            // Dual outputs are `(codes_r=w_major, scales_r=w_scales, codes_c=k_major, scales_c=k_scales)`.
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::BlockQuantize(spec, opts),
                args: bq_args,
                rets: vec![wc, ws, kc, ks],
                arg_views: Vec::new(),
                ret_views: vec![None, view_for(rows, cols), None, view_for(cols, rows)],
                use_pdl: self.uses_pdl,
            });
            return;
        }
        if need_k_major {
            let (kc, ks) = k_out.expect("k-major weight output");
            let spec = self.bq_spec(src_dtype, true, false, grouped, self.rounded_to);
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::BlockQuantize(spec, opts.clone()),
                args: bq_args.clone(),
                rets: vec![kc, ks],
                arg_views: Vec::new(),
                ret_views: vec![None, view_for(cols, rows)],
                use_pdl: self.uses_pdl,
            });
        }
        if need_w_major {
            let (wc, ws) = w_out.expect("w-major weight output");
            let spec = self.bq_spec(src_dtype, false, false, grouped, self.rounded_to);
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::BlockQuantize(spec, opts),
                args: bq_args,
                rets: vec![wc, ws],
                arg_views: Vec::new(),
                ret_views: vec![None, view_for(rows, cols)],
                use_pdl: self.uses_pdl,
            });
        }
    }

    /// Emits a 2-bank forward product `(x @ w0, x @ w1) -> out [M, 2*bank_n]`:
    /// - grouped (`GroupedGmm`): ONE fused `b_parts = 2` launch;
    /// - dense (`Dense`): two `b_parts = 1` launches (getting direct 1D bulk TMA block scales)
    ///   plus one vectorized `RowMap(Parted { parts: 2 })` pack into `out` (zero scratch TMA).
    #[allow(clippy::too_many_arguments)]
    fn push_two_bank_fwd_gemm(
        &self,
        pipe: &mut ProjPipeline,
        fwd_kind: GemmKernelKind,
        bank_n: u32,
        x_codes: LaunchSlot,
        x_scales: LaunchSlot,
        w0: (LaunchSlot, LaunchSlot),
        w1: (LaunchSlot, LaunchSlot),
        offsets_slot: Option<LaunchSlot>,
        out_slot: LaunchSlot,
    ) -> Result<(), String> {
        if self.grouped {
            let mut args = vec![x_codes, w0.0, w1.0];
            if let Some(off) = offsets_slot {
                args.push(off);
            }
            args.extend([x_scales, w0.1, w1.1]);
            let gemm = self.gemm_plan(
                fwd_kind,
                self.m,
                2 * bank_n,
                self.k,
                self.groups,
                io_to_gemm_out(self.out_dtype),
                2,
                false,
                false,
            );
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::Gemm(gemm),
                args,
                rets: vec![out_slot],
                arg_views: Vec::new(),
                ret_views: Vec::new(),
                use_pdl: self.uses_pdl,
            });
            return Ok(());
        }
        let bank_desc = tensor_desc(
            io_to_wire_dtype(self.out_dtype),
            vec![u64::from(self.m), u64::from(bank_n)],
        );
        let s0 = pipe.alloc_scratch(bank_desc.clone())?;
        let s1 = pipe.alloc_scratch(bank_desc)?;
        for ((wc, ws), dst) in [(w0, s0), (w1, s1)] {
            let gemm = self.gemm_plan(
                fwd_kind,
                self.m,
                bank_n,
                self.k,
                1,
                io_to_gemm_out(self.out_dtype),
                1,
                false,
                false,
            );
            pipe.launches.push(ProjLaunch {
                kernel: ProjKernelSpec::Gemm(gemm),
                args: vec![x_codes, wc, x_scales, ws],
                rets: vec![dst],
                arg_views: Vec::new(),
                ret_views: Vec::new(),
                use_pdl: self.uses_pdl,
            });
        }
        let (rm_prog, rm_outs) = pack_two_banks_program(self.out_dtype)?;
        pipe.launches.push(ProjLaunch {
            kernel: ProjKernelSpec::RowMap(
                RowMapSpec {
                    target_sm: self.target_sm,
                    accurate: self.accurate,
                    uses_pdl: self.uses_pdl,
                    threads_per_block: 0,
                    row_width_hint: bank_n,
                },
                rm_prog,
                rm_outs,
            ),
            args: vec![s0, s1],
            rets: vec![out_slot],
            arg_views: Vec::new(),
            ret_views: Vec::new(),
            use_pdl: self.uses_pdl,
        });
        Ok(())
    }

    /// Builds the ordered multi-launch pipeline for this plan (shared identically between planning
    /// and compilation so launch ordering, scratch allocations, and slot wiring never drift).
    fn build_pipeline(&self) -> Result<ProjPipeline, String> {
        let mut pipe = ProjPipeline::new();
        let g_opt = self.grouped.then_some(self.groups);
        let fwd_kind = if self.grouped {
            GemmKernelKind::GroupedGmm
        } else {
            GemmKernelKind::Dense
        };
        let dw_kind = if self.grouped {
            GemmKernelKind::GroupedTgmm
        } else {
            GemmKernelKind::Dense
        };
        let is_nv = matches!(self.recipe, ProjRecipe::NvFp4);

        match (self.direction, self.form) {
            (ProjDirection::Fwd, ProjForm::Single) => {
                // Operands: [x, w0, (w1 if banks==2), (group_offsets if grouped), (x_ts, w0_ts if nvfp4)]
                let x_slot = LaunchSlot::Operand(0);
                let w0_slot = LaunchSlot::Operand(1);
                let mut next_op = 2u32;
                let w1_slot = if self.banks == 2 {
                    let s = LaunchSlot::Operand(next_op);
                    next_op += 1;
                    Some(s)
                } else {
                    None
                };
                let offsets_slot = if self.grouped {
                    let s = LaunchSlot::Operand(next_op);
                    next_op += 1;
                    Some(s)
                } else {
                    None
                };
                let (x_ts, w0_ts) = if is_nv {
                    let a = LaunchSlot::Operand(next_op);
                    let b = LaunchSlot::Operand(next_op + 1);
                    (Some(a), Some(b))
                } else {
                    (None, None)
                };

                let bank_n = self.n / u32::from(self.banks);
                // Results:
                //   0: y [M, N]
                //   x_codes, x_scales, (x_t_codes, x_t_scales if save_codes)
                //   w0_codes, w0_scales, (w0_w_codes, w0_w_scales if save_codes)
                //   (if banks==2: w1_codes, w1_scales, (w1_w_codes, w1_w_scales if save_codes))
                let y_slot = pipe.push_result(tensor_desc(
                    io_to_wire_dtype(self.out_dtype),
                    vec![u64::from(self.m), u64::from(self.n)],
                ))?;
                let x_codes = pipe.push_result(codes_desc(self.recipe, None, self.m, self.k))?;
                let x_scales = pipe.push_result(scales_desc(self.recipe, None, self.m, self.k))?;
                let x_t_pair = if self.save_codes {
                    let c = pipe.push_result(codes_desc(self.recipe, None, self.k, self.m))?;
                    let s = pipe.push_result(scales_desc(self.recipe, None, self.k, self.m))?;
                    Some((c, s))
                } else {
                    None
                };
                let w0_codes = pipe.push_result(codes_desc(self.recipe, g_opt, bank_n, self.k))?;
                let w0_scales = pipe.push_result(scales_desc(self.recipe, g_opt, bank_n, self.k))?;
                let w0_w_pair = if self.save_codes {
                    let c = pipe.push_result(codes_desc(self.recipe, g_opt, self.k, bank_n))?;
                    let s = pipe.push_result(scales_desc(self.recipe, g_opt, self.k, bank_n))?;
                    Some((c, s))
                } else {
                    None
                };
                let w1_saved = if self.banks == 2 {
                    let kc = pipe.push_result(codes_desc(self.recipe, g_opt, bank_n, self.k))?;
                    let ks = pipe.push_result(scales_desc(self.recipe, g_opt, bank_n, self.k))?;
                    let w_pair = if self.save_codes {
                        let wc = pipe.push_result(codes_desc(self.recipe, g_opt, self.k, bank_n))?;
                        let ws = pipe.push_result(scales_desc(self.recipe, g_opt, self.k, bank_n))?;
                        Some((wc, ws))
                    } else {
                        None
                    };
                    Some((kc, ks, w_pair))
                } else {
                    None
                };

                self.push_quant_2d(
                    &mut pipe,
                    x_slot,
                    self.io_dtype,
                    x_ts,
                    true,
                    self.save_codes,
                    Some((x_codes, x_scales)),
                    x_t_pair,
                );
                self.push_quant_weight(
                    &mut pipe,
                    w0_slot,
                    self.grad_dtype,
                    self.k,
                    bank_n,
                    w0_ts,
                    true,
                    self.save_codes,
                    Some((w0_codes, w0_scales)),
                    w0_w_pair,
                );
                if let (Some(w1_op), Some((w1_kc, w1_ks, w1_w))) = (w1_slot, w1_saved) {
                    self.push_quant_weight(
                        &mut pipe,
                        w1_op,
                        self.grad_dtype_up,
                        self.k,
                        bank_n,
                        None,
                        true,
                        self.save_codes,
                        Some((w1_kc, w1_ks)),
                        w1_w,
                    );
                }

                if let Some((w1_kc, w1_ks, _)) = w1_saved {
                    self.push_two_bank_fwd_gemm(
                        &mut pipe,
                        fwd_kind,
                        bank_n,
                        x_codes,
                        x_scales,
                        (w0_codes, w0_scales),
                        (w1_kc, w1_ks),
                        offsets_slot,
                        y_slot,
                    )?;
                } else {
                    let mut gemm_args = vec![x_codes, w0_codes];
                    if let Some(off) = offsets_slot {
                        gemm_args.push(off);
                    }
                    gemm_args.push(x_scales);
                    gemm_args.push(w0_scales);
                    if let (Some(a_ts), Some(b_ts)) = (x_ts, w0_ts) {
                        gemm_args.push(a_ts);
                        gemm_args.push(b_ts);
                    }
                    let gemm = self.gemm_plan(
                        fwd_kind,
                        self.m,
                        self.n,
                        self.k,
                        self.groups,
                        io_to_gemm_out(self.out_dtype),
                        1,
                        false,
                        is_nv,
                    );
                    pipe.launches.push(ProjLaunch {
                        kernel: ProjKernelSpec::Gemm(gemm),
                        args: gemm_args,
                        rets: vec![y_slot],
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        use_pdl: self.uses_pdl,
                    });
                }
            }

            (ProjDirection::Fwd, ProjForm::GatedChain) => {
                // Operands: [x, w_gate, w_up, w_down, (group_offsets if grouped)]
                let x_slot = LaunchSlot::Operand(0);
                let wg_slot = LaunchSlot::Operand(1);
                let wu_slot = LaunchSlot::Operand(2);
                let wd_slot = LaunchSlot::Operand(3);
                let offsets_slot = self.grouped.then_some(LaunchSlot::Operand(4));
                let h = self.n;

                // Results:
                //   0: y [M, N_down]
                //   1: joined [M, 2*H]
                //   (if keep_activation): kept [M, H]
                //   x_codes, x_scales, (x_t_codes, x_t_scales if save_codes)
                //   wg_codes, wg_scales, (wg_w_codes, wg_w_scales if save_codes)
                //   wu_codes, wu_scales, (wu_w_codes, wu_w_scales if save_codes)
                //   hidden_codes, hidden_scales
                //   wd_codes, wd_scales, (wd_w_codes, wd_w_scales if save_codes)
                let y_slot = pipe.push_result(tensor_desc(
                    io_to_wire_dtype(self.out_dtype),
                    vec![u64::from(self.m), u64::from(self.n_down)],
                ))?;
                let joined_slot = pipe.push_result(tensor_desc(
                    io_to_wire_dtype(self.out_dtype),
                    vec![u64::from(self.m), u64::from(2 * h)],
                ))?;
                let kept_slot = if self.keep_activation {
                    Some(pipe.push_result(tensor_desc(
                        io_to_wire_dtype(self.out_dtype),
                        vec![u64::from(self.m), u64::from(h)],
                    ))?)
                } else {
                    None
                };

                let x_codes = pipe.push_result(codes_desc(self.recipe, None, self.m, self.k))?;
                let x_scales = pipe.push_result(scales_desc(self.recipe, None, self.m, self.k))?;
                let x_t_pair = if self.save_codes {
                    Some((
                        pipe.push_result(codes_desc(self.recipe, None, self.k, self.m))?,
                        pipe.push_result(scales_desc(self.recipe, None, self.k, self.m))?,
                    ))
                } else {
                    None
                };
                let wg_codes = pipe.push_result(codes_desc(self.recipe, g_opt, h, self.k))?;
                let wg_scales = pipe.push_result(scales_desc(self.recipe, g_opt, h, self.k))?;
                let wg_w_pair = if self.save_codes {
                    Some((
                        pipe.push_result(codes_desc(self.recipe, g_opt, self.k, h))?,
                        pipe.push_result(scales_desc(self.recipe, g_opt, self.k, h))?,
                    ))
                } else {
                    None
                };
                let wu_codes = pipe.push_result(codes_desc(self.recipe, g_opt, h, self.k))?;
                let wu_scales = pipe.push_result(scales_desc(self.recipe, g_opt, h, self.k))?;
                let wu_w_pair = if self.save_codes {
                    Some((
                        pipe.push_result(codes_desc(self.recipe, g_opt, self.k, h))?,
                        pipe.push_result(scales_desc(self.recipe, g_opt, self.k, h))?,
                    ))
                } else {
                    None
                };
                let h_codes = pipe.push_result(codes_desc(self.recipe, None, self.m, h))?;
                let h_scales = pipe.push_result(scales_desc(self.recipe, None, self.m, h))?;
                let wd_codes = pipe.push_result(codes_desc(self.recipe, g_opt, self.n_down, h))?;
                let wd_scales = pipe.push_result(scales_desc(self.recipe, g_opt, self.n_down, h))?;
                let wd_w_pair = if self.save_codes {
                    Some((
                        pipe.push_result(codes_desc(self.recipe, g_opt, h, self.n_down))?,
                        pipe.push_result(scales_desc(self.recipe, g_opt, h, self.n_down))?,
                    ))
                } else {
                    None
                };

                self.push_quant_2d(
                    &mut pipe,
                    x_slot,
                    self.io_dtype,
                    None,
                    true,
                    self.save_codes,
                    Some((x_codes, x_scales)),
                    x_t_pair,
                );
                self.push_quant_weight(
                    &mut pipe,
                    wg_slot,
                    self.grad_dtype,
                    self.k,
                    h,
                    None,
                    true,
                    self.save_codes,
                    Some((wg_codes, wg_scales)),
                    wg_w_pair,
                );
                self.push_quant_weight(
                    &mut pipe,
                    wu_slot,
                    self.grad_dtype_up,
                    self.k,
                    h,
                    None,
                    true,
                    self.save_codes,
                    Some((wu_codes, wu_scales)),
                    wu_w_pair,
                );

                // Gate + Up joined product -> `joined [M, 2*H]`.
                self.push_two_bank_fwd_gemm(
                    &mut pipe,
                    fwd_kind,
                    h,
                    x_codes,
                    x_scales,
                    (wg_codes, wg_scales),
                    (wu_codes, wu_scales),
                    offsets_slot,
                    joined_slot,
                )?;

                // Fused gated activation + quantize (`joined -> (h_codes, h_scales[, kept])`).
                let act_prog = activation_fwd_program(self.activation, self.out_dtype)?;
                let mut act_bq_rets = vec![h_codes, h_scales];
                if let Some(ks) = kept_slot {
                    act_bq_rets.push(ks);
                }
                let act_spec = self.bq_spec(self.out_dtype, false, false, false, None);
                let act_opts = BlockQuantizePlanOpts {
                    prologue: Some(act_prog),
                    input_parts: 2,
                    kept_dtype: self.keep_activation.then_some(self.out_dtype),
                    scale_group_blocks: self.recipe.act_scale_group_blocks(),
                    ..Default::default()
                };
                pipe.launches.push(ProjLaunch {
                    kernel: ProjKernelSpec::BlockQuantize(act_spec, act_opts),
                    args: vec![joined_slot],
                    rets: act_bq_rets,
                    arg_views: Vec::new(),
                    ret_views: Vec::new(),
                    use_pdl: self.uses_pdl,
                });

                self.push_quant_weight(
                    &mut pipe,
                    wd_slot,
                    self.grad_dtype_down,
                    h,
                    self.n_down,
                    None,
                    true,
                    self.save_codes,
                    Some((wd_codes, wd_scales)),
                    wd_w_pair,
                );

                // Down product (`hidden @ w_down -> y`).
                let mut dn_args = vec![h_codes, wd_codes];
                if let Some(off) = offsets_slot {
                    dn_args.push(off);
                }
                dn_args.extend([h_scales, wd_scales]);
                let dn_gemm = self.gemm_plan(
                    fwd_kind,
                    self.m,
                    self.n_down,
                    h,
                    self.groups,
                    io_to_gemm_out(self.out_dtype),
                    1,
                    false,
                    false,
                );
                pipe.launches.push(ProjLaunch {
                    kernel: ProjKernelSpec::Gemm(dn_gemm),
                    args: dn_args,
                    rets: vec![y_slot],
                    arg_views: Vec::new(),
                    ret_views: Vec::new(),
                    use_pdl: self.uses_pdl,
                });
            }

            (ProjDirection::Bwd, ProjForm::Single) => {
                // Live minimal operand order:
                //   if want_dx: w0_w_codes, w0_w_scales, (w1_w_codes, w1_w_scales if banks==2)
                //   if want_dw || want_dw_up: x_t_codes, x_t_scales
                //   cotangent:
                //     if !quantized_cotangent: dy0 [M, bank_n], (dy1 [M, bank_n] if banks==2)
                //     if quantized_cotangent:
                //       if want_dx: dy0_codes, dy0_scales, (dy1_codes, dy1_scales if banks==2)
                //       if want_dw: dy0_t_codes, dy0_t_scales
                //       if banks==2 && want_dw_up: dy1_t_codes, dy1_t_scales
                //   if grouped: group_offsets [G+1]
                //   if nvfp4:
                //     dy_tscale
                //     if want_dx: w0_tscale
                //     if want_dw: x_tscale
                let bank_n = self.n / u32::from(self.banks);
                let mut next_op = 0u32;
                let mut take_op = || -> LaunchSlot {
                    let s = LaunchSlot::Operand(next_op);
                    next_op += 1;
                    s
                };
                let w0_w = self.want_dx.then(|| (take_op(), take_op()));
                let w1_w = (self.want_dx && self.banks == 2).then(|| (take_op(), take_op()));
                let x_t = (self.want_dw || self.want_dw_up).then(|| (take_op(), take_op()));

                let (raw_dy0, raw_dy1, pre_dy0_r, pre_dy1_r, pre_dy0_c, pre_dy1_c) =
                    if !self.quantized_cotangent {
                        let d0 = take_op();
                        let d1 = (self.banks == 2).then(&mut take_op);
                        (Some(d0), d1, None, None, None, None)
                    } else {
                        let r0 = self.want_dx.then(|| (take_op(), take_op()));
                        let r1 = (self.want_dx && self.banks == 2).then(|| (take_op(), take_op()));
                        let c0 = self.want_dw.then(|| (take_op(), take_op()));
                        let c1 = (self.banks == 2 && self.want_dw_up).then(|| (take_op(), take_op()));
                        (None, None, r0, r1, c0, c1)
                    };
                let offsets_slot = self.grouped.then(&mut take_op);
                let dy_ts = is_nv.then(&mut take_op);
                let w0_ts = (is_nv && self.want_dx).then(&mut take_op);
                let x_ts = (is_nv && self.want_dw).then(&mut take_op);

                // Results (ONLY live requested cotangents):
                let dx_slot = if self.want_dx {
                    Some(pipe.push_result(tensor_desc(
                        io_to_wire_dtype(self.io_dtype),
                        vec![u64::from(self.m), u64::from(self.k)],
                    ))?)
                } else {
                    None
                };
                let dw0_slot = if self.want_dw {
                    let dims = match g_opt {
                        Some(g) => vec![u64::from(g), u64::from(self.k), u64::from(bank_n)],
                        None => vec![u64::from(self.k), u64::from(bank_n)],
                    };
                    Some(pipe.push_result(tensor_desc(io_to_wire_dtype(self.grad_dtype), dims))?)
                } else {
                    None
                };
                let dw1_slot = if self.banks == 2 && self.want_dw_up {
                    let dims = match g_opt {
                        Some(g) => vec![u64::from(g), u64::from(self.k), u64::from(bank_n)],
                        None => vec![u64::from(self.k), u64::from(bank_n)],
                    };
                    Some(pipe.push_result(tensor_desc(io_to_wire_dtype(self.grad_dtype_up), dims))?)
                } else {
                    None
                };

                // Quantize raw `dY` into Scratch if `!quantized_cotangent`.
                let (dy0_r, dy0_c) = if let Some(d0) = raw_dy0 {
                    let need_r = self.want_dx;
                    let need_c = self.want_dw;
                    let r_out = if need_r {
                        Some((
                            pipe.alloc_scratch(codes_desc(self.recipe, None, self.m, bank_n))?,
                            pipe.alloc_scratch(scales_desc(self.recipe, None, self.m, bank_n))?,
                        ))
                    } else {
                        None
                    };
                    let c_out = if need_c {
                        Some((
                            pipe.alloc_scratch(codes_desc(self.recipe, None, bank_n, self.m))?,
                            pipe.alloc_scratch(scales_desc(self.recipe, None, bank_n, self.m))?,
                        ))
                    } else {
                        None
                    };
                    self.push_quant_2d(
                        &mut pipe,
                        d0,
                        self.out_dtype,
                        dy_ts,
                        need_r,
                        need_c,
                        r_out,
                        c_out,
                    );
                    (r_out, c_out)
                } else {
                    (pre_dy0_r, pre_dy0_c)
                };

                let (dy1_r, dy1_c) = if let Some(d1) = raw_dy1 {
                    let need_r = self.want_dx;
                    let need_c = self.want_dw_up;
                    let r_out = if need_r {
                        Some((
                            pipe.alloc_scratch(codes_desc(self.recipe, None, self.m, bank_n))?,
                            pipe.alloc_scratch(scales_desc(self.recipe, None, self.m, bank_n))?,
                        ))
                    } else {
                        None
                    };
                    let c_out = if need_c {
                        Some((
                            pipe.alloc_scratch(codes_desc(self.recipe, None, bank_n, self.m))?,
                            pipe.alloc_scratch(scales_desc(self.recipe, None, bank_n, self.m))?,
                        ))
                    } else {
                        None
                    };
                    self.push_quant_2d(
                        &mut pipe,
                        d1,
                        self.out_dtype,
                        None,
                        need_r,
                        need_c,
                        r_out,
                        c_out,
                    );
                    (r_out, c_out)
                } else {
                    (pre_dy1_r, pre_dy1_c)
                };

                // `dX`: bank 0 writes `Result(dx)`, bank 1 (if `banks == 2`) accumulates in-place!
                if let (Some(dx_res), Some((d0c, d0s)), Some((w0c, w0s))) = (dx_slot, dy0_r, w0_w) {
                    let mut args = vec![d0c, w0c];
                    if let Some(off) = offsets_slot {
                        args.push(off);
                    }
                    args.extend([d0s, w0s]);
                    if let (Some(a_ts), Some(b_ts)) = (dy_ts, w0_ts) {
                        args.push(a_ts);
                        args.push(b_ts);
                    }
                    let g0 = self.gemm_plan(
                        fwd_kind,
                        self.m,
                        self.k,
                        bank_n,
                        self.groups,
                        io_to_gemm_out(self.io_dtype),
                        1,
                        false,
                        is_nv,
                    );
                    pipe.launches.push(ProjLaunch {
                        kernel: ProjKernelSpec::Gemm(g0),
                        args,
                        rets: vec![dx_res],
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        use_pdl: self.uses_pdl,
                    });
                    if let (Some((d1c, d1s)), Some((w1c, w1s))) = (dy1_r, w1_w) {
                        let mut args1 = vec![d1c, w1c];
                        if let Some(off) = offsets_slot {
                            args1.push(off);
                        }
                        args1.extend([d1s, w1s, dx_res]);
                        let g1 = self.gemm_plan(
                            fwd_kind,
                            self.m,
                            self.k,
                            bank_n,
                            self.groups,
                            io_to_gemm_out(self.io_dtype),
                            1,
                            true,
                            false,
                        );
                        pipe.launches.push(ProjLaunch {
                            kernel: ProjKernelSpec::Gemm(g1),
                            args: args1,
                            rets: vec![dx_res],
                            arg_views: Vec::new(),
                            ret_views: Vec::new(),
                            use_pdl: self.uses_pdl,
                        });
                    }
                }

                // `dW0` (and `dW1` if `banks == 2 && want_dw_up`):
                // Dense: `Dense(A=x_t[K,M], B=dy_t[bank_n,M]) -> [K, bank_n]`
                // Grouped: `GroupedTgmm(A=x_t[K,M], B=dy_t[bank_n,M], offsets) -> [G, K, bank_n]`
                // Note: for `GroupedTgmm`, `req.m = M, req.n = K, req.k = bank_n`.
                let push_dw = |pipe: &mut ProjPipeline,
                               xc: LaunchSlot,
                               xs: LaunchSlot,
                               dc: LaunchSlot,
                               ds: LaunchSlot,
                               dw_res: LaunchSlot,
                               gdtype: ReductionIoDType| {
                    let mut args = vec![xc, dc];
                    if let Some(off) = offsets_slot {
                        args.push(off);
                    }
                    args.extend([xs, ds]);
                    if let (Some(a_ts), Some(b_ts)) = (x_ts, dy_ts) {
                        args.push(a_ts);
                        args.push(b_ts);
                    }
                    let (gm, gn, gk) = if self.grouped {
                        (self.m, self.k, bank_n)
                    } else {
                        (self.k, bank_n, self.m)
                    };
                    let g = self.gemm_plan(
                        dw_kind,
                        gm,
                        gn,
                        gk,
                        self.groups,
                        io_to_gemm_out(gdtype),
                        1,
                        false,
                        is_nv,
                    );
                    pipe.launches.push(ProjLaunch {
                        kernel: ProjKernelSpec::Gemm(g),
                        args,
                        rets: vec![dw_res],
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        use_pdl: self.uses_pdl,
                    });
                };
                if let (Some((xc, xs)), Some((dc, ds)), Some(dw0)) = (x_t, dy0_c, dw0_slot) {
                    push_dw(&mut pipe, xc, xs, dc, ds, dw0, self.grad_dtype);
                }
                if let (Some((xc, xs)), Some((dc, ds)), Some(dw1)) = (x_t, dy1_c, dw1_slot) {
                    push_dw(&mut pipe, xc, xs, dc, ds, dw1, self.grad_dtype_up);
                }
            }

            (ProjDirection::Bwd, ProjForm::GatedChain) => {
                // Live minimal operand order:
                //   need_first = want_dx || want_dw || want_dw_up
                //   if need_first: wd_w_codes, wd_w_scales
                //   if want_dx: wg_w_codes, wg_w_scales, wu_w_codes, wu_w_scales
                //   if want_dw || want_dw_up: x_t_codes, x_t_scales
                //   if need_first || (want_dw_down && !keep_activation): joined [M, 2*H]
                //   if want_dw_down && keep_activation: kept [M, H]
                //   dy [M, N_down]
                //   if grouped: group_offsets [G+1]
                let h = self.n;
                let need_first = self.want_dx || self.want_dw || self.want_dw_up;
                let need_joined = need_first || (self.want_dw_down && !self.keep_activation);
                let mut next_op = 0u32;
                let mut take_op = || -> LaunchSlot {
                    let s = LaunchSlot::Operand(next_op);
                    next_op += 1;
                    s
                };
                let wd_w = need_first.then(|| (take_op(), take_op()));
                let wg_w = self.want_dx.then(|| (take_op(), take_op()));
                let wu_w = self.want_dx.then(|| (take_op(), take_op()));
                let x_t = (self.want_dw || self.want_dw_up).then(|| (take_op(), take_op()));
                let joined_slot = need_joined.then(&mut take_op);
                let kept_slot = (self.want_dw_down && self.keep_activation).then(&mut take_op);
                let dy_slot = take_op();
                let offsets_slot = self.grouped.then(&mut take_op);

                // Results (ONLY live requested cotangents):
                let dx_slot = if self.want_dx {
                    Some(pipe.push_result(tensor_desc(
                        io_to_wire_dtype(self.io_dtype),
                        vec![u64::from(self.m), u64::from(self.k)],
                    ))?)
                } else {
                    None
                };
                let dw_gate_slot = if self.want_dw {
                    let dims = match g_opt {
                        Some(g) => vec![u64::from(g), u64::from(self.k), u64::from(h)],
                        None => vec![u64::from(self.k), u64::from(h)],
                    };
                    Some(pipe.push_result(tensor_desc(io_to_wire_dtype(self.grad_dtype), dims))?)
                } else {
                    None
                };
                let dw_up_slot = if self.want_dw_up {
                    let dims = match g_opt {
                        Some(g) => vec![u64::from(g), u64::from(self.k), u64::from(h)],
                        None => vec![u64::from(self.k), u64::from(h)],
                    };
                    Some(pipe.push_result(tensor_desc(io_to_wire_dtype(self.grad_dtype_up), dims))?)
                } else {
                    None
                };
                let dw_down_slot = if self.want_dw_down {
                    let dims = match g_opt {
                        Some(g) => vec![u64::from(g), u64::from(h), u64::from(self.n_down)],
                        None => vec![u64::from(h), u64::from(self.n_down)],
                    };
                    Some(pipe.push_result(tensor_desc(
                        io_to_wire_dtype(self.grad_dtype_down),
                        dims,
                    ))?)
                } else {
                    None
                };

                // 1. Quantize `dy [M, N_down]` (dual if `need_first && want_dw_down`).
                let dy_r = if need_first {
                    Some((
                        pipe.alloc_scratch(codes_desc(self.recipe, None, self.m, self.n_down))?,
                        pipe.alloc_scratch(scales_desc(self.recipe, None, self.m, self.n_down))?,
                    ))
                } else {
                    None
                };
                let dy_c = if self.want_dw_down {
                    Some((
                        pipe.alloc_scratch(codes_desc(self.recipe, None, self.n_down, self.m))?,
                        pipe.alloc_scratch(scales_desc(self.recipe, None, self.n_down, self.m))?,
                    ))
                } else {
                    None
                };
                self.push_quant_2d(
                    &mut pipe,
                    dy_slot,
                    self.out_dtype,
                    None,
                    need_first,
                    self.want_dw_down,
                    dy_r,
                    dy_c,
                );

                // 2. Down `dW_down` via `mx_quantize.gated(..., transpose=true)` (or `kept`).
                if let (Some((dyc, dys)), Some(dw_dn)) = (dy_c, dw_down_slot) {
                    let ht_c = pipe.alloc_scratch(codes_desc(self.recipe, None, h, self.m))?;
                    let ht_s = pipe.alloc_scratch(scales_desc(self.recipe, None, h, self.m))?;
                    if let Some(ks) = kept_slot {
                        self.push_quant_2d(
                            &mut pipe,
                            ks,
                            self.out_dtype,
                            None,
                            false,
                            true,
                            None,
                            Some((ht_c, ht_s)),
                        );
                    } else {
                        let act_prog = activation_fwd_program(self.activation, self.out_dtype)?;
                        let ht_spec = self.bq_spec(self.out_dtype, true, false, false, None);
                        let ht_opts = BlockQuantizePlanOpts {
                            prologue: Some(act_prog),
                            input_parts: 2,
                            scale_group_blocks: self.recipe.act_scale_group_blocks(),
                            ..Default::default()
                        };
                        pipe.launches.push(ProjLaunch {
                            kernel: ProjKernelSpec::BlockQuantize(ht_spec, ht_opts),
                            args: vec![joined_slot.expect("joined slot")],
                            rets: vec![ht_c, ht_s],
                            arg_views: Vec::new(),
                            ret_views: Vec::new(),
                            use_pdl: self.uses_pdl,
                        });
                    }
                    let mut dn_dw_args = vec![ht_c, dyc];
                    if let Some(off) = offsets_slot {
                        dn_dw_args.push(off);
                    }
                    dn_dw_args.extend([ht_s, dys]);
                    let (gm, gn, gk) = if self.grouped {
                        (self.m, h, self.n_down)
                    } else {
                        (h, self.n_down, self.m)
                    };
                    let g = self.gemm_plan(
                        dw_kind,
                        gm,
                        gn,
                        gk,
                        self.groups,
                        io_to_gemm_out(self.grad_dtype_down),
                        1,
                        false,
                        false,
                    );
                    pipe.launches.push(ProjLaunch {
                        kernel: ProjKernelSpec::Gemm(g),
                        args: dn_dw_args,
                        rets: vec![dw_dn],
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        use_pdl: self.uses_pdl,
                    });
                }

                // 3. Down `d_activated`, activation pullback `(d_gate, d_up)`, and gate/up backward.
                if let (Some((dyc, dys)), Some((wdc, wds))) = (dy_r, wd_w) {
                    let d_act = pipe.alloc_scratch(tensor_desc(
                        io_to_wire_dtype(self.out_dtype),
                        vec![u64::from(self.m), u64::from(h)],
                    ))?;
                    let mut dact_args = vec![dyc, wdc];
                    if let Some(off) = offsets_slot {
                        dact_args.push(off);
                    }
                    dact_args.extend([dys, wds]);
                    let dact_g = self.gemm_plan(
                        fwd_kind,
                        self.m,
                        h,
                        self.n_down,
                        self.groups,
                        io_to_gemm_out(self.out_dtype),
                        1,
                        false,
                        false,
                    );
                    pipe.launches.push(ProjLaunch {
                        kernel: ProjKernelSpec::Gemm(dact_g),
                        args: dact_args,
                        rets: vec![d_act],
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        use_pdl: self.uses_pdl,
                    });

                    let emit_dg = self.want_dx || self.want_dw;
                    let emit_du = self.want_dx || self.want_dw_up;
                    let (rm_prog, rm_outs) =
                        activation_bwd_program(self.activation, self.out_dtype, emit_dg, emit_du)?;
                    let dg_buf = if emit_dg {
                        Some(pipe.alloc_scratch(tensor_desc(
                            io_to_wire_dtype(self.out_dtype),
                            vec![u64::from(self.m), u64::from(h)],
                        ))?)
                    } else {
                        None
                    };
                    let du_buf = if emit_du {
                        Some(pipe.alloc_scratch(tensor_desc(
                            io_to_wire_dtype(self.out_dtype),
                            vec![u64::from(self.m), u64::from(h)],
                        ))?)
                    } else {
                        None
                    };
                    let mut rm_rets = Vec::new();
                    if let Some(s) = dg_buf {
                        rm_rets.push(s);
                    }
                    if let Some(s) = du_buf {
                        rm_rets.push(s);
                    }
                    pipe.launches.push(ProjLaunch {
                        kernel: ProjKernelSpec::RowMap(
                            RowMapSpec {
                                target_sm: self.target_sm,
                                accurate: self.accurate,
                                uses_pdl: self.uses_pdl,
                                threads_per_block: 0,
                                row_width_hint: h,
                            },
                            rm_prog,
                            rm_outs,
                        ),
                        args: vec![joined_slot.expect("joined slot"), d_act],
                        rets: rm_rets,
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        use_pdl: self.uses_pdl,
                    });

                    let (dg_r, dg_c) = if let Some(dg) = dg_buf {
                        let r_out = if self.want_dx {
                            Some((
                                pipe.alloc_scratch(codes_desc(self.recipe, None, self.m, h))?,
                                pipe.alloc_scratch(scales_desc(self.recipe, None, self.m, h))?,
                            ))
                        } else {
                            None
                        };
                        let c_out = if self.want_dw {
                            Some((
                                pipe.alloc_scratch(codes_desc(self.recipe, None, h, self.m))?,
                                pipe.alloc_scratch(scales_desc(self.recipe, None, h, self.m))?,
                            ))
                        } else {
                            None
                        };
                        self.push_quant_2d(
                            &mut pipe,
                            dg,
                            self.out_dtype,
                            None,
                            self.want_dx,
                            self.want_dw,
                            r_out,
                            c_out,
                        );
                        (r_out, c_out)
                    } else {
                        (None, None)
                    };
                    let (du_r, du_c) = if let Some(du) = du_buf {
                        let r_out = if self.want_dx {
                            Some((
                                pipe.alloc_scratch(codes_desc(self.recipe, None, self.m, h))?,
                                pipe.alloc_scratch(scales_desc(self.recipe, None, self.m, h))?,
                            ))
                        } else {
                            None
                        };
                        let c_out = if self.want_dw_up {
                            Some((
                                pipe.alloc_scratch(codes_desc(self.recipe, None, h, self.m))?,
                                pipe.alloc_scratch(scales_desc(self.recipe, None, h, self.m))?,
                            ))
                        } else {
                            None
                        };
                        self.push_quant_2d(
                            &mut pipe,
                            du,
                            self.out_dtype,
                            None,
                            self.want_dx,
                            self.want_dw_up,
                            r_out,
                            c_out,
                        );
                        (r_out, c_out)
                    } else {
                        (None, None)
                    };

                    if let (Some(dx_res), Some((dgc, dgs)), Some((wgc, wgs)), Some((duc, dus)), Some((wuc, wus))) =
                        (dx_slot, dg_r, wg_w, du_r, wu_w)
                    {
                        let mut a0 = vec![dgc, wgc];
                        if let Some(off) = offsets_slot {
                            a0.push(off);
                        }
                        a0.extend([dgs, wgs]);
                        let g0 = self.gemm_plan(
                            fwd_kind,
                            self.m,
                            self.k,
                            h,
                            self.groups,
                            io_to_gemm_out(self.io_dtype),
                            1,
                            false,
                            false,
                        );
                        pipe.launches.push(ProjLaunch {
                            kernel: ProjKernelSpec::Gemm(g0),
                            args: a0,
                            rets: vec![dx_res],
                            arg_views: Vec::new(),
                            ret_views: Vec::new(),
                            use_pdl: self.uses_pdl,
                        });
                        let mut a1 = vec![duc, wuc];
                        if let Some(off) = offsets_slot {
                            a1.push(off);
                        }
                        a1.extend([dus, wus, dx_res]);
                        let g1 = self.gemm_plan(
                            fwd_kind,
                            self.m,
                            self.k,
                            h,
                            self.groups,
                            io_to_gemm_out(self.io_dtype),
                            1,
                            true,
                            false,
                        );
                        pipe.launches.push(ProjLaunch {
                            kernel: ProjKernelSpec::Gemm(g1),
                            args: a1,
                            rets: vec![dx_res],
                            arg_views: Vec::new(),
                            ret_views: Vec::new(),
                            use_pdl: self.uses_pdl,
                        });
                    }

                    let push_dw_gu = |pipe: &mut ProjPipeline,
                                      xc: LaunchSlot,
                                      xs: LaunchSlot,
                                      dc: LaunchSlot,
                                      ds: LaunchSlot,
                                      dw_res: LaunchSlot,
                                      gdtype: ReductionIoDType| {
                        let mut args = vec![xc, dc];
                        if let Some(off) = offsets_slot {
                            args.push(off);
                        }
                        args.extend([xs, ds]);
                        let (gm, gn, gk) = if self.grouped {
                            (self.m, self.k, h)
                        } else {
                            (self.k, h, self.m)
                        };
                        let g = self.gemm_plan(
                            dw_kind,
                            gm,
                            gn,
                            gk,
                            self.groups,
                            io_to_gemm_out(gdtype),
                            1,
                            false,
                            false,
                        );
                        pipe.launches.push(ProjLaunch {
                            kernel: ProjKernelSpec::Gemm(g),
                            args,
                            rets: vec![dw_res],
                            arg_views: Vec::new(),
                            ret_views: Vec::new(),
                            use_pdl: self.uses_pdl,
                        });
                    };
                    if let (Some((xc, xs)), Some((dc, ds)), Some(dwg)) = (x_t, dg_c, dw_gate_slot) {
                        push_dw_gu(&mut pipe, xc, xs, dc, ds, dwg, self.grad_dtype);
                    }
                    if let (Some((xc, xs)), Some((dc, ds)), Some(dwu)) = (x_t, du_c, dw_up_slot) {
                        push_dw_gu(&mut pipe, xc, xs, dc, ds, dwu, self.grad_dtype_up);
                    }
                }
            }
        }
        Ok(pipe)
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate().map_err(XlaError::Wire)?;
        let mut out = write_plan_header(
            MAGIC_STAGE4_PROJ_PLAN,
            self.target_sm,
            self.max_smem_bytes,
            self.sm_count,
        );
        write_wire(&mut out, &self.direction)?;
        write_wire(&mut out, &self.recipe)?;
        write_wire(&mut out, &self.form)?;
        write_wire(&mut out, &self.activation)?;
        write_wire(&mut out, &self.io_dtype)?;
        write_wire(&mut out, &self.out_dtype)?;
        write_wire(&mut out, &self.grad_dtype)?;
        write_wire(&mut out, &self.grad_dtype_up)?;
        write_wire(&mut out, &self.grad_dtype_down)?;
        write_wire(&mut out, &self.rounded_to)?;
        out.push(self.banks);
        write_wire(&mut out, &self.m)?;
        write_wire(&mut out, &self.k)?;
        write_wire(&mut out, &self.n)?;
        write_wire(&mut out, &self.n_down)?;
        write_wire(&mut out, &self.groups)?;
        let flags = pack_flags_u16(&[
            self.grouped,
            self.save_codes,
            self.keep_activation,
            self.want_dx,
            self.want_dw,
            self.want_dw_up,
            self.want_dw_down,
            self.quantized_cotangent,
            self.accurate,
            self.uses_pdl,
            self.standalone_scratch_tma,
        ]);
        write_wire(&mut out, &flags)?;
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let (mut cur, target_sm, max_smem_bytes, sm_count) =
            read_plan_header(bytes, MAGIC_STAGE4_PROJ_PLAN, "stage4_proj")?;
        let direction: ProjDirection = cur.read_wire()?;
        let recipe: ProjRecipe = cur.read_wire()?;
        let form: ProjForm = cur.read_wire()?;
        let activation: ProjActivation = cur.read_wire()?;
        let io_dtype: ReductionIoDType = cur.read_wire()?;
        let out_dtype: ReductionIoDType = cur.read_wire()?;
        let grad_dtype: ReductionIoDType = cur.read_wire()?;
        let grad_dtype_up: ReductionIoDType = cur.read_wire()?;
        let grad_dtype_down: ReductionIoDType = cur.read_wire()?;
        let rounded_to: Option<ReductionIoDType> = cur.read_wire()?;
        let banks = cur.read_u8()?;
        let m = cur.read_u32()?;
        let k = cur.read_u32()?;
        let n = cur.read_u32()?;
        let n_down = cur.read_u32()?;
        let groups = cur.read_u32()?;
        let flags = cur.read_flags_u16(11, "Stage4ProjPlan")?;
        cur.finish()?;
        let plan = Self {
            target_sm,
            max_smem_bytes,
            sm_count,
            direction,
            recipe,
            form,
            activation,
            io_dtype,
            out_dtype,
            grad_dtype,
            grad_dtype_up,
            grad_dtype_down,
            rounded_to,
            banks,
            m,
            k,
            n,
            n_down,
            groups,
            grouped: (flags & (1 << 0)) != 0,
            save_codes: (flags & (1 << 1)) != 0,
            keep_activation: (flags & (1 << 2)) != 0,
            want_dx: (flags & (1 << 3)) != 0,
            want_dw: (flags & (1 << 4)) != 0,
            want_dw_up: (flags & (1 << 5)) != 0,
            want_dw_down: (flags & (1 << 6)) != 0,
            quantized_cotangent: (flags & (1 << 7)) != 0,
            accurate: (flags & (1 << 8)) != 0,
            uses_pdl: (flags & (1 << 9)) != 0,
            standalone_scratch_tma: (flags & (1 << 10)) != 0,
        };
        plan.validate().map_err(XlaError::Wire)?;
        Ok(plan)
    }
}

fn bq_opts_ref<'a>(opts: &'a BlockQuantizePlanOpts) -> BlockQuantizeOptions<'a> {
    BlockQuantizeOptions {
        prologue: opts.prologue.as_ref(),
        input_parts: opts.input_parts,
        decoded_dtype: opts.decoded_dtype,
        kept_dtype: opts.kept_dtype,
        scale_group_blocks: opts.scale_group_blocks,
        slices: opts.slices.as_slice(),
        slice_planes: opts.slice_planes,
        per_row_46_mae: opts.per_row_46_mae,
        row_width_hint: opts.row_width_hint,
        ceil_pow2_scale: opts.ceil_pow2_scale,
        block_2d_128: opts.block_2d_128,
    }
}

fn build_proj_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
    standalone_scratch_tma: bool,
) -> Result<Result<Stage4ProjPlan, String>, XlaError> {
    let direction = match req.composite_name.as_str() {
        COMPOSITE_PROJ_FWD => ProjDirection::Fwd,
        COMPOSITE_PROJ_BWD => ProjDirection::Bwd,
        other => return Ok(Err(format!("unknown proj composite {other:?}"))),
    };
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let recipe = match ProjRecipe::from_str_name(attrs.take_req_str("recipe")?) {
        Ok(r) => r,
        Err(why) => return Ok(Err(why)),
    };
    let form = match ProjForm::from_str_name(attrs.take_str("form")?.unwrap_or("single")) {
        Ok(f) => f,
        Err(why) => return Ok(Err(why)),
    };
    let activation = match ProjActivation::from_str_name(attrs.take_str("activation")?.unwrap_or("swiglu")) {
        Ok(a) => a,
        Err(why) => return Ok(Err(why)),
    };
    let out_dtype = match parse_io_dtype(attrs.take_req_str("out_dtype")?) {
        Ok(dt) => dt,
        Err(why) => return Ok(Err(why)),
    };
    let grouped = attrs.take_bool("grouped", false)?;
    let default_banks = if matches!(form, ProjForm::GatedChain) { 2u32 } else { 1u32 };
    let banks_u32 = attrs.take_u32("banks", default_banks)?;
    let Ok(banks) = u8::try_from(banks_u32) else {
        return Ok(Err(format!("proj banks={banks_u32} exceeds u8")));
    };
    let rounded_to = match attrs.take_str("rounded_to")? {
        Some(s) => match parse_io_dtype(s) {
            Ok(dt) => Some(dt),
            Err(why) => return Ok(Err(why)),
        },
        None => None,
    };
    let save_codes = attrs.take_bool("save_codes", true)?;
    let keep_activation = attrs.take_bool("keep_activation", false)?;
    let accurate = attrs.take_bool("accurate", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;

    let (grad_dtype, grad_dtype_up, grad_dtype_down, want_dx, want_dw, want_dw_up, want_dw_down, quantized_cotangent, explicit_io_dtype) =
        match direction {
            ProjDirection::Fwd => {
                if req.operands.len() < 2 {
                    return Ok(Err("rime.proj_fwd requires at least X and W operands".into()));
                }
                let Some(x_dt) = wire_dtype_to_io_dtype(req.operands[0].dtype) else {
                    return Ok(Err(format!("unsupported proj_fwd X dtype {:?}", req.operands[0].dtype)));
                };
                let Some(w0_dt) = wire_dtype_to_io_dtype(req.operands[1].dtype) else {
                    return Ok(Err(format!("unsupported proj_fwd W dtype {:?}", req.operands[1].dtype)));
                };
                let w1_dt = if banks == 2 {
                    let Some(dt) = req.operands.get(2).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) else {
                        return Ok(Err("rime.proj_fwd banks=2 missing/unsupported W1 operand".into()));
                    };
                    dt
                } else {
                    w0_dt
                };
                let wd_dt = if matches!(form, ProjForm::GatedChain) {
                    let Some(dt) = req.operands.get(3).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) else {
                        return Ok(Err("rime.proj_fwd gated_chain missing/unsupported W_down operand".into()));
                    };
                    dt
                } else {
                    w0_dt
                };
                (w0_dt, w1_dt, wd_dt, false, false, false, false, false, Some(x_dt))
            }
            ProjDirection::Bwd => {
                let gd = match parse_io_dtype(attrs.take_req_str("grad_dtype")?) {
                    Ok(dt) => dt,
                    Err(why) => return Ok(Err(why)),
                };
                let gd_up = match attrs.take_str("grad_dtype_up")? {
                    Some(s) => match parse_io_dtype(s) {
                        Ok(dt) => dt,
                        Err(why) => return Ok(Err(why)),
                    },
                    None => gd,
                };
                let gd_dn = match attrs.take_str("grad_dtype_down")? {
                    Some(s) => match parse_io_dtype(s) {
                        Ok(dt) => dt,
                        Err(why) => return Ok(Err(why)),
                    },
                    None => gd,
                };
                let want_dx = attrs.take_bool("want_dx", true)?;
                let want_dw = attrs.take_bool("want_dw", true)?;
                let want_dw_up = attrs.take_bool(
                    "want_dw_up",
                    (banks == 2 || matches!(form, ProjForm::GatedChain)) && want_dw,
                )?;
                let want_dw_down = attrs.take_bool(
                    "want_dw_down",
                    matches!(form, ProjForm::GatedChain) && want_dw,
                )?;
                let quantized_cotangent = attrs.take_bool("quantized_cotangent", false)?;
                let x_dt = match attrs.take_str("x_dtype")? {
                    Some(s) => match parse_io_dtype(s) {
                        Ok(dt) => Some(dt),
                        Err(why) => return Ok(Err(why)),
                    },
                    None => {
                        if want_dx && !(results_optional && req.results.is_empty()) {
                            req.results.first().and_then(|r| wire_dtype_to_io_dtype(r.dtype))
                        } else {
                            Some(out_dtype)
                        }
                    }
                };
                (gd, gd_up, gd_dn, want_dx, want_dw, want_dw_up, want_dw_down, quantized_cotangent, x_dt)
            }
        };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let Some(io_dtype) = explicit_io_dtype else {
        return Ok(Err("cannot infer x_dtype for proj composite".into()));
    };

    // Infer `(m, k, n, n_down, groups)` strictly from the composite's operand descriptors.
    let (m, k, n, n_down, groups) = match (direction, form) {
        (ProjDirection::Fwd, ProjForm::Single) => {
            if req.operands[0].dims.len() != 2 {
                return Ok(Err("proj_fwd X must be rank 2 [M, K]".into()));
            }
            let w0 = &req.operands[1];
            let expected_w_rank = if grouped { 3 } else { 2 };
            if w0.dims.len() != expected_w_rank {
                return Ok(Err(format!("proj_fwd W must have rank {expected_w_rank}")));
            }
            let (g_raw, wk, wn0) = if grouped {
                (w0.dims[0], w0.dims[1], w0.dims[2])
            } else {
                (1u64, w0.dims[0], w0.dims[1])
            };
            if wk != req.operands[0].dims[1] {
                return Ok(Err("proj_fwd X K dimension disagrees with W K dimension".into()));
            }
            let total_n = if banks == 2 {
                let Some(w1) = req.operands.get(2) else {
                    return Ok(Err("proj_fwd banks=2 missing W1 operand".into()));
                };
                if w1.dims != w0.dims {
                    return Ok(Err("proj_fwd banks=2 requires W1 to match W0 shape".into()));
                }
                wn0.saturating_mul(2)
            } else {
                wn0
            };
            let (Ok(m), Ok(k), Ok(n), Ok(g)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(req.operands[0].dims[1], "K"),
                positive_u32_dim(total_n, "N"),
                positive_u32_dim(g_raw, "G"),
            ) else {
                return Ok(Err("proj_fwd dimensions invalid or exceed u32".into()));
            };
            (m, k, n, 0u32, g)
        }
        (ProjDirection::Fwd, ProjForm::GatedChain) => {
            if req.operands.len() < 4 || req.operands[0].dims.len() != 2 {
                return Ok(Err("proj_fwd gated_chain requires X, W_gate, W_up, W_down".into()));
            }
            let expected_w_rank = if grouped { 3 } else { 2 };
            let (wg, wu, wd) = (&req.operands[1], &req.operands[2], &req.operands[3]);
            if wg.dims.len() != expected_w_rank || wu.dims != wg.dims || wd.dims.len() != expected_w_rank {
                return Ok(Err("proj_fwd gated_chain weight ranks/shapes invalid".into()));
            }
            let (g_raw, wk, h_raw, wd_h, wd_n) = if grouped {
                if wd.dims[0] != wg.dims[0] {
                    return Ok(Err("proj_fwd gated_chain group counts disagree".into()));
                }
                (wg.dims[0], wg.dims[1], wg.dims[2], wd.dims[1], wd.dims[2])
            } else {
                (1u64, wg.dims[0], wg.dims[1], wd.dims[0], wd.dims[1])
            };
            if wk != req.operands[0].dims[1] || wd_h != h_raw {
                return Ok(Err("proj_fwd gated_chain inner dimensions disagree".into()));
            }
            let (Ok(m), Ok(k), Ok(h), Ok(nd), Ok(g)) = (
                positive_u32_dim(req.operands[0].dims[0], "M"),
                positive_u32_dim(wk, "K"),
                positive_u32_dim(h_raw, "H"),
                positive_u32_dim(wd_n, "N_down"),
                positive_u32_dim(g_raw, "G"),
            ) else {
                return Ok(Err("proj_fwd gated_chain dimensions invalid or exceed u32".into()));
            };
            (m, k, h, nd, g)
        }
        (ProjDirection::Bwd, ProjForm::Single) => {
            let mut idx = 0usize;
            let w0_w_desc = want_dx.then(|| {
                let d = req.operands.get(idx);
                idx += 2;
                d
            }).flatten();
            if want_dx && banks == 2 {
                idx += 2;
            }
            let x_t_desc = (want_dw || want_dw_up).then(|| {
                let d = req.operands.get(idx);
                idx += 2;
                d
            }).flatten();
            let (dy0_desc, dy0_is_t) = if !quantized_cotangent {
                let d = req.operands.get(idx);
                idx += usize::from(banks);
                (d, false)
            } else if want_dx {
                let d = req.operands.get(idx);
                idx += 2 * usize::from(banks)
                    + 2 * usize::from(want_dw)
                    + 2 * usize::from(banks == 2 && want_dw_up);
                (d, false)
            } else {
                let d = req.operands.get(idx);
                idx += 2 * usize::from(want_dw) + 2 * usize::from(banks == 2 && want_dw_up);
                (d, true)
            };
            let offsets_desc = grouped.then(|| {
                let d = req.operands.get(idx);
                idx += 1;
                d
            }).flatten();
            let pack = if quantized_cotangent { recipe.pack_div() } else { 1 };
            let Some(dy0) = dy0_desc else {
                return Ok(Err("proj_bwd missing cotangent operand".into()));
            };
            if dy0.dims.len() != 2 {
                return Ok(Err("proj_bwd cotangent operand must be rank 2".into()));
            }
            let (m_raw, bank_n_raw) = if dy0_is_t {
                (dy0.dims[1].saturating_mul(recipe.pack_div()), dy0.dims[0])
            } else {
                (dy0.dims[0], dy0.dims[1].saturating_mul(pack))
            };
            let k_raw = if let Some(w0w) = w0_w_desc {
                if grouped {
                    if w0w.dims.len() != 3 {
                        return Ok(Err("proj_bwd grouped w_w_codes must be rank 3".into()));
                    }
                    w0w.dims[1]
                } else {
                    if w0w.dims.len() != 2 {
                        return Ok(Err("proj_bwd dense w_w_codes must be rank 2".into()));
                    }
                    w0w.dims[0]
                }
            } else if let Some(xt) = x_t_desc {
                if xt.dims.len() != 2 {
                    return Ok(Err("proj_bwd x_t_codes must be rank 2".into()));
                }
                xt.dims[0]
            } else {
                return Ok(Err("proj_bwd requires at least one of want_dx/want_dw*".into()));
            };
            let g_raw = if grouped {
                let Some(off) = offsets_desc else {
                    return Ok(Err("grouped proj_bwd missing group_offsets operand".into()));
                };
                if off.dims.len() != 1 || off.dims[0] < 2 {
                    return Ok(Err("grouped proj_bwd group_offsets must be rank-1 [G+1 >= 2]".into()));
                }
                off.dims[0] - 1
            } else {
                1u64
            };
            let (Ok(m), Ok(k), Ok(n), Ok(g)) = (
                positive_u32_dim(m_raw, "M"),
                positive_u32_dim(k_raw, "K"),
                positive_u32_dim(bank_n_raw.saturating_mul(u64::from(banks)), "N"),
                positive_u32_dim(g_raw, "G"),
            ) else {
                return Ok(Err("proj_bwd dimensions invalid or exceed u32".into()));
            };
            (m, k, n, 0u32, g)
        }
        (ProjDirection::Bwd, ProjForm::GatedChain) => {
            let need_first = want_dx || want_dw || want_dw_up;
            let need_joined = need_first || (want_dw_down && !keep_activation);
            let mut idx = 0usize;
            let wd_w_desc = need_first.then(|| {
                let d = req.operands.get(idx);
                idx += 2;
                d
            }).flatten();
            let wg_w_desc = want_dx.then(|| {
                let d = req.operands.get(idx);
                idx += 4;
                d
            }).flatten();
            let x_t_desc = (want_dw || want_dw_up).then(|| {
                let d = req.operands.get(idx);
                idx += 2;
                d
            }).flatten();
            let joined_desc = need_joined.then(|| {
                let d = req.operands.get(idx);
                idx += 1;
                d
            }).flatten();
            let kept_desc = (want_dw_down && keep_activation).then(|| {
                let d = req.operands.get(idx);
                idx += 1;
                d
            }).flatten();
            let dy_desc = req.operands.get(idx);
            idx += 1;
            let offsets_desc = grouped.then(|| req.operands.get(idx)).flatten();

            let Some(dy) = dy_desc else {
                return Ok(Err("proj_bwd gated_chain missing dy operand".into()));
            };
            if dy.dims.len() != 2 {
                return Ok(Err("proj_bwd gated_chain dy must be rank 2 [M, N_down]".into()));
            }
            let (m_raw, nd_raw) = (dy.dims[0], dy.dims[1]);
            let h_raw = if let Some(j) = joined_desc {
                if j.dims.len() != 2 || !j.dims[1].is_multiple_of(2) {
                    return Ok(Err("proj_bwd gated_chain joined must be [M, 2*H]".into()));
                }
                j.dims[1] / 2
            } else if let Some(kp) = kept_desc {
                if kp.dims.len() != 2 {
                    return Ok(Err("proj_bwd gated_chain kept must be [M, H]".into()));
                }
                kp.dims[1]
            } else if let Some(wdw) = wd_w_desc {
                if grouped { wdw.dims[1] } else { wdw.dims[0] }
            } else {
                return Ok(Err("proj_bwd gated_chain cannot determine hidden width H".into()));
            };
            let k_raw = if let Some(wgw) = wg_w_desc {
                if grouped { wgw.dims[1] } else { wgw.dims[0] }
            } else if let Some(xt) = x_t_desc {
                xt.dims[0]
            } else {
                // Only `want_dw_down` is active; `K` is unused by any launch, keep canonical 128.
                128u64
            };
            let g_raw = if grouped {
                let Some(off) = offsets_desc else {
                    return Ok(Err("grouped proj_bwd gated_chain missing group_offsets".into()));
                };
                if off.dims.len() != 1 || off.dims[0] < 2 {
                    return Ok(Err("grouped proj_bwd gated_chain group_offsets must be [G+1 >= 2]".into()));
                }
                off.dims[0] - 1
            } else {
                1u64
            };
            let (Ok(m), Ok(k), Ok(h), Ok(nd), Ok(g)) = (
                positive_u32_dim(m_raw, "M"),
                positive_u32_dim(k_raw, "K"),
                positive_u32_dim(h_raw, "H"),
                positive_u32_dim(nd_raw, "N_down"),
                positive_u32_dim(g_raw, "G"),
            ) else {
                return Ok(Err("proj_bwd gated_chain dimensions invalid or exceed u32".into()));
            };
            (m, k, h, nd, g)
        }
    };

    let plan = Stage4ProjPlan {
        target_sm,
        max_smem_bytes: req.target.smem_per_block_optin,
        sm_count: req.target.sm_count,
        direction,
        recipe,
        form,
        activation,
        io_dtype,
        out_dtype,
        grad_dtype,
        grad_dtype_up,
        grad_dtype_down,
        rounded_to,
        banks,
        m,
        k,
        n,
        n_down,
        groups,
        grouped,
        save_codes,
        keep_activation,
        want_dx,
        want_dw,
        want_dw_up,
        want_dw_down,
        quantized_cotangent,
        accurate,
        uses_pdl,
        standalone_scratch_tma,
    };
    if let Err(why) = plan.validate() {
        return Ok(Err(why));
    }
    Ok(Ok(plan))
}

struct PlannedStageOwned {
    formal_abi: rime_ptx::codegen::abi::FormalKernelAbi,
    ptx_version: (u32, u32),
    args: Vec<LaunchSlot>,
    rets: Vec<LaunchSlot>,
    arg_views: Vec<Option<TensorDesc>>,
    ret_views: Vec<Option<TensorDesc>>,
    scratch_bindings: Vec<(u32, u64)>,
    zeroed_scratch_regions: Vec<ScratchZeroRegion>,
}

/// Plans `rime.proj_fwd` or `rime.proj_bwd` through the shared Stage 4 slot certifier.
pub(crate) fn plan_stage4_proj_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
    allow_scratch_tma: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let mut plan = match build_proj_plan(req, target_sm, results_optional, allow_scratch_tma)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let facts = match device_facts(target_sm, plan.max_smem_bytes, plan.sm_count) {
        Ok(f) => f,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let mut pipe = match plan.build_pipeline() {
        Ok(p) => p,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };

    let mut stages: Vec<PlannedStageOwned> = Vec::with_capacity(pipe.launches.len());
    for launch in pipe.launches {
        match launch.kernel {
            ProjKernelSpec::BlockQuantize(spec, opts) => {
                let planned = match plan_block_quantize_with_options(spec, bq_opts_ref(&opts), facts) {
                    Ok(p) => p,
                    Err(err) => return Ok(PlanResult::declined(format!("proj block_quantize rejected: {err:?}"))),
                };
                stages.push(PlannedStageOwned {
                    formal_abi: planned.formal_abi,
                    ptx_version: planned.isa_plan.ptx_version,
                    args: launch.args,
                    rets: launch.rets,
                    arg_views: launch.arg_views,
                    ret_views: launch.ret_views,
                    scratch_bindings: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                });
            }
            ProjKernelSpec::RowMap(spec, prog, outs) => {
                let planned = match plan_row_map_with_facts(spec, &prog, &outs, facts) {
                    Ok(p) => p,
                    Err(err) => return Ok(PlanResult::declined(format!("proj row_map rejected: {err:?}"))),
                };
                stages.push(PlannedStageOwned {
                    formal_abi: planned.formal_abi,
                    ptx_version: planned.isa_plan.ptx_version,
                    args: launch.args,
                    rets: launch.rets,
                    arg_views: launch.arg_views,
                    ret_views: launch.ret_views,
                    scratch_bindings: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                });
            }
            ProjKernelSpec::Gemm(gplan) => {
                let pair = match gplan.plan_pair() {
                    Ok(p) => p,
                    Err(EmitError::Plan(why)) => {
                        return Ok(PlanResult::declined(format!("proj gemm pair rejected: {why}")));
                    }
                    Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
                };
                if let Some(pair) = pair {
                    let s_idx = u32::try_from(pipe.scratch_buffers.len())
                        .map_err(|_| XlaError::Wire("proj split scratch count overflow".into()))?;
                    pipe.scratch_buffers.push(ScratchBufferSpec {
                        size_bytes: pair.scratch_bytes,
                        align_bytes: 16,
                    });
                    pipe.scratch_tensors.push(None);
                    let zeroed = if pair.zero_scratch {
                        vec![ScratchZeroRegion {
                            scratch_index: s_idx,
                            offset_bytes: 0,
                            size_bytes: pair.scratch_bytes,
                        }]
                    } else {
                        Vec::new()
                    };
                    let sums_args: Vec<LaunchSlot> = pair
                        .sums_operands
                        .iter()
                        .map(|&i| launch.args[i as usize])
                        .collect();
                    let finish_args: Vec<LaunchSlot> = pair
                        .finish_operands
                        .iter()
                        .map(|&i| launch.args[i as usize])
                        .collect();
                    stages.push(PlannedStageOwned {
                        formal_abi: pair.sums.formal_abi,
                        ptx_version: pair.sums.isa_plan.ptx_version,
                        args: sums_args,
                        rets: Vec::new(),
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        scratch_bindings: vec![(s_idx, 0)],
                        zeroed_scratch_regions: zeroed,
                    });
                    stages.push(PlannedStageOwned {
                        formal_abi: pair.finish.formal_abi,
                        ptx_version: pair.finish.isa_plan.ptx_version,
                        args: finish_args,
                        rets: launch.rets,
                        arg_views: Vec::new(),
                        ret_views: launch.ret_views,
                        scratch_bindings: vec![(s_idx, 0)],
                        zeroed_scratch_regions: Vec::new(),
                    });
                } else {
                    let planned = match gplan.plan_kernel() {
                        Ok(p) => p,
                        Err(EmitError::Plan(why)) => {
                            return Ok(PlanResult::declined(format!("proj gemm rejected: {why}")));
                        }
                        Err(internal) => {
                            return Err(emission_failure(plan.composite_name(), internal));
                        }
                    };
                    stages.push(PlannedStageOwned {
                        formal_abi: planned.formal_abi,
                        ptx_version: planned.isa_plan.ptx_version,
                        args: launch.args,
                        rets: launch.rets,
                        arg_views: launch.arg_views,
                        ret_views: launch.ret_views,
                        scratch_bindings: Vec::new(),
                        zeroed_scratch_regions: Vec::new(),
                    });
                }
            }
        }
    }

    // Track whether this plan genuinely needs scratch TMA (only possible on standalone mode).
    let needs_scratch_tma = stages.iter().any(|s| {
        s.formal_abi.param_roles.iter().any(|role| match *role {
            rime_ptx::codegen::abi::FormalParamRole::TmaInput(a) => {
                matches!(s.args.get(usize::from(a)), Some(LaunchSlot::Scratch(_)))
            }
            rime_ptx::codegen::abi::FormalParamRole::TmaOutput(r) => {
                matches!(s.rets.get(usize::from(r)), Some(LaunchSlot::Scratch(_)))
            }
            _ => false,
        })
    });
    plan.standalone_scratch_tma = needs_scratch_tma && allow_scratch_tma;

    let slot_plans: Vec<Stage4SlotPlan<'_>> = stages
        .iter()
        .map(|s| Stage4SlotPlan {
            formal_abi: &s.formal_abi,
            ptx_version: s.ptx_version,
            args: &s.args,
            rets: &s.rets,
            arg_views: &s.arg_views,
            ret_views: &s.ret_views,
            scratch_bindings: &s.scratch_bindings,
            free_scalars: &[],
            zeroed_scratch_regions: &s.zeroed_scratch_regions,
        })
        .collect();
    let backend_config = plan.encode()?;
    finalize_stage4_plan_slots(
        req,
        target_sm,
        Vec::new(),
        pipe.scratch_buffers,
        &pipe.scratch_tensors,
        &pipe.inferred_results,
        &slot_plans,
        &[],
        backend_config,
        b"rime.xla.plan.stage4_proj.v1",
        plan.composite_name(),
        results_optional,
        allow_scratch_tma,
    )
}

/// Compiles a planned `rime.proj_fwd` / `rime.proj_bwd` custom call into its ordered sequence
/// of verified PTX/CUBIN launches.
pub fn compile_stage4_proj_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let (inner, _) = crate::compile::plan_config(&req.backend_config)?;
    let plan = Stage4ProjPlan::decode(inner)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    let facts = device_facts(target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(XlaError::Verification)?;
    let mut pipe = plan.build_pipeline().map_err(XlaError::Verification)?;

    let mut inputs: Vec<Stage4SlotInput> = Vec::with_capacity(pipe.launches.len());
    for launch in pipe.launches {
        match launch.kernel {
            ProjKernelSpec::BlockQuantize(spec, opts) => {
                let emitted = emit_block_quantize_ptx_with_options(spec, bq_opts_ref(&opts), facts)
                    .map_err(|e| emission_failure(plan.composite_name(), emit_reason(e)))?;
                inputs.push(Stage4SlotInput {
                    emitted,
                    args: launch.args,
                    rets: launch.rets,
                    arg_views: launch.arg_views,
                    ret_views: launch.ret_views,
                    scratch_bindings: Vec::new(),
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: launch.use_pdl,
                });
            }
            ProjKernelSpec::RowMap(spec, prog, outs) => {
                let emitted = emit_row_map_ptx_with_facts(spec, &prog, &outs, facts)
                    .map_err(|e| emission_failure(plan.composite_name(), emit_reason(e)))?;
                inputs.push(Stage4SlotInput {
                    emitted,
                    args: launch.args,
                    rets: launch.rets,
                    arg_views: launch.arg_views,
                    ret_views: launch.ret_views,
                    scratch_bindings: Vec::new(),
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: launch.use_pdl,
                });
            }
            ProjKernelSpec::Gemm(gplan) => {
                if let Some(pair) = gplan
                    .emit_pair()
                    .map_err(|e| emission_failure(plan.composite_name(), e))?
                {
                    let s_idx = u32::try_from(pipe.scratch_buffers.len())
                        .map_err(|_| XlaError::Wire("proj split scratch count overflow".into()))?;
                    pipe.scratch_buffers.push(ScratchBufferSpec {
                        size_bytes: pair.scratch_bytes,
                        align_bytes: 16,
                    });
                    pipe.scratch_tensors.push(None);
                    let zeroed = if pair.zero_scratch {
                        vec![ScratchZeroRegion {
                            scratch_index: s_idx,
                            offset_bytes: 0,
                            size_bytes: pair.scratch_bytes,
                        }]
                    } else {
                        Vec::new()
                    };
                    let sums_args: Vec<LaunchSlot> = pair
                        .sums_operands
                        .iter()
                        .map(|&i| launch.args[i as usize])
                        .collect();
                    let finish_args: Vec<LaunchSlot> = pair
                        .finish_operands
                        .iter()
                        .map(|&i| launch.args[i as usize])
                        .collect();
                    inputs.push(Stage4SlotInput {
                        emitted: pair.sums,
                        args: sums_args,
                        rets: Vec::new(),
                        arg_views: Vec::new(),
                        ret_views: Vec::new(),
                        scratch_bindings: vec![(s_idx, 0)],
                        free_scalars: Vec::new(),
                        zeroed_scratch_regions: zeroed,
                        use_pdl: launch.use_pdl,
                    });
                    inputs.push(Stage4SlotInput {
                        emitted: pair.finish,
                        args: finish_args,
                        rets: launch.rets,
                        arg_views: Vec::new(),
                        ret_views: launch.ret_views,
                        scratch_bindings: vec![(s_idx, 0)],
                        free_scalars: Vec::new(),
                        zeroed_scratch_regions: Vec::new(),
                        use_pdl: false,
                    });
                } else {
                    let emitted = gplan
                        .emit_kernel()
                        .map_err(|e| emission_failure(plan.composite_name(), e))?;
                    inputs.push(Stage4SlotInput {
                        emitted,
                        args: launch.args,
                        rets: launch.rets,
                        arg_views: launch.arg_views,
                        ret_views: launch.ret_views,
                        scratch_bindings: Vec::new(),
                        free_scalars: Vec::new(),
                        zeroed_scratch_regions: Vec::new(),
                        use_pdl: launch.use_pdl,
                    });
                }
            }
        }
    }

    finalize_stage4_compile_slots(
        req,
        target_sm,
        pipe.scratch_buffers,
        &pipe.scratch_tensors,
        inputs,
        plan.standalone_scratch_tma,
        plan.composite_name(),
    )
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::{compile_kernel, compile_kernel_with_abi};
    use crate::plan::{PlanOutcome, plan_region, plan_region_standalone};
    use crate::wire::{AttrValue, DeviceTarget};

    fn b300() -> DeviceTarget {
        DeviceTarget {
            driver_ptx_major: 9,
            driver_ptx_minor: 4,
            ..DeviceTarget::B300
        }
    }

    fn plan_and_compile(
        composite: &str,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(String, AttrValue)>,
        standalone: bool,
    ) -> CompiledKernel {
        let req = RegionPlanRequest {
            composite_name: composite.into(),
            composite_version: 1,
            target: b300(),
            operands: operands.clone(),
            results: results.clone(),
            attrs,
            has_inplace_accumulator: false,
        };
        let outcome = if standalone {
            plan_region_standalone(&req).expect("plan_region_standalone")
        } else {
            plan_region(&req).expect("plan_region")
        };
        let PlanOutcome::Accepted(plan) = outcome else {
            panic!("{composite} (standalone={standalone}) declined: {outcome:?}");
        };
        let comp_req = CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: b300(),
            operands,
            results,
            output_aliases: plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        };
        if !standalone {
            let wire = compile_kernel(&comp_req).expect("XLA ABI v6 compile_kernel");
            assert!(wire.encode().is_ok(), "{composite} ABI v6 wire response must encode cleanly");
        }
        compile_kernel_with_abi(&comp_req).expect("compile_kernel_with_abi")
    }

    #[test]
    fn proj_fwd_and_bwd_cover_mxfp8_blockwise_nvfp4_and_gated_chain_on_xla_v6_and_standalone() {
        let (m, k, n, g) = (256u32, 256u32, 256u32, 4u32);
        let t = |dt: Dtype, dims: &[u64]| tensor_desc(dt, dims.to_vec());

        // 1. MXFP8 single dense: forward (XLA ABI v6) + backward quantized_cotangent=true (XLA v6)
        //    + backward quantized_cotangent=false (standalone Scratch TMA) + selective live flags.
        let mx_fwd_rets = vec![
            t(Dtype::Bf16, &[256, 256]),
            codes_desc(ProjRecipe::MxFp8, None, m, k),
            scales_desc(ProjRecipe::MxFp8, None, m, k),
            codes_desc(ProjRecipe::MxFp8, None, k, m),
            scales_desc(ProjRecipe::MxFp8, None, k, m),
            codes_desc(ProjRecipe::MxFp8, None, n, k),
            scales_desc(ProjRecipe::MxFp8, None, n, k),
            codes_desc(ProjRecipe::MxFp8, None, k, n),
            scales_desc(ProjRecipe::MxFp8, None, k, n),
        ];
        let mx_fwd = plan_and_compile(
            COMPOSITE_PROJ_FWD,
            vec![t(Dtype::Bf16, &[256, 256]), t(Dtype::F32, &[256, 256])],
            mx_fwd_rets.clone(),
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("rounded_to".into(), AttrValue::Str("bf16".into())),
            ],
            false,
        );
        // Single-read dual_orientation on X + single-read dual_orientation on W + 1 Dense GEMM = 3 launches!
        assert_eq!(mx_fwd.response.launches.len(), 3);
        assert!(mx_fwd.response.launches[2].tma_descriptors.iter().all(|d| d.is_result));

        // Backward ABI v6 (`quantized_cotangent=true`, both live -> 2 GEMM launches; dW only -> 1 launch).
        let mx_bwd_v6 = plan_and_compile(
            COMPOSITE_PROJ_BWD,
            vec![
                mx_fwd_rets[7].clone(), // w_w_codes
                mx_fwd_rets[8].clone(), // w_w_scales
                mx_fwd_rets[3].clone(), // x_t_codes
                mx_fwd_rets[4].clone(), // x_t_scales
                codes_desc(ProjRecipe::MxFp8, None, m, n),
                scales_desc(ProjRecipe::MxFp8, None, m, n),
                codes_desc(ProjRecipe::MxFp8, None, n, m),
                scales_desc(ProjRecipe::MxFp8, None, n, m),
            ],
            vec![t(Dtype::Bf16, &[256, 256]), t(Dtype::F32, &[256, 256])],
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype".into(), AttrValue::Str("f32".into())),
                ("quantized_cotangent".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert_eq!(mx_bwd_v6.response.launches.len(), 2);

        // Live flag `want_dx=false, want_dw=true` omits dX launch & w_w operands completely (Code-12).
        let mx_bwd_dw_only = plan_and_compile(
            COMPOSITE_PROJ_BWD,
            vec![
                mx_fwd_rets[3].clone(),
                mx_fwd_rets[4].clone(),
                codes_desc(ProjRecipe::MxFp8, None, n, m),
                scales_desc(ProjRecipe::MxFp8, None, n, m),
            ],
            vec![t(Dtype::F32, &[256, 256])],
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype".into(), AttrValue::Str("f32".into())),
                ("want_dx".into(), AttrValue::Bool(false)),
                ("want_dw".into(), AttrValue::Bool(true)),
                ("quantized_cotangent".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert_eq!(mx_bwd_dw_only.response.launches.len(), 1);

        // Bundled raw-`dY` backward: declined by XLA ABI v6, accepted by standalone `rime-pjrt`!
        let bwd_raw_ops = vec![
            mx_fwd_rets[7].clone(),
            mx_fwd_rets[8].clone(),
            mx_fwd_rets[3].clone(),
            mx_fwd_rets[4].clone(),
            t(Dtype::Bf16, &[256, 256]),
        ];
        let bwd_raw_rets = vec![t(Dtype::Bf16, &[256, 256]), t(Dtype::F32, &[256, 256])];
        let bwd_raw_attrs = vec![
            ("recipe".into(), AttrValue::Str("mxfp8".into())),
            ("out_dtype".into(), AttrValue::Str("bf16".into())),
            ("grad_dtype".into(), AttrValue::Str("f32".into())),
        ];
        let v6_declined = plan_region(&RegionPlanRequest {
            composite_name: COMPOSITE_PROJ_BWD.into(),
            composite_version: 1,
            target: b300(),
            operands: bwd_raw_ops.clone(),
            results: bwd_raw_rets.clone(),
            attrs: bwd_raw_attrs.clone(),
            has_inplace_accumulator: false,
        })
        .expect("plan_region");
        assert!(matches!(v6_declined, PlanOutcome::Declined(_)));
        let mx_bwd_sa = plan_and_compile(COMPOSITE_PROJ_BWD, bwd_raw_ops, bwd_raw_rets, bwd_raw_attrs, true);
        assert!(mx_bwd_sa.has_scratch_tma);
        assert_eq!(mx_bwd_sa.emitted.len(), 3); // 1 dual block_quantize(dY) + dX + dW

        // 2. Blockwise FP8 grouped MoE (`1x128` row scales + `128x128` 2D weight blocks + `group_offsets[G+1]`).
        let bw_fwd_rets = vec![
            t(Dtype::Bf16, &[256, 256]),
            codes_desc(ProjRecipe::BlockwiseFp8, None, m, k),
            scales_desc(ProjRecipe::BlockwiseFp8, None, m, k),
            codes_desc(ProjRecipe::BlockwiseFp8, None, k, m),
            scales_desc(ProjRecipe::BlockwiseFp8, None, k, m),
            codes_desc(ProjRecipe::BlockwiseFp8, Some(g), n, k),
            scales_desc(ProjRecipe::BlockwiseFp8, Some(g), n, k),
            codes_desc(ProjRecipe::BlockwiseFp8, Some(g), k, n),
            scales_desc(ProjRecipe::BlockwiseFp8, Some(g), k, n),
        ];
        let bw_fwd = plan_and_compile(
            COMPOSITE_PROJ_FWD,
            vec![
                t(Dtype::Bf16, &[256, 256]),
                t(Dtype::Bf16, &[4, 256, 256]),
                t(Dtype::S32, &[5]),
            ],
            bw_fwd_rets.clone(),
            vec![
                ("recipe".into(), AttrValue::Str("blockwise_fp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grouped".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        // Q_row(X) + Q_col(X) + single-read 2D 128x128 dual Q(W) + GroupedGmm = 4 launches!
        assert_eq!(bw_fwd.response.launches.len(), 4);

        let bw_bwd_v6 = plan_and_compile(
            COMPOSITE_PROJ_BWD,
            vec![
                bw_fwd_rets[7].clone(),
                bw_fwd_rets[8].clone(),
                bw_fwd_rets[3].clone(),
                bw_fwd_rets[4].clone(),
                codes_desc(ProjRecipe::BlockwiseFp8, None, m, n),
                scales_desc(ProjRecipe::BlockwiseFp8, None, m, n),
                codes_desc(ProjRecipe::BlockwiseFp8, None, n, m),
                scales_desc(ProjRecipe::BlockwiseFp8, None, n, m),
                t(Dtype::S32, &[5]),
            ],
            vec![t(Dtype::Bf16, &[256, 256]), t(Dtype::Bf16, &[4, 256, 256])],
            vec![
                ("recipe".into(), AttrValue::Str("blockwise_fp8".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype".into(), AttrValue::Str("bf16".into())),
                ("grouped".into(), AttrValue::Bool(true)),
                ("quantized_cotangent".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert!(bw_bwd_v6.response.launches.len() >= 2);

        // 3. NVFP4 single dense forward (XLA ABI v6) + backward (XLA ABI v6).
        let nv_fwd_rets = vec![
            t(Dtype::Bf16, &[256, 256]),
            codes_desc(ProjRecipe::NvFp4, None, m, k),
            scales_desc(ProjRecipe::NvFp4, None, m, k),
            codes_desc(ProjRecipe::NvFp4, None, k, m),
            scales_desc(ProjRecipe::NvFp4, None, k, m),
            codes_desc(ProjRecipe::NvFp4, None, n, k),
            scales_desc(ProjRecipe::NvFp4, None, n, k),
            codes_desc(ProjRecipe::NvFp4, None, k, n),
            scales_desc(ProjRecipe::NvFp4, None, k, n),
        ];
        let nv_fwd = plan_and_compile(
            COMPOSITE_PROJ_FWD,
            vec![
                t(Dtype::Bf16, &[256, 256]),
                t(Dtype::Bf16, &[256, 256]),
                t(Dtype::F32, &[1]),
                t(Dtype::F32, &[1]),
            ],
            nv_fwd_rets.clone(),
            vec![
                ("recipe".into(), AttrValue::Str("nvfp4".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
            ],
            false,
        );
        assert_eq!(nv_fwd.response.launches.len(), 5);

        let nv_bwd = plan_and_compile(
            COMPOSITE_PROJ_BWD,
            vec![
                nv_fwd_rets[7].clone(),
                nv_fwd_rets[8].clone(),
                nv_fwd_rets[3].clone(),
                nv_fwd_rets[4].clone(),
                codes_desc(ProjRecipe::NvFp4, None, m, n),
                scales_desc(ProjRecipe::NvFp4, None, m, n),
                codes_desc(ProjRecipe::NvFp4, None, n, m),
                scales_desc(ProjRecipe::NvFp4, None, n, m),
                t(Dtype::F32, &[1]),
                t(Dtype::F32, &[1]),
                t(Dtype::F32, &[1]),
            ],
            vec![t(Dtype::Bf16, &[256, 256]), t(Dtype::Bf16, &[256, 256])],
            vec![
                ("recipe".into(), AttrValue::Str("nvfp4".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype".into(), AttrValue::Str("bf16".into())),
                ("quantized_cotangent".into(), AttrValue::Bool(true)),
            ],
            false,
        );
        assert_eq!(nv_bwd.response.launches.len(), 2);

        // 4. MXFP8 Gated Chain (`form="gated_chain"`, `activation="swiglu"`, mixed `grad_dtype_up="f32"`,
        //    forward on XLA ABI v6 + bundled backward with `mx_quantize.gated(..., transpose=True)` on standalone!).
        let h = 256u32;
        let nd = 256u32;
        let ch_fwd_rets = vec![
            t(Dtype::Bf16, &[256, 256]), // y
            t(Dtype::Bf16, &[256, 512]), // joined
            codes_desc(ProjRecipe::MxFp8, None, m, k),
            scales_desc(ProjRecipe::MxFp8, None, m, k),
            codes_desc(ProjRecipe::MxFp8, None, k, m),
            scales_desc(ProjRecipe::MxFp8, None, k, m),
            codes_desc(ProjRecipe::MxFp8, None, h, k),
            scales_desc(ProjRecipe::MxFp8, None, h, k),
            codes_desc(ProjRecipe::MxFp8, None, k, h),
            scales_desc(ProjRecipe::MxFp8, None, k, h),
            codes_desc(ProjRecipe::MxFp8, None, h, k),
            scales_desc(ProjRecipe::MxFp8, None, h, k),
            codes_desc(ProjRecipe::MxFp8, None, k, h),
            scales_desc(ProjRecipe::MxFp8, None, k, h),
            codes_desc(ProjRecipe::MxFp8, None, m, h),
            scales_desc(ProjRecipe::MxFp8, None, m, h),
            codes_desc(ProjRecipe::MxFp8, None, nd, h),
            scales_desc(ProjRecipe::MxFp8, None, nd, h),
            codes_desc(ProjRecipe::MxFp8, None, h, nd),
            scales_desc(ProjRecipe::MxFp8, None, h, nd),
        ];
        let ch_fwd = plan_and_compile(
            COMPOSITE_PROJ_FWD,
            vec![
                t(Dtype::Bf16, &[256, 256]),
                t(Dtype::Bf16, &[256, 256]),
                t(Dtype::F32, &[256, 256]),
                t(Dtype::Bf16, &[256, 256]),
            ],
            ch_fwd_rets.clone(),
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("form".into(), AttrValue::Str("gated_chain".into())),
                ("activation".into(), AttrValue::Str("swiglu".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
            ],
            false,
        );
        // Q(X) + Q(W_gate) + Q(W_up) + Gate_GEMM + Up_GEMM + RowMap(join) + GatedQ(joined) + Q(W_down) + Down_GEMM = 9 launches!
        assert_eq!(ch_fwd.response.launches.len(), 9);

        let ch_bwd = plan_and_compile(
            COMPOSITE_PROJ_BWD,
            vec![
                ch_fwd_rets[18].clone(), // wd_w_codes
                ch_fwd_rets[19].clone(), // wd_w_scales
                ch_fwd_rets[8].clone(),  // wg_w_codes
                ch_fwd_rets[9].clone(),  // wg_w_scales
                ch_fwd_rets[12].clone(), // wu_w_codes
                ch_fwd_rets[13].clone(), // wu_w_scales
                ch_fwd_rets[4].clone(),  // x_t_codes
                ch_fwd_rets[5].clone(),  // x_t_scales
                ch_fwd_rets[1].clone(),  // joined
                t(Dtype::Bf16, &[256, 256]), // dy
            ],
            vec![
                t(Dtype::Bf16, &[256, 256]), // dx
                t(Dtype::Bf16, &[256, 256]), // dw_gate
                t(Dtype::F32, &[256, 256]),  // dw_up (mixed dtype!)
                t(Dtype::Bf16, &[256, 256]), // dw_down
            ],
            vec![
                ("recipe".into(), AttrValue::Str("mxfp8".into())),
                ("form".into(), AttrValue::Str("gated_chain".into())),
                ("activation".into(), AttrValue::Str("swiglu".into())),
                ("out_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype".into(), AttrValue::Str("bf16".into())),
                ("grad_dtype_up".into(), AttrValue::Str("f32".into())),
                ("grad_dtype_down".into(), AttrValue::Str("bf16".into())),
            ],
            true,
        );
        // Q_dual(dY) + GatedQ_T(joined) + dW_down + d_act + RowMap(d_gate,d_up)
        // + Q_dual(d_gate) + Q_dual(d_up) + dX_gate + dX_up(accum) + dW_gate + dW_up = 11 launches!
        assert_eq!(ch_bwd.emitted.len(), 11);
    }
}
