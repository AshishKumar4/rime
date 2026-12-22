//! Shared Stage 4 `FormalKernelAbi` launch certification, TMA descriptor derivation, layout
//! validation, attention scalar/mask codecs, and plan/compile finalization for `librime_xla.a`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth shared by `stage4_rows`, `stage4_families`, `stage4_gemm`, and
//! `stage4_attention`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{
    FormalKernelAbi, FormalParamRole, FormalTmaExpectation, GridDimRule, ScalarParamRule,
    eval_scalar_param_rule, validate_stage4_launch_against_abi,
};
use rime_ptx::codegen::attention::{AttentionHardwareFacts, AttentionMask};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::recurrence::{DecayKind, RecurrenceHardwareFacts};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaInterleave, TmaL2Promotion, TmaOobFill,
    TmaSwizzle, TmaTiledSpec, derive_tma_2d_plan_with_swizzle, derive_tma_3d_plan_with_swizzle,
};
use rime_ptx::leaf::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z};

use crate::compile::{assemble_or_wrap_ptx, compute_kernel_digest};
use crate::plan::{PlanOutcome, driver_ptx_supports_target};
use crate::wire::{
    AttrValue, CompileKernelRequest, CompileKernelResponse, Dtype, KernelArgBinding, OutputAlias,
    RegionPlanRequest, RegionPlanResponse, TensorDesc, TmaDescriptorBinding,
};
use crate::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

pub(crate) struct PlanCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    label: &'static str,
}

impl<'a> PlanCursor<'a> {
    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub(crate) fn new(
        bytes: &'a [u8],
        expected_magic: &[u8; 4],
        label: &'static str,
    ) -> Result<Self, XlaError> {
        let mut cur = Self {
            bytes,
            pos: 0,
            label,
        };
        let magic = cur.read_exact::<4>()?;
        if &magic != expected_magic {
            return Err(XlaError::Wire(format!("bad {label} magic")));
        }
        let ver = cur.read_u32()?;
        if ver != RIME_XLA_ABI_VERSION {
            return Err(XlaError::Wire(format!(
                "unsupported {label} ABI version {ver} (expected {RIME_XLA_ABI_VERSION})"
            )));
        }
        Ok(cur)
    }

    pub(crate) fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], XlaError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or_else(|| XlaError::Wire(format!("{} cursor overflow", self.label)))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| XlaError::Wire(format!("truncated {}", self.label)))?;
        self.pos = end;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8, XlaError> {
        Ok(self.read_exact::<1>()?[0])
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool, XlaError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(XlaError::Wire(format!(
                "invalid bool byte {v} in {}",
                self.label
            ))),
        }
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16, XlaError> {
        Ok(u16::from_le_bytes(self.read_exact::<2>()?))
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, XlaError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    pub(crate) fn finish(self) -> Result<(), XlaError> {
        if self.pos != self.bytes.len() {
            return Err(XlaError::Wire(format!(
                "{} trailing bytes in {}",
                self.bytes.len() - self.pos,
                self.label
            )));
        }
        Ok(())
    }
}

pub(crate) fn io_dtype_to_u8(dt: ReductionIoDType) -> u8 {
    match dt {
        ReductionIoDType::F32 => 0,
        ReductionIoDType::Bf16 => 1,
        ReductionIoDType::F16 => 2,
    }
}

pub(crate) fn io_dtype_from_u8(v: u8) -> Result<ReductionIoDType, XlaError> {
    match v {
        0 => Ok(ReductionIoDType::F32),
        1 => Ok(ReductionIoDType::Bf16),
        2 => Ok(ReductionIoDType::F16),
        other => Err(XlaError::Wire(format!(
            "unknown ReductionIoDType tag {other}"
        ))),
    }
}

pub(crate) fn mma_dtype_to_u8(dt: MmaDType) -> u8 {
    match dt {
        MmaDType::Bf16 => 0,
        MmaDType::F16 => 1,
        MmaDType::Tf32 => 2,
        MmaDType::F8E4M3 => 3,
        MmaDType::F8E5M2 => 4,
        MmaDType::NvFp4 => 5,
        MmaDType::MxFp4 => 6,
    }
}

pub(crate) fn mma_dtype_from_u8(v: u8) -> Result<MmaDType, XlaError> {
    match v {
        0 => Ok(MmaDType::Bf16),
        1 => Ok(MmaDType::F16),
        2 => Ok(MmaDType::Tf32),
        3 => Ok(MmaDType::F8E4M3),
        4 => Ok(MmaDType::F8E5M2),
        5 => Ok(MmaDType::NvFp4),
        6 => Ok(MmaDType::MxFp4),
        other => Err(XlaError::Wire(format!("unknown MmaDType tag {other}"))),
    }
}

pub(crate) fn swizzle_to_u8(sw: SwizzleMode) -> u8 {
    match sw {
        SwizzleMode::None => 0,
        SwizzleMode::B32 => 1,
        SwizzleMode::B64 => 2,
        SwizzleMode::B128 => 3,
    }
}

pub(crate) fn swizzle_from_u8(v: u8) -> Result<SwizzleMode, XlaError> {
    match v {
        0 => Ok(SwizzleMode::None),
        1 => Ok(SwizzleMode::B32),
        2 => Ok(SwizzleMode::B64),
        3 => Ok(SwizzleMode::B128),
        other => Err(XlaError::Wire(format!("unknown SwizzleMode tag {other}"))),
    }
}

pub(crate) fn parse_swizzle_str(s: &str) -> Result<SwizzleMode, String> {
    match s {
        "none" => Ok(SwizzleMode::None),
        "b32" | "32" => Ok(SwizzleMode::B32),
        "b64" | "64" => Ok(SwizzleMode::B64),
        "b128" | "128" => Ok(SwizzleMode::B128),
        other => Err(format!("unsupported swizzle {other:?}")),
    }
}

pub(crate) fn wire_dtype_to_buffer_dtype(dt: Dtype) -> Result<BufferDType, XlaError> {
    match dt {
        Dtype::Bf16 => Ok(BufferDType::Bf16),
        Dtype::F16 => Ok(BufferDType::F16),
        Dtype::F32 => Ok(BufferDType::F32),
        Dtype::F64 => Ok(BufferDType::F64),
        Dtype::F8E4M3Fn => Ok(BufferDType::F8E4M3Fn),
        Dtype::F8E5M2 => Ok(BufferDType::F8E5M2),
        Dtype::S32 => Ok(BufferDType::S32),
        Dtype::U32 => Ok(BufferDType::U32),
        Dtype::S64 => Ok(BufferDType::S64),
        Dtype::U64 => Ok(BufferDType::U64),
        Dtype::U8 => Ok(BufferDType::U8),
        Dtype::Pred => Err(XlaError::Verification(
            "PRED buffer dtype unsupported in Stage 4 FormalKernelAbi".into(),
        )),
    }
}

pub(crate) fn wire_dtype_to_io_dtype(dt: Dtype) -> Option<ReductionIoDType> {
    match dt {
        Dtype::F32 => Some(ReductionIoDType::F32),
        Dtype::Bf16 => Some(ReductionIoDType::Bf16),
        Dtype::F16 => Some(ReductionIoDType::F16),
        _ => None,
    }
}

pub(crate) fn wire_dtype_to_mma_dtype(dt: Dtype) -> Option<MmaDType> {
    match dt {
        Dtype::Bf16 => Some(MmaDType::Bf16),
        Dtype::F16 => Some(MmaDType::F16),
        Dtype::F32 => Some(MmaDType::Tf32),
        Dtype::F8E4M3Fn => Some(MmaDType::F8E4M3),
        Dtype::F8E5M2 => Some(MmaDType::F8E5M2),
        _ => None,
    }
}

pub(crate) fn row_major_layout(rank: usize) -> Vec<u32> {
    (0..rank).rev().map(|d| d as u32).collect()
}

pub(crate) fn is_row_major(rank: usize, layout: &[u32]) -> bool {
    layout.len() == rank
        && layout
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == rank - 1 - i)
}

pub(crate) fn driver_ptx_supports_version(
    driver_major: u16,
    driver_minor: u16,
    req_major: u32,
    req_minor: u32,
) -> bool {
    if driver_major == 0 && driver_minor == 0 {
        return true;
    }
    (u32::from(driver_major), u32::from(driver_minor)) >= (req_major, req_minor)
}

pub(crate) fn check_tensor_byte_span(desc: &TensorDesc, family_label: &str) -> Result<(), XlaError> {
    let mut bytes = desc.dtype.byte_width() as u64;
    for &d in &desc.dims {
        if d == 0 {
            return Err(XlaError::Verification(format!(
                "{family_label} requires strictly positive tensor extents"
            )));
        }
        bytes = bytes.checked_mul(d).ok_or_else(|| {
            XlaError::Verification(format!(
                "{family_label} tensor byte size overflow for dims {:?}",
                desc.dims
            ))
        })?;
    }
    if bytes > i64::MAX as u64 {
        return Err(XlaError::Verification(format!(
            "{family_label} tensor byte span {bytes} exceeds i64::MAX"
        )));
    }
    Ok(())
}

pub(crate) fn tensor_to_buffer_contract(
    desc: &TensorDesc,
    require_layout: bool,
    family_label: &str,
) -> Result<BufferContract, XlaError> {
    if desc.dims.is_empty() || desc.dims.len() > 4 {
        return Err(XlaError::Verification(format!(
            "{family_label} requires tensor rank 1..=4, got rank {}",
            desc.dims.len()
        )));
    }
    check_tensor_byte_span(desc, family_label)?;
    if require_layout && !is_row_major(desc.dims.len(), &desc.minor_to_major) {
        return Err(XlaError::UnsupportedLayout(format!(
            "{family_label} requires contiguous row-major layout {:?}, got {:?}",
            row_major_layout(desc.dims.len()),
            desc.minor_to_major
        )));
    }
    let dtype = wire_dtype_to_buffer_dtype(desc.dtype)?;
    let mut dims = [1u64; 4];
    for (i, &d) in desc.dims.iter().enumerate() {
        dims[i] = d;
    }
    Ok(BufferContract {
        dtype,
        rank: desc.dims.len() as u8,
        dims,
    })
}

pub(crate) struct AttrMap<'a> {
    composite: &'a str,
    entries: BTreeMap<&'a str, &'a AttrValue>,
}

impl<'a> AttrMap<'a> {
    pub(crate) fn build(composite: &'a str, raw: &'a [(String, AttrValue)]) -> Result<Self, XlaError> {
        let mut entries = BTreeMap::new();
        for (k, v) in raw {
            if entries.insert(k.as_str(), v).is_some() {
                return Err(XlaError::InvalidContract {
                    composite: composite.into(),
                    detail: format!("duplicate attribute {k:?}"),
                });
            }
        }
        Ok(Self { composite, entries })
    }

    pub(crate) fn take_opt_bool(&mut self, key: &str) -> Result<Option<bool>, XlaError> {
        match self.entries.remove(key) {
            None => Ok(None),
            Some(AttrValue::Bool(v)) => Ok(Some(*v)),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be boolean"),
            }),
        }
    }

    pub(crate) fn take_bool(&mut self, key: &str, default: bool) -> Result<bool, XlaError> {
        Ok(self.take_opt_bool(key)?.unwrap_or(default))
    }

    pub(crate) fn take_u32(&mut self, key: &str, default: u32) -> Result<u32, XlaError> {
        match self.entries.remove(key) {
            None => Ok(default),
            Some(AttrValue::I64(v)) => u32::try_from(*v).map_err(|_| XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} value {v} out of u32 range"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be integer"),
            }),
        }
    }

    pub(crate) fn take_f32(&mut self, key: &str, default: f32) -> Result<f32, XlaError> {
        match self.entries.remove(key) {
            None => Ok(default),
            Some(AttrValue::F64(v)) if v.is_finite() && (*v as f32).is_finite() => Ok(*v as f32),
            Some(AttrValue::I64(v)) => Ok(*v as f32),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be finite float"),
            }),
        }
    }

    pub(crate) fn take_req_f64(&mut self, key: &str) -> Result<f64, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::F64(v)) if v.is_finite() => Ok(*v),
            Some(AttrValue::I64(v)) => Ok(*v as f64),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required float attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be finite float"),
            }),
        }
    }

    pub(crate) fn take_req_f32(&mut self, key: &str) -> Result<f32, XlaError> {
        let v = self.take_req_f64(key)?;
        let f = v as f32;
        if !f.is_finite() {
            return Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} overflows f32"),
            });
        }
        Ok(f)
    }

    pub(crate) fn take_req_bool(&mut self, key: &str) -> Result<bool, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::Bool(v)) => Ok(*v),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required boolean attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be boolean"),
            }),
        }
    }

    pub(crate) fn take_req_u32(&mut self, key: &str) -> Result<u32, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::I64(v)) => u32::try_from(*v).map_err(|_| XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} value {v} out of u32 range"),
            }),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required integer attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be integer"),
            }),
        }
    }

    pub(crate) fn take_req_str(&mut self, key: &str) -> Result<&'a str, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::Str(s)) => Ok(s.as_str()),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required string attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be string"),
            }),
        }
    }

    pub(crate) fn take_str(&mut self, key: &str) -> Result<Option<&'a str>, XlaError> {
        match self.entries.remove(key) {
            None => Ok(None),
            Some(AttrValue::Str(s)) => Ok(Some(s.as_str())),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be string"),
            }),
        }
    }

    pub(crate) fn ensure_empty(self) -> Result<(), String> {
        if let Some((unknown, _)) = self.entries.into_iter().next() {
            return Err(format!("unrecognized attribute {unknown:?}"));
        }
        Ok(())
    }
}

fn eval_u64_scalar_rule(
    rule: ScalarParamRule,
    arg_contracts: &[BufferContract],
    subbyte_fp4: bool,
) -> Result<u64, XlaError> {
    eval_scalar_param_rule(rule, arg_contracts, subbyte_fp4)
        .map_err(XlaError::Verification)?
        .ok_or_else(|| {
            XlaError::Verification(
                "unbound integer scalar parameter with ScalarParamRule::Any".into(),
            )
        })
}

fn derive_tma_spec_for_expectation(
    contract: &BufferContract,
    exp: &FormalTmaExpectation,
    target_sm: TargetSm,
) -> Result<(TmaTiledSpec, u8), XlaError> {
    let elem_bytes = exp.data_type.element_bytes().ok_or_else(|| {
        XlaError::Verification(format!(
            "subbyte TMA data type {:?} unsupported by XLA StreamExecutor TmaDescriptor",
            exp.data_type
        ))
    })?;
    let elem_byte_width = u8::try_from(elem_bytes).map_err(|_| {
        XlaError::Verification(format!("TMA element byte width {elem_bytes} out of range"))
    })?;
    if contract.rank != exp.rank {
        return Err(XlaError::Verification(format!(
            "TMA param #{} expects rank {}, buffer has rank {}",
            exp.param_index, exp.rank, contract.rank
        )));
    }
    let rank = contract.rank as usize;
    let tma_inner = contract
        .dtype
        .tma_inner_extent(contract.dims[rank - 1], exp.data_type)
        .ok_or_else(|| {
            XlaError::Verification(format!(
                "TMA param #{} dtype {:?} (inner={}) incompatible with {:?}",
                exp.param_index,
                contract.dtype,
                contract.dims[rank - 1],
                exp.data_type
            ))
        })?;
    let plan = match exp.rank {
        2 => derive_tma_2d_plan_with_swizzle(
            [contract.dims[0], tma_inner],
            true,
            [exp.box_dim[1], exp.box_dim[0]],
            exp.data_type,
            target_sm,
            Some(exp.swizzle),
        ),
        3 => derive_tma_3d_plan_with_swizzle(
            [contract.dims[0], contract.dims[1], tma_inner],
            [exp.box_dim[1], exp.box_dim[0]],
            exp.data_type,
            target_sm,
            Some(exp.swizzle),
        ),
        r => {
            return Err(XlaError::Verification(format!(
                "unsupported TMA expectation rank {r} (expected 2 or 3)"
            )));
        }
    }
    .map_err(|err| {
        XlaError::Verification(format!(
            "failed to derive TMA descriptor for param #{}: {err:?}",
            exp.param_index
        ))
    })?;
    Ok((plan.spec, elem_byte_width))
}

fn tma_spec_to_wire(
    is_result: bool,
    buffer_index: u32,
    spec: &TmaTiledSpec,
    element_byte_width: u8,
) -> Result<TmaDescriptorBinding, XlaError> {
    if !(1..=5).contains(&spec.rank) {
        return Err(XlaError::Verification(format!(
            "TMA rank {} outside supported [1, 5]",
            spec.rank
        )));
    }
    let rank = spec.rank as usize;
    let mut global_dims = [0u64; 5];
    let mut global_strides = [0u64; 4];
    let mut box_dims = [0u32; 5];
    let mut element_strides = [0u32; 5];
    global_dims[..rank].copy_from_slice(&spec.global_dim[..rank]);
    box_dims[..rank].copy_from_slice(&spec.box_dim[..rank]);
    element_strides[..rank].copy_from_slice(&spec.element_stride[..rank]);
    let stride_rank = rank.saturating_sub(1);
    global_strides[..stride_rank].copy_from_slice(&spec.global_stride_bytes[..stride_rank]);
    let swizzle = match spec.swizzle {
        TmaSwizzle::None => 0,
        TmaSwizzle::B32 => 1,
        TmaSwizzle::B64 => 2,
        TmaSwizzle::B128 => 3,
        TmaSwizzle::B128Atom32B
        | TmaSwizzle::B128Atom32BFlip8B
        | TmaSwizzle::B128Atom64B => {
            return Err(XlaError::Verification(format!(
                "TMA swizzle {:?} is not supported by XLA StreamExecutor TmaDescriptor",
                spec.swizzle
            )));
        }
    };
    let binding = TmaDescriptorBinding {
        is_result,
        buffer_index,
        rank: spec.rank as u8,
        element_byte_width,
        global_dims,
        global_strides,
        box_dims,
        element_strides,
        interleave: match spec.interleave {
            TmaInterleave::None => 0,
            TmaInterleave::B16 => 1,
            TmaInterleave::B32 => 2,
        },
        swizzle,
        l2_promotion: match spec.l2_promotion {
            TmaL2Promotion::None => 0,
            TmaL2Promotion::B64 => 1,
            TmaL2Promotion::B128 => 2,
            TmaL2Promotion::B256 => 3,
        },
        float_oob_fill: match spec.oob_fill {
            TmaOobFill::Zero => 0,
            TmaOobFill::NanRequestZeroFma => 1,
        },
    };
    binding.validate()?;
    Ok(binding)
}

pub(crate) struct EvaluatedAbiLaunch {
    pub(crate) grid_dims: [u32; 3],
    pub(crate) arg_bindings: Vec<KernelArgBinding>,
    pub(crate) tma_descriptors: Vec<TmaDescriptorBinding>,
}

/// Evaluates and certifies a Stage 4 `FormalKernelAbi` launch (supporting raw buffer pointers,
/// 2D/3D hardware TMA descriptors, typed scalar arguments, and verified in-place aliases) through
/// `validate_stage4_launch_against_abi`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_formal_abi_launch(
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    operands: &[TensorDesc],
    results: &[TensorDesc],
    output_aliases: &[OutputAlias],
    scalar_f32_bits: &[u32],
    require_finalized_layout: bool,
    family_label: &str,
) -> Result<EvaluatedAbiLaunch, XlaError> {
    let arg_contracts = operands
        .iter()
        .map(|t| tensor_to_buffer_contract(t, require_finalized_layout, family_label))
        .collect::<Result<Vec<_>, _>>()?;
    let ret_contracts = results
        .iter()
        .map(|t| tensor_to_buffer_contract(t, require_finalized_layout, family_label))
        .collect::<Result<Vec<_>, _>>()?;

    if arg_contracts.len() != abi.arg_specs.len() || ret_contracts.len() != abi.ret_specs.len() {
        return Err(XlaError::Verification(format!(
            "tensor arity ({}, {}) != formal ABI ({}, {})",
            arg_contracts.len(),
            ret_contracts.len(),
            abi.arg_specs.len(),
            abi.ret_specs.len()
        )));
    }

    let grid_caps = [CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z];
    let mut grid = [1u32; 3];
    for (axis, rule) in abi.grid_rules.iter().enumerate() {
        let dim_u64 = match *rule {
            GridDimRule::Fixed(n) => u64::from(n),
            GridDimRule::EqArgDim { arg, dim } => arg_contracts[arg as usize].dims[dim as usize],
            GridDimRule::CeilDivArgDim { arg, dim, div, mul } => arg_contracts[arg as usize].dims
                [dim as usize]
                .div_ceil(u64::from(div))
                .checked_mul(u64::from(mul))
                .ok_or_else(|| XlaError::Verification(format!("grid[{axis}] overflow")))?,
            GridDimRule::EqRetDim { ret, dim } => ret_contracts[ret as usize].dims[dim as usize],
            GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => arg_contracts
                [arg as usize]
                .dims[dim as usize]
                .div_ceil(u64::from(div))
                .checked_mul(u64::from(mul))
                .ok_or_else(|| XlaError::Verification(format!("grid[{axis}] overflow")))?
                .min(u64::from(max)),
        };
        let val = u32::try_from(dim_u64).map_err(|_| {
            XlaError::Verification(format!(
                "grid[{axis}]={dim_u64} exceeds u32 CUDA grid limit"
            ))
        })?;
        if val == 0 || val > grid_caps[axis] {
            return Err(XlaError::Verification(format!(
                "grid[{axis}]={val} outside CUDA hardware range [1, {}]",
                grid_caps[axis]
            )));
        }
        let cluster_dim = abi.required_cluster[axis];
        if cluster_dim > 1 && !val.is_multiple_of(cluster_dim) {
            return Err(XlaError::Verification(format!(
                "grid[{axis}]={val} must be a multiple of cluster[{axis}]={cluster_dim}"
            )));
        }
        grid[axis] = val;
    }

    // Map each aliased result buffer to its canonical operand index so raw-vs-TMA uniqueness holds
    // even across XLA's deduplicated `KernelArguments` slice table.
    let mut alias_of_ret: BTreeMap<u32, u32> = BTreeMap::new();
    for a in output_aliases {
        if a.operand_index as usize >= operands.len() || a.result_index as usize >= results.len() {
            return Err(XlaError::Verification(format!(
                "output_alias (result {} -> operand {}) out of range for ({} operands, {} results)",
                a.result_index,
                a.operand_index,
                operands.len(),
                results.len()
            )));
        }
        if alias_of_ret.insert(a.result_index, a.operand_index).is_some() {
            return Err(XlaError::Verification(format!(
                "duplicate output_alias for result {}",
                a.result_index
            )));
        }
    }
    let canonical_buf = |is_result: bool, idx: u32| -> (bool, u32) {
        if is_result
            && let Some(&op_idx) = alias_of_ret.get(&idx)
        {
            return (false, op_idx);
        }
        (is_result, idx)
    };

    let mut abi_bindings = Vec::with_capacity(abi.param_roles.len());
    let mut wire_bindings = Vec::with_capacity(abi.param_roles.len());
    let mut tma_descriptors = Vec::new();
    let mut raw_bufs: BTreeSet<(bool, u32)> = BTreeSet::new();
    let mut tma_bufs: BTreeMap<(bool, u32), TmaDescriptorBinding> = BTreeMap::new();
    let mut f32_cursor = 0usize;

    for (param_idx, (role, rule)) in abi.param_roles.iter().zip(&abi.scalar_rules).enumerate() {
        match *role {
            FormalParamRole::DeviceArg(idx) => {
                let key = canonical_buf(false, u32::from(idx));
                if tma_bufs.contains_key(&key) {
                    return Err(XlaError::Verification(format!(
                        "operand {idx} bound as both TMA descriptor and raw pointer"
                    )));
                }
                raw_bufs.insert(key);
                abi_bindings.push(KernelParamBinding::DeviceArg(idx));
                wire_bindings.push(KernelArgBinding::Operand(u32::from(idx)));
            }
            FormalParamRole::DeviceRet(idx) => {
                let key = canonical_buf(true, u32::from(idx));
                if tma_bufs.contains_key(&key) {
                    return Err(XlaError::Verification(format!(
                        "result {idx} bound as both TMA descriptor and raw pointer"
                    )));
                }
                raw_bufs.insert(key);
                abi_bindings.push(KernelParamBinding::DeviceRet(idx));
                wire_bindings.push(KernelArgBinding::Result(u32::from(idx)));
            }
            FormalParamRole::TmaInput(idx) => {
                let key = canonical_buf(false, u32::from(idx));
                if raw_bufs.contains(&key) {
                    return Err(XlaError::Verification(format!(
                        "operand {idx} bound as both raw pointer and TMA descriptor"
                    )));
                }
                let exp = abi
                    .tma_expectations
                    .iter()
                    .find(|e| usize::from(e.param_index) == param_idx)
                    .ok_or_else(|| {
                        XlaError::Verification(format!(
                            "missing FormalTmaExpectation for TmaInput param #{param_idx}"
                        ))
                    })?;
                let (tma_spec, elem_w) =
                    derive_tma_spec_for_expectation(&arg_contracts[idx as usize], exp, target_sm)?;
                let wire_tma = tma_spec_to_wire(key.0, key.1, &tma_spec, elem_w)?;
                if let Some(prev) = tma_bufs.get(&key) {
                    if *prev != wire_tma {
                        return Err(XlaError::Verification(format!(
                            "conflicting TMA descriptors bound to operand {idx}"
                        )));
                    }
                } else {
                    tma_bufs.insert(key, wire_tma);
                    tma_descriptors.push(wire_tma);
                }
                abi_bindings.push(KernelParamBinding::TmaInput {
                    arg_index: idx,
                    spec: tma_spec,
                });
                wire_bindings.push(KernelArgBinding::Operand(u32::from(idx)));
            }
            FormalParamRole::TmaOutput(idx) => {
                let key = canonical_buf(true, u32::from(idx));
                if raw_bufs.contains(&key) {
                    return Err(XlaError::Verification(format!(
                        "result {idx} bound as both raw pointer and TMA descriptor"
                    )));
                }
                let exp = abi
                    .tma_expectations
                    .iter()
                    .find(|e| usize::from(e.param_index) == param_idx)
                    .ok_or_else(|| {
                        XlaError::Verification(format!(
                            "missing FormalTmaExpectation for TmaOutput param #{param_idx}"
                        ))
                    })?;
                let (tma_spec, elem_w) =
                    derive_tma_spec_for_expectation(&ret_contracts[idx as usize], exp, target_sm)?;
                let wire_tma = tma_spec_to_wire(key.0, key.1, &tma_spec, elem_w)?;
                if let Some(prev) = tma_bufs.get(&key) {
                    if *prev != wire_tma {
                        return Err(XlaError::Verification(format!(
                            "conflicting TMA descriptors bound to result {idx}"
                        )));
                    }
                } else {
                    tma_bufs.insert(key, wire_tma);
                    tma_descriptors.push(wire_tma);
                }
                abi_bindings.push(KernelParamBinding::TmaOutput {
                    ret_index: idx,
                    spec: tma_spec,
                });
                wire_bindings.push(KernelArgBinding::Result(u32::from(idx)));
            }
            FormalParamRole::ScalarU32 => {
                let raw = eval_u64_scalar_rule(*rule, &arg_contracts, abi.subbyte_fp4)?;
                let val = u32::try_from(raw).map_err(|_| {
                    XlaError::Verification(format!(
                        "u32 scalar param value {raw} exceeds u32::MAX"
                    ))
                })?;
                abi_bindings.push(KernelParamBinding::ScalarU32(val));
                wire_bindings.push(KernelArgBinding::ScalarU32(val));
            }
            FormalParamRole::ScalarU64 => {
                let val = eval_u64_scalar_rule(*rule, &arg_contracts, abi.subbyte_fp4)?;
                abi_bindings.push(KernelParamBinding::ScalarU64(val));
                wire_bindings.push(KernelArgBinding::ScalarU64(val));
            }
            FormalParamRole::ScalarF32 => {
                let &bits = scalar_f32_bits.get(f32_cursor).ok_or_else(|| {
                    XlaError::Verification(format!(
                        "missing required f32 scalar parameter #{f32_cursor}"
                    ))
                })?;
                f32_cursor += 1;
                abi_bindings.push(KernelParamBinding::ScalarF32Bits(bits));
                wire_bindings.push(KernelArgBinding::ScalarF32Bits(bits));
            }
            FormalParamRole::ScalarF64 => {
                return Err(XlaError::Verification(
                    "unsupported Stage 4 ScalarF64 param role".into(),
                ));
            }
        }
    }
    if f32_cursor != scalar_f32_bits.len() {
        return Err(XlaError::Verification(format!(
            "unused f32 scalar parameters ({} provided, {f32_cursor} consumed)",
            scalar_f32_bits.len()
        )));
    }

    let mut aliases_u8 = Vec::with_capacity(output_aliases.len());
    for a in output_aliases {
        let arg_i = u8::try_from(a.operand_index).map_err(|_| {
            XlaError::Verification(format!("alias operand_index {} > 255", a.operand_index))
        })?;
        let ret_i = u8::try_from(a.result_index).map_err(|_| {
            XlaError::Verification(format!("alias result_index {} > 255", a.result_index))
        })?;
        aliases_u8.push((arg_i, ret_i));
    }

    validate_stage4_launch_against_abi(
        abi,
        &abi_bindings,
        target_sm,
        &arg_contracts,
        &ret_contracts,
        grid,
        abi.required_block,
        abi.required_cluster,
        abi.smem_bytes,
        Some(&aliases_u8),
    )
    .map_err(XlaError::Verification)?;

    Ok(EvaluatedAbiLaunch {
        grid_dims: grid,
        arg_bindings: wire_bindings,
        tma_descriptors,
    })
}

/// Shared emitted Stage 4 PTX payload + metadata consumed by `finalize_stage4_plan` and
/// `finalize_stage4_compile` across `stage4_families`, `stage4_gemm`, and `stage4_attention`.
pub(crate) struct EmittedStage4Kernel {
    pub(crate) entry_symbol: String,
    pub(crate) ptx_version: (u32, u32),
    pub(crate) ptx_text: String,
    pub(crate) formal_abi: FormalKernelAbi,
    pub(crate) zeroed_output_indices: Vec<u32>,
}

impl EmittedStage4Kernel {
    pub(crate) fn from_generated(
        generated: GeneratedKernel,
        family_label: &str,
    ) -> Result<Self, String> {
        let entry_symbol = generated
            .module
            .kernels
            .first()
            .map(|k| k.name.clone())
            .filter(|n| !n.is_empty())
            .ok_or_else(|| format!("{family_label} emitter returned empty PTX module"))?;
        let zeroed_output_indices = generated
            .formal_abi
            .zeroed_ret_indices
            .iter()
            .map(|&i| u32::from(i))
            .collect();
        Ok(Self {
            entry_symbol,
            ptx_version: generated.module.ptx_version,
            ptx_text: generated.ptx_text,
            formal_abi: generated.formal_abi,
            zeroed_output_indices,
        })
    }
}

/// Canonical `(tag, window_size)` wire encoding for [`AttentionMask`].
pub(crate) fn attention_mask_to_wire(mask: AttentionMask) -> (u8, u32) {
    match mask {
        AttentionMask::Full => (0, 0),
        AttentionMask::Causal => (1, 0),
        AttentionMask::SlidingWindow { window_size } => (2, window_size),
    }
}

/// Canonical wire decoder for [`AttentionMask`], rejecting non-zero windows on non-sliding masks
/// and zero windows on sliding-window masks.
pub(crate) fn attention_mask_from_wire(tag: u8, window_size: u32) -> Result<AttentionMask, XlaError> {
    match tag {
        0 => {
            if window_size != 0 {
                return Err(XlaError::Wire("non-zero window_size for Full mask".into()));
            }
            Ok(AttentionMask::Full)
        }
        1 => {
            if window_size != 0 {
                return Err(XlaError::Wire(
                    "non-zero window_size for Causal mask".into(),
                ));
            }
            Ok(AttentionMask::Causal)
        }
        2 => {
            if window_size == 0 {
                return Err(XlaError::Wire(
                    "SlidingWindow requires window_size >= 1".into(),
                ));
            }
            Ok(AttentionMask::SlidingWindow { window_size })
        }
        v => Err(XlaError::Wire(format!("unknown AttentionMask tag {v}"))),
    }
}

/// Parses required `mask` (and `window_size >= 1` for `"sliding_window"`) attributes identically
/// across prefill, FlashDecoding, and QSA attention composites.
pub(crate) fn parse_attention_mask_attr(
    attrs: &mut AttrMap<'_>,
    composite_name: &str,
) -> Result<Result<AttentionMask, String>, XlaError> {
    let mask_name = attrs.take_req_str("mask")?;
    let window_size = if mask_name == "sliding_window" {
        let w = attrs.take_req_u32("window_size")?;
        if w == 0 {
            return Err(XlaError::InvalidContract {
                composite: composite_name.into(),
                detail: "sliding_window mask requires window_size >= 1".into(),
            });
        }
        w
    } else {
        0
    };
    Ok(AttentionMask::from_str_name(mask_name, window_size))
}

/// Parses required `scale` (any finite scale including `0.0` and negative finite scales whose
/// `scale * log2(e)` fits in finite `f32`) plus optional `softcap` / strictly-positive finite
/// `softcap_val` (with finite `softcap_val * log2(e)`).
pub(crate) fn parse_attention_scale_softcap_attrs(
    attrs: &mut AttrMap<'_>,
    composite_name: &str,
) -> Result<(bool, u32, Option<u32>), XlaError> {
    let scale_natural = attrs.take_req_f64("scale")?;
    let scale_log2e = (scale_natural * std::f64::consts::LOG2_E) as f32;
    if !scale_log2e.is_finite() {
        return Err(XlaError::InvalidContract {
            composite: composite_name.into(),
            detail: "attention scale * log2(e) overflows f32".into(),
        });
    }
    let softcap = attrs.take_bool("softcap", false)?;
    let softcap_val_bits = if softcap {
        let sc = attrs.take_req_f32("softcap_val")?;
        if sc <= 0.0 || !(sc * std::f32::consts::LOG2_E).is_finite() {
            return Err(XlaError::InvalidContract {
                composite: composite_name.into(),
                detail: "attention softcap_val must be strictly positive finite f32".into(),
            });
        }
        Some(sc.to_bits())
    } else {
        None
    };
    Ok((softcap, scale_log2e.to_bits(), softcap_val_bits))
}

/// Validates decoded wire `scale_log2e_bits` and optional `softcap_val_bits` identically across
/// prefill, FlashDecoding, and QSA attention plans.
pub(crate) fn validate_attention_scale_softcap_bits(
    scale_log2e_bits: u32,
    softcap: bool,
    softcap_val_bits: Option<u32>,
) -> Result<(), XlaError> {
    if !f32::from_bits(scale_log2e_bits).is_finite() {
        return Err(XlaError::Wire(
            "Attention scale_log2e must be finite f32".into(),
        ));
    }
    match (softcap, softcap_val_bits) {
        (true, Some(bits)) => {
            let sc = f32::from_bits(bits);
            if !sc.is_finite() || sc <= 0.0 || !(sc * std::f32::consts::LOG2_E).is_finite() {
                return Err(XlaError::Wire(
                    "Attention softcap_val must be strictly positive finite f32".into(),
                ));
            }
            Ok(())
        }
        (true, None) => Err(XlaError::Wire(
            "Attention softcap=true requires softcap_val".into(),
        )),
        (false, Some(_)) => Err(XlaError::Wire(
            "Attention softcap=false must not carry softcap_val".into(),
        )),
        (false, None) => Ok(()),
    }
}

pub(crate) fn positive_u32_dim(val: u64, label: &str) -> Result<u32, String> {
    if val == 0 {
        return Err(format!("{label} must be positive"));
    }
    u32::try_from(val).map_err(|_| format!("{label}={val} exceeds u32::MAX"))
}

pub(crate) fn decay_kind_to_u8(decay: DecayKind) -> u8 {
    match decay {
        DecayKind::None => 0,
        DecayKind::PerHead => 1,
        DecayKind::PerKeyDim => 2,
    }
}

pub(crate) fn decay_kind_from_u8(tag: u8) -> Result<DecayKind, XlaError> {
    match tag {
        0 => Ok(DecayKind::None),
        1 => Ok(DecayKind::PerHead),
        2 => Ok(DecayKind::PerKeyDim),
        other => Err(XlaError::Wire(format!("unknown DecayKind tag {other}"))),
    }
}

pub(crate) fn parse_recurrence_decay_attr(s: &str) -> Result<DecayKind, String> {
    match s {
        "none" => Ok(DecayKind::None),
        "per_head" => Ok(DecayKind::PerHead),
        "per_key_dim" => Ok(DecayKind::PerKeyDim),
        other => Err(format!("unsupported recurrence decay {other:?}")),
    }
}

/// Builds target-bound `AttentionHardwareFacts` honoring nonzero `smem_per_block_optin` and
/// `sm_count` ceilings from XLA's `DeviceTarget`. Shared by prefill (`stage4_families`) and
/// FlashDecoding/QSA (`stage4_attention`).
pub(crate) fn effective_attention_facts(
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
) -> Result<AttentionHardwareFacts, String> {
    let mut facts = AttentionHardwareFacts::for_sm(target_sm)
        .map_err(|err| format!("unsupported attention target {target_sm}: {err:?}"))?;
    if max_smem_bytes > 0 {
        facts.max_smem_bytes = facts.max_smem_bytes.min(max_smem_bytes);
    }
    if sm_count > 0 {
        facts.multiprocessors = sm_count.clamp(1, 4096);
    }
    Ok(facts)
}

/// Builds target-bound `RecurrenceHardwareFacts` honoring nonzero `smem_per_block_optin` and
/// `sm_count` ceilings from XLA's `DeviceTarget`. Shared by chunked (`stage4_families`) and
/// step/backward/conv1d (`stage4_recurrence`) composites.
pub(crate) fn effective_recurrence_facts(
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
) -> Result<RecurrenceHardwareFacts, String> {
    let mut facts = RecurrenceHardwareFacts::for_sm(target_sm)
        .map_err(|err| format!("unsupported recurrence target {target_sm}: {err:?}"))?;
    if max_smem_bytes > 0 {
        facts.max_smem_bytes = facts.max_smem_bytes.min(max_smem_bytes);
    }
    if sm_count > 0 {
        facts.multiprocessors = sm_count.clamp(1, 4096);
    }
    Ok(facts)
}

/// Validates composite version, target SM mapping, and driver minimum PTX ISA at plan time.
pub(crate) fn check_plan_target(req: &RegionPlanRequest) -> Result<TargetSm, String> {
    if req.composite_version != 1 {
        return Err(format!(
            "unsupported {} version {}",
            req.composite_name, req.composite_version
        ));
    }
    let Some(target_sm) = req.target.to_target_sm() else {
        return Err(format!(
            "unsupported target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ));
    };
    if !driver_ptx_supports_target(
        target_sm,
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
    ) {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Err(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        ));
    }
    Ok(target_sm)
}

/// Shared Stage 4 plan finalizer: enforces runtime SMEM ceiling, emitted PTX ISA version ceiling,
/// FormalKernelAbi + TMA certification, row-major layout assignment, and canonical plan digest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    emitted: &EmittedStage4Kernel,
    output_aliases: Vec<OutputAlias>,
    scalar_f32_bits: &[u32],
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
) -> Result<PlanOutcome, XlaError> {
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && emitted.formal_abi.smem_bytes > smem_limit {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {composite_name} SMEM {} B exceeds target smem_per_block_optin {} B",
            emitted.formal_abi.smem_bytes, smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = emitted.ptx_version;
    if !driver_ptx_supports_version(
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
        ptx_maj,
        ptx_min,
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }
    if let Err(err) = evaluate_formal_abi_launch(
        &emitted.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &output_aliases,
        scalar_f32_bits,
        false,
        composite_name,
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {composite_name} ABI check declined: {err}"
        )));
    }

    let operand_layouts: Vec<Vec<u32>> = req
        .operands
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect();
    let result_layouts: Vec<Vec<u32>> = req
        .results
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect();

    let mut dw = DigestWriter::new(digest_domain);
    dw.write_u32(RIME_XLA_ABI_VERSION);
    dw.write_u16(target_sm.as_u16());
    dw.write_str(composite_name);
    dw.write_str(RIME_XLA_CUSTOM_CALL_TARGET);
    dw.write_bytes(&backend_config);
    for l in &operand_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    for l in &result_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    dw.write_u32(output_aliases.len() as u32);
    for a in &output_aliases {
        dw.write_u32(a.result_index);
        dw.write_u32(a.operand_index);
    }

    Ok(PlanOutcome::Accepted(RegionPlanResponse {
        plan_digest: dw.finalize().0,
        custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
        operand_layouts,
        result_layouts,
        output_aliases,
        backend_config,
    }))
}

/// Validates target SM mapping, plan/request SM agreement, and driver minimum PTX ISA at compile time.
pub(crate) fn check_compile_target(
    req: &CompileKernelRequest,
    plan_target_sm: TargetSm,
    composite_name: &str,
) -> Result<TargetSm, XlaError> {
    let target_sm = req.target.to_target_sm().ok_or_else(|| {
        XlaError::Verification(format!(
            "unsupported CUDA target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ))
    })?;
    if plan_target_sm != target_sm {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} plan target {plan_target_sm} != compile request target {target_sm}"
        )));
    }
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_target(
            target_sm,
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
        )
    {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }
    Ok(target_sm)
}

/// Shared Stage 4 compile finalizer: enforces SMEM & PTX version bounds, evaluates finalized
/// `FormalKernelAbi` bindings & TMA descriptors, assembles CUBIN or wraps PTX, and computes
/// canonical `kernel_digest`.
pub(crate) fn finalize_stage4_compile(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    emitted: EmittedStage4Kernel,
    scalar_f32_bits: &[u32],
    use_pdl: bool,
    composite_name: &str,
) -> Result<CompileKernelResponse, XlaError> {
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && emitted.formal_abi.smem_bytes > smem_limit {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} SMEM {} B exceeds target smem_per_block_optin {} B",
            emitted.formal_abi.smem_bytes, smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = emitted.ptx_version;
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_version(
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
            ptx_maj,
            ptx_min,
        )
    {
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }

    let evaluated = evaluate_formal_abi_launch(
        &emitted.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &req.output_aliases,
        scalar_f32_bits,
        true,
        composite_name,
    )?;

    let (payload, metrics) =
        assemble_or_wrap_ptx(emitted.ptx_text, target_sm, &emitted.entry_symbol, req)?;
    let block_dims = emitted.formal_abi.required_block;
    let raw_cluster = emitted.formal_abi.required_cluster;
    let cluster_dims = if raw_cluster == [1, 1, 1] {
        [0, 0, 0]
    } else {
        raw_cluster
    };
    let shared_memory_bytes = emitted.formal_abi.smem_bytes;
    let zeroed_output_indices = emitted.zeroed_output_indices;
    let kernel_digest = compute_kernel_digest(
        target_sm,
        &emitted.entry_symbol,
        &payload,
        evaluated.grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        &evaluated.arg_bindings,
        &evaluated.tma_descriptors,
        &zeroed_output_indices,
        use_pdl,
    );

    Ok(CompileKernelResponse {
        kernel_digest,
        entry_symbol: emitted.entry_symbol,
        payload,
        grid_dims: evaluated.grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        arg_bindings: evaluated.arg_bindings,
        tma_descriptors: evaluated.tma_descriptors,
        zeroed_output_indices,
        use_pdl,
        metrics,
    })
}
