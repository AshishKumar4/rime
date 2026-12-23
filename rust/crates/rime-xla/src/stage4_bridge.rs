//! Shared Stage 4 `FormalKernelAbi` launch certification, TMA descriptor derivation, layout
//! validation, attention scalar/mask codecs, and plan/compile finalization for `librime_xla.a`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth shared by `stage4_rows`, `stage4_families`, `stage4_gemm`, and
//! `stage4_attention`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::FormalKernelAbi;
use rime_ptx::codegen::attention::AttentionMask;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::DecayKind;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaInterleave, TmaL2Promotion, TmaOobFill,
    TmaSwizzle, TmaTiledSpec,
};

use crate::compile::{CompiledKernel, EmittedKernel, assemble_or_wrap_ptx, compute_kernel_digest};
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
    if desc.dims.is_empty() || desc.dims.len() > 5 {
        return Err(XlaError::Verification(format!(
            "{family_label} requires tensor rank 1..=5, got rank {}",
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
    let mut dims = [1u64; 5];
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
        Ok(self.take_opt_f32(key)?.unwrap_or(default))
    }

    pub(crate) fn take_opt_f32(&mut self, key: &str) -> Result<Option<f32>, XlaError> {
        match self.take_opt_f64(key)? {
            Some(v) if !(v as f32).is_finite() => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be a finite f32"),
            }),
            v => Ok(v.map(|v| v as f32)),
        }
    }

    pub(crate) fn take_opt_f64(&mut self, key: &str) -> Result<Option<f64>, XlaError> {
        match self.entries.remove(key) {
            None => Ok(None),
            Some(AttrValue::F64(v)) if v.is_finite() => Ok(Some(*v)),
            Some(AttrValue::I64(v)) => Ok(Some(*v as f64)),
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

    pub(crate) fn take_u32_list(&mut self, key: &str) -> Result<Option<Vec<u32>>, XlaError> {
        match self.entries.remove(key) {
            None => Ok(None),
            Some(AttrValue::I64List(values)) => values
                .iter()
                .map(|v| {
                    u32::try_from(*v).map_err(|_| XlaError::InvalidContract {
                        composite: self.composite.into(),
                        detail: format!("attribute {key:?} value {v} out of u32 range"),
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be an integer list"),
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

/// Translates a certified tensor map into the descriptor XLA's `KernelArguments` encodes.
fn tma_spec_to_wire(
    (is_result, buffer_index): (bool, u32),
    spec: &TmaTiledSpec,
) -> Result<TmaDescriptorBinding, XlaError> {
    let element_byte_width = spec
        .data_type
        .element_bytes()
        .and_then(|bytes| u8::try_from(bytes).ok())
        .ok_or_else(|| {
            XlaError::Verification(format!(
                "TMA data type {:?} is not representable in XLA StreamExecutor TmaDescriptor",
                spec.data_type
            ))
        })?;
    let rank = spec.rank as usize;
    let mut global_dims = [0u64; 5];
    let mut global_strides = [0u64; 4];
    let mut box_dims = [0u32; 5];
    let mut element_strides = [0u32; 5];
    global_dims[..rank].copy_from_slice(&spec.global_dim[..rank]);
    box_dims[..rank].copy_from_slice(&spec.box_dim[..rank]);
    element_strides[..rank].copy_from_slice(&spec.element_stride[..rank]);
    global_strides[..rank - 1].copy_from_slice(&spec.global_stride_bytes[..rank - 1]);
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

/// One certified launch as XLA's custom kernel thunk takes it.
pub(crate) struct XlaLaunch {
    pub(crate) grid_dims: [u32; 3],
    pub(crate) arg_bindings: Vec<KernelArgBinding>,
    pub(crate) tma_descriptors: Vec<TmaDescriptorBinding>,
    /// XLA's tensors as the ABI sees them.
    pub(crate) args: Vec<BufferContract>,
    pub(crate) rets: Vec<BufferContract>,
}

/// Evaluates `abi`'s launch rules on XLA's tensors ([`FormalKernelAbi::eval_launch`], their one
/// owner) and translates the certified launch to XLA's kernel arguments.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_xla_launch(
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    operands: &[TensorDesc],
    results: &[TensorDesc],
    output_aliases: &[OutputAlias],
    scalar_f32_bits: &[u32],
    require_finalized_layout: bool,
    family_label: &str,
) -> Result<XlaLaunch, XlaError> {
    let contracts = |tensors: &[TensorDesc]| {
        tensors
            .iter()
            .map(|t| tensor_to_buffer_contract(t, require_finalized_layout, family_label))
            .collect::<Result<Vec<_>, _>>()
    };
    let arg_contracts = contracts(operands)?;
    let ret_contracts = contracts(results)?;
    let free_scalars: Vec<KernelParamBinding> = scalar_f32_bits
        .iter()
        .map(|&bits| KernelParamBinding::ScalarF32Bits(bits))
        .collect();

    let mut operand_of_result: BTreeMap<u32, u32> = BTreeMap::new();
    let mut aliases = Vec::with_capacity(output_aliases.len());
    for alias in output_aliases {
        let (Ok(arg), Ok(ret)) = (
            u8::try_from(alias.operand_index),
            u8::try_from(alias.result_index),
        ) else {
            return Err(XlaError::Verification(format!(
                "output alias (result {} -> operand {}) is beyond any kernel's buffers",
                alias.result_index, alias.operand_index
            )));
        };
        if operand_of_result
            .insert(alias.result_index, alias.operand_index)
            .is_some()
        {
            return Err(XlaError::Verification(format!(
                "duplicate output alias for result {}",
                alias.result_index
            )));
        }
        aliases.push((arg, ret));
    }

    let launch = abi
        .eval_launch(
            target_sm,
            &arg_contracts,
            &ret_contracts,
            &free_scalars,
            Some(&aliases),
        )
        .map_err(|violation| XlaError::Verification(violation.to_string()))?;

    // XLA's `KernelArguments` keeps one slot per distinct buffer, an aliased result sharing its
    // operand's, so one buffer cannot be both a raw pointer and a tensor map, nor two maps.
    let result_slot = |index: u8| match operand_of_result.get(&u32::from(index)) {
        Some(&operand) => (false, operand),
        None => (true, u32::from(index)),
    };
    let mut slots: BTreeMap<(bool, u32), Option<TmaDescriptorBinding>> = BTreeMap::new();
    let mut arg_bindings = Vec::with_capacity(launch.bindings().len());
    let mut tma_descriptors = Vec::new();
    for binding in launch.bindings() {
        let (slot, map, wire) = match *binding {
            KernelParamBinding::DeviceArg(arg) => {
                let index = u32::from(arg);
                ((false, index), None, KernelArgBinding::Operand(index))
            }
            KernelParamBinding::DeviceRet(ret) => {
                let index = u32::from(ret);
                (result_slot(ret), None, KernelArgBinding::Result(index))
            }
            KernelParamBinding::TmaInput { arg_index, spec } => {
                let index = u32::from(arg_index);
                let slot = (false, index);
                let map = tma_spec_to_wire(slot, &spec)?;
                (slot, Some(map), KernelArgBinding::Operand(index))
            }
            KernelParamBinding::TmaOutput { ret_index, spec } => {
                let index = u32::from(ret_index);
                let slot = result_slot(ret_index);
                let map = tma_spec_to_wire(slot, &spec)?;
                (slot, Some(map), KernelArgBinding::Result(index))
            }
            KernelParamBinding::ScalarU32(value) => {
                arg_bindings.push(KernelArgBinding::ScalarU32(value));
                continue;
            }
            KernelParamBinding::ScalarU64(value) => {
                arg_bindings.push(KernelArgBinding::ScalarU64(value));
                continue;
            }
            KernelParamBinding::ScalarF32Bits(bits) => {
                arg_bindings.push(KernelArgBinding::ScalarF32Bits(bits));
                continue;
            }
            KernelParamBinding::ScalarF64Bits(bits) => {
                arg_bindings.push(KernelArgBinding::ScalarF64Bits(bits));
                continue;
            }
        };
        match slots.insert(slot, map) {
            None => tma_descriptors.extend(map),
            Some(bound) if bound == map => {}
            Some(_) => {
                return Err(XlaError::Verification(format!(
                    "{family_label} binds one buffer two ways ({wire:?}): XLA passes each buffer once"
                )));
            }
        }
        arg_bindings.push(wire);
    }

    Ok(XlaLaunch {
        grid_dims: launch.grid(),
        arg_bindings,
        tma_descriptors,
        args: arg_contracts,
        rets: ret_contracts,
    })
}

/// A family's planning error as the reason XLA logs for falling back; an internal defect stays one.
pub(crate) fn emit_reason<P: std::fmt::Debug>(err: EmitError<P>) -> EmitError<String> {
    match err {
        EmitError::Plan(reason) => EmitError::Plan(format!("{reason:?}")),
        EmitError::Internal(diagnosis) => EmitError::Internal(diagnosis),
    }
}

/// Splits an emission at plan time: a request the planner rejects declines, so XLA falls back to its
/// own lowering, while a kernel its own audit rejects fails the compile instead of hiding as one.
pub(crate) fn planned_emission(
    emission: Result<GeneratedKernel, EmitError<String>>,
    composite_name: &str,
) -> Result<Result<GeneratedKernel, String>, XlaError> {
    match emission {
        Ok(kernel) => Ok(Ok(kernel)),
        Err(EmitError::Plan(reason)) => Ok(Err(format!(
            "Stage 4 {composite_name} kernel rejected: {reason}"
        ))),
        Err(internal) => Err(emission_failure(composite_name, internal)),
    }
}

/// Any emission failure after a plan was accepted, or an internal one at plan time, fails the compile.
pub(crate) fn emission_failure(composite_name: &str, err: EmitError<String>) -> XlaError {
    XlaError::Verification(format!("Stage 4 {composite_name} PTX emission failed: {err}"))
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

/// Hardware facts of the exact launch device: the catalog's facts for `target_sm`, narrowed to the
/// opt-in shared memory and multiprocessor count XLA's `DeviceTarget` reports (`0` = unreported).
/// The ONE place every Stage 4 composite takes its planning facts from.
pub(crate) fn device_facts(
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
) -> Result<NvidiaTargetFacts, String> {
    let mut facts = NvidiaTargetFacts::for_sm(target_sm)
        .map_err(|err| format!("no hardware facts for target {target_sm}: {err:?}"))?;
    if max_smem_bytes > 0 {
        facts.max_smem_bytes = facts.max_smem_bytes.min(max_smem_bytes);
    }
    if sm_count > 0 {
        facts.multiprocessors = sm_count;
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

/// Shared Stage 4 plan finalizer operating directly on a planned [`FormalKernelAbi`] and PTX ISA
/// version without requiring PTX text emission or protocol auditing at plan time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan_abi(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    formal_abi: &FormalKernelAbi,
    ptx_version: (u32, u32),
    output_aliases: Vec<OutputAlias>,
    scalar_f32_bits: &[u32],
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
) -> Result<PlanOutcome, XlaError> {
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && formal_abi.smem_bytes > smem_limit {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {composite_name} SMEM {} B exceeds target smem_per_block_optin {} B",
            formal_abi.smem_bytes, smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = ptx_version;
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
    if let Err(err) = certify_xla_launch(
        formal_abi,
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

/// The aliases a kernel's formal ABI requires, as XLA states them: each result that its operand of zeros holds.
pub(crate) fn required_output_aliases(abi: &FormalKernelAbi) -> Vec<OutputAlias> {
    abi.allowed_aliases
        .iter()
        .filter(|alias| alias.required)
        .map(|alias| OutputAlias { result_index: u32::from(alias.ret_index), operand_index: u32::from(alias.arg_index) })
        .collect()
}

/// Shared Stage 4 plan finalizer: enforces runtime SMEM ceiling, emitted PTX ISA version ceiling,
/// FormalKernelAbi + TMA certification, row-major layout assignment, and canonical plan digest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    emitted: &GeneratedKernel,
    output_aliases: Vec<OutputAlias>,
    scalar_f32_bits: &[u32],
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
) -> Result<PlanOutcome, XlaError> {
    finalize_stage4_plan_abi(
        req,
        target_sm,
        &emitted.formal_abi,
        emitted.module.ptx_version,
        output_aliases,
        scalar_f32_bits,
        backend_config,
        digest_domain,
        composite_name,
    )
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
    emitted: GeneratedKernel,
    scalar_f32_bits: &[u32],
    use_pdl: bool,
    composite_name: &str,
) -> Result<CompiledKernel, XlaError> {
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && emitted.formal_abi.smem_bytes > smem_limit {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} SMEM {} B exceeds target smem_per_block_optin {} B",
            emitted.formal_abi.smem_bytes, smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = emitted.module.ptx_version;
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

    let evaluated = certify_xla_launch(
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
        assemble_or_wrap_ptx(emitted.ptx_text.clone(), target_sm, &emitted.symbol, req)?;
    let block_dims = emitted.formal_abi.required_block;
    let raw_cluster = emitted.formal_abi.required_cluster;
    let cluster_dims = if raw_cluster == [1, 1, 1] {
        [0, 0, 0]
    } else {
        raw_cluster
    };
    let shared_memory_bytes = emitted.formal_abi.smem_bytes;
    let zeroed = emitted.formal_abi.zeroed_ret_indices.iter();
    let zeroed_output_indices: Vec<u32> = zeroed.map(|&index| u32::from(index)).collect();
    let kernel_digest = compute_kernel_digest(
        target_sm,
        &emitted.symbol,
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

    let response = CompileKernelResponse {
        kernel_digest,
        entry_symbol: emitted.symbol.clone(),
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
    };
    let (args, rets, scalars) = (evaluated.args, evaluated.rets, scalar_f32_bits.to_vec());
    Ok(CompiledKernel { response, emitted: EmittedKernel { kernel: emitted, args, rets, scalars } })
}
