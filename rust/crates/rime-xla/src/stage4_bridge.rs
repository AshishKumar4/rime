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
    AttrValue, CompileKernelRequest, CompileKernelResponse, Dtype, KernelArgBinding,
    KernelLaunchSpec, OutputAlias, RegionPlanRequest, RegionPlanResponse, ScratchBufferSpec,
    ScratchZeroRegion, TensorDesc, TmaBufferKind, TmaDescriptorBinding,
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
    (buffer_kind, buffer_index, byte_offset): (TmaBufferKind, u32, u64),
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
        buffer_kind,
        buffer_index,
        byte_offset,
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
/// owner) and translates the certified launch to XLA's kernel arguments, remapping local
/// operand/result/scratch indices onto composite-wide indices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_xla_launch_mapped(
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    composite_operands: &[TensorDesc],
    composite_results: &[TensorDesc],
    composite_aliases: &[OutputAlias],
    operand_indices: &[u32],
    result_indices: &[u32],
    scratch_bindings: &[(u32, u64)],
    scratch_buffers: &[ScratchBufferSpec],
    free_scalars: &[KernelParamBinding],
    require_finalized_layout: bool,
    family_label: &str,
) -> Result<XlaLaunch, XlaError> {
    if scratch_bindings.len() != abi.scratch_specs.len() {
        return Err(XlaError::Verification(format!(
            "{family_label} supplied {} scratch bindings for {} scratch_specs",
            scratch_bindings.len(),
            abi.scratch_specs.len()
        )));
    }
    for (local_s, (&(comp_s, byte_off), spec)) in
        scratch_bindings.iter().zip(abi.scratch_specs.iter()).enumerate()
    {
        let Some(buf) = scratch_buffers.get(comp_s as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] targets out-of-range composite scratch {comp_s}"
            )));
        };
        let need_align = spec
            .min_align
            .max(u32::from(abi.starts.scratches.get(local_s).copied().unwrap_or(1)));
        if buf.align_bytes < need_align {
            return Err(XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] alignment {} B < required {} B",
                buf.align_bytes, need_align
            )));
        }
        if byte_off >= buf.size_bytes || !byte_off.is_multiple_of(u64::from(need_align)) {
            return Err(XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] byte_offset {byte_off} invalid for size {} B / align {} B",
                buf.size_bytes, need_align
            )));
        }
    }

    let mut arg_contracts = Vec::with_capacity(operand_indices.len());
    for &op_idx in operand_indices {
        let Some(t) = composite_operands.get(op_idx as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} operand index {op_idx} out of range ({} operands)",
                composite_operands.len()
            )));
        };
        arg_contracts.push(tensor_to_buffer_contract(
            t,
            require_finalized_layout,
            family_label,
        )?);
    }
    let mut ret_contracts = Vec::with_capacity(result_indices.len());
    for &res_idx in result_indices {
        let Some(t) = composite_results.get(res_idx as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} result index {res_idx} out of range ({} results)",
                composite_results.len()
            )));
        };
        ret_contracts.push(tensor_to_buffer_contract(
            t,
            require_finalized_layout,
            family_label,
        )?);
    }

    let mut comp_op_of_res: BTreeMap<u32, u32> = BTreeMap::new();
    let mut local_aliases = Vec::new();
    for alias in composite_aliases {
        if comp_op_of_res
            .insert(alias.result_index, alias.operand_index)
            .is_some()
        {
            return Err(XlaError::Verification(format!(
                "duplicate output alias for result {}",
                alias.result_index
            )));
        }
        if let (Some(local_r), Some(local_a)) = (
            result_indices.iter().position(|&r| r == alias.result_index),
            operand_indices.iter().position(|&a| a == alias.operand_index),
        ) {
            let (Ok(arg), Ok(ret)) = (u8::try_from(local_a), u8::try_from(local_r)) else {
                return Err(XlaError::Verification(format!(
                    "output alias (result {} -> operand {}) is beyond any kernel's buffers",
                    alias.result_index, alias.operand_index
                )));
            };
            local_aliases.push((arg, ret));
        }
    }

    let launch = abi
        .eval_launch(
            target_sm,
            &arg_contracts,
            &ret_contracts,
            free_scalars,
            Some(&local_aliases),
        )
        .map_err(|violation| XlaError::Verification(violation.to_string()))?;

    // XLA's `KernelArguments` keeps one slot per distinct buffer, an aliased result sharing its
    // operand's, so one buffer cannot be both a raw pointer and a tensor map, nor two maps.
    let result_slot = |comp_res: u32| match comp_op_of_res.get(&comp_res) {
        Some(&operand) => (TmaBufferKind::Operand, operand, 0u64),
        None => (TmaBufferKind::Result, comp_res, 0u64),
    };
    let mut slots: BTreeMap<(TmaBufferKind, u32, u64), Option<TmaDescriptorBinding>> =
        BTreeMap::new();
    let mut arg_bindings = Vec::with_capacity(launch.bindings().len());
    let mut tma_descriptors = Vec::new();
    for binding in launch.bindings() {
        let (slot, map, wire) = match *binding {
            KernelParamBinding::DeviceArg(arg) => {
                let comp = operand_indices[usize::from(arg)];
                (
                    (TmaBufferKind::Operand, comp, 0),
                    None,
                    KernelArgBinding::Operand(comp),
                )
            }
            KernelParamBinding::DeviceRet(ret) => {
                let comp = result_indices[usize::from(ret)];
                (result_slot(comp), None, KernelArgBinding::Result(comp))
            }
            KernelParamBinding::Scratch(s) => {
                let (comp_s, byte_offset) = scratch_bindings[usize::from(s)];
                (
                    (TmaBufferKind::Scratch, comp_s, byte_offset),
                    None,
                    KernelArgBinding::Scratch {
                        index: comp_s,
                        byte_offset,
                    },
                )
            }
            KernelParamBinding::TmaInput { arg_index, spec } => {
                let comp = operand_indices[usize::from(arg_index)];
                let slot = (TmaBufferKind::Operand, comp, 0);
                let map = tma_spec_to_wire(slot, &spec)?;
                (slot, Some(map), KernelArgBinding::Operand(comp))
            }
            KernelParamBinding::TmaOutput { ret_index, spec } => {
                let comp = result_indices[usize::from(ret_index)];
                let slot = result_slot(comp);
                let map = tma_spec_to_wire(slot, &spec)?;
                (slot, Some(map), KernelArgBinding::Result(comp))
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

/// Evaluates `abi`'s launch rules on XLA's tensors for a standard 1:1 single-launch composite.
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
    let operand_indices: Vec<u32> = (0..operands.len() as u32).collect();
    let result_indices: Vec<u32> = (0..results.len() as u32).collect();
    let free_scalars: Vec<KernelParamBinding> = scalar_f32_bits
        .iter()
        .map(|&bits| KernelParamBinding::ScalarF32Bits(bits))
        .collect();
    certify_xla_launch_mapped(
        abi,
        target_sm,
        operands,
        results,
        output_aliases,
        &operand_indices,
        &result_indices,
        &[],
        &[],
        &free_scalars,
        require_finalized_layout,
        family_label,
    )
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
pub(crate) fn planned_emission<T>(
    emission: Result<T, EmitError<String>>,
    composite_name: &str,
) -> Result<Result<T, String>, XlaError> {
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
    if let Some(reason) = planned_kernel_declined(req, target_sm, formal_abi, ptx_version, composite_name) {
        return Ok(PlanOutcome::Declined(reason));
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

    finalize_stage4_plan_with_scratch(
        req,
        target_sm,
        output_aliases,
        Vec::new(),
        backend_config,
        digest_domain,
        composite_name,
    )
}

/// Why the target declines a planned kernel of `formal_abi` and module `ptx_version`: shared memory past its
/// opt-in, or a module newer than its driver's PTX ISA; None where it takes it.
fn planned_kernel_declined(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    formal_abi: &FormalKernelAbi,
    ptx_version: (u32, u32),
    composite_name: &str,
) -> Option<String> {
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && formal_abi.smem_bytes > smem_limit {
        return Some(format!(
            "Stage 4 {composite_name} SMEM {} B exceeds target smem_per_block_optin {} B",
            formal_abi.smem_bytes, smem_limit
        ));
    }
    let (ptx_maj, ptx_min) = ptx_version;
    (!driver_ptx_supports_version(req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min))
        .then(|| {
            format!(
                "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
                req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
            )
        })
}

/// A plan of ordered `launches` through `scratch_buffers`: each launch's kernel one the target takes
/// (`planned_kernel_declined`) and its ABI certified against the composite's operands and results it maps
/// (`certify_xla_launch_mapped`), else declined; then `finalize_stage4_plan_with_scratch`.
pub(crate) fn finalize_stage4_plan_launches(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    launches: &[Stage4LaunchInput],
    scratch_buffers: Vec<ScratchBufferSpec>,
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
) -> Result<PlanOutcome, XlaError> {
    for launch in launches {
        let (abi, ptx_version) = (&launch.emitted.formal_abi, launch.emitted.module.ptx_version);
        if let Some(reason) = planned_kernel_declined(req, target_sm, abi, ptx_version, composite_name) {
            return Ok(PlanOutcome::Declined(reason));
        }
        if let Err(err) = certify_xla_launch_mapped(
            abi,
            target_sm,
            &req.operands,
            &req.results,
            &[],
            &launch.operand_indices,
            &launch.result_indices,
            &launch.scratch_bindings,
            &scratch_buffers,
            &launch.free_scalars,
            false,
            composite_name,
        ) {
            return Ok(PlanOutcome::Declined(format!("Stage 4 {composite_name} ABI check declined: {err}")));
        }
    }
    finalize_stage4_plan_with_scratch(
        req,
        target_sm,
        Vec::new(),
        scratch_buffers,
        backend_config,
        digest_domain,
        composite_name,
    )
}

/// General plan finalizer supporting declared scratch buffers and/or multiple ordered launches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan_with_scratch(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    output_aliases: Vec<OutputAlias>,
    scratch_buffers: Vec<ScratchBufferSpec>,
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
) -> Result<PlanOutcome, XlaError> {
    for spec in &scratch_buffers {
        spec.validate()?;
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
    dw.write_u32(scratch_buffers.len() as u32);
    for s in &scratch_buffers {
        dw.write_u64(s.size_bytes);
        dw.write_u32(s.align_bytes);
    }

    Ok(PlanOutcome::Accepted(RegionPlanResponse {
        plan_digest: dw.finalize().0,
        custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
        operand_layouts,
        result_layouts,
        output_aliases,
        scratch_buffers,
        backend_config,
    }))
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

/// One emitted launch stage feeding [`finalize_stage4_compile_launches`].
pub(crate) struct Stage4LaunchInput {
    pub(crate) emitted: GeneratedKernel,
    pub(crate) operand_indices: Vec<u32>,
    pub(crate) result_indices: Vec<u32>,
    pub(crate) scratch_bindings: Vec<(u32, u64)>,
    pub(crate) free_scalars: Vec<KernelParamBinding>,
    pub(crate) zeroed_scratch_regions: Vec<ScratchZeroRegion>,
    pub(crate) use_pdl: bool,
}

/// Shared multi-launch / scratch Stage 4 compile finalizer: enforces SMEM, PTX version,
/// `FormalKernelAbi` certification, scratch alignment & zero-region bounds, and result coverage
/// across the ordered sequence of launches, returning a canonical ABI v4 [`CompiledKernel`].
pub(crate) fn finalize_stage4_compile_launches(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    scratch_buffers: Vec<ScratchBufferSpec>,
    launch_inputs: Vec<Stage4LaunchInput>,
    composite_name: &str,
) -> Result<CompiledKernel, XlaError> {
    if launch_inputs.is_empty() {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} emitted zero launches"
        )));
    }
    for s in &scratch_buffers {
        s.validate()?;
    }

    let smem_limit = req.target.smem_per_block_optin;
    let mut launches = Vec::with_capacity(launch_inputs.len());
    let mut emitted_list = Vec::with_capacity(launch_inputs.len());
    let mut covered_results = vec![false; req.results.len()];

    for input in launch_inputs {
        let emitted = input.emitted;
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
        for zr in &input.zeroed_scratch_regions {
            zr.validate(&scratch_buffers)?;
        }

        let evaluated = certify_xla_launch_mapped(
            &emitted.formal_abi,
            target_sm,
            &req.operands,
            &req.results,
            &req.output_aliases,
            &input.operand_indices,
            &input.result_indices,
            &input.scratch_bindings,
            &scratch_buffers,
            &input.free_scalars,
            true,
            composite_name,
        )?;
        for &res_idx in &input.result_indices {
            if let Some(slot) = covered_results.get_mut(res_idx as usize) {
                *slot = true;
            }
        }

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
        let zeroed_output_indices: Vec<u32> = emitted
            .formal_abi
            .zeroed_ret_indices
            .iter()
            .map(|&local_idx| input.result_indices[usize::from(local_idx)])
            .collect();
        let scalars: Vec<u32> = input
            .free_scalars
            .iter()
            .filter_map(|b| match *b {
                KernelParamBinding::ScalarF32Bits(bits) => Some(bits),
                _ => None,
            })
            .collect();

        launches.push(KernelLaunchSpec {
            entry_symbol: emitted.symbol.clone(),
            payload,
            grid_dims: evaluated.grid_dims,
            block_dims,
            cluster_dims,
            shared_memory_bytes,
            arg_bindings: evaluated.arg_bindings,
            tma_descriptors: evaluated.tma_descriptors,
            zeroed_output_indices,
            zeroed_scratch_regions: input.zeroed_scratch_regions,
            use_pdl: input.use_pdl,
            metrics,
        });
        emitted_list.push(EmittedKernel {
            kernel: emitted,
            args: evaluated.args,
            rets: evaluated.rets,
            scalars,
        });
    }

    if let Some(missing) = covered_results.iter().position(|&ok| !ok) {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} launches leave composite result {missing} unwritten"
        )));
    }

    let kernel_digest = compute_kernel_digest(target_sm, &scratch_buffers, &launches);
    let response = CompileKernelResponse {
        kernel_digest,
        scratch_buffers,
        launches,
    };
    Ok(CompiledKernel {
        response,
        emitted: emitted_list,
    })
}

/// Shared single-launch Stage 4 compile finalizer (delegates to [`finalize_stage4_compile_launches`]).
pub(crate) fn finalize_stage4_compile(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    emitted: GeneratedKernel,
    scalar_f32_bits: &[u32],
    use_pdl: bool,
    composite_name: &str,
) -> Result<CompiledKernel, XlaError> {
    let input = Stage4LaunchInput {
        emitted,
        operand_indices: (0..req.operands.len() as u32).collect(),
        result_indices: (0..req.results.len() as u32).collect(),
        scratch_bindings: Vec::new(),
        free_scalars: scalar_f32_bits
            .iter()
            .map(|&bits| KernelParamBinding::ScalarF32Bits(bits))
            .collect(),
        zeroed_scratch_regions: Vec::new(),
        use_pdl,
    };
    finalize_stage4_compile_launches(req, target_sm, Vec::new(), vec![input], composite_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{ArchSuffix, DeviceTarget, Dtype};
    use rime_ptx::codegen::abi::{
        BufferStarts, DimConstraint, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
        FormalTensorSpec, GridDimRule, dtype_mask,
    };
    use rime_ptx::codegen::certify::certify_kernel_module;
    use rime_ptx::codegen::ir::{
        KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
    };
    use rime_ptx::codegen::ptx_parse::parse_ptx_body;

    fn b300_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 1980,
            smem_per_block_optin: 232_448,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
        }
    }

    fn tensor_f32_4(with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype: Dtype::F32,
            dims: vec![4],
            minor_to_major: if with_layout { vec![0] } else { Vec::new() },
        }
    }

    fn make_scratch_kernel(symbol: &str, min_align: u32) -> GeneratedKernel {
        let abi = FormalKernelAbi {
            target_sm: TargetSm::Sm103a,
            required_block: [32, 1, 1],
            required_cluster: [1, 1, 1],
            smem_bytes: 0,
            grid_rules: [GridDimRule::Const(1), GridDimRule::Const(1), GridDimRule::Const(1)],
            arg_specs: vec![FormalTensorSpec {
                dtype_mask: dtype_mask(Dtype::F32 as u8),
                dims: vec![DimConstraint::Const(4)],
                row_major_contiguous: true,
            }],
            ret_specs: vec![FormalTensorSpec {
                dtype_mask: dtype_mask(Dtype::F32 as u8),
                dims: vec![DimConstraint::Const(4)],
                row_major_contiguous: true,
            }],
            scratch_specs: vec![FormalScratchSpec { min_align }],
            required_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            tma_rules: Vec::new(),
            param_roles: vec![
                FormalParamRole::Arg(0),
                FormalParamRole::Scratch(0),
                FormalParamRole::Ret(0),
            ],
            starts: BufferStarts::default(),
        };
        let body = parse_ptx_body(&[
            "ld.param.u64 %rd0, [p_in];",
            "ld.param.u64 %rd1, [p_scratch];",
            "ld.param.u64 %rd2, [p_out];",
            "mov.u32 %r0, %tid.x;",
            "setp.ge.u32 %p0, %r0, 1;",
            "@%p0 bra L_DONE;",
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];",
            "st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};",
            "st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};",
            "L_DONE:",
            "ret;",
        ])
        .expect("parse tiny scratch kernel");
        let kernel = PtxKernel {
            name: symbol.into(),
            params: vec![
                PtxParam { name: "p_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_scratch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            ],
            directives: KernelDirectives {
                maxntid: Some((32, 1, 1)),
                minnctapersm: None,
                reqnctapercluster: None,
            },
            extern_shared_sym: None,
            reg_decls: vec![
                PtxRegDecl { ty: PtxType::U64, names: vec!["%rd0".into(), "%rd1".into(), "%rd2".into()] },
                PtxRegDecl { ty: PtxType::U32, names: vec!["%r0".into()] },
                PtxRegDecl { ty: PtxType::Pred, names: vec!["%p0".into()] },
                PtxRegDecl {
                    ty: PtxType::F32,
                    names: vec!["%f0".into(), "%f1".into(), "%f2".into(), "%f3".into()],
                },
            ],
            body: body.into(),
        };
        let module = PtxModule {
            ptx_version: (8, 8),
            target_sm: TargetSm::Sm103a,
            kernels: vec![kernel],
        };
        certify_kernel_module(module, abi, device_facts(TargetSm::Sm103a, 232_448, 148).unwrap())
            .expect("certify scratch kernel")
    }

    #[test]
    fn stage4_multi_launch_with_shared_scratch_roundtrip_and_checks() {
        let scratch = vec![ScratchBufferSpec { size_bytes: 256, align_bytes: 16 }];
        let plan_req = RegionPlanRequest {
            composite_name: "rime.test_multi_scratch".into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![tensor_f32_4(false)],
            results: vec![tensor_f32_4(false), tensor_f32_4(false)],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = finalize_stage4_plan_with_scratch(
            &plan_req,
            TargetSm::Sm103a,
            Vec::new(),
            scratch.clone(),
            b"TEST_PLAN".to_vec(),
            b"rime.xla.test.multi.v4",
            "rime.test_multi_scratch",
        )
        .expect("plan with scratch")
        else {
            panic!("expected accepted plan");
        };
        assert_eq!(plan.scratch_buffers, scratch);
        let plan_rt = RegionPlanResponse::decode(&plan.encode().unwrap()).unwrap();
        assert_eq!(plan_rt, plan);

        let compile_req = CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: b300_target(),
            operands: vec![tensor_f32_4(true)],
            results: vec![tensor_f32_4(true), tensor_f32_4(true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        let k0 = make_scratch_kernel("rime_test_multi_stage0", 16);
        let k1 = make_scratch_kernel("rime_test_multi_stage1", 16);
        let compiled = finalize_stage4_compile_launches(
            &compile_req,
            TargetSm::Sm103a,
            scratch.clone(),
            vec![
                Stage4LaunchInput {
                    emitted: k0.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![0],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: vec![ScratchZeroRegion {
                        scratch_index: 0,
                        offset_bytes: 128,
                        size_bytes: 64,
                    }],
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 64)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: true,
                },
            ],
            "rime.test_multi_scratch",
        )
        .expect("two-launch scratch compile succeeds");
        assert_eq!(compiled.response.scratch_buffers, scratch);
        assert_eq!(compiled.response.launches.len(), 2);
        assert_eq!(
            compiled.response.launches[0].arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Result(0),
            ]
        );
        assert_eq!(
            compiled.response.launches[1].arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Scratch { index: 0, byte_offset: 64 },
                KernelArgBinding::Result(1),
            ]
        );
        let resp_rt =
            CompileKernelResponse::decode(&compiled.response.encode().unwrap()).unwrap();
        assert_eq!(resp_rt, compiled.response);

        // Reject misaligned scratch byte_offset (4 fails 16B requirement).
        assert!(finalize_stage4_compile_launches(
            &compile_req,
            TargetSm::Sm103a,
            scratch.clone(),
            vec![
                Stage4LaunchInput {
                    emitted: k0.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![0],
                    scratch_bindings: vec![(0, 4)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 64)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
            ],
            "rime.test_multi_scratch",
        )
        .is_err());

        // Reject leaving composite result 1 unwritten.
        assert!(finalize_stage4_compile_launches(
            &compile_req,
            TargetSm::Sm103a,
            scratch,
            vec![Stage4LaunchInput {
                emitted: k0,
                operand_indices: vec![0],
                result_indices: vec![0],
                scratch_bindings: vec![(0, 0)],
                free_scalars: Vec::new(),
                zeroed_scratch_regions: Vec::new(),
                use_pdl: false,
            }],
            "rime.test_multi_scratch",
        )
        .is_err());
    }
}
