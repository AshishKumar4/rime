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
use rime_ptx::codegen::abi::{DimConstraint, FormalKernelAbi, dtype_bit, logical_pack_factor};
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
use crate::plan::{OutputDims, PlanOutcome, PlanResult, driver_ptx_supports_target};
use crate::schema::{AttrDefault, COMPOSITE_VERSION, CompositeSchema, schema_for};
use crate::wire::{
    AttrValue, CompileKernelRequest, CompileKernelResponse, Dtype, KernelArgBinding,
    KernelLaunchSpec, OutputAlias, RegionPlanRequest, RegionPlanResponse, ScratchBufferSpec,
    ScratchZeroRegion, TensorDesc, TmaDescriptorBinding,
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
        let bytes = if expected_magic != MAGIC_SCRATCH_ENVELOPE {
            match decode_scratch_envelope(bytes)? {
                Some(env) => env.inner_config,
                None => bytes,
            }
        } else {
            bytes
        };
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

    pub(crate) fn read_u64(&mut self) -> Result<u64, XlaError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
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
    schema: Option<&'static CompositeSchema>,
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
        Ok(Self {
            composite,
            schema: schema_for(composite),
            entries,
        })
    }

    fn debug_assert_declared(&self, key: &str, static_default: Option<AttrDefault>) {
        if let Some(schema) = self.schema {
            let spec = schema.attr(key);
            debug_assert!(
                spec.is_some(),
                "composite {} consumed undeclared attribute {:?}",
                self.composite,
                key
            );
            if let (Some(spec), Some(given)) = (spec, static_default)
                && let Some(declared) = spec.default
            {
                let matches = match (declared, given) {
                    (AttrDefault::Bool(a), AttrDefault::Bool(b)) => a == b,
                    (AttrDefault::I64(a), AttrDefault::I64(b)) => a == b,
                    (AttrDefault::F64(a), AttrDefault::F64(b)) => (a as f32).to_bits() == (b as f32).to_bits(),
                    (AttrDefault::Str(a), AttrDefault::Str(b)) => a == b,
                    _ => false,
                };
                debug_assert!(
                    matches,
                    "composite {} attr {:?} default {:?} disagrees with schema default {:?}",
                    self.composite,
                    key,
                    given,
                    declared
                );
            }
        }
    }

    pub(crate) fn take_opt_bool(&mut self, key: &str) -> Result<Option<bool>, XlaError> {
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, Some(AttrDefault::Bool(default)));
        match self.entries.remove(key) {
            None => Ok(default),
            Some(AttrValue::Bool(v)) => Ok(*v),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be boolean"),
            }),
        }
    }

    pub(crate) fn take_u32(&mut self, key: &str, default: u32) -> Result<u32, XlaError> {
        self.debug_assert_declared(key, Some(AttrDefault::I64(i64::from(default))));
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
        self.debug_assert_declared(key, Some(AttrDefault::F64(f64::from(default))));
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
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, None);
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
        self.debug_assert_declared(key, None);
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
    is_result: bool,
    buffer_index: u32,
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

/// Validated byte span accessed by one local scratch binding in an evaluated launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScratchAccessSpan {
    pub(crate) scratch_index: u32,
    pub(crate) offset_bytes: u64,
    pub(crate) size_bytes: u64,
    pub(crate) needs_initialized: bool,
    pub(crate) writes_output: bool,
}

/// One certified launch as XLA's custom kernel thunk takes it.
pub(crate) struct XlaLaunch {
    pub(crate) grid_dims: [u32; 3],
    pub(crate) arg_bindings: Vec<KernelArgBinding>,
    pub(crate) tma_descriptors: Vec<TmaDescriptorBinding>,
    /// XLA's tensors as the ABI sees them.
    pub(crate) args: Vec<BufferContract>,
    pub(crate) rets: Vec<BufferContract>,
    /// Validated per-scratch byte extents and read/write contracts for ordered handoff tracking.
    pub(crate) scratch_spans: Vec<ScratchAccessSpan>,
}

/// Canonical backing-storage identity for conflict detection within a single launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StorageKey {
    Operand(u32),
    Result(u32),
    Scratch(u32, u64),
}

impl StorageKey {
    fn of_result(comp_res: u32, comp_op_of_res: &BTreeMap<u32, u32>) -> Self {
        match comp_op_of_res.get(&comp_res) {
            Some(&op) => Self::Operand(op),
            None => Self::Result(comp_res),
        }
    }
}

/// Validates composite-level output-to-operand aliases before projecting them to any launch.
fn validate_composite_aliases(
    num_operands: usize,
    num_results: usize,
    composite_aliases: &[OutputAlias],
    family_label: &str,
) -> Result<BTreeMap<u32, u32>, XlaError> {
    let mut comp_op_of_res: BTreeMap<u32, u32> = BTreeMap::new();
    let mut seen_ops: BTreeSet<u32> = BTreeSet::new();
    for alias in composite_aliases {
        if alias.result_index as usize >= num_results {
            return Err(XlaError::Verification(format!(
                "{family_label} output alias result_index {} out of range ({num_results} results)",
                alias.result_index
            )));
        }
        if alias.operand_index as usize >= num_operands {
            return Err(XlaError::Verification(format!(
                "{family_label} output alias operand_index {} out of range ({num_operands} operands)",
                alias.operand_index
            )));
        }
        if comp_op_of_res
            .insert(alias.result_index, alias.operand_index)
            .is_some()
        {
            return Err(XlaError::Verification(format!(
                "{family_label} duplicate output alias for result {}",
                alias.result_index
            )));
        }
        if !seen_ops.insert(alias.operand_index) {
            return Err(XlaError::Verification(format!(
                "{family_label} multiple results alias the same operand {}",
                alias.operand_index
            )));
        }
    }
    Ok(comp_op_of_res)
}

/// Sorted, coalesced half-open `[start, end)` initialized byte intervals per composite scratch buffer.
struct ScratchIntervals(Vec<Vec<(u64, u64)>>);

impl ScratchIntervals {
    fn new(num_scratch: usize) -> Self {
        Self(vec![Vec::new(); num_scratch])
    }

    fn mark(&mut self, comp_s: usize, start: u64, size: u64) -> Result<(), XlaError> {
        let end = start
            .checked_add(size)
            .ok_or_else(|| XlaError::Verification("scratch interval overflow".into()))?;
        let ranges = self
            .0
            .get_mut(comp_s)
            .ok_or_else(|| XlaError::Verification(format!("scratch index {comp_s} out of range")))?;
        ranges.push((start, end));
        ranges.sort_unstable_by_key(|&(lo, _)| lo);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges.drain(..) {
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
                continue;
            }
            merged.push((lo, hi));
        }
        *ranges = merged;
        Ok(())
    }

    fn is_covered(&self, comp_s: usize, start: u64, size: u64) -> bool {
        let Some(end) = start.checked_add(size) else {
            return false;
        };
        let Some(ranges) = self.0.get(comp_s) else {
            return false;
        };
        ranges.iter().any(|&(lo, hi)| lo <= start && end <= hi)
    }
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
    let comp_op_of_res = validate_composite_aliases(
        composite_operands.len(),
        composite_results.len(),
        composite_aliases,
        family_label,
    )?;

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
    let mut seen_result_storage = BTreeSet::new();
    for &res_idx in result_indices {
        let Some(t) = composite_results.get(res_idx as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} result index {res_idx} out of range ({} results)",
                composite_results.len()
            )));
        };
        let storage = StorageKey::of_result(res_idx, &comp_op_of_res);
        if !seen_result_storage.insert(storage) {
            return Err(XlaError::Verification(format!(
                "{family_label} maps two distinct local results onto the same storage ({storage:?})"
            )));
        }
        ret_contracts.push(tensor_to_buffer_contract(
            t,
            require_finalized_layout,
            family_label,
        )?);
    }

    // Project every composite alias to ALL matching `(local_a, local_r)` pairs (including repeated operands).
    let mut local_aliases = Vec::new();
    for (local_r, &comp_res) in result_indices.iter().enumerate() {
        if let Some(&comp_op) = comp_op_of_res.get(&comp_res) {
            let ret = u8::try_from(local_r).map_err(|_| {
                XlaError::Verification(format!(
                    "{family_label} local result index {local_r} exceeds u8::MAX"
                ))
            })?;
            for (local_a, &op_idx) in operand_indices.iter().enumerate() {
                if op_idx == comp_op {
                    let arg = u8::try_from(local_a).map_err(|_| {
                        XlaError::Verification(format!(
                            "{family_label} local operand index {local_a} exceeds u8::MAX"
                        ))
                    })?;
                    local_aliases.push((arg, ret));
                }
            }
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

    let grid = launch.grid();
    let mut scratch_spans: Vec<ScratchAccessSpan> = Vec::with_capacity(abi.scratch_specs.len());
    for (local_s, (&(comp_s, byte_off), spec)) in
        scratch_bindings.iter().zip(abi.scratch_specs.iter()).enumerate()
    {
        let Some(buf) = scratch_buffers.get(comp_s as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] targets out-of-range composite scratch {comp_s}"
            )));
        };
        let span = spec
            .eval_size_bytes(&arg_contracts, &ret_contracts, grid)
            .map_err(XlaError::Verification)?;
        let need_align = spec
            .min_align
            .max(u32::from(abi.starts.scratches.get(local_s).copied().unwrap_or(1)));
        if buf.align_bytes < need_align {
            return Err(XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] alignment {} B < required {} B",
                buf.align_bytes, need_align
            )));
        }
        let end = byte_off.checked_add(span).ok_or_else(|| {
            XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] offset {byte_off} + span {span} overflows"
            ))
        })?;
        if end > buf.size_bytes || !byte_off.is_multiple_of(u64::from(need_align)) {
            return Err(XlaError::Verification(format!(
                "{family_label} scratch[{local_s}] range [{byte_off}, +{span}) invalid for size {} B / align {} B",
                buf.size_bytes, need_align
            )));
        }
        for prev in &scratch_spans {
            if prev.scratch_index == comp_s
                && (prev.writes_output || spec.writes_output)
                && byte_off < prev.offset_bytes + prev.size_bytes
                && prev.offset_bytes < end
            {
                return Err(XlaError::Verification(format!(
                    "{family_label} launch binds overlapping writable scratch[{comp_s}] views [{}, +{}) and [{byte_off}, +{span})",
                    prev.offset_bytes, prev.size_bytes
                )));
            }
        }
        scratch_spans.push(ScratchAccessSpan {
            scratch_index: comp_s,
            offset_bytes: byte_off,
            size_bytes: span,
            needs_initialized: spec.needs_initialized,
            writes_output: spec.writes_output,
        });
    }

    // Track backing storage conflicts (`StorageKey`) separately from the wire TMA target
    // `(is_result, buffer_index)` so an aliased `TmaOutput` whose aliased operand is absent in
    // this launch still binds cleanly to `KernelArgBinding::Result(comp)` with no orphan map.
    let mut slots: BTreeMap<StorageKey, Option<TmaTiledSpec>> = BTreeMap::new();
    let mut arg_bindings = Vec::with_capacity(launch.bindings().len());
    let mut tma_descriptors = Vec::new();
    for binding in launch.bindings() {
        let (storage, tma_spec, wire_tma, wire_arg) = match *binding {
            KernelParamBinding::DeviceArg(arg) => {
                let comp = operand_indices[usize::from(arg)];
                (
                    StorageKey::Operand(comp),
                    None,
                    None,
                    KernelArgBinding::Operand(comp),
                )
            }
            KernelParamBinding::DeviceRet(ret) => {
                let comp = result_indices[usize::from(ret)];
                (
                    StorageKey::of_result(comp, &comp_op_of_res),
                    None,
                    None,
                    KernelArgBinding::Result(comp),
                )
            }
            KernelParamBinding::Scratch(s) => {
                let (comp_s, byte_offset) = scratch_bindings[usize::from(s)];
                (
                    StorageKey::Scratch(comp_s, byte_offset),
                    None,
                    None,
                    KernelArgBinding::Scratch {
                        index: comp_s,
                        byte_offset,
                    },
                )
            }
            KernelParamBinding::TmaInput { arg_index, spec } => {
                let comp = operand_indices[usize::from(arg_index)];
                let map = tma_spec_to_wire(false, comp, &spec)?;
                (
                    StorageKey::Operand(comp),
                    Some(spec),
                    Some(map),
                    KernelArgBinding::Operand(comp),
                )
            }
            KernelParamBinding::TmaOutput { ret_index, spec } => {
                let comp = result_indices[usize::from(ret_index)];
                let map = tma_spec_to_wire(true, comp, &spec)?;
                (
                    StorageKey::of_result(comp, &comp_op_of_res),
                    Some(spec),
                    Some(map),
                    KernelArgBinding::Result(comp),
                )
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
        match slots.insert(storage, tma_spec) {
            None => tma_descriptors.extend(wire_tma),
            Some(bound) if bound == tma_spec => {}
            Some(_) => {
                return Err(XlaError::Verification(format!(
                    "{family_label} binds one buffer two ways ({wire_arg:?}): XLA passes each buffer once"
                )));
            }
        }
        arg_bindings.push(wire_arg);
    }

    Ok(XlaLaunch {
        grid_dims: grid,
        arg_bindings,
        tma_descriptors,
        args: arg_contracts,
        rets: ret_contracts,
        scratch_spans,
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
    if req.composite_version != COMPOSITE_VERSION {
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

/// Canonical magic binding planned scratch declarations into a multi-launch plan's `backend_config`.
const MAGIC_SCRATCH_ENVELOPE: &[u8; 4] = b"RXSE";

/// Wraps `inner_backend_config` together with its planned `scratch_buffers` so compile time
/// verifies exact agreement with what XLA allocated at plan time.
pub(crate) fn encode_scratch_envelope(
    scratch_buffers: &[ScratchBufferSpec],
    inner_backend_config: &[u8],
) -> Result<Vec<u8>, XlaError> {
    if scratch_buffers.is_empty() || scratch_buffers.len() > crate::wire::MAX_SCRATCH_BUFFERS {
        return Err(XlaError::Wire(format!(
            "scratch_envelope buffer count {} out of range",
            scratch_buffers.len()
        )));
    }
    if inner_backend_config.starts_with(MAGIC_SCRATCH_ENVELOPE) {
        return Err(XlaError::Wire(
            "scratch_envelope cannot wrap a nested scratch_envelope".into(),
        ));
    }
    for s in scratch_buffers {
        s.validate()?;
    }
    let inner_len = u32::try_from(inner_backend_config.len())
        .map_err(|_| XlaError::Wire("scratch_envelope inner config exceeds u32".into()))?;
    let mut out = Vec::with_capacity(16 + scratch_buffers.len() * 12 + inner_backend_config.len());
    out.extend_from_slice(MAGIC_SCRATCH_ENVELOPE);
    out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&(scratch_buffers.len() as u32).to_le_bytes());
    for s in scratch_buffers {
        out.extend_from_slice(&s.size_bytes.to_le_bytes());
        out.extend_from_slice(&s.align_bytes.to_le_bytes());
    }
    out.extend_from_slice(&inner_len.to_le_bytes());
    out.extend_from_slice(inner_backend_config);
    Ok(out)
}

/// Decoded scratch envelope carrying planned scratch allocations and the inner family config.
pub(crate) struct ScratchEnvelope<'a> {
    pub(crate) scratch_buffers: Vec<ScratchBufferSpec>,
    pub(crate) inner_config: &'a [u8],
}

/// Decodes a scratch envelope created by [`encode_scratch_envelope`], returning `Ok(None)` when
/// `backend_config` is a plain zero-scratch family config.
pub(crate) fn decode_scratch_envelope(
    backend_config: &[u8],
) -> Result<Option<ScratchEnvelope<'_>>, XlaError> {
    if backend_config.len() < 4 || &backend_config[..4] != MAGIC_SCRATCH_ENVELOPE {
        return Ok(None);
    }
    let mut cur = PlanCursor::new(backend_config, MAGIC_SCRATCH_ENVELOPE, "scratch_envelope")?;
    let count = cur.read_u32()? as usize;
    if count == 0 || count > crate::wire::MAX_SCRATCH_BUFFERS {
        return Err(XlaError::Wire(format!(
            "scratch_envelope buffer count {count} out of range"
        )));
    }
    let mut scratch = Vec::with_capacity(count);
    for _ in 0..count {
        let size_bytes = cur.read_u64()?;
        let align_bytes = cur.read_u32()?;
        let spec = ScratchBufferSpec { size_bytes, align_bytes };
        spec.validate()?;
        scratch.push(spec);
    }
    let inner_len = cur.read_u32()? as usize;
    if cur.remaining() != inner_len {
        return Err(XlaError::Wire(format!(
            "scratch_envelope inner length {inner_len} != remaining {}",
            cur.remaining()
        )));
    }
    let start = backend_config.len() - inner_len;
    let inner_config = &backend_config[start..];
    if inner_config.starts_with(MAGIC_SCRATCH_ENVELOPE) {
        return Err(XlaError::Wire(
            "scratch_envelope contains a nested scratch_envelope".into(),
        ));
    }
    Ok(Some(ScratchEnvelope {
        scratch_buffers: scratch,
        inner_config,
    }))
}

/// One planned launch stage shared by both plan-time admission and compile-time certification.
pub(crate) struct Stage4LaunchPlan<'a> {
    pub(crate) formal_abi: &'a FormalKernelAbi,
    pub(crate) ptx_version: (u32, u32),
    pub(crate) operand_indices: &'a [u32],
    pub(crate) result_indices: &'a [u32],
    pub(crate) scratch_bindings: &'a [(u32, u64)],
    pub(crate) free_scalars: &'a [KernelParamBinding],
    pub(crate) zeroed_scratch_regions: &'a [ScratchZeroRegion],
}

/// Single shared validator for ordered launch sequences with scratch buffers (used by BOTH
/// [`finalize_stage4_plan_launches`] and [`finalize_stage4_compile_launches`]).
#[allow(clippy::too_many_arguments)]
fn validate_stage4_launch_sequence(
    target_sm: TargetSm,
    smem_limit: u32,
    check_driver_ptx: Option<(u16, u16)>,
    composite_operands: &[TensorDesc],
    composite_results: &[TensorDesc],
    composite_aliases: &[OutputAlias],
    scratch_buffers: &[ScratchBufferSpec],
    launches: &[Stage4LaunchPlan<'_>],
    require_finalized_layout: bool,
    composite_name: &str,
) -> Result<Vec<XlaLaunch>, XlaError> {
    if launches.is_empty() {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} planned zero launches"
        )));
    }
    for s in scratch_buffers {
        s.validate()?;
    }
    validate_composite_aliases(
        composite_operands.len(),
        composite_results.len(),
        composite_aliases,
        composite_name,
    )?;

    let mut initialized = ScratchIntervals::new(scratch_buffers.len());
    let mut covered_results = vec![false; composite_results.len()];
    let mut evaluated_all = Vec::with_capacity(launches.len());

    for (li, stage) in launches.iter().enumerate() {
        if smem_limit > 0 && stage.formal_abi.smem_bytes > smem_limit {
            return Err(XlaError::Verification(format!(
                "Stage 4 {composite_name} launch {li} SMEM {} B exceeds target smem_per_block_optin {} B",
                stage.formal_abi.smem_bytes, smem_limit
            )));
        }
        if let Some((drv_maj, drv_min)) = check_driver_ptx {
            let (ptx_maj, ptx_min) = stage.ptx_version;
            if !driver_ptx_supports_version(drv_maj, drv_min, ptx_maj, ptx_min) {
                return Err(XlaError::Verification(format!(
                    "driver PTX ISA {drv_maj}.{drv_min} is older than module .version {ptx_maj}.{ptx_min} for {target_sm}"
                )));
            }
        }
        for zr in stage.zeroed_scratch_regions {
            zr.validate(scratch_buffers)?;
            initialized.mark(zr.scratch_index as usize, zr.offset_bytes, zr.size_bytes)?;
        }

        let evaluated = certify_xla_launch_mapped(
            stage.formal_abi,
            target_sm,
            composite_operands,
            composite_results,
            composite_aliases,
            stage.operand_indices,
            stage.result_indices,
            stage.scratch_bindings,
            scratch_buffers,
            stage.free_scalars,
            require_finalized_layout,
            composite_name,
        )?;
        for span in &evaluated.scratch_spans {
            if span.needs_initialized
                && !initialized.is_covered(
                    span.scratch_index as usize,
                    span.offset_bytes,
                    span.size_bytes,
                )
            {
                return Err(XlaError::Verification(format!(
                    "Stage 4 {composite_name} launch {li} reads/updates uninitialized scratch[{}] range [{}, +{})",
                    span.scratch_index, span.offset_bytes, span.size_bytes
                )));
            }
        }
        for span in &evaluated.scratch_spans {
            if span.writes_output {
                initialized.mark(
                    span.scratch_index as usize,
                    span.offset_bytes,
                    span.size_bytes,
                )?;
            }
        }
        for &res_idx in stage.result_indices {
            if let Some(slot) = covered_results.get_mut(res_idx as usize) {
                *slot = true;
            }
        }
        evaluated_all.push(evaluated);
    }

    if let Some(missing) = covered_results.iter().position(|&ok| !ok) {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} launches leave composite result {missing} unwritten"
        )));
    }
    Ok(evaluated_all)
}

/// Resolves one result dimension's provenance directly from `FormalKernelAbi::ret_specs`,
/// mapping local kernel operand indices back to composite operand indices.
fn resolve_ret_dim_provenance(
    abi: &FormalKernelAbi,
    operand_indices: &[u32],
    composite_operands: &[TensorDesc],
    ret_idx: usize,
    dim_idx: usize,
    visiting: &mut Vec<(usize, usize)>,
) -> Option<Vec<(usize, usize)>> {
    if visiting.contains(&(ret_idx, dim_idx)) {
        return None;
    }
    let spec = abi.ret_specs.get(ret_idx)?;
    let rank = usize::from(spec.rank?);
    if dim_idx >= rank || dim_idx >= spec.dims.len() {
        return None;
    }
    match spec.dims[dim_idx] {
        DimConstraint::EqArgDim { arg, dim }
        | DimConstraint::DivArgDim { arg, dim, .. }
        | DimConstraint::MulDivArgDim { arg, dim, .. }
        | DimConstraint::AddArgDim { arg, dim, .. }
        | DimConstraint::LogicalDivArgDim { arg, dim, .. }
        | DimConstraint::SubMulArgDim { arg, dim, .. }
        | DimConstraint::CeilDivArgDim { arg, dim, .. }
        | DimConstraint::CeilDivMulArgDim { arg, dim, .. }
        | DimConstraint::MultipleOfArgDim { arg, dim }
        | DimConstraint::LogicalCeilDivArgDim { arg, dim, .. } => {
            let comp_op = *operand_indices.get(usize::from(arg))? as usize;
            let op_desc = composite_operands.get(comp_op)?;
            let axis = usize::from(dim);
            if axis >= op_desc.dims.len() {
                return None;
            }
            Some(vec![(comp_op, axis)])
        }
        DimConstraint::Fixed(_) | DimConstraint::LogicalFixed(_) => Some(Vec::new()),
        DimConstraint::EqRetDim { ret, dim } => {
            visiting.push((ret_idx, dim_idx));
            let resolved = resolve_ret_dim_provenance(
                abi,
                operand_indices,
                composite_operands,
                usize::from(ret),
                usize::from(dim),
                visiting,
            );
            visiting.pop();
            resolved
        }
        DimConstraint::AnyPos
        | DimConstraint::MultipleOf(_)
        | DimConstraint::LogicalMultipleOf(_)
        | DimConstraint::AtLeast(_) => None,
    }
}

/// Derives Dew's `OUTPUT_DIMS` provenance directly from each planned launch's
/// `FormalKernelAbi::ret_specs`. Aliased results keep their own `ret_spec`; outputs without a
/// kernel `ret_spec` or with `rank == None` read as `None` (unknown).
pub(crate) fn derive_output_dims_from_launches(
    launch_plans: &[Stage4LaunchPlan<'_>],
    num_results: usize,
    composite_operands: &[TensorDesc],
) -> OutputDims {
    let mut out: OutputDims = vec![None; num_results];
    let mut visiting = Vec::new();
    for stage in launch_plans {
        for (local_ret, &comp_res) in stage.result_indices.iter().enumerate() {
            let comp_res = comp_res as usize;
            if comp_res >= num_results {
                continue;
            }
            let Some(spec) = stage.formal_abi.ret_specs.get(local_ret) else {
                continue;
            };
            let Some(rank) = spec.rank else {
                out[comp_res] = None;
                continue;
            };
            let rank = usize::from(rank).min(spec.dims.len());
            let mut dims = Vec::with_capacity(rank);
            for d in 0..rank {
                visiting.clear();
                dims.push(resolve_ret_dim_provenance(
                    stage.formal_abi,
                    stage.operand_indices,
                    composite_operands,
                    local_ret,
                    d,
                    &mut visiting,
                ));
            }
            out[comp_res] = Some(dims);
        }
    }
    out
}

fn check_arg_dim_constraint(
    constraint: DimConstraint,
    val: u64,
    arg_contracts: &[BufferContract],
    buf_dtype: BufferDType,
    subbyte_fp4: bool,
) -> Result<(), String> {
    if val == 0 {
        return Err("operand dimension must be positive".into());
    }
    let logical = val
        .checked_mul(logical_pack_factor(buf_dtype, subbyte_fp4))
        .ok_or_else(|| "logical operand dimension overflow".to_string())?;
    let src_dim = |arg: u8, dim: u8| -> Result<(u64, BufferDType), String> {
        let b = arg_contracts
            .get(usize::from(arg))
            .ok_or_else(|| format!("DimConstraint arg {arg} out of range"))?;
        if dim >= b.rank {
            return Err(format!("DimConstraint dim {dim} >= arg {arg} rank {}", b.rank));
        }
        Ok((b.dims[usize::from(dim)], b.dtype))
    };
    match constraint {
        DimConstraint::AnyPos | DimConstraint::EqRetDim { .. } => Ok(()),
        DimConstraint::Fixed(n) => {
            if val == u64::from(n) { Ok(()) } else { Err(format!("expected {n}, got {val}")) }
        }
        DimConstraint::MultipleOf(m) => {
            if m > 0 && val.is_multiple_of(u64::from(m)) {
                Ok(())
            } else {
                Err(format!("expected multiple of {m}, got {val}"))
            }
        }
        DimConstraint::LogicalFixed(n) => {
            if logical == u64::from(n) {
                Ok(())
            } else {
                Err(format!("expected logical {n}, got {logical}"))
            }
        }
        DimConstraint::LogicalMultipleOf(m) => {
            if m > 0 && logical.is_multiple_of(u64::from(m)) {
                Ok(())
            } else {
                Err(format!("expected logical multiple of {m}, got {logical}"))
            }
        }
        DimConstraint::AtLeast(n) => {
            if val >= u64::from(n) { Ok(()) } else { Err(format!("expected >= {n}, got {val}")) }
        }
        DimConstraint::EqArgDim { arg, dim } => {
            let (s, _) = src_dim(arg, dim)?;
            if val == s { Ok(()) } else { Err(format!("expected {s}, got {val}")) }
        }
        DimConstraint::DivArgDim { arg, dim, div } => {
            let (s, _) = src_dim(arg, dim)?;
            let d = u64::from(div);
            if d > 0 && s.is_multiple_of(d) && val == s / d {
                Ok(())
            } else {
                Err(format!("expected {s}/{div}, got {val}"))
            }
        }
        DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
            let (s, _) = src_dim(arg, dim)?;
            let d = u64::from(div);
            let num = s.checked_mul(u64::from(mul)).ok_or_else(|| "MulDivArgDim overflow".to_string())?;
            if d > 0 && num.is_multiple_of(d) && val == num / d {
                Ok(())
            } else {
                Err(format!("expected {s}*{mul}/{div}, got {val}"))
            }
        }
        DimConstraint::AddArgDim { arg, dim, add } => {
            let (s, _) = src_dim(arg, dim)?;
            if s.checked_add(u64::from(add)) == Some(val) {
                Ok(())
            } else {
                Err(format!("expected {s}+{add}, got {val}"))
            }
        }
        DimConstraint::LogicalDivArgDim { arg, dim, div } => {
            let (s, sdt) = src_dim(arg, dim)?;
            let sl = s
                .checked_mul(logical_pack_factor(sdt, subbyte_fp4))
                .ok_or_else(|| "LogicalDivArgDim overflow".to_string())?;
            let d = u64::from(div);
            if d > 0 && sl.is_multiple_of(d) && val == sl / d {
                Ok(())
            } else {
                Err(format!("expected logical {sl}/{div}, got {val}"))
            }
        }
        DimConstraint::SubMulArgDim { arg, dim, sub, mul } => {
            let (s, _) = src_dim(arg, dim)?;
            let expected = s
                .checked_sub(u64::from(sub))
                .filter(|&r| r > 0)
                .and_then(|r| r.checked_mul(u64::from(mul)));
            if expected == Some(val) {
                Ok(())
            } else {
                Err(format!("expected ({s}-{sub})*{mul}, got {val}"))
            }
        }
        DimConstraint::CeilDivArgDim { arg, dim, div } => {
            let (s, _) = src_dim(arg, dim)?;
            let d = u64::from(div);
            if d > 0 && val == s.div_ceil(d) {
                Ok(())
            } else {
                Err(format!("expected ceil({s}/{div}), got {val}"))
            }
        }
        DimConstraint::CeilDivMulArgDim { arg, dim, div, mul } => {
            let (s, _) = src_dim(arg, dim)?;
            let expected = (div > 0).then(|| s.div_ceil(u64::from(div))).and_then(|c| c.checked_mul(u64::from(mul)));
            if expected == Some(val) {
                Ok(())
            } else {
                Err(format!("expected ceil({s}/{div})*{mul}, got {val}"))
            }
        }
        DimConstraint::MultipleOfArgDim { arg, dim } => {
            let (s, _) = src_dim(arg, dim)?;
            if s > 0 && val.is_multiple_of(s) {
                Ok(())
            } else {
                Err(format!("expected multiple of {s}, got {val}"))
            }
        }
        DimConstraint::LogicalCeilDivArgDim { arg, dim, div } => {
            let (s, sdt) = src_dim(arg, dim)?;
            let sl = s
                .checked_mul(logical_pack_factor(sdt, subbyte_fp4))
                .ok_or_else(|| "LogicalCeilDivArgDim overflow".to_string())?;
            let d = u64::from(div);
            if d > 0 && val == sl.div_ceil(d) {
                Ok(())
            } else {
                Err(format!("expected ceil(logical {sl}/{div}), got {val}"))
            }
        }
    }
}

/// Validates target SMEM/PTX ceilings and operand contracts when `results` are omitted at trace
/// time (for `plan_composite_output_dims`), without fabricating synthetic results.
fn validate_stage4_operands_only(
    smem_limit: u32,
    check_driver_ptx: Option<(u16, u16)>,
    composite_operands: &[TensorDesc],
    launches: &[Stage4LaunchPlan<'_>],
    composite_name: &str,
) -> Result<(), XlaError> {
    if launches.is_empty() {
        return Err(XlaError::Verification(format!(
            "Stage 4 {composite_name} planned zero launches"
        )));
    }
    for (li, stage) in launches.iter().enumerate() {
        let abi = stage.formal_abi;
        if smem_limit > 0 && abi.smem_bytes > smem_limit {
            return Err(XlaError::Verification(format!(
                "Stage 4 {composite_name} launch {li} SMEM {} B exceeds target smem_per_block_optin {} B",
                abi.smem_bytes, smem_limit
            )));
        }
        if let Some((dmaj, dmin)) = check_driver_ptx
            && (dmaj != 0 || dmin != 0)
        {
            let (emaj, emin) = stage.ptx_version;
            if emaj > u32::from(dmaj) || (emaj == u32::from(dmaj) && emin > u32::from(dmin)) {
                return Err(XlaError::Verification(format!(
                    "Stage 4 {composite_name} launch {li} requires PTX ISA {emaj}.{emin}, exceeding driver {dmaj}.{dmin}"
                )));
            }
        }
        abi.validate_wire_counts().map_err(XlaError::Verification)?;
        if stage.operand_indices.len() != abi.arg_specs.len() {
            return Err(XlaError::Verification(format!(
                "Stage 4 {composite_name} launch {li} operand count {} != abi arg_specs {}",
                stage.operand_indices.len(),
                abi.arg_specs.len()
            )));
        }
        let mut arg_contracts = Vec::with_capacity(stage.operand_indices.len());
        for &op_idx in stage.operand_indices {
            let Some(t) = composite_operands.get(op_idx as usize) else {
                return Err(XlaError::Verification(format!(
                    "Stage 4 {composite_name} operand index {op_idx} out of range ({} operands)",
                    composite_operands.len()
                )));
            };
            arg_contracts.push(tensor_to_buffer_contract(t, false, composite_name)?);
        }
        for (ai, (buf, spec)) in arg_contracts.iter().zip(&abi.arg_specs).enumerate() {
            if (dtype_bit(buf.dtype) & spec.dtype_mask) == 0 {
                return Err(XlaError::Verification(format!(
                    "Stage 4 {composite_name} arg {ai} dtype {:?} rejected by ABI mask",
                    buf.dtype
                )));
            }
            if let Some(expected_rank) = spec.rank
                && buf.rank != expected_rank
            {
                return Err(XlaError::Verification(format!(
                    "Stage 4 {composite_name} arg {ai} rank {} != expected {expected_rank}",
                    buf.rank
                )));
            }
            if let Some(same_arg) = spec.same_dtype_as_arg {
                let ref_dt = arg_contracts
                    .get(usize::from(same_arg))
                    .ok_or_else(|| XlaError::Verification("same_dtype_as_arg out of range".into()))?
                    .dtype;
                if buf.dtype != ref_dt {
                    return Err(XlaError::Verification(format!(
                        "Stage 4 {composite_name} arg {ai} dtype {:?} != arg {same_arg} dtype {:?}",
                        buf.dtype, ref_dt
                    )));
                }
            }
            for d in 0..usize::from(buf.rank) {
                check_arg_dim_constraint(
                    spec.dims[d],
                    buf.dims[d],
                    &arg_contracts,
                    buf.dtype,
                    abi.subbyte_fp4,
                )
                .map_err(|detail| {
                    XlaError::Verification(format!(
                        "Stage 4 {composite_name} arg {ai} dim {d}: {detail}"
                    ))
                })?;
            }
        }
    }
    Ok(())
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
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let operand_indices: Vec<u32> = (0..req.operands.len() as u32).collect();
    let result_indices: Vec<u32> = if results_optional && req.results.is_empty() {
        (0..formal_abi.ret_specs.len() as u32).collect()
    } else {
        (0..req.results.len() as u32).collect()
    };
    let free_scalars: Vec<KernelParamBinding> = scalar_f32_bits
        .iter()
        .map(|&bits| KernelParamBinding::ScalarF32Bits(bits))
        .collect();
    let stage = Stage4LaunchPlan {
        formal_abi,
        ptx_version,
        operand_indices: &operand_indices,
        result_indices: &result_indices,
        scratch_bindings: &[],
        free_scalars: &free_scalars,
        zeroed_scratch_regions: &[],
    };
    finalize_stage4_plan_launches(
        req,
        target_sm,
        output_aliases,
        Vec::new(),
        &[stage],
        backend_config,
        digest_domain,
        composite_name,
        results_optional,
    )
}

/// General plan finalizer supporting declared scratch buffers and ordered multi-launch sequences,
/// sharing the exact same per-launch ABI, scratch-span, alignment, and handoff validator as compile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan_launches(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    output_aliases: Vec<OutputAlias>,
    scratch_buffers: Vec<ScratchBufferSpec>,
    launch_plans: &[Stage4LaunchPlan<'_>],
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    if results_optional && req.results.is_empty() {
        if let Err(err) = validate_stage4_operands_only(
            req.target.smem_per_block_optin,
            Some((req.target.driver_ptx_major, req.target.driver_ptx_minor)),
            &req.operands,
            launch_plans,
            composite_name,
        ) {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {composite_name} plan check declined: {err}"
            )));
        }
        let num_results = launch_plans
            .iter()
            .flat_map(|s| s.result_indices.iter().copied())
            .max()
            .map_or(0, |m| m as usize + 1);
        let output_dims =
            derive_output_dims_from_launches(launch_plans, num_results, &req.operands);
        return Ok(PlanResult {
            outcome: PlanOutcome::Accepted(RegionPlanResponse {
                plan_digest: [0u8; 32],
                custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
                operand_layouts: Vec::new(),
                result_layouts: Vec::new(),
                output_aliases: Vec::new(),
                scratch_buffers: Vec::new(),
                backend_config: Vec::new(),
            }),
            output_dims: Some(output_dims),
        });
    }

    if let Err(err) = validate_stage4_launch_sequence(
        target_sm,
        req.target.smem_per_block_optin,
        Some((req.target.driver_ptx_major, req.target.driver_ptx_minor)),
        &req.operands,
        &req.results,
        &output_aliases,
        &scratch_buffers,
        launch_plans,
        false,
        composite_name,
    ) {
        return Ok(PlanResult::declined(format!(
            "Stage 4 {composite_name} plan check declined: {err}"
        )));
    }

    let output_dims =
        derive_output_dims_from_launches(launch_plans, req.results.len(), &req.operands);

    let backend_config = if scratch_buffers.is_empty() {
        backend_config
    } else {
        encode_scratch_envelope(&scratch_buffers, &backend_config)?
    };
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

    Ok(PlanResult {
        outcome: PlanOutcome::Accepted(RegionPlanResponse {
            plan_digest: dw.finalize().0,
            custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
            operand_layouts,
            result_layouts,
            output_aliases,
            scratch_buffers,
            backend_config,
        }),
        output_dims: Some(output_dims),
    })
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
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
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
        results_optional,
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
/// `FormalKernelAbi` certification, scratch span/alignment/handoff initialization, plan-to-compile
/// scratch agreement, and result coverage across the ordered sequence of launches.
pub(crate) fn finalize_stage4_compile_launches(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    scratch_buffers: Vec<ScratchBufferSpec>,
    launch_inputs: Vec<Stage4LaunchInput>,
    composite_name: &str,
) -> Result<CompiledKernel, XlaError> {
    let planned_scratch = decode_scratch_envelope(&req.backend_config)?.map(|e| e.scratch_buffers);
    match (&planned_scratch, scratch_buffers.is_empty()) {
        (Some(planned), _) if planned != &scratch_buffers => {
            return Err(XlaError::Verification(format!(
                "Stage 4 {composite_name} compiled scratch_buffers {:?} != planned {:?}",
                scratch_buffers, planned
            )));
        }
        (None, false) => {
            return Err(XlaError::Verification(format!(
                "Stage 4 {composite_name} declared scratch_buffers at compile time without a planned scratch envelope"
            )));
        }
        _ => {}
    }

    let check_driver_ptx = if req.ptxas_path.is_none() {
        Some((req.target.driver_ptx_major, req.target.driver_ptx_minor))
    } else {
        None
    };
    let launch_plans: Vec<Stage4LaunchPlan<'_>> = launch_inputs
        .iter()
        .map(|input| Stage4LaunchPlan {
            formal_abi: &input.emitted.formal_abi,
            ptx_version: input.emitted.module.ptx_version,
            operand_indices: &input.operand_indices,
            result_indices: &input.result_indices,
            scratch_bindings: &input.scratch_bindings,
            free_scalars: &input.free_scalars,
            zeroed_scratch_regions: &input.zeroed_scratch_regions,
        })
        .collect();
    let evaluated_all = validate_stage4_launch_sequence(
        target_sm,
        req.target.smem_per_block_optin,
        check_driver_ptx,
        &req.operands,
        &req.results,
        &req.output_aliases,
        &scratch_buffers,
        &launch_plans,
        true,
        composite_name,
    )?;

    let mut launches = Vec::with_capacity(launch_inputs.len());
    let mut emitted_list = Vec::with_capacity(launch_inputs.len());
    for (li, (input, evaluated)) in launch_inputs.into_iter().zip(evaluated_all).enumerate() {
        let emitted = input.emitted;
        if !emitted.formal_abi.scratch_specs.is_empty() {
            let kernel = emitted.module.kernels.first().ok_or_else(|| {
                XlaError::Verification(format!(
                    "Stage 4 {composite_name} launch {li} has empty PTX module"
                ))
            })?;
            rime_ptx::codegen::protocol::verify_launch_scratch_coverage(
                kernel,
                &emitted.formal_abi,
                target_sm,
                &evaluated.args,
                &evaluated.rets,
                &input.free_scalars,
            )
            .map_err(|why| {
                XlaError::Verification(format!(
                    "Stage 4 {composite_name} launch {li} concrete scratch coverage failed: {why}"
                ))
            })?;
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
        DimConstraint, FormalBufferSpec, FormalParamRole, FormalScratchSpec, GridDimRule,
        ScalarParamRule, dtype_bit,
    };
    use rime_ptx::codegen::tma::BufferDType;
    use rime_ptx::codegen::ir::{PtxParam, PtxParamKind, PtxRegDecl, PtxType};
    use rime_ptx::codegen::ratchet::Emitter;
    use rime_ptx::codegen::rows::primitives::{finalize_planned_row_kernel, plan_row_kernel};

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

    fn row_of_floats(with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype: Dtype::F32,
            dims: vec![128],
            minor_to_major: if with_layout { vec![0] } else { Vec::new() },
        }
    }

    /// A block of 32 threads writing 128 floats (512 B) from `p_in` to `p_scratch` and `p_out`.
    fn make_scratch_producer_kernel(symbol: &str, min_align: u32) -> GeneratedKernel {
        let any = DimConstraint::AnyPos;
        let floats = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(1),
            dims: [DimConstraint::Fixed(128), any, any, any, any],
            same_dtype_as_arg: None,
        };
        let abi = FormalKernelAbi {
            param_roles: vec![
                FormalParamRole::DeviceArg(0),
                FormalParamRole::Scratch(0),
                FormalParamRole::DeviceRet(0),
            ],
            scalar_rules: vec![ScalarParamRule::Any; 3],
            tma_expectations: Vec::new(),
            arg_specs: vec![floats],
            ret_specs: vec![floats],
            scratch_specs: vec![FormalScratchSpec::fixed(min_align, 512, false, true)],
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [32, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1); 3],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: Default::default(),
            ptx_blake3: [0; 32],
        };
        let param = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
        let facts = device_facts(TargetSm::Sm103a, 232_448, 148).unwrap();
        let planned = plan_row_kernel(
            TargetSm::Sm103a,
            ReductionIoDType::F32,
            32,
            1,
            false,
            facts,
            vec![param("p_in"), param("p_scratch"), param("p_out")],
            abi,
        )
        .expect("plan scratch producer kernel");
        let body = "
            ld.param.u64 %rd0, [p_in];
            ld.param.u64 %rd1, [p_scratch];
            ld.param.u64 %rd2, [p_out];
            mov.u32 %r0, %tid.x;
            mul.wide.u32 %rd3, %r0, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            ret;";
        let regs = [(PtxType::U64, "%rd", 4), (PtxType::U32, "%r", 1), (PtxType::F32, "%f", 4)];
        let regs = regs.map(|(ty, prefix, count)| PtxRegDecl::Bank { ty, prefix: prefix.into(), count });
        finalize_planned_row_kernel(
            Emitter::RowChain, facts, planned, symbol.into(), None, regs.into(), vec![body.into()],
        )
        .expect("certify scratch producer kernel")
    }

    /// A block of 32 threads reading 128 floats (512 B) from initialized `p_scratch` to `p_out`.
    fn make_scratch_consumer_kernel(symbol: &str, min_align: u32) -> GeneratedKernel {
        let any = DimConstraint::AnyPos;
        let floats = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(1),
            dims: [DimConstraint::Fixed(128), any, any, any, any],
            same_dtype_as_arg: None,
        };
        let abi = FormalKernelAbi {
            param_roles: vec![FormalParamRole::Scratch(0), FormalParamRole::DeviceRet(0)],
            scalar_rules: vec![ScalarParamRule::Any; 2],
            tma_expectations: Vec::new(),
            arg_specs: Vec::new(),
            ret_specs: vec![floats],
            scratch_specs: vec![FormalScratchSpec::fixed(min_align, 512, true, false)],
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [32, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1); 3],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: Default::default(),
            ptx_blake3: [0; 32],
        };
        let param = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
        let facts = device_facts(TargetSm::Sm103a, 232_448, 148).unwrap();
        let planned = plan_row_kernel(
            TargetSm::Sm103a,
            ReductionIoDType::F32,
            32,
            1,
            false,
            facts,
            vec![param("p_scratch"), param("p_out")],
            abi,
        )
        .expect("plan scratch consumer kernel");
        let body = "
            ld.param.u64 %rd0, [p_scratch];
            ld.param.u64 %rd1, [p_out];
            mov.u32 %r0, %tid.x;
            mul.wide.u32 %rd2, %r0, 16;
            add.u64 %rd0, %rd0, %rd2;
            add.u64 %rd1, %rd1, %rd2;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            ret;";
        let regs = [(PtxType::U64, "%rd", 3), (PtxType::U32, "%r", 1), (PtxType::F32, "%f", 4)];
        let regs = regs.map(|(ty, prefix, count)| PtxRegDecl::Bank { ty, prefix: prefix.into(), count });
        finalize_planned_row_kernel(
            Emitter::RowChain, facts, planned, symbol.into(), None, regs.into(), vec![body.into()],
        )
        .expect("certify scratch consumer kernel")
    }

    #[test]
    fn stage4_multi_launch_with_shared_scratch_roundtrip_and_checks() {
        let scratch = vec![ScratchBufferSpec { size_bytes: 1024, align_bytes: 16 }];
        let k0 = make_scratch_producer_kernel("rime_test_multi_producer", 16);
        let k1 = make_scratch_consumer_kernel("rime_test_multi_consumer", 16);
        let plan_req = RegionPlanRequest {
            composite_name: "rime.test_multi_scratch".into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![row_of_floats(false)],
            results: vec![row_of_floats(false), row_of_floats(false)],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let planned_stages = [
            Stage4LaunchPlan {
                formal_abi: &k0.formal_abi,
                ptx_version: k0.module.ptx_version,
                operand_indices: &[0],
                result_indices: &[0],
                scratch_bindings: &[(0, 0)],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
            Stage4LaunchPlan {
                formal_abi: &k1.formal_abi,
                ptx_version: k1.module.ptx_version,
                operand_indices: &[],
                result_indices: &[1],
                scratch_bindings: &[(0, 0)],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
        ];
        // Plan-time admission validates alignment (8B allocation for 16B kernel must decline at plan time).
        assert!(matches!(
            finalize_stage4_plan_launches(
                &plan_req,
                TargetSm::Sm103a,
                Vec::new(),
                vec![ScratchBufferSpec { size_bytes: 1024, align_bytes: 8 }],
                &planned_stages,
                b"TEST_PLAN".to_vec(),
                b"rime.xla.test.multi.v4",
                "rime.test_multi_scratch",
                false,
            )
            .unwrap()
            .outcome,
            PlanOutcome::Declined(_)
        ));
        // Plan-time admission validates offset + span (1008 + 512 > 1024 must decline at plan time).
        let oob_stages = [
            Stage4LaunchPlan { scratch_bindings: &[(0, 1008)], ..planned_stages[0] },
            Stage4LaunchPlan { scratch_bindings: &[(0, 1008)], ..planned_stages[1] },
        ];
        assert!(matches!(
            finalize_stage4_plan_launches(
                &plan_req,
                TargetSm::Sm103a,
                Vec::new(),
                scratch.clone(),
                &oob_stages,
                b"TEST_PLAN".to_vec(),
                b"rime.xla.test.multi.v4",
                "rime.test_multi_scratch",
                false,
            )
            .unwrap()
            .outcome,
            PlanOutcome::Declined(_)
        ));
        // Plan-time admission rejects consumer running before producer without a zero region.
        let uninit_stages = [
            Stage4LaunchPlan { scratch_bindings: &[(0, 512)], ..planned_stages[1] },
            Stage4LaunchPlan { scratch_bindings: &[(0, 0)], ..planned_stages[0] },
        ];
        assert!(matches!(
            finalize_stage4_plan_launches(
                &plan_req,
                TargetSm::Sm103a,
                Vec::new(),
                scratch.clone(),
                &uninit_stages,
                b"TEST_PLAN".to_vec(),
                b"rime.xla.test.multi.v4",
                "rime.test_multi_scratch",
                false,
            )
            .unwrap()
            .outcome,
            PlanOutcome::Declined(_)
        ));

        // Valid producer (writes [0..512)) -> consumer (reads [0..512)) handoff plans & compiles cleanly.
        let PlanOutcome::Accepted(plan) = finalize_stage4_plan_launches(
            &plan_req,
            TargetSm::Sm103a,
            Vec::new(),
            scratch.clone(),
            &planned_stages,
            b"TEST_PLAN".to_vec(),
            b"rime.xla.test.multi.v4",
            "rime.test_multi_scratch",
            false,
        )
        .expect("plan with scratch")
        .outcome
        else {
            panic!("expected accepted plan");
        };
        assert_eq!(plan.scratch_buffers, scratch);
        let env = decode_scratch_envelope(&plan.backend_config).unwrap().unwrap();
        assert_eq!(env.scratch_buffers, scratch);
        assert_eq!(env.inner_config, b"TEST_PLAN");
        let plan_rt = RegionPlanResponse::decode(&plan.encode().unwrap()).unwrap();
        assert_eq!(plan_rt, plan);

        let compile_req = CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: b300_target(),
            operands: vec![row_of_floats(true)],
            results: vec![row_of_floats(true), row_of_floats(true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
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
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1.clone(),
                    operand_indices: Vec::new(),
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: true,
                },
            ],
            "rime.test_multi_scratch",
        )
        .expect("producer->consumer handoff compile succeeds");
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
                KernelArgBinding::Scratch { index: 0, byte_offset: 0 },
                KernelArgBinding::Result(1),
            ]
        );
        let resp_rt =
            CompileKernelResponse::decode(&compiled.response.encode().unwrap()).unwrap();
        assert_eq!(resp_rt, compiled.response);

        // Zero-region-initialized consumer (reading [512..1024) zeroed before launch 1) succeeds,
        // while a partial zero region [512..768) is rejected.
        assert!(finalize_stage4_compile_launches(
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
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1.clone(),
                    operand_indices: Vec::new(),
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 512)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: vec![ScratchZeroRegion {
                        scratch_index: 0,
                        offset_bytes: 512,
                        size_bytes: 512,
                    }],
                    use_pdl: false,
                },
            ],
            "rime.test_multi_scratch",
        )
        .is_ok());
        assert!(finalize_stage4_compile_launches(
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
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1.clone(),
                    operand_indices: Vec::new(),
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 512)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: vec![ScratchZeroRegion {
                        scratch_index: 0,
                        offset_bytes: 512,
                        size_bytes: 256,
                    }],
                    use_pdl: false,
                },
            ],
            "rime.test_multi_scratch",
        )
        .is_err());

        // Reject out-of-bounds offset + span (1008 + 512 > 1024) and misaligned offset (4).
        for bad_off in [1008u64, 4u64] {
            assert!(finalize_stage4_compile_launches(
                &compile_req,
                TargetSm::Sm103a,
                scratch.clone(),
                vec![
                    Stage4LaunchInput {
                        emitted: k0.clone(),
                        operand_indices: vec![0],
                        result_indices: vec![0],
                        scratch_bindings: vec![(0, bad_off)],
                        free_scalars: Vec::new(),
                        zeroed_scratch_regions: Vec::new(),
                        use_pdl: false,
                    },
                    Stage4LaunchInput {
                        emitted: k1.clone(),
                        operand_indices: Vec::new(),
                        result_indices: vec![1],
                        scratch_bindings: vec![(0, bad_off)],
                        free_scalars: Vec::new(),
                        zeroed_scratch_regions: Vec::new(),
                        use_pdl: false,
                    },
                ],
                "rime.test_multi_scratch",
            )
            .is_err());
        }

        // Reject plan/compile scratch mismatch against the planned envelope.
        assert!(finalize_stage4_compile_launches(
            &compile_req,
            TargetSm::Sm103a,
            vec![ScratchBufferSpec { size_bytes: 2048, align_bytes: 16 }],
            vec![
                Stage4LaunchInput {
                    emitted: k0.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![0],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1.clone(),
                    operand_indices: Vec::new(),
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
            ],
            "rime.test_multi_scratch",
        )
        .is_err());

        // Reject out-of-range composite alias (result 0 -> operand 1 when only 1 operand exists).
        let mut bad_alias_req = compile_req.clone();
        bad_alias_req.output_aliases = vec![OutputAlias { result_index: 0, operand_index: 1 }];
        assert!(finalize_stage4_compile_launches(
            &bad_alias_req,
            TargetSm::Sm103a,
            scratch.clone(),
            vec![
                Stage4LaunchInput {
                    emitted: k0.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![0],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                },
                Stage4LaunchInput {
                    emitted: k1,
                    operand_indices: Vec::new(),
                    result_indices: vec![1],
                    scratch_bindings: vec![(0, 0)],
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
            scratch.clone(),
            vec![Stage4LaunchInput {
                emitted: k0.clone(),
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

        // Reject duplicate local results mapped onto the same composite result storage.
        let mut dup_res_abi = k0.formal_abi.clone();
        dup_res_abi.ret_specs.push(dup_res_abi.ret_specs[0]);
        dup_res_abi.param_roles.push(FormalParamRole::DeviceRet(1));
        dup_res_abi.scalar_rules.push(ScalarParamRule::Any);
        dup_res_abi.starts.rets.push(16);
        assert!(certify_xla_launch_mapped(
            &dup_res_abi,
            TargetSm::Sm103a,
            &compile_req.operands,
            &compile_req.results,
            &[],
            &[0],
            &[0, 0],
            &[(0, 0)],
            &scratch,
            &[],
            true,
            "rime.test_dup_res",
        )
        .is_err());

        // Reject overlapping writable scratch views within a single launch.
        let mut two_scratch_abi = k0.formal_abi.clone();
        two_scratch_abi.scratch_specs.push(FormalScratchSpec::fixed(16, 512, false, true));
        two_scratch_abi.param_roles.push(FormalParamRole::Scratch(1));
        two_scratch_abi.scalar_rules.push(ScalarParamRule::Any);
        two_scratch_abi.starts.scratches.push(16);
        assert!(certify_xla_launch_mapped(
            &two_scratch_abi,
            TargetSm::Sm103a,
            &compile_req.operands,
            &compile_req.results,
            &[],
            &[0],
            &[0],
            &[(0, 0), (0, 256)],
            &scratch,
            &[],
            true,
            "rime.test_overlap_scratch",
        )
        .is_err());
        // Non-overlapping writable scratch views [0..512) and [512..1024) succeed.
        assert!(certify_xla_launch_mapped(
            &two_scratch_abi,
            TargetSm::Sm103a,
            &compile_req.operands,
            &compile_req.results,
            &[],
            &[0],
            &[0],
            &[(0, 0), (0, 512)],
            &scratch,
            &[],
            true,
            "rime.test_disjoint_scratch",
        )
        .is_ok());

        // Aliased TmaOutput when the aliased operand is absent in this launch must emit a valid
        // non-orphan `is_result: true` descriptor matching `KernelArgBinding::Result(0)`.
        use rime_ptx::codegen::abi::FormalTmaExpectation;
        use rime_ptx::codegen::tma::{TmaDataType, TmaInterleave, TmaOobFill, TmaSwizzle};
        let tma_tensor = TensorDesc {
            dtype: Dtype::Bf16,
            dims: vec![64, 64],
            minor_to_major: vec![1, 0],
        };
        let tma_buf = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::Bf16),
            rank: Some(2),
            dims: [DimConstraint::Fixed(64), DimConstraint::Fixed(64), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
            same_dtype_as_arg: None,
        };
        let tma_out_abi = FormalKernelAbi {
            param_roles: vec![FormalParamRole::TmaOutput(0)],
            scalar_rules: vec![ScalarParamRule::Any],
            tma_expectations: vec![FormalTmaExpectation {
                param_index: 0,
                rank: 2,
                data_type: TmaDataType::BFloat16,
                box_dim: [64, 64, 1, 1, 1],
                element_stride: [1, 1, 1, 1, 1],
                swizzle: TmaSwizzle::B128,
                interleave: TmaInterleave::None,
                oob_fill: TmaOobFill::Zero,
            }],
            arg_specs: Vec::new(),
            ret_specs: vec![tma_buf],
            scratch_specs: Vec::new(),
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [128, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1); 3],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: rime_ptx::codegen::abi::BufferStarts {
                args: Vec::new(),
                rets: vec![16],
                scratches: Vec::new(),
            },
            ptx_blake3: [2; 32],
        };
        let tma_out_launch = certify_xla_launch_mapped(
            &tma_out_abi,
            TargetSm::Sm103a,
            std::slice::from_ref(&tma_tensor),
            std::slice::from_ref(&tma_tensor),
            &[OutputAlias { result_index: 0, operand_index: 0 }],
            &[],
            &[0],
            &[],
            &[],
            &[],
            true,
            "rime.test_aliased_tma_out",
        )
        .expect("aliased TmaOutput without operand 0 certifies cleanly");
        assert_eq!(tma_out_launch.arg_bindings, vec![KernelArgBinding::Result(0)]);
        assert_eq!(tma_out_launch.tma_descriptors.len(), 1);
        assert!(tma_out_launch.tma_descriptors[0].is_result);
        assert_eq!(tma_out_launch.tma_descriptors[0].buffer_index, 0);
        // Verify the resulting launch encodes cleanly through wire.rs without orphan-TMA error.
        let tma_resp = CompileKernelResponse {
            kernel_digest: [3; 32],
            scratch_buffers: Vec::new(),
            launches: vec![KernelLaunchSpec {
                entry_symbol: "k_tma_out".into(),
                payload: crate::wire::CompiledKernelPayload::Ptx(".version 8.8".into()),
                grid_dims: tma_out_launch.grid_dims,
                block_dims: [128, 1, 1],
                cluster_dims: [0, 0, 0],
                shared_memory_bytes: 0,
                arg_bindings: tma_out_launch.arg_bindings,
                tma_descriptors: tma_out_launch.tma_descriptors,
                zeroed_output_indices: Vec::new(),
                zeroed_scratch_regions: Vec::new(),
                use_pdl: false,
                metrics: None,
            }],
        };
        assert!(tma_resp.encode().is_ok());

        // Concrete bound-launch scratch coverage in `finalize_stage4_compile_launches` must catch
        // shape-dependent u32 byte-offset wrap (`512*x + 16*tid` wraps at batch=8_388_609, passes
        // at batch=1024).
        use rime_ptx::codegen::abi::ScratchFactor;
        let dyn_buf_spec = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(2),
            dims: [
                DimConstraint::AnyPos,
                DimConstraint::Fixed(128),
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ],
            same_dtype_as_arg: None,
        };
        let u32_wrap_abi = FormalKernelAbi {
            param_roles: vec![
                FormalParamRole::DeviceArg(0),
                FormalParamRole::Scratch(0),
                FormalParamRole::DeviceRet(0),
            ],
            scalar_rules: vec![ScalarParamRule::Any; 3],
            tma_expectations: Vec::new(),
            arg_specs: vec![dyn_buf_spec],
            ret_specs: vec![FormalBufferSpec {
                dims: [
                    DimConstraint::EqArgDim { arg: 0, dim: 0 },
                    DimConstraint::Fixed(128),
                    DimConstraint::AnyPos,
                    DimConstraint::AnyPos,
                    DimConstraint::AnyPos,
                ],
                ..dyn_buf_spec
            }],
            scratch_specs: vec![FormalScratchSpec {
                min_align: 16,
                size_factors: [
                    ScratchFactor::GridDim(0),
                    ScratchFactor::Fixed(512),
                    ScratchFactor::One,
                    ScratchFactor::One,
                ],
                needs_initialized: false,
                writes_output: true,
            }],
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [128, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [
                GridDimRule::EqArgDim { arg: 0, dim: 0 },
                GridDimRule::Fixed(1),
                GridDimRule::Fixed(1),
            ],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: rime_ptx::codegen::abi::BufferStarts {
                args: vec![16],
                rets: vec![16],
                scratches: vec![16],
            },
            ptx_blake3: [4; 32],
        };
        let u32_wrap_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r2, %r1, 512;
            mul.lo.u32 %r3, %r0, 16;
            add.u32 %r2, %r2, %r3;
            cvt.u64.u32 %rd3, %r2;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let u32_wrap_kernel = rime_ptx::codegen::ir::PtxKernel {
            name: "k_u32_wrap".into(),
            params: vec![
                rime_ptx::codegen::ir::PtxParam {
                    name: "in".into(),
                    kind: rime_ptx::codegen::ir::PtxParamKind::Scalar(
                        rime_ptx::codegen::ir::PtxType::U64,
                    ),
                },
                rime_ptx::codegen::ir::PtxParam {
                    name: "scratch".into(),
                    kind: rime_ptx::codegen::ir::PtxParamKind::Scalar(
                        rime_ptx::codegen::ir::PtxType::U64,
                    ),
                },
                rime_ptx::codegen::ir::PtxParam {
                    name: "out".into(),
                    kind: rime_ptx::codegen::ir::PtxParamKind::Scalar(
                        rime_ptx::codegen::ir::PtxType::U64,
                    ),
                },
            ],
            directives: rime_ptx::codegen::ir::KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: Vec::new(),
            body: vec![u32_wrap_body.to_string()].into(),
        };
        let mut u32_wrap_emitted = k0.clone();
        u32_wrap_emitted.symbol = "k_u32_wrap".into();
        u32_wrap_emitted.module.kernels = vec![u32_wrap_kernel];
        u32_wrap_emitted.formal_abi = u32_wrap_abi;
        for (batch, expect_ok) in [(1024u64, true), (8_388_609u64, false)] {
            let dyn_t = TensorDesc {
                dtype: Dtype::F32,
                dims: vec![batch, 128],
                minor_to_major: vec![1, 0],
            };
            let dyn_scratch = vec![ScratchBufferSpec { size_bytes: batch * 512, align_bytes: 16 }];
            let dyn_env = encode_scratch_envelope(&dyn_scratch, b"DYN_WRAP").unwrap();
            let dyn_req = CompileKernelRequest {
                backend_config: dyn_env,
                target: b300_target(),
                operands: vec![dyn_t.clone()],
                results: vec![dyn_t],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            };
            let res = finalize_stage4_compile_launches(
                &dyn_req,
                TargetSm::Sm103a,
                dyn_scratch,
                vec![Stage4LaunchInput {
                    emitted: u32_wrap_emitted.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![0],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                }],
                "rime.test_dyn_u32_wrap",
            );
            assert_eq!(res.is_ok(), expect_ok, "batch={batch}: {res:?}");
        }
    }

    #[test]
    fn derive_output_dims_maps_local_indices_handles_cycles_and_keeps_unmapped_unknown() {
        use rime_ptx::codegen::abi::{AliasRule, FormalBufferSpec, GridDimRule};
        let d_any = DimConstraint::AnyPos;
        let abi = FormalKernelAbi {
            param_roles: Vec::new(),
            scalar_rules: Vec::new(),
            tma_expectations: Vec::new(),
            arg_specs: vec![
                FormalBufferSpec {
                    dtype_mask: dtype_bit(BufferDType::F32),
                    rank: Some(2),
                    dims: [d_any; 5],
                    same_dtype_as_arg: None,
                },
                FormalBufferSpec {
                    dtype_mask: dtype_bit(BufferDType::F32),
                    rank: Some(3),
                    dims: [d_any; 5],
                    same_dtype_as_arg: None,
                },
            ],
            ret_specs: vec![
                // ret 0: dim 0 -> local arg 0 dim 1, dim 1 -> cycle with ret 1 dim 0, dim 2 -> Fixed
                FormalBufferSpec {
                    dtype_mask: dtype_bit(BufferDType::F32),
                    rank: Some(3),
                    dims: [
                        DimConstraint::EqArgDim { arg: 0, dim: 1 },
                        DimConstraint::EqRetDim { ret: 1, dim: 0 },
                        DimConstraint::Fixed(16),
                        d_any,
                        d_any,
                    ],
                    same_dtype_as_arg: None,
                },
                // ret 1: dim 0 -> cycle back to ret 0 dim 1, dim 1 -> local arg 1 dim 2
                FormalBufferSpec {
                    dtype_mask: dtype_bit(BufferDType::F32),
                    rank: Some(2),
                    dims: [
                        DimConstraint::EqRetDim { ret: 0, dim: 1 },
                        DimConstraint::CeilDivArgDim { arg: 1, dim: 2, div: 4 },
                        d_any,
                        d_any,
                        d_any,
                    ],
                    same_dtype_as_arg: None,
                },
            ],
            scratch_specs: Vec::new(),
            allowed_aliases: vec![AliasRule { arg_index: 0, ret_index: 0, required: true }],
            zeroed_ret_indices: Vec::new(),
            required_block: [32, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1); 3],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: Default::default(),
            ptx_blake3: [1u8; 32],
        };
        let stage = Stage4LaunchPlan {
            formal_abi: &abi,
            ptx_version: (8, 0),
            operand_indices: &[2, 0],
            result_indices: &[1, 2],
            scratch_bindings: &[],
            free_scalars: &[],
            zeroed_scratch_regions: &[],
        };
        let operands = vec![
            TensorDesc { dtype: Dtype::F32, dims: vec![4, 8, 16], minor_to_major: Vec::new() },
            TensorDesc { dtype: Dtype::F32, dims: vec![4], minor_to_major: Vec::new() },
            TensorDesc { dtype: Dtype::F32, dims: vec![8, 32], minor_to_major: Vec::new() },
        ];
        let derived = derive_output_dims_from_launches(&[stage], 3, &operands);
        assert_eq!(
            derived,
            vec![
                None, // composite result 0 is not written by this launch -> unknown
                Some(vec![Some(vec![(2, 1)]), None, Some(vec![])]), // local arg 0 -> comp op 2; cycle -> None
                Some(vec![None, Some(vec![(0, 2)])]), // local arg 1 -> comp op 0
            ]
        );
    }
}
