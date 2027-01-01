//! Shared Stage 4 `FormalKernelAbi` launch certification, TMA descriptor derivation, layout
//! validation, attention scalar/mask codecs, and plan/compile finalization for `librime_xla.so`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth shared by `stage4_rows`, `stage4_families`, `stage4_gemm`, and
//! `stage4_attention`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{
    DimConstraint, FormalKernelAbi, check_operands_and_grid_against_abi,
};
use rime_ptx::codegen::attention::AttentionMask;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::hooks::Program;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::DecayKind;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaInterleave, TmaL2Promotion, TmaOobFill,
    TmaSwizzle, TmaTiledSpec,
};

use crate::compile::{
    CompiledKernel, EmittedKernel, LaunchSlot, assemble_or_wrap_ptx, compute_kernel_digest,
};
use crate::plan::{OutputDims, PlanOutcome, PlanResult, driver_ptx_supports_target};
use crate::schema::{AttrDefault, COMPOSITE_VERSION, CompositeSchema, schema_for};
use crate::wire::{
    AttrValue, CompileKernelRequest, CompileKernelResponse, Dtype, KernelArgBinding,
    KernelLaunchSpec, OutputAlias, RegionPlanRequest, RegionPlanResponse, ScratchBufferSpec,
    ScratchZeroRegion, TensorDesc, TmaDescriptorBinding,
};
use crate::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

/// Applies `work` to each item of `items` using up to `max_workers` scoped threads, scheduling
/// heavier items first (descending `weight`, preserving original order on ties) via an atomic
/// work-stealing cursor, skipping only pending items above the lowest failed index, and returning
/// results (or the lowest-index error identically in serial and parallel) in original `items` order.
pub fn try_map_lpt<T, V, E>(
    items: &[T],
    max_workers: usize,
    weight: impl Fn(&T) -> usize,
    work: impl Fn(&T) -> Result<V, E> + Sync,
) -> Result<Vec<V>, E>
where
    T: Sync,
    V: Send,
    E: Send,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(items.len());
    let weights: Vec<usize> = items.iter().map(weight).collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| weights[b].cmp(&weights[a]));
    let results: Vec<Option<Result<V, E>>> = if workers <= 1 {
        let mut results: Vec<Option<Result<V, E>>> = (0..items.len()).map(|_| None).collect();
        let mut first_err = usize::MAX;
        for idx in order {
            if idx >= first_err {
                continue;
            }
            let res = work(&items[idx]);
            if res.is_err() {
                first_err = first_err.min(idx);
            }
            results[idx] = Some(res);
        }
        results
    } else {
        let cursor = AtomicUsize::new(0);
        let first_err = AtomicUsize::new(usize::MAX);
        let slots: Vec<Mutex<Option<Result<V, E>>>> = (0..items.len()).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let (order, cursor, first_err, slots, work) = (&order, &cursor, &first_err, &slots, &work);
                scope.spawn(move || {
                    loop {
                        let pos = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(&idx) = order.get(pos) else {
                            break;
                        };
                        if idx >= first_err.load(Ordering::Acquire) {
                            continue;
                        }
                        let res = work(&items[idx]);
                        if res.is_err() {
                            first_err.fetch_min(idx, Ordering::AcqRel);
                        }
                        *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(|e| e.into_inner()))
            .collect()
    };
    results.into_iter().flatten().collect()
}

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

    pub(crate) fn read_wire<T: WireCodec>(&mut self) -> Result<T, XlaError> {
        T::wire_decode(self)
    }

    pub(crate) fn read_flags_u8(&mut self, bits: u32, label: &str) -> Result<u8, XlaError> {
        let flags = self.read_u8()?;
        if bits < 8 && (flags >> bits) != 0 {
            return Err(XlaError::Wire(format!("unknown {label} flags {flags:#x}")));
        }
        Ok(flags)
    }

    pub(crate) fn read_flags_u16(&mut self, bits: u32, label: &str) -> Result<u16, XlaError> {
        let flags = self.read_u16()?;
        if bits < 16 && (flags >> bits) != 0 {
            return Err(XlaError::Wire(format!("unknown {label} flags {flags:#x}")));
        }
        Ok(flags)
    }

    pub(crate) fn read_bytes_bounded(&mut self, count: usize, label: &str) -> Result<Vec<u8>, XlaError> {
        if count > self.remaining() {
            return Err(XlaError::Wire(format!(
                "{label} length {count} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        let end = self.pos + count;
        let out = self.bytes[self.pos..end].to_vec();
        self.pos = end;
        Ok(out)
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

/// Infallible single-byte enum wire tag mapping shared across Stage 4 plan codecs.
pub(crate) trait WireTag: Copy {
    fn wire_tag(self) -> u8;
    fn from_wire_tag(tag: u8) -> Result<Self, XlaError>;
}

/// Bidirectional canonical binary codec shared across Stage 4 plan encoders and decoders.
pub(crate) trait WireCodec: Sized {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError>;
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError>;
}

pub(crate) fn write_wire<T: WireCodec>(out: &mut Vec<u8>, val: &T) -> Result<(), XlaError> {
    val.wire_encode(out)
}

pub(crate) fn pack_flags_u8(bits: &[bool]) -> u8 {
    debug_assert!(bits.len() <= 8);
    let mut flags = 0u8;
    for (idx, &flag) in bits.iter().enumerate() {
        flags |= u8::from(flag) << idx;
    }
    flags
}

pub(crate) fn pack_flags_u16(bits: &[bool]) -> u16 {
    debug_assert!(bits.len() <= 16);
    let mut flags = 0u16;
    for (idx, &flag) in bits.iter().enumerate() {
        flags |= u16::from(flag) << idx;
    }
    flags
}

pub(crate) fn write_plan_header(
    magic: &[u8; 4],
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(80);
    out.extend_from_slice(magic);
    out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&target_sm.as_u16().to_le_bytes());
    out.extend_from_slice(&max_smem_bytes.to_le_bytes());
    out.extend_from_slice(&sm_count.to_le_bytes());
    out
}

pub(crate) fn read_plan_header<'a>(
    bytes: &'a [u8],
    magic: &[u8; 4],
    label: &'static str,
) -> Result<(PlanCursor<'a>, TargetSm, u32, u32), XlaError> {
    let mut cur = PlanCursor::new(bytes, magic, label)?;
    let target_sm: TargetSm = cur.read_wire()?;
    let max_smem_bytes = cur.read_u32()?;
    let sm_count = cur.read_u32()?;
    Ok((cur, target_sm, max_smem_bytes, sm_count))
}

macro_rules! wire_enum {
    ($ty:ty, $name:literal => { $($tag:literal => $variant:path),+ $(,)? }) => {
        impl crate::stage4_bridge::WireTag for $ty {
            fn wire_tag(self) -> u8 {
                match self {
                    $($variant => $tag,)+
                }
            }

            fn from_wire_tag(tag: u8) -> Result<Self, crate::XlaError> {
                match tag {
                    $($tag => Ok($variant),)+
                    v => Err(crate::XlaError::Wire(format!("unknown {} tag {v}", $name))),
                }
            }
        }

        impl crate::stage4_bridge::WireCodec for $ty {
            fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), crate::XlaError> {
                out.push(<Self as crate::stage4_bridge::WireTag>::wire_tag(*self));
                Ok(())
            }

            fn wire_decode(
                cur: &mut crate::stage4_bridge::PlanCursor<'_>,
            ) -> Result<Self, crate::XlaError> {
                <Self as crate::stage4_bridge::WireTag>::from_wire_tag(cur.read_u8()?)
            }
        }
    };
}
pub(crate) use wire_enum;

impl WireCodec for bool {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        out.push(u8::from(*self));
        Ok(())
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        cur.read_bool()
    }
}

impl WireCodec for u8 {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        out.push(*self);
        Ok(())
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        cur.read_u8()
    }
}

impl WireCodec for u16 {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        cur.read_u16()
    }
}

impl WireCodec for u32 {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        cur.read_u32()
    }
}

impl WireCodec for u64 {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        cur.read_u64()
    }
}

impl WireCodec for TargetSm {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        self.as_u16().wire_encode(out)
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        let code = cur.read_u16()?;
        TargetSm::from_u16(code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {code}")))
    }
}

impl WireCodec for Program {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        encode_hook_program(out, self)
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        decode_hook_program(cur)
    }
}

impl WireCodec for Option<u32> {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        match self {
            Some(v) => {
                out.push(1);
                v.wire_encode(out)
            }
            None => {
                out.push(0);
                Ok(())
            }
        }
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        if cur.read_bool()? {
            Ok(Some(cur.read_u32()?))
        } else {
            Ok(None)
        }
    }
}

impl WireCodec for AttentionMask {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        let (tag, window_size) = attention_mask_to_wire(*self);
        out.push(tag);
        window_size.wire_encode(out)
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        let tag = cur.read_u8()?;
        let window_size = cur.read_u32()?;
        attention_mask_from_wire(tag, window_size)
    }
}

wire_enum!(DecayKind, "DecayKind" => {
    0 => DecayKind::None,
    1 => DecayKind::PerHead,
    2 => DecayKind::PerKeyDim,
});

wire_enum!(ReductionIoDType, "ReductionIoDType" => {
    0 => ReductionIoDType::F32,
    1 => ReductionIoDType::Bf16,
    2 => ReductionIoDType::F16,
});

impl WireCodec for Option<ReductionIoDType> {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        match self {
            None => out.push(0),
            Some(dt) => out.push(io_dtype_to_u8(*dt) + 1),
        }
        Ok(())
    }
    fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
        match cur.read_u8()? {
            0 => Ok(None),
            v => Ok(Some(io_dtype_from_u8(v - 1)?)),
        }
    }
}

wire_enum!(MmaDType, "MmaDType" => {
    0 => MmaDType::Bf16,
    1 => MmaDType::F16,
    2 => MmaDType::Tf32,
    3 => MmaDType::F8E4M3,
    4 => MmaDType::F8E5M2,
    5 => MmaDType::NvFp4,
    6 => MmaDType::MxFp4,
});

wire_enum!(SwizzleMode, "SwizzleMode" => {
    0 => SwizzleMode::None,
    1 => SwizzleMode::B32,
    2 => SwizzleMode::B64,
    3 => SwizzleMode::B128,
});

pub(crate) fn io_dtype_to_u8(dt: ReductionIoDType) -> u8 {
    dt.wire_tag()
}

pub(crate) fn io_dtype_from_u8(v: u8) -> Result<ReductionIoDType, XlaError> {
    ReductionIoDType::from_wire_tag(v)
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
        Dtype::S8 => Ok(BufferDType::S8),
        Dtype::F8E8M0Fnu => Ok(BufferDType::F8E8M0Fnu),
        Dtype::F4E2M1Fn => Ok(BufferDType::F4E2M1Fn),
        Dtype::Pred => Err(XlaError::Verification(
            "PRED buffer dtype unsupported in Stage 4 FormalKernelAbi".into(),
        )),
    }
}

pub(crate) fn encode_hook_program(out: &mut Vec<u8>, program: &Program) -> Result<(), XlaError> {
    let text = program.canonical();
    let length = u32::try_from(text.len())
        .map_err(|_| XlaError::Wire("hook program canonical text exceeds u32".into()))?;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    Ok(())
}

pub(crate) fn decode_hook_program(cur: &mut PlanCursor<'_>) -> Result<Program, XlaError> {
    let length = cur.read_u32()? as usize;
    if length > cur.remaining() {
        return Err(XlaError::Wire(format!(
            "hook program length {length} exceeds remaining {} bytes",
            cur.remaining()
        )));
    }
    let mut bytes = Vec::with_capacity(length);
    for _ in 0..length {
        bytes.push(cur.read_u8()?);
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| XlaError::Wire("hook program canonical text is not UTF-8".into()))?;
    Program::parse(&text)
        .map_err(|error| XlaError::Wire(format!("unreadable hook program: {error}")))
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
    let mut numel = 1u64;
    for &d in &desc.dims {
        if d == 0 {
            return Err(XlaError::Verification(format!(
                "{family_label} requires strictly positive tensor extents"
            )));
        }
        numel = numel.checked_mul(d).ok_or_else(|| {
            XlaError::Verification(format!(
                "{family_label} tensor element count overflow for dims {:?}",
                desc.dims
            ))
        })?;
    }
    let bytes = if matches!(desc.dtype, Dtype::F4E2M1Fn) {
        numel.div_ceil(2)
    } else {
        numel.checked_mul(desc.dtype.byte_width() as u64).ok_or_else(|| {
            XlaError::Verification(format!(
                "{family_label} tensor byte size overflow for dims {:?}",
                desc.dims
            ))
        })?
    };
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

    /// Whether the composite's schema declares `key`: an attribute it does not is left for `ensure_empty` to refuse.
    pub(crate) fn declares(&self, key: &str) -> bool {
        self.schema.is_some_and(|schema| schema.attr(key).is_some())
    }

    /// Whether `key` was explicitly supplied in the request's attribute map (before consuming it).
    pub(crate) fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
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

    /// Consumes optional `"inplace"` and `"accumulate"` flags, returning `(accumulate, want_inplace)`
    /// and enforcing that in-place accumulator aliasing requires `accumulate = true`.
    pub(crate) fn take_accumulate_and_inplace(
        &mut self,
        has_inplace_accumulator: bool,
    ) -> Result<(bool, bool), XlaError> {
        let inplace = self.take_bool("inplace", false)?;
        let want_inplace = has_inplace_accumulator || inplace;
        let accumulate = self.take_bool("accumulate", want_inplace)?;
        if want_inplace && !accumulate {
            return Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: "in-place accumulator aliasing requires accumulate=true".into(),
            });
        }
        Ok((accumulate, want_inplace))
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

    fn parse_opt_u32(&mut self, key: &str) -> Result<Option<u32>, XlaError> {
        match self.entries.remove(key) {
            None => Ok(None),
            Some(AttrValue::I64(v)) => u32::try_from(*v).map(Some).map_err(|_| XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} value {v} out of u32 range"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be integer"),
            }),
        }
    }

    pub(crate) fn take_opt_u32(&mut self, key: &str) -> Result<Option<u32>, XlaError> {
        self.debug_assert_declared(key, None);
        self.parse_opt_u32(key)
    }

    pub(crate) fn take_u32(&mut self, key: &str, default: u32) -> Result<u32, XlaError> {
        self.debug_assert_declared(key, Some(AttrDefault::I64(i64::from(default))));
        Ok(self.parse_opt_u32(key)?.unwrap_or(default))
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

    pub(crate) fn ensure_empty(&self) -> Result<(), String> {
        if let Some(unknown) = self.entries.keys().next() {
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
        data_type: spec.data_type as u8,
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
    /// True when any TMA input/output bound to a `LaunchSlot::Scratch` buffer (standalone only).
    pub(crate) used_scratch_tma: bool,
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
#[cfg(test)]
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
    let arg_slots: Vec<LaunchSlot> = operand_indices.iter().copied().map(LaunchSlot::Operand).collect();
    let ret_slots: Vec<LaunchSlot> = result_indices.iter().copied().map(LaunchSlot::Result).collect();
    certify_xla_launch_slots(
        abi,
        target_sm,
        composite_operands,
        composite_results,
        composite_aliases,
        &arg_slots,
        &ret_slots,
        &[],
        &[],
        scratch_bindings,
        scratch_buffers,
        &[],
        free_scalars,
        require_finalized_layout,
        false,
        family_label,
    )
}

/// Unified launch certifier supporting [`LaunchSlot::Operand`], previously written
/// [`LaunchSlot::Result`] (including `TmaInput` under XLA ABI v6), and whole-buffer
/// [`LaunchSlot::Scratch`] (including `TmaInput`/`TmaOutput` when `allow_scratch_tma` is true).
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_xla_launch_slots(
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    composite_operands: &[TensorDesc],
    composite_results: &[TensorDesc],
    composite_aliases: &[OutputAlias],
    arg_slots: &[LaunchSlot],
    ret_slots: &[LaunchSlot],
    arg_views: &[Option<TensorDesc>],
    ret_views: &[Option<TensorDesc>],
    scratch_bindings: &[(u32, u64)],
    scratch_buffers: &[ScratchBufferSpec],
    scratch_tensors: &[Option<TensorDesc>],
    free_scalars: &[KernelParamBinding],
    require_finalized_layout: bool,
    allow_scratch_tma: bool,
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

    let resolve_scratch_contract = |comp_s: u32, min_align: u32, role: &str| -> Result<(BufferContract, u64), XlaError> {
        let Some(buf) = scratch_buffers.get(comp_s as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} targets out-of-range composite scratch {comp_s}"
            )));
        };
        let Some(Some(desc)) = scratch_tensors.get(comp_s as usize) else {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} targets untyped composite scratch {comp_s}"
            )));
        };
        let contract = tensor_to_buffer_contract(desc, false, family_label)?;
        let Some(byte_len) = contract.checked_byte_len() else {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} scratch[{comp_s}] byte length overflows"
            )));
        };
        if byte_len != buf.size_bytes {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} scratch[{comp_s}] tensor size {byte_len} B != buffer size {} B",
                buf.size_bytes
            )));
        }
        if buf.align_bytes < min_align {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} scratch[{comp_s}] alignment {} B < required {min_align} B",
                buf.align_bytes
            )));
        }
        Ok((contract, byte_len))
    };

    let apply_view = |base: BufferContract,
                      view: Option<&TensorDesc>,
                      role: &str|
     -> Result<BufferContract, XlaError> {
        let Some(vdesc) = view else {
            return Ok(base);
        };
        let vcontract = tensor_to_buffer_contract(vdesc, false, family_label)?;
        if vcontract.dtype != base.dtype {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} view dtype {:?} != underlying {:?}",
                vcontract.dtype, base.dtype
            )));
        }
        if vcontract.checked_byte_len() != base.checked_byte_len() {
            return Err(XlaError::Verification(format!(
                "{family_label} {role} view bytes {:?} != underlying {:?}",
                vcontract.checked_byte_len(),
                base.checked_byte_len()
            )));
        }
        Ok(vcontract)
    };

    let mut scratch_spans: Vec<ScratchAccessSpan> = Vec::with_capacity(abi.scratch_specs.len());
    let mut arg_contracts = Vec::with_capacity(arg_slots.len());
    for (local_a, &slot) in arg_slots.iter().enumerate() {
        let view = arg_views.get(local_a).and_then(Option::as_ref);
        match slot {
            LaunchSlot::Operand(op_idx) => {
                let Some(t) = composite_operands.get(op_idx as usize) else {
                    return Err(XlaError::Verification(format!(
                        "{family_label} operand index {op_idx} out of range ({} operands)",
                        composite_operands.len()
                    )));
                };
                let base = tensor_to_buffer_contract(t, require_finalized_layout, family_label)?;
                arg_contracts.push(apply_view(base, view, "input arg")?);
            }
            LaunchSlot::Result(res_idx) => {
                let Some(t) = composite_results.get(res_idx as usize) else {
                    return Err(XlaError::Verification(format!(
                        "{family_label} input result index {res_idx} out of range ({} results)",
                        composite_results.len()
                    )));
                };
                let base = tensor_to_buffer_contract(t, require_finalized_layout, family_label)?;
                arg_contracts.push(apply_view(base, view, "input result")?);
            }
            LaunchSlot::Scratch(comp_s) => {
                let need_align = u32::from(abi.starts.args.get(local_a).copied().unwrap_or(1));
                let (base, byte_len) =
                    resolve_scratch_contract(comp_s, need_align, "input arg")?;
                arg_contracts.push(apply_view(base, view, "input scratch")?);
                scratch_spans.push(ScratchAccessSpan {
                    scratch_index: comp_s,
                    offset_bytes: 0,
                    size_bytes: byte_len,
                    needs_initialized: true,
                    writes_output: false,
                });
            }
        }
    }
    let mut ret_contracts = Vec::with_capacity(ret_slots.len());
    let mut seen_result_storage = BTreeSet::new();
    let mut local_aliases = Vec::new();
    for (local_r, &slot) in ret_slots.iter().enumerate() {
        let view = ret_views.get(local_r).and_then(Option::as_ref);
        match slot {
            LaunchSlot::Operand(op_idx) => {
                return Err(XlaError::Verification(format!(
                    "{family_label} cannot bind composite operand {op_idx} as a launch result slot"
                )));
            }
            LaunchSlot::Result(res_idx) => {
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
                // Same-launch read-modify-write on `Result(res_idx)` (e.g. `accumulate=true`
                // adding a second bank into `dX`) is forwarded into `local_aliases` so
                // `FormalKernelAbi::eval_launch` enforces explicit `allowed_aliases` admission.
                for (local_a, &arg_slot) in arg_slots.iter().enumerate() {
                    if arg_slot == LaunchSlot::Result(res_idx) {
                        let arg = u8::try_from(local_a).map_err(|_| {
                            XlaError::Verification(format!(
                                "{family_label} local operand index {local_a} exceeds u8::MAX"
                            ))
                        })?;
                        let ret = u8::try_from(local_r).map_err(|_| {
                            XlaError::Verification(format!(
                                "{family_label} local result index {local_r} exceeds u8::MAX"
                            ))
                        })?;
                        local_aliases.push((arg, ret));
                    }
                }
                let base = tensor_to_buffer_contract(t, require_finalized_layout, family_label)?;
                ret_contracts.push(apply_view(base, view, "output result")?);
            }
            LaunchSlot::Scratch(comp_s) => {
                let storage = StorageKey::Scratch(comp_s, 0);
                if !seen_result_storage.insert(storage) {
                    return Err(XlaError::Verification(format!(
                        "{family_label} maps two distinct local results onto scratch[{comp_s}]"
                    )));
                }
                if arg_slots.contains(&LaunchSlot::Scratch(comp_s)) {
                    return Err(XlaError::Verification(format!(
                        "{family_label} reads and writes composite scratch[{comp_s}] in the same launch"
                    )));
                }
                let need_align = u32::from(abi.starts.rets.get(local_r).copied().unwrap_or(1));
                let (base, byte_len) =
                    resolve_scratch_contract(comp_s, need_align, "output ret")?;
                ret_contracts.push(apply_view(base, view, "output scratch")?);
                let is_cleared = abi.zeroed_ret_indices.contains(&(local_r as u8));
                scratch_spans.push(ScratchAccessSpan {
                    scratch_index: comp_s,
                    offset_bytes: 0,
                    size_bytes: byte_len,
                    needs_initialized: is_cleared,
                    writes_output: true,
                });
            }
        }
    }

    // Project every composite alias to ALL matching `(local_a, local_r)` pairs (including repeated operands).
    for (local_r, &ret_slot) in ret_slots.iter().enumerate() {
        let LaunchSlot::Result(comp_res) = ret_slot else {
            continue;
        };
        if let Some(&comp_op) = comp_op_of_res.get(&comp_res) {
            let ret = u8::try_from(local_r).map_err(|_| {
                XlaError::Verification(format!(
                    "{family_label} local result index {local_r} exceeds u8::MAX"
                ))
            })?;
            for (local_a, &arg_slot) in arg_slots.iter().enumerate() {
                if arg_slot == LaunchSlot::Operand(comp_op) {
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
    let mut used_scratch_tma = false;
    let bind_slot = |slot: LaunchSlot,
                     spec: Option<TmaTiledSpec>,
                     used_scratch_tma: &mut bool|
     -> Result<(StorageKey, Option<TmaTiledSpec>, Option<TmaDescriptorBinding>, KernelArgBinding), XlaError> {
        match slot {
            LaunchSlot::Operand(comp) => {
                let wire_tma = spec.map(|s| tma_spec_to_wire(false, comp, &s)).transpose()?;
                Ok((StorageKey::Operand(comp), spec, wire_tma, KernelArgBinding::Operand(comp)))
            }
            LaunchSlot::Result(comp) => {
                let wire_tma = spec.map(|s| tma_spec_to_wire(true, comp, &s)).transpose()?;
                Ok((
                    StorageKey::of_result(comp, &comp_op_of_res),
                    spec,
                    wire_tma,
                    KernelArgBinding::Result(comp),
                ))
            }
            LaunchSlot::Scratch(comp_s) => {
                if spec.is_some() {
                    if !allow_scratch_tma {
                        return Err(XlaError::Verification(format!(
                            "{family_label} TMA binding on scratch[{comp_s}] requires standalone runtime (XLA ABI v6 supports Operand/Result TMA only)"
                        )));
                    }
                    *used_scratch_tma = true;
                }
                Ok((
                    StorageKey::Scratch(comp_s, 0),
                    spec,
                    None,
                    KernelArgBinding::Scratch {
                        index: comp_s,
                        byte_offset: 0,
                    },
                ))
            }
        }
    };
    for binding in launch.bindings() {
        let (storage, tma_spec, wire_tma, wire_arg) = match *binding {
            KernelParamBinding::DeviceArg(arg) => {
                bind_slot(arg_slots[usize::from(arg)], None, &mut used_scratch_tma)?
            }
            KernelParamBinding::DeviceRet(ret) => {
                bind_slot(ret_slots[usize::from(ret)], None, &mut used_scratch_tma)?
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
                bind_slot(arg_slots[usize::from(arg_index)], Some(spec), &mut used_scratch_tma)?
            }
            KernelParamBinding::TmaOutput { ret_index, spec } => {
                bind_slot(ret_slots[usize::from(ret_index)], Some(spec), &mut used_scratch_tma)?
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
        used_scratch_tma,
    })
}

/// A family's planning error as the reason XLA logs for falling back; an internal defect stays one.
pub(crate) fn emit_reason<P: std::fmt::Debug>(err: EmitError<P>) -> EmitError<String> {
    match err {
        EmitError::Plan(reason) => EmitError::Plan(format!("{reason:?}")),
        EmitError::Internal(diagnosis) => EmitError::Internal(diagnosis),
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
/// The ONE place every Stage 4 composite, and every Python planner that answers for one, takes its planning
/// facts from.
pub fn device_facts(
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
    if scratch_buffers.is_empty() {
        return Err(XlaError::Wire(
            "scratch_envelope requires at least one scratch buffer".into(),
        ));
    }
    let scratch_count = u32::try_from(scratch_buffers.len())
        .map_err(|_| XlaError::Wire("scratch_envelope buffer count exceeds u32".into()))?;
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
    out.extend_from_slice(&scratch_count.to_le_bytes());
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
    let needed = count
        .checked_mul(12)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| XlaError::Wire("scratch_envelope buffer count overflow".into()))?;
    if count == 0 || needed > cur.remaining() {
        return Err(XlaError::Wire(format!(
            "scratch_envelope buffer count {count} out of range for {} remaining bytes",
            cur.remaining()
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

/// Generalized planned launch stage allowing inter-launch `Result` and `Scratch` slot handoffs.
pub(crate) struct Stage4SlotPlan<'a> {
    pub(crate) formal_abi: &'a FormalKernelAbi,
    pub(crate) ptx_version: (u32, u32),
    pub(crate) args: &'a [LaunchSlot],
    pub(crate) rets: &'a [LaunchSlot],
    pub(crate) arg_views: &'a [Option<TensorDesc>],
    pub(crate) ret_views: &'a [Option<TensorDesc>],
    pub(crate) scratch_bindings: &'a [(u32, u64)],
    pub(crate) free_scalars: &'a [KernelParamBinding],
    pub(crate) zeroed_scratch_regions: &'a [ScratchZeroRegion],
}

/// Single shared validator for ordered launch sequences with scratch buffers and inter-launch
/// `Result`/`Scratch` slot handoffs (used by BOTH plan and compile finalizers).
#[allow(clippy::too_many_arguments)]
fn validate_stage4_slot_sequence(
    target_sm: TargetSm,
    smem_limit: u32,
    check_driver_ptx: Option<(u16, u16)>,
    composite_operands: &[TensorDesc],
    composite_results: &[TensorDesc],
    composite_aliases: &[OutputAlias],
    scratch_buffers: &[ScratchBufferSpec],
    scratch_tensors: &[Option<TensorDesc>],
    launches: &[Stage4SlotPlan<'_>],
    require_finalized_layout: bool,
    allow_scratch_tma: bool,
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
        // Any `zeroed_ret_indices` targeting a whole-buffer `LaunchSlot::Scratch(s)` is cleared
        // immediately before this launch.
        for &local_r in &stage.formal_abi.zeroed_ret_indices {
            if let Some(&LaunchSlot::Scratch(s)) = stage.rets.get(usize::from(local_r))
                && let Some(buf) = scratch_buffers.get(s as usize)
            {
                initialized.mark(s as usize, 0, buf.size_bytes)?;
            }
        }
        for &arg_slot in stage.args {
            if let LaunchSlot::Result(res_idx) = arg_slot {
                let written = covered_results.get(res_idx as usize).copied().unwrap_or(false);
                if !written {
                    return Err(XlaError::Verification(format!(
                        "Stage 4 {composite_name} launch {li} reads unwritten composite result {res_idx}"
                    )));
                }
            }
        }

        let evaluated = certify_xla_launch_slots(
            stage.formal_abi,
            target_sm,
            composite_operands,
            composite_results,
            composite_aliases,
            stage.args,
            stage.rets,
            stage.arg_views,
            stage.ret_views,
            stage.scratch_bindings,
            scratch_buffers,
            scratch_tensors,
            stage.free_scalars,
            require_finalized_layout,
            allow_scratch_tma,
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
        for &ret_slot in stage.rets {
            if let LaunchSlot::Result(res_idx) = ret_slot
                && let Some(slot) = covered_results.get_mut(res_idx as usize)
            {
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
/// mapping local kernel operand indices back to composite operand indices (transitively through
/// earlier launches' `Result`/`Scratch` dimensions when chained).
fn resolve_ret_dim_provenance_slots(
    abi: &FormalKernelAbi,
    arg_slots: &[LaunchSlot],
    composite_operands: &[TensorDesc],
    prior_results: &OutputDims,
    prior_scratch: &OutputDims,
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
            let axis = usize::from(dim);
            match *arg_slots.get(usize::from(arg))? {
                LaunchSlot::Operand(comp_op) => {
                    let comp_op = comp_op as usize;
                    let op_desc = composite_operands.get(comp_op)?;
                    if axis >= op_desc.dims.len() {
                        return None;
                    }
                    Some(vec![(comp_op, axis)])
                }
                LaunchSlot::Result(comp_res) => prior_results
                    .get(comp_res as usize)?
                    .as_ref()?
                    .get(axis)?
                    .clone(),
                LaunchSlot::Scratch(comp_s) => prior_scratch
                    .get(comp_s as usize)?
                    .as_ref()?
                    .get(axis)?
                    .clone(),
            }
        }
        DimConstraint::Fixed(_) | DimConstraint::LogicalFixed(_) => Some(Vec::new()),
        DimConstraint::EqRetDim { ret, dim } => {
            visiting.push((ret_idx, dim_idx));
            let resolved = resolve_ret_dim_provenance_slots(
                abi,
                arg_slots,
                composite_operands,
                prior_results,
                prior_scratch,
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
        | DimConstraint::AtLeast(_)
        | DimConstraint::AtLeastMultipleOf { .. } => None,
    }
}

/// Derives Dew's `OUTPUT_DIMS` provenance directly from each planned launch's
/// `FormalKernelAbi::ret_specs`. Aliased results keep their own `ret_spec`; outputs without a
/// kernel `ret_spec` or with `rank == None` read as `None` (unknown).
pub(crate) fn derive_output_dims_from_slots(
    launch_plans: &[Stage4SlotPlan<'_>],
    num_results: usize,
    num_scratch: usize,
    composite_operands: &[TensorDesc],
) -> OutputDims {
    let mut out: OutputDims = vec![None; num_results];
    let mut scratch_dims: OutputDims = vec![None; num_scratch];
    let mut visiting = Vec::new();
    for stage in launch_plans {
        let mut new_results = Vec::new();
        let mut new_scratch = Vec::new();
        for (local_ret, &ret_slot) in stage.rets.iter().enumerate() {
            let Some(spec) = stage.formal_abi.ret_specs.get(local_ret) else {
                continue;
            };
            let derived = if let Some(rank) = spec.rank {
                let rank = usize::from(rank).min(spec.dims.len());
                let mut dims = Vec::with_capacity(rank);
                for d in 0..rank {
                    visiting.clear();
                    dims.push(resolve_ret_dim_provenance_slots(
                        stage.formal_abi,
                        stage.args,
                        composite_operands,
                        &out,
                        &scratch_dims,
                        local_ret,
                        d,
                        &mut visiting,
                    ));
                }
                Some(dims)
            } else {
                None
            };
            match ret_slot {
                LaunchSlot::Result(comp_res) if (comp_res as usize) < num_results => {
                    new_results.push((comp_res as usize, derived));
                }
                LaunchSlot::Scratch(comp_s) if (comp_s as usize) < num_scratch => {
                    new_scratch.push((comp_s as usize, derived));
                }
                _ => {}
            }
        }
        for (idx, dims) in new_results {
            out[idx] = dims;
        }
        for (idx, dims) in new_scratch {
            scratch_dims[idx] = dims;
        }
    }
    out
}

/// Validates target SMEM/PTX ceilings, operand contracts, and operand-determined grid/cluster
/// rules when `results` are omitted at trace time (for `plan_composite_output_dims`), reusing
/// `abi::check_operands_and_grid_against_abi` without fabricating synthetic results.
fn validate_stage4_operands_only_slots(
    smem_limit: u32,
    check_driver_ptx: Option<(u16, u16)>,
    composite_operands: &[TensorDesc],
    inferred_results: &[TensorDesc],
    scratch_tensors: &[Option<TensorDesc>],
    launches: &[Stage4SlotPlan<'_>],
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
        let mut arg_contracts = Vec::with_capacity(stage.args.len());
        for (local_a, &slot) in stage.args.iter().enumerate() {
            let t = if let Some(Some(v)) = stage.arg_views.get(local_a) {
                v
            } else {
                match slot {
                    LaunchSlot::Operand(op_idx) => composite_operands.get(op_idx as usize).ok_or_else(|| {
                        XlaError::Verification(format!(
                            "Stage 4 {composite_name} operand index {op_idx} out of range ({} operands)",
                            composite_operands.len()
                        ))
                    })?,
                    LaunchSlot::Result(res_idx) => inferred_results.get(res_idx as usize).ok_or_else(|| {
                        XlaError::Verification(format!(
                            "Stage 4 {composite_name} input result {res_idx} unavailable without concrete results"
                        ))
                    })?,
                    LaunchSlot::Scratch(comp_s) => scratch_tensors
                        .get(comp_s as usize)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| {
                            XlaError::Verification(format!(
                                "Stage 4 {composite_name} input scratch {comp_s} missing tensor description"
                            ))
                        })?,
                }
            };
            arg_contracts.push(tensor_to_buffer_contract(t, false, composite_name)?);
        }
        check_operands_and_grid_against_abi(abi, &arg_contracts).map_err(|err| {
            XlaError::Verification(format!(
                "Stage 4 {composite_name} launch {li} operand/grid ABI check failed: {err:?}"
            ))
        })?;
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

fn evaluated_launches_timing(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    launch_plans: &[Stage4SlotPlan<'_>],
    evaluated: &[XlaLaunch],
    overrides: &[Option<f64>],
) -> Option<rime_ptx::codegen::cost::LaunchTiming> {
    // Only synthesize a calibrated multi-launch quote when at least one primary launch supplies a
    // real calibrated override (e.g. `stage4_families` attention passes + tiny helper launches).
    // Plans with no specialized cost override (such as standalone `ChunkO`) return `None` rather
    // than wrapping an IO-only analytic estimate as calibrated GBDT timing.
    if !overrides.iter().any(Option::is_some) {
        return None;
    }
    let facts = device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count).ok()?;
    let mut total = 0.0f64;
    for (idx, (stage, ev)) in launch_plans.iter().zip(evaluated).enumerate() {
        if let Some(secs) = overrides.get(idx).copied().flatten().filter(|s| s.is_finite() && *s >= 0.0) {
            for zr in stage.zeroed_scratch_regions {
                total += rime_ptx::codegen::cost::calibrated_zero_fill_seconds(zr.size_bytes, &facts).ok()?;
            }
            total += secs;
            continue;
        }
        let mut clear_bytes: Vec<u64> = stage
            .zeroed_scratch_regions
            .iter()
            .map(|zr| zr.size_bytes)
            .filter(|&b| b > 0)
            .collect();
        for &ret_idx in &stage.formal_abi.zeroed_ret_indices {
            let b = ev.rets.get(usize::from(ret_idx))?.checked_byte_len()?;
            if b > 0 {
                clear_bytes.push(b);
            }
        }
        let mut io_bytes = 0u64;
        for buf in ev.args.iter().chain(&ev.rets) {
            io_bytes = io_bytes.saturating_add(buf.checked_byte_len()?);
        }
        for span in &ev.scratch_spans {
            let touches = u64::from(span.needs_initialized) + u64::from(span.writes_output);
            io_bytes = io_bytes.saturating_add(span.size_bytes.saturating_mul(touches.max(1)));
        }
        let threads = stage
            .formal_abi
            .required_block
            .iter()
            .copied()
            .fold(1u32, u32::saturating_mul)
            .clamp(32, facts.max_threads_per_block);
        let smem = stage.formal_abi.smem_bytes;
        let programs = ev
            .grid_dims
            .iter()
            .fold(1i64, |acc, &d| acc.saturating_mul(i64::from(d.max(1))));
        let resident = rime_ptx::codegen::cost::attention_cta_resident(threads, smem, 0, &facts)
            .min(facts.resident_blocks)
            .max(1);
        let bytes_f = io_bytes as f64;
        let work = rime_facts::work::Work {
            device_bytes: bytes_f,
            l2_bytes: bytes_f,
            shared_bytes: (programs as f64) * f64::from(smem),
            kernels: 1.0,
            ..rime_facts::work::Work::default()
        };
        total += rime_ptx::codegen::cost::calibrated_launch_seconds(
            &facts,
            "rows",
            work,
            (programs, i64::from(resident), threads, smem),
            &clear_bytes,
        )
        .ok()?;
    }
    rime_ptx::codegen::cost::LaunchTiming::calibrated_only(total)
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
    finalize_stage4_plan_launches_with_prices(
        req,
        target_sm,
        output_aliases,
        scratch_buffers,
        launch_plans,
        &[],
        backend_config,
        digest_domain,
        composite_name,
        results_optional,
    )
}

/// [`finalize_stage4_plan_launches`] with optional per-launch cost-model overrides: launches with
/// `Some(seconds)` contribute their specialized quote (plus any `zeroed_scratch_regions` clear),
/// while `None` launches price directly from `validate_stage4_slot_sequence`'s certified [`XlaLaunch`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan_launches_with_prices(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    output_aliases: Vec<OutputAlias>,
    scratch_buffers: Vec<ScratchBufferSpec>,
    launch_plans: &[Stage4LaunchPlan<'_>],
    launch_price_overrides: &[Option<f64>],
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let owned_slots: Vec<(Vec<LaunchSlot>, Vec<LaunchSlot>)> = launch_plans
        .iter()
        .map(|stage| {
            (
                stage.operand_indices.iter().copied().map(LaunchSlot::Operand).collect(),
                stage.result_indices.iter().copied().map(LaunchSlot::Result).collect(),
            )
        })
        .collect();
    let slot_plans: Vec<Stage4SlotPlan<'_>> = launch_plans
        .iter()
        .zip(&owned_slots)
        .map(|(stage, (args, rets))| Stage4SlotPlan {
            formal_abi: stage.formal_abi,
            ptx_version: stage.ptx_version,
            args,
            rets,
            arg_views: &[],
            ret_views: &[],
            scratch_bindings: stage.scratch_bindings,
            free_scalars: stage.free_scalars,
            zeroed_scratch_regions: stage.zeroed_scratch_regions,
        })
        .collect();
    finalize_stage4_plan_slots(
        req,
        target_sm,
        output_aliases,
        scratch_buffers,
        &[],
        &[],
        &slot_plans,
        launch_price_overrides,
        backend_config,
        digest_domain,
        composite_name,
        results_optional,
        false,
    )
}

/// Generalized multi-launch plan finalizer supporting inter-launch `Result` and `Scratch` slot
/// handoffs, sharing the exact same certification and scratch-liveness validator as compile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_stage4_plan_slots(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    output_aliases: Vec<OutputAlias>,
    scratch_buffers: Vec<ScratchBufferSpec>,
    scratch_tensors: &[Option<TensorDesc>],
    inferred_results: &[TensorDesc],
    launch_plans: &[Stage4SlotPlan<'_>],
    launch_price_overrides: &[Option<f64>],
    backend_config: Vec<u8>,
    digest_domain: &[u8],
    composite_name: &str,
    results_optional: bool,
    allow_scratch_tma: bool,
) -> Result<PlanResult, XlaError> {
    if results_optional && req.results.is_empty() {
        if let Err(err) = validate_stage4_operands_only_slots(
            req.target.smem_per_block_optin,
            Some((req.target.driver_ptx_major, req.target.driver_ptx_minor)),
            &req.operands,
            inferred_results,
            scratch_tensors,
            launch_plans,
            composite_name,
        ) {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {composite_name} plan check declined: {err}"
            )));
        }
        let num_results = launch_plans
            .iter()
            .flat_map(|s| s.rets.iter().filter_map(|r| r.as_result()))
            .max()
            .map_or(0, |m| m as usize + 1);
        let output_dims = derive_output_dims_from_slots(
            launch_plans,
            num_results,
            scratch_buffers.len(),
            &req.operands,
        );
        // When results are omitted, never invent unknown output extents: price only if every launch
        // supplies its own operand-determined quote (plus any declared scratch clear).
        let timing = if launch_price_overrides.len() == launch_plans.len()
            && launch_price_overrides.iter().all(|p| p.is_some_and(|s| s.is_finite() && s >= 0.0))
        {
            let facts = device_facts(target_sm, req.target.smem_per_block_optin, req.target.sm_count).ok();
            let priced = facts.as_ref().and_then(|f| rime_ptx::codegen::cost::priced_target(f).ok());
            let mut total = 0.0f64;
            let mut ok = true;
            for (stage, secs) in launch_plans.iter().zip(launch_price_overrides) {
                for zr in stage.zeroed_scratch_regions {
                    match (&facts, &priced) {
                        (Some(f), Some(p)) => total += rime_ptx::codegen::cost::zero_fill_seconds(zr.size_bytes, f, p),
                        _ => ok = false,
                    }
                }
                total += secs.unwrap_or(0.0);
            }
            ok.then(|| rime_ptx::codegen::cost::LaunchTiming::calibrated_only(total)).flatten()
        } else {
            None
        };
        let output_dims_json = Some(crate::plan::output_dims_to_json(&output_dims));
        return Ok(PlanResult {
            outcome: PlanOutcome::Accepted(RegionPlanResponse {
                plan_digest: [0u8; 32],
                custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
                operand_layouts: Vec::new(),
                result_layouts: Vec::new(),
                output_aliases: Vec::new(),
                scratch_buffers: Vec::new(),
                backend_config: Vec::new(),
                output_dims_json,
            }),
            splits: None,
            output_dims: Some(output_dims),
            gemm_launch: None,
            gemm_price: None,
            timing,
        });
    }

    let evaluated = match validate_stage4_slot_sequence(
        target_sm,
        req.target.smem_per_block_optin,
        Some((req.target.driver_ptx_major, req.target.driver_ptx_minor)),
        &req.operands,
        &req.results,
        &output_aliases,
        &scratch_buffers,
        scratch_tensors,
        launch_plans,
        false,
        allow_scratch_tma,
        composite_name,
    ) {
        Ok(evaluated) => evaluated,
        Err(err) => {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {composite_name} plan check declined: {err}"
            )));
        }
    };

    let output_dims = derive_output_dims_from_slots(
        launch_plans,
        req.results.len(),
        scratch_buffers.len(),
        &req.operands,
    );
    let timing = evaluated_launches_timing(req, target_sm, launch_plans, &evaluated, launch_price_overrides);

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

    let output_dims_json = Some(crate::plan::output_dims_to_json(&output_dims));
    Ok(PlanResult {
        outcome: PlanOutcome::Accepted(RegionPlanResponse {
            plan_digest: dw.finalize().0,
            custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
            operand_layouts,
            result_layouts,
            output_aliases,
            scratch_buffers,
            backend_config,
            output_dims_json,
        }),
        output_dims: Some(output_dims),
        splits: None,
        gemm_launch: None,
        gemm_price: None,
        timing,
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

/// Generalized emitted launch stage supporting inter-launch `Result` and `Scratch` slot handoffs.
pub(crate) struct Stage4SlotInput {
    pub(crate) emitted: GeneratedKernel,
    pub(crate) args: Vec<LaunchSlot>,
    pub(crate) rets: Vec<LaunchSlot>,
    pub(crate) arg_views: Vec<Option<TensorDesc>>,
    pub(crate) ret_views: Vec<Option<TensorDesc>>,
    pub(crate) scratch_bindings: Vec<(u32, u64)>,
    pub(crate) free_scalars: Vec<KernelParamBinding>,
    pub(crate) zeroed_scratch_regions: Vec<ScratchZeroRegion>,
    pub(crate) use_pdl: bool,
}

/// Shared multi-launch / scratch Stage 4 compile finalizer (delegates to [`finalize_stage4_compile_slots`]).
pub(crate) fn finalize_stage4_compile_launches(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    scratch_buffers: Vec<ScratchBufferSpec>,
    launch_inputs: Vec<Stage4LaunchInput>,
    composite_name: &str,
) -> Result<CompiledKernel, XlaError> {
    let slot_inputs = launch_inputs
        .into_iter()
        .map(|input| Stage4SlotInput {
            emitted: input.emitted,
            args: input.operand_indices.into_iter().map(LaunchSlot::Operand).collect(),
            rets: input.result_indices.into_iter().map(LaunchSlot::Result).collect(),
            arg_views: Vec::new(),
            ret_views: Vec::new(),
            scratch_bindings: input.scratch_bindings,
            free_scalars: input.free_scalars,
            zeroed_scratch_regions: input.zeroed_scratch_regions,
            use_pdl: input.use_pdl,
        })
        .collect();
    finalize_stage4_compile_slots(
        req,
        target_sm,
        scratch_buffers,
        &[],
        slot_inputs,
        false,
        composite_name,
    )
}

/// Generalized multi-launch Stage 4 compile finalizer enforcing SMEM, PTX version,
/// `FormalKernelAbi` certification, scratch span/alignment/handoff initialization, plan-to-compile
/// scratch agreement, and result coverage across inter-launch `Result` and `Scratch` handoffs.
pub(crate) fn finalize_stage4_compile_slots(
    req: &CompileKernelRequest,
    target_sm: TargetSm,
    scratch_buffers: Vec<ScratchBufferSpec>,
    scratch_tensors: &[Option<TensorDesc>],
    launch_inputs: Vec<Stage4SlotInput>,
    allow_scratch_tma: bool,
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

    let ptx_ceiling = if launch_inputs.iter().any(|i| i.emitted.prefers_mma_throughput) {
        match &req.ptxas_path {
            Some(path) => {
                let (ver, _) = rime_ptx::ptxas::probe_ptxas_version(std::path::Path::new(path))?;
                if rime_ptx::ptxas::ptxas_supports_mma_throughput(ver) {
                    rime_ptx::codegen::ir::PTX_MMA_THROUGHPUT_MIN_VERSION
                } else {
                    (0, 0)
                }
            }
            None => (
                u32::from(req.target.driver_ptx_major),
                u32::from(req.target.driver_ptx_minor),
            ),
        }
    } else {
        (0, 0)
    };
    let launch_inputs: Vec<Stage4SlotInput> = launch_inputs
        .into_iter()
        .map(|mut input| {
            input.emitted = input
                .emitted
                .apply_mma_throughput_if_supported(ptx_ceiling)
                .map_err(XlaError::Verification)?;
            Ok(input)
        })
        .collect::<Result<_, XlaError>>()?;

    let check_driver_ptx = if req.ptxas_path.is_none() {
        Some((req.target.driver_ptx_major, req.target.driver_ptx_minor))
    } else {
        None
    };
    let launch_plans: Vec<Stage4SlotPlan<'_>> = launch_inputs
        .iter()
        .map(|input| Stage4SlotPlan {
            formal_abi: &input.emitted.formal_abi,
            ptx_version: input.emitted.module.ptx_version,
            args: &input.args,
            rets: &input.rets,
            arg_views: &input.arg_views,
            ret_views: &input.ret_views,
            scratch_bindings: &input.scratch_bindings,
            free_scalars: &input.free_scalars,
            zeroed_scratch_regions: &input.zeroed_scratch_regions,
        })
        .collect();
    let evaluated_all = validate_stage4_slot_sequence(
        target_sm,
        req.target.smem_per_block_optin,
        check_driver_ptx,
        &req.operands,
        &req.results,
        &req.output_aliases,
        &scratch_buffers,
        scratch_tensors,
        &launch_plans,
        true,
        allow_scratch_tma,
        composite_name,
    )?;

    for (li, (input, evaluated)) in launch_inputs.iter().zip(&evaluated_all).enumerate() {
        let emitted = &input.emitted;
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
    }
    let assemble_workers = if req.ptxas_path.is_some() && launch_inputs.len() > 1 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(launch_inputs.len())
    } else {
        1
    };
    let assembled = try_map_lpt(
        &launch_inputs,
        assemble_workers,
        |input| input.emitted.ptx_text.len(),
        |input| {
            assemble_or_wrap_ptx(
                input.emitted.ptx_text.clone(),
                target_sm,
                &input.emitted.symbol,
                req,
            )
        },
    )?;

    let mut launches = Vec::with_capacity(launch_inputs.len());
    let mut emitted_list = Vec::with_capacity(launch_inputs.len());
    let mut has_scratch_tma = false;
    for ((input, evaluated), (payload, metrics)) in launch_inputs
        .into_iter()
        .zip(evaluated_all)
        .zip(assembled)
    {
        has_scratch_tma |= evaluated.used_scratch_tma;
        let emitted = input.emitted;
        let block_dims = emitted.formal_abi.required_block;
        let raw_cluster = emitted.formal_abi.required_cluster;
        let cluster_dims = if raw_cluster == [1, 1, 1] {
            [0, 0, 0]
        } else {
            raw_cluster
        };
        let shared_memory_bytes = emitted.formal_abi.smem_bytes;
        let mut zeroed_output_indices = Vec::new();
        let mut zeroed_scratch_regions = input.zeroed_scratch_regions;
        for &local_idx in &emitted.formal_abi.zeroed_ret_indices {
            match input.rets[usize::from(local_idx)] {
                LaunchSlot::Result(r) => zeroed_output_indices.push(r),
                LaunchSlot::Scratch(s) => {
                    let region = ScratchZeroRegion {
                        scratch_index: s,
                        offset_bytes: 0,
                        size_bytes: scratch_buffers[s as usize].size_bytes,
                    };
                    if !zeroed_scratch_regions.contains(&region) {
                        zeroed_scratch_regions.push(region);
                    }
                }
                LaunchSlot::Operand(_) => {}
            }
        }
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
            zeroed_scratch_regions: zeroed_scratch_regions.clone(),
            use_pdl: input.use_pdl,
            metrics,
        });
        emitted_list.push(EmittedKernel {
            kernel: emitted,
            args: evaluated.args,
            rets: evaluated.rets,
            scalars: input.free_scalars,
            operands: input.args,
            results: input.rets,
            scratch: input.scratch_bindings,
            zeroed_scratch: zeroed_scratch_regions,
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
        has_scratch_tma,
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
    use crate::wire::{DeviceTarget, Dtype};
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
            clock_mhz: 1980,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
            ..DeviceTarget::B300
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
            scratch_specs: vec![FormalScratchSpec::new(
                16,
                [ScratchFactor::GridDim(0), ScratchFactor::Fixed(512), ScratchFactor::One, ScratchFactor::One],
                false,
                true,
            )],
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
        let stage = Stage4SlotPlan {
            formal_abi: &abi,
            ptx_version: (8, 0),
            args: &[LaunchSlot::Operand(2), LaunchSlot::Operand(0)],
            rets: &[LaunchSlot::Result(1), LaunchSlot::Result(2)],
            arg_views: &[],
            ret_views: &[],
            scratch_bindings: &[],
            free_scalars: &[],
            zeroed_scratch_regions: &[],
        };
        let operands = vec![
            TensorDesc { dtype: Dtype::F32, dims: vec![4, 8, 16], minor_to_major: Vec::new() },
            TensorDesc { dtype: Dtype::F32, dims: vec![4], minor_to_major: Vec::new() },
            TensorDesc { dtype: Dtype::F32, dims: vec![8, 32], minor_to_major: Vec::new() },
        ];
        let derived = derive_output_dims_from_slots(&[stage], 3, 0, &operands);
        assert_eq!(
            derived,
            vec![
                None, // composite result 0 is not written by this launch -> unknown
                Some(vec![Some(vec![(2, 1)]), None, Some(vec![])]), // local arg 0 -> comp op 2; cycle -> None
                Some(vec![None, Some(vec![(0, 2)])]), // local arg 1 -> comp op 0
            ]
        );
    }

    #[test]
    fn finalize_stage4_compile_gates_mma_throughput_by_driver_ptx_ceiling() {
        let mut preferred = make_scratch_producer_kernel("rime_test_mma_tput", 16);
        preferred.prefers_mma_throughput = true;
        let orig_ver = preferred.module.ptx_version;
        let orig_hash = preferred.formal_abi.ptx_blake3;
        let scratch = vec![ScratchBufferSpec { size_bytes: 512, align_bytes: 16 }];
        let env = encode_scratch_envelope(&scratch, b"MMA_TPUT_GATE").unwrap();

        let compile_one = |driver_ptx: (u16, u16), ptxas_path: Option<String>, scratch_dir: Option<String>| {
            let req = CompileKernelRequest {
                backend_config: env.clone(),
                target: DeviceTarget {
                    driver_ptx_major: driver_ptx.0,
                    driver_ptx_minor: driver_ptx.1,
                    ..b300_target()
                },
                operands: vec![row_of_floats(true)],
                results: vec![row_of_floats(true)],
                output_aliases: Vec::new(),
                ptxas_path,
                scratch_dir,
            };
            finalize_stage4_compile_launches(
                &req,
                TargetSm::Sm103a,
                scratch.clone(),
                vec![Stage4LaunchInput {
                    emitted: preferred.clone(),
                    operand_indices: vec![0],
                    result_indices: vec![0],
                    scratch_bindings: vec![(0, 0)],
                    free_scalars: Vec::new(),
                    zeroed_scratch_regions: Vec::new(),
                    use_pdl: false,
                }],
                "rime.test_mma_tput_gate",
            )
        };

        for (driver_ptx, expect_enabled) in [
            ((0u16, 0u16), false),
            ((8, 8), false),
            ((9, 2), false),
            ((9, 3), true),
            ((9, 4), true),
        ] {
            let compiled = compile_one(driver_ptx, None, None)
                .expect("compile succeeds at driver PTX ceiling");
            let crate::wire::CompiledKernelPayload::Ptx(ref ptx) = compiled.response.launches[0].payload else {
                panic!("expected PTX payload");
            };
            let ek = &compiled.emitted[0].kernel;
            if expect_enabled {
                assert!(ptx.starts_with(".version 9.3\n"), "driver {driver_ptx:?}: {ptx}");
                assert!(ptx.contains("    .pragma \"mma_throughput\";\n"), "driver {driver_ptx:?}");
                assert_eq!(ek.module.ptx_version, (9, 3));
                assert_eq!(ek.plan.ptx_version, (9, 3));
                assert_ne!(ek.formal_abi.ptx_blake3, orig_hash);
            } else {
                assert!(!ptx.contains("mma_throughput"), "driver {driver_ptx:?}: {ptx}");
                assert_eq!(ek.module.ptx_version, orig_ver);
                assert_eq!(ek.formal_abi.ptx_blake3, orig_hash);
            }
        }

        // Mixed driver/assembler ceilings: when `ptxas_path` is provided, the selected assembler's
        // actual version governs PTX 9.3 promotion (so a CUDA 13.4 driver paired with a CUDA 12.9
        // `ptxas` keeps `.version 8.8` without `.pragma "mma_throughput";`, while a CUDA 13.4
        // `ptxas` upgrades even when driver PTX is 8.8 or unspecified).
        #[cfg(all(unix, not(miri)))]
        {
            use std::os::unix::fs::PermissionsExt;
            let tmp = rime_fs::PrivateTempDir::new_in(&std::env::temp_dir(), "rime-mma-ptxas")
                .expect("create temp dir");
            let run_mock_ptxas = |tag: &str, ver_out: &str, driver_ptx: (u16, u16)| {
                let capture = tmp.path().join(format!("{tag}.captured.ptx"));
                let fake_ptxas = tmp.path().join(format!("fake_ptxas_{tag}.sh"));
                let script = format!(
                    "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  printf '{ver_out}'\n  exit 0\nfi\nfor arg in \"$@\"; do\n  case \"$arg\" in *.ptx) cp \"$arg\" '{}' ;; esac\ndone\nexit 1\n",
                    capture.display()
                );
                std::fs::write(&fake_ptxas, script).unwrap();
                std::fs::set_permissions(&fake_ptxas, std::fs::Permissions::from_mode(0o755))
                    .unwrap();
                let res = compile_one(
                    driver_ptx,
                    Some(fake_ptxas.display().to_string()),
                    Some(tmp.path().display().to_string()),
                );
                (res, capture)
            };
            for (tag, ver_out, driver_ptx, expect_promoted) in [
                ("old_ptxas_new_driver", "Cuda compilation tools, release 12.9, V12.9.86\\nBuild test_old\\n", (9u16, 4u16), false),
                ("new_ptxas_old_driver", "Cuda compilation tools, release 13.4, V13.4.92\\nBuild test_new\\n", (8u16, 8u16), true),
                ("new_ptxas_unspec_driver", "Cuda compilation tools, release 13.4, V13.4.92\\nBuild test_unspec\\n", (0u16, 0u16), true),
            ] {
                let (res, capture) = run_mock_ptxas(tag, ver_out, driver_ptx);
                assert!(res.is_err(), "{tag}");
                let captured = std::fs::read_to_string(&capture).expect("captured PTX");
                assert_eq!(captured.starts_with(".version 9.3\n"), expect_promoted, "{tag}: {captured}");
                assert_eq!(captured.contains("    .pragma \"mma_throughput\";\n"), expect_promoted, "{tag}: {captured}");
            }
            // Failed version probe (missing required `Build ...` line) must propagate the error
            // without falling back to plain PTX assembly.
            let (bad_res, bad_capture) = run_mock_ptxas(
                "bad_probe",
                "Cuda compilation tools, release 13.4, V13.4.92\\n",
                (9, 4),
            );
            let err = bad_res.expect_err("unparseable ptxas --version must fail");
            assert!(matches!(err, XlaError::Ptx(_)), "expected XlaError::Ptx, got {err:?}");
            assert!(!bad_capture.exists(), "must abort before invoking assemble_ptx");
        }
    }

    #[test]
    fn try_map_lpt_orders_heaviest_first_and_stops_cleanly_on_error() {
        let empty: Vec<u32> = Vec::new();
        assert_eq!(try_map_lpt(&empty, 4, |&x| x as usize, |&x| Ok::<u32, ()>(x)).unwrap(), empty);

        // Single worker runs exact descending-weight order (stable on ties) while returning outputs
        // in original item order.
        let items = [(0usize, 10usize), (1, 50), (2, 50), (3, 5), (4, 30)];
        let seen = Mutex::new(Vec::new());
        let serial = try_map_lpt(
            &items,
            1,
            |&(_, w)| w,
            |&(id, w)| {
                seen.lock().unwrap().push(id);
                Ok::<usize, &str>(id * 100 + w)
            },
        )
        .unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![1, 2, 4, 0, 3]);
        assert_eq!(serial, vec![10, 150, 250, 305, 430]);

        // Multi-worker preserves original index order and returns the lowest-index error without
        // panicking when early-stop leaves lighter lower-index slots unevaluated.
        let parallel = try_map_lpt(&items, 4, |&(_, w)| w, |&(id, w)| Ok::<usize, &str>(id * 100 + w))
            .unwrap();
        assert_eq!(parallel, serial);

        let err_items = [(0usize, 1usize), (1, 100), (2, 50), (3, 2)];
        for workers in [1usize, 4] {
            let err = try_map_lpt(
                &err_items,
                workers,
                |&(_, w)| w,
                |&(id, _)| match id {
                    0 => Err("err_0"),
                    1 => Err("err_1"),
                    _ => Ok(id),
                },
            )
            .unwrap_err();
            assert_eq!(err, "err_0", "workers={workers}: must return lowest-index error even when heavier item fails first");
        }
        // When the lowest index is heaviest and fails first, higher indices are skipped cleanly.
        let skipped_seen = Mutex::new(Vec::new());
        let skip_items = [(0usize, 100usize), (1, 10), (2, 5)];
        let skip_err = try_map_lpt(
            &skip_items,
            1,
            |&(_, w)| w,
            |&(id, _)| {
                skipped_seen.lock().unwrap().push(id);
                if id == 0 { Err("err_0") } else { Ok(id) }
            },
        )
        .unwrap_err();
        assert_eq!(skip_err, "err_0");
        assert_eq!(*skipped_seen.lock().unwrap(), vec![0]);
    }

    #[test]
    fn launch_slot_handoffs_certify_result_tma_and_gate_scratch_tma() {
        use rime_ptx::codegen::abi::FormalTmaExpectation;
        use rime_ptx::codegen::tma::{TmaDataType, TmaInterleave, TmaOobFill, TmaSwizzle};

        let mat = TensorDesc {
            dtype: Dtype::Bf16,
            dims: vec![64, 64],
            minor_to_major: vec![1, 0],
        };
        let buf = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::Bf16),
            rank: Some(2),
            dims: [
                DimConstraint::EqArgDim { arg: 0, dim: 0 },
                DimConstraint::EqArgDim { arg: 0, dim: 1 },
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ],
            same_dtype_as_arg: None,
        };
        let in_buf = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::Bf16),
            rank: Some(2),
            dims: [
                DimConstraint::Fixed(64),
                DimConstraint::Fixed(64),
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ],
            same_dtype_as_arg: None,
        };
        let prod_abi = FormalKernelAbi {
            param_roles: vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0)],
            scalar_rules: vec![ScalarParamRule::Any; 2],
            tma_expectations: Vec::new(),
            arg_specs: vec![in_buf],
            ret_specs: vec![buf],
            scratch_specs: Vec::new(),
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [128, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1); 3],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: rime_ptx::codegen::abi::BufferStarts {
                args: vec![16],
                rets: vec![16],
                scratches: Vec::new(),
            },
            ptx_blake3: [4; 32],
        };
        let tma_cons_abi = FormalKernelAbi {
            param_roles: vec![FormalParamRole::TmaInput(0), FormalParamRole::TmaOutput(0)],
            scalar_rules: vec![ScalarParamRule::Any; 2],
            tma_expectations: vec![
                FormalTmaExpectation {
                    param_index: 0,
                    rank: 2,
                    data_type: TmaDataType::BFloat16,
                    box_dim: [64, 64, 1, 1, 1],
                    element_stride: [1, 1, 1, 1, 1],
                    swizzle: TmaSwizzle::B128,
                    interleave: TmaInterleave::None,
                    oob_fill: TmaOobFill::Zero,
                },
                FormalTmaExpectation {
                    param_index: 1,
                    rank: 2,
                    data_type: TmaDataType::BFloat16,
                    box_dim: [64, 64, 1, 1, 1],
                    element_stride: [1, 1, 1, 1, 1],
                    swizzle: TmaSwizzle::B128,
                    interleave: TmaInterleave::None,
                    oob_fill: TmaOobFill::Zero,
                },
            ],
            arg_specs: vec![in_buf],
            ret_specs: vec![buf],
            scratch_specs: Vec::new(),
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [128, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1); 3],
            smem_bytes: 0,
            subbyte_fp4: false,
            starts: rime_ptx::codegen::abi::BufferStarts {
                args: vec![16],
                rets: vec![16],
                scratches: Vec::new(),
            },
            ptx_blake3: [5; 32],
        };

        // 1. Launch 0 writes Result(1); Launch 1 reads Result(1) via TmaInput (`is_result: true`)
        // and writes Result(0) via TmaOutput -> valid on XLA ABI v6 AND wire-encodable!
        let ok_plans = [
            Stage4SlotPlan {
                formal_abi: &prod_abi,
                ptx_version: (8, 8),
                args: &[LaunchSlot::Operand(0)],
                rets: &[LaunchSlot::Result(1)],
                arg_views: &[],
                ret_views: &[],
                scratch_bindings: &[],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
            Stage4SlotPlan {
                formal_abi: &tma_cons_abi,
                ptx_version: (8, 8),
                args: &[LaunchSlot::Result(1)],
                rets: &[LaunchSlot::Result(0)],
                arg_views: &[],
                ret_views: &[],
                scratch_bindings: &[],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
        ];
        let eval = validate_stage4_slot_sequence(
            TargetSm::Sm103a,
            232_448,
            Some((8, 8)),
            std::slice::from_ref(&mat),
            &[mat.clone(), mat.clone()],
            &[],
            &[],
            &[],
            &ok_plans,
            true,
            false,
            "rime.test_result_tma",
        )
        .expect("Result-backed TmaInput after producer launch must certify on ABI v6");
        assert!(!eval[1].used_scratch_tma);
        assert_eq!(
            eval[1].arg_bindings,
            vec![KernelArgBinding::Result(1), KernelArgBinding::Result(0)]
        );
        assert_eq!(eval[1].tma_descriptors.len(), 2);
        assert!(eval[1].tma_descriptors[0].is_result && eval[1].tma_descriptors[0].buffer_index == 1);
        assert!(eval[1].tma_descriptors[1].is_result && eval[1].tma_descriptors[1].buffer_index == 0);
        // Transitive OUTPUT_DIMS tracks Result(0) <- Result(1) <- Operand(0).
        let dims = derive_output_dims_from_slots(&ok_plans, 2, 0, std::slice::from_ref(&mat));
        assert_eq!(dims[0], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));
        assert_eq!(dims[1], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));

        // 2. Reversing the launches (reading Result(1) before writing it) must be rejected.
        let reversed = [
            Stage4SlotPlan {
                formal_abi: &tma_cons_abi,
                ptx_version: (8, 8),
                args: &[LaunchSlot::Result(1)],
                rets: &[LaunchSlot::Result(0)],
                arg_views: &[],
                ret_views: &[],
                scratch_bindings: &[],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
            Stage4SlotPlan {
                formal_abi: &prod_abi,
                ptx_version: (8, 8),
                args: &[LaunchSlot::Operand(0)],
                rets: &[LaunchSlot::Result(1)],
                arg_views: &[],
                ret_views: &[],
                scratch_bindings: &[],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
        ];
        assert!(validate_stage4_slot_sequence(
            TargetSm::Sm103a,
            232_448,
            Some((8, 8)),
            std::slice::from_ref(&mat),
            &[mat.clone(), mat.clone()],
            &[],
            &[],
            &[],
            &reversed,
            true,
            false,
            "rime.test_unwritten_result",
        )
        .is_err());

        // 3. Scratch-backed TmaInput: rejected on XLA ABI v6 (`allow_scratch_tma=false`),
        // accepted on standalone (`allow_scratch_tma=true`) with `used_scratch_tma=true`.
        let scratch = vec![ScratchBufferSpec { size_bytes: 64 * 64 * 2, align_bytes: 256 }];
        let scratch_tensors = vec![Some(mat.clone())];
        let scratch_plans = [
            Stage4SlotPlan {
                formal_abi: &prod_abi,
                ptx_version: (8, 8),
                args: &[LaunchSlot::Operand(0)],
                rets: &[LaunchSlot::Scratch(0)],
                arg_views: &[],
                ret_views: &[],
                scratch_bindings: &[],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
            Stage4SlotPlan {
                formal_abi: &tma_cons_abi,
                ptx_version: (8, 8),
                args: &[LaunchSlot::Scratch(0)],
                rets: &[LaunchSlot::Result(0)],
                arg_views: &[],
                ret_views: &[],
                scratch_bindings: &[],
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            },
        ];
        assert!(validate_stage4_slot_sequence(
            TargetSm::Sm103a,
            232_448,
            Some((8, 8)),
            std::slice::from_ref(&mat),
            std::slice::from_ref(&mat),
            &[],
            &scratch,
            &scratch_tensors,
            &scratch_plans,
            true,
            false,
            "rime.test_scratch_tma_v6",
        )
        .is_err());
        let standalone = validate_stage4_slot_sequence(
            TargetSm::Sm103a,
            232_448,
            Some((8, 8)),
            std::slice::from_ref(&mat),
            std::slice::from_ref(&mat),
            &[],
            &scratch,
            &scratch_tensors,
            &scratch_plans,
            true,
            true,
            "rime.test_scratch_tma_standalone",
        )
        .expect("Scratch-backed TmaInput must certify in standalone mode");
        assert!(standalone[1].used_scratch_tma);
        assert_eq!(standalone[1].tma_descriptors.len(), 1);
        assert!(standalone[1].tma_descriptors[0].is_result && standalone[1].tma_descriptors[0].buffer_index == 0);
        let s_dims = derive_output_dims_from_slots(&scratch_plans, 1, 1, std::slice::from_ref(&mat));
        assert_eq!(s_dims[0], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));
    }
}
