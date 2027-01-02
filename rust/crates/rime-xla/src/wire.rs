//! Bounded canonical little-endian binary wire codec for `librime_xla.so`.
//!
//! Every length and count is validated against the remaining encoded byte count before any
//! allocation occurs; kernel-specific rank and parameter limits stay local to each family ABI.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;

use crate::stage4_bridge::{WireCodec, wire_record, wire_variants};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

pub const MAGIC_PLAN_REQ: &[u8; 4] = b"RXPL";
pub const MAGIC_PLAN_RESP: &[u8; 4] = b"RXPR";
pub const MAGIC_COMPILE_REQ: &[u8; 4] = b"RXCK";
pub const MAGIC_COMPILE_RESP: &[u8; 4] = b"RXKR";

/// Maximum scratch buffer alignment permitted by the runtime allocator (`rime_graph::ALIGN`).
pub const MAX_SCRATCH_ALIGN_BYTES: u32 = 256;

/// Distinguishes architecture-accelerated CUDA targets (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`)
/// from base targets (`sm_90`, `sm_100`, `sm_103`, `sm_120`) without silent promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ArchSuffix {
    Base = 0,
    Accelerated = 1,
}

impl ArchSuffix {
    pub const fn from_u8_opt(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Base),
            1 => Some(Self::Accelerated),
            _ => None,
        }
    }

    fn from_u8(tag: u8) -> Result<Self, XlaError> {
        Self::from_u8_opt(tag)
            .ok_or_else(|| XlaError::Wire(format!("unknown ArchSuffix tag {tag}")))
    }
}

/// Hardware target description forwarded from XLA's `se::DeviceDescription`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceTarget {
    pub sm_major: u16,
    pub sm_minor: u16,
    pub arch_suffix: ArchSuffix,
    pub sm_count: u32,
    pub clock_mhz: u32,
    pub smem_per_block_optin: u32,
    pub l2_bytes: u64,
    pub driver_ptx_major: u16,
    pub driver_ptx_minor: u16,
}

impl DeviceTarget {
    /// Canonical Blackwell B300 SXM (`sm_103a`) target for crate unit tests so every module shares
    /// one source of truth instead of duplicating 10-line struct literals.
    #[cfg(test)]
    pub(crate) const B300: Self = Self {
        sm_major: 10,
        sm_minor: 3,
        arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148,
        clock_mhz: 2032,
        smem_per_block_optin: 232_448,
        l2_bytes: 132_120_576,
        driver_ptx_major: 0,
        driver_ptx_minor: 0,
    };

    /// Strictly maps `(sm_major, sm_minor, arch_suffix)` to a known CUDA `TargetSm`.
    ///
    /// Never promotes `Base` to `Accelerated` and never maps an unrecognized SM to a fallback.
    pub const fn to_target_sm(self) -> Option<TargetSm> {
        match (self.sm_major, self.sm_minor, self.arch_suffix) {
            (7, 5, ArchSuffix::Base) => Some(TargetSm::Sm75),
            (8, 0, ArchSuffix::Base) => Some(TargetSm::Sm80),
            (8, 6, ArchSuffix::Base) => Some(TargetSm::Sm86),
            (8, 7, ArchSuffix::Base) => Some(TargetSm::Sm87),
            (8, 9, ArchSuffix::Base) => Some(TargetSm::Sm89),
            (9, 0, ArchSuffix::Base) => Some(TargetSm::Sm90),
            (9, 0, ArchSuffix::Accelerated) => Some(TargetSm::Sm90a),
            (10, 0, ArchSuffix::Base) => Some(TargetSm::Sm100),
            (10, 0, ArchSuffix::Accelerated) => Some(TargetSm::Sm100a),
            (10, 3, ArchSuffix::Base) => Some(TargetSm::Sm103),
            (10, 3, ArchSuffix::Accelerated) => Some(TargetSm::Sm103a),
            (11, 0, ArchSuffix::Base) => Some(TargetSm::Sm110),
            (11, 0, ArchSuffix::Accelerated) => Some(TargetSm::Sm110a),
            (12, 0, ArchSuffix::Base) => Some(TargetSm::Sm120),
            (12, 0, ArchSuffix::Accelerated) => Some(TargetSm::Sm120a),
            (12, 1, ArchSuffix::Base) => Some(TargetSm::Sm121),
            (12, 1, ArchSuffix::Accelerated) => Some(TargetSm::Sm121a),
            _ => None,
        }
    }
}

/// Canonical HLO / StableHLO scalar element dtype tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Dtype {
    Bf16 = 1,
    F16 = 2,
    F32 = 3,
    F64 = 4,
    F8E4M3Fn = 5,
    F8E5M2 = 6,
    S32 = 7,
    U32 = 8,
    S64 = 9,
    U64 = 10,
    Pred = 11,
    U8 = 12,
    S8 = 13,
    F8E8M0Fnu = 14,
    F4E2M1Fn = 15,
}

impl Dtype {
    pub const fn from_u8_opt(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Bf16),
            2 => Some(Self::F16),
            3 => Some(Self::F32),
            4 => Some(Self::F64),
            5 => Some(Self::F8E4M3Fn),
            6 => Some(Self::F8E5M2),
            7 => Some(Self::S32),
            8 => Some(Self::U32),
            9 => Some(Self::S64),
            10 => Some(Self::U64),
            11 => Some(Self::Pred),
            12 => Some(Self::U8),
            13 => Some(Self::S8),
            14 => Some(Self::F8E8M0Fnu),
            15 => Some(Self::F4E2M1Fn),
            _ => None,
        }
    }

    fn from_u8(tag: u8) -> Result<Self, XlaError> {
        Self::from_u8_opt(tag).ok_or_else(|| XlaError::Wire(format!("unknown Dtype tag {tag}")))
    }

    pub const fn byte_width(self) -> usize {
        match self {
            Self::F8E4M3Fn
            | Self::F8E5M2
            | Self::Pred
            | Self::U8
            | Self::S8
            | Self::F8E8M0Fnu
            | Self::F4E2M1Fn => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::S32 | Self::U32 => 4,
            Self::F64 | Self::S64 | Self::U64 => 8,
        }
    }

    /// Canonical lowercase wire dtype tag shared across Rust, Python, and Dew.
    pub const fn wire_tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F8E4M3Fn => "f8e4m3fn",
            Self::F8E5M2 => "f8e5m2",
            Self::S32 => "s32",
            Self::U32 => "u32",
            Self::S64 => "s64",
            Self::U64 => "u64",
            Self::Pred => "pred",
            Self::U8 => "u8",
            Self::S8 => "s8",
            Self::F8E8M0Fnu => "f8e8m0fnu",
            Self::F4E2M1Fn => "f4e2m1fn",
        }
    }

    /// Parses canonical wire dtype tags and standard JAX/NumPy dtype aliases.
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "f16" | "float16" => Some(Self::F16),
            "f32" | "float32" => Some(Self::F32),
            "f64" | "float64" => Some(Self::F64),
            "f8e4m3" | "f8e4m3fn" | "f8_e4m3fn" | "float8_e4m3fn" => Some(Self::F8E4M3Fn),
            "f8e5m2" | "f8_e5m2" | "float8_e5m2" => Some(Self::F8E5M2),
            "s32" | "i32" | "int32" => Some(Self::S32),
            "u32" | "uint32" => Some(Self::U32),
            "s64" | "i64" | "int64" => Some(Self::S64),
            "u64" | "uint64" => Some(Self::U64),
            "pred" | "bool" => Some(Self::Pred),
            "u8" | "uint8" => Some(Self::U8),
            "s8" | "i8" | "int8" => Some(Self::S8),
            "f8e8m0" | "f8e8m0fnu" | "f8_e8m0fnu" | "float8_e8m0fnu" => Some(Self::F8E8M0Fnu),
            "f4e2m1" | "f4e2m1fn" | "f4_e2m1fn" | "float4_e2m1fn" => Some(Self::F4E2M1Fn),
            _ => None,
        }
    }
}

fn slice_contains_prefix(minor_to_major: &[u32], end: usize, axis: u32) -> bool {
    let mut j = 0usize;
    while j < end {
        if minor_to_major[j] == axis {
            return true;
        }
        j += 1;
    }
    false
}

/// Validates that `minor_to_major` is a permutation of `0..rank`.
pub fn is_valid_minor_to_major(rank: usize, minor_to_major: &[u32]) -> bool {
    if minor_to_major.len() != rank {
        return false;
    }
    let mut i = 0usize;
    while i < minor_to_major.len() {
        let axis = minor_to_major[i];
        let idx = axis as usize;
        if idx >= rank || slice_contains_prefix(minor_to_major, i, axis) {
            return false;
        }
        i += 1;
    }
    true
}

/// Tensor shape and optional XLA `minor_to_major` layout permutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    pub dtype: Dtype,
    pub dims: Vec<u64>,
    /// Empty when unassigned (before `LayoutAssignment`); otherwise a permutation of `0..dims.len()`.
    pub minor_to_major: Vec<u32>,
}

/// The same typed attributes cross the fusion and lowering boundaries.
pub use rime_fusion::ir::AttrVal as AttrValue;

/// Request from XLA's HLO pass to plan lowering of one `stablehlo.composite`.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionPlanRequest {
    pub composite_name: String,
    pub composite_version: u32,
    pub target: DeviceTarget,
    pub operands: Vec<TensorDesc>,
    pub results: Vec<TensorDesc>,
    pub attrs: Vec<(String, AttrValue)>,
    pub has_inplace_accumulator: bool,
}

/// XLA `output_to_operand_aliasing` entry (`result_index` aliases `operand_index` in place).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutputAlias {
    pub result_index: u32,
    pub operand_index: u32,
}

/// Temporary device scratch buffer declared by Rime at plan time and allocated by XLA
/// `BufferAssignment` before thunk emission (zero runtime `cuMemAlloc`, full CUDA Graph support).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScratchBufferSpec {
    pub size_bytes: u64,
    pub align_bytes: u32,
}

impl ScratchBufferSpec {
    pub fn validate(&self) -> Result<(), XlaError> {
        if self.size_bytes == 0 {
            return Err(XlaError::Wire(
                "ScratchBufferSpec size_bytes must be positive".into(),
            ));
        }
        if !self.align_bytes.is_power_of_two() || self.align_bytes > MAX_SCRATCH_ALIGN_BYTES {
            return Err(XlaError::Wire(format!(
                "ScratchBufferSpec align_bytes={} must be a power of two in [1, {MAX_SCRATCH_ALIGN_BYTES}]",
                self.align_bytes
            )));
        }
        Ok(())
    }
}

/// Byte sub-region inside a declared scratch buffer that XLA must zero before launching a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScratchZeroRegion {
    pub scratch_index: u32,
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

impl ScratchZeroRegion {
    pub fn validate(&self, scratch_buffers: &[ScratchBufferSpec]) -> Result<(), XlaError> {
        let Some(buf) = scratch_buffers.get(self.scratch_index as usize) else {
            return Err(XlaError::Wire(format!(
                "ScratchZeroRegion scratch_index {} out of range ({} scratch buffers)",
                self.scratch_index,
                scratch_buffers.len()
            )));
        };
        if self.size_bytes == 0 {
            return Err(XlaError::Wire(
                "ScratchZeroRegion size_bytes must be positive".into(),
            ));
        }
        let Some(end) = self.offset_bytes.checked_add(self.size_bytes) else {
            return Err(XlaError::Wire("ScratchZeroRegion offset + size overflow".into()));
        };
        if end > buf.size_bytes {
            return Err(XlaError::Wire(format!(
                "ScratchZeroRegion [{}..{end}) exceeds scratch[{}] size {}",
                self.offset_bytes, self.scratch_index, buf.size_bytes
            )));
        }
        Ok(())
    }
}

/// Response returned to XLA's HLO pass when a composite is accepted for lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionPlanResponse {
    pub plan_digest: [u8; 32],
    pub custom_call_target: String,
    pub operand_layouts: Vec<Vec<u32>>,
    pub result_layouts: Vec<Vec<u32>>,
    pub output_aliases: Vec<OutputAlias>,
    pub scratch_buffers: Vec<ScratchBufferSpec>,
    pub backend_config: Vec<u8>,
    /// Compact JSON matching Dew's `dew_output_dims` frontend attribute (`plan::output_dims_to_json`).
    pub output_dims_json: Option<String>,
}

/// Request from XLA's native `"__rime$kernel"` handler after `LayoutAssignment` and
/// `BufferAssignment`, carrying finalized tensor descriptors and confirmed buffer aliases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileKernelRequest {
    pub backend_config: Vec<u8>,
    pub target: DeviceTarget,
    pub operands: Vec<TensorDesc>,
    pub results: Vec<TensorDesc>,
    pub output_aliases: Vec<OutputAlias>,
    pub ptxas_path: Option<String>,
    pub scratch_dir: Option<String>,
}

/// Ordered argument binding passed to `xla::gpu::CustomKernelThunk` via `se::KernelArgsPackingSpec`:
/// either a device buffer relocation (`Operand`/`Result`/`Scratch`) or a typed scalar immediate (`Scalar*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelArgBinding {
    Operand(u32),
    Result(u32),
    ScalarU32(u32),
    ScalarU64(u64),
    ScalarF32Bits(u32),
    ScalarF64Bits(u64),
    Scratch { index: u32, byte_offset: u64 },
}

/// Compiled device code payload emitted for `xla::gpu::CustomKernelThunk`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompiledKernelPayload {
    Ptx(String),
    Cubin(Vec<u8>),
}

/// Hardware resource metrics reported ONLY when assembled into a real CUBIN via `ptxas`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelMetrics {
    pub registers: u32,
    pub frame_bytes: u32,
}

/// One kernel launch inside an ordered multi-launch [`CompileKernelResponse`] sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelLaunchSpec {
    pub entry_symbol: String,
    pub payload: CompiledKernelPayload,
    pub grid_dims: [u32; 3],
    pub block_dims: [u32; 3],
    pub cluster_dims: [u32; 3],
    pub shared_memory_bytes: u32,
    pub arg_bindings: Vec<KernelArgBinding>,
    pub tma_descriptors: Vec<TmaDescriptorBinding>,
    pub zeroed_output_indices: Vec<u32>,
    pub zeroed_scratch_regions: Vec<ScratchZeroRegion>,
    pub use_pdl: bool,
    /// `Some(metrics)` for assembled CUBIN payloads; `None` for PTX-only compilation.
    pub metrics: Option<KernelMetrics>,
}

/// Response returned to XLA's native `"__rime$kernel"` thunk-folding handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileKernelResponse {
    pub kernel_digest: [u8; 32],
    pub scratch_buffers: Vec<ScratchBufferSpec>,
    pub launches: Vec<KernelLaunchSpec>,
}

fn encode_u32_len(len: usize, label: &'static str) -> Result<u32, XlaError> {
    u32::try_from(len).map_err(|_| XlaError::Wire(format!("{label} count exceeds u32")))
}

fn validate_layout_field(
    layout: &[u32],
    allow_empty: bool,
    expected_rank: Option<usize>,
    label: &'static str,
) -> Result<(), XlaError> {
    if layout.is_empty() {
        if allow_empty || expected_rank == Some(0) {
            return Ok(());
        }
        return Err(XlaError::Wire(format!(
            "{label} requires a non-empty finalized layout"
        )));
    }
    if let Some(rank) = expected_rank
        && layout.len() != rank
    {
        return Err(XlaError::Wire(format!(
            "{label} len {} does not match tensor rank {rank}",
            layout.len()
        )));
    }
    if !is_valid_minor_to_major(layout.len(), layout) {
        return Err(XlaError::Wire(format!(
            "invalid {label} minor_to_major permutation: {layout:?}"
        )));
    }
    Ok(())
}

pub(crate) fn encode_frame<T: WireCodec>(magic: &[u8; 4], message: &T) -> Result<Vec<u8>, XlaError> {
    let mut out = Vec::new();
    out.extend_from_slice(magic);
    out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
    message.wire_encode(&mut out)?;
    Ok(out)
}

pub(crate) fn decode_frame<T: WireCodec>(magic: &[u8; 4], bytes: &[u8]) -> Result<T, XlaError> {
    let mut cur = WireReader::frame(bytes, magic, std::any::type_name::<T>())?;
    let message = cur.read_wire()?;
    cur.finish()?;
    Ok(message)
}

pub(crate) struct WireReader<'a> {
    pub(crate) label: &'static str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    pub(crate) fn frame(bytes: &'a [u8], expected_magic: &[u8; 4], label: &'static str) -> Result<Self, XlaError> {
        let mut reader = Self { bytes, pos: 0, label };
        let magic = reader.read_exact::<4>()?;
        if &magic != expected_magic {
            return Err(XlaError::Wire(format!(
                "magic mismatch: expected {expected_magic:?}, got {magic:?}"
            )));
        }
        let version = reader.read_u32()?;
        if version != RIME_XLA_ABI_VERSION {
            return Err(XlaError::Wire(format!(
                "ABI version mismatch: expected {RIME_XLA_ABI_VERSION}, got {version}"
            )));
        }
        Ok(reader)
    }

    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub(crate) fn finish(self) -> Result<(), XlaError> {
        if self.pos != self.bytes.len() {
            return Err(XlaError::Wire(format!(
                "{} trailing unparsed bytes",
                self.bytes.len() - self.pos
            )));
        }
        Ok(())
    }

    pub(crate) fn read_slice(&mut self, n: usize) -> Result<&'a [u8], XlaError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| XlaError::Wire("cursor overflow".into()))?;
        if end > self.bytes.len() {
            return Err(XlaError::Wire(format!(
                "unexpected EOF: needed {n} bytes, only {} remaining",
                self.remaining()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], XlaError> {
        let slice = self.read_slice(N)?;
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
            other => Err(XlaError::Wire(format!("invalid boolean byte {other}"))),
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

    pub(crate) fn read_i64(&mut self) -> Result<i64, XlaError> {
        Ok(i64::from_le_bytes(self.read_exact::<8>()?))
    }

    pub(crate) fn read_f64(&mut self) -> Result<f64, XlaError> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    /// Reads a `u32` count bounded strictly by remaining frame bytes (`count * min_item_bytes <=
    /// self.remaining()`), with no static ceiling that could reject valid high-rank or large
    /// computations; kernel-specific rank/arity constraints stay local to each planner.
    pub(crate) fn read_remaining_bounded_count(
        &mut self,
        min_item_bytes: usize,
        label: &'static str,
    ) -> Result<usize, XlaError> {
        let count = self.read_u32()? as usize;
        let min_needed = count
            .checked_mul(min_item_bytes)
            .ok_or_else(|| XlaError::Wire(format!("{label} byte-size overflow")))?;
        if min_needed > self.remaining() {
            return Err(XlaError::Wire(format!(
                "{label} count {count} needs at least {min_needed} bytes, only {} remaining",
                self.remaining()
            )));
        }
        Ok(count)
    }

    pub(crate) fn read_str(&mut self, label: &'static str) -> Result<String, XlaError> {
        let len = self.read_remaining_bounded_count(1, label)?;
        let raw = self.read_slice(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| XlaError::Wire(format!("{label} is not valid UTF-8")))
    }

}

macro_rules! tagged {
    ($ty:ty) => {
        impl WireCodec for $ty {
            fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
                out.push(*self as u8);
                Ok(())
            }

            fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> {
                Self::from_u8(cur.read_u8()?)
            }
        }
    };
}
tagged!(ArchSuffix);
tagged!(Dtype);
wire_record!(DeviceTarget {
    sm_major, sm_minor, arch_suffix, sm_count, clock_mhz, smem_per_block_optin,
    l2_bytes, driver_ptx_major, driver_ptx_minor,
});
wire_record!(TensorDesc { dtype, dims, minor_to_major });
wire_record!(RegionPlanRequest {
    composite_name, composite_version, target, has_inplace_accumulator, operands, results, attrs,
});
wire_record!(CompileKernelRequest {
    backend_config, target, operands, results, output_aliases, ptxas_path, scratch_dir,
});

impl WireCodec for (String, AttrValue) {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        self.0.wire_encode(out)?;
        self.1.wire_encode(out)
    }
    fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> {
        Ok((cur.read_wire()?, cur.read_wire()?))
    }
}

fn validate_signature(operands: &[TensorDesc], results: &[TensorDesc], assigned: bool) -> Result<(), XlaError> {
    for t in operands.iter().chain(results) {
        validate_layout_field(&t.minor_to_major, !assigned, Some(t.dims.len()), "layout")?;
    }
    Ok(())
}

impl RegionPlanRequest {
    fn validate(&self) -> Result<(), XlaError> {
        validate_signature(&self.operands, &self.results, false)
    }
}

impl RegionPlanResponse {
    fn validate(&self) -> Result<(), XlaError> {
        for layout in self.operand_layouts.iter().chain(&self.result_layouts) {
            validate_layout_field(layout, true, None, "layout")?;
        }
        for spec in &self.scratch_buffers { spec.validate()?; }
        Ok(())
    }
}

/// Pointer-free TMA tensor map descriptor bound to one operand or result buffer in
/// `KernelLaunchSpec`, matching `stream_executor::gpu::TmaDescriptor::Create(...)` 1:1.
/// `data_type` carries the exact CUDA `CUtensorMapDataType` discriminant (`0..=12`, matching
/// `rime_ptx::codegen::tma::TmaDataType as u8`) so typed TMA reductions such as FP32 `BULK` add
/// encode `CU_TENSOR_MAP_DATA_TYPE_FLOAT32` rather than `UINT32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TmaDescriptorBinding {
    pub is_result: bool,
    pub buffer_index: u32,
    pub rank: u8,
    pub element_byte_width: u8,
    pub data_type: u8,
    pub global_dims: [u64; 5],
    pub global_strides: [u64; 4],
    pub box_dims: [u32; 5],
    pub element_strides: [u32; 5],
    pub interleave: u8,
    pub swizzle: u8,
    pub l2_promotion: u8,
    pub float_oob_fill: u8,
}

/// Element byte width for a CUDA `CUtensorMapDataType` discriminant (`0..=12`).
pub const fn tma_data_type_element_bytes(data_type: u8) -> Option<u8> {
    match data_type {
        0 => Some(1),                         // Uint8
        1 | 6 | 9 => Some(2),                 // Uint16, Float16, BFloat16
        2 | 3 | 7 | 10 | 11 | 12 => Some(4),  // Uint32, Int32, Float32, Float32Ftz, TFloat32, TFloat32Ftz
        4 | 5 | 8 => Some(8),                 // Uint64, Int64, Float64
        _ => None,
    }
}

impl TmaDescriptorBinding {
    pub fn validate(&self) -> Result<(), XlaError> {
        let rank = usize::from(self.rank);
        if !(1..=5).contains(&rank) {
            return Err(XlaError::Wire(format!(
                "TMA rank {} outside [1, 5]",
                self.rank
            )));
        }
        if !matches!(self.element_byte_width, 1 | 2 | 4 | 8) {
            return Err(XlaError::Wire(format!(
                "TMA element_byte_width {} not in {{1, 2, 4, 8}}",
                self.element_byte_width
            )));
        }
        match tma_data_type_element_bytes(self.data_type) {
            Some(expected) if expected == self.element_byte_width => {}
            Some(expected) => {
                return Err(XlaError::Wire(format!(
                    "TMA data_type {} requires element_byte_width {expected}, got {}",
                    self.data_type, self.element_byte_width
                )));
            }
            None => {
                return Err(XlaError::Wire(format!(
                    "unknown TMA data_type tag {}",
                    self.data_type
                )));
            }
        }
        if self.interleave > 2 {
            return Err(XlaError::Wire(format!(
                "unknown TMA interleave tag {}",
                self.interleave
            )));
        }
        if self.interleave != 0 && rank < 3 {
            return Err(XlaError::Wire(
                "TMA interleave requires rank >= 3".into(),
            ));
        }
        if self.swizzle > 3 {
            return Err(XlaError::Wire(format!(
                "unknown TMA swizzle tag {}",
                self.swizzle
            )));
        }
        if self.l2_promotion > 3 {
            return Err(XlaError::Wire(format!(
                "unknown TMA l2_promotion tag {}",
                self.l2_promotion
            )));
        }
        if self.float_oob_fill > 1 {
            return Err(XlaError::Wire(format!(
                "unknown TMA float_oob_fill tag {}",
                self.float_oob_fill
            )));
        }
        const MAX_GLOBAL_DIM: u64 = 1u64 << 32;
        const MAX_GLOBAL_STRIDE: u64 = 1u64 << 40;
        for i in 0..5 {
            if i < rank {
                if self.global_dims[i] == 0 || self.global_dims[i] > MAX_GLOBAL_DIM {
                    return Err(XlaError::Wire(format!(
                        "TMA global_dims[{i}]={} outside [1, 2^32]",
                        self.global_dims[i]
                    )));
                }
                if self.box_dims[i] == 0 || self.box_dims[i] > 256 {
                    return Err(XlaError::Wire(format!(
                        "TMA box_dims[{i}]={} outside [1, 256]",
                        self.box_dims[i]
                    )));
                }
                if self.element_strides[i] == 0 || self.element_strides[i] > 8 {
                    return Err(XlaError::Wire(format!(
                        "TMA element_strides[{i}]={} outside [1, 8]",
                        self.element_strides[i]
                    )));
                }
            } else if self.global_dims[i] != 0
                || self.box_dims[i] != 0
                || self.element_strides[i] != 0
            {
                return Err(XlaError::Wire(format!(
                    "non-zero unused TMA dim slot {i} for rank {rank}"
                )));
            }
        }
        if self.element_strides[0] != 1 {
            return Err(XlaError::Wire(format!(
                "TMA element_strides[0]={} must be 1",
                self.element_strides[0]
            )));
        }
        for i in 0..4 {
            if i + 1 < rank {
                let s = self.global_strides[i];
                if s == 0 || !s.is_multiple_of(16) || s >= MAX_GLOBAL_STRIDE {
                    return Err(XlaError::Wire(format!(
                        "TMA global_strides[{i}]={s} must be nonzero 16B-aligned < 2^40"
                    )));
                }
                if self.interleave == 2 && !s.is_multiple_of(32) {
                    return Err(XlaError::Wire(format!(
                        "TMA global_strides[{i}]={s} must be 32B-aligned for 32B interleave"
                    )));
                }
                if i > 0 && !s.is_multiple_of(self.global_strides[i - 1]) {
                    return Err(XlaError::Wire(format!(
                        "TMA global_strides[{i}]={s} must be a multiple of global_strides[{}]={}",
                        i - 1,
                        self.global_strides[i - 1]
                    )));
                }
                if s < self.global_dims[i] {
                    return Err(XlaError::Wire(format!(
                        "TMA global_strides[{i}]={s} must be >= global_dims[{i}]={}",
                        self.global_dims[i]
                    )));
                }
            } else if self.global_strides[i] != 0 {
                return Err(XlaError::Wire(format!(
                    "non-zero unused TMA stride slot {i} for rank {rank}"
                )));
            }
        }
        let inner_box_bytes = self.box_dims[0] * u32::from(self.element_byte_width);
        if self.interleave == 0 {
            if !inner_box_bytes.is_multiple_of(16) {
                return Err(XlaError::Wire(format!(
                    "TMA box_dims[0]*element_byte_width ({inner_box_bytes}) must be a multiple of 16 when interleave is None"
                )));
            }
            let max_swz = match self.swizzle {
                1 => Some(32u32),
                2 => Some(64u32),
                3 => Some(128u32),
                _ => None,
            };
            if let Some(cap) = max_swz
                && inner_box_bytes > cap
            {
                return Err(XlaError::Wire(format!(
                    "TMA box_dims[0]*element_byte_width ({inner_box_bytes}) exceeds swizzle cap {cap}"
                )));
            }
        } else if self.interleave == 2 && self.swizzle != 1 {
            return Err(XlaError::Wire(
                "TMA 32B interleave requires 32B swizzle".into(),
            ));
        }
        Ok(())
    }
}

impl CompileKernelRequest {
    fn validate(&self) -> Result<(), XlaError> {
        validate_signature(&self.operands, &self.results, true)
    }
}

fn validate_launch_binding_scratch(
    binding: KernelArgBinding,
    scratch_buffers: &[ScratchBufferSpec],
) -> Result<(), XlaError> {
    if let KernelArgBinding::Scratch { index, byte_offset } = binding {
        let Some(buf) = scratch_buffers.get(index as usize) else {
            return Err(XlaError::Wire(format!(
                "KernelArgBinding::Scratch index {index} out of range ({} scratch buffers)",
                scratch_buffers.len()
            )));
        };
        if byte_offset >= buf.size_bytes {
            return Err(XlaError::Wire(format!(
                "KernelArgBinding::Scratch byte_offset {byte_offset} >= scratch[{index}] size {}",
                buf.size_bytes
            )));
        }
    }
    Ok(())
}

fn validate_tma_against_launch(
    desc: &TmaDescriptorBinding,
    prior: &[TmaDescriptorBinding],
    arg_bindings: &[KernelArgBinding],
) -> Result<(), XlaError> {
    desc.validate()?;
    let bound = arg_bindings.iter().any(|b| match *b {
        KernelArgBinding::Operand(idx) => !desc.is_result && idx == desc.buffer_index,
        KernelArgBinding::Result(idx) => desc.is_result && idx == desc.buffer_index,
        _ => false,
    });
    if !bound {
        return Err(XlaError::Wire(format!(
            "TMA descriptor (is_result={}, buffer_index={}) does not match any arg_binding",
            desc.is_result, desc.buffer_index
        )));
    }
    if prior
        .iter()
        .any(|prev| prev.is_result == desc.is_result && prev.buffer_index == desc.buffer_index)
    {
        return Err(XlaError::Wire(format!(
            "duplicate TMA descriptor for (is_result={}, buffer_index={})",
            desc.is_result, desc.buffer_index
        )));
    }
    Ok(())
}

wire_record!(OutputAlias { result_index, operand_index });
wire_record!(ScratchBufferSpec { size_bytes, align_bytes });
wire_record!(ScratchZeroRegion { scratch_index, offset_bytes, size_bytes });
wire_record!(KernelMetrics { registers, frame_bytes });
wire_variants!(KernelArgBinding {
    0 => Operand(index), 1 => Result(index), 2 => ScalarU32(value), 3 => ScalarU64(value),
    4 => ScalarF32Bits(bits), 5 => ScalarF64Bits(bits), 6 => Scratch { index, byte_offset },
});
wire_variants!(CompiledKernelPayload { 0 => Ptx(text), 1 => Cubin(image) });
wire_variants!(AttrValue { 0 => Bool(b), 1 => I64(i), 2 => F64(f), 3 => Str(s), 4 => I64List(values) });
wire_record!(KernelLaunchSpec {
    entry_symbol, payload, grid_dims, block_dims, cluster_dims, shared_memory_bytes, arg_bindings,
    tma_descriptors, zeroed_output_indices, zeroed_scratch_regions, use_pdl, metrics,
});
wire_record!(CompileKernelResponse { kernel_digest, scratch_buffers, launches });
wire_record!(RegionPlanResponse {
    plan_digest, custom_call_target, operand_layouts, result_layouts, output_aliases,
    scratch_buffers, backend_config, output_dims_json,
});

impl WireCodec for i64 {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> { cur.read_i64() }
}

impl WireCodec for f64 {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> { self.to_bits().wire_encode(out) }
    fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> { cur.read_f64() }
}

impl WireCodec for String {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        encode_u32_len(self.len(), "string")?.wire_encode(out)?;
        out.extend_from_slice(self.as_bytes());
        Ok(())
    }
    fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> { cur.read_str("string") }
}

impl<T: WireCodec + Copy + Default, const N: usize> WireCodec for [T; N] {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> { T::write_slice(self, out) }
    fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> {
        let mut array = [T::default(); N];
        for x in &mut array { *x = cur.read_wire()?; }
        Ok(array)
    }
}

impl WireCodec for TmaDescriptorBinding {
    fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
        let rank = usize::from(self.rank);
        self.is_result.wire_encode(out)?;
        self.buffer_index.wire_encode(out)?;
        out.extend([self.rank, self.element_byte_width, self.data_type]);
        u64::write_slice(&self.global_dims[..rank], out)?;
        u64::write_slice(&self.global_strides[..rank - 1], out)?;
        u32::write_slice(&self.box_dims[..rank], out)?;
        u32::write_slice(&self.element_strides[..rank], out)?;
        out.extend([self.interleave, self.swizzle, self.l2_promotion, self.float_oob_fill]);
        Ok(())
    }

    fn wire_decode(cur: &mut WireReader<'_>) -> Result<Self, XlaError> {
        let is_result = cur.read_bool()?;
        let buffer_index = cur.read_u32()?;
        let [rank, element_byte_width, data_type] = cur.read_exact()?;
        let n = usize::from(rank);
        let mut global_dims = [0; 5];
        if n == 0 || n > global_dims.len() { return Err(XlaError::Wire(format!("invalid TMA rank {rank}"))); }
        let mut global_strides = [0; 4];
        let mut box_dims = [0; 5];
        let mut element_strides = [0; 5];
        for d in &mut global_dims[..n] { *d = cur.read_u64()?; }
        for s in &mut global_strides[..n - 1] { *s = cur.read_u64()?; }
        for b in &mut box_dims[..n] { *b = cur.read_u32()?; }
        for e in &mut element_strides[..n] { *e = cur.read_u32()?; }
        let [interleave, swizzle, l2_promotion, float_oob_fill] = cur.read_exact()?;
        Ok(Self {
            is_result, buffer_index, rank, element_byte_width, data_type, global_dims, global_strides,
            box_dims, element_strides, interleave, swizzle, l2_promotion, float_oob_fill,
        })
    }
}

impl CompileKernelResponse {
    fn validate(&self) -> Result<(), XlaError> {
        if self.launches.is_empty() { return Err(XlaError::Wire("no launches".into())); }
        for spec in &self.scratch_buffers { spec.validate()?; }
        for launch in &self.launches {
            for &arg in &launch.arg_bindings { validate_launch_binding_scratch(arg, &self.scratch_buffers)?; }
            for (i, desc) in launch.tma_descriptors.iter().enumerate() {
                validate_tma_against_launch(desc, &launch.tma_descriptors[..i], &launch.arg_bindings)?;
            }
            let mut unique = std::collections::BTreeSet::new();
            for &index in &launch.zeroed_output_indices {
                if !unique.insert(index) {
                    return Err(XlaError::Wire(format!("duplicate zeroed output {index}")));
                }
            }
            for region in &launch.zeroed_scratch_regions { region.validate(&self.scratch_buffers)?; }
        }
        Ok(())
    }
}

/// Requests and responses enforce identical contracts in both directions.
macro_rules! frame {
    ($name:ty, $magic:ident) => {
        impl $name {
            pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
                self.validate()?;
                encode_frame($magic, self)
            }
            pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
                let result: Self = decode_frame($magic, bytes)?;
                result.validate()?;
                Ok(result)
            }
        }
    };
}
frame!(RegionPlanRequest, MAGIC_PLAN_REQ);
frame!(RegionPlanResponse, MAGIC_PLAN_RESP);
frame!(CompileKernelRequest, MAGIC_COMPILE_REQ);
frame!(CompileKernelResponse, MAGIC_COMPILE_RESP);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_derives_bounds_from_remaining_bytes_and_validates_layouts() {
        let target = DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 160,
            clock_mhz: 2032,
            smem_per_block_optin: 232_448,
            l2_bytes: 132_120_576,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
        };
        // High-rank tensors (> 16), long strings (> 64 KiB), large attr lists (> 256), and
        // > 256 attributes must all roundtrip without arbitrary static ceilings.
        let rank20_layout: Vec<u32> = (0..20).rev().collect();
        let big_req = RegionPlanRequest {
            composite_name: "rime.gemm".into(),
            composite_version: 1,
            target,
            operands: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![1; 20],
                minor_to_major: rank20_layout,
            }],
            results: Vec::new(),
            attrs: {
                let mut attrs = vec![
                    ("xs".into(), AttrValue::I64List((0..300).collect())),
                    ("long".into(), AttrValue::Str("a".repeat(70_000))),
                ];
                for i in 0..270 {
                    attrs.push((format!("k{i}"), AttrValue::I64(i)));
                }
                attrs
            },
            has_inplace_accumulator: false,
        };
        let encoded_big = big_req.encode().expect("large wire frame encodes");
        let decoded_big = RegionPlanRequest::decode(&encoded_big).expect("large wire frame decodes");
        assert_eq!(decoded_big, big_req);

        // A truncated/forged count exceeding remaining bytes must fail cleanly before allocation.
        let mut forged = encoded_big[..12].to_vec();
        forged.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(RegionPlanRequest::decode(&forged).is_err());

        // Duplicate axis in a high-rank permutation is still rejected cleanly.
        let mut dup_rank20: Vec<u32> = (0..20).collect();
        dup_rank20[19] = 3;
        assert!(!is_valid_minor_to_major(20, &dup_rank20));

        let empty_finalized = CompileKernelRequest {
            backend_config: b"RXG4test".to_vec(),
            target,
            operands: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![16, 16],
                minor_to_major: Vec::new(),
            }],
            results: Vec::new(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(empty_finalized.encode().is_err());

        let bad_resp = RegionPlanResponse {
            plan_digest: [0; 32],
            custom_call_target: "__rime$kernel".into(),
            operand_layouts: vec![vec![1, 1]],
            result_layouts: Vec::new(),
            output_aliases: Vec::new(),
            scratch_buffers: Vec::new(),
            backend_config: Vec::new(),
            output_dims_json: None,
        };
        assert!(bad_resp.encode().is_err());

        // ScratchBufferSpec roundtrip and rejections on RegionPlanResponse.
        let plan_with_scratch = RegionPlanResponse {
            plan_digest: [0x11; 32],
            custom_call_target: "__rime$kernel".into(),
            operand_layouts: vec![vec![1, 0]],
            result_layouts: vec![vec![1, 0]],
            output_aliases: Vec::new(),
            scratch_buffers: vec![ScratchBufferSpec {
                size_bytes: 5 * 1024 * 1024,
                align_bytes: 16,
            }],
            backend_config: b"RXR4test".to_vec(),
            output_dims_json: Some("[[[[0,0]],[[0,1]]]]".into()),
        };
        let encoded_plan = plan_with_scratch.encode().expect("scratch plan encodes");
        assert_eq!(
            RegionPlanResponse::decode(&encoded_plan).expect("scratch plan decodes"),
            plan_with_scratch
        );
        let mut bad_scratch_zero = plan_with_scratch.clone();
        bad_scratch_zero.scratch_buffers[0].size_bytes = 0;
        assert!(bad_scratch_zero.encode().is_err());
        let mut bad_scratch_align = plan_with_scratch;
        bad_scratch_align.scratch_buffers[0].align_bytes = 24;
        assert!(bad_scratch_align.encode().is_err());

        // Rank-0 finalized scalar tensors occupy 9 bytes each (1 dtype + 4 rank + 4 layout len)
        // and must roundtrip in `CompileKernelRequest` without over-demanding bytes on either
        // operands (5x1) or results (1x2).
        let scalar = TensorDesc {
            dtype: Dtype::F32,
            dims: Vec::new(),
            minor_to_major: Vec::new(),
        };
        let plan_bytes = b"RXG4test".to_vec();
        for (n_ops, n_res) in [(1, 2), (5, 1)] {
            let scalar_req = CompileKernelRequest {
                backend_config: plan_bytes.clone(),
                target,
                operands: vec![scalar.clone(); n_ops],
                results: vec![scalar.clone(); n_res],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            };
            let encoded_scalar = scalar_req
                .encode()
                .expect("rank-0 finalized tensors must encode");
            let decoded_scalar = CompileKernelRequest::decode(&encoded_scalar)
                .expect("rank-0 finalized tensors must decode");
            assert_eq!(decoded_scalar, scalar_req);
        }
    }

    #[test]
    fn tma_descriptor_and_multi_launch_scratch_wire_roundtrip_and_rejections() {
        let valid_tma = TmaDescriptorBinding {
            is_result: false,
            buffer_index: 0,
            rank: 3,
            element_byte_width: 2,
            data_type: 9, // BFloat16
            global_dims: [64, 256, 4, 0, 0],
            global_strides: [128, 32_768, 0, 0],
            box_dims: [64, 64, 1, 0, 0],
            element_strides: [1, 1, 1, 0, 0],
            interleave: 0,
            swizzle: 3,
            l2_promotion: 2,
            float_oob_fill: 0,
        };
        let result_tma = TmaDescriptorBinding {
            is_result: true,
            buffer_index: 1,
            ..valid_tma
        };
        let launch0 = KernelLaunchSpec {
            entry_symbol: "k_tma".into(),
            payload: CompiledKernelPayload::Ptx(".version 8.5".into()),
            grid_dims: [4, 4, 1],
            block_dims: [256, 1, 1],
            cluster_dims: [0, 0, 0],
            shared_memory_bytes: 32_768,
            arg_bindings: vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Result(0),
                KernelArgBinding::Scratch {
                    index: 0,
                    byte_offset: 0,
                },
            ],
            tma_descriptors: vec![valid_tma],
            zeroed_output_indices: Vec::new(),
            zeroed_scratch_regions: vec![ScratchZeroRegion {
                scratch_index: 0,
                offset_bytes: 4096,
                size_bytes: 256,
            }],
            use_pdl: false,
            metrics: None,
        };
        let launch1 = KernelLaunchSpec {
            entry_symbol: "k_merge".into(),
            payload: CompiledKernelPayload::Ptx(".version 8.5".into()),
            grid_dims: [2, 1, 1],
            block_dims: [128, 1, 1],
            cluster_dims: [0, 0, 0],
            shared_memory_bytes: 0,
            arg_bindings: vec![
                KernelArgBinding::Scratch {
                    index: 0,
                    byte_offset: 64,
                },
                KernelArgBinding::Result(1),
            ],
            tma_descriptors: vec![result_tma],
            zeroed_output_indices: vec![1],
            zeroed_scratch_regions: Vec::new(),
            use_pdl: true,
            metrics: Some(KernelMetrics {
                registers: 48,
                frame_bytes: 0,
            }),
        };
        let resp = CompileKernelResponse {
            kernel_digest: [0xAB; 32],
            scratch_buffers: vec![ScratchBufferSpec {
                size_bytes: 8192,
                align_bytes: 256,
            }],
            launches: vec![launch0, launch1],
        };
        let wire = resp.encode().expect("valid multi-launch scratch response encodes");
        let decoded = CompileKernelResponse::decode(&wire).expect("valid multi-launch scratch response decodes");
        assert_eq!(decoded, resp);

        // Empty launches rejected.
        let mut empty_launches = resp.clone();
        empty_launches.launches.clear();
        assert!(empty_launches.encode().is_err());

        // Out-of-range scratch binding and zeroed scratch region rejected.
        let mut bad_scratch_idx = resp.clone();
        bad_scratch_idx.launches[0].arg_bindings[2] = KernelArgBinding::Scratch {
            index: 1,
            byte_offset: 0,
        };
        assert!(bad_scratch_idx.encode().is_err());

        let mut bad_zero_region = resp.clone();
        bad_zero_region.launches[0].zeroed_scratch_regions[0] = ScratchZeroRegion {
            scratch_index: 0,
            offset_bytes: 8000,
            size_bytes: 512,
        };
        assert!(bad_zero_region.encode().is_err());

        // Duplicate (buffer_kind, buffer_index, byte_offset) rejected at encode.
        let mut dup = resp.clone();
        dup.launches[0].tma_descriptors.push(valid_tma);
        assert!(dup.encode().is_err());

        // Unaligned global stride rejected.
        let mut bad_stride = valid_tma;
        bad_stride.global_strides[0] = 130;
        assert!(bad_stride.validate().is_err());

        // Invalid element byte width rejected.
        let mut bad_width = valid_tma;
        bad_width.element_byte_width = 3;
        assert!(bad_width.validate().is_err());

        // Unknown or mismatched TMA data_type rejected; valid FP32 accepted.
        let mut bad_dtype = valid_tma;
        bad_dtype.data_type = 13;
        assert!(bad_dtype.validate().is_err());
        let mut mismatch_dtype = valid_tma;
        mismatch_dtype.data_type = 7; // Float32 (4B) vs element_byte_width=2
        assert!(mismatch_dtype.validate().is_err());
        let mut f32_tma = valid_tma;
        f32_tma.element_byte_width = 4;
        f32_tma.data_type = 7; // Float32
        f32_tma.box_dims[0] = 32;
        assert!(f32_tma.validate().is_ok());

        // Non-zero unused tail slot rejected.
        let mut bad_tail = valid_tma;
        bad_tail.global_dims[3] = 1;
        assert!(bad_tail.validate().is_err());

        // Interleave on rank < 3 rejected.
        let mut bad_interleave = valid_tma;
        bad_interleave.rank = 2;
        bad_interleave.global_dims = [64, 256, 0, 0, 0];
        bad_interleave.global_strides = [128, 0, 0, 0];
        bad_interleave.box_dims = [64, 64, 0, 0, 0];
        bad_interleave.element_strides = [1, 1, 0, 0, 0];
        bad_interleave.interleave = 1;
        assert!(bad_interleave.validate().is_err());

        // StreamExecutor cross-field rejections: element_strides[0] != 1, swizzle cap exceeded,
        // non-divisible outer stride, unaligned inner box bytes, 32B interleave mismatch, and
        // TMA buffer_index absent from arg_bindings.
        let mut bad_es0 = valid_tma;
        bad_es0.element_strides[0] = 2;
        assert!(bad_es0.validate().is_err());

        let mut bad_swz_cap = valid_tma;
        bad_swz_cap.swizzle = 1; // 32B swizzle cannot cover 64*2 = 128B box
        assert!(bad_swz_cap.validate().is_err());

        let mut bad_outer_stride = valid_tma;
        bad_outer_stride.global_strides[1] = 32_784; // 16B-aligned but not a multiple of 128
        assert!(bad_outer_stride.validate().is_err());

        let mut bad_box_align = valid_tma;
        bad_box_align.box_dims[0] = 6; // 6*2 = 12B, not 16B multiple
        assert!(bad_box_align.validate().is_err());

        let mut bad_32b_swz = valid_tma;
        bad_32b_swz.interleave = 2;
        bad_32b_swz.swizzle = 2;
        assert!(bad_32b_swz.validate().is_err());

        let mut orphan_tma = resp;
        orphan_tma.launches[0].tma_descriptors[0].buffer_index = 7;
        assert!(orphan_tma.encode().is_err());

        // Native S8, F8E8M0Fnu, and F4E2M1Fn tags roundtrip distinctly (never aliased to U8).
        for (tag, expected, alias) in [
            (13u8, Dtype::S8, "int8"),
            (14u8, Dtype::F8E8M0Fnu, "float8_e8m0fnu"),
            (15u8, Dtype::F4E2M1Fn, "float4_e2m1fn"),
        ] {
            assert_eq!(Dtype::from_u8_opt(tag), Some(expected));
            assert_eq!(Dtype::from_tag(expected.wire_tag()), Some(expected));
            assert_eq!(Dtype::from_tag(alias), Some(expected));
            assert_eq!(expected.byte_width(), 1);
        }
        assert_eq!(Dtype::from_u8_opt(16), None);
        let native_req = RegionPlanRequest {
            composite_name: "rime.gemm".into(),
            composite_version: 1,
            target: DeviceTarget {
                sm_major: 10,
                sm_minor: 3,
                arch_suffix: ArchSuffix::Accelerated,
                sm_count: 160,
                clock_mhz: 2032,
                smem_per_block_optin: 232_448,
                l2_bytes: 132_120_576,
                driver_ptx_major: 8,
                driver_ptx_minor: 8,
            },
            operands: vec![
                TensorDesc { dtype: Dtype::F4E2M1Fn, dims: vec![128, 256], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: Dtype::F8E8M0Fnu, dims: vec![128, 8], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: Dtype::S8, dims: vec![1, 64, 4, 128], minor_to_major: vec![3, 2, 1, 0] },
            ],
            results: vec![TensorDesc { dtype: Dtype::Bf16, dims: vec![128, 128], minor_to_major: vec![1, 0] }],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let enc_native = native_req.encode().expect("native dtypes encode");
        assert_eq!(RegionPlanRequest::decode(&enc_native).expect("native dtypes decode"), native_req);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(18)]
    fn kani_minor_to_major_validation_bounded() {
        let len: usize = kani::any();
        kani::assume(len <= 4);
        let mut arr = [0u32; 4];
        for i in 0..len {
            arr[i] = kani::any();
        }
        let ok = is_valid_minor_to_major(len, &arr[..len]);
        if ok {
            for i in 0..len {
                assert!((arr[i] as usize) < len);
                for j in (i + 1)..len {
                    assert!(arr[i] != arr[j]);
                }
            }
        }
    }
}
