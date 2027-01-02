//! CuTe-inspired `CopyAtom`, `TiledCopy`, and canonical TMA tensor-map descriptor types
//! (`TmaTiledSpec`, `TmaDataType`, `TmaInterleave`, `TmaL2Promotion`, `TmaOobFill`).
//!
//! Owns the pure hardware copy taxonomy (TMA bulk tensor load/store, `cp.async`, `ldmatrix` /
//! `stmatrix`, vectorized `LDG`/`STG`, Blackwell `tcgen05.ld`/`tcgen05.st`) and thread-value
//! partitioning derived from [`Layout`].

use crate::layout::{Layout, LayoutError};
use crate::swizzle::TmaSwizzle;

/// Maximum tensor rank supported by CUDA TMA `cuTensorMapEncodeTiled`.
pub const TMA_MAX_RANK: usize = 5;

/// How a cluster rank advances through a matrix window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Partition {
    Rows,
    Columns,
}

/// Projection of a logical tile into one or more tensor-map boxes. A packed
/// row holds multiple values along the next axis. The SMEM pitch stays in
/// logical rows, while the descriptor advances in physical rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoxLayout {
    pub pitch: u32,
    pub rows: u32,
    pub box_rows: u32,
    pub panels: u32,
}

impl BoxLayout {
    pub fn project(height: u32, box_height: u32, packed: u32, split: bool) -> Option<Self> {
        if height == 0 || box_height == 0 || packed == 0 || !height.is_multiple_of(box_height)
            || !box_height.is_multiple_of(packed)
        {
            return None;
        }
        let pitch = if split { box_height } else { height };
        Some(Self { pitch, rows: pitch / packed, box_rows: box_height / packed, panels: height / pitch })
    }
}

/// Memory address space participating in a copy atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopySpace {
    Global,
    Shared,
    Register,
    TensorMemory,
}

/// Execution scope of a hardware copy atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyScope {
    /// Single thread (`LDG`/`STG`/`cp.async`).
    Thread,
    /// 32-thread warp (`ldmatrix`/`stmatrix`/`tcgen05.ld`/`tcgen05.st`).
    Warp,
    /// Single elected leader thread issuing bulk hardware TMA for a CTA or cluster.
    AsyncLeader,
}

/// Hardware copy instruction and its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyAtom {
    /// Hopper/Blackwell `cp.async.bulk.tensor` global -> shared (`1D..5D`).
    TmaLoad { rank: u8, multicast: bool },
    /// Hopper/Blackwell `cp.async.bulk.tensor` shared -> global (`1D..5D`).
    TmaStore { rank: u8 },
    /// Ampere+ `cp.async.{ca,cg}.shared.global` (`4`, `8`, or `16` bytes per thread).
    CpAsync { bytes: u8, cache_global: bool },
    /// Ampere+ `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16`.
    LdMatrix { matrices: u8, transpose: bool },
    /// Hopper+ `stmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16`.
    StMatrix { matrices: u8, transpose: bool },
    /// Vectorized global load `ld.global.{b32,v2.b32,v4.b32}` (`4`, `8`, or `16` bytes/thread).
    LdgVec { bytes: u8 },
    /// Vectorized global store `st.global.{b32,v2.b32,v4.b32}` (`4`, `8`, or `16` bytes/thread).
    StgVec { bytes: u8 },
    /// Blackwell `tcgen05.ld.sync.aligned.{32x32b,16x256b,...}` TMEM -> register.
    Tcgen05Ld { cols_per_warp: u16 },
    /// Blackwell `tcgen05.st.sync.aligned.{32x32b,16x256b,...}` register -> TMEM.
    Tcgen05St { cols_per_warp: u16 },
}

impl CopyAtom {
    /// Hardware source and destination, in transfer order.
    pub const fn spaces(self) -> (CopySpace, CopySpace) {
        use CopySpace::*;
        match self {
            Self::TmaLoad { .. } | Self::CpAsync { .. } => (Global, Shared),
            Self::TmaStore { .. } => (Shared, Global),
            Self::LdMatrix { .. } => (Shared, Register),
            Self::StMatrix { .. } => (Register, Shared),
            Self::LdgVec { .. } => (Global, Register),
            Self::StgVec { .. } => (Register, Global),
            Self::Tcgen05Ld { .. } => (TensorMemory, Register),
            Self::Tcgen05St { .. } => (Register, TensorMemory),
        }
    }

    pub const fn scope(self) -> CopyScope {
        match self {
            Self::TmaLoad { .. } | Self::TmaStore { .. } => CopyScope::AsyncLeader,
            Self::CpAsync { .. } | Self::LdgVec { .. } | Self::StgVec { .. } => CopyScope::Thread,
            Self::LdMatrix { .. } | Self::StMatrix { .. }
            | Self::Tcgen05Ld { .. } | Self::Tcgen05St { .. } => CopyScope::Warp,
        }
    }

    /// One TMA issue moves a tensor box whose size comes from its descriptor.
    pub const fn bytes_per_thread(self) -> Option<u32> {
        match self {
            Self::TmaLoad { .. } | Self::TmaStore { .. } => None,
            Self::CpAsync { bytes, .. } | Self::LdgVec { bytes } | Self::StgVec { bytes } => Some(bytes as u32),
            Self::LdMatrix { matrices, .. } | Self::StMatrix { matrices, .. } =>
                Some(matrices as u32 * (8 * 8 * 2) / self.atom_threads()),
            Self::Tcgen05Ld { cols_per_warp } | Self::Tcgen05St { cols_per_warp } =>
                Some(cols_per_warp as u32 * 4),
        }
    }

    /// Number of threads participating in one atom issue.
    pub const fn atom_threads(self) -> u32 {
        match self.scope() {
            CopyScope::Thread | CopyScope::AsyncLeader => 1,
            CopyScope::Warp => 32,
        }
    }
}

/// CuTe `TiledCopy`: composes a [`CopyAtom`] across a thread layout (`thr_layout`) and per-thread
/// value layout (`val_layout`) to derive exact tile coverage and thread-value partitioning.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TiledCopy {
    pub atom: CopyAtom,
    /// Maps thread index in `0..num_threads` to tile-space origin offset.
    pub thr_layout: Layout,
    /// Maps per-thread value index in `0..vals_per_thread` to tile-space offset relative to thread origin.
    pub val_layout: Layout,
}

impl TiledCopy {
    pub fn new(atom: CopyAtom, thr_layout: Layout, val_layout: Layout) -> Result<Self, LayoutError> {
        let _ = thr_layout.size()?;
        let _ = val_layout.size()?;
        Ok(Self {
            atom,
            thr_layout,
            val_layout,
        })
    }

    /// Total participating threads (`size(thr_layout)`).
    pub fn num_threads(&self) -> Result<u64, LayoutError> {
        self.thr_layout.size()
    }

    /// Elements handled per thread per tile (`size(val_layout)`).
    pub fn vals_per_thread(&self) -> Result<u64, LayoutError> {
        self.val_layout.size()
    }

    /// Total elements covered by one `TiledCopy` tile (`num_threads * vals_per_thread`).
    pub fn tile_elements(&self) -> Result<u64, LayoutError> {
        self.num_threads()?
            .checked_mul(self.vals_per_thread()?)
            .ok_or(LayoutError::Overflow)
    }

    /// Maps `(thread_idx, value_idx)` to the linear element coordinate inside the tile.
    pub fn tv_to_tile_offset(&self, thr_idx: u64, val_idx: u64) -> Result<u64, LayoutError> {
        if thr_idx >= self.thr_layout.size()? || val_idx >= self.val_layout.size()? {
            return Err(LayoutError::OutOfBounds);
        }
        let t_off = self.thr_layout.crd2idx(thr_idx)?;
        let v_off = self.val_layout.crd2idx(val_idx)?;
        t_off.checked_add(v_off).ok_or(LayoutError::Overflow)
    }

    /// Verifies that the thread-value mapping covers the tile without thread-value collisions.
    pub fn is_collision_free(&self) -> Result<bool, LayoutError> {
        self.thr_layout.flatten()?.beside(&self.val_layout.flatten()?).is_injective()
    }
}

/// Concrete hardware legality error for TMA descriptor derivation and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmaSpecError {
    TargetDoesNotSupportTma,
    DataTypeRequiresBlackwell,
    SwizzleRequiresBlackwell,
    InvalidRank { rank: u32 },
    GlobalDimOutOfRange { dim_idx: u32, extent: u64 },
    GlobalStrideUnaligned { stride_idx: u32, stride_bytes: u64 },
    GlobalStrideOutOfRange { stride_idx: u32, stride_bytes: u64 },
    BoxDimOutOfRange { dim_idx: u32, extent: u32 },
    InnerBoxBytesInvalid { inner_bytes: u64 },
    InnerBoxExceedsSwizzle { inner_bytes: u64, swizzle_max: u64 },
    ElementStrideOutOfRange { dim_idx: u32, stride: u32 },
    NanOobRequiresFloatType,
    InterleaveB32RequiresSwizzleB32,
    DataTypeLayoutInvalid,
    GlobalAddressMisaligned { required_align: u64 },
    NonCanonicalUnusedSlot { dim_idx: u32 },
    ArithmeticOverflow,
}

/// CUDA driver `CUtensorMapDataType` numeric discriminants (CUDA 12.9 / 13.0 `cuda.h`).
/// FP8 (`e4m3` / `e5m2`) encodes as `Uint8` (raw 1-byte elements).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TmaDataType {
    Uint8 = 0,
    Uint16 = 1,
    Uint32 = 2,
    Int32 = 3,
    Uint64 = 4,
    Int64 = 5,
    Float16 = 6,
    Float32 = 7,
    Float64 = 8,
    BFloat16 = 9,
    Float32Ftz = 10,
    TFloat32 = 11,
    TFloat32Ftz = 12,
    U4x16Align8B = 13,
    U4x16Align16B = 14,
    U6x16Align16B = 15,
}

impl TmaDataType {
    /// Element width in bytes for dense scalar types (`None` for sub-byte packed FP4/FP6 forms).
    #[inline]
    pub const fn element_bytes(self) -> Option<u64> {
        match self {
            Self::Uint8 => Some(1),
            Self::Uint16 | Self::Float16 | Self::BFloat16 => Some(2),
            Self::Uint32
            | Self::Int32
            | Self::Float32
            | Self::Float32Ftz
            | Self::TFloat32
            | Self::TFloat32Ftz => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::U4x16Align8B | Self::U4x16Align16B | Self::U6x16Align16B => None,
        }
    }

    /// The line pitch in global storage, before tensor copy expands groups
    /// into shared memory. PTX ISA §5.5.1.1 packs FP4 and FP6 without gaps.
    pub fn global_extent_bytes(self, elems: u64) -> Result<u64, TmaSpecError> {
        let bits = self.global_bits();
        if bits.is_multiple_of(8) {
            return self.inner_extent_bytes(elems);
        }
        let groups = if bits == 4 { 2 } else { 4 };
        if !elems.is_multiple_of(groups) {
            return Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: 0 });
        }
        (elems / groups).checked_mul(bits * groups / 8).ok_or(TmaSpecError::ArithmeticOverflow)
    }

    pub const fn global_bits(self) -> u64 {
        match self.element_bytes() {
            Some(bytes) => bytes * 8,
            None => match self {
                Self::U6x16Align16B => 6,
                _ => 4,
            },
        }
    }

    /// Physical width in shared memory, including padding within
    /// Blackwell's 16-element sub-byte transfer groups.
    #[inline]
    pub const fn inner_extent_bytes(self, elems: u64) -> Result<u64, TmaSpecError> {
        match self.element_bytes() {
            Some(elem_bytes) => match elems.checked_mul(elem_bytes) {
                Some(b) => Ok(b),
                None => Err(TmaSpecError::ArithmeticOverflow),
            },
            None => {
                if elems == 0 || !elems.is_multiple_of(16) {
                    return Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: 0 });
                }
                let groups = elems / 16;
                let group_bytes = match self {
                    Self::U4x16Align8B => 8u64,
                    Self::U4x16Align16B | Self::U6x16Align16B => 16u64,
                    _ => 0u64,
                };
                match groups.checked_mul(group_bytes) {
                    Some(b) => Ok(b),
                    None => Err(TmaSpecError::ArithmeticOverflow),
                }
            }
        }
    }

    /// Computes the exact innermost box width in bytes for dense and Blackwell sub-byte packed formats.
    #[inline]
    pub const fn inner_box_bytes(self, box_dim_0: u32) -> Result<u64, TmaSpecError> {
        self.inner_extent_bytes(box_dim_0 as u64)
    }

    /// Computes how many inner-dimension elements fit in `bytes` (must divide cleanly).
    #[inline]
    pub const fn inner_elems_for_bytes(self, bytes: u64) -> Result<u32, TmaSpecError> {
        let elems = match self.element_bytes() {
            Some(elem_bytes) => {
                if elem_bytes == 0 || !bytes.is_multiple_of(elem_bytes) {
                    return Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: bytes });
                }
                bytes / elem_bytes
            }
            None => {
                let group_bytes = match self {
                    Self::U4x16Align8B => 8u64,
                    Self::U4x16Align16B | Self::U6x16Align16B => 16u64,
                    _ => return Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: bytes }),
                };
                if !bytes.is_multiple_of(group_bytes) {
                    return Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: bytes });
                }
                match (bytes / group_bytes).checked_mul(16) {
                    Some(e) => e,
                    None => return Err(TmaSpecError::ArithmeticOverflow),
                }
            }
        };
        if elems == 0 || elems > (u32::MAX as u64) {
            return Err(TmaSpecError::ArithmeticOverflow);
        }
        Ok(elems as u32)
    }

    /// Addressable storage unit as (logical elements, bytes). Dense
    /// FP4 traverses two nibbles per byte, while padded formats
    /// reserve the whole 16-byte aligned group.
    pub const fn shared_unit(self) -> (u32, u32) {
        match self.element_bytes() {
            Some(bytes) => (1, bytes as u32),
            None if self.is_padded() => (16, 16),
            None => (2, 1),
        }
    }

    /// Packed groups that occupy a padded 16-byte storage unit.
    pub const fn is_padded(self) -> bool {
        matches!(self, Self::U4x16Align16B | Self::U6x16Align16B)
    }

    /// Required alignment of the global pointer and all byte strides.
    pub const fn address_alignment(self, interleave: TmaInterleave) -> u64 {
        if self.is_padded() { 32 } else { interleave.required_addr_alignment() }
    }

    #[inline]
    pub const fn requires_blackwell(self) -> bool {
        matches!(
            self,
            Self::U4x16Align8B | Self::U4x16Align16B | Self::U6x16Align16B
        )
    }

    #[inline]
    pub const fn is_float_for_nan_oob(self) -> bool {
        matches!(
            self,
            Self::Float16
                | Self::Float32
                | Self::Float64
                | Self::BFloat16
                | Self::Float32Ftz
                | Self::TFloat32
                | Self::TFloat32Ftz
        )
    }

    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Uint8),
            1 => Some(Self::Uint16),
            2 => Some(Self::Uint32),
            3 => Some(Self::Int32),
            4 => Some(Self::Uint64),
            5 => Some(Self::Int64),
            6 => Some(Self::Float16),
            7 => Some(Self::Float32),
            8 => Some(Self::Float64),
            9 => Some(Self::BFloat16),
            10 => Some(Self::Float32Ftz),
            11 => Some(Self::TFloat32),
            12 => Some(Self::TFloat32Ftz),
            13 => Some(Self::U4x16Align8B),
            14 => Some(Self::U4x16Align16B),
            15 => Some(Self::U6x16Align16B),
            _ => None,
        }
    }
}

/// CUDA driver `CUtensorMapInterleave` numeric discriminants.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TmaInterleave {
    None = 0,
    B16 = 1,
    B32 = 2,
}

impl TmaInterleave {
    /// Required minimum global base-pointer alignment in bytes.
    #[inline]
    pub const fn required_addr_alignment(self) -> u64 {
        match self {
            Self::None | Self::B16 => 16,
            Self::B32 => 32,
        }
    }

    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::B16),
            2 => Some(Self::B32),
            _ => None,
        }
    }
}

/// CUDA driver `CUtensorMapL2promotion` numeric discriminants.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TmaL2Promotion {
    None = 0,
    B64 = 1,
    B128 = 2,
    B256 = 3,
}

impl TmaL2Promotion {
    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::B64),
            2 => Some(Self::B128),
            3 => Some(Self::B256),
            _ => None,
        }
    }
}

/// CUDA driver `CUtensorMapFloatOOBfill` numeric discriminants.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TmaOobFill {
    Zero = 0,
    NanRequestZeroFma = 1,
}

impl TmaOobFill {
    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Zero),
            1 => Some(Self::NanRequestZeroFma),
            _ => None,
        }
    }
}

/// Fixed canonical wire byte length of one encoded [`TmaTiledSpec`].
pub const TMA_SPEC_WIRE_BYTES: usize = 136;

/// Wire decode error for canonical [`TmaTiledSpec`] and parameter-binding frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmaWireError {
    UnexpectedEof,
    TrailingBytes,
    InvalidRank(u32),
    UnknownDataType(u32),
    UnknownInterleave(u32),
    UnknownSwizzle(u32),
    UnknownL2Promotion(u32),
    UnknownOobFill(u32),
    NonCanonicalUnusedSlot(u32),
    UnknownBindingTag(u8),
    TooManyBindings(usize),
}

/// Pointer-free, deterministic specification of a tiled TMA descriptor.
/// Dimensions are ordered fastest-varying (innermost / contiguous) first, matching CUDA TMA
/// `cuTensorMapEncodeTiled` (`global_dim[0]` is innermost).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TmaTiledSpec {
    pub rank: u32,
    pub data_type: TmaDataType,
    pub global_dim: [u64; TMA_MAX_RANK],
    pub global_stride_bytes: [u64; TMA_MAX_RANK - 1],
    pub box_dim: [u32; TMA_MAX_RANK],
    pub element_stride: [u32; TMA_MAX_RANK],
    pub interleave: TmaInterleave,
    pub swizzle: TmaSwizzle,
    pub l2_promotion: TmaL2Promotion,
    pub oob_fill: TmaOobFill,
}

pub fn put_u32_le(dst: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    dst[off] = b[0];
    dst[off + 1] = b[1];
    dst[off + 2] = b[2];
    dst[off + 3] = b[3];
}

pub fn put_u64_le(dst: &mut [u8], off: usize, v: u64) {
    let b = v.to_le_bytes();
    let mut i = 0usize;
    while i < 8 {
        dst[off + i] = b[i];
        i += 1;
    }
}

pub fn get_u32_le(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

pub fn get_u64_le(src: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        src[off],
        src[off + 1],
        src[off + 2],
        src[off + 3],
        src[off + 4],
        src[off + 5],
        src[off + 6],
        src[off + 7],
    ])
}

impl TmaTiledSpec {
    /// Encodes `self` into a fixed canonical 136-byte little-endian frame (zero heap allocations).
    pub fn encode_wire(&self) -> [u8; TMA_SPEC_WIRE_BYTES] {
        let mut out = [0u8; TMA_SPEC_WIRE_BYTES];
        put_u32_le(&mut out, 0, self.rank);
        put_u32_le(&mut out, 4, self.data_type as u32);
        let mut i = 0usize;
        while i < TMA_MAX_RANK {
            put_u64_le(&mut out, 8 + i * 8, self.global_dim[i]);
            i += 1;
        }
        let mut s = 0usize;
        while s < TMA_MAX_RANK - 1 {
            put_u64_le(&mut out, 48 + s * 8, self.global_stride_bytes[s]);
            s += 1;
        }
        let mut j = 0usize;
        while j < TMA_MAX_RANK {
            put_u32_le(&mut out, 80 + j * 4, self.box_dim[j]);
            put_u32_le(&mut out, 100 + j * 4, self.element_stride[j]);
            j += 1;
        }
        put_u32_le(&mut out, 120, self.interleave as u32);
        put_u32_le(&mut out, 124, self.swizzle as u32);
        put_u32_le(&mut out, 128, self.l2_promotion as u32);
        put_u32_le(&mut out, 132, self.oob_fill as u32);
        out
    }

    /// Decodes a fixed canonical 136-byte frame, checking enum discriminants, rank, and unused slots.
    pub fn decode_wire(bytes: &[u8]) -> Result<Self, TmaWireError> {
        if bytes.len() < TMA_SPEC_WIRE_BYTES {
            return Err(TmaWireError::UnexpectedEof);
        }
        if bytes.len() > TMA_SPEC_WIRE_BYTES {
            return Err(TmaWireError::TrailingBytes);
        }
        let rank = get_u32_le(bytes, 0);
        if rank == 0 || rank as usize > TMA_MAX_RANK {
            return Err(TmaWireError::InvalidRank(rank));
        }
        let dt_code = get_u32_le(bytes, 4);
        let data_type =
            TmaDataType::from_code(dt_code).ok_or(TmaWireError::UnknownDataType(dt_code))?;
        let mut global_dim = [1u64; TMA_MAX_RANK];
        let mut i = 0usize;
        while i < TMA_MAX_RANK {
            global_dim[i] = get_u64_le(bytes, 8 + i * 8);
            i += 1;
        }
        let mut global_stride_bytes = [0u64; TMA_MAX_RANK - 1];
        let mut s = 0usize;
        while s < TMA_MAX_RANK - 1 {
            global_stride_bytes[s] = get_u64_le(bytes, 48 + s * 8);
            s += 1;
        }
        let mut box_dim = [1u32; TMA_MAX_RANK];
        let mut element_stride = [1u32; TMA_MAX_RANK];
        let mut j = 0usize;
        while j < TMA_MAX_RANK {
            box_dim[j] = get_u32_le(bytes, 80 + j * 4);
            element_stride[j] = get_u32_le(bytes, 100 + j * 4);
            j += 1;
        }
        let interleave_code = get_u32_le(bytes, 120);
        let interleave = TmaInterleave::from_code(interleave_code)
            .ok_or(TmaWireError::UnknownInterleave(interleave_code))?;
        let swizzle_code = get_u32_le(bytes, 124);
        let swizzle =
            TmaSwizzle::from_code(swizzle_code).ok_or(TmaWireError::UnknownSwizzle(swizzle_code))?;
        let l2_code = get_u32_le(bytes, 128);
        let l2_promotion =
            TmaL2Promotion::from_code(l2_code).ok_or(TmaWireError::UnknownL2Promotion(l2_code))?;
        let oob_code = get_u32_le(bytes, 132);
        let oob_fill =
            TmaOobFill::from_code(oob_code).ok_or(TmaWireError::UnknownOobFill(oob_code))?;

        let rank_usize = rank as usize;
        let mut err: Option<TmaWireError> = None;
        let mut d = rank_usize;
        while err.is_none() && d < TMA_MAX_RANK {
            if global_dim[d] != 1 || box_dim[d] != 1 || element_stride[d] != 1 {
                err = Some(TmaWireError::NonCanonicalUnusedSlot(d as u32));
            }
            d += 1;
        }
        let mut su = rank_usize - 1;
        while err.is_none() && su < TMA_MAX_RANK - 1 {
            if global_stride_bytes[su] != 0 {
                err = Some(TmaWireError::NonCanonicalUnusedSlot((su + 1) as u32));
            }
            su += 1;
        }
        if let Some(e) = err {
            return Err(e);
        }

        Ok(Self {
            rank,
            data_type,
            global_dim,
            global_stride_bytes,
            box_dim,
            element_stride,
            interleave,
            swizzle,
            l2_promotion,
            oob_fill,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::IntTuple;

    #[test]
    fn packed_tensor_boxes_cover_each_row_once() {
        for (height, box_height, pack) in [(128, 32, 4), (64, 64, 8), (96, 24, 3), (32, 16, 1)] {
            for split in [false, true] {
                let layout = BoxLayout::project(height, box_height, pack, split).unwrap();
                assert_eq!(layout.panels * layout.rows * pack, height);
                assert_eq!(layout.pitch, layout.rows * pack);
                assert_eq!(layout.box_rows * pack, box_height);
                assert_eq!(layout.panels, if split { height / box_height } else { 1 });
            }
        }
        for (height, box_height, pack) in [(0, 8, 2), (32, 0, 4), (32, 8, 0), (31, 8, 1), (32, 8, 3)] {
            assert!(BoxLayout::project(height, box_height, pack, false).is_none());
        }
    }

    #[test]
    fn tiled_copy_partitions_128x64_bf16_without_collisions() {
        // 64 threads = 8x8 thread grid over 128x64 elements where each thread copies 8 contiguous
        // elements (16B `cp.async`) across 16 rows:
        // thr_layout: (8_cols_step8, 8_rows_step1) -> shape (8, 8), stride (8, 64)
        // val_layout: (8_elems, 16_row_iters_step8) -> shape (8, 16), stride (1, 512)
        let thr = Layout::new(
            IntTuple::pair(IntTuple::Leaf(8), IntTuple::Leaf(8)),
            IntTuple::pair(IntTuple::Leaf(8), IntTuple::Leaf(64)),
        )
        .unwrap();
        let val = Layout::new(
            IntTuple::pair(IntTuple::Leaf(8), IntTuple::Leaf(16)),
            IntTuple::pair(IntTuple::Leaf(1), IntTuple::Leaf(512)),
        )
        .unwrap();
        let tc = TiledCopy::new(CopyAtom::CpAsync { bytes: 16, cache_global: true }, thr, val).unwrap();
        assert_eq!(tc.num_threads().unwrap(), 64);
        assert_eq!(tc.vals_per_thread().unwrap(), 128);
        assert_eq!(tc.tile_elements().unwrap(), 128 * 64);
        assert!(tc.is_collision_free().unwrap());
        assert_eq!(tc.tv_to_tile_offset(0, 0).unwrap(), 0);
        assert_eq!(tc.tv_to_tile_offset(1, 0).unwrap(), 8);
        assert_eq!(tc.tv_to_tile_offset(8, 0).unwrap(), 64);
    }
}
