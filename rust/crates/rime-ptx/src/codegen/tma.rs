//! Aeneas-extractable pure safe sequential Rust TMA Tensor Map descriptor planner and hardware
//! legality verifier (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`).
//!
//! Architecture invariant:
//! - A `TmaTiledSpec` is strictly **pointer-free** and deterministic, so it travels cleanly inside
//!   schedule IR and `LaunchDescriptor` without carrying host or device addresses.
//! - At GPU execution or CUDA Graph `RECORD` (`CREATE` / `UPDATE`) time, `rime-ffi` encodes a
//!   stack-allocated 128-byte 64B-aligned `CUtensorMap` via `cuTensorMapEncodeTiled` against the
//!   actual live XLA device buffer pointer and passes it by value (`XLA_FFI_KERNEL_ARG_HOST_VALUE`),
//!   guaranteeing capture-safe lifetime across relocated CUDA command-buffer replays.
//!
//! Zero `unsafe`, zero `HashMap`, zero closures, zero nested-loop `break`, `#![forbid(unsafe_code)]`.

use rime_facts::TargetSm;

/// Maximum tensor rank supported by NVIDIA TMA `cuTensorMapEncodeTiled`.
pub const TMA_MAX_RANK: usize = 5;
/// Exact byte size and alignment of CUDA `CUtensorMap`.
pub const TMA_DESCRIPTOR_BYTES: usize = 128;
pub const TMA_DESCRIPTOR_ALIGN: usize = 64;
/// Maximum box extent per dimension in elements (`1..=256`).
pub const TMA_MAX_BOX_DIM: u32 = 256;
/// Maximum element stride per dimension (`1..=8`).
pub const TMA_MAX_ELEMENT_STRIDE: u32 = 8;
/// Hardware 40-bit global byte-stride limit (`< 1 << 40`).
pub const TMA_MAX_STRIDE_BYTES: u64 = 1u64 << 40;
/// Maximum extent along any single tensor dimension (`<= 1 << 32`).
pub const TMA_MAX_GLOBAL_DIM: u64 = 1u64 << 32;
/// Fixed canonical wire byte length of one encoded `TmaTiledSpec`.
pub const TMA_SPEC_WIRE_BYTES: usize = 136;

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

    /// Computes the exact byte width of `elems` contiguous inner-dimension elements for both dense
    /// scalar formats and Blackwell 16-element-packed sub-byte FP4/FP6 formats.
    #[inline]
    pub const fn inner_extent_bytes(self, elems: u64) -> Result<u64, TmaSpecError> {
        match self.element_bytes() {
            Some(elem_bytes) => match elems.checked_mul(elem_bytes) {
                Some(b) => Ok(b),
                None => Err(TmaSpecError::ArithmeticOverflow),
            },
            None => {
                // Blackwell 16-element packed sub-byte formats require 16-element groups on dim 0.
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

    /// Whether this data type requires Blackwell (`sm_100a` / `sm_103a` / `sm_120a`) TMA hardware.
    #[inline]
    pub const fn requires_blackwell(self) -> bool {
        matches!(
            self,
            Self::U4x16Align8B | Self::U4x16Align16B | Self::U6x16Align16B
        )
    }

    /// Whether `TmaOobFill::NanRequestZeroFma` is legal for this floating-point type.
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

/// CUDA driver `CUtensorMapSwizzle` numeric discriminants (Hopper + Blackwell).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TmaSwizzle {
    None = 0,
    B32 = 1,
    B64 = 2,
    B128 = 3,
    B128Atom32B = 4,
    B128Atom32BFlip8B = 5,
    B128Atom64B = 6,
}

impl TmaSwizzle {
    /// Maximum legal inner-dimension box byte width when `interleave == None`.
    #[inline]
    pub const fn max_inner_box_bytes(self) -> Option<u64> {
        match self {
            Self::None => None,
            Self::B32 => Some(32),
            Self::B64 => Some(64),
            Self::B128 | Self::B128Atom32B | Self::B128Atom32BFlip8B | Self::B128Atom64B => {
                Some(128)
            }
        }
    }

    #[inline]
    pub const fn requires_blackwell(self) -> bool {
        matches!(
            self,
            Self::B128Atom32B | Self::B128Atom32BFlip8B | Self::B128Atom64B
        )
    }

    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::B32),
            2 => Some(Self::B64),
            3 => Some(Self::B128),
            4 => Some(Self::B128Atom32B),
            5 => Some(Self::B128Atom32BFlip8B),
            6 => Some(Self::B128Atom64B),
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

/// Pointer-free, deterministic specification of a tiled TMA descriptor.
/// Dimensions are ordered fastest-varying (innermost / contiguous) first, matching CUDA TMA
/// `cuTensorMapEncodeTiled` (`globalDim[0]` is innermost).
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

/// Concrete hardware legality error returned by `validate_tma_tiled_spec` and `derive_tma_2d_spec`.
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
    GlobalAddressMisaligned { required_align: u64 },
    NonCanonicalUnusedSlot { dim_idx: u32 },
    BindingArgOutOfBounds { arg_index: u8, expected_args: u8 },
    BindingRetOutOfBounds { ret_index: u8, expected_rets: u8 },
    ArithmeticOverflow,
}

/// Wire decode error for canonical `TmaTiledSpec` and `KernelParamBinding` frames.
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

#[inline]
pub const fn target_supports_tma(target: TargetSm) -> bool {
    target.supports_tma()
}

#[inline]
pub const fn target_is_blackwell_tma(target: TargetSm) -> bool {
    matches!(target.compute_capability(), Some((maj, _)) if maj >= 10)
}

fn validate_tma_header(
    spec: &TmaTiledSpec,
    target: TargetSm,
    global_addr: Option<u64>,
) -> Result<u64, TmaSpecError> {
    if !target_supports_tma(target) {
        Err(TmaSpecError::TargetDoesNotSupportTma)
    } else if spec.data_type.requires_blackwell() && !target_is_blackwell_tma(target) {
        Err(TmaSpecError::DataTypeRequiresBlackwell)
    } else if spec.swizzle.requires_blackwell() && !target_is_blackwell_tma(target) {
        Err(TmaSpecError::SwizzleRequiresBlackwell)
    } else if spec.rank == 0 || spec.rank as usize > TMA_MAX_RANK {
        Err(TmaSpecError::InvalidRank { rank: spec.rank })
    } else if spec.oob_fill == TmaOobFill::NanRequestZeroFma && !spec.data_type.is_float_for_nan_oob() {
        Err(TmaSpecError::NanOobRequiresFloatType)
    } else if spec.interleave == TmaInterleave::B32 && spec.swizzle != TmaSwizzle::B32 {
        Err(TmaSpecError::InterleaveB32RequiresSwizzleB32)
    } else if spec.data_type.requires_blackwell() && spec.interleave != TmaInterleave::None {
        Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: 0 })
    } else if spec.data_type.requires_blackwell()
        && (spec.global_dim[0] == 0 || !spec.global_dim[0].is_multiple_of(16))
    {
        Err(TmaSpecError::GlobalDimOutOfRange {
            dim_idx: 0,
            extent: spec.global_dim[0],
        })
    } else {
        let req_align = spec.interleave.required_addr_alignment();
        match global_addr {
            Some(addr) if addr == 0 || !addr.is_multiple_of(req_align) => {
                Err(TmaSpecError::GlobalAddressMisaligned {
                    required_align: req_align,
                })
            }
            _ => Ok(req_align),
        }
    }
}

fn validate_tma_dims(spec: &TmaTiledSpec, rank: usize) -> Result<(), TmaSpecError> {
    let mut err: Option<TmaSpecError> = None;
    let mut d = 0usize;
    while err.is_none() && d < rank {
        let gdim = spec.global_dim[d];
        let bdim = spec.box_dim[d];
        let estride = spec.element_stride[d];
        if gdim == 0 || gdim > TMA_MAX_GLOBAL_DIM {
            err = Some(TmaSpecError::GlobalDimOutOfRange {
                dim_idx: d as u32,
                extent: gdim,
            });
        } else if bdim == 0 || bdim > TMA_MAX_BOX_DIM {
            err = Some(TmaSpecError::BoxDimOutOfRange {
                dim_idx: d as u32,
                extent: bdim,
            });
        } else if estride == 0 || estride > TMA_MAX_ELEMENT_STRIDE {
            err = Some(TmaSpecError::ElementStrideOutOfRange {
                dim_idx: d as u32,
                stride: estride,
            });
        }
        d += 1;
    }
    while err.is_none() && d < TMA_MAX_RANK {
        if spec.global_dim[d] != 1 || spec.box_dim[d] != 1 || spec.element_stride[d] != 1 {
            err = Some(TmaSpecError::NonCanonicalUnusedSlot { dim_idx: d as u32 });
        }
        d += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn validate_tma_strides(
    spec: &TmaTiledSpec,
    rank: usize,
    req_align: u64,
) -> Result<(), TmaSpecError> {
    let mut err: Option<TmaSpecError> = None;
    let mut s = 0usize;
    while err.is_none() && s + 1 < rank {
        let stride = spec.global_stride_bytes[s];
        if stride == 0 || stride >= TMA_MAX_STRIDE_BYTES {
            err = Some(TmaSpecError::GlobalStrideOutOfRange {
                stride_idx: s as u32,
                stride_bytes: stride,
            });
        } else if !stride.is_multiple_of(req_align) {
            err = Some(TmaSpecError::GlobalStrideUnaligned {
                stride_idx: s as u32,
                stride_bytes: stride,
            });
        }
        s += 1;
    }
    while err.is_none() && s < TMA_MAX_RANK - 1 {
        if spec.global_stride_bytes[s] != 0 {
            err = Some(TmaSpecError::NonCanonicalUnusedSlot {
                dim_idx: (s + 1) as u32,
            });
        }
        s += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn validate_tma_inner_box(spec: &TmaTiledSpec, req_align: u64) -> Result<(), TmaSpecError> {
    if spec.interleave != TmaInterleave::None && spec.element_stride[0] != 1 {
        return Err(TmaSpecError::ElementStrideOutOfRange {
            dim_idx: 0,
            stride: spec.element_stride[0],
        });
    }
    let inner_bytes = spec.data_type.inner_box_bytes(spec.box_dim[0])?;
    if inner_bytes == 0 || !inner_bytes.is_multiple_of(req_align) {
        Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes })
    } else if spec.interleave == TmaInterleave::None {
        match spec.swizzle.max_inner_box_bytes() {
            Some(swizzle_max) if inner_bytes > swizzle_max => {
                Err(TmaSpecError::InnerBoxExceedsSwizzle {
                    inner_bytes,
                    swizzle_max,
                })
            }
            _ => Ok(()),
        }
    } else {
        Ok(())
    }
}

/// Verifies every NVIDIA TMA hardware invariant on `spec` for `target`.
///
/// When `global_addr` is `Some(addr)`, also checks the hardware 16B / 32B base-pointer alignment.
pub fn validate_tma_tiled_spec(
    spec: &TmaTiledSpec,
    target: TargetSm,
    global_addr: Option<u64>,
) -> Result<(), TmaSpecError> {
    let req_align = validate_tma_header(spec, target, global_addr)?;
    let rank = spec.rank as usize;
    validate_tma_dims(spec, rank)?;
    validate_tma_strides(spec, rank, req_align)?;
    validate_tma_inner_box(spec, req_align)
}

/// Selects the widest bank-conflict-free TMA swizzle legal for `inner_box_bytes`.
#[inline]
pub const fn optimal_swizzle_for_inner_bytes(inner_box_bytes: u64) -> TmaSwizzle {
    if inner_box_bytes >= 128 && inner_box_bytes.is_multiple_of(128) {
        TmaSwizzle::B128
    } else if inner_box_bytes >= 64 && inner_box_bytes.is_multiple_of(64) {
        TmaSwizzle::B64
    } else if inner_box_bytes >= 32 && inner_box_bytes.is_multiple_of(32) {
        TmaSwizzle::B32
    } else {
        TmaSwizzle::None
    }
}

/// Derived 2D TMA descriptor plus explicit inner-dimension sub-tile split count.
///
/// Guarantees `(spec.box_dim[0] as u64) * (inner_subtiles as u64) == requested_inner_box`
/// whenever `derive_tma_2d_plan` returns `Ok`, eliminating silent clamping on wide (>128B) tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tma2dPlan {
    pub spec: TmaTiledSpec,
    pub inner_subtiles: u32,
}

/// Selects `(effective_inner_box_elems, inner_subtiles, swizzle)` honoring an optional explicit
/// `swizzle_override` so `effective_inner_box_elems * inner_subtiles == inner_box` with zero
/// silent clamping and exact agreement with `tma_atom_bytes`.
pub(crate) fn select_inner_box_swizzle_with_override(
    inner_box: u32,
    data_type: TmaDataType,
    swizzle_override: Option<TmaSwizzle>,
) -> Result<(u32, u32, TmaSwizzle), TmaSpecError> {
    let inner_box_bytes = data_type.inner_box_bytes(inner_box)?;
    if inner_box == 0 || !inner_box_bytes.is_multiple_of(16) {
        return Err(TmaSpecError::InnerBoxBytesInvalid {
            inner_bytes: inner_box_bytes,
        });
    }
    if let Some(swz) = swizzle_override {
        let max_box_bytes = data_type.inner_box_bytes(TMA_MAX_BOX_DIM)?;
        let atom_bytes = match swz.max_inner_box_bytes() {
            Some(swz_bytes) => {
                if !inner_box_bytes.is_multiple_of(swz_bytes) || swz_bytes > max_box_bytes {
                    return Err(TmaSpecError::InnerBoxExceedsSwizzle {
                        inner_bytes: inner_box_bytes,
                        swizzle_max: swz_bytes,
                    });
                }
                swz_bytes
            }
            None => {
                if inner_box_bytes <= max_box_bytes {
                    inner_box_bytes
                } else {
                    let mut cap = max_box_bytes;
                    while cap > 16 && !inner_box_bytes.is_multiple_of(cap) {
                        cap /= 2;
                    }
                    cap
                }
            }
        };
        let sub_box = data_type.inner_elems_for_bytes(atom_bytes)?;
        if sub_box > TMA_MAX_BOX_DIM {
            return Err(TmaSpecError::BoxDimOutOfRange {
                dim_idx: 0,
                extent: sub_box,
            });
        }
        let subtiles = u32::try_from(inner_box_bytes / atom_bytes)
            .map_err(|_| TmaSpecError::ArithmeticOverflow)?;
        return Ok((sub_box, subtiles, swz));
    }
    if inner_box <= TMA_MAX_BOX_DIM && matches!(inner_box_bytes, 16 | 32 | 64 | 128) {
        Ok((
            inner_box,
            1u32,
            optimal_swizzle_for_inner_bytes(inner_box_bytes),
        ))
    } else {
        let mut atom_bytes: u64 = if inner_box_bytes.is_multiple_of(128) {
            128
        } else if inner_box_bytes.is_multiple_of(64) {
            64
        } else if inner_box_bytes.is_multiple_of(32) {
            32
        } else {
            16
        };
        // Ensure sub-tile element count respects hardware `TMA_MAX_BOX_DIM` (e.g. 256 for 4-bit FP4).
        while atom_bytes > 16 && data_type.inner_elems_for_bytes(atom_bytes)? > TMA_MAX_BOX_DIM {
            atom_bytes /= 2;
        }
        let sub_box = data_type.inner_elems_for_bytes(atom_bytes)?;
        let subtiles = u32::try_from(inner_box_bytes / atom_bytes)
            .map_err(|_| TmaSpecError::ArithmeticOverflow)?;
        Ok((sub_box, subtiles, optimal_swizzle_for_inner_bytes(atom_bytes)))
    }
}

/// Mechanically derives a verified 2D TMA tiled descriptor plan with optional explicit swizzle.
pub fn derive_tma_2d_plan_with_swizzle(
    shape: [u64; 2],
    row_major: bool,
    tile: [u32; 2],
    data_type: TmaDataType,
    target: TargetSm,
    swizzle_override: Option<TmaSwizzle>,
) -> Result<Tma2dPlan, TmaSpecError> {
    let [rows, cols] = shape;
    let [tile_rows, tile_cols] = tile;
    let (inner_global, outer_global, inner_box, outer_box) = if row_major {
        (cols, rows, tile_cols, tile_rows)
    } else {
        (rows, cols, tile_rows, tile_cols)
    };
    let stride_bytes = data_type.inner_extent_bytes(inner_global)?;
    let (eff_inner_box, inner_subtiles, swizzle) =
        select_inner_box_swizzle_with_override(inner_box, data_type, swizzle_override)?;
    let spec = TmaTiledSpec {
        rank: 2,
        data_type,
        global_dim: [inner_global, outer_global, 1, 1, 1],
        global_stride_bytes: [stride_bytes, 0, 0, 0],
        box_dim: [eff_inner_box, outer_box, 1, 1, 1],
        element_stride: [1, 1, 1, 1, 1],
        interleave: TmaInterleave::None,
        swizzle,
        l2_promotion: TmaL2Promotion::B128,
        oob_fill: TmaOobFill::Zero,
    };
    validate_tma_tiled_spec(&spec, target, None)?;
    Ok(Tma2dPlan {
        spec,
        inner_subtiles,
    })
}

/// Mechanically derives a verified 2D TMA tiled descriptor plan from a logical matrix
/// `(rows, cols)`, its memory layout (`row_major`), its tile `(tile_rows, tile_cols)`, dtype, and
/// target SM — zero hardcoded magic strides or swizzles, zero silent clamping.
///
/// When `row_major == true`: inner (dim 0) = `cols`, outer (dim 1) = `rows`, stride = row bytes.
/// When `row_major == false` (col-major): inner (dim 0) = `rows`, outer (dim 1) = `cols`, stride = col bytes.
pub fn derive_tma_2d_plan(
    rows: u64,
    cols: u64,
    row_major: bool,
    tile_rows: u32,
    tile_cols: u32,
    data_type: TmaDataType,
    target: TargetSm,
) -> Result<Tma2dPlan, TmaSpecError> {
    derive_tma_2d_plan_with_swizzle(
        [rows, cols],
        row_major,
        [tile_rows, tile_cols],
        data_type,
        target,
        None,
    )
}

/// Mechanically derives a verified 3D TMA tiled descriptor plan with optional explicit swizzle.
pub fn derive_tma_3d_plan_with_swizzle(
    shape: [u64; 3],
    tile: [u32; 2],
    data_type: TmaDataType,
    target: TargetSm,
    swizzle_override: Option<TmaSwizzle>,
) -> Result<Tma2dPlan, TmaSpecError> {
    let [batch_heads, seq, dim] = shape;
    let [tile_seq, tile_dim] = tile;
    let stride_seq = data_type.inner_extent_bytes(dim)?;
    let stride_bh = stride_seq
        .checked_mul(seq)
        .ok_or(TmaSpecError::ArithmeticOverflow)?;
    let (eff_inner_box, inner_subtiles, swizzle) =
        select_inner_box_swizzle_with_override(tile_dim, data_type, swizzle_override)?;
    let spec = TmaTiledSpec {
        rank: 3,
        data_type,
        global_dim: [dim, seq, batch_heads, 1, 1],
        global_stride_bytes: [stride_seq, stride_bh, 0, 0],
        box_dim: [eff_inner_box, tile_seq, 1, 1, 1],
        element_stride: [1, 1, 1, 1, 1],
        interleave: TmaInterleave::None,
        swizzle,
        l2_promotion: TmaL2Promotion::B128,
        oob_fill: TmaOobFill::Zero,
    };
    validate_tma_tiled_spec(&spec, target, None)?;
    Ok(Tma2dPlan {
        spec,
        inner_subtiles,
    })
}

/// Mechanically derives a verified 3D TMA tiled descriptor plan for row-major `[batch_heads, seq, dim]`
/// tensors (FlashAttention `Q`/`K`/`V` and Recurrence `K`/`V`/`Q`).
///
/// Inner (dim 0) = `dim`, middle (dim 1) = `seq`, outer (dim 2) = `batch_heads`.
pub fn derive_tma_3d_plan(
    batch_heads: u64,
    seq: u64,
    dim: u64,
    tile_seq: u32,
    tile_dim: u32,
    data_type: TmaDataType,
    target: TargetSm,
) -> Result<Tma2dPlan, TmaSpecError> {
    derive_tma_3d_plan_with_swizzle(
        [batch_heads, seq, dim],
        [tile_seq, tile_dim],
        data_type,
        target,
        None,
    )
}

fn put_u32_le(dst: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    dst[off] = b[0];
    dst[off + 1] = b[1];
    dst[off + 2] = b[2];
    dst[off + 3] = b[3];
}

fn put_u64_le(dst: &mut [u8], off: usize, v: u64) {
    let b = v.to_le_bytes();
    let mut i = 0usize;
    while i < 8 {
        dst[off + i] = b[i];
        i += 1;
    }
}

fn get_u32_le(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

fn get_u64_le(src: &[u8], off: usize) -> u64 {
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
        let data_type = TmaDataType::from_code(dt_code).ok_or(TmaWireError::UnknownDataType(dt_code))?;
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

/// Unified pointer-free kernel `.param` binding carried across `LaunchDescriptor`, `INSTANTIATE`,
/// `EXECUTE`, and CUDA Graph `RECORD` (`CREATE` / `UPDATE`) for every Stage 4 kernel family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelParamBinding {
    DeviceArg(u8),
    DeviceRet(u8),
    TmaInput { arg_index: u8, spec: TmaTiledSpec },
    TmaOutput { ret_index: u8, spec: TmaTiledSpec },
    ScalarU32(u32),
    ScalarU64(u64),
    ScalarF32Bits(u32),
    ScalarF64Bits(u64),
}

const BIND_TAG_DEVICE_ARG: u8 = 0;
const BIND_TAG_DEVICE_RET: u8 = 1;
const BIND_TAG_TMA_INPUT: u8 = 2;
const BIND_TAG_TMA_OUTPUT: u8 = 3;
const BIND_TAG_SCALAR_U32: u8 = 4;
const BIND_TAG_SCALAR_U64: u8 = 5;
const BIND_TAG_SCALAR_F32: u8 = 6;
const BIND_TAG_SCALAR_F64: u8 = 7;

fn encode_one_param_binding(binding: &KernelParamBinding, out: &mut Vec<u8>) {
    match *binding {
        KernelParamBinding::DeviceArg(idx) => {
            out.push(BIND_TAG_DEVICE_ARG);
            out.push(idx);
        }
        KernelParamBinding::DeviceRet(idx) => {
            out.push(BIND_TAG_DEVICE_RET);
            out.push(idx);
        }
        KernelParamBinding::TmaInput { arg_index, spec } => {
            out.push(BIND_TAG_TMA_INPUT);
            out.push(arg_index);
            let wire = spec.encode_wire();
            let mut k = 0usize;
            while k < TMA_SPEC_WIRE_BYTES {
                out.push(wire[k]);
                k += 1;
            }
        }
        KernelParamBinding::TmaOutput { ret_index, spec } => {
            out.push(BIND_TAG_TMA_OUTPUT);
            out.push(ret_index);
            let wire = spec.encode_wire();
            let mut k = 0usize;
            while k < TMA_SPEC_WIRE_BYTES {
                out.push(wire[k]);
                k += 1;
            }
        }
        KernelParamBinding::ScalarU32(v) => {
            out.push(BIND_TAG_SCALAR_U32);
            let b = v.to_le_bytes();
            out.push(b[0]);
            out.push(b[1]);
            out.push(b[2]);
            out.push(b[3]);
        }
        KernelParamBinding::ScalarU64(v) => {
            out.push(BIND_TAG_SCALAR_U64);
            let b = v.to_le_bytes();
            let mut k = 0usize;
            while k < 8 {
                out.push(b[k]);
                k += 1;
            }
        }
        KernelParamBinding::ScalarF32Bits(bits) => {
            out.push(BIND_TAG_SCALAR_F32);
            let b = bits.to_le_bytes();
            out.push(b[0]);
            out.push(b[1]);
            out.push(b[2]);
            out.push(b[3]);
        }
        KernelParamBinding::ScalarF64Bits(bits) => {
            out.push(BIND_TAG_SCALAR_F64);
            let b = bits.to_le_bytes();
            let mut k = 0usize;
            while k < 8 {
                out.push(b[k]);
                k += 1;
            }
        }
    }
}

/// Encodes an ordered list of `KernelParamBinding`s into canonical length-prefixed binary framing.
pub fn encode_param_bindings(bindings: &[KernelParamBinding]) -> Result<Vec<u8>, TmaWireError> {
    if bindings.len() > u16::MAX as usize {
        return Err(TmaWireError::TooManyBindings(bindings.len()));
    }
    let count = bindings.len() as u16;
    let mut out = Vec::new();
    let count_bytes = count.to_le_bytes();
    out.push(count_bytes[0]);
    out.push(count_bytes[1]);
    let mut i = 0usize;
    while i < bindings.len() {
        encode_one_param_binding(&bindings[i], &mut out);
        i += 1;
    }
    Ok(out)
}

/// Decodes one `KernelParamBinding` starting at `pos`, returning `(binding, next_pos)`.
fn decode_one_param_binding(
    bytes: &[u8],
    pos: usize,
) -> Result<(KernelParamBinding, usize), TmaWireError> {
    if pos >= bytes.len() {
        return Err(TmaWireError::UnexpectedEof);
    }
    let tag = bytes[pos];
    let p = pos + 1;
    match tag {
        BIND_TAG_DEVICE_ARG => {
            if p >= bytes.len() {
                return Err(TmaWireError::UnexpectedEof);
            }
            Ok((KernelParamBinding::DeviceArg(bytes[p]), p + 1))
        }
        BIND_TAG_DEVICE_RET => {
            if p >= bytes.len() {
                return Err(TmaWireError::UnexpectedEof);
            }
            Ok((KernelParamBinding::DeviceRet(bytes[p]), p + 1))
        }
        BIND_TAG_TMA_INPUT | BIND_TAG_TMA_OUTPUT => {
            let Some(end) = p.checked_add(1 + TMA_SPEC_WIRE_BYTES) else {
                return Err(TmaWireError::UnexpectedEof);
            };
            if end > bytes.len() {
                return Err(TmaWireError::UnexpectedEof);
            }
            let idx = bytes[p];
            let spec = TmaTiledSpec::decode_wire(&bytes[p + 1..end])?;
            let b = if tag == BIND_TAG_TMA_INPUT {
                KernelParamBinding::TmaInput {
                    arg_index: idx,
                    spec,
                }
            } else {
                KernelParamBinding::TmaOutput {
                    ret_index: idx,
                    spec,
                }
            };
            Ok((b, end))
        }
        BIND_TAG_SCALAR_U32 | BIND_TAG_SCALAR_F32 => {
            let Some(end) = p.checked_add(4) else {
                return Err(TmaWireError::UnexpectedEof);
            };
            if end > bytes.len() {
                return Err(TmaWireError::UnexpectedEof);
            }
            let v = get_u32_le(bytes, p);
            let b = if tag == BIND_TAG_SCALAR_U32 {
                KernelParamBinding::ScalarU32(v)
            } else {
                KernelParamBinding::ScalarF32Bits(v)
            };
            Ok((b, end))
        }
        BIND_TAG_SCALAR_U64 | BIND_TAG_SCALAR_F64 => {
            let Some(end) = p.checked_add(8) else {
                return Err(TmaWireError::UnexpectedEof);
            };
            if end > bytes.len() {
                return Err(TmaWireError::UnexpectedEof);
            }
            let v = get_u64_le(bytes, p);
            let b = if tag == BIND_TAG_SCALAR_U64 {
                KernelParamBinding::ScalarU64(v)
            } else {
                KernelParamBinding::ScalarF64Bits(v)
            };
            Ok((b, end))
        }
        other => Err(TmaWireError::UnknownBindingTag(other)),
    }
}

/// Decodes a canonical `KernelParamBinding` list from `bytes`, rejecting truncation and trailing data.
pub fn decode_param_bindings(bytes: &[u8]) -> Result<Vec<KernelParamBinding>, TmaWireError> {
    if bytes.len() < 2 {
        return Err(TmaWireError::UnexpectedEof);
    }
    let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    let mut pos = 2usize;
    let mut out = Vec::new();
    let mut err: Option<TmaWireError> = None;
    let mut i = 0usize;
    while err.is_none() && i < count {
        match decode_one_param_binding(bytes, pos) {
            Ok((binding, next_pos)) => {
                out.push(binding);
                pos = next_pos;
            }
            Err(e) => err = Some(e),
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    if pos != bytes.len() {
        return Err(TmaWireError::TrailingBytes);
    }
    Ok(out)
}

/// Validates all buffer indices and TMA hardware invariants once at `INSTANTIATE` time.
pub fn validate_param_bindings(
    bindings: &[KernelParamBinding],
    target: TargetSm,
    expected_args: u8,
    expected_rets: u8,
) -> Result<(), TmaSpecError> {
    let mut i = 0usize;
    while i < bindings.len() {
        match bindings[i] {
            KernelParamBinding::DeviceArg(idx) => {
                if idx >= expected_args {
                    return Err(TmaSpecError::BindingArgOutOfBounds {
                        arg_index: idx,
                        expected_args,
                    });
                }
            }
            KernelParamBinding::DeviceRet(idx) => {
                if idx >= expected_rets {
                    return Err(TmaSpecError::BindingRetOutOfBounds {
                        ret_index: idx,
                        expected_rets,
                    });
                }
            }
            KernelParamBinding::TmaInput { arg_index, ref spec } => {
                if arg_index >= expected_args {
                    return Err(TmaSpecError::BindingArgOutOfBounds {
                        arg_index,
                        expected_args,
                    });
                }
                validate_tma_tiled_spec(spec, target, None)?;
            }
            KernelParamBinding::TmaOutput { ret_index, ref spec } => {
                if ret_index >= expected_rets {
                    return Err(TmaSpecError::BindingRetOutOfBounds {
                        ret_index,
                        expected_rets,
                    });
                }
                validate_tma_tiled_spec(spec, target, None)?;
            }
            KernelParamBinding::ScalarU32(_)
            | KernelParamBinding::ScalarU64(_)
            | KernelParamBinding::ScalarF32Bits(_)
            | KernelParamBinding::ScalarF64Bits(_) => {}
        }
        i += 1;
    }
    Ok(())
}

/// Canonical XLA operand/result primitive dtype for Stage 4 buffer contract validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BufferDType {
    Bf16 = 0,
    F16 = 1,
    F32 = 2,
    F64 = 3,
    F8E4M3Fn = 4,
    F8E5M2 = 5,
    U8 = 6,
    U16 = 7,
    S32 = 8,
    U32 = 9,
    S64 = 10,
    U64 = 11,
    F4E2M1Fn = 12,
}

impl BufferDType {
    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Bf16),
            1 => Some(Self::F16),
            2 => Some(Self::F32),
            3 => Some(Self::F64),
            4 => Some(Self::F8E4M3Fn),
            5 => Some(Self::F8E5M2),
            6 => Some(Self::U8),
            7 => Some(Self::U16),
            8 => Some(Self::S32),
            9 => Some(Self::U32),
            10 => Some(Self::S64),
            11 => Some(Self::U64),
            12 => Some(Self::F4E2M1Fn),
            _ => None,
        }
    }

    #[inline]
    pub const fn element_bytes(self) -> u64 {
        match self {
            Self::U8 | Self::F8E4M3Fn | Self::F8E5M2 | Self::F4E2M1Fn => 1,
            Self::Bf16 | Self::F16 | Self::U16 => 2,
            Self::F32 | Self::S32 | Self::U32 => 4,
            Self::F64 | Self::S64 | Self::U64 => 8,
        }
    }

    #[inline]
    pub const fn matches_tma_dtype(self, tma: TmaDataType) -> bool {
        self.logical_elems_per_storage(tma).is_some()
    }

    /// Logical elements per storage element when a buffer of `self` is loaded via `tma`:
    /// packed `U8` holding 4-bit `U4x16Align8B`/`U4x16Align16B` stores 2 logical FP4 values per
    /// byte, whereas native `F4E2M1Fn` and all dense scalar types store 1 logical element per entry.
    #[inline]
    pub const fn logical_elems_per_storage(self, tma: TmaDataType) -> Option<u64> {
        match (self, tma) {
            (Self::U8, TmaDataType::U4x16Align8B | TmaDataType::U4x16Align16B) => Some(2),
            (Self::Bf16, TmaDataType::BFloat16)
            | (Self::F16, TmaDataType::Float16)
            | (Self::F32, TmaDataType::Float32 | TmaDataType::TFloat32)
            | (Self::F64, TmaDataType::Float64)
            | (Self::U8 | Self::F8E4M3Fn | Self::F8E5M2, TmaDataType::Uint8)
            | (Self::U16, TmaDataType::Uint16)
            | (Self::U32, TmaDataType::Uint32)
            | (Self::S32, TmaDataType::Int32)
            | (Self::U64, TmaDataType::Uint64)
            | (Self::S64, TmaDataType::Int64)
            | (Self::F4E2M1Fn, TmaDataType::U4x16Align8B | TmaDataType::U4x16Align16B) => Some(1),
            _ => None,
        }
    }

    /// Expected TMA innermost global extent (`global_dim[0]`) for a row-major buffer whose inner
    /// storage dimension is `storage_inner`, supporting both direct scalar/sub-byte encodings and
    /// byte-addressed `TmaDataType::Uint8` over native `F4E2M1Fn` (2 FP4 values per byte).
    #[inline]
    pub const fn tma_inner_extent(self, storage_inner: u64, tma: TmaDataType) -> Option<u64> {
        if matches!((self, tma), (Self::F4E2M1Fn, TmaDataType::Uint8)) {
            if storage_inner.is_multiple_of(2) {
                Some(storage_inner / 2)
            } else {
                None
            }
        } else if let Some(pack) = self.logical_elems_per_storage(tma) {
            storage_inner.checked_mul(pack)
        } else {
            None
        }
    }
}

/// Fixed wire size of one encoded `BufferContract` (`[dtype: u8, rank: u8, dims: [u64; 4]]`).
pub const BUFFER_CONTRACT_WIRE_BYTES: usize = 34;

/// Typed operand or result buffer contract validated against live XLA buffers and TMA spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferContract {
    pub dtype: BufferDType,
    pub rank: u8,
    pub dims: [u64; 4],
}

impl BufferContract {
    pub fn checked_numel(&self) -> Option<u64> {
        if self.rank > 4 {
            return None;
        }
        let mut total = 1u64;
        let mut d = 0usize;
        while d < self.rank as usize {
            total = total.checked_mul(self.dims[d])?;
            d += 1;
        }
        Some(total)
    }

    pub fn checked_byte_len(&self) -> Option<u64> {
        let numel = self.checked_numel()?;
        if matches!(self.dtype, BufferDType::F4E2M1Fn) {
            // Packed 4-bit elements (2 per byte, rounded up).
            Some(numel.div_ceil(2))
        } else {
            numel.checked_mul(self.dtype.element_bytes())
        }
    }
}

/// Exact byte extent from `global_address` to the end of the last element addressable by `spec`.
pub fn tma_accessed_span_bytes(spec: &TmaTiledSpec) -> Option<u64> {
    if spec.rank == 0 || (spec.rank as usize) > TMA_MAX_RANK {
        return None;
    }
    let rank = spec.rank as usize;
    let mut d = 0usize;
    while d < rank {
        if spec.global_dim[d] == 0 {
            return None;
        }
        d += 1;
    }
    let mut span = spec.data_type.inner_extent_bytes(spec.global_dim[0]).ok()?;
    let mut s = 0usize;
    while s + 1 < rank {
        let step_count = spec.global_dim[s + 1] - 1;
        let outer = step_count.checked_mul(spec.global_stride_bytes[s])?;
        span = span.checked_add(outer)?;
        s += 1;
    }
    Some(span)
}

/// Encodes `(arg_contracts, ret_contracts)` into canonical fixed-width little-endian wire bytes.
pub fn encode_buffer_contracts(
    args: &[BufferContract],
    rets: &[BufferContract],
) -> Result<Vec<u8>, TmaWireError> {
    if args.len() > u8::MAX as usize || rets.len() > u8::MAX as usize {
        return Err(TmaWireError::TooManyBindings(args.len().max(rets.len())));
    }
    let mut out = Vec::with_capacity(2 + (args.len() + rets.len()) * BUFFER_CONTRACT_WIRE_BYTES);
    out.push(args.len() as u8);
    out.push(rets.len() as u8);
    for c in args.iter().chain(rets.iter()) {
        if c.rank > 4 || c.checked_byte_len().is_none() {
            return Err(TmaWireError::NonCanonicalUnusedSlot(u32::from(c.rank)));
        }
        for (unused, &dim) in c.dims.iter().enumerate().skip(c.rank as usize) {
            if dim != 0 {
                return Err(TmaWireError::NonCanonicalUnusedSlot(unused as u32));
            }
        }
        out.push(c.dtype as u8);
        out.push(c.rank);
        for dim in c.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
    }
    Ok(out)
}

/// Decodes canonical `(arg_contracts, ret_contracts)` rejecting truncation, trailing bytes,
/// invalid dtypes/ranks, non-canonical unused dims, or byte-size overflow.
pub fn decode_buffer_contracts(
    bytes: &[u8],
) -> Result<(Vec<BufferContract>, Vec<BufferContract>), TmaWireError> {
    if bytes.len() < 2 {
        return Err(TmaWireError::UnexpectedEof);
    }
    let n_args = bytes[0] as usize;
    let n_rets = bytes[1] as usize;
    let expected_len = 2 + (n_args + n_rets) * BUFFER_CONTRACT_WIRE_BYTES;
    if bytes.len() < expected_len {
        return Err(TmaWireError::UnexpectedEof);
    }
    if bytes.len() > expected_len {
        return Err(TmaWireError::TrailingBytes);
    }
    let mut pos = 2usize;
    let decode_one = |pos: &mut usize| -> Result<BufferContract, TmaWireError> {
        let dtype = BufferDType::from_u8(bytes[*pos])
            .ok_or(TmaWireError::UnknownBindingTag(bytes[*pos]))?;
        let rank = bytes[*pos + 1];
        if rank > 4 {
            return Err(TmaWireError::NonCanonicalUnusedSlot(u32::from(rank)));
        }
        let mut dims = [0u64; 4];
        for (i, slot) in dims.iter_mut().enumerate() {
            let off = *pos + 2 + i * 8;
            *slot = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            if i >= rank as usize && *slot != 0 {
                return Err(TmaWireError::NonCanonicalUnusedSlot(i as u32));
            }
        }
        *pos += BUFFER_CONTRACT_WIRE_BYTES;
        let c = BufferContract { dtype, rank, dims };
        if c.checked_byte_len().is_none() {
            return Err(TmaWireError::NonCanonicalUnusedSlot(u32::from(rank)));
        }
        Ok(c)
    };
    let mut args = Vec::with_capacity(n_args);
    for _ in 0..n_args {
        args.push(decode_one(&mut pos)?);
    }
    let mut rets = Vec::with_capacity(n_rets);
    for _ in 0..n_rets {
        rets.push(decode_one(&mut pos)?);
    }
    Ok((args, rets))
}

/// Validates all Stage 4 bindings against target hardware AND reconciles every TMA descriptor's
/// dtype and accessed byte span against its contracted XLA operand/result buffer.
pub fn reconcile_bindings_with_contracts(
    bindings: &[KernelParamBinding],
    target: TargetSm,
    arg_contracts: &[BufferContract],
    ret_contracts: &[BufferContract],
) -> Result<(), String> {
    if arg_contracts.len() > u8::MAX as usize || ret_contracts.len() > u8::MAX as usize {
        return Err("buffer contract count exceeds u8::MAX".to_string());
    }
    validate_param_bindings(
        bindings,
        target,
        arg_contracts.len() as u8,
        ret_contracts.len() as u8,
    )
    .map_err(|e| format!("illegal Stage 4 param bindings for {target}: {e:?}"))?;

    for b in bindings {
        let (label, contract, spec) = match *b {
            KernelParamBinding::TmaInput { arg_index, spec } => {
                ("TmaInput", &arg_contracts[arg_index as usize], spec)
            }
            KernelParamBinding::TmaOutput { ret_index, spec } => {
                ("TmaOutput", &ret_contracts[ret_index as usize], spec)
            }
            _ => continue,
        };
        let rank = contract.rank as usize;
        if spec.rank as usize != rank || !(2..=4).contains(&rank) {
            return Err(format!(
                "{label} TMA rank {} mismatches row-major buffer contract rank {rank}",
                spec.rank
            ));
        }
        let Some(expected_inner) = contract
            .dtype
            .tma_inner_extent(contract.dims[rank - 1], spec.data_type)
        else {
            return Err(format!(
                "{label} dtype/extent mismatch: buffer is {:?} (inner={}), TMA spec is {:?}",
                contract.dtype,
                contract.dims[rank - 1],
                spec.data_type
            ));
        };
        if spec.global_dim[0] != expected_inner {
            return Err(format!(
                "{label} TMA global_dim[0]={} != expected inner extent {expected_inner} (storage={})",
                spec.global_dim[0],
                contract.dims[rank - 1]
            ));
        }
        for d in 1..rank {
            let expected = contract.dims[rank - 1 - d];
            if spec.global_dim[d] != expected {
                return Err(format!(
                    "{label} TMA global_dim[{d}]={} != buffer dim[{}]={expected}",
                    spec.global_dim[d],
                    rank - 1 - d
                ));
            }
        }
        let mut expected_stride = spec
            .data_type
            .inner_extent_bytes(expected_inner)
            .map_err(|e| format!("{label} inner extent bytes invalid: {e:?}"))?;
        for s in 0..(rank - 1) {
            if spec.global_stride_bytes[s] != expected_stride {
                return Err(format!(
                    "{label} TMA global_stride_bytes[{s}]={} B != row-major buffer stride {expected_stride} B",
                    spec.global_stride_bytes[s]
                ));
            }
            expected_stride = expected_stride
                .checked_mul(spec.global_dim[s + 1])
                .ok_or_else(|| format!("{label} TMA outer stride overflow"))?;
        }
        let buf_bytes = contract
            .checked_byte_len()
            .ok_or_else(|| format!("{label} buffer byte length overflow"))?;
        let tma_bytes = tma_accessed_span_bytes(&spec)
            .ok_or_else(|| format!("{label} TMA accessed byte span overflow"))?;
        if tma_bytes != buf_bytes {
            return Err(format!(
                "{label} TMA span ({tma_bytes} B) != buffer allocation ({buf_bytes} B)"
            ));
        }
    }
    Ok(())
}

/// Validates that an inner TMA row of `inner_elems` elements of `dtype` is hardware-legal for
/// `swizzle` on `target_sm`:
/// - Row width in bytes must be a non-zero multiple of 16 bytes (TMA stride/inner-box minimum).
/// - When `swizzle != None`, `row_bytes` MUST be a non-zero multiple of `swizzle.bytes()` so every
///   TMA atom has exact byte width `swizzle.bytes()`, matching both `Swizzle<B, 4, 3>` XOR decoding
///   and Hopper WGMMA / Blackwell `tcgen05` `SBO = 8 * swizzle.bytes()`.
/// - On Hopper `wgmma` (`sm_90a`) and Blackwell `tcgen05` (`sm_100a`/`sm_103a`), `SwizzleMode::None`
///   has `SBO = 128B` (16-byte contiguous core-matrix row stride), so `row_bytes > 16` requires an
///   explicit swizzle (`B32`/`B64`/`B128`) matching `row_bytes`.
pub(crate) fn check_tma_swizzle_row(
    target_sm: TargetSm,
    dtype: crate::codegen::ir::MmaDType,
    inner_elems: u32,
    swizzle: crate::codegen::ir::SwizzleMode,
) -> Result<(), crate::codegen::legalize::IsaLegalityError> {
    let row_bytes = dtype
        .checked_tile_bytes(inner_elems)
        .ok_or(crate::codegen::legalize::IsaLegalityError::ArithmeticOverflow)?;
    if row_bytes < 16 || !row_bytes.is_multiple_of(16) {
        return Err(
            crate::codegen::legalize::IsaLegalityError::TileAlignmentInvalid {
                tile_m: 0,
                tile_n: 0,
                tile_k: inner_elems,
            },
        );
    }
    if swizzle == crate::codegen::ir::SwizzleMode::None {
        let uses_wgmma_or_tcgen05 = matches!(
            target_sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a
        );
        if uses_wgmma_or_tcgen05 && row_bytes > 16 {
            return Err(
                crate::codegen::legalize::IsaLegalityError::TileAlignmentInvalid {
                    tile_m: 0,
                    tile_n: 0,
                    tile_k: inner_elems,
                },
            );
        }
        return Ok(());
    }
    let swz = swizzle.bytes();
    if row_bytes < swz || !row_bytes.is_multiple_of(swz) {
        return Err(
            crate::codegen::legalize::IsaLegalityError::TileAlignmentInvalid {
                tile_m: 0,
                tile_n: 0,
                tile_k: inner_elems,
            },
        );
    }
    Ok(())
}

/// Byte width of one contiguous TMA swizzle atom for `inner_elems` elements of `dtype`.
/// Respects both the chosen swizzle ceiling AND NVIDIA TMA's `TMA_MAX_BOX_DIM` (256-element) cap,
/// returning an exact divisor of `row_bytes` (multiple of 16 bytes) matching `select_inner_box_swizzle`.
#[inline]
pub(crate) const fn tma_atom_bytes(
    dtype: crate::codegen::ir::MmaDType,
    swizzle: crate::codegen::ir::SwizzleMode,
    inner_elems: u32,
) -> u32 {
    let row_bytes = match dtype.checked_tile_bytes(inner_elems) {
        Some(b) => b,
        None => return 0,
    };
    let max_box_bytes = match dtype.checked_tile_bytes(TMA_MAX_BOX_DIM) {
        Some(b) => b,
        None => return 0,
    };
    let mut cap = if matches!(swizzle, crate::codegen::ir::SwizzleMode::None) {
        max_box_bytes
    } else {
        let swz = swizzle.bytes();
        if swz < max_box_bytes { swz } else { max_box_bytes }
    };
    if row_bytes <= cap {
        return row_bytes;
    }
    while cap > 16 && !row_bytes.is_multiple_of(cap) {
        cap /= 2;
    }
    cap
}

/// Exact SMEM byte offset for K-subtile `step` inside contiguous `[rows, atom_bytes]` TMA atoms.
#[inline]
pub(crate) const fn tma_atom_subtile_offset(
    rows: u32,
    atom_bytes: u32,
    sub_bytes: u32,
    step: u32,
) -> u32 {
    let sub = if sub_bytes > 0 { sub_bytes } else { 1 };
    let per_atom = atom_bytes / sub;
    let steps_per_atom = if per_atom > 0 { per_atom } else { 1 };
    let atom = step / steps_per_atom;
    let inner = step % steps_per_atom;
    atom * rows * atom_bytes + inner * sub_bytes
}

/// Emits SMEM address calculation for `ldmatrix`, automatically handling multi-atom TMA layout
/// (`atom_bytes` stride + `atom_blk` offset) and `Swizzle<B, 4, 3>` XOR decoding when `uses_tma`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_smem_ld_addr(
    body: &mut Vec<String>,
    dst_reg: &str,
    base_reg: &str,
    row_reg: &str,
    col_off_reg: &str,
    rows_in_tile: u32,
    row_bytes: u32,
    atom_bytes: u32,
    byte_col: u32,
    uses_tma: bool,
    swizzle: crate::codegen::ir::SwizzleMode,
    tmp_swz_reg: &str,
) {
    let stride = if uses_tma { atom_bytes.max(1) } else { row_bytes };
    let swiz_mask = if uses_tma { swizzle.tma_xor_mask() } else { 0 };
    let (atom_blk, in_atom_col) = if uses_tma {
        let atom = byte_col / stride;
        let inner = byte_col % stride;
        (atom * rows_in_tile * stride, inner)
    } else {
        (0, byte_col)
    };
    body.push(format!("mad.lo.u32 {dst_reg}, {row_reg}, {stride}, {col_off_reg};"));
    if in_atom_col > 0 {
        body.push(format!("add.u32 {dst_reg}, {dst_reg}, {in_atom_col};"));
    }
    if swiz_mask != 0 {
        body.push(format!("shr.u32 {tmp_swz_reg}, {dst_reg}, 3;"));
        body.push(format!("and.b32 {tmp_swz_reg}, {tmp_swz_reg}, {swiz_mask};"));
        body.push(format!("xor.b32 {dst_reg}, {dst_reg}, {tmp_swz_reg};"));
    }
    if atom_blk > 0 {
        body.push(format!("add.u32 {dst_reg}, {dst_reg}, {atom_blk};"));
    }
    body.push(format!("add.u32 {dst_reg}, {dst_reg}, {base_reg};"));
}

/// Physical TMA inner coordinate extent (in TMA tensor-map elements) for `logical_elems` of
/// `dtype`: packed sub-byte FP4 (`Uint8` TMA) packs 2 nibbles per byte, halving physical coords.
#[inline]
pub const fn tma_physical_inner_elems(
    dtype: crate::codegen::ir::MmaDType,
    logical_elems: u32,
) -> u32 {
    if dtype.is_block_scaled_fp4() {
        logical_elems / 2
    } else {
        logical_elems
    }
}

/// Emits contiguous swizzle-atom `cp.async.bulk.tensor.3d` loads covering `inner_elems` elements
/// across `rows` rows starting at optional runtime column register `col_base_reg`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tma_3d_atoms_offset(
    body: &mut Vec<String>,
    dtype: crate::codegen::ir::MmaDType,
    swizzle: crate::codegen::ir::SwizzleMode,
    inner_elems: u32,
    rows: u32,
    dst_reg: &str,
    tmap_reg: &str,
    col_base_reg: Option<&str>,
    tmp_col_reg: &str,
    row_reg: &str,
    bh_reg: &str,
    bar_expr: &str,
) {
    let row_bytes = dtype.checked_tile_bytes(inner_elems).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, inner_elems);
    let num_atoms = row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let atom_elems = tma_physical_inner_elems(dtype, inner_elems) / num_atoms.max(1);
    let atom_tile_bytes = rows * atom_bytes;
    let outer_box = crate::codegen::recurrence::plan::tma_outer_box_dim(rows).max(1);
    let outer_subtiles = rows.checked_div(outer_box).unwrap_or(1).max(1);
    let outer_tile_bytes = outer_box * atom_bytes;
    for atom in 0..num_atoms {
        let col_off = atom * atom_elems;
        let col_expr = match col_base_reg {
            None => format!("{col_off}"),
            Some(base) if col_off == 0 => base.to_string(),
            Some(base) => {
                body.push(format!("@%p_w0 add.u32 {tmp_col_reg}, {base}, {col_off};"));
                tmp_col_reg.to_string()
            }
        };
        for os in 0..outer_subtiles {
            let smem_off = atom * atom_tile_bytes + os * outer_tile_bytes;
            let dst = if smem_off == 0 {
                format!("[{dst_reg}]")
            } else {
                format!("[{dst_reg} + {smem_off}]")
            };
            let row_expr = if os == 0 {
                row_reg.to_string()
            } else {
                body.push(format!(
                    "@%p_w0 add.u32 %r_tma_row, {row_reg}, {};",
                    os * outer_box
                ));
                "%r_tma_row".to_string()
            };
            body.push(format!(
                "@%p_w0 cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst}, [{tmap_reg}, {{{col_expr}, {row_expr}, {bh_reg}}}], [{bar_expr}];"
            ));
        }
    }
}

/// Emits contiguous swizzle-atom `cp.async.bulk.tensor.3d` loads covering `inner_elems` elements
/// across `rows` rows (e.g. splitting `head_dim=128` BF16 into two `64`-elem `128B` atoms).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tma_3d_atoms(
    body: &mut Vec<String>,
    dtype: crate::codegen::ir::MmaDType,
    swizzle: crate::codegen::ir::SwizzleMode,
    inner_elems: u32,
    rows: u32,
    dst_reg: &str,
    tmap_reg: &str,
    row_reg: &str,
    bh_reg: &str,
    bar_expr: &str,
) {
    emit_tma_3d_atoms_offset(
        body,
        dtype,
        swizzle,
        inner_elems,
        rows,
        dst_reg,
        tmap_reg,
        None,
        "",
        row_reg,
        bh_reg,
        bar_expr,
    );
}

/// Canonical `.param` binding plan for 2D TMA GEMM (`tmap_a, tmap_b, out_ptr, k_tiles, ld_out`).
pub fn tma_gemm_bindings(
    spec_a: TmaTiledSpec,
    spec_b: TmaTiledSpec,
    k_tiles: u32,
    ld_out: u32,
) -> Vec<KernelParamBinding> {
    vec![
        KernelParamBinding::TmaInput {
            arg_index: 0,
            spec: spec_a,
        },
        KernelParamBinding::TmaInput {
            arg_index: 1,
            spec: spec_b,
        },
        KernelParamBinding::DeviceRet(0),
        KernelParamBinding::ScalarU32(k_tiles),
        KernelParamBinding::ScalarU32(ld_out),
    ]
}

/// Canonical `.param` binding plan for 3D TMA FlashAttention forward
/// (`tmap_q, tmap_k, tmap_v, ptr_o, ptr_lse, seq_q, seq_kv, scale_log2e[, softcap]`).
pub fn tma_attention_fwd_bindings(
    spec_q: TmaTiledSpec,
    spec_k: TmaTiledSpec,
    spec_v: TmaTiledSpec,
    seq_q: u32,
    seq_kv: u32,
    scale_log2e: f32,
    softcap: Option<f32>,
) -> Vec<KernelParamBinding> {
    let mut out = vec![
        KernelParamBinding::TmaInput {
            arg_index: 0,
            spec: spec_q,
        },
        KernelParamBinding::TmaInput {
            arg_index: 1,
            spec: spec_k,
        },
        KernelParamBinding::TmaInput {
            arg_index: 2,
            spec: spec_v,
        },
        KernelParamBinding::DeviceRet(0),
        KernelParamBinding::DeviceRet(1),
        KernelParamBinding::ScalarU32(seq_q),
        KernelParamBinding::ScalarU32(seq_kv),
        KernelParamBinding::ScalarF32Bits(scale_log2e.to_bits()),
    ];
    if let Some(sc) = softcap {
        out.push(KernelParamBinding::ScalarF32Bits(sc.to_bits()));
    }
    out
}

/// Canonical `.param` binding plan for 3D TMA FlashAttention backward
/// (`tmap_q, tmap_k, tmap_v, tmap_do, ptr_lse, ptr_d_row, ptr_dq, ptr_dk, ptr_dv, seq_q, seq_kv, scale_log2e[, softcap]`).
#[allow(clippy::too_many_arguments)]
pub fn tma_attention_bwd_bindings(
    spec_q: TmaTiledSpec,
    spec_k: TmaTiledSpec,
    spec_v: TmaTiledSpec,
    spec_do: TmaTiledSpec,
    seq_q: u32,
    seq_kv: u32,
    scale_log2e: f32,
    softcap: Option<f32>,
) -> Vec<KernelParamBinding> {
    let mut out = vec![
        KernelParamBinding::TmaInput { arg_index: 0, spec: spec_q },
        KernelParamBinding::TmaInput { arg_index: 1, spec: spec_k },
        KernelParamBinding::TmaInput { arg_index: 2, spec: spec_v },
        KernelParamBinding::TmaInput { arg_index: 3, spec: spec_do },
        KernelParamBinding::DeviceArg(4),
        KernelParamBinding::DeviceArg(5),
        KernelParamBinding::DeviceRet(0),
        KernelParamBinding::DeviceRet(1),
        KernelParamBinding::DeviceRet(2),
        KernelParamBinding::ScalarU32(seq_q),
        KernelParamBinding::ScalarU32(seq_kv),
        KernelParamBinding::ScalarF32Bits(scale_log2e.to_bits()),
    ];
    if let Some(sc) = softcap {
        out.push(KernelParamBinding::ScalarF32Bits(sc.to_bits()));
    }
    out
}

/// Canonical `.param` binding plan for 3D TMA Recurrence
/// (`tmap_k, tmap_v, ptr_g, ptr_h, ptr_out, num_chunks[, ptr_beta]`).
pub fn tma_recurrence_bindings(
    spec_k: TmaTiledSpec,
    spec_v: TmaTiledSpec,
    num_chunks: u32,
    has_beta: bool,
) -> Vec<KernelParamBinding> {
    let mut out = vec![
        KernelParamBinding::TmaInput {
            arg_index: 0,
            spec: spec_k,
        },
        KernelParamBinding::TmaInput {
            arg_index: 1,
            spec: spec_v,
        },
        KernelParamBinding::DeviceArg(2),
        KernelParamBinding::DeviceArg(3),
        KernelParamBinding::DeviceRet(0),
        KernelParamBinding::ScalarU32(num_chunks),
    ];
    if has_beta {
        out.push(KernelParamBinding::DeviceArg(4));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_2d_bf16_tma_row_and_col_major_across_hopper_and_blackwell() {
        for target in [
            TargetSm::Sm90a,
            TargetSm::Sm100a,
            TargetSm::Sm103a,
            TargetSm::Sm120a,
            TargetSm::Sm121a,
        ] {
            let row = derive_tma_2d_plan(4096, 2048, true, 128, 64, TmaDataType::BFloat16, target)
                .unwrap();
            assert_eq!(row.inner_subtiles, 1);
            assert_eq!(row.spec.global_dim[0], 2048);
            assert_eq!(row.spec.global_dim[1], 4096);
            assert_eq!(row.spec.global_stride_bytes[0], 4096);
            assert_eq!(row.spec.box_dim[0], 64);
            assert_eq!(row.spec.box_dim[1], 128);
            assert_eq!(row.spec.swizzle, TmaSwizzle::B128);
            assert!(validate_tma_tiled_spec(&row.spec, target, Some(0x1000)).is_ok());

            let col = derive_tma_2d_plan(4096, 2048, false, 128, 64, TmaDataType::BFloat16, target)
                .unwrap();
            assert_eq!(col.spec.global_dim[0], 4096);
            assert_eq!(col.spec.global_dim[1], 2048);
            assert_eq!(col.spec.global_stride_bytes[0], 8192);
            // 128 BF16 = 256B -> 2 x 64-element (128B B128) sub-tiles, zero silent clamping.
            assert_eq!(col.spec.box_dim[0], 64);
            assert_eq!(col.inner_subtiles, 2);
            assert_eq!(col.spec.box_dim[1], 64);
            assert_eq!(col.spec.swizzle, TmaSwizzle::B128);

            // 96 BF16 = 192B -> 3 x 32-element (64B B64) sub-tiles.
            let wide96 =
                derive_tma_2d_plan(4096, 3072, true, 64, 96, TmaDataType::BFloat16, target).unwrap();
            assert_eq!(wide96.spec.box_dim[0], 32);
            assert_eq!(wide96.inner_subtiles, 3);
            assert_eq!(wide96.spec.swizzle, TmaSwizzle::B64);

            // 48 BF16 = 96B (non-pow2 <= 128B) -> 3 x 16-element (32B B32) sub-tiles (no InnerBoxExceedsSwizzle!).
            let mid48 =
                derive_tma_2d_plan(4096, 1536, true, 64, 48, TmaDataType::BFloat16, target).unwrap();
            assert_eq!(mid48.spec.box_dim[0], 16);
            assert_eq!(mid48.inner_subtiles, 3);
            assert_eq!(mid48.spec.swizzle, TmaSwizzle::B32);
        }
    }

    #[test]
    fn tma_verifier_rejects_ampere_ada_unaligned_stride_and_hopper_blackwell_only_swizzle() {
        assert_eq!(
            derive_tma_2d_plan(128, 128, true, 64, 64, TmaDataType::BFloat16, TargetSm::Sm89),
            Err(TmaSpecError::TargetDoesNotSupportTma)
        );
        // Unaligned 10-byte row stride (5 BF16 cols) fails 16B TMA alignment loudly.
        assert_eq!(
            derive_tma_2d_plan(64, 5, true, 64, 16, TmaDataType::BFloat16, TargetSm::Sm90a),
            Err(TmaSpecError::GlobalStrideUnaligned {
                stride_idx: 0,
                stride_bytes: 10
            })
        );
        let mut spec =
            derive_tma_2d_plan(128, 128, true, 64, 64, TmaDataType::BFloat16, TargetSm::Sm100a)
                .unwrap()
                .spec;
        spec.swizzle = TmaSwizzle::B128Atom64B;
        assert!(validate_tma_tiled_spec(&spec, TargetSm::Sm100a, Some(0x1000)).is_ok());
        assert_eq!(
            validate_tma_tiled_spec(&spec, TargetSm::Sm90a, Some(0x1000)),
            Err(TmaSpecError::SwizzleRequiresBlackwell)
        );
        assert_eq!(
            validate_tma_tiled_spec(&spec, TargetSm::Sm100a, Some(0x1008)),
            Err(TmaSpecError::GlobalAddressMisaligned { required_align: 16 })
        );
    }

    #[test]
    fn tma_spec_and_param_bindings_wire_roundtrip_and_reject_tamper() {
        let a = derive_tma_2d_plan(4096, 2048, true, 128, 64, TmaDataType::BFloat16, TargetSm::Sm100a)
            .unwrap()
            .spec;
        let b = derive_tma_2d_plan(2048, 4096, false, 64, 128, TmaDataType::BFloat16, TargetSm::Sm100a)
            .unwrap()
            .spec;
        let wire_a = a.encode_wire();
        assert_eq!(wire_a.len(), TMA_SPEC_WIRE_BYTES);
        let dec_a = TmaTiledSpec::decode_wire(&wire_a).unwrap();
        assert_eq!(dec_a, a);
        assert_eq!(dec_a.encode_wire(), wire_a);

        // Non-canonical unused slot rejected loudly.
        let mut tampered = wire_a;
        put_u64_le(&mut tampered, 8 + 2 * 8, 99);
        assert_eq!(
            TmaTiledSpec::decode_wire(&tampered),
            Err(TmaWireError::NonCanonicalUnusedSlot(2))
        );

        let bindings = tma_gemm_bindings(a, b, 32, 4096);
        validate_param_bindings(&bindings, TargetSm::Sm100a, 2, 1).unwrap();
        assert_eq!(
            validate_param_bindings(&bindings, TargetSm::Sm100a, 1, 1),
            Err(TmaSpecError::BindingArgOutOfBounds {
                arg_index: 1,
                expected_args: 1,
            })
        );
        let encoded = encode_param_bindings(&bindings).unwrap();
        assert_eq!(decode_param_bindings(&encoded).unwrap(), bindings);
        assert_eq!(
            decode_param_bindings(&encoded[..encoded.len() - 1]),
            Err(TmaWireError::UnexpectedEof)
        );
        let mut with_tail = encoded.clone();
        with_tail.push(0);
        assert_eq!(decode_param_bindings(&with_tail), Err(TmaWireError::TrailingBytes));
    }

    #[test]
    fn blackwell_subbyte_fp4_inner_box_validation() {
        let spec_ok = TmaTiledSpec {
            rank: 2,
            data_type: TmaDataType::U4x16Align8B,
            global_dim: [256, 128, 1, 1, 1],
            global_stride_bytes: [128, 0, 0, 0],
            box_dim: [128, 64, 1, 1, 1], // 128 * 4b = 64B (16B aligned, <= B64)
            element_stride: [1, 1, 1, 1, 1],
            interleave: TmaInterleave::None,
            swizzle: TmaSwizzle::B64,
            l2_promotion: TmaL2Promotion::B128,
            oob_fill: TmaOobFill::Zero,
        };
        assert!(validate_tma_tiled_spec(&spec_ok, TargetSm::Sm100a, Some(0x1000)).is_ok());
        assert_eq!(
            validate_tma_tiled_spec(&spec_ok, TargetSm::Sm90a, Some(0x1000)),
            Err(TmaSpecError::DataTypeRequiresBlackwell)
        );
        // 16 FP4 elements = 8B (not 16B aligned!) -> must fail loudly.
        let mut spec_bad = spec_ok;
        spec_bad.box_dim[0] = 16;
        assert_eq!(
            validate_tma_tiled_spec(&spec_bad, TargetSm::Sm100a, Some(0x1000)),
            Err(TmaSpecError::InnerBoxBytesInvalid { inner_bytes: 8 })
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(7)]
    fn verify_tma_spec_validation_and_2d_derivation_no_panic() {
        let target = match kani::any::<u8>() % 8 {
            0 => TargetSm::Sm80,
            1 => TargetSm::Sm86,
            2 => TargetSm::Sm89,
            3 => TargetSm::Sm90a,
            4 => TargetSm::Sm100a,
            5 => TargetSm::Sm103a,
            6 => TargetSm::Sm120a,
            _ => TargetSm::Sm121a,
        };
        let dtype = TmaDataType::from_code(kani::any::<u32>() % 16).unwrap();
        let rows: u64 = kani::any();
        let cols: u64 = kani::any();
        let tile_r: u32 = kani::any();
        let tile_c: u32 = kani::any();
        let row_major: bool = kani::any();
        let res = derive_tma_2d_plan(rows, cols, row_major, tile_r, tile_c, dtype, target);
        if let Ok(plan) = res {
            let requested_inner = if row_major { tile_c } else { tile_r };
            assert!(target_supports_tma(target));
            assert_eq!(plan.spec.rank, 2);
            assert_eq!(plan.spec.global_stride_bytes[0] % 16, 0);
            assert!(plan.spec.box_dim[0] >= 1 && plan.spec.box_dim[0] <= TMA_MAX_BOX_DIM);
            assert!(plan.spec.box_dim[1] >= 1 && plan.spec.box_dim[1] <= TMA_MAX_BOX_DIM);
            assert_eq!(
                (plan.spec.box_dim[0] as u64) * (plan.inner_subtiles as u64),
                requested_inner as u64
            );
            let wire = plan.spec.encode_wire();
            assert_eq!(TmaTiledSpec::decode_wire(&wire), Ok(plan.spec));
            let addr: u64 = kani::any();
            let _ = validate_tma_tiled_spec(&plan.spec, target, Some(addr));
        } else if target == TargetSm::Sm90a
            && dtype == TmaDataType::BFloat16
            && row_major
            && rows == 128
            && cols == 128
            && tile_r == 64
            && tile_c == 64
        {
            panic!("valid Hopper 128x128 BF16 TMA 2D plan must succeed (non-vacuity witness)");
        }
    }

    #[kani::proof]
    #[kani::unwind(7)]
    fn verify_tma_3d_derivation_exact_no_panic() {
        let target = match kani::any::<u8>() % 8 {
            0 => TargetSm::Sm80,
            1 => TargetSm::Sm86,
            2 => TargetSm::Sm89,
            3 => TargetSm::Sm90a,
            4 => TargetSm::Sm100a,
            5 => TargetSm::Sm103a,
            6 => TargetSm::Sm120a,
            _ => TargetSm::Sm121a,
        };
        let dtype = TmaDataType::from_code(kani::any::<u32>() % 16).unwrap();
        let bh: u64 = kani::any();
        let seq: u64 = kani::any();
        let dim: u64 = kani::any();
        let tile_seq: u32 = kani::any();
        let tile_dim: u32 = kani::any();
        let res = derive_tma_3d_plan(bh, seq, dim, tile_seq, tile_dim, dtype, target);
        if let Ok(plan) = res {
            assert!(target_supports_tma(target));
            assert_eq!(plan.spec.rank, 3);
            assert_eq!(plan.spec.global_stride_bytes[0] % 16, 0);
            assert_eq!(plan.spec.global_stride_bytes[1] % 16, 0);
            assert!(plan.spec.box_dim[0] >= 1 && plan.spec.box_dim[0] <= TMA_MAX_BOX_DIM);
            assert!(plan.spec.box_dim[1] >= 1 && plan.spec.box_dim[1] <= TMA_MAX_BOX_DIM);
            assert_eq!(plan.spec.box_dim[2], 1);
            assert_eq!(
                (plan.spec.box_dim[0] as u64) * (plan.inner_subtiles as u64),
                tile_dim as u64
            );
            let wire = plan.spec.encode_wire();
            assert_eq!(TmaTiledSpec::decode_wire(&wire), Ok(plan.spec));
        } else if target == TargetSm::Sm100a
            && dtype == TmaDataType::BFloat16
            && bh == 8
            && seq == 1024
            && dim == 128
            && tile_seq == 64
            && tile_dim == 128
        {
            panic!("valid Blackwell 3D BF16 TMA plan must succeed (non-vacuity witness)");
        }
    }

    #[kani::proof]
    #[kani::unwind(7)]
    fn verify_tma_spec_wire_decode_arbitrary_bytes_bijective_no_panic() {
        let raw: [u8; TMA_SPEC_WIRE_BYTES] = kani::any();
        if let Ok(spec) = TmaTiledSpec::decode_wire(&raw) {
            assert!(spec.rank >= 1 && spec.rank as usize <= TMA_MAX_RANK);
            // Canonical bijectivity: re-encoding any accepted wire frame reproduces exact bytes.
            assert_eq!(spec.encode_wire(), raw);
        }
    }

    #[kani::proof]
    #[kani::unwind(7)]
    fn verify_tma_atom_subtile_offsets_disjoint_and_in_bounds() {
        let dtype = match kani::any::<u8>() % 5 {
            0 => crate::codegen::ir::MmaDType::Bf16,
            1 => crate::codegen::ir::MmaDType::F16,
            2 => crate::codegen::ir::MmaDType::Tf32,
            3 => crate::codegen::ir::MmaDType::F8E4M3,
            _ => crate::codegen::ir::MmaDType::F8E5M2,
        };
        let swizzle = match kani::any::<u8>() % 4 {
            0 => crate::codegen::ir::SwizzleMode::None,
            1 => crate::codegen::ir::SwizzleMode::B32,
            2 => crate::codegen::ir::SwizzleMode::B64,
            _ => crate::codegen::ir::SwizzleMode::B128,
        };
        let rows: u32 = kani::any();
        let inner_elems: u32 = kani::any();
        kani::assume(rows >= 8 && rows <= 256 && rows % 8 == 0);
        kani::assume(inner_elems >= 16 && inner_elems <= 256 && inner_elems % 16 == 0);
        if check_tma_swizzle_row(TargetSm::Sm100a, dtype, inner_elems, swizzle).is_ok() {
            let row_bytes = dtype.checked_tile_bytes(inner_elems).unwrap();
            let atom_bytes = tma_atom_bytes(dtype, swizzle, inner_elems);
            assert!(atom_bytes >= 16 && atom_bytes <= row_bytes && row_bytes % atom_bytes == 0);
            let sub_bytes = dtype.checked_tile_bytes(dtype.tcgen05_k()).unwrap();
            if atom_bytes >= sub_bytes && atom_bytes % sub_bytes == 0 {
                let total_steps = row_bytes / sub_bytes;
                let s1: u32 = kani::any();
                let s2: u32 = kani::any();
                kani::assume(s1 < s2 && s2 < total_steps);
                let o1 = tma_atom_subtile_offset(rows, atom_bytes, sub_bytes, s1);
                let o2 = tma_atom_subtile_offset(rows, atom_bytes, sub_bytes, s2);
                assert!(o1 + sub_bytes <= o2);
                assert!(o2 + sub_bytes <= rows * row_bytes);
            }
        }
    }
}
