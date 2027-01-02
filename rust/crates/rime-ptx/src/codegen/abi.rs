//! Formal Stage 4 kernel ABI specification, wire codec, PTX header cross-check, and complete
//! binding/contract/geometry/alias validation (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth shared between:
//! - Stage 4 Rust codegen emitters (`reduction`, `gemm`, `attention`, `recurrence`), which derive
//!   exact formal roles, operand/result dtype/rank/extent contracts, scalar bounds, permitted
//!   aliases, and launch geometry directly from their legalized kernel spec;
//! - `rime-ffi` (`LaunchRecord.abi_spec` authenticated into `image_digest`, preserved through
//!   `KernelBundle` v4, and validated at `INSTANTIATE`, `EXECUTE`, and `RECORD`);
//! - Python `dew._rime.codegen` (`compile_codegen_kernel` and `invoke_stage4_kernel` via PyO3).

use rime_facts::TargetSm;

use crate::codegen::ir::{MmaDType, SwizzleMode};
use crate::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaDataType, TmaInterleave, TmaL2Promotion,
    TmaOobFill, TmaSpecError, TmaSwizzle, TmaTiledSpec, select_inner_box_swizzle_with_override,
    validate_tma_tiled_spec,
};
/// Architectural CUDA grid dimension limits shared across `sm_80..sm_121a` (matching
/// `XLA_FFI_Dim3`'s signed 32-bit fields).
pub const CUDA_MAX_GRID_X: u32 = i32::MAX as u32;
pub const CUDA_MAX_GRID_Y: u32 = 65_535;
pub const CUDA_MAX_GRID_Z: u32 = 65_535;

const ABI_MAGIC: &[u8; 4] = b"RABI";
const ABI_VERSION: u8 = 7;
mod params;
pub use params::CUDA_PARAMETER_BYTES;

/// Address parameters use the target's 64-bit pointer representation.
pub const fn pointer_slots() -> usize {
    CUDA_PARAMETER_BYTES as usize / size_of::<u64>()
}

/// Verified Programmatic Dependent Launch (PDL) roles for one CUDA kernel entry point.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PdlRoles {
    /// Entry executes `griddepcontrol.launch_dependents` (may release dependent kernels early).
    pub producer: bool,
    /// Entry executes `griddepcontrol.wait` (safely defers reads until predecessor signals).
    pub consumer: bool,
}

impl PdlRoles {
    pub const NONE: Self = Self { producer: false, consumer: false };
    pub const BOTH: Self = Self { producer: true, consumer: true };

    #[inline]
    pub const fn any(self) -> bool {
        self.producer || self.consumer
    }

    #[inline]
    pub const fn to_bits(self) -> u8 {
        (self.producer as u8) | ((self.consumer as u8) << 1)
    }

    #[inline]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits & !0x03 != 0 {
            None
        } else {
            Some(Self {
                producer: (bits & 0x01) != 0,
                consumer: (bits & 0x02) != 0,
            })
        }
    }
}

/// Whether `target` supports Hopper/Blackwell Programmatic Dependent Launch (`griddepcontrol`, sm_90+).
#[inline]
pub const fn target_supports_pdl(target: TargetSm) -> bool {
    matches!(target.compute_capability(), Some((major, _)) if major >= 9)
}

/// Extracts [`PdlRoles`] strictly within the balanced `{ ... }` body of `.entry <symbol>` using
/// proper PTX tokenization (skipping `//` line comments, `/* ... */` block comments, and `"..."`
/// string literals both before and inside the entry, matching exact standalone
/// `griddepcontrol.launch_dependents` / `griddepcontrol.wait` instruction tokens).
pub fn ptx_entry_pdl_roles(ptx: &str, symbol: &str) -> PdlRoles {
    let bytes = ptx.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let is_ident = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.' | b'%');
    let next_token = |idx: &mut usize| -> Option<&str> {
        while *idx < len {
            let b = bytes[*idx];
            if b.is_ascii_whitespace() {
                *idx += 1;
                continue;
            }
            if b == b'/' && *idx + 1 < len && bytes[*idx + 1] == b'/' {
                *idx += 2;
                while *idx < len && bytes[*idx] != b'\n' {
                    *idx += 1;
                }
                continue;
            }
            if b == b'/' && *idx + 1 < len && bytes[*idx + 1] == b'*' {
                *idx += 2;
                while *idx + 1 < len && !(bytes[*idx] == b'*' && bytes[*idx + 1] == b'/') {
                    *idx += 1;
                }
                *idx = (*idx + 2).min(len);
                continue;
            }
            if b == b'"' {
                *idx += 1;
                while *idx < len {
                    if bytes[*idx] == b'\\' && *idx + 1 < len {
                        *idx += 2;
                    } else if bytes[*idx] == b'"' {
                        *idx += 1;
                        break;
                    } else {
                        *idx += 1;
                    }
                }
                continue;
            }
            let start = *idx;
            if is_ident(b) {
                while *idx < len && is_ident(bytes[*idx]) {
                    *idx += 1;
                }
            } else {
                *idx += 1;
            }
            return Some(&ptx[start..*idx]);
        }
        None
    };

    while let Some(tok) = next_token(&mut i) {
        if tok != ".entry" {
            continue;
        }
        let Some(name) = next_token(&mut i) else {
            break;
        };
        if name != symbol {
            continue;
        }
        let mut found_body = false;
        while let Some(t) = next_token(&mut i) {
            if t == "{" {
                found_body = true;
                break;
            }
            if t == ";" {
                break;
            }
        }
        if !found_body {
            continue;
        }
        let mut depth = 1usize;
        let mut roles = PdlRoles::NONE;
        while depth > 0 {
            let Some(t) = next_token(&mut i) else {
                break;
            };
            match t {
                "{" => depth += 1,
                "}" => depth -= 1,
                "griddepcontrol.launch_dependents" => roles.producer = true,
                "griddepcontrol.wait" => roles.consumer = true,
                _ => {}
            }
        }
        return roles;
    }
    PdlRoles::NONE
}

/// Canonical length-delimited BLAKE3 fingerprint of emitted PTX source text, matching
/// `rime_canon::framing::blake3_domain(b"dew.ptx.source.v1", ptx_text.as_bytes())`.
pub fn compute_ptx_blake3(ptx_text: &str) -> [u8; 32] {
    let domain = b"dew.ptx.source.v1";
    let data = ptx_text.as_bytes();
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(domain.len() as u64).to_le_bytes());
    hasher.update(domain);
    hasher.update(&(data.len() as u64).to_le_bytes());
    hasher.update(data);
    *hasher.finalize().as_bytes()
}

/// Maps an MMA operand dtype to its hardware TMA tensor-map data encoding.
/// Packed sub-byte FP4 (`NvFp4` / `MxFp4`, 2 contiguous nibbles per byte) uses byte-addressed
/// `Uint8` TMA with halved inner box/global extents so TMA swizzle atoms match `U4x16Align8B`
/// byte-for-byte while staying natively representable in XLA `se::gpu::TmaDescriptor`.
#[inline]
pub const fn mma_dtype_to_tma_dtype(dt: MmaDType) -> TmaDataType {
    match dt {
        MmaDType::Bf16 => TmaDataType::BFloat16,
        MmaDType::F16 => TmaDataType::Float16,
        MmaDType::Tf32 => TmaDataType::TFloat32,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 => {
            TmaDataType::Uint8
        }
    }
}

/// Maps a codegen swizzle mode to its hardware TMA swizzle encoding.
#[inline]
pub const fn swizzle_mode_to_tma_swizzle(swz: SwizzleMode) -> TmaSwizzle {
    match swz {
        SwizzleMode::None => TmaSwizzle::None,
        SwizzleMode::B32 => TmaSwizzle::B32,
        SwizzleMode::B64 => TmaSwizzle::B64,
        SwizzleMode::B128 => TmaSwizzle::B128,
    }
}

/// Exact hardware TMA descriptor contract bound to one `TmaInput`/`TmaOutput` kernel parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormalTmaExpectation {
    pub param_index: u16,
    pub rank: u8,
    pub data_type: TmaDataType,
    pub box_dim: [u32; 5],
    pub element_stride: [u32; 5],
    pub swizzle: TmaSwizzle,
    pub interleave: TmaInterleave,
    pub oob_fill: TmaOobFill,
}

/// Derives the exact `FormalTmaExpectation` matching `derive_tma_{2d,3d}_plan_with_swizzle`
/// for an explicit `TmaDataType` (used for both `TmaInput` and `TmaOutput` descriptors such as
/// F32/BF16/F16/FP8 TMA stores).
pub fn derive_expected_tma_spec_with_dtype(
    param_index: u16,
    rank: u8,
    outer_box: u32,
    inner_box: u32,
    data_type: TmaDataType,
    swizzle: SwizzleMode,
) -> Result<FormalTmaExpectation, String> {
    if rank != 2 && rank != 3 {
        return Err(format!("FormalTmaExpectation expects rank 2 or 3, got {rank}"));
    }
    if outer_box == 0 || outer_box > crate::codegen::tma::TMA_MAX_BOX_DIM {
        return Err(format!(
            "TMA outer_box {outer_box} for param #{param_index} exceeds hardware limit 1..={}",
            crate::codegen::tma::TMA_MAX_BOX_DIM
        ));
    }
    let swz = swizzle_mode_to_tma_swizzle(swizzle);
    let (eff_inner_box, _subtiles, eff_swz) =
        select_inner_box_swizzle_with_override(inner_box, data_type, Some(swz))
            .map_err(|e| format!("failed to derive FormalTmaExpectation for param #{param_index}: {e:?}"))?;
    Ok(FormalTmaExpectation {
        param_index,
        rank,
        data_type,
        box_dim: [eff_inner_box, outer_box, 1, 1, 1],
        element_stride: [1, 1, 1, 1, 1],
        swizzle: eff_swz,
        interleave: TmaInterleave::None,
        oob_fill: TmaOobFill::Zero,
    })
}

/// Derives the exact `FormalTmaExpectation` matching `derive_tma_{2d,3d}_plan_with_swizzle`
/// so launch-time TMA descriptor checks verify copy box, encoding, element stride, swizzle,
/// interleave, and OOB fill directly against what the emitted PTX expects.
pub fn derive_expected_tma_spec(
    param_index: u16,
    rank: u8,
    outer_box: u32,
    inner_box: u32,
    mma_dtype: MmaDType,
    swizzle: SwizzleMode,
) -> Result<FormalTmaExpectation, String> {
    if mma_dtype.is_block_scaled_fp4() && !inner_box.is_multiple_of(2) {
        return Err(format!("sub-byte FP4 TMA inner_box {inner_box} for param #{param_index} must be even"));
    }
    let data_type = mma_dtype_to_tma_dtype(mma_dtype);
    let req_inner_box = crate::codegen::tma::tma_physical_inner_elems(mma_dtype, inner_box);
    derive_expected_tma_spec_with_dtype(param_index, rank, outer_box, req_inner_box, data_type, swizzle)
}

/// The map of a head's rows of `[B, S, H, D]` (rank 4): `rows` tokens of one head, `inner_box` wide, which lands in shared
/// memory as the box of `[BH, S, D]` does (`derive_expected_tma_spec`).
pub fn derive_expected_head_tma_spec(
    param_index: u16,
    rows: u32,
    inner_box: u32,
    mma_dtype: MmaDType,
    swizzle: SwizzleMode,
) -> Result<FormalTmaExpectation, String> {
    let rows_of_heads = derive_expected_tma_spec(param_index, 3, rows, inner_box, mma_dtype, swizzle)?;
    let [inner, rows, ..] = rows_of_heads.box_dim;
    Ok(FormalTmaExpectation { rank: 4, box_dim: [inner, 1, rows, 1, 1], ..rows_of_heads })
}

#[inline]
pub const fn dtype_bit(dt: BufferDType) -> u16 {
    1u16 << (dt as u8)
}

#[inline]
pub const fn mma_dtype_mask(dt: MmaDType) -> u16 {
    match dt {
        MmaDType::Bf16 => dtype_bit(BufferDType::Bf16),
        MmaDType::F16 => dtype_bit(BufferDType::F16),
        MmaDType::Tf32 => dtype_bit(BufferDType::F32),
        MmaDType::F8E4M3 => dtype_bit(BufferDType::F8E4M3Fn),
        MmaDType::F8E5M2 => dtype_bit(BufferDType::F8E5M2),
        MmaDType::NvFp4 | MmaDType::MxFp4 => {
            dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F4E2M1Fn)
        }
    }
}

/// Number of logical elements stored per storage element for `buf_dtype` under `subbyte_fp4`.
#[inline]
pub const fn logical_pack_factor(buf_dtype: BufferDType, subbyte_fp4: bool) -> u64 {
    if subbyte_fp4 && matches!(buf_dtype, BufferDType::U8) {
        2
    } else {
        1
    }
}

/// Formal role and buffer index bound to one PTX `.param` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormalParamRole {
    DeviceArg(u16),
    DeviceRet(u16),
    TmaInput(u16),
    TmaOutput(u16),
    ScalarU32,
    ScalarU64,
    ScalarF32,
    ScalarF64,
    Scratch(u16),
}

/// Packed PTX argument footprint. A successful result also proves
/// that the parameter count fits a u16, even for all 32-bit scalars.
pub fn parameter_bytes(roles: impl IntoIterator<Item = FormalParamRole>) -> Option<u16> {
    roles.into_iter().try_fold(0, |used, role| {
        use FormalParamRole::*;
        let (size, alignment) = match role {
            ScalarU32 | ScalarF32 => (4, 4),
            DeviceArg(_) | DeviceRet(_) | Scratch(_) | ScalarU64 | ScalarF64 => (8, 8),
            TmaInput(_) | TmaOutput(_) => (
                super::tma::TMA_DESCRIPTOR_BYTES as u16, super::tma::TMA_DESCRIPTOR_ALIGN as u16,
            ),
        };
        params::parameter_end(used, size, alignment)
    })
}

impl FormalParamRole {
    pub fn signature_tag(self) -> String {
        match self {
            Self::DeviceArg(i) => format!("device_arg:{i}"),
            Self::DeviceRet(i) => format!("device_ret:{i}"),
            Self::TmaInput(i) => format!("tma_input:{i}"),
            Self::TmaOutput(i) => format!("tma_output:{i}"),
            Self::ScalarU32 => "u32".into(),
            Self::ScalarU64 => "u64".into(),
            Self::ScalarF32 => "f32".into(),
            Self::ScalarF64 => "f64".into(),
            Self::Scratch(i) => format!("scratch:{i}"),
        }
    }

    pub const fn matches_binding(self, b: &KernelParamBinding) -> bool {
        match (self, b) {
            (Self::DeviceArg(e), KernelParamBinding::DeviceArg(g)) => e == *g,
            (Self::DeviceRet(e), KernelParamBinding::DeviceRet(g)) => e == *g,
            (Self::TmaInput(e), KernelParamBinding::TmaInput { arg_index, .. }) => e == *arg_index,
            (Self::TmaOutput(e), KernelParamBinding::TmaOutput { ret_index, .. }) => {
                e == *ret_index
            }
            (Self::ScalarU32, KernelParamBinding::ScalarU32(_)) => true,
            (Self::ScalarU64, KernelParamBinding::ScalarU64(_)) => true,
            (Self::ScalarF32, KernelParamBinding::ScalarF32Bits(_)) => true,
            (Self::ScalarF64, KernelParamBinding::ScalarF64Bits(_)) => true,
            (Self::Scratch(e), KernelParamBinding::Scratch(g)) => e == *g,
            _ => false,
        }
    }
}

/// Multiplicative factor contributing to a scratch view's exact required byte span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScratchFactor {
    One,
    Fixed(u64),
    ArgDim { arg: u16, dim: u8 },
    CeilDivArgDim { arg: u16, dim: u8, div: u32 },
    RetDim { ret: u16, dim: u8 },
    GridDim(u8),
    /// The product of `count` of an argument's dims from `first`: whole rows of it, each of its own.
    ArgDims { arg: u16, first: u8, count: u8 },
    /// An argument dimension minus a constant positive offset (e.g. `offsets.len() - 1 = groups`).
    SubArgDim { arg: u16, dim: u8, sub: u32 },
}

/// Formal contract on one kernel-declared scratch buffer view (`FormalParamRole::Scratch(idx)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormalScratchSpec {
    /// Minimum required base-address alignment in bytes (a power of two).
    pub min_align: u32,
    /// Exact required byte span (`size_factors[0] * size_factors[1] * size_factors[2] * size_factors[3]`).
    pub size_factors: [ScratchFactor; 4],
    /// Whether this launch reads or performs read-modify-write atomics on this scratch view
    /// before writing it (requires prior producer coverage or `ScratchZeroRegion` in multi-launch).
    pub needs_initialized: bool,
    /// Whether this launch writes this scratch view. When `writes_output && !needs_initialized`,
    /// `protocol.rs` proves every byte in `[0, span)` is written.
    pub writes_output: bool,
    /// Whether every byte in `[0, span)` is written at most once across all threads and clusters
    /// (disjoint producer planes such as ordered Split-K). Requires `writes_output && !needs_initialized`;
    /// `protocol.rs` proves neither cross-cluster nor intra-cluster writes overlap any byte.
    pub unique_writes: bool,
}

impl FormalScratchSpec {
    /// Constructs a scratch contract with `unique_writes: false` (chain `.unique_writes()` for
    /// write-once producer planes).
    pub const fn new(
        min_align: u32,
        size_factors: [ScratchFactor; 4],
        needs_initialized: bool,
        writes_output: bool,
    ) -> Self {
        Self { min_align, size_factors, needs_initialized, writes_output, unique_writes: false }
    }

    /// Convenience constructor for a fixed-byte-span scratch contract.
    pub const fn fixed(
        min_align: u32,
        size_bytes: u64,
        needs_initialized: bool,
        writes_output: bool,
    ) -> Self {
        Self::new(
            min_align,
            [
                ScratchFactor::Fixed(size_bytes),
                ScratchFactor::One,
                ScratchFactor::One,
                ScratchFactor::One,
            ],
            needs_initialized,
            writes_output,
        )
    }

    /// Marks this uninitialized producer scratch as write-once across all threads and clusters.
    pub const fn unique_writes(mut self) -> Self {
        self.unique_writes = true;
        self
    }

    /// Evaluates the exact required byte span of this scratch view for concrete launch operands,
    /// results, and grid dimensions.
    pub fn eval_size_bytes(
        &self,
        args: &[BufferContract],
        rets: &[BufferContract],
        grid: [u32; 3],
    ) -> Result<u64, String> {
        let mut total: u64 = 1;
        for factor in self.size_factors {
            let v: u64 = match factor {
                ScratchFactor::One => 1,
                ScratchFactor::Fixed(n) => {
                    if n == 0 {
                        return Err("FormalScratchSpec Fixed(0) factor".into());
                    }
                    n
                }
                ScratchFactor::ArgDim { arg, dim } => {
                    let b = args.get(usize::from(arg)).ok_or_else(|| {
                        format!(
                            "FormalScratchSpec ArgDim arg {arg} out of range ({})",
                            args.len()
                        )
                    })?;
                    if dim >= b.rank {
                        return Err(format!(
                            "FormalScratchSpec ArgDim dim {dim} >= arg {arg} rank {}",
                            b.rank
                        ));
                    }
                    b.dims[usize::from(dim)]
                }
                ScratchFactor::ArgDims { arg, first, count } => {
                    let b = args
                        .get(usize::from(arg))
                        .ok_or_else(|| format!("FormalScratchSpec ArgDims arg {arg} out of range ({})", args.len()))?;
                    let dims = usize::from(first)..usize::from(first) + usize::from(count);
                    if count == 0 || dims.end > usize::from(b.rank) {
                        return Err(format!("FormalScratchSpec ArgDims {dims:?} past arg {arg} rank {}", b.rank));
                    }
                    b.dims[dims].iter().product()
                }
                ScratchFactor::SubArgDim { arg, dim, sub } => {
                    let b = args.get(usize::from(arg)).ok_or_else(|| {
                        format!(
                            "FormalScratchSpec SubArgDim arg {arg} out of range ({})",
                            args.len()
                        )
                    })?;
                    if dim >= b.rank {
                        return Err(format!(
                            "FormalScratchSpec SubArgDim dim {dim} >= arg {arg} rank {}",
                            b.rank
                        ));
                    }
                    b.dims[usize::from(dim)]
                        .checked_sub(u64::from(sub))
                        .ok_or_else(|| {
                            format!(
                                "FormalScratchSpec SubArgDim arg {arg} dim {dim} ({}) < sub {sub}",
                                b.dims[usize::from(dim)]
                            )
                        })?
                }
                ScratchFactor::CeilDivArgDim { arg, dim, div } => {
                    if div == 0 {
                        return Err("FormalScratchSpec CeilDivArgDim div == 0".into());
                    }
                    let b = args.get(usize::from(arg)).ok_or_else(|| {
                        format!(
                            "FormalScratchSpec CeilDivArgDim arg {arg} out of range ({})",
                            args.len()
                        )
                    })?;
                    if dim >= b.rank {
                        return Err(format!(
                            "FormalScratchSpec CeilDivArgDim dim {dim} >= arg {arg} rank {}",
                            b.rank
                        ));
                    }
                    b.dims[usize::from(dim)].div_ceil(u64::from(div))
                }
                ScratchFactor::RetDim { ret, dim } => {
                    let b = rets.get(usize::from(ret)).ok_or_else(|| {
                        format!(
                            "FormalScratchSpec RetDim ret {ret} out of range ({})",
                            rets.len()
                        )
                    })?;
                    if dim >= b.rank {
                        return Err(format!(
                            "FormalScratchSpec RetDim dim {dim} >= ret {ret} rank {}",
                            b.rank
                        ));
                    }
                    b.dims[usize::from(dim)]
                }
                ScratchFactor::GridDim(axis) => {
                    let g = grid.get(usize::from(axis)).copied().ok_or_else(|| {
                        format!("FormalScratchSpec GridDim axis {axis} >= 3")
                    })?;
                    u64::from(g)
                }
            };
            if v == 0 {
                return Err("FormalScratchSpec factor evaluated to 0".into());
            }
            total = total
                .checked_mul(v)
                .ok_or_else(|| "FormalScratchSpec byte span overflow".to_string())?;
        }
        Ok(total)
    }
}

/// Per-dimension shape constraint on a formal operand or result buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimConstraint {
    AnyPos,
    Fixed(u64),
    MultipleOf(u32),
    LogicalMultipleOf(u32),
    LogicalFixed(u64),
    EqArgDim { arg: u16, dim: u8 },
    DivArgDim { arg: u16, dim: u8, div: u16 },
    MulDivArgDim { arg: u16, dim: u8, mul: u16, div: u16 },
    EqRetDim { ret: u16, dim: u8 },
    AtLeast(u32),
    /// Exact `val >= min && val % mul == 0` (e.g., grouped router `E >= G * min_per_group` with `E % G == 0`).
    AtLeastMultipleOf { min: u32, mul: u32 },
    /// Exact `val == arg[arg].dim[dim] + add` (e.g., `offsets[G + 1]` in grouped GEMM).
    AddArgDim { arg: u16, dim: u8, add: u16 },
    /// Exact `logical(arg[arg].dim[dim])` divisible by `div` and `val == logical / div`
    /// (works identically for packed `U8` and native `F4E2M1Fn` block-scaled inputs).
    LogicalDivArgDim { arg: u16, dim: u8, div: u16 },
    /// Exact `arg[arg].dim[dim] > sub` and `val == (arg[arg].dim[dim] - sub) * mul`
    /// (e.g., `dW[splits * G, N, K]` where `G = offsets.len() - 1`).
    SubMulArgDim { arg: u16, dim: u8, sub: u16, mul: u16 },
    /// Exact `val == ceil(arg[arg].dim[dim] / div)` (e.g., vocab-tiled `LinearCe` summaries
    /// `[ceil(V / tile_n), M]`).
    CeilDivArgDim { arg: u16, dim: u8, div: u16 },
    /// Exact `val > 0 && arg[arg].dim[dim] > 0 && val % arg[arg].dim[dim] == 0`
    /// (e.g., routed decode `routes[M_out]` requiring integral positive `slots = M_out / M_src`).
    MultipleOfArgDim { arg: u16, dim: u8 },
    /// Exact `val == ceil(logical(arg[arg].dim[dim]) / div)` (e.g., tiled block-scale K tiles
    /// `ceil((K / blk) / 4)` working uniformly for packed `U8` FP4 and `F8E4M3Fn` inputs).
    LogicalCeilDivArgDim { arg: u16, dim: u8, div: u16 },
    /// Exact `val == ceil(arg[arg].dim[dim] / div) * mul` (e.g., a chunked recurrence's states
    /// `[BH, ceil(T / C) * Dk, Bv]`, a state of `Dk` rows each chunk of a sequence ending in a tail).
    CeilDivMulArgDim { arg: u16, dim: u8, div: u16, mul: u16 },
}

/// Formal contract on one operand or result buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormalBufferSpec {
    pub dtype_mask: u16,
    /// Required exact rank (`None` allows any rank 1..=5 with non-zero extents, e.g. unused `g`).
    pub rank: Option<u8>,
    pub dims: [DimConstraint; 5],
    /// When `Some(arg_i)`, this buffer's `BufferDType` must exactly equal `arg_contracts[arg_i].dtype`.
    pub same_dtype_as_arg: Option<u16>,
}

/// Validation rule for one scalar `.param` binding (parallel to `FormalKernelAbi::param_roles`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarParamRule {
    Any,
    EqArgDim { arg: u16, dim: u8 },
    EqArgDiv { arg: u16, dim: u8, div: u32 },
    EqArgLogicalDiv { arg: u16, dim: u8, div: u32 },
    /// Exact `val == arg[arg].dim[dim] - sub` (requiring `arg[arg].dim[dim] > sub`).
    SubArgDim { arg: u16, dim: u8, sub: u32 },
    /// Exact compile-time constant integer value.
    Fixed(u32),
}

/// Validation rule for one grid dimension (`grid[0..3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GridDimRule {
    Fixed(u32),
    EqArgDim { arg: u16, dim: u8 },
    CeilDivArgDim { arg: u16, dim: u8, div: u32, mul: u32 },
    EqRetDim { ret: u16, dim: u8 },
    /// Clamped tile grid `min(ceil(arg[arg].dim[dim] / div) * mul, max)` for grid-strided kernels.
    CeilDivArgDimClamped { arg: u16, dim: u8, div: u32, mul: u32, max: u32 },
}

/// Explicit buffer aliasing permission between operand `arg_index` and result `ret_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AliasRule {
    pub arg_index: u16,
    pub ret_index: u16,
    pub required: bool,
}

/// Bytes that the address of each buffer has to be a multiple of, for each argument, result, and scratch buffer:
/// what a kernel moves there at once without looking at the address first, and at least one element. `certify_kernel` finds them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct BufferStarts {
    pub args: Vec<u8>,
    pub rets: Vec<u8>,
    pub scratches: Vec<u8>,
}

/// Complete formal ABI bound to a compiled Stage 4 kernel image and persisted in `KernelBundle` v4.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FormalKernelAbi {
    pub param_roles: Vec<FormalParamRole>,
    pub scalar_rules: Vec<ScalarParamRule>,
    pub tma_expectations: Vec<FormalTmaExpectation>,
    pub arg_specs: Vec<FormalBufferSpec>,
    pub ret_specs: Vec<FormalBufferSpec>,
    pub scratch_specs: Vec<FormalScratchSpec>,
    pub allowed_aliases: Vec<AliasRule>,
    /// Output buffer indices that MUST be zero-initialized before every launch (e.g. Split-K
    /// `red.global.add.f32` accumulators).
    pub zeroed_ret_indices: Vec<u16>,
    pub required_block: [u32; 3],
    pub required_cluster: [u32; 3],
    pub grid_rules: [GridDimRule; 3],
    pub smem_bytes: u32,
    pub subbyte_fp4: bool,
    pub starts: BufferStarts,
    pub ptx_blake3: [u8; 32],
}

impl FormalKernelAbi {
    /// Canonical parameter-role signature (`["device_arg:0", "device_ret:0", "u32", ...]`).
    pub fn param_signature(&self) -> Vec<String> {
        self.param_roles
            .iter()
            .map(|r| r.signature_tag())
            .collect()
    }

    /// Check the parameter segment before emission binds starts and PTX.
    pub fn validate_wire_counts(&self) -> Result<(), String> {
        if self.param_roles.len() != self.scalar_rules.len() {
            return Err("FormalKernelAbi param_roles/scalar_rules length mismatch".into());
        }
        if self.param_roles.is_empty() || [
            self.arg_specs.len(), self.ret_specs.len(), self.scratch_specs.len(),
            self.tma_expectations.len(), self.allowed_aliases.len(), self.zeroed_ret_indices.len(),
        ].into_iter().any(|n| u16::try_from(n).is_err()) {
            return Err("FormalKernelAbi table length out of range".into());
        }
        parameter_bytes(self.param_roles.iter().copied())
            .ok_or_else(|| format!("parameters exceed the {CUDA_PARAMETER_BYTES}-byte CUDA parameter segment"))?;
        Ok(())
    }

    /// Structural well-formedness check on the ABI itself (no out-of-range arg/ret refs, all
    /// outputs written, valid block/cluster dims).
    pub fn validate_self(&self) -> Result<(), String> {
        self.validate_wire_counts()?;
        for (i, s) in self.scratch_specs.iter().enumerate() {
            if !s.min_align.is_power_of_two() {
                return Err(format!(
                    "FormalKernelAbi scratch_specs[{i}].min_align={} must be a power of two",
                    s.min_align
                ));
            }
            if !s.needs_initialized && !s.writes_output {
                return Err(format!(
                    "FormalKernelAbi scratch_specs[{i}] neither reads nor writes"
                ));
            }
            if s.unique_writes && (!s.writes_output || s.needs_initialized) {
                return Err(format!(
                    "FormalKernelAbi scratch_specs[{i}].unique_writes requires writes_output && !needs_initialized"
                ));
            }
            for factor in s.size_factors {
                match factor {
                    ScratchFactor::One => {}
                    ScratchFactor::Fixed(0) => {
                        return Err(format!(
                            "FormalKernelAbi scratch_specs[{i}] has Fixed(0) factor"
                        ));
                    }
                    ScratchFactor::Fixed(_) => {}
                    ScratchFactor::ArgDim { arg, dim } => {
                        if usize::from(arg) >= self.arg_specs.len() || dim >= 5 {
                            return Err(format!(
                                "FormalKernelAbi scratch_specs[{i}] ArgDim({arg}, {dim}) out of range"
                            ));
                        }
                    }
                    ScratchFactor::ArgDims { arg, first, count } => {
                        if usize::from(arg) >= self.arg_specs.len() || count == 0 || usize::from(first) + usize::from(count) > 5 {
                            return Err(format!(
                                "FormalKernelAbi scratch_specs[{i}] ArgDims({arg}, {first}, {count}) out of range"
                            ));
                        }
                    }
                    ScratchFactor::SubArgDim { arg, dim, .. } => {
                        if usize::from(arg) >= self.arg_specs.len() || dim >= 5 {
                            return Err(format!(
                                "FormalKernelAbi scratch_specs[{i}] SubArgDim({arg}, {dim}) out of range"
                            ));
                        }
                    }
                    ScratchFactor::CeilDivArgDim { arg, dim, div } => {
                        if usize::from(arg) >= self.arg_specs.len() || dim >= 5 || div == 0 {
                            return Err(format!(
                                "FormalKernelAbi scratch_specs[{i}] CeilDivArgDim({arg}, {dim}, {div}) invalid"
                            ));
                        }
                    }
                    ScratchFactor::RetDim { ret, dim } => {
                        if usize::from(ret) >= self.ret_specs.len() || dim >= 5 {
                            return Err(format!(
                                "FormalKernelAbi scratch_specs[{i}] RetDim({ret}, {dim}) out of range"
                            ));
                        }
                    }
                    ScratchFactor::GridDim(axis) => {
                        if axis >= 3 {
                            return Err(format!(
                                "FormalKernelAbi scratch_specs[{i}] GridDim({axis}) out of range"
                            ));
                        }
                    }
                }
            }
        }
        for (i, &ret_idx) in self.zeroed_ret_indices.iter().enumerate() {
            if usize::from(ret_idx) >= self.ret_specs.len() {
                return Err(format!(
                    "FormalKernelAbi zeroed_ret_indices[{i}]={ret_idx} >= ret_specs.len()={}",
                    self.ret_specs.len()
                ));
            }
            if i > 0 && ret_idx <= self.zeroed_ret_indices[i - 1] {
                return Err("FormalKernelAbi zeroed_ret_indices must be strictly ascending".into());
            }
        }
        let starts = &self.starts;
        if starts.args.len() != self.arg_specs.len()
            || starts.rets.len() != self.ret_specs.len()
            || starts.scratches.len() != self.scratch_specs.len()
        {
            return Err("FormalKernelAbi starts must cover every buffer".into());
        }
        if !starts
            .args
            .iter()
            .chain(&starts.rets)
            .chain(&starts.scratches)
            .all(|bytes| bytes.is_power_of_two())
        {
            return Err("FormalKernelAbi starts must be powers of two".into());
        }
        if self.ptx_blake3 == [0u8; 32] {
            return Err("FormalKernelAbi ptx_blake3 must be bound to emitted PTX".into());
        }
        if self.required_block.contains(&0) || self.required_cluster.contains(&0) {
            return Err("FormalKernelAbi block/cluster dims must be > 0".into());
        }
        let n_args = self.arg_specs.len() as u16;
        let n_rets = self.ret_specs.len() as u16;
        let n_scratches = self.scratch_specs.len() as u16;
        let mut ret_written = vec![false; n_rets as usize];
        for (idx, role) in self.param_roles.iter().enumerate() {
            match *role {
                FormalParamRole::DeviceArg(a) | FormalParamRole::TmaInput(a) => {
                    if a >= n_args {
                        return Err(format!("param #{idx} arg index {a} >= {n_args}"));
                    }
                    if !matches!(self.scalar_rules[idx], ScalarParamRule::Any) {
                        return Err(format!("non-scalar param #{idx} has scalar rule"));
                    }
                }
                FormalParamRole::DeviceRet(r) | FormalParamRole::TmaOutput(r) => {
                    if r >= n_rets {
                        return Err(format!("param #{idx} ret index {r} >= {n_rets}"));
                    }
                    ret_written[r as usize] = true;
                    if !matches!(self.scalar_rules[idx], ScalarParamRule::Any) {
                        return Err(format!("non-scalar param #{idx} has scalar rule"));
                    }
                }
                FormalParamRole::Scratch(s) => {
                    if s >= n_scratches {
                        return Err(format!("param #{idx} scratch index {s} >= {n_scratches}"));
                    }
                    if !matches!(self.scalar_rules[idx], ScalarParamRule::Any) {
                        return Err(format!("non-scalar param #{idx} has scalar rule"));
                    }
                }
                FormalParamRole::ScalarU32 | FormalParamRole::ScalarU64 => {
                    match self.scalar_rules[idx] {
                        ScalarParamRule::Any | ScalarParamRule::Fixed(_) => {}
                        ScalarParamRule::EqArgDim { arg, dim } => {
                            if arg >= n_args || dim >= 5 {
                                return Err(format!("scalar rule #{idx} out-of-range arg/dim"));
                            }
                        }
                        ScalarParamRule::EqArgDiv { arg, dim, div }
                        | ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
                            if arg >= n_args || dim >= 5 || div == 0 {
                                return Err(format!("scalar rule #{idx} invalid divisor"));
                            }
                        }
                        ScalarParamRule::SubArgDim { arg, dim, sub } => {
                            if arg >= n_args || dim >= 5 || sub == 0 {
                                return Err(format!("scalar rule #{idx} invalid SubArgDim"));
                            }
                        }
                    }
                }
                FormalParamRole::ScalarF32 | FormalParamRole::ScalarF64 => {
                    if !matches!(self.scalar_rules[idx], ScalarParamRule::Any) {
                        return Err(format!(
                            "float scalar param #{idx} cannot use integer scalar rule"
                        ));
                    }
                }
            }
        }
        for (r, &written) in ret_written.iter().enumerate() {
            if !written {
                return Err(format!("result buffer {r} is not bound by any DeviceRet/TmaOutput"));
            }
        }
        let mut tma_param_seen = vec![false; self.param_roles.len()];
        for exp in &self.tma_expectations {
            let p_idx = exp.param_index as usize;
            if p_idx >= self.param_roles.len() {
                return Err(format!("FormalTmaExpectation param_index {p_idx} out of range"));
            }
            if !matches!(
                self.param_roles[p_idx],
                FormalParamRole::TmaInput(_) | FormalParamRole::TmaOutput(_)
            ) {
                return Err(format!(
                    "FormalTmaExpectation param #{p_idx} is not a TMA parameter"
                ));
            }
            if matches!(
                (self.param_roles[p_idx], exp.data_type, exp.swizzle),
                (FormalParamRole::TmaOutput(_), TmaDataType::U4x16Align16B, _)
                | (FormalParamRole::TmaInput(_), TmaDataType::U6x16Align16B, TmaSwizzle::B128Atom64B)
            ) {
                return Err(format!("tensor map #{p_idx} does not support this transfer direction"));
            }
            if tma_param_seen[p_idx] {
                return Err(format!("duplicate FormalTmaExpectation for param #{p_idx}"));
            }
            tma_param_seen[p_idx] = true;
            if exp.rank == 0 || exp.rank > 5 {
                return Err(format!("FormalTmaExpectation invalid rank {}", exp.rank));
            }
            for d in 0..(exp.rank as usize) {
                if exp.box_dim[d] == 0 || exp.element_stride[d] == 0 {
                    return Err(format!(
                        "FormalTmaExpectation param #{p_idx} dim {d} has zero box/stride"
                    ));
                }
            }
        }
        for (p_idx, role) in self.param_roles.iter().enumerate() {
            if matches!(role, FormalParamRole::TmaInput(_) | FormalParamRole::TmaOutput(_))
                && !tma_param_seen[p_idx]
            {
                return Err(format!(
                    "TMA param #{p_idx} ({role:?}) missing FormalTmaExpectation"
                ));
            }
        }
        for (i, spec) in self.arg_specs.iter().chain(self.ret_specs.iter()).enumerate() {
            if spec.dtype_mask == 0 {
                return Err(format!("buffer spec #{i} has empty dtype_mask"));
            }
            if let Some(r) = spec.rank
                && (r == 0 || r > 5)
            {
                return Err(format!("buffer spec #{i} has invalid rank {r}"));
            }
            if let Some(a) = spec.same_dtype_as_arg
                && a >= n_args
            {
                return Err(format!("buffer spec #{i} same_dtype_as_arg {a} >= {n_args}"));
            }
            for dc in spec.dims {
                match dc {
                    DimConstraint::EqArgDim { arg, dim } => {
                        if arg >= n_args || dim >= 5 {
                            return Err("DimConstraint::EqArgDim out of range".into());
                        }
                    }
                    DimConstraint::DivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 5 || div == 0 {
                            return Err("DimConstraint::DivArgDim out of range".into());
                        }
                    }
                    DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
                        if arg >= n_args || dim >= 5 || mul == 0 || div == 0 {
                            return Err("DimConstraint::MulDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::EqRetDim { ret, dim } => {
                        if ret >= n_rets || dim >= 5 {
                            return Err("DimConstraint::EqRetDim out of range".into());
                        }
                    }
                    DimConstraint::MultipleOf(m) | DimConstraint::LogicalMultipleOf(m) => {
                        if m == 0 {
                            return Err("DimConstraint multiple divisor must be > 0".into());
                        }
                    }
                    DimConstraint::Fixed(c) | DimConstraint::LogicalFixed(c) => {
                        if c == 0 {
                            return Err("DimConstraint fixed extent must be > 0".into());
                        }
                    }
                    DimConstraint::AtLeast(min) => {
                        if min == 0 {
                            return Err("DimConstraint minimum extent must be > 0".into());
                        }
                    }
                    DimConstraint::AtLeastMultipleOf { min, mul } => {
                        if min == 0 || mul == 0 {
                            return Err("DimConstraint AtLeastMultipleOf min and mul must be > 0".into());
                        }
                    }
                    DimConstraint::AddArgDim { arg, dim, add } => {
                        if arg >= n_args || dim >= 5 || add == 0 {
                            return Err("DimConstraint::AddArgDim out of range".into());
                        }
                    }
                    DimConstraint::LogicalDivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 5 || div == 0 {
                            return Err("DimConstraint::LogicalDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::SubMulArgDim { arg, dim, sub, mul } => {
                        if arg >= n_args || dim >= 5 || sub == 0 || mul == 0 {
                            return Err("DimConstraint::SubMulArgDim out of range".into());
                        }
                    }
                    DimConstraint::CeilDivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 5 || div == 0 {
                            return Err("DimConstraint::CeilDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::MultipleOfArgDim { arg, dim } => {
                        if arg >= n_args || dim >= 5 {
                            return Err("DimConstraint::MultipleOfArgDim out of range".into());
                        }
                    }
                    DimConstraint::LogicalCeilDivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 5 || div == 0 {
                            return Err("DimConstraint::LogicalCeilDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::CeilDivMulArgDim { arg, dim, div, mul } => {
                        if arg >= n_args || dim >= 5 || div == 0 || mul == 0 {
                            return Err("DimConstraint::CeilDivMulArgDim out of range".into());
                        }
                    }
                    DimConstraint::AnyPos => {}
                }
            }
        }
        for rule in &self.allowed_aliases {
            if rule.arg_index >= n_args || rule.ret_index >= n_rets {
                return Err("AliasRule index out of range".into());
            }
            if self.zeroed_ret_indices.contains(&rule.ret_index) {
                return Err(format!(
                    "FormalKernelAbi result {} is both zeroed before launch and aliased to operand {}",
                    rule.ret_index, rule.arg_index
                ));
            }
        }
        for gr in self.grid_rules {
            match gr {
                GridDimRule::Fixed(v) => {
                    if v == 0 {
                        return Err("GridDimRule::Fixed must be > 0".into());
                    }
                }
                GridDimRule::EqArgDim { arg, dim } => {
                    if arg >= n_args || dim >= 5 {
                        return Err("GridDimRule::EqArgDim out of range".into());
                    }
                }
                GridDimRule::CeilDivArgDim { arg, dim, div, mul } => {
                    if arg >= n_args || dim >= 5 || div == 0 || mul == 0 {
                        return Err("GridDimRule::CeilDivArgDim out of range".into());
                    }
                }
                GridDimRule::EqRetDim { ret, dim } => {
                    if ret >= n_rets || dim >= 5 {
                        return Err("GridDimRule::EqRetDim out of range".into());
                    }
                }
                GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => {
                    if arg >= n_args || dim >= 5 || div == 0 || mul == 0 || max == 0 {
                        return Err("GridDimRule::CeilDivArgDimClamped out of range".into());
                    }
                }
            }
        }
        Ok(())
    }
}

fn encode_dim_constraint(out: &mut Vec<u8>, dc: DimConstraint) {
    match dc {
        DimConstraint::AnyPos => out.push(0),
        DimConstraint::Fixed(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        DimConstraint::MultipleOf(m) => {
            out.push(2);
            out.extend_from_slice(&m.to_le_bytes());
        }
        DimConstraint::LogicalMultipleOf(m) => {
            out.push(3);
            out.extend_from_slice(&m.to_le_bytes());
        }
        DimConstraint::LogicalFixed(v) => {
            out.push(4);
            out.extend_from_slice(&v.to_le_bytes());
        }
        DimConstraint::EqArgDim { arg, dim } => {
            out.push(5);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
        }
        DimConstraint::DivArgDim { arg, dim, div } => {
            out.push(6);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
            out.push(7);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&mul.to_le_bytes());
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::EqRetDim { ret, dim } => {
            out.push(8);
            out.extend_from_slice(&ret.to_le_bytes());
            out.push(dim);
        }
        DimConstraint::AtLeast(min) => {
            out.push(9);
            out.extend_from_slice(&min.to_le_bytes());
        }
        DimConstraint::AtLeastMultipleOf { min, mul } => {
            out.push(17);
            out.extend_from_slice(&min.to_le_bytes());
            out.extend_from_slice(&mul.to_le_bytes());
        }
        DimConstraint::AddArgDim { arg, dim, add } => {
            out.push(10);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&add.to_le_bytes());
        }
        DimConstraint::LogicalDivArgDim { arg, dim, div } => {
            out.push(11);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::SubMulArgDim { arg, dim, sub, mul } => {
            out.push(12);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&sub.to_le_bytes());
            out.extend_from_slice(&mul.to_le_bytes());
        }
        DimConstraint::CeilDivArgDim { arg, dim, div } => {
            out.push(13);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::MultipleOfArgDim { arg, dim } => {
            out.push(14);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
        }
        DimConstraint::LogicalCeilDivArgDim { arg, dim, div } => {
            out.push(15);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::CeilDivMulArgDim { arg, dim, div, mul } => {
            out.push(16);
            out.extend_from_slice(&arg.to_le_bytes());
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
            out.extend_from_slice(&mul.to_le_bytes());
        }
    }
}

fn encode_buffer_spec(out: &mut Vec<u8>, spec: &FormalBufferSpec) {
    out.extend_from_slice(&spec.dtype_mask.to_le_bytes());
    out.push(spec.rank.unwrap_or(0));
    out.push(u8::from(spec.same_dtype_as_arg.is_some()));
    out.extend_from_slice(&spec.same_dtype_as_arg.unwrap_or(0).to_le_bytes());
    for dc in spec.dims {
        encode_dim_constraint(out, dc);
    }
}

/// Encodes `abi` into canonical little-endian wire bytes (magic `RABI`).
pub fn encode_formal_abi(abi: &FormalKernelAbi) -> Result<Vec<u8>, String> {
    abi.validate_self()?;
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(ABI_MAGIC);
    out.push(ABI_VERSION);
    out.push(u8::from(abi.subbyte_fp4));
    out.extend_from_slice(&abi.ptx_blake3);
    out.extend_from_slice(&abi.smem_bytes.to_le_bytes());
    for v in abi.required_block {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in abi.required_cluster {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for gr in abi.grid_rules {
        match gr {
            GridDimRule::Fixed(v) => {
                out.push(0);
                out.extend_from_slice(&v.to_le_bytes());
            }
            GridDimRule::EqArgDim { arg, dim } => {
                out.push(1);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
            }
            GridDimRule::CeilDivArgDim { arg, dim, div, mul } => {
                out.push(2);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
                out.extend_from_slice(&mul.to_le_bytes());
            }
            GridDimRule::EqRetDim { ret, dim } => {
                out.push(3);
                out.extend_from_slice(&ret.to_le_bytes());
                out.push(dim);
            }
            GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => {
                out.push(4);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
                out.extend_from_slice(&mul.to_le_bytes());
                out.extend_from_slice(&max.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(abi.param_roles.len() as u16).to_le_bytes());
    for (&role, &rule) in abi.param_roles.iter().zip(abi.scalar_rules.iter()) {
        match role {
            FormalParamRole::DeviceArg(i) => {
                out.push(0);
                out.extend_from_slice(&i.to_le_bytes());
            }
            FormalParamRole::DeviceRet(i) => {
                out.push(1);
                out.extend_from_slice(&i.to_le_bytes());
            }
            FormalParamRole::TmaInput(i) => {
                out.push(2);
                out.extend_from_slice(&i.to_le_bytes());
            }
            FormalParamRole::TmaOutput(i) => {
                out.push(3);
                out.extend_from_slice(&i.to_le_bytes());
            }
            FormalParamRole::ScalarU32 => out.push(4),
            FormalParamRole::ScalarU64 => out.push(5),
            FormalParamRole::ScalarF32 => out.push(6),
            FormalParamRole::ScalarF64 => out.push(7),
            FormalParamRole::Scratch(i) => {
                out.push(8);
                out.extend_from_slice(&i.to_le_bytes());
            }
        }
        match rule {
            ScalarParamRule::Any => out.push(0),
            ScalarParamRule::EqArgDim { arg, dim } => {
                out.push(1);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
            }
            ScalarParamRule::EqArgDiv { arg, dim, div } => {
                out.push(2);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
            }
            ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
                out.push(3);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
            }
            ScalarParamRule::SubArgDim { arg, dim, sub } => {
                out.push(4);
                out.extend_from_slice(&arg.to_le_bytes());
                out.push(dim);
                out.extend_from_slice(&sub.to_le_bytes());
            }
            ScalarParamRule::Fixed(val) => {
                out.push(5);
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(abi.arg_specs.len() as u16).to_le_bytes());
    for spec in &abi.arg_specs {
        encode_buffer_spec(&mut out, spec);
    }
    out.extend_from_slice(&(abi.ret_specs.len() as u16).to_le_bytes());
    for spec in &abi.ret_specs {
        encode_buffer_spec(&mut out, spec);
    }
    out.extend_from_slice(&(abi.allowed_aliases.len() as u16).to_le_bytes());
    for al in &abi.allowed_aliases {
        out.extend_from_slice(&al.arg_index.to_le_bytes());
        out.extend_from_slice(&al.ret_index.to_le_bytes());
        out.push(u8::from(al.required));
    }
    out.extend_from_slice(&(abi.tma_expectations.len() as u16).to_le_bytes());
    for exp in &abi.tma_expectations {
        out.extend_from_slice(&exp.param_index.to_le_bytes());
        out.push(exp.rank);
        out.extend_from_slice(&(exp.data_type as u32).to_le_bytes());
        for d in exp.box_dim {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for s in exp.element_stride {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&(exp.swizzle as u32).to_le_bytes());
        out.extend_from_slice(&(exp.interleave as u32).to_le_bytes());
        out.extend_from_slice(&(exp.oob_fill as u32).to_le_bytes());
    }
    out.extend_from_slice(&abi.starts.args);
    out.extend_from_slice(&abi.starts.rets);
    if !abi.zeroed_ret_indices.is_empty() {
        out.push(1);
        out.extend_from_slice(&(abi.zeroed_ret_indices.len() as u16).to_le_bytes());
        for &index in &abi.zeroed_ret_indices {
            out.extend_from_slice(&index.to_le_bytes());
        }
    }
    if !abi.scratch_specs.is_empty() {
        out.push(2);
        out.extend_from_slice(&(abi.scratch_specs.len() as u16).to_le_bytes());
        for s in &abi.scratch_specs {
            out.extend_from_slice(&s.min_align.to_le_bytes());
            let flags = u8::from(s.needs_initialized)
                | (u8::from(s.writes_output) << 1)
                | (u8::from(s.unique_writes) << 2);
            out.push(flags);
            for factor in s.size_factors {
                match factor {
                    ScratchFactor::One => out.push(0),
                    ScratchFactor::Fixed(n) => {
                        out.push(1);
                        out.extend_from_slice(&n.to_le_bytes());
                    }
                    ScratchFactor::ArgDim { arg, dim } => {
                        out.push(2);
                        out.extend_from_slice(&arg.to_le_bytes());
                        out.push(dim);
                    }
                    ScratchFactor::CeilDivArgDim { arg, dim, div } => {
                        out.push(3);
                        out.extend_from_slice(&arg.to_le_bytes());
                        out.push(dim);
                        out.extend_from_slice(&div.to_le_bytes());
                    }
                    ScratchFactor::RetDim { ret, dim } => {
                        out.push(4);
                        out.extend_from_slice(&ret.to_le_bytes());
                        out.push(dim);
                    }
                    ScratchFactor::GridDim(axis) => {
                        out.push(5);
                        out.push(axis);
                    }
                    ScratchFactor::ArgDims { arg, first, count } => {
                        out.push(6);
                        out.extend_from_slice(&arg.to_le_bytes());
                        out.extend([first, count]);
                    }
                    ScratchFactor::SubArgDim { arg, dim, sub } => {
                        out.push(7);
                        out.extend_from_slice(&arg.to_le_bytes());
                        out.push(dim);
                        out.extend_from_slice(&sub.to_le_bytes());
                    }
                }
            }
        }
        out.extend_from_slice(&abi.starts.scratches);
    }
    Ok(out)
}

struct AbiCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> AbiCursor<'a> {
    fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| "FormalKernelAbi truncated".to_string())?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let end = self.pos.checked_add(2).ok_or("FormalKernelAbi cursor overflow")?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "FormalKernelAbi truncated".to_string())?;
        self.pos = end;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let end = self.pos.checked_add(4).ok_or("FormalKernelAbi cursor overflow")?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "FormalKernelAbi truncated".to_string())?;
        self.pos = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let end = self.pos.checked_add(8).ok_or("FormalKernelAbi cursor overflow")?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "FormalKernelAbi truncated".to_string())?;
        self.pos = end;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_scratch_factor(&mut self) -> Result<ScratchFactor, String> {
        match self.read_u8()? {
            0 => Ok(ScratchFactor::One),
            1 => Ok(ScratchFactor::Fixed(self.read_u64()?)),
            2 => Ok(ScratchFactor::ArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
            }),
            3 => Ok(ScratchFactor::CeilDivArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                div: self.read_u32()?,
            }),
            4 => Ok(ScratchFactor::RetDim {
                ret: self.read_u16()?,
                dim: self.read_u8()?,
            }),
            5 => Ok(ScratchFactor::GridDim(self.read_u8()?)),
            6 => Ok(ScratchFactor::ArgDims {
                arg: self.read_u16()?,
                first: self.read_u8()?,
                count: self.read_u8()?,
            }),
            7 => Ok(ScratchFactor::SubArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                sub: self.read_u32()?,
            }),
            tag => Err(format!("unknown ScratchFactor tag {tag}")),
        }
    }

    fn read_dim_constraint(&mut self) -> Result<DimConstraint, String> {
        match self.read_u8()? {
            0 => Ok(DimConstraint::AnyPos),
            1 => Ok(DimConstraint::Fixed(self.read_u64()?)),
            2 => Ok(DimConstraint::MultipleOf(self.read_u32()?)),
            3 => Ok(DimConstraint::LogicalMultipleOf(self.read_u32()?)),
            4 => Ok(DimConstraint::LogicalFixed(self.read_u64()?)),
            5 => Ok(DimConstraint::EqArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
            }),
            6 => Ok(DimConstraint::DivArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            7 => Ok(DimConstraint::MulDivArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                mul: self.read_u16()?,
                div: self.read_u16()?,
            }),
            8 => Ok(DimConstraint::EqRetDim {
                ret: self.read_u16()?,
                dim: self.read_u8()?,
            }),
            9 => Ok(DimConstraint::AtLeast(self.read_u32()?)),
            10 => Ok(DimConstraint::AddArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                add: self.read_u16()?,
            }),
            11 => Ok(DimConstraint::LogicalDivArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            12 => Ok(DimConstraint::SubMulArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                sub: self.read_u16()?,
                mul: self.read_u16()?,
            }),
            13 => Ok(DimConstraint::CeilDivArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            14 => Ok(DimConstraint::MultipleOfArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
            }),
            15 => Ok(DimConstraint::LogicalCeilDivArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            16 => Ok(DimConstraint::CeilDivMulArgDim {
                arg: self.read_u16()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
                mul: self.read_u16()?,
            }),
            17 => Ok(DimConstraint::AtLeastMultipleOf {
                min: self.read_u32()?,
                mul: self.read_u32()?,
            }),
            tag => Err(format!("unknown DimConstraint tag {tag}")),
        }
    }

    fn read_buffer_spec(&mut self) -> Result<FormalBufferSpec, String> {
        let dtype_mask = self.read_u16()?;
        let rank_raw = self.read_u8()?;
        let rank = if rank_raw == 0 { None } else { Some(rank_raw) };
        let has_same = self.read_u8()?;
        let same_arg = self.read_u16()?;
        let same_dtype_as_arg = match has_same {
            0 => {
                if same_arg != 0 {
                    return Err("non-canonical same_dtype_as_arg padding".into());
                }
                None
            }
            1 => Some(same_arg),
            other => return Err(format!("invalid same_dtype_as_arg flag {other}")),
        };
        let dims = [
            self.read_dim_constraint()?,
            self.read_dim_constraint()?,
            self.read_dim_constraint()?,
            self.read_dim_constraint()?,
            self.read_dim_constraint()?,
        ];
        Ok(FormalBufferSpec {
            dtype_mask,
            rank,
            dims,
            same_dtype_as_arg,
        })
    }
}

/// Decodes and validates canonical `FormalKernelAbi` wire bytes.
pub fn decode_formal_abi(bytes: &[u8]) -> Result<FormalKernelAbi, String> {
    if bytes.len() < 38 || &bytes[..4] != ABI_MAGIC {
        return Err("invalid FormalKernelAbi magic".into());
    }
    if bytes[4] != ABI_VERSION {
        return Err(format!(
            "unsupported FormalKernelAbi version {}, expected {ABI_VERSION}",
            bytes[4]
        ));
    }
    let subbyte_fp4 = match bytes[5] {
        0 => false,
        1 => true,
        other => return Err(format!("invalid subbyte_fp4 flag {other}")),
    };
    let mut ptx_blake3 = [0u8; 32];
    ptx_blake3.copy_from_slice(&bytes[6..38]);
    let mut cur = AbiCursor { bytes, pos: 38 };
    let smem_bytes = cur.read_u32()?;
    let required_block = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
    let required_cluster = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
    let mut grid_rules = [GridDimRule::Fixed(1); 3];
    for slot in &mut grid_rules {
        *slot = match cur.read_u8()? {
            0 => GridDimRule::Fixed(cur.read_u32()?),
            1 => GridDimRule::EqArgDim {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
            },
            2 => GridDimRule::CeilDivArgDim {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
                mul: cur.read_u32()?,
            },
            3 => GridDimRule::EqRetDim {
                ret: cur.read_u16()?,
                dim: cur.read_u8()?,
            },
            4 => GridDimRule::CeilDivArgDimClamped {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
                mul: cur.read_u32()?,
                max: cur.read_u32()?,
            },
            tag => return Err(format!("unknown GridDimRule tag {tag}")),
        };
    }
    let n_params = cur.read_u16()? as usize;
    let mut param_roles = Vec::with_capacity(n_params);
    let mut scalar_rules = Vec::with_capacity(n_params);
    for _ in 0..n_params {
        let role = match cur.read_u8()? {
            0 => FormalParamRole::DeviceArg(cur.read_u16()?),
            1 => FormalParamRole::DeviceRet(cur.read_u16()?),
            2 => FormalParamRole::TmaInput(cur.read_u16()?),
            3 => FormalParamRole::TmaOutput(cur.read_u16()?),
            4 => FormalParamRole::ScalarU32,
            5 => FormalParamRole::ScalarU64,
            6 => FormalParamRole::ScalarF32,
            7 => FormalParamRole::ScalarF64,
            8 => FormalParamRole::Scratch(cur.read_u16()?),
            tag => return Err(format!("unknown FormalParamRole tag {tag}")),
        };
        let rule = match cur.read_u8()? {
            0 => ScalarParamRule::Any,
            1 => ScalarParamRule::EqArgDim {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
            },
            2 => ScalarParamRule::EqArgDiv {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
            },
            3 => ScalarParamRule::EqArgLogicalDiv {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
            },
            4 => ScalarParamRule::SubArgDim {
                arg: cur.read_u16()?,
                dim: cur.read_u8()?,
                sub: cur.read_u32()?,
            },
            5 => ScalarParamRule::Fixed(cur.read_u32()?),
            tag => return Err(format!("unknown ScalarParamRule tag {tag}")),
        };
        param_roles.push(role);
        scalar_rules.push(rule);
    }
    let n_args = cur.read_u16()? as usize;
    let mut arg_specs = Vec::with_capacity(n_args);
    for _ in 0..n_args {
        arg_specs.push(cur.read_buffer_spec()?);
    }
    let n_rets = cur.read_u16()? as usize;
    let mut ret_specs = Vec::with_capacity(n_rets);
    for _ in 0..n_rets {
        ret_specs.push(cur.read_buffer_spec()?);
    }
    let n_aliases = cur.read_u16()? as usize;
    let mut allowed_aliases = Vec::with_capacity(n_aliases);
    for _ in 0..n_aliases {
        let arg_index = cur.read_u16()?;
        let ret_index = cur.read_u16()?;
        let req = match cur.read_u8()? {
            0 => false,
            1 => true,
            other => return Err(format!("invalid AliasRule required flag {other}")),
        };
        allowed_aliases.push(AliasRule {
            arg_index,
            ret_index,
            required: req,
        });
    }
    let n_tma = cur.read_u16()? as usize;
    let mut tma_expectations = Vec::with_capacity(n_tma);
    for _ in 0..n_tma {
        let param_index = cur.read_u16()?;
        let rank = cur.read_u8()?;
        let data_type = match cur.read_u32()? {
            0 => TmaDataType::Uint8,
            1 => TmaDataType::Uint16,
            2 => TmaDataType::Uint32,
            3 => TmaDataType::Int32,
            4 => TmaDataType::Uint64,
            5 => TmaDataType::Int64,
            6 => TmaDataType::Float16,
            7 => TmaDataType::Float32,
            8 => TmaDataType::Float64,
            9 => TmaDataType::BFloat16,
            10 => TmaDataType::Float32Ftz,
            11 => TmaDataType::TFloat32,
            12 => TmaDataType::TFloat32Ftz,
            13 => TmaDataType::U4x16Align8B,
            14 => TmaDataType::U4x16Align16B,
            15 => TmaDataType::U6x16Align16B,
            other => return Err(format!("unknown TmaDataType tag {other}")),
        };
        let box_dim = [
            cur.read_u32()?,
            cur.read_u32()?,
            cur.read_u32()?,
            cur.read_u32()?,
            cur.read_u32()?,
        ];
        let element_stride = [
            cur.read_u32()?,
            cur.read_u32()?,
            cur.read_u32()?,
            cur.read_u32()?,
            cur.read_u32()?,
        ];
        let swizzle = match cur.read_u32()? {
            0 => TmaSwizzle::None,
            1 => TmaSwizzle::B32,
            2 => TmaSwizzle::B64,
            3 => TmaSwizzle::B128,
            other => return Err(format!("unknown TmaSwizzle tag {other}")),
        };
        let interleave = match cur.read_u32()? {
            0 => TmaInterleave::None,
            1 => TmaInterleave::B16,
            2 => TmaInterleave::B32,
            other => return Err(format!("unknown TmaInterleave tag {other}")),
        };
        let oob_fill = match cur.read_u32()? {
            0 => TmaOobFill::Zero,
            1 => TmaOobFill::NanRequestZeroFma,
            other => return Err(format!("unknown TmaOobFill tag {other}")),
        };
        tma_expectations.push(FormalTmaExpectation {
            param_index,
            rank,
            data_type,
            box_dim,
            element_stride,
            swizzle,
            interleave,
            oob_fill,
        });
    }
    let args = arg_specs.iter().map(|_| cur.read_u8()).collect::<Result<_, _>>()?;
    let rets = ret_specs.iter().map(|_| cur.read_u8()).collect::<Result<_, _>>()?;
    let mut scratches_starts = Vec::new();
    let mut zeroed_ret_indices = Vec::new();
    let mut scratch_specs = Vec::new();
    let mut last_ext_tag = 0u8;
    while cur.pos < bytes.len() {
        let ext_tag = cur.read_u8()?;
        if ext_tag <= last_ext_tag {
            return Err(format!(
                "non-canonical FormalKernelAbi extension tag order ({ext_tag} after {last_ext_tag})"
            ));
        }
        last_ext_tag = ext_tag;
        match ext_tag {
            1 => {
                let n_zero = usize::from(cur.read_u16()?);
                if n_zero == 0 {
                    return Err("non-canonical empty zeroed_ret_indices extension in FormalKernelAbi".into());
                }
                zeroed_ret_indices.reserve(n_zero);
                for _ in 0..n_zero {
                    zeroed_ret_indices.push(cur.read_u16()?);
                }
            }
            2 => {
                let n_scratch = usize::from(cur.read_u16()?);
                if n_scratch == 0 {
                    return Err("non-canonical empty scratch_specs extension in FormalKernelAbi".into());
                }
                scratch_specs.reserve(n_scratch);
                for _ in 0..n_scratch {
                    let min_align = cur.read_u32()?;
                    let flags = cur.read_u8()?;
                    if (flags >> 3) != 0 {
                        return Err(format!("unknown FormalScratchSpec flags {flags:#x}"));
                    }
                    let size_factors = [
                        cur.read_scratch_factor()?,
                        cur.read_scratch_factor()?,
                        cur.read_scratch_factor()?,
                        cur.read_scratch_factor()?,
                    ];
                    scratch_specs.push(FormalScratchSpec {
                        min_align,
                        size_factors,
                        needs_initialized: (flags & 1) != 0,
                        writes_output: (flags & 2) != 0,
                        unique_writes: (flags & 4) != 0,
                    });
                }
                scratches_starts.reserve(n_scratch);
                for _ in 0..n_scratch {
                    scratches_starts.push(cur.read_u8()?);
                }
            }
            _ => return Err(format!("unknown FormalKernelAbi extension tag {ext_tag}")),
        }
    }
    let starts = BufferStarts {
        args,
        rets,
        scratches: scratches_starts,
    };
    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        tma_expectations,
        arg_specs,
        ret_specs,
        scratch_specs,
        allowed_aliases,
        zeroed_ret_indices,
        required_block,
        required_cluster,
        grid_rules,
        smem_bytes,
        subbyte_fp4,
        starts,
        ptx_blake3,
    };
    abi.validate_self()?;
    Ok(abi)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParsedPtxParamKind {
    TensorMap,
    U64,
    U32,
    F32,
    F64,
}

fn parse_ptx_triple_directive(header: &str, directive: &str) -> Result<Option<[u32; 3]>, String> {
    let Some(pos) = header.find(directive) else {
        return Ok(None);
    };
    let rest = header[pos + directive.len()..].trim_start();
    let line = rest.lines().next().unwrap_or(rest).trim();
    let parts: Vec<&str> = line
        .split(',')
        .map(|s| s.split_whitespace().next().unwrap_or(""))
        .collect();
    if parts.len() < 3 {
        return Err(format!("malformed `{directive}` directive `{line}`"));
    }
    let x = parts[0]
        .parse::<u32>()
        .map_err(|_| format!("invalid `{directive}` x `{}`", parts[0]))?;
    let y = parts[1]
        .parse::<u32>()
        .map_err(|_| format!("invalid `{directive}` y `{}`", parts[1]))?;
    let z = parts[2]
        .parse::<u32>()
        .map_err(|_| format!("invalid `{directive}` z `{}`", parts[2]))?;
    Ok(Some([x, y, z]))
}

/// Verifies that the actual PTX text matches `abi.ptx_blake3`, declares `.visible .entry <symbol>(...)`
/// with exact parameter kinds, and carries `.reqntid` / `.reqnctapercluster` directives matching `abi`.
pub fn verify_ptx_header_matches_abi(
    ptx_text: &str,
    symbol: &str,
    abi: &FormalKernelAbi,
) -> Result<(), String> {
    abi.validate_self()?;
    let actual_digest = compute_ptx_blake3(ptx_text);
    if actual_digest != abi.ptx_blake3 {
        return Err(format!(
            "PTX source digest mismatch for `{symbol}`: PTX body does not match authenticated FormalKernelAbi"
        ));
    }
    let marker = format!(".visible .entry {symbol}");
    let mut found: Option<(Vec<ParsedPtxParamKind>, String)> = None;
    let mut search_start = 0usize;
    while let Some(rel) = ptx_text[search_start..].find(&marker) {
        let pos = search_start + rel + marker.len();
        let rest = &ptx_text[pos..];
        let trimmed = rest.trim_start();
        if let Some(after_open) = trimmed.strip_prefix('(') {
            let close = after_open
                .find(')')
                .ok_or_else(|| format!("unterminated parameter list for PTX entry `{symbol}`"))?;
            let param_block = &after_open[..close];
            let after_close = &after_open[close + 1..];
            let brace = after_close
                .find('{')
                .ok_or_else(|| format!("missing entry body `{{` for PTX entry `{symbol}`"))?;
            let directives_block = after_close[..brace].to_string();
            let mut parsed = Vec::new();
            for raw in param_block.split(',') {
                let decl = raw.trim();
                if decl.is_empty() {
                    continue;
                }
                if !decl.starts_with(".param ") {
                    return Err(format!("unexpected PTX param declaration `{decl}` in `{symbol}`"));
                }
                let kind = if decl.contains(".align 64 .b8 ") && decl.ends_with("[128]") {
                    ParsedPtxParamKind::TensorMap
                } else if decl.starts_with(".param .u64 ") {
                    ParsedPtxParamKind::U64
                } else if decl.starts_with(".param .u32 ") {
                    ParsedPtxParamKind::U32
                } else if decl.starts_with(".param .f32 ") {
                    ParsedPtxParamKind::F32
                } else if decl.starts_with(".param .f64 ") {
                    ParsedPtxParamKind::F64
                } else {
                    return Err(format!(
                        "unsupported PTX param kind `{decl}` in entry `{symbol}`"
                    ));
                };
                parsed.push(kind);
            }
            found = Some((parsed, directives_block));
            break;
        }
        search_start = pos;
    }
    let (parsed, directives_block) = found
        .ok_or_else(|| format!("PTX text does not declare `.visible .entry {symbol}(...)`"))?;
    if parsed.len() != abi.param_roles.len() {
        return Err(format!(
            "PTX entry `{symbol}` declares {} params, FormalKernelAbi expects {}",
            parsed.len(),
            abi.param_roles.len()
        ));
    }
    for (idx, (&actual, &role)) in parsed.iter().zip(abi.param_roles.iter()).enumerate() {
        let expected = match role {
            FormalParamRole::TmaInput(_) | FormalParamRole::TmaOutput(_) => {
                ParsedPtxParamKind::TensorMap
            }
            FormalParamRole::DeviceArg(_)
            | FormalParamRole::DeviceRet(_)
            | FormalParamRole::Scratch(_)
            | FormalParamRole::ScalarU64 => ParsedPtxParamKind::U64,
            FormalParamRole::ScalarU32 => ParsedPtxParamKind::U32,
            FormalParamRole::ScalarF32 => ParsedPtxParamKind::F32,
            FormalParamRole::ScalarF64 => ParsedPtxParamKind::F64,
        };
        if actual != expected {
            return Err(format!(
                "PTX entry `{symbol}` param #{idx} has kind {actual:?}, ABI requires {role:?} ({expected:?})"
            ));
        }
    }
    match parse_ptx_triple_directive(&directives_block, ".reqntid")? {
        Some(got_block) if got_block == abi.required_block => {}
        other => {
            return Err(format!(
                "PTX entry `{symbol}` .reqntid {other:?} != FormalKernelAbi required_block {:?}",
                abi.required_block
            ));
        }
    }
    match parse_ptx_triple_directive(&directives_block, ".reqnctapercluster")? {
        Some(got_cluster) if got_cluster == abi.required_cluster => {}
        None if abi.required_cluster == [1, 1, 1] => {}
        other => {
            return Err(format!(
                "PTX entry `{symbol}` .reqnctapercluster {other:?} != FormalKernelAbi required_cluster {:?}",
                abi.required_cluster
            ));
        }
    }
    Ok(())
}

/// One operand or result buffer of a launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferRef {
    Arg(u16),
    Ret(u16),
}

/// Why a launch does not fit its kernel's formal ABI: plain data naming the violated rule (no text),
/// so the evaluator returning it stays Aeneas-extractable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiError {
    Arity { args: u32, rets: u32, expected_args: u32, expected_rets: u32 },
    DTypeRejected { buffer: BufferRef, dtype: BufferDType },
    /// The buffer must share the dtype of the operand its spec names.
    DTypeDiffersFromArg { buffer: BufferRef, dtype: BufferDType },
    RankRejected { buffer: BufferRef, rank: u8 },
    DimRejected { buffer: BufferRef, dim: u8, extent: u64, rule: DimConstraint },
    /// The rule names a missing dimension, does not divide exactly, or overflows.
    GridUndefined { axis: u8, rule: GridDimRule },
    GridOutOfRange { axis: u8, extent: u64, max: u32 },
    GridSplitsCluster { axis: u8, extent: u64, cluster: u32 },
    /// The rule names a missing dimension, does not divide exactly, or overflows the parameter.
    ScalarUndefined { param: u16, rule: ScalarParamRule },
    /// A caller-chosen scalar is absent or of another type than the parameter.
    FreeScalarMissing { param: u16, role: FormalParamRole },
    FreeScalarsUnused { given: u32, used: u32 },
    BufferMissing { param: u16, role: FormalParamRole },
    TmaExpectationMissing { param: u16 },
    /// The buffer's rank or dtype has no tensor map of the shape the kernel copies.
    TmaIncompatible { param: u16, rank: u8, dtype: BufferDType },
    TmaIllegal { param: u16, error: TmaSpecError },
    AliasNotAllowed { arg: u16, ret: u16 },
    AliasMissing { arg: u16, ret: u16 },
    BlockMismatch { got: [u32; 3], expected: [u32; 3] },
    ClusterMismatch { got: [u32; 3], expected: [u32; 3] },
    SmemMismatch { got: u32, expected: u32 },
    GridMismatch { got: [u32; 3], expected: [u32; 3] },
    BindingCount { got: u32, expected: u32 },
    BindingMismatch { param: u16, role: FormalParamRole },
}

impl std::fmt::Display for AbiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "launch violates its kernel's formal ABI: {self:?}")
    }
}

/// A launch its kernel's formal ABI accepts. Only [`FormalKernelAbi::eval_launch`] makes one, so
/// holding it is the certificate: XLA launches from it, and `rime-ffi` and Python compare against it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertifiedLaunch {
    grid: [u32; 3],
    bindings: Vec<KernelParamBinding>,
}

impl CertifiedLaunch {
    pub fn grid(&self) -> [u32; 3] {
        self.grid
    }

    /// One binding per kernel parameter, in parameter order.
    pub fn bindings(&self) -> &[KernelParamBinding] {
        &self.bindings
    }
}

fn extent_of(buffers: &[BufferContract], index: u16, dim: u8) -> Option<u64> {
    if index as usize >= buffers.len() {
        return None;
    }
    let buffer = buffers[index as usize];
    if dim >= buffer.rank || dim >= 5 {
        None
    } else {
        Some(buffer.dims[dim as usize])
    }
}

fn logical_extent_of(
    buffers: &[BufferContract],
    index: u16,
    dim: u8,
    subbyte_fp4: bool,
) -> Option<u64> {
    match extent_of(buffers, index, dim) {
        Some(extent) => {
            extent.checked_mul(logical_pack_factor(buffers[index as usize].dtype, subbyte_fp4))
        }
        None => None,
    }
}

const fn exact_quotient(value: Option<u64>, div: u64) -> Option<u64> {
    match value {
        Some(v) if div != 0 && v.is_multiple_of(div) => Some(v / div),
        _ => None,
    }
}

const fn ceil_quotient(value: Option<u64>, div: u64) -> Option<u64> {
    match value {
        Some(v) if div != 0 => Some(v.div_ceil(div)),
        _ => None,
    }
}

const fn times(value: Option<u64>, mul: u64) -> Option<u64> {
    match value {
        Some(v) => v.checked_mul(mul),
        None => None,
    }
}

/// `value - sub`, defined only while something is left (`value > sub`).
const fn remainder_above(value: Option<u64>, sub: u64) -> Option<u64> {
    match value {
        Some(v) if v > sub => Some(v - sub),
        _ => None,
    }
}

const fn equals(value: Option<u64>, extent: u64) -> bool {
    match value {
        Some(v) => v == extent,
        None => false,
    }
}

const fn positive_multiple(value: Option<u64>, of: u64) -> bool {
    match value {
        Some(v) => v > 0 && of > 0 && v.is_multiple_of(of),
        None => false,
    }
}

/// Whether `extent` (holding `pack` logical elements per stored one) satisfies `rule`. A rule naming
/// a dimension the launch does not have never holds.
fn dim_rule_holds(
    rule: DimConstraint,
    extent: u64,
    pack: u64,
    args: &[BufferContract],
    rets: &[BufferContract],
    subbyte_fp4: bool,
) -> bool {
    match rule {
        DimConstraint::AnyPos => extent > 0,
        DimConstraint::Fixed(c) => extent == c,
        DimConstraint::AtLeast(min) => extent >= min as u64,
        DimConstraint::AtLeastMultipleOf { min, mul } => {
            extent >= min as u64 && positive_multiple(Some(extent), mul as u64)
        }
        DimConstraint::MultipleOf(m) => positive_multiple(Some(extent), m as u64),
        DimConstraint::LogicalMultipleOf(m) => {
            positive_multiple(extent.checked_mul(pack), m as u64)
        }
        DimConstraint::LogicalFixed(c) => equals(extent.checked_mul(pack), c),
        DimConstraint::EqArgDim { arg, dim } => equals(extent_of(args, arg, dim), extent),
        DimConstraint::EqRetDim { ret, dim } => equals(extent_of(rets, ret, dim), extent),
        DimConstraint::DivArgDim { arg, dim, div } => {
            equals(exact_quotient(extent_of(args, arg, dim), div as u64), extent)
        }
        DimConstraint::MulDivArgDim { arg, dim, mul, div } => equals(
            exact_quotient(times(extent_of(args, arg, dim), mul as u64), div as u64),
            extent,
        ),
        DimConstraint::AddArgDim { arg, dim, add } => match extent_of(args, arg, dim) {
            Some(base) => equals(base.checked_add(add as u64), extent),
            None => false,
        },
        DimConstraint::LogicalDivArgDim { arg, dim, div } => equals(
            exact_quotient(logical_extent_of(args, arg, dim, subbyte_fp4), div as u64),
            extent,
        ),
        DimConstraint::SubMulArgDim { arg, dim, sub, mul } => equals(
            times(remainder_above(extent_of(args, arg, dim), sub as u64), mul as u64),
            extent,
        ),
        DimConstraint::CeilDivArgDim { arg, dim, div } => {
            equals(ceil_quotient(extent_of(args, arg, dim), div as u64), extent)
        }
        DimConstraint::MultipleOfArgDim { arg, dim } => match extent_of(args, arg, dim) {
            Some(base) => positive_multiple(Some(extent), base),
            None => false,
        },
        DimConstraint::LogicalCeilDivArgDim { arg, dim, div } => equals(
            ceil_quotient(logical_extent_of(args, arg, dim, subbyte_fp4), div as u64),
            extent,
        ),
        DimConstraint::CeilDivMulArgDim { arg, dim, div, mul } => equals(
            times(ceil_quotient(extent_of(args, arg, dim), div as u64), mul as u64),
            extent,
        ),
    }
}

pub(crate) fn buffer_violation(
    at: BufferRef,
    buffer: BufferContract,
    spec: FormalBufferSpec,
    args: &[BufferContract],
    rets: &[BufferContract],
    subbyte_fp4: bool,
) -> Option<AbiError> {
    let dtype = buffer.dtype;
    if (spec.dtype_mask & dtype_bit(dtype)) == 0 {
        return Some(AbiError::DTypeRejected { buffer: at, dtype });
    }
    let dtype_agrees = match spec.same_dtype_as_arg {
        Some(arg) => (arg as usize) < args.len() && args[arg as usize].dtype as u8 == dtype as u8,
        None => true,
    };
    if !dtype_agrees {
        return Some(AbiError::DTypeDiffersFromArg { buffer: at, dtype });
    }
    let rank = buffer.rank;
    let rank_ok = match spec.rank {
        Some(expected) => rank == expected,
        None => true,
    };
    if !rank_ok || rank == 0 || rank > 5 {
        return Some(AbiError::RankRejected { buffer: at, rank });
    }
    let pack = logical_pack_factor(dtype, subbyte_fp4);
    let mut found: Option<AbiError> = None;
    let mut d = 0usize;
    while found.is_none() && d < rank as usize {
        let rule = match spec.rank {
            Some(_) => spec.dims[d],
            None => DimConstraint::AnyPos,
        };
        let extent = buffer.dims[d];
        if !dim_rule_holds(rule, extent, pack, args, rets, subbyte_fp4) {
            found = Some(AbiError::DimRejected {
                buffer: at,
                dim: d as u8,
                extent,
                rule,
            });
        }
        d += 1;
    }
    found
}

fn check_buffers(
    abi: &FormalKernelAbi,
    args: &[BufferContract],
    rets: &[BufferContract],
) -> Result<(), AbiError> {
    if args.len() != abi.arg_specs.len() || rets.len() != abi.ret_specs.len() {
        return Err(AbiError::Arity {
            args: args.len() as u32,
            rets: rets.len() as u32,
            expected_args: abi.arg_specs.len() as u32,
            expected_rets: abi.ret_specs.len() as u32,
        });
    }
    let mut found: Option<AbiError> = None;
    let mut a = 0usize;
    while found.is_none() && a < args.len() {
        let at = BufferRef::Arg(a as u16);
        found = buffer_violation(at, args[a], abi.arg_specs[a], args, rets, abi.subbyte_fp4);
        a += 1;
    }
    let mut r = 0usize;
    while found.is_none() && r < rets.len() {
        let at = BufferRef::Ret(r as u16);
        found = buffer_violation(at, rets[r], abi.ret_specs[r], args, rets, abi.subbyte_fp4);
        r += 1;
    }
    match found {
        Some(violation) => Err(violation),
        None => Ok(()),
    }
}

fn eval_grid_rule(
    rule: GridDimRule,
    args: &[BufferContract],
    rets: &[BufferContract],
) -> Option<u64> {
    match rule {
        GridDimRule::Fixed(v) => Some(v as u64),
        GridDimRule::EqArgDim { arg, dim } => extent_of(args, arg, dim),
        GridDimRule::EqRetDim { ret, dim } => extent_of(rets, ret, dim),
        GridDimRule::CeilDivArgDim { arg, dim, div, mul } => {
            times(ceil_quotient(extent_of(args, arg, dim), div as u64), mul as u64)
        }
        GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => {
            match times(ceil_quotient(extent_of(args, arg, dim), div as u64), mul as u64) {
                Some(tiles) if tiles > max as u64 => Some(max as u64),
                tiles => tiles,
            }
        }
    }
}

fn eval_grid(
    abi: &FormalKernelAbi,
    args: &[BufferContract],
    rets: &[BufferContract],
) -> Result<[u32; 3], AbiError> {
    let limits = [CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z];
    let mut grid = [1u32; 3];
    let mut found: Option<AbiError> = None;
    let mut axis = 0usize;
    while found.is_none() && axis < 3 {
        let rule = abi.grid_rules[axis];
        let cluster = abi.required_cluster[axis];
        match eval_grid_rule(rule, args, rets) {
            None => {
                found = Some(AbiError::GridUndefined { axis: axis as u8, rule });
            }
            Some(extent) => {
                if extent == 0 || extent > limits[axis] as u64 {
                    found = Some(AbiError::GridOutOfRange {
                        axis: axis as u8,
                        extent,
                        max: limits[axis],
                    });
                } else if !positive_multiple(Some(extent), cluster as u64) {
                    found = Some(AbiError::GridSplitsCluster {
                        axis: axis as u8,
                        extent,
                        cluster,
                    });
                } else {
                    grid[axis] = extent as u32;
                }
            }
        }
        axis += 1;
    }
    match found {
        Some(violation) => Err(violation),
        None => Ok(grid),
    }
}

/// The value `rule` fixes for an integer parameter; `None` where it leaves the value to the caller
/// (`Any`) or is undefined on this launch.
fn eval_scalar_rule(
    rule: ScalarParamRule,
    args: &[BufferContract],
    subbyte_fp4: bool,
) -> Option<u64> {
    match rule {
        ScalarParamRule::Any => None,
        ScalarParamRule::Fixed(v) => Some(v as u64),
        ScalarParamRule::EqArgDim { arg, dim } => extent_of(args, arg, dim),
        ScalarParamRule::EqArgDiv { arg, dim, div } => {
            exact_quotient(extent_of(args, arg, dim), div as u64)
        }
        ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
            exact_quotient(logical_extent_of(args, arg, dim, subbyte_fp4), div as u64)
        }
        ScalarParamRule::SubArgDim { arg, dim, sub } => {
            remainder_above(extent_of(args, arg, dim), sub as u64)
        }
    }
}

const fn is_scalar_role(role: FormalParamRole) -> bool {
    matches!(
        role,
        FormalParamRole::ScalarU32
            | FormalParamRole::ScalarU64
            | FormalParamRole::ScalarF32
            | FormalParamRole::ScalarF64
    )
}

/// Whether the caller, not the ABI, chooses this parameter's value (e.g. an epsilon or a scale).
const fn is_free_scalar(role: FormalParamRole, rule: ScalarParamRule) -> bool {
    is_scalar_role(role) && matches!(rule, ScalarParamRule::Any)
}

/// The extents, innermost first, and byte strides of a contiguous row-major `buffer` of rank 1 to 4 whose
/// rows hold `inner` elements in `row_bytes`; `None` where a stride overflows.
fn tensor_map_extents(
    buffer: BufferContract,
    inner: u64,
    row_bytes: u64,
) -> Option<([u64; 5], [u64; 4])> {
    let rank = buffer.rank as usize;
    let mut extents = [1u64; 5];
    let mut strides = [0u64; 4];
    extents[0] = inner;
    let mut stride = row_bytes;
    let mut fits = true;
    let mut d = 1usize;
    while fits && d < rank {
        let extent = buffer.dims[rank - 1 - d];
        extents[d] = extent;
        strides[d - 1] = stride;
        if extent != 0 && stride > u64::MAX / extent {
            fits = false;
        } else {
            stride *= extent;
        }
        d += 1;
    }
    if fits { Some((extents, strides)) } else { None }
}

/// The tensor map covering all of a contiguous row-major `buffer` with the copy box `exp` fixes.
fn eval_tma_spec(
    exp: FormalTmaExpectation,
    buffer: BufferContract,
    target: TargetSm,
) -> Result<TmaTiledSpec, AbiError> {
    let param = exp.param_index as u16;
    let incompatible = AbiError::TmaIncompatible {
        param,
        rank: buffer.rank,
        dtype: buffer.dtype,
    };
    let rank = buffer.rank as usize;
    if buffer.rank != exp.rank || rank == 0 || rank > 4 {
        return Err(incompatible);
    }
    let Some(inner) = buffer
        .dtype
        .tma_inner_extent(buffer.dims[rank - 1], exp.data_type)
    else {
        return Err(incompatible);
    };
    let row_bytes = match exp.data_type.global_extent_bytes(inner) {
        Ok(bytes) => bytes,
        Err(error) => return Err(AbiError::TmaIllegal { param, error }),
    };
    let Some((global_dim, global_stride_bytes)) = tensor_map_extents(buffer, inner, row_bytes)
    else {
        return Err(AbiError::TmaIllegal {
            param,
            error: TmaSpecError::ArithmeticOverflow,
        });
    };
    let spec = TmaTiledSpec {
        rank: exp.rank as u32,
        data_type: exp.data_type,
        global_dim,
        global_stride_bytes,
        box_dim: exp.box_dim,
        element_stride: exp.element_stride,
        interleave: exp.interleave,
        swizzle: exp.swizzle,
        l2_promotion: TmaL2Promotion::B128,
        oob_fill: exp.oob_fill,
    };
    match validate_tma_tiled_spec(&spec, target, None) {
        Ok(()) => Ok(spec),
        Err(error) => Err(AbiError::TmaIllegal { param, error }),
    }
}

fn eval_tma_param(
    abi: &FormalKernelAbi,
    param: u16,
    buffer: BufferContract,
    target: TargetSm,
) -> Result<TmaTiledSpec, AbiError> {
    let mut found: Option<FormalTmaExpectation> = None;
    let mut i = 0usize;
    while found.is_none() && i < abi.tma_expectations.len() {
        if abi.tma_expectations[i].param_index as u16 == param {
            found = Some(abi.tma_expectations[i]);
        }
        i += 1;
    }
    match found {
        Some(exp) => eval_tma_spec(exp, buffer, target),
        None => Err(AbiError::TmaExpectationMissing { param }),
    }
}

/// Binds parameter `param`; `free` is the caller's value where the ABI leaves the choice to them.
fn eval_param(
    abi: &FormalKernelAbi,
    param: usize,
    target: TargetSm,
    args: &[BufferContract],
    rets: &[BufferContract],
    free: Option<KernelParamBinding>,
) -> Result<KernelParamBinding, AbiError> {
    let role = abi.param_roles[param];
    let rule = abi.scalar_rules[param];
    let param = param as u16;
    let missing = AbiError::BufferMissing { param, role };
    match role {
        FormalParamRole::DeviceArg(a) if (a as usize) < args.len() => {
            Ok(KernelParamBinding::DeviceArg(a))
        }
        FormalParamRole::DeviceRet(r) if (r as usize) < rets.len() => {
            Ok(KernelParamBinding::DeviceRet(r))
        }
        FormalParamRole::TmaInput(a) if (a as usize) < args.len() => {
            let spec = eval_tma_param(abi, param, args[a as usize], target)?;
            Ok(KernelParamBinding::TmaInput { arg_index: a, spec })
        }
        FormalParamRole::TmaOutput(r) if (r as usize) < rets.len() => {
            let spec = eval_tma_param(abi, param, rets[r as usize], target)?;
            Ok(KernelParamBinding::TmaOutput { ret_index: r, spec })
        }
        FormalParamRole::Scratch(s) if (s as usize) < abi.scratch_specs.len() => {
            Ok(KernelParamBinding::Scratch(s))
        }
        FormalParamRole::DeviceArg(_)
        | FormalParamRole::DeviceRet(_)
        | FormalParamRole::TmaInput(_)
        | FormalParamRole::TmaOutput(_)
        | FormalParamRole::Scratch(_) => Err(missing),
        FormalParamRole::ScalarU32
        | FormalParamRole::ScalarU64
        | FormalParamRole::ScalarF32
        | FormalParamRole::ScalarF64 => {
            if is_free_scalar(role, rule) {
                return match free {
                    Some(value) if role.matches_binding(&value) => Ok(value),
                    _ => Err(AbiError::FreeScalarMissing { param, role }),
                };
            }
            match (role, eval_scalar_rule(rule, args, abi.subbyte_fp4)) {
                (FormalParamRole::ScalarU32, Some(value)) if value <= u32::MAX as u64 => {
                    Ok(KernelParamBinding::ScalarU32(value as u32))
                }
                (FormalParamRole::ScalarU64, Some(value)) => {
                    Ok(KernelParamBinding::ScalarU64(value))
                }
                _ => Err(AbiError::ScalarUndefined { param, rule }),
            }
        }
    }
}

fn eval_bindings(
    abi: &FormalKernelAbi,
    target: TargetSm,
    args: &[BufferContract],
    rets: &[BufferContract],
    free_scalars: &[KernelParamBinding],
) -> Result<Vec<KernelParamBinding>, AbiError> {
    let mut bindings = Vec::with_capacity(abi.param_roles.len());
    let mut used = 0usize;
    let mut found: Option<AbiError> = None;
    let mut p = 0usize;
    while found.is_none() && p < abi.param_roles.len() && p < abi.scalar_rules.len() {
        let takes_free = is_free_scalar(abi.param_roles[p], abi.scalar_rules[p]);
        let free = if takes_free && used < free_scalars.len() {
            Some(free_scalars[used])
        } else {
            None
        };
        match eval_param(abi, p, target, args, rets, free) {
            Ok(binding) => {
                bindings.push(binding);
                if takes_free {
                    used += 1;
                }
            }
            Err(violation) => found = Some(violation),
        }
        p += 1;
    }
    match found {
        Some(violation) => Err(violation),
        None if used != free_scalars.len() => Err(AbiError::FreeScalarsUnused {
            given: free_scalars.len() as u32,
            used: used as u32,
        }),
        None => Ok(bindings),
    }
}

fn allows_alias(rules: &[AliasRule], arg: u16, ret: u16) -> bool {
    let mut allowed = false;
    let mut i = 0usize;
    while !allowed && i < rules.len() {
        allowed = rules[i].arg_index == arg && rules[i].ret_index == ret;
        i += 1;
    }
    allowed
}

fn declares_alias(aliases: &[(u16, u16)], arg: u16, ret: u16) -> bool {
    let mut declared = false;
    let mut i = 0usize;
    while !declared && i < aliases.len() {
        declared = aliases[i].0 == arg && aliases[i].1 == ret;
        i += 1;
    }
    declared
}

fn check_aliases(rules: &[AliasRule], aliases: &[(u16, u16)]) -> Result<(), AbiError> {
    let mut found: Option<AbiError> = None;
    let mut i = 0usize;
    while found.is_none() && i < aliases.len() {
        let (arg, ret) = aliases[i];
        if !allows_alias(rules, arg, ret) {
            found = Some(AbiError::AliasNotAllowed { arg, ret });
        }
        i += 1;
    }
    let mut j = 0usize;
    while found.is_none() && j < rules.len() {
        let (arg, ret) = (rules[j].arg_index, rules[j].ret_index);
        if rules[j].required && !declares_alias(aliases, arg, ret) {
            found = Some(AbiError::AliasMissing { arg, ret });
        }
        j += 1;
    }
    match found {
        Some(violation) => Err(violation),
        None => Ok(()),
    }
}

impl FormalKernelAbi {
    /// Evaluates every launch rule once: buffer contracts, grid, parameter bindings with their TMA
    /// descriptors, and aliases. The ONE owner of the launch rules, whoever launches.
    ///
    /// `free_scalars` are the caller's values for the parameters the ABI leaves open, in parameter
    /// order. `aliases` are `(operand, result)` pairs, or `None` where the caller learns them only
    /// from runtime addresses (`validate_runtime_buffers` checks those).
    pub fn eval_launch(
        &self,
        target: TargetSm,
        args: &[BufferContract],
        rets: &[BufferContract],
        free_scalars: &[KernelParamBinding],
        aliases: Option<&[(u16, u16)]>,
    ) -> Result<CertifiedLaunch, AbiError> {
        check_buffers(self, args, rets)?;
        let grid = eval_grid(self, args, rets)?;
        let bindings = eval_bindings(self, target, args, rets, free_scalars)?;
        if let Some(declared) = aliases {
            check_aliases(&self.allowed_aliases, declared)?;
        }
        Ok(CertifiedLaunch { grid, bindings })
    }
}

/// Whether two bindings launch the same kernel: equal but for the L2 promotion of a tensor map,
/// which only moves how much of a line the L2 prefetches.
fn same_binding(got: KernelParamBinding, expected: KernelParamBinding) -> bool {
    let aligned = |got: TmaTiledSpec, expected: TmaTiledSpec| TmaTiledSpec {
        l2_promotion: expected.l2_promotion,
        ..got
    };
    match (got, expected) {
        (
            KernelParamBinding::TmaInput { arg_index, spec },
            KernelParamBinding::TmaInput { arg_index: expected_index, spec: expected_spec },
        ) => arg_index == expected_index && aligned(spec, expected_spec) == expected_spec,
        (
            KernelParamBinding::TmaOutput { ret_index, spec },
            KernelParamBinding::TmaOutput { ret_index: expected_index, spec: expected_spec },
        ) => ret_index == expected_index && aligned(spec, expected_spec) == expected_spec,
        _ => got == expected,
    }
}

/// Checks a launch someone else assembled (Python `invoke_stage4_kernel`, FFI `INSTANTIATE`) against
/// the one [`FormalKernelAbi::eval_launch`] derives from the same buffers.
#[allow(clippy::too_many_arguments)]
pub fn validate_stage4_launch_against_abi(
    abi: &FormalKernelAbi,
    bindings: &[KernelParamBinding],
    target: TargetSm,
    arg_contracts: &[BufferContract],
    ret_contracts: &[BufferContract],
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    smem_bytes: u32,
    declared_aliases: Option<&[(u16, u16)]>,
) -> Result<(), AbiError> {
    if block != abi.required_block {
        return Err(AbiError::BlockMismatch {
            got: block,
            expected: abi.required_block,
        });
    }
    if cluster != abi.required_cluster {
        return Err(AbiError::ClusterMismatch {
            got: cluster,
            expected: abi.required_cluster,
        });
    }
    if smem_bytes != abi.smem_bytes {
        return Err(AbiError::SmemMismatch {
            got: smem_bytes,
            expected: abi.smem_bytes,
        });
    }
    if bindings.len() != abi.param_roles.len() {
        return Err(AbiError::BindingCount {
            got: bindings.len() as u32,
            expected: abi.param_roles.len() as u32,
        });
    }
    let free_scalars: Vec<KernelParamBinding> = bindings
        .iter()
        .zip(abi.param_roles.iter().zip(&abi.scalar_rules))
        .filter(|&(_, (&role, &rule))| is_free_scalar(role, rule))
        .map(|(&binding, _)| binding)
        .collect();
    let launch = abi.eval_launch(
        target,
        arg_contracts,
        ret_contracts,
        &free_scalars,
        declared_aliases,
    )?;
    if grid != launch.grid {
        return Err(AbiError::GridMismatch {
            got: grid,
            expected: launch.grid,
        });
    }
    for (param, (&got, &expected)) in bindings.iter().zip(&launch.bindings).enumerate() {
        if !same_binding(got, expected) {
            return Err(AbiError::BindingMismatch {
                param: param as u16,
                role: abi.param_roles[param],
            });
        }
    }
    Ok(())
}

/// Validates runtime device buffer addresses against `abi` at `EXECUTE`/`RECORD`:
/// - Each must be a multiple of what `abi.starts` says.
/// - Required aliases must point to the exact same non-null address.
/// - Non-permitted `(arg_i, ret_j)` pairs must not overlap in byte address space.
/// - Distinct result buffers `(ret_j1, ret_j2)` must not overlap.
pub fn validate_runtime_buffers(
    abi: &FormalKernelAbi,
    arg_addrs: &[usize],
    arg_contracts: &[BufferContract],
    ret_addrs: &[usize],
    ret_contracts: &[BufferContract],
) -> Result<(), String> {
    if arg_addrs.len() != arg_contracts.len() || ret_addrs.len() != ret_contracts.len() {
        return Err("runtime buffer address/contract arity mismatch".into());
    }
    let sides = [("arg", arg_addrs, &abi.starts.args), ("ret", ret_addrs, &abi.starts.rets)];
    for (side, addrs, starts) in sides {
        if addrs.len() != starts.len() {
            return Err(format!("{} {side} buffers, not {}", addrs.len(), starts.len()));
        }
        for (i, (&addr, &start)) in addrs.iter().zip(starts).enumerate() {
            if !addr.is_multiple_of(start.into()) {
                return Err(format!("{side}[{i}] at {addr:#x} has to start at a multiple of {start} bytes"));
            }
        }
    }
    let ranges_overlap = |a_start: usize, a_len: u64, b_start: usize, b_len: u64| -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let a0 = a_start as u128;
        let a1 = a0.saturating_add(u128::from(a_len));
        let b0 = b_start as u128;
        let b1 = b0.saturating_add(u128::from(b_len));
        a0 < b1 && b0 < a1
    };

    for rule in &abi.allowed_aliases {
        if rule.required {
            let a = arg_addrs[rule.arg_index as usize];
            let r = ret_addrs[rule.ret_index as usize];
            let a_len = arg_contracts[rule.arg_index as usize]
                .checked_byte_len()
                .unwrap_or(0);
            let r_len = ret_contracts[rule.ret_index as usize]
                .checked_byte_len()
                .unwrap_or(0);
            if a != r || a_len != r_len {
                return Err(format!(
                    "required alias (arg[{}] -> ret[{}]) must be exact in-place buffer ({a:#x}/{a_len} B != {r:#x}/{r_len} B)",
                    rule.arg_index, rule.ret_index
                ));
            }
        }
    }

    for (ai, (&a_addr, a_c)) in arg_addrs.iter().zip(arg_contracts.iter()).enumerate() {
        let a_len = a_c.checked_byte_len().unwrap_or(0);
        for (ri, (&r_addr, r_c)) in ret_addrs.iter().zip(ret_contracts.iter()).enumerate() {
            let r_len = r_c.checked_byte_len().unwrap_or(0);
            if ranges_overlap(a_addr, a_len, r_addr, r_len) {
                let allowed = abi
                    .allowed_aliases
                    .iter()
                    .any(|rule| rule.arg_index as usize == ai && rule.ret_index as usize == ri);
                if !allowed {
                    return Err(format!(
                        "disallowed runtime aliasing between arg[{ai}] ({a_addr:#x}, {a_len} B) and ret[{ri}] ({r_addr:#x}, {r_len} B)"
                    ));
                }
                // Optional in-place accumulator aliases must be either completely disjoint or the
                // exact same buffer (`a_addr == r_addr && a_len == r_len`): partial shifted overlap
                // lets one CTA tile overwrite another tile's unread accumulator.
                if a_addr != r_addr || a_len != r_len {
                    return Err(format!(
                        "partial runtime overlap between allowed alias arg[{ai}] ({a_addr:#x}, {a_len} B) and ret[{ri}] ({r_addr:#x}, {r_len} B); must be disjoint or exact in-place buffer"
                    ));
                }
            }
        }
    }
    for r1 in 0..ret_addrs.len() {
        let l1 = ret_contracts[r1].checked_byte_len().unwrap_or(0);
        for r2 in (r1 + 1)..ret_addrs.len() {
            let l2 = ret_contracts[r2].checked_byte_len().unwrap_or(0);
            if ranges_overlap(ret_addrs[r1], l1, ret_addrs[r2], l2) {
                return Err(format!(
                    "overlapping runtime result buffers ret[{r1}] ({:#x}) and ret[{r2}] ({:#x})",
                    ret_addrs[r1], ret_addrs[r2]
                ));
            }
        }
    }
    Ok(())
}

/// Validates operand buffer contracts and operand-determined grid/cluster rules against `abi` when
/// results are omitted at trace time, reusing [`buffer_violation`] and [`eval_grid_rule`] and
/// deferring only result-dependent constraints (`DimConstraint::EqRetDim`, `GridDimRule::EqRetDim`).
pub fn check_operands_and_grid_against_abi(
    abi: &FormalKernelAbi,
    args: &[BufferContract],
) -> Result<(), AbiError> {
    if args.len() != abi.arg_specs.len() {
        return Err(AbiError::Arity {
            args: args.len() as u32,
            rets: 0,
            expected_args: abi.arg_specs.len() as u32,
            expected_rets: abi.ret_specs.len() as u32,
        });
    }
    for (a, (&buf, &spec)) in args.iter().zip(&abi.arg_specs).enumerate() {
        let mut deferred_spec = spec;
        for d in &mut deferred_spec.dims {
            if matches!(d, DimConstraint::EqRetDim { .. }) {
                *d = DimConstraint::AnyPos;
            }
        }
        if let Some(violation) =
            buffer_violation(BufferRef::Arg(a as u16), buf, deferred_spec, args, &[], abi.subbyte_fp4)
        {
            return Err(violation);
        }
    }
    let mut deferred_grid_abi = abi.clone();
    for axis in 0..3 {
        if matches!(deferred_grid_abi.grid_rules[axis], GridDimRule::EqRetDim { .. }) {
            let cluster = deferred_grid_abi.required_cluster[axis].max(1);
            deferred_grid_abi.grid_rules[axis] = GridDimRule::Fixed(cluster);
        }
    }
    eval_grid(&deferred_grid_abi, args, &[])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::attention::{
        AttentionMask, AttentionPlanRequest, GRADIENTS_MADE, AttentionScheduleKind, FlashDecodeSpec,
        emit_flash_decode_split_kv_ptx,
    };
    use crate::codegen::ir::MmaDType;
    use crate::codegen::reduction::ReductionIoDType;

    #[test]
    fn parameter_budget_aligns_tensor_maps_and_mixed_scalar_widths() {
        use FormalParamRole::*;
        assert_eq!(parameter_bytes([ScalarU32, DeviceArg(300), TmaInput(301), ScalarF32]), Some(196));
        let prefix = || std::iter::repeat_n(DeviceRet(257), pointer_slots());
        let full = prefix().chain([ScalarU32]);
        assert_eq!(u32::from(parameter_bytes(full.clone()).unwrap()), CUDA_PARAMETER_BYTES);
        for role in [ScalarU32, DeviceArg(0), DeviceRet(0), Scratch(0), TmaOutput(0)] {
            assert_eq!(parameter_bytes(full.clone().chain([role])), None);
        }
        assert_eq!(parameter_bytes(prefix().chain([TmaInput(0)])), None);
    }

    #[test]
    fn packed_global_pitches_match_the_backing_allocation() {
        use crate::codegen::tma::{derive_tma_2d_plan, derive_tma_3d_plan, transfer};
        let target = TargetSm::Sm100a;
        for (dt, bytes) in [(TmaDataType::U4x16Align16B, 64u64), (TmaDataType::U6x16Align16B, 96)] {
            let plan = derive_tma_2d_plan(7, 128, true, 3, 128, dt, target).unwrap();
            assert_eq!(plan.spec.global_stride_bytes[0], bytes);
            let rank3 = derive_tma_3d_plan(5, 7, 128, 3, 128, dt, target).unwrap().spec;
            assert_eq!(rank3.global_stride_bytes, [bytes, 7 * bytes, 0, 0]);
            let expected = derive_expected_tma_spec_with_dtype(0, 3, 3, 128, dt, SwizzleMode::B128).unwrap();
            let buffer = BufferContract { rank: 3, dtype: BufferDType::U8, dims: [5, 7, bytes, 1, 1] };
            let actual = eval_tma_spec(expected, buffer, target).unwrap();
            assert_eq!(actual, rank3);
            let moved = transfer(dt, actual.interleave, 3, actual.box_dim, actual.element_stride).unwrap();
            assert_eq!(moved.bytes, 3 * 128);
        }
    }

    #[test]
    fn fixed_scalar_rule_wire_roundtrip_float_role_rejection_and_nonpaged_decode_check() {
        let spec = FlashDecodeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeSplitKv,
                dtype: MmaDType::Bf16,
                batch: 1,
                seq_q: 1,
                seq_kv: 128,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                value_dim: 64,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 32,
                requested_stages: 0,
                requested_splits: 2,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            },
            kv_head_major_pages: false,
            has_spans: false,
        };
        let emitted = emit_flash_decode_split_kv_ptx(spec).expect("non-paged decode");
        assert_eq!(emitted.formal_abi.scalar_rules[9], ScalarParamRule::Fixed(0));

        // 1. Tag-5 Fixed(0) encodes and decodes identically across the FormalKernelAbi wire codec.
        let wire = encode_formal_abi(&emitted.formal_abi).expect("encode_formal_abi");
        let decoded = decode_formal_abi(&wire).expect("decode_formal_abi");
        assert_eq!(decoded, emitted.formal_abi);

        // 2. Integer Fixed(0) on ScalarF32 or ScalarF64 must be rejected by validate_self.
        let mut bad_f32 = emitted.formal_abi.clone();
        bad_f32.scalar_rules[11] = ScalarParamRule::Fixed(0);
        assert!(bad_f32.validate_self().is_err());

        let mut bad_f64 = emitted.formal_abi.clone();
        bad_f64.param_roles[11] = FormalParamRole::ScalarF64;
        bad_f64.scalar_rules[11] = ScalarParamRule::Fixed(0);
        assert!(bad_f64.validate_self().is_err());

        // 3. Passing nonzero p_max_pages on non-paged decode fails launch ABI validation.
        let buf = |dtype: BufferDType, shape: &[u64]| -> BufferContract {
            let mut dims = [1u64; 5];
            for (i, &d) in shape.iter().enumerate() {
                dims[i] = d;
            }
            BufferContract {
                dtype,
                rank: shape.len() as u8,
                dims,
            }
        };
        let args = vec![
            buf(BufferDType::Bf16, &[1, 1, 4, 64]),
            buf(BufferDType::Bf16, &[1, 128, 2, 64]),
            buf(BufferDType::Bf16, &[1, 128, 2, 64]),
            buf(BufferDType::S32, &[1]),
        ];
        let rets = vec![
            buf(BufferDType::F32, &[4, 1, 2, 64]),
            buf(BufferDType::F32, &[4, 1, 2]),
        ];
        let mut bindings = vec![
            KernelParamBinding::DeviceArg(0),
            KernelParamBinding::DeviceArg(1),
            KernelParamBinding::DeviceArg(2),
            KernelParamBinding::DeviceArg(3),
            KernelParamBinding::DeviceRet(0),
            KernelParamBinding::DeviceRet(1),
            KernelParamBinding::ScalarU32(1),
            KernelParamBinding::ScalarU32(1),
            KernelParamBinding::ScalarU32(128),
            KernelParamBinding::ScalarU32(0),
            KernelParamBinding::ScalarU32(1),
            KernelParamBinding::ScalarF32Bits((0.125_f32).to_bits()),
            KernelParamBinding::ScalarF32Bits(0),
        ];
        assert!(validate_stage4_launch_against_abi(
            &decoded,
            &bindings,
            TargetSm::Sm103a,
            &args,
            &rets,
            [2, 2, 1],
            decoded.required_block,
            decoded.required_cluster,
            decoded.smem_bytes,
            None,
        )
        .is_ok());

        bindings[9] = KernelParamBinding::ScalarU32(7);
        assert!(validate_stage4_launch_against_abi(
            &decoded,
            &bindings,
            TargetSm::Sm103a,
            &args,
            &rets,
            [2, 2, 1],
            decoded.required_block,
            decoded.required_cluster,
            decoded.smem_bytes,
            None,
        )
        .is_err());

        // 4. FormalKernelAbi zeroed_ret_indices round-trip, canonicality, and bounds checks.
        let mut with_zero = emitted.formal_abi.clone();
        with_zero.zeroed_ret_indices = vec![0];
        let wz_wire = encode_formal_abi(&with_zero).expect("encode zeroed_ret_indices");
        assert_eq!(wz_wire.len(), wire.len() + 3);
        assert_eq!(decode_formal_abi(&wz_wire).unwrap(), with_zero);

        // Non-canonical empty extension (`tag=0x01, len=0`) is rejected by decoder.
        let mut bad_empty_ext = wire;
        bad_empty_ext.extend_from_slice(&[0x01, 0x00]);
        assert!(decode_formal_abi(&bad_empty_ext).is_err());

        // Duplicate, unsorted, or out-of-range zeroed_ret_indices rejected by validate_self.
        for bad_z in [vec![0, 0], vec![1, 0], vec![2]] {
            let mut bad_abi = emitted.formal_abi.clone();
            bad_abi.zeroed_ret_indices = bad_z;
            assert!(bad_abi.validate_self().is_err());
        }
    }

    #[test]
    fn ptx_entry_pdl_roles_ignores_comments_strings_and_siblings() {
        let ptx = r#"
            // .entry target() { griddepcontrol.wait; griddepcontrol.launch_dependents; }
            /* .entry target() { griddepcontrol.wait; } */
            .visible .entry sibling() {
                griddepcontrol.wait;
                griddepcontrol.launch_dependents;
                ret;
            }
            .visible .entry target(.param .u64 p0) {
                /* griddepcontrol.wait; */
                // griddepcontrol.launch_dependents;
                .pragma "griddepcontrol.wait";
                griddepcontrol.launch_dependents;
                ret;
            }
            .visible .entry %entry(.param .u64 p0) {
                griddepcontrol.wait;
                ret;
            }
        "#;
        assert_eq!(
            ptx_entry_pdl_roles(ptx, "target"),
            PdlRoles { producer: true, consumer: false }
        );
        assert_eq!(
            ptx_entry_pdl_roles(ptx, "%entry"),
            PdlRoles { producer: false, consumer: true }
        );
        assert_eq!(ptx_entry_pdl_roles(ptx, "sibling"), PdlRoles::BOTH);
        assert_eq!(ptx_entry_pdl_roles(ptx, "missing"), PdlRoles::NONE);
        assert_eq!(PdlRoles::from_bits(0), Some(PdlRoles::NONE));
        assert_eq!(PdlRoles::from_bits(1), Some(PdlRoles { producer: true, consumer: false }));
        assert_eq!(PdlRoles::from_bits(2), Some(PdlRoles { producer: false, consumer: true }));
        assert_eq!(PdlRoles::from_bits(3), Some(PdlRoles::BOTH));
        assert_eq!(PdlRoles::from_bits(4), None);
    }
}
