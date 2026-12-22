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
    BufferContract, BufferDType, KernelParamBinding, TmaDataType, TmaInterleave, TmaOobFill,
    TmaSwizzle, reconcile_bindings_with_contracts, select_inner_box_swizzle_with_override,
};

const ABI_MAGIC: &[u8; 4] = b"RABI";
const ABI_VERSION: u8 = 2;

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
    pub param_index: u8,
    pub rank: u8,
    pub data_type: TmaDataType,
    pub box_dim: [u32; 5],
    pub element_stride: [u32; 5],
    pub swizzle: TmaSwizzle,
    pub interleave: TmaInterleave,
    pub oob_fill: TmaOobFill,
}

/// Derives the exact `FormalTmaExpectation` matching `derive_tma_{2d,3d}_plan_with_swizzle`
/// so launch-time TMA descriptor checks verify copy box, encoding, element stride, swizzle,
/// interleave, and OOB fill directly against what the emitted PTX expects.
pub fn derive_expected_tma_spec(
    param_index: u8,
    rank: u8,
    outer_box: u32,
    inner_box: u32,
    mma_dtype: MmaDType,
    swizzle: SwizzleMode,
) -> Result<FormalTmaExpectation, String> {
    if rank != 2 && rank != 3 {
        return Err(format!("FormalTmaExpectation expects rank 2 or 3, got {rank}"));
    }
    let data_type = mma_dtype_to_tma_dtype(mma_dtype);
    let swz = swizzle_mode_to_tma_swizzle(swizzle);
    let req_inner_box = if mma_dtype.is_block_scaled_fp4() {
        if !inner_box.is_multiple_of(2) {
            return Err(format!(
                "sub-byte FP4 TMA inner_box {inner_box} for param #{param_index} must be even"
            ));
        }
        crate::codegen::tma::tma_physical_inner_elems(mma_dtype, inner_box)
    } else {
        crate::codegen::tma::tma_physical_inner_elems(mma_dtype, inner_box)
    };
    let (eff_inner_box, _subtiles, eff_swz) =
        select_inner_box_swizzle_with_override(req_inner_box, data_type, Some(swz))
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
    DeviceArg(u8),
    DeviceRet(u8),
    TmaInput(u8),
    TmaOutput(u8),
    ScalarU32,
    ScalarU64,
    ScalarF32,
    ScalarF64,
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
            _ => false,
        }
    }
}

/// Per-dimension shape constraint on a formal operand or result buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimConstraint {
    AnyPos,
    Fixed(u32),
    MultipleOf(u32),
    LogicalMultipleOf(u32),
    LogicalFixed(u32),
    EqArgDim { arg: u8, dim: u8 },
    DivArgDim { arg: u8, dim: u8, div: u16 },
    MulDivArgDim { arg: u8, dim: u8, mul: u16, div: u16 },
    EqRetDim { ret: u8, dim: u8 },
    AtLeast(u32),
    /// Exact `val == arg[arg].dim[dim] + add` (e.g., `offsets[G + 1]` in grouped GEMM).
    AddArgDim { arg: u8, dim: u8, add: u16 },
    /// Exact `logical(arg[arg].dim[dim])` divisible by `div` and `val == logical / div`
    /// (works identically for packed `U8` and native `F4E2M1Fn` block-scaled inputs).
    LogicalDivArgDim { arg: u8, dim: u8, div: u16 },
    /// Exact `arg[arg].dim[dim] > sub` and `val == (arg[arg].dim[dim] - sub) * mul`
    /// (e.g., `dW[splits * G, N, K]` where `G = offsets.len() - 1`).
    SubMulArgDim { arg: u8, dim: u8, sub: u16, mul: u16 },
    /// Exact `val == ceil(arg[arg].dim[dim] / div)` (e.g., vocab-tiled `LinearCe` summaries
    /// `[ceil(V / tile_n), M]`).
    CeilDivArgDim { arg: u8, dim: u8, div: u16 },
    /// Exact `val > 0 && arg[arg].dim[dim] > 0 && val % arg[arg].dim[dim] == 0`
    /// (e.g., routed decode `routes[M_out]` requiring integral positive `slots = M_out / M_src`).
    MultipleOfArgDim { arg: u8, dim: u8 },
}

/// Formal contract on one operand or result buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormalBufferSpec {
    pub dtype_mask: u16,
    /// Required exact rank (`None` allows any rank 1..=4 with non-zero extents, e.g. unused `g`).
    pub rank: Option<u8>,
    pub dims: [DimConstraint; 4],
    /// When `Some(arg_i)`, this buffer's `BufferDType` must exactly equal `arg_contracts[arg_i].dtype`.
    pub same_dtype_as_arg: Option<u8>,
}

/// Validation rule for one scalar `.param` binding (parallel to `FormalKernelAbi::param_roles`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarParamRule {
    Any,
    EqArgDim { arg: u8, dim: u8 },
    EqArgDiv { arg: u8, dim: u8, div: u32 },
    EqArgLogicalDiv { arg: u8, dim: u8, div: u32 },
    /// Exact `val == arg[arg].dim[dim] - sub` (requiring `arg[arg].dim[dim] > sub`).
    SubArgDim { arg: u8, dim: u8, sub: u32 },
    /// Exact compile-time constant integer value.
    Fixed(u32),
}

/// Validation rule for one grid dimension (`grid[0..3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GridDimRule {
    Fixed(u32),
    EqArgDim { arg: u8, dim: u8 },
    CeilDivArgDim { arg: u8, dim: u8, div: u32, mul: u32 },
    EqRetDim { ret: u8, dim: u8 },
    /// Clamped tile grid `min(ceil(arg[arg].dim[dim] / div) * mul, max)` for grid-strided kernels.
    CeilDivArgDimClamped { arg: u8, dim: u8, div: u32, mul: u32, max: u32 },
}

/// Explicit buffer aliasing permission between operand `arg_index` and result `ret_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AliasRule {
    pub arg_index: u8,
    pub ret_index: u8,
    pub required: bool,
}

/// Complete formal ABI bound to a compiled Stage 4 kernel image and persisted in `KernelBundle` v4.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FormalKernelAbi {
    pub param_roles: Vec<FormalParamRole>,
    pub scalar_rules: Vec<ScalarParamRule>,
    pub tma_expectations: Vec<FormalTmaExpectation>,
    pub arg_specs: Vec<FormalBufferSpec>,
    pub ret_specs: Vec<FormalBufferSpec>,
    pub allowed_aliases: Vec<AliasRule>,
    /// Output buffer indices that MUST be zero-initialized before every launch (e.g. Split-K
    /// `red.global.add.f32` accumulators).
    pub zeroed_ret_indices: Vec<u8>,
    pub required_block: [u32; 3],
    pub required_cluster: [u32; 3],
    pub grid_rules: [GridDimRule; 3],
    pub smem_bytes: u32,
    pub subbyte_fp4: bool,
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

    /// Structural well-formedness check on the ABI itself (no out-of-range arg/ret refs, all
    /// outputs written, valid block/cluster dims).
    pub fn validate_self(&self) -> Result<(), String> {
        if self.param_roles.len() != self.scalar_rules.len() {
            return Err("FormalKernelAbi param_roles/scalar_rules length mismatch".into());
        }
        if self.param_roles.is_empty()
            || self.param_roles.len() > u8::MAX as usize
            || self.tma_expectations.len() > u8::MAX as usize
            || self.arg_specs.len() > u8::MAX as usize
            || self.ret_specs.len() > u8::MAX as usize
            || self.allowed_aliases.len() > u8::MAX as usize
            || self.zeroed_ret_indices.len() > u8::MAX as usize
        {
            return Err("FormalKernelAbi table length out of range".into());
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
        if self.ptx_blake3 == [0u8; 32] {
            return Err("FormalKernelAbi ptx_blake3 must be bound to emitted PTX".into());
        }
        if self.required_block.contains(&0) || self.required_cluster.contains(&0) {
            return Err("FormalKernelAbi block/cluster dims must be > 0".into());
        }
        let n_args = self.arg_specs.len() as u8;
        let n_rets = self.ret_specs.len() as u8;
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
                FormalParamRole::ScalarU32 | FormalParamRole::ScalarU64 => {
                    match self.scalar_rules[idx] {
                        ScalarParamRule::Any | ScalarParamRule::Fixed(_) => {}
                        ScalarParamRule::EqArgDim { arg, dim } => {
                            if arg >= n_args || dim >= 4 {
                                return Err(format!("scalar rule #{idx} out-of-range arg/dim"));
                            }
                        }
                        ScalarParamRule::EqArgDiv { arg, dim, div }
                        | ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
                            if arg >= n_args || dim >= 4 || div == 0 {
                                return Err(format!("scalar rule #{idx} invalid divisor"));
                            }
                        }
                        ScalarParamRule::SubArgDim { arg, dim, sub } => {
                            if arg >= n_args || dim >= 4 || sub == 0 {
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
                && (r == 0 || r > 4)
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
                        if arg >= n_args || dim >= 4 {
                            return Err("DimConstraint::EqArgDim out of range".into());
                        }
                    }
                    DimConstraint::DivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 4 || div == 0 {
                            return Err("DimConstraint::DivArgDim out of range".into());
                        }
                    }
                    DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
                        if arg >= n_args || dim >= 4 || mul == 0 || div == 0 {
                            return Err("DimConstraint::MulDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::EqRetDim { ret, dim } => {
                        if ret >= n_rets || dim >= 4 {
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
                    DimConstraint::AddArgDim { arg, dim, add } => {
                        if arg >= n_args || dim >= 4 || add == 0 {
                            return Err("DimConstraint::AddArgDim out of range".into());
                        }
                    }
                    DimConstraint::LogicalDivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 4 || div == 0 {
                            return Err("DimConstraint::LogicalDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::SubMulArgDim { arg, dim, sub, mul } => {
                        if arg >= n_args || dim >= 4 || sub == 0 || mul == 0 {
                            return Err("DimConstraint::SubMulArgDim out of range".into());
                        }
                    }
                    DimConstraint::CeilDivArgDim { arg, dim, div } => {
                        if arg >= n_args || dim >= 4 || div == 0 {
                            return Err("DimConstraint::CeilDivArgDim out of range".into());
                        }
                    }
                    DimConstraint::MultipleOfArgDim { arg, dim } => {
                        if arg >= n_args || dim >= 4 {
                            return Err("DimConstraint::MultipleOfArgDim out of range".into());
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
        }
        for gr in self.grid_rules {
            match gr {
                GridDimRule::Fixed(v) => {
                    if v == 0 {
                        return Err("GridDimRule::Fixed must be > 0".into());
                    }
                }
                GridDimRule::EqArgDim { arg, dim } => {
                    if arg >= n_args || dim >= 4 {
                        return Err("GridDimRule::EqArgDim out of range".into());
                    }
                }
                GridDimRule::CeilDivArgDim { arg, dim, div, mul } => {
                    if arg >= n_args || dim >= 4 || div == 0 || mul == 0 {
                        return Err("GridDimRule::CeilDivArgDim out of range".into());
                    }
                }
                GridDimRule::EqRetDim { ret, dim } => {
                    if ret >= n_rets || dim >= 4 {
                        return Err("GridDimRule::EqRetDim out of range".into());
                    }
                }
                GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => {
                    if arg >= n_args || dim >= 4 || div == 0 || mul == 0 || max == 0 {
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
            out.push(arg);
            out.push(dim);
        }
        DimConstraint::DivArgDim { arg, dim, div } => {
            out.push(6);
            out.push(arg);
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
            out.push(7);
            out.push(arg);
            out.push(dim);
            out.extend_from_slice(&mul.to_le_bytes());
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::EqRetDim { ret, dim } => {
            out.push(8);
            out.push(ret);
            out.push(dim);
        }
        DimConstraint::AtLeast(min) => {
            out.push(9);
            out.extend_from_slice(&min.to_le_bytes());
        }
        DimConstraint::AddArgDim { arg, dim, add } => {
            out.push(10);
            out.push(arg);
            out.push(dim);
            out.extend_from_slice(&add.to_le_bytes());
        }
        DimConstraint::LogicalDivArgDim { arg, dim, div } => {
            out.push(11);
            out.push(arg);
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::SubMulArgDim { arg, dim, sub, mul } => {
            out.push(12);
            out.push(arg);
            out.push(dim);
            out.extend_from_slice(&sub.to_le_bytes());
            out.extend_from_slice(&mul.to_le_bytes());
        }
        DimConstraint::CeilDivArgDim { arg, dim, div } => {
            out.push(13);
            out.push(arg);
            out.push(dim);
            out.extend_from_slice(&div.to_le_bytes());
        }
        DimConstraint::MultipleOfArgDim { arg, dim } => {
            out.push(14);
            out.push(arg);
            out.push(dim);
        }
    }
}

fn encode_buffer_spec(out: &mut Vec<u8>, spec: &FormalBufferSpec) {
    out.extend_from_slice(&spec.dtype_mask.to_le_bytes());
    out.push(spec.rank.unwrap_or(0));
    match spec.same_dtype_as_arg {
        Some(a) => {
            out.push(1);
            out.push(a);
        }
        None => {
            out.push(0);
            out.push(0);
        }
    }
    for dc in spec.dims {
        encode_dim_constraint(out, dc);
    }
}

/// Encodes `abi` into canonical little-endian wire bytes (magic `RABI`, version 1).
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
                out.push(arg);
                out.push(dim);
            }
            GridDimRule::CeilDivArgDim { arg, dim, div, mul } => {
                out.push(2);
                out.push(arg);
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
                out.extend_from_slice(&mul.to_le_bytes());
            }
            GridDimRule::EqRetDim { ret, dim } => {
                out.push(3);
                out.push(ret);
                out.push(dim);
            }
            GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => {
                out.push(4);
                out.push(arg);
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
                out.extend_from_slice(&mul.to_le_bytes());
                out.extend_from_slice(&max.to_le_bytes());
            }
        }
    }
    out.push(abi.param_roles.len() as u8);
    for (&role, &rule) in abi.param_roles.iter().zip(abi.scalar_rules.iter()) {
        match role {
            FormalParamRole::DeviceArg(i) => {
                out.push(0);
                out.push(i);
            }
            FormalParamRole::DeviceRet(i) => {
                out.push(1);
                out.push(i);
            }
            FormalParamRole::TmaInput(i) => {
                out.push(2);
                out.push(i);
            }
            FormalParamRole::TmaOutput(i) => {
                out.push(3);
                out.push(i);
            }
            FormalParamRole::ScalarU32 => out.push(4),
            FormalParamRole::ScalarU64 => out.push(5),
            FormalParamRole::ScalarF32 => out.push(6),
            FormalParamRole::ScalarF64 => out.push(7),
        }
        match rule {
            ScalarParamRule::Any => out.push(0),
            ScalarParamRule::EqArgDim { arg, dim } => {
                out.push(1);
                out.push(arg);
                out.push(dim);
            }
            ScalarParamRule::EqArgDiv { arg, dim, div } => {
                out.push(2);
                out.push(arg);
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
            }
            ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
                out.push(3);
                out.push(arg);
                out.push(dim);
                out.extend_from_slice(&div.to_le_bytes());
            }
            ScalarParamRule::SubArgDim { arg, dim, sub } => {
                out.push(4);
                out.push(arg);
                out.push(dim);
                out.extend_from_slice(&sub.to_le_bytes());
            }
            ScalarParamRule::Fixed(val) => {
                out.push(5);
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    out.push(abi.arg_specs.len() as u8);
    for spec in &abi.arg_specs {
        encode_buffer_spec(&mut out, spec);
    }
    out.push(abi.ret_specs.len() as u8);
    for spec in &abi.ret_specs {
        encode_buffer_spec(&mut out, spec);
    }
    out.push(abi.allowed_aliases.len() as u8);
    for al in &abi.allowed_aliases {
        out.push(al.arg_index);
        out.push(al.ret_index);
        out.push(u8::from(al.required));
    }
    out.push(abi.tma_expectations.len() as u8);
    for exp in &abi.tma_expectations {
        out.push(exp.param_index);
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
    if !abi.zeroed_ret_indices.is_empty() {
        out.push(1);
        out.push(abi.zeroed_ret_indices.len() as u8);
        out.extend_from_slice(&abi.zeroed_ret_indices);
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

    fn read_dim_constraint(&mut self) -> Result<DimConstraint, String> {
        match self.read_u8()? {
            0 => Ok(DimConstraint::AnyPos),
            1 => Ok(DimConstraint::Fixed(self.read_u32()?)),
            2 => Ok(DimConstraint::MultipleOf(self.read_u32()?)),
            3 => Ok(DimConstraint::LogicalMultipleOf(self.read_u32()?)),
            4 => Ok(DimConstraint::LogicalFixed(self.read_u32()?)),
            5 => Ok(DimConstraint::EqArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
            }),
            6 => Ok(DimConstraint::DivArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            7 => Ok(DimConstraint::MulDivArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
                mul: self.read_u16()?,
                div: self.read_u16()?,
            }),
            8 => Ok(DimConstraint::EqRetDim {
                ret: self.read_u8()?,
                dim: self.read_u8()?,
            }),
            9 => Ok(DimConstraint::AtLeast(self.read_u32()?)),
            10 => Ok(DimConstraint::AddArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
                add: self.read_u16()?,
            }),
            11 => Ok(DimConstraint::LogicalDivArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            12 => Ok(DimConstraint::SubMulArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
                sub: self.read_u16()?,
                mul: self.read_u16()?,
            }),
            13 => Ok(DimConstraint::CeilDivArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
                div: self.read_u16()?,
            }),
            14 => Ok(DimConstraint::MultipleOfArgDim {
                arg: self.read_u8()?,
                dim: self.read_u8()?,
            }),
            tag => Err(format!("unknown DimConstraint tag {tag}")),
        }
    }

    fn read_buffer_spec(&mut self) -> Result<FormalBufferSpec, String> {
        let dtype_mask = self.read_u16()?;
        let rank_raw = self.read_u8()?;
        let rank = if rank_raw == 0 { None } else { Some(rank_raw) };
        let has_same = self.read_u8()?;
        let same_arg = self.read_u8()?;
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
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
            },
            2 => GridDimRule::CeilDivArgDim {
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
                mul: cur.read_u32()?,
            },
            3 => GridDimRule::EqRetDim {
                ret: cur.read_u8()?,
                dim: cur.read_u8()?,
            },
            4 => GridDimRule::CeilDivArgDimClamped {
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
                mul: cur.read_u32()?,
                max: cur.read_u32()?,
            },
            tag => return Err(format!("unknown GridDimRule tag {tag}")),
        };
    }
    let n_params = cur.read_u8()? as usize;
    let mut param_roles = Vec::with_capacity(n_params);
    let mut scalar_rules = Vec::with_capacity(n_params);
    for _ in 0..n_params {
        let role = match cur.read_u8()? {
            0 => FormalParamRole::DeviceArg(cur.read_u8()?),
            1 => FormalParamRole::DeviceRet(cur.read_u8()?),
            2 => FormalParamRole::TmaInput(cur.read_u8()?),
            3 => FormalParamRole::TmaOutput(cur.read_u8()?),
            4 => FormalParamRole::ScalarU32,
            5 => FormalParamRole::ScalarU64,
            6 => FormalParamRole::ScalarF32,
            7 => FormalParamRole::ScalarF64,
            tag => return Err(format!("unknown FormalParamRole tag {tag}")),
        };
        let rule = match cur.read_u8()? {
            0 => ScalarParamRule::Any,
            1 => ScalarParamRule::EqArgDim {
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
            },
            2 => ScalarParamRule::EqArgDiv {
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
            },
            3 => ScalarParamRule::EqArgLogicalDiv {
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
                div: cur.read_u32()?,
            },
            4 => ScalarParamRule::SubArgDim {
                arg: cur.read_u8()?,
                dim: cur.read_u8()?,
                sub: cur.read_u32()?,
            },
            5 => ScalarParamRule::Fixed(cur.read_u32()?),
            tag => return Err(format!("unknown ScalarParamRule tag {tag}")),
        };
        param_roles.push(role);
        scalar_rules.push(rule);
    }
    let n_args = cur.read_u8()? as usize;
    let mut arg_specs = Vec::with_capacity(n_args);
    for _ in 0..n_args {
        arg_specs.push(cur.read_buffer_spec()?);
    }
    let n_rets = cur.read_u8()? as usize;
    let mut ret_specs = Vec::with_capacity(n_rets);
    for _ in 0..n_rets {
        ret_specs.push(cur.read_buffer_spec()?);
    }
    let n_aliases = cur.read_u8()? as usize;
    let mut allowed_aliases = Vec::with_capacity(n_aliases);
    for _ in 0..n_aliases {
        let arg_index = cur.read_u8()?;
        let ret_index = cur.read_u8()?;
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
    let n_tma = cur.read_u8()? as usize;
    let mut tma_expectations = Vec::with_capacity(n_tma);
    for _ in 0..n_tma {
        let param_index = cur.read_u8()?;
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
    let mut zeroed_ret_indices = Vec::new();
    if cur.pos < bytes.len() {
        let ext_tag = cur.read_u8()?;
        if ext_tag != 1 {
            return Err(format!("unknown FormalKernelAbi extension tag {ext_tag}"));
        }
        let n_zero = usize::from(cur.read_u8()?);
        if n_zero == 0 {
            return Err("non-canonical empty zeroed_ret_indices extension in FormalKernelAbi".into());
        }
        zeroed_ret_indices.reserve(n_zero);
        for _ in 0..n_zero {
            zeroed_ret_indices.push(cur.read_u8()?);
        }
    }
    if cur.pos != bytes.len() {
        return Err("trailing bytes in FormalKernelAbi".into());
    }
    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        tma_expectations,
        arg_specs,
        ret_specs,
        allowed_aliases,
        zeroed_ret_indices,
        required_block,
        required_cluster,
        grid_rules,
        smem_bytes,
        subbyte_fp4,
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

fn check_buffer_against_spec(
    label: &str,
    contract: &BufferContract,
    spec: &FormalBufferSpec,
    arg_contracts: &[BufferContract],
    ret_contracts: &[BufferContract],
    subbyte_fp4: bool,
) -> Result<(), String> {
    if (spec.dtype_mask & dtype_bit(contract.dtype)) == 0 {
        return Err(format!(
            "{label} dtype {:?} rejected by formal ABI mask {:#06x}",
            contract.dtype, spec.dtype_mask
        ));
    }
    if let Some(ref_arg) = spec.same_dtype_as_arg {
        let ref_dt = arg_contracts[ref_arg as usize].dtype;
        if contract.dtype != ref_dt {
            return Err(format!(
                "{label} dtype {:?} must match arg[{ref_arg}] dtype {ref_dt:?}",
                contract.dtype
            ));
        }
    }
    match spec.rank {
        Some(expected_rank) => {
            if contract.rank != expected_rank {
                return Err(format!(
                    "{label} rank {} != formal ABI required rank {expected_rank}",
                    contract.rank
                ));
            }
            for d in 0..(expected_rank as usize) {
                let val = contract.dims[d];
                match spec.dims[d] {
                    DimConstraint::AnyPos => {
                        if val == 0 {
                            return Err(format!("{label} dim[{d}] must be > 0"));
                        }
                    }
                    DimConstraint::Fixed(c) => {
                        if val != u64::from(c) {
                            return Err(format!(
                                "{label} dim[{d}]={val} != required fixed {c}"
                            ));
                        }
                    }
                    DimConstraint::MultipleOf(m) => {
                        if val == 0 || !val.is_multiple_of(u64::from(m)) {
                            return Err(format!(
                                "{label} dim[{d}]={val} must be a positive multiple of {m}"
                            ));
                        }
                    }
                    DimConstraint::LogicalMultipleOf(m) => {
                        let pack = logical_pack_factor(contract.dtype, subbyte_fp4);
                        let logical = val
                            .checked_mul(pack)
                            .ok_or_else(|| format!("{label} dim[{d}] logical extent overflow"))?;
                        if logical == 0 || !logical.is_multiple_of(u64::from(m)) {
                            return Err(format!(
                                "{label} logical dim[{d}]={logical} (storage={val}, pack={pack}) must be a positive multiple of {m}"
                            ));
                        }
                    }
                    DimConstraint::LogicalFixed(c) => {
                        let pack = logical_pack_factor(contract.dtype, subbyte_fp4);
                        let logical = val
                            .checked_mul(pack)
                            .ok_or_else(|| format!("{label} dim[{d}] logical extent overflow"))?;
                        if logical != u64::from(c) {
                            return Err(format!(
                                "{label} logical dim[{d}]={logical} (storage={val}, pack={pack}) != required fixed {c}"
                            ));
                        }
                    }
                    DimConstraint::EqArgDim { arg, dim } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let expected = a.dims[dim as usize];
                        if val != expected {
                            return Err(format!(
                                "{label} dim[{d}]={val} != arg[{arg}].dim[{dim}]={expected}"
                            ));
                        }
                    }
                    DimConstraint::DivArgDim { arg, dim, div } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let base = a.dims[dim as usize];
                        let d_u64 = u64::from(div);
                        if !base.is_multiple_of(d_u64) || val != base / d_u64 {
                            return Err(format!(
                                "{label} dim[{d}]={val} != arg[{arg}].dim[{dim}] ({base}) / {div}"
                            ));
                        }
                    }
                    DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let base = a.dims[dim as usize];
                        let prod = base
                            .checked_mul(u64::from(mul))
                            .ok_or_else(|| format!("{label} dim[{d}] MulDiv overflow"))?;
                        let d_u64 = u64::from(div);
                        if !prod.is_multiple_of(d_u64) || val != prod / d_u64 {
                            return Err(format!(
                                "{label} dim[{d}]={val} != arg[{arg}].dim[{dim}] ({base}) * {mul} / {div}"
                            ));
                        }
                    }
                    DimConstraint::EqRetDim { ret, dim } => {
                        let r = &ret_contracts[ret as usize];
                        if dim >= r.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing ret[{ret}].dim[{dim}]"
                            ));
                        }
                        let expected = r.dims[dim as usize];
                        if val != expected {
                            return Err(format!(
                                "{label} dim[{d}]={val} != ret[{ret}].dim[{dim}]={expected}"
                            ));
                        }
                    }
                    DimConstraint::AtLeast(min) => {
                        if val < u64::from(min) {
                            return Err(format!(
                                "{label} dim[{d}]={val} < required minimum {min}"
                            ));
                        }
                    }
                    DimConstraint::AddArgDim { arg, dim, add } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let expected = a.dims[dim as usize]
                            .checked_add(u64::from(add))
                            .ok_or_else(|| format!("{label} dim[{d}] AddArgDim overflow"))?;
                        if val != expected {
                            return Err(format!(
                                "{label} dim[{d}]={val} != arg[{arg}].dim[{dim}] + {add} ({expected})"
                            ));
                        }
                    }
                    DimConstraint::LogicalDivArgDim { arg, dim, div } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let pack = logical_pack_factor(a.dtype, subbyte_fp4);
                        let logical = a.dims[dim as usize]
                            .checked_mul(pack)
                            .ok_or_else(|| format!("{label} dim[{d}] LogicalDiv overflow"))?;
                        let d_u64 = u64::from(div);
                        if !logical.is_multiple_of(d_u64) || val != logical / d_u64 {
                            return Err(format!(
                                "{label} dim[{d}]={val} != logical arg[{arg}].dim[{dim}] ({logical}) / {div}"
                            ));
                        }
                    }
                    DimConstraint::SubMulArgDim { arg, dim, sub, mul } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let base = a.dims[dim as usize];
                        let sub_u64 = u64::from(sub);
                        if base <= sub_u64 {
                            return Err(format!(
                                "{label} dim[{d}] requires arg[{arg}].dim[{dim}] ({base}) > {sub}"
                            ));
                        }
                        let expected = (base - sub_u64)
                            .checked_mul(u64::from(mul))
                            .ok_or_else(|| format!("{label} dim[{d}] SubMulArgDim overflow"))?;
                        if val != expected {
                            return Err(format!(
                                "{label} dim[{d}]={val} != (arg[{arg}].dim[{dim}] - {sub}) * {mul} ({expected})"
                            ));
                        }
                    }
                    DimConstraint::CeilDivArgDim { arg, dim, div } => {
                        let base = arg_contracts[arg as usize].dims[dim as usize];
                        let expected = base.div_ceil(u64::from(div));
                        if val != expected {
                            return Err(format!(
                                "{label} dim[{d}]={val} != ceil(arg[{arg}].dim[{dim}] / {div}) ({expected})"
                            ));
                        }
                    }
                    DimConstraint::MultipleOfArgDim { arg, dim } => {
                        let a = &arg_contracts[arg as usize];
                        if dim >= a.rank {
                            return Err(format!(
                                "{label} dim[{d}] references missing arg[{arg}].dim[{dim}]"
                            ));
                        }
                        let base = a.dims[dim as usize];
                        if base == 0 || val == 0 || !val.is_multiple_of(base) {
                            return Err(format!(
                                "{label} dim[{d}]={val} must be a positive multiple of arg[{arg}].dim[{dim}] ({base})"
                            ));
                        }
                    }
                }
            }
        }
        None => {
            if contract.rank == 0 || contract.rank > 4 {
                return Err(format!("{label} rank {} out of 1..=4", contract.rank));
            }
            for (d, &val) in contract.dims.iter().enumerate().take(contract.rank as usize) {
                if val == 0 {
                    return Err(format!("{label} dim[{d}] must be > 0"));
                }
            }
        }
    }
    Ok(())
}

/// Evaluates one `ScalarParamRule` against validated argument buffer contracts (`Ok(None)` for
/// `ScalarParamRule::Any`), shared across `validate_stage4_launch_against_abi` and `rime-xla`.
pub fn eval_scalar_param_rule(
    rule: ScalarParamRule,
    arg_contracts: &[BufferContract],
    subbyte_fp4: bool,
) -> Result<Option<u64>, String> {
    match rule {
        ScalarParamRule::Any => Ok(None),
        ScalarParamRule::EqArgDim { arg, dim } => {
            let a = arg_contracts
                .get(arg as usize)
                .ok_or_else(|| format!("scalar rule arg[{arg}] out of range"))?;
            if dim >= a.rank {
                return Err(format!("scalar rule arg[{arg}].dim[{dim}] out of range"));
            }
            Ok(Some(a.dims[dim as usize]))
        }
        ScalarParamRule::EqArgDiv { arg, dim, div } => {
            let a = arg_contracts
                .get(arg as usize)
                .ok_or_else(|| format!("scalar rule arg[{arg}] out of range"))?;
            if dim >= a.rank {
                return Err(format!("scalar rule arg[{arg}].dim[{dim}] out of range"));
            }
            let base = a.dims[dim as usize];
            let d_u64 = u64::from(div);
            if d_u64 == 0 || !base.is_multiple_of(d_u64) {
                return Err(format!(
                    "arg[{arg}].dim[{dim}]={base} not divisible by {div}"
                ));
            }
            Ok(Some(base / d_u64))
        }
        ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
            let a = arg_contracts
                .get(arg as usize)
                .ok_or_else(|| format!("scalar rule arg[{arg}] out of range"))?;
            if dim >= a.rank {
                return Err(format!("scalar rule arg[{arg}].dim[{dim}] out of range"));
            }
            let pack = logical_pack_factor(a.dtype, subbyte_fp4);
            let logical = a.dims[dim as usize]
                .checked_mul(pack)
                .ok_or_else(|| format!("arg[{arg}].dim[{dim}] logical dim overflow"))?;
            let d_u64 = u64::from(div);
            if d_u64 == 0 || !logical.is_multiple_of(d_u64) {
                return Err(format!(
                    "logical arg[{arg}].dim[{dim}]={logical} not divisible by {div}"
                ));
            }
            Ok(Some(logical / d_u64))
        }
        ScalarParamRule::SubArgDim { arg, dim, sub } => {
            let a = arg_contracts
                .get(arg as usize)
                .ok_or_else(|| format!("scalar rule arg[{arg}] out of range"))?;
            if dim >= a.rank {
                return Err(format!("scalar rule arg[{arg}].dim[{dim}] out of range"));
            }
            let base = a.dims[dim as usize];
            let sub_u64 = u64::from(sub);
            if base <= sub_u64 {
                return Err(format!(
                    "requires arg[{arg}].dim[{dim}] ({base}) > {sub}"
                ));
            }
            Ok(Some(base - sub_u64))
        }
        ScalarParamRule::Fixed(val) => Ok(Some(u64::from(val))),
    }
}

/// Complete single-source-of-truth validation of a Stage 4 launch against its authenticated
/// `FormalKernelAbi` (used by BOTH Python `invoke_stage4_kernel` and Rust FFI `INSTANTIATE`).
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
    declared_aliases: Option<&[(u8, u8)]>,
) -> Result<(), String> {
    abi.validate_self()?;
    if block != abi.required_block {
        return Err(format!(
            "launch block {block:?} != formal ABI required block {:?}",
            abi.required_block
        ));
    }
    if cluster != abi.required_cluster {
        return Err(format!(
            "launch cluster {cluster:?} != formal ABI required cluster {:?}",
            abi.required_cluster
        ));
    }
    if smem_bytes != abi.smem_bytes {
        return Err(format!(
            "launch smem_bytes={smem_bytes} != formal ABI smem_bytes={}",
            abi.smem_bytes
        ));
    }
    if arg_contracts.len() != abi.arg_specs.len() || ret_contracts.len() != abi.ret_specs.len() {
        return Err(format!(
            "buffer contract arity ({}, {}) != formal ABI ({}, {})",
            arg_contracts.len(),
            ret_contracts.len(),
            abi.arg_specs.len(),
            abi.ret_specs.len()
        ));
    }
    for (i, (c, spec)) in arg_contracts.iter().zip(abi.arg_specs.iter()).enumerate() {
        check_buffer_against_spec(
            &format!("arg[{i}]"),
            c,
            spec,
            arg_contracts,
            ret_contracts,
            abi.subbyte_fp4,
        )?;
    }
    for (i, (c, spec)) in ret_contracts.iter().zip(abi.ret_specs.iter()).enumerate() {
        check_buffer_against_spec(
            &format!("ret[{i}]"),
            c,
            spec,
            arg_contracts,
            ret_contracts,
            abi.subbyte_fp4,
        )?;
    }

    // Validate grid dimensions against formal grid rules.
    for (axis, (&got, &rule)) in grid.iter().zip(abi.grid_rules.iter()).enumerate() {
        let expected = match rule {
            GridDimRule::Fixed(v) => u64::from(v),
            GridDimRule::EqArgDim { arg, dim } => arg_contracts[arg as usize].dims[dim as usize],
            GridDimRule::CeilDivArgDim { arg, dim, div, mul } => {
                let base = arg_contracts[arg as usize].dims[dim as usize];
                base.div_ceil(u64::from(div))
                    .checked_mul(u64::from(mul))
                    .ok_or_else(|| format!("grid[{axis}] overflow"))?
            }
            GridDimRule::EqRetDim { ret, dim } => ret_contracts[ret as usize].dims[dim as usize],
            GridDimRule::CeilDivArgDimClamped { arg, dim, div, mul, max } => {
                let base = arg_contracts[arg as usize].dims[dim as usize];
                base.div_ceil(u64::from(div))
                    .checked_mul(u64::from(mul))
                    .ok_or_else(|| format!("grid[{axis}] overflow"))?
                    .min(u64::from(max))
            }
        };
        if u64::from(got) != expected {
            return Err(format!(
                "launch grid[{axis}]={got} != formal ABI expected {expected}"
            ));
        }
    }

    // Validate exact param binding count, formal roles/indices, and scalar values.
    if bindings.len() != abi.param_roles.len() {
        return Err(format!(
            "param binding count {} != formal ABI count {}",
            bindings.len(),
            abi.param_roles.len()
        ));
    }
    for (idx, ((binding, &role), &srule)) in bindings
        .iter()
        .zip(abi.param_roles.iter())
        .zip(abi.scalar_rules.iter())
        .enumerate()
    {
        if !role.matches_binding(binding) {
            return Err(format!(
                "param #{idx} binding {binding:?} violates formal ABI role {role:?}"
            ));
        }
        if let Some(expected) = eval_scalar_param_rule(srule, arg_contracts, abi.subbyte_fp4)
            .map_err(|e| format!("scalar param #{idx}: {e}"))?
        {
            let got = match *binding {
                KernelParamBinding::ScalarU32(v) => u64::from(v),
                KernelParamBinding::ScalarU64(v) => v,
                _ => {
                    return Err(format!(
                        "param #{idx} expected integer scalar for {srule:?}"
                    ));
                }
            };
            if got != expected {
                return Err(format!(
                    "scalar param #{idx} value {got} != expected {expected} ({srule:?})"
                ));
            }
        }
    }

    // Reconcile hardware TMA legality, packed/native extents, row strides, and full byte spans.
    reconcile_bindings_with_contracts(bindings, target, arg_contracts, ret_contracts)?;

    // Enforce exact per-operand TMA box, encoding, element stride, swizzle, interleave, and OOB fill.
    for exp in &abi.tma_expectations {
        let p_idx = exp.param_index as usize;
        let spec = match &bindings[p_idx] {
            KernelParamBinding::TmaInput { spec, .. }
            | KernelParamBinding::TmaOutput { spec, .. } => spec,
            other => {
                return Err(format!(
                    "param #{p_idx} expected TMA binding for FormalTmaExpectation, got {other:?}"
                ));
            }
        };
        if spec.rank != u32::from(exp.rank) {
            return Err(format!(
                "TMA param #{p_idx} rank {} != formal ABI expected {}",
                spec.rank, exp.rank
            ));
        }
        if spec.data_type != exp.data_type {
            return Err(format!(
                "TMA param #{p_idx} data_type {:?} != formal ABI expected {:?}",
                spec.data_type, exp.data_type
            ));
        }
        let r = exp.rank as usize;
        if spec.box_dim[..r] != exp.box_dim[..r] {
            return Err(format!(
                "TMA param #{p_idx} box_dim {:?} != formal ABI expected {:?}",
                &spec.box_dim[..r],
                &exp.box_dim[..r]
            ));
        }
        if spec.element_stride[..r] != exp.element_stride[..r] {
            return Err(format!(
                "TMA param #{p_idx} element_stride {:?} != formal ABI expected {:?}",
                &spec.element_stride[..r],
                &exp.element_stride[..r]
            ));
        }
        if spec.swizzle != exp.swizzle {
            return Err(format!(
                "TMA param #{p_idx} swizzle {:?} != formal ABI expected {:?}",
                spec.swizzle, exp.swizzle
            ));
        }
        if spec.interleave != exp.interleave {
            return Err(format!(
                "TMA param #{p_idx} interleave {:?} != formal ABI expected {:?}",
                spec.interleave, exp.interleave
            ));
        }
        if spec.oob_fill != exp.oob_fill {
            return Err(format!(
                "TMA param #{p_idx} oob_fill {:?} != formal ABI expected {:?}",
                spec.oob_fill, exp.oob_fill
            ));
        }
    }

    // Validate caller-declared XLA input_output_aliases when provided (Python tracing seam).
    if let Some(aliases) = declared_aliases {
        for &(a, r) in aliases {
            if !abi
                .allowed_aliases
                .iter()
                .any(|rule| rule.arg_index == a && rule.ret_index == r)
            {
                return Err(format!(
                    "disallowed input_output_alias ({a} -> {r}): formal ABI allows {:?}",
                    abi.allowed_aliases
                ));
            }
        }
        for rule in &abi.allowed_aliases {
            if rule.required && !aliases.contains(&(rule.arg_index, rule.ret_index)) {
                return Err(format!(
                    "missing required input_output_alias ({} -> {})",
                    rule.arg_index, rule.ret_index
                ));
            }
        }
    }
    Ok(())
}

/// Validates runtime device buffer addresses against `abi.allowed_aliases` at `EXECUTE`/`RECORD`:
/// - Required aliases must point to the exact same non-null address.
/// - Non-permitted `(arg_i, ret_j)` pairs must not overlap in byte address space.
/// - Distinct result buffers `(ret_j1, ret_j2)` must not overlap.
pub fn validate_runtime_buffer_aliases(
    abi: &FormalKernelAbi,
    arg_addrs: &[usize],
    arg_contracts: &[BufferContract],
    ret_addrs: &[usize],
    ret_contracts: &[BufferContract],
) -> Result<(), String> {
    if arg_addrs.len() != arg_contracts.len() || ret_addrs.len() != ret_contracts.len() {
        return Err("runtime buffer address/contract arity mismatch".into());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::attention::{
        AttentionMask, AttentionPlanRequest, AttentionScheduleKind, FlashDecodeSpec,
        emit_flash_decode_split_kv_ptx,
    };
    use crate::codegen::ir::MmaDType;
    use crate::codegen::reduction::ReductionIoDType;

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
            },
            kv_head_major_pages: false,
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
            let mut dims = [1u64; 4];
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
}
