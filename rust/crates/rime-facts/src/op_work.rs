//! Exclusive Rust owner of operation work pricing, dot-product mode selection, and tiled
//! warp-shuffle reduction pricing (retiring Python pricing math in `op_work.py`).
//!
//! Pure safe sequential Rust (`#![forbid(unsafe_code)]`, Aeneas-extractable) sharing the single
//! `Work` / `TargetSpec` vocabulary across `rime-facts`, `rime-algebra`, and `rime-schedule`.

use crate::FactsError;
use crate::catalog::TargetSpec;
use crate::work::{
    KernelFormsKind, Work, conversion_form, ieee_division, kernel_form, mode_work_field,
    multiplied, polynomial_form, software_division_work, tpu_algorithm_precision, tpu_passes,
    xla_form,
};

/// Kind of kernel-form pricing table active for an equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormsTable {
    /// No kernel forms table (`forms=None` — XLA lowering pricing).
    None,
    /// `APPROXIMATE_FORMS` (fast default GPU kernel forms).
    Approximate,
    /// `ACCURATE_FORMS` (opt-in accurate GPU kernel forms).
    Accurate,
    /// Caller-supplied custom forms mapping (explicit override passed per op if present).
    Custom,
}

impl FormsTable {
    pub fn from_name(name: Option<&str>) -> Self {
        match name {
            None | Some("none") => Self::None,
            Some("approximate") => Self::Approximate,
            Some("accurate") => Self::Accurate,
            Some(_) => Self::Custom,
        }
    }

    pub const fn kernel_kind(self) -> Option<KernelFormsKind> {
        match self {
            Self::None => Some(KernelFormsKind::None),
            Self::Approximate => Some(KernelFormsKind::Approximate),
            Self::Accurate => Some(KernelFormsKind::Accurate),
            Self::Custom => None,
        }
    }
}

/// Optional explicit dot-algorithm arithmetic parameters supplied by JAX's `dot_arithmetic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DotArithmeticSpec {
    pub tf32: bool,
    pub lhs_bits: u8,
    pub rhs_bits: u8,
    pub operations: u32,
}

/// Single-source-of-truth floating-point, integer, boolean, complex, and opaque dtype metadata
/// shared across operation pricing (`rime-facts`), range/sign proofs (`rime-algebra::proofs`),
/// and solver-boundary validation (`rime-algebra::validate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DtypeInfo {
    pub is_floating: bool,
    pub is_integer: bool,
    pub is_signed: bool,
    pub is_bool: bool,
    pub itemsize: u8,
    pub bits: u16,
    /// `jnp.finfo(dtype).minexp` (least normal exponent; 0 for non-floats).
    pub minexp: i32,
    /// `jnp.finfo(dtype).maxexp` (one past max normal exponent; 0 for non-floats).
    pub maxexp: i32,
    /// `jnp.finfo(dtype).nmant` (explicit significand bits; 0 for non-floats).
    pub nmant: u16,
    /// Whether the format holds `-0.0` (no FNUZ format, whose `-0.0` code is its NaN, nor an unsigned
    /// one; false for non-floats).
    pub negative_zero: bool,
    /// Whether the format holds `+inf` and `-inf` (no `fn`, `fnuz` or `fnu` format; false for
    /// non-floats).
    pub infinities: bool,
    /// How many codes the format's NaN has: `2 * (2^nmant - 1)` in an IEEE layout (each sign, each
    /// nonzero significand), 2 in `float8_e4m3fn` (each sign), 1 in a FNUZ format and
    /// `float8_e8m0fnu`, none in an MX `float6` or `float4` format (0 for non-floats). A cast keeps a
    /// NaN a NaN but need not keep its code (it may quiet a signaling NaN or drop its payload).
    pub nan_codes: u64,
}

impl DtypeInfo {
    pub const BOOL: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: false,
        is_bool: true,
        itemsize: 1,
        bits: 8,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
        negative_zero: false,
        infinities: false,
        nan_codes: 0,
    };

    pub const F16: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 2,
        bits: 16,
        minexp: -14,
        maxexp: 16,
        nmant: 10,
        negative_zero: true,
        infinities: true,
        nan_codes: 2046,
    };

    pub const BF16: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 2,
        bits: 16,
        minexp: -126,
        maxexp: 128,
        nmant: 7,
        negative_zero: true,
        infinities: true,
        nan_codes: 254,
    };

    /// `float32` (`Float32` in the Lean extraction, where `F32` is the float type).
    #[cfg_attr(charon, charon::rename("Float32"))]
    pub const F32: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 4,
        bits: 32,
        minexp: -126,
        maxexp: 128,
        nmant: 23,
        negative_zero: true,
        infinities: true,
        nan_codes: 16_777_214,
    };

    /// `float64` (`Float64` in the Lean extraction, where `F64` is the float type).
    #[cfg_attr(charon, charon::rename("Float64"))]
    pub const F64: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 8,
        bits: 64,
        minexp: -1022,
        maxexp: 1024,
        nmant: 52,
        negative_zero: true,
        infinities: true,
        nan_codes: 9_007_199_254_740_990,
    };

    pub const F8_E4M3FN: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -6,
        maxexp: 9,
        nmant: 3,
        negative_zero: true,
        infinities: false,
        nan_codes: 2,
    };

    pub const F8_E5M2: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -14,
        maxexp: 16,
        nmant: 2,
        negative_zero: true,
        infinities: true,
        nan_codes: 6,
    };

    pub const F8_E4M3FNUZ: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -7,
        maxexp: 8,
        nmant: 3,
        negative_zero: false,
        infinities: false,
        nan_codes: 1,
    };

    pub const F8_E5M2FNUZ: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -15,
        maxexp: 16,
        nmant: 2,
        negative_zero: false,
        infinities: false,
        nan_codes: 1,
    };

    pub const F6_E2M3FN: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 6,
        minexp: 0,
        maxexp: 3,
        nmant: 3,
        negative_zero: true,
        infinities: false,
        nan_codes: 0,
    };

    pub const F6_E3M2FN: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 6,
        minexp: -2,
        maxexp: 5,
        nmant: 2,
        negative_zero: true,
        infinities: false,
        nan_codes: 0,
    };

    pub const F4_E2M1FN: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 4,
        minexp: 0,
        maxexp: 3,
        nmant: 1,
        negative_zero: true,
        infinities: false,
        nan_codes: 0,
    };

    pub const F8_E8M0FNU: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: false,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -127,
        maxexp: 128,
        nmant: 0,
        negative_zero: false,
        infinities: false,
        nan_codes: 1,
    };

    pub const F8_E4M3B11FNUZ: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -10,
        maxexp: 5,
        nmant: 3,
        negative_zero: false,
        infinities: false,
        nan_codes: 1,
    };

    pub const F8_E3M4: Self = Self {
        is_floating: true,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 1,
        bits: 8,
        minexp: -2,
        maxexp: 4,
        nmant: 4,
        negative_zero: true,
        infinities: true,
        nan_codes: 30,
    };

    pub const COMPLEX64: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 8,
        bits: 64,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
        negative_zero: false,
        infinities: false,
        nan_codes: 0,
    };

    pub const COMPLEX128: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: true,
        is_bool: false,
        itemsize: 16,
        bits: 128,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
        negative_zero: false,
        infinities: false,
        nan_codes: 0,
    };

    /// Non-real/opaque dtype (e.g. typed PRNG `key<fry>`, token): proves `NOWHERE`.
    pub const OPAQUE: Self = Self {
        is_floating: false,
        is_integer: false,
        is_signed: false,
        is_bool: false,
        itemsize: 0,
        bits: 0,
        minexp: 0,
        maxexp: 0,
        nmant: 0,
        negative_zero: false,
        infinities: false,
        nan_codes: 0,
    };

    pub const fn signed_int(bits: u16) -> Self {
        Self {
            is_floating: false,
            is_integer: true,
            is_signed: true,
            is_bool: false,
            itemsize: bits.div_ceil(8) as u8,
            bits,
            minexp: 0,
            maxexp: 0,
            nmant: 0,
            negative_zero: false,
            infinities: false,
            nan_codes: 0,
        }
    }

    pub const fn unsigned_int(bits: u16) -> Self {
        Self {
            is_floating: false,
            is_integer: true,
            is_signed: false,
            is_bool: false,
            itemsize: bits.div_ceil(8) as u8,
            bits,
            minexp: 0,
            maxexp: 0,
            nmant: 0,
            negative_zero: false,
            infinities: false,
            nan_codes: 0,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bool" | "bool_" => Some(Self::BOOL),
            "float16" => Some(Self::F16),
            "bfloat16" => Some(Self::BF16),
            "float32" => Some(Self::F32),
            "float64" => Some(Self::F64),
            "float8_e4m3fn" => Some(Self::F8_E4M3FN),
            "float8_e5m2" => Some(Self::F8_E5M2),
            "float8_e4m3fnuz" => Some(Self::F8_E4M3FNUZ),
            "float8_e5m2fnuz" => Some(Self::F8_E5M2FNUZ),
            "float8_e8m0fnu" => Some(Self::F8_E8M0FNU),
            "float8_e4m3b11fnuz" => Some(Self::F8_E4M3B11FNUZ),
            "float8_e3m4" => Some(Self::F8_E3M4),
            "float6_e2m3fn" => Some(Self::F6_E2M3FN),
            "float6_e3m2fn" => Some(Self::F6_E3M2FN),
            "float4_e2m1fn" => Some(Self::F4_E2M1FN),
            "complex64" => Some(Self::COMPLEX64),
            "complex128" => Some(Self::COMPLEX128),
            "int2" => Some(Self::signed_int(2)),
            "int4" => Some(Self::signed_int(4)),
            "int8" => Some(Self::signed_int(8)),
            "int16" => Some(Self::signed_int(16)),
            "int32" => Some(Self::signed_int(32)),
            "int64" => Some(Self::signed_int(64)),
            "uint2" => Some(Self::unsigned_int(2)),
            "uint4" => Some(Self::unsigned_int(4)),
            "uint8" => Some(Self::unsigned_int(8)),
            "uint16" => Some(Self::unsigned_int(16)),
            "uint32" => Some(Self::unsigned_int(32)),
            "uint64" => Some(Self::unsigned_int(64)),
            "float0" | "void" | "token" => Some(Self::OPAQUE),
            other if other.starts_with("key<") || other.starts_with("prng_key") => {
                Some(Self::OPAQUE)
            }
            _ => None,
        }
    }

    #[inline]
    pub const fn is_complex(&self) -> bool {
        !self.is_floating && !self.is_integer && !self.is_bool && self.is_signed && self.bits >= 64
    }

    #[inline]
    pub const fn is_opaque(&self) -> bool {
        !self.is_floating && !self.is_integer && !self.is_bool && !self.is_complex()
    }

    /// `(nexp, nmant)` matching `jnp.finfo(dtype)` for floating formats.
    #[inline]
    pub const fn float_format_bits(&self) -> Option<(u32, u32)> {
        if !self.is_floating {
            return None;
        }
        let sign_bits = if self.is_signed { 1u16 } else { 0u16 };
        let nexp = self.bits.saturating_sub(self.nmant + sign_bits);
        Some((nexp as u32, self.nmant as u32))
    }

    /// Largest power of two strictly under `finfo.max`, matching `engine.reach_of`.
    pub const fn reach(&self) -> Option<i64> {
        if self.is_floating {
            Some(self.maxexp as i64 - 1)
        } else {
            None
        }
    }

    /// Exact finite maximum value (`jnp.finfo(dtype).max`) for floating dtypes, each an exact `f64`
    /// literal (`f64::MAX` and `f32::MAX` among them).
    pub const fn finfo_max(&self) -> Option<f64> {
        if !self.is_floating {
            return None;
        }
        match (self.bits, self.maxexp, self.nmant) {
            (64, 1024, _) => Some(1.797_693_134_862_315_7e308),
            (32, 128, _) => Some(3.402_823_466_385_288_6e38),
            (16, 128, 7) => Some(3.389_531_389_251_535_5e38),
            (16, 16, 10) => Some(65_504.0),
            (8, 16, 2) => Some(57_344.0),
            (8, 9, 3) => Some(448.0),
            (8, 8, 3) => Some(240.0),
            (8, 5, 3) => Some(30.0),
            (8, 4, 4) => Some(15.5),
            (8, 128, 0) => Some(1.701_411_834_604_692_3e38),
            (6, 5, 2) => Some(28.0),
            (6, 3, 3) => Some(7.5),
            (4, 3, 1) => Some(6.0),
            _ => None,
        }
    }

    /// Exact finite minimum value (`jnp.finfo(dtype).min`) for floating dtypes.
    pub const fn finfo_min(&self) -> Option<f64> {
        let Some(max) = self.finfo_max() else {
            return None;
        };
        if self.is_signed {
            Some(-max)
        } else if self.bits == 8 && self.minexp == -127 && self.nmant == 0 {
            // Exact 2^-127 for unsigned `float8_e8m0fnu`.
            Some(5.877_471_754_111_438e-39)
        } else {
            Some(0.0)
        }
    }

    /// Real component dtype of a complex dtype (`complex64 -> float32`, `complex128 -> float64`).
    pub const fn complex_component(&self) -> Option<Self> {
        if !self.is_complex() {
            return None;
        }
        if self.bits == 64 {
            Some(Self::F32)
        } else if self.bits == 128 {
            Some(Self::F64)
        } else {
            None
        }
    }

    /// Power of two bounding every integer of this dtype (`2^(bits - 1)` signed, `2^bits` unsigned).
    pub const fn integer_range(&self) -> i64 {
        self.bits as i64 - if self.is_signed { 1 } else { 0 }
    }

    /// Whether converting from floating `self` to floating `target` preserves every value: every
    /// finite one (normal and subnormal, including the finite extrema), and `-0.0`, the infinities and
    /// NaN where `self` holds them.
    pub const fn lossless_float_in(&self, target: &Self) -> bool {
        if !self.is_floating || !target.is_floating {
            return false;
        }
        if self.is_signed && !target.is_signed {
            return false;
        }
        if !target.holds_specials_of(self) {
            return false;
        }
        let (Some(src_min), Some(src_max), Some(dst_min), Some(dst_max)) = (
            self.finfo_min(),
            self.finfo_max(),
            target.finfo_min(),
            target.finfo_max(),
        ) else {
            return false;
        };
        let src_sub = self.minexp - (self.nmant as i32);
        let dst_sub = target.minexp - (target.nmant as i32);
        target.nmant >= self.nmant
            && target.minexp <= self.minexp
            && src_sub >= dst_sub
            && target.maxexp >= self.maxexp
            && src_min >= dst_min
            && src_max <= dst_max
    }

    /// Whether `self` holds each special value `source` does: `-0.0`, the infinities, NaN.
    const fn holds_specials_of(&self, source: &Self) -> bool {
        (self.negative_zero || !source.negative_zero)
            && (self.infinities || !source.infinities)
            && (self.nan_codes > 0 || source.nan_codes == 0)
    }

    /// Whether a cast of each code of floating `self` to `target` and back gives that code:
    /// `lossless_float_in` keeps each value, and the value names the code but for NaN, which a
    /// cast keeps a NaN but not its code, so `self`'s NaN has one code or none (a FNUZ format,
    /// `float8_e8m0fnu`, an MX format; never an IEEE one, whose signaling NaN a cast may quiet).
    pub const fn round_trips_in(&self, target: &Self) -> bool {
        self.nan_codes <= 1 && self.lossless_float_in(target)
    }

    /// Single-source-of-truth lossless value containment matching
    /// `dew.nn.precision_values.dtype_lossless_in`, so a cast there and back keeps each value (a
    /// NaN a NaN, not its code: `round_trips_in`): identical dtypes, floating widening (checking
    /// special values, significand bits, normal exponent range, least subnormal, and finite
    /// extrema), and explicit complex component lifting.
    pub fn lossless_in(&self, target: &Self) -> bool {
        if self == target {
            return true;
        }
        if let Some(dst_comp) = target.complex_component() {
            let src = match self.complex_component() {
                Some(src_comp) => src_comp,
                None => *self,
            };
            return src.lossless_in(&dst_comp);
        }
        self.lossless_float_in(target)
    }
}

/// Single-source-of-truth lossless value containment by canonical JAX/NumPy dtype name.
pub fn dtype_lossless_in(src_name: &str, dst_name: &str) -> bool {
    src_name == dst_name || named(src_name, dst_name, DtypeInfo::lossless_in)
}

/// Whether a cast there and back gives each code (`DtypeInfo::round_trips_in`), by canonical
/// JAX/NumPy dtype name.
pub fn dtype_round_trips_in(src_name: &str, dst_name: &str) -> bool {
    named(src_name, dst_name, DtypeInfo::round_trips_in)
}

/// `relation` of two dtypes by name; false where either name is no dtype's.
fn named(
    src_name: &str,
    dst_name: &str,
    relation: impl Fn(&DtypeInfo, &DtypeInfo) -> bool,
) -> bool {
    match (
        DtypeInfo::from_name(src_name),
        DtypeInfo::from_name(dst_name),
    ) {
        (Some(src), Some(dst)) => relation(&src, &dst),
        _ => false,
    }
}

/// Float format metadata `(nexp, nmant)` for `reduce_precision` pricing.
pub fn float_format_bits(dtype_name: &str) -> Option<(u32, u32)> {
    DtypeInfo::from_name(dtype_name)?.float_format_bits()
}

/// Complete physical storage byte width per element matching JAX/NumPy `.itemsize`.
pub fn dtype_itemsize(dtype_name: &str) -> Option<u32> {
    DtypeInfo::from_name(dtype_name).map(|d| u32::from(d.itemsize))
}

pub fn is_integer_or_bool_dtype(dtype_name: &str) -> bool {
    DtypeInfo::from_name(dtype_name).is_some_and(|d| d.is_integer || d.is_bool)
}

pub fn is_integer_dtype(dtype_name: &str) -> bool {
    DtypeInfo::from_name(dtype_name).is_some_and(|d| d.is_integer)
}

pub fn is_half_dtype(dtype_name: &str) -> bool {
    matches!(dtype_name, "float16" | "bfloat16")
}

pub fn is_fp8_dtype(dtype_name: &str) -> bool {
    matches!(
        dtype_name,
        "float8_e4m3fn"
            | "float8_e5m2"
            | "float8_e4m3fnuz"
            | "float8_e5m2fnuz"
            | "float8_e4m3b11fnuz"
            | "float8_e3m4"
    )
}

pub fn is_divided_dtype(dtype_name: &str) -> bool {
    matches!(dtype_name, "float32" | "bfloat16" | "float16")
}

pub fn is_operation_prim(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "add"
            | "and"
            | "ceil"
            | "clamp"
            | "div"
            | "eq"
            | "floor"
            | "ge"
            | "gt"
            | "le"
            | "lt"
            | "max"
            | "min"
            | "mul"
            | "ne"
            | "neg"
            | "not"
            | "or"
            | "rem"
            | "select_n"
            | "shift_left"
            | "shift_right_logical"
            | "shift_right_arithmetic"
            | "sign"
            | "sub"
            | "xor"
            | "integer_pow"
            | "square"
            | "round"
            | "one_minus_square"
            | "add_any"
            | "clz"
            | "is_finite"
            | "erf"
            | "expm1"
            | "nextafter"
            | "correctly_rounded_divide"
    )
}

pub fn is_reduction_prim(name: &str) -> bool {
    matches!(
        name,
        "reduce_max"
            | "reduce_min"
            | "reduce_sum"
            | "reduce_prod"
            | "reduce_and"
            | "reduce_or"
            | "reduce_xor"
    )
}

pub fn is_special_prim(name: &str) -> bool {
    matches!(
        name,
        "exp"
            | "exp2"
            | "log"
            | "log2"
            | "log1p"
            | "tanh"
            | "logistic"
            | "sin"
            | "cos"
            | "sqrt"
            | "rsqrt"
            | "pow"
    )
}

pub fn is_free_prim(name: &str) -> bool {
    matches!(
        name,
        "axis_index"
            | "barrier_arrive"
            | "barrier_wait"
            | "bitcast_convert_type"
            | "broadcast_in_dim"
            | "commit_smem"
            | "commit_tmem"
            | "griddepcontrol_launch_dependents"
            | "griddepcontrol_wait"
            | "iota"
            | "layout_cast"
            | "optimization_barrier"
            | "set_max_registers"
            | "slice"
            | "squeeze"
            | "reshape"
            | "transpose"
            | "tcgen05_commit_arrive"
            | "wgmma_wait"
            | "wait_smem_to_gmem"
            | "wait_load_tmem"
            | "wgmma_accumulator_deref"
            | "wgmma_accumulator_store"
            | "load"
            | "store"
            | "swap"
            // `jax._src.pallas.mosaic_gpu.primitives.async_load_tmem_p` has `.name == "async_load"`.
            | "async_load"
            | "async_store_tmem"
            | "get"
            | "program_id"
            | "dma_wait"
            | "wait_gmem_to_smem"
            | "reshard"
            | "gather"
            | "dynamic_slice"
            | "dynamic_update_slice"
            | "concatenate"
            | "pad"
            | "rev"
            // A TPU core's rotation of a value's rows or lanes (Pallas TPU's `roll`), its XLU's, as a
            // `transpose` is.
            | "roll"
            | "split"
            | "copy"
            | "stack"
            | "tile"
            | "unstack"
            | "commit_group"
            | "stop_gradient"
            | "pvary"
            | "reduced_vary_cast"
            | "get_global"
            | "async_prefetch"
    )
}

/// Exclusive Rust product-mode rule returning `(work_field, passes)` for `dot_general`.
pub fn product_mode_rules(
    target: &TargetSpec,
    dot_arith: Option<DotArithmeticSpec>,
    tpu_preset_name: Option<&str>,
    lhs_dtype: &str,
    rhs_dtype: &str,
    precision_names: &[&str],
    asks_default: bool,
) -> Result<(&'static str, i64), FactsError> {
    let is_tpu = target.is_tpu();
    if let Some(arith) = dot_arith {
        if is_tpu {
            if let Some(preset) = tpu_preset_name
                && let Some(prec) = tpu_algorithm_precision(preset)
                && let Some(passes) = tpu_passes(prec)
            {
                return Ok((mode_work_field("16bit"), passes));
            }
            return Ok((mode_work_field("unrun"), 1));
        }
        let mode = if arith.tf32 {
            "tf32"
        } else if arith.lhs_bits == 16 && arith.rhs_bits == 16 {
            "16bit"
        } else if arith.lhs_bits == 8 && arith.rhs_bits == 8 {
            "8bit"
        } else {
            "fp32"
        };
        return Ok((mode_work_field(mode), arith.operations as i64));
    }

    if is_half_dtype(lhs_dtype) && is_half_dtype(rhs_dtype) {
        return Ok((mode_work_field("16bit"), 1));
    }
    if is_fp8_dtype(lhs_dtype) && is_fp8_dtype(rhs_dtype) {
        return Ok((mode_work_field("8bit"), 1));
    }
    let both_f32 = lhs_dtype == "float32" && rhs_dtype == "float32";
    if both_f32 && is_tpu {
        let mut max_passes = 1i64;
        if precision_names.is_empty() {
            max_passes = tpu_passes("DEFAULT").unwrap_or(1);
        } else {
            let mut i = 0usize;
            while i < precision_names.len() {
                let p = tpu_passes(precision_names[i]).ok_or_else(|| {
                    FactsError::UnknownWorkField(format!(
                        "unknown TPU precision {}",
                        precision_names[i]
                    ))
                })?;
                if p > max_passes {
                    max_passes = p;
                }
                i += 1;
            }
        }
        return Ok((mode_work_field("16bit"), max_passes));
    }
    let tf32 = precision_names.len() == 1 && precision_names[0] == "HIGH";
    if both_f32 && (tf32 || asks_default) {
        return Ok((mode_work_field("tf32"), 1));
    }
    Ok((mode_work_field("fp32"), 1))
}

/// Elementwise operation work for a single primitive given output element count and last-input dtype.
pub fn operated_work(prim_name: &str, last_input_dtype: &str, out_elements: f64) -> Work {
    let count = if prim_name == "clamp" {
        2.0 * out_elements
    } else {
        out_elements
    };
    if !is_integer_or_bool_dtype(last_input_dtype) {
        Work {
            operations: count,
            ..Work::default()
        }
    } else if prim_name == "mul" {
        Work {
            integer_multiply_adds: count,
            ..Work::default()
        }
    } else {
        Work {
            integer_operations: count,
            ..Work::default()
        }
    }
}

/// Exact integer-op work per element for `lax.reduce_precision` matching `reduced_precision`.
pub fn reduce_precision_per_element(
    src_dtype: &str,
    exponent_bits: u32,
    mantissa_bits: u32,
) -> Result<Work, FactsError> {
    let (nexp, nmant) = float_format_bits(src_dtype)
        .ok_or_else(|| FactsError::UnknownWorkField(format!("non-float reduce_precision dtype {src_dtype}")))?;
    let dropped = nmant.saturating_sub(mantissa_bits);
    if dropped == 0 && exponent_bits >= nexp {
        return Ok(Work::default());
    }
    let mut int_ops = 3u32; // NaN mask + gt + final select
    if dropped > 0 {
        int_ops += 5; // shift_right_logical + and + add + add + and
    }
    if exponent_bits < nexp {
        int_ops += 7; // 2x and + gt + or + select + le + select
    }
    Ok(Work {
        integer_operations: int_ops as f64,
        ..Work::default()
    })
}

fn form_lookup(
    prim_name: &str,
    forms_table: FormsTable,
    custom_override: Option<&Work>,
) -> Option<Work> {
    match forms_table {
        FormsTable::None => None,
        FormsTable::Approximate => kernel_form(KernelFormsKind::Approximate, prim_name),
        FormsTable::Accurate => kernel_form(KernelFormsKind::Accurate, prim_name),
        FormsTable::Custom => custom_override.cloned(),
    }
}

/// Complete equation-level pricing inputs passed across the thin Python boundary.
pub struct OpWorkRequest<'a> {
    pub prim_name: &'a str,
    pub in_dtypes: &'a [&'a str],
    pub in_elements: &'a [f64],
    pub out_dtypes: &'a [&'a str],
    pub out_elements: &'a [f64],
    pub forms_table: FormsTable,
    pub custom_form_override: Option<&'a Work>,
    pub fp32_override: Option<bool>,
    pub reduce_precision_bits: Option<(u32, u32)>,
    pub int_pow_exponent: Option<i64>,
    pub convert_new_dtype: Option<&'a str>,
    pub dot_contracted_elements: Option<f64>,
    pub dot_arith: Option<DotArithmeticSpec>,
    pub dot_tpu_preset: Option<&'a str>,
    pub dot_precision_names: &'a [&'a str],
    pub dot_asks_default: bool,
}

fn all_outputs_fp32(out_dtypes: &[&str], fp32_override: Option<bool>) -> bool {
    match fp32_override {
        Some(v) => v,
        None => {
            let mut i = 0usize;
            while i < out_dtypes.len() {
                if out_dtypes[i] != "float32" {
                    return false;
                }
                i += 1;
            }
            true
        }
    }
}

fn sum_f64(xs: &[f64]) -> f64 {
    let mut total = 0.0;
    let mut i = 0usize;
    while i < xs.len() {
        total += xs[i];
        i += 1;
    }
    total
}

/// Exclusive Rust equation work pricing rule (replaces `op_work.py:operation_work`).
pub fn operation_work_rules(
    req: &OpWorkRequest<'_>,
    target: &TargetSpec,
) -> Result<Work, FactsError> {
    let is_cuda_mp = target.architecture().multiprocessor.is_some();
    let is_fp32 = all_outputs_fp32(req.out_dtypes, req.fp32_override);
    let is_fp32_cuda = is_cuda_mp && is_fp32;
    let total_out = sum_f64(req.out_elements);

    if req.prim_name == "reduce_precision" {
        let (exp_bits, mant_bits) = req.reduce_precision_bits.ok_or_else(|| {
            FactsError::UnknownWorkField("reduce_precision missing exponent/mantissa bits".into())
        })?;
        let src_dt = req.in_dtypes.first().copied().unwrap_or("float32");
        let per_elem = reduce_precision_per_element(src_dt, exp_bits, mant_bits)?;
        let out0 = req.out_elements.first().copied().unwrap_or(0.0);
        return Ok(per_elem.repeated(out0));
    }

    if req.prim_name == "correctly_rounded_divide" {
        if let Some(native) = form_lookup("correctly_rounded_divide", req.forms_table, req.custom_form_override) {
            return Ok(native.repeated(total_out));
        }
        let kind = req.forms_table.kernel_kind().ok_or_else(|| {
            FactsError::UnknownWorkField(format!(
                "no stated software division for custom forms on {}",
                target.generation
            ))
        })?;
        let mut i = 0usize;
        while i < req.in_dtypes.len() {
            if !is_divided_dtype(req.in_dtypes[i]) {
                return Err(FactsError::UnknownWorkField(format!(
                    "no stated software division on {} over dtype {}",
                    target.generation, req.in_dtypes[i]
                )));
            }
            i += 1;
        }
        let stated = software_division_work(is_cuda_mp, kind);
        let mut acc = stated.repeated(total_out);
        let mut idx = 0usize;
        while idx < req.in_dtypes.len() {
            let dt = req.in_dtypes[idx];
            if dt != "float32" {
                let elems = req.in_elements.get(idx).copied().unwrap_or(0.0);
                let conv = convert_work(dt, "float32", elems, req.forms_table);
                acc = acc.add_parallel(&conv)?;
            }
            idx += 1;
        }
        return Ok(acc);
    }

    if req.prim_name == "div" && is_fp32_cuda {
        let div_form = match req.forms_table {
            FormsTable::None => Some(ieee_division()),
            _ => form_lookup("div", req.forms_table, req.custom_form_override),
        };
        if let Some(form) = div_form {
            return Ok(form.repeated(total_out));
        }
    }

    if req.prim_name == "integer_pow" {
        let y = req.int_pow_exponent.unwrap_or(1);
        let power = y.unsigned_abs();
        let last_dt = req.in_dtypes.last().copied().unwrap_or("float32");
        let squared = operated_work("mul", last_dt, total_out);
        let bit_len = 64 - power.leading_zeros();
        let popcount = power.count_ones();
        let mults = (bit_len + popcount).saturating_sub(2);
        let squarings = squared.repeated(mults as f64);
        if y >= 0 {
            return Ok(squarings);
        }
        // Negative integer power adds one `div` work.
        let div_work = if is_fp32_cuda {
            let div_form = match req.forms_table {
                FormsTable::None => Some(ieee_division()),
                _ => form_lookup("div", req.forms_table, req.custom_form_override),
            };
            match div_form {
                Some(form) => form.repeated(total_out),
                None => operated_work("div", last_dt, total_out),
            }
        } else {
            operated_work("div", last_dt, total_out)
        };
        return squarings.add_parallel(&div_work);
    }

    if matches!(req.prim_name, "erf" | "atan2")
        && is_fp32
        && polynomial_form(req.prim_name).is_some()
        && let Some(form) = form_lookup(req.prim_name, req.forms_table, req.custom_form_override)
    {
        return Ok(form.repeated(total_out));
    }

    if is_operation_prim(req.prim_name) {
        let last_dt = req.in_dtypes.last().copied().unwrap_or("float32");
        return Ok(operated_work(req.prim_name, last_dt, total_out));
    }

    if is_reduction_prim(req.prim_name) {
        let in0 = req.in_elements.first().copied().unwrap_or(0.0);
        return Ok(Work {
            operations: in0,
            ..Work::default()
        });
    }

    if is_special_prim(req.prim_name) {
        if req.forms_table == FormsTable::None {
            let measured = if is_fp32_cuda {
                xla_form(req.prim_name)
            } else {
                None
            };
            return Ok(match measured {
                Some(form) => form.repeated(total_out),
                None => Work {
                    exponentials: total_out,
                    ..Work::default()
                },
            });
        }
        return Ok(match form_lookup(req.prim_name, req.forms_table, req.custom_form_override) {
            Some(form) => form.repeated(total_out),
            None => Work {
                unpriced_operations: total_out,
                ..Work::default()
            },
        });
    }

    if req.prim_name == "convert_element_type" {
        let src_dt = req.in_dtypes.first().copied().unwrap_or("float32");
        let dst_dt = req
            .convert_new_dtype
            .or_else(|| req.out_dtypes.first().copied())
            .unwrap_or(src_dt);
        return Ok(convert_work(src_dt, dst_dt, total_out, req.forms_table));
    }

    if req.prim_name == "dot_general" {
        let lhs_dt = req.in_dtypes.first().copied().unwrap_or("float32");
        let rhs_dt = req.in_dtypes.get(1).copied().unwrap_or(lhs_dt);
        let (field, passes) = product_mode_rules(
            target,
            req.dot_arith,
            req.dot_tpu_preset,
            lhs_dt,
            rhs_dt,
            req.dot_precision_names,
            req.dot_asks_default,
        )?;
        let out0 = req.out_elements.first().copied().unwrap_or(0.0);
        let contracted = req.dot_contracted_elements.unwrap_or(1.0);
        let flops = 2.0 * out0 * contracted * (passes as f64);
        return multiplied(field, flops);
    }

    if is_free_prim(req.prim_name) {
        return Ok(Work::default());
    }

    Ok(Work {
        unpriced_operations: total_out,
        ..Work::default()
    })
}

fn convert_work(src_dt: &str, dst_dt: &str, elements: f64, forms_table: FormsTable) -> Work {
    if src_dt == dst_dt {
        return Work::default();
    }
    if matches!(forms_table, FormsTable::Approximate | FormsTable::Accurate)
        && let Some(form) = conversion_form(src_dt, dst_dt)
    {
        return form.repeated(elements);
    }
    Work {
        conversions: elements,
        ..Work::default()
    }
}

/// Whether `prim_name` uses hardware `redux.sync` across all 32 warp lanes on `capability`.
pub fn supports_warp_redux(
    prim_name: &str,
    dtype_name: &str,
    capability: Option<(u8, u8)>,
) -> bool {
    let itemsize = dtype_itemsize(dtype_name).unwrap_or_default();
    if itemsize == 4 && is_integer_dtype(dtype_name) {
        return matches!(prim_name, "reduce_sum" | "reduce_max" | "reduce_min");
    }
    let blackwell = matches!(capability, Some((10, _)));
    blackwell
        && matches!(dtype_name, "float32")
        && matches!(prim_name, "reduce_max" | "reduce_min")
}

/// Exclusive Rust warp-shuffle reduction pricing (`op_work.py:laid_reduction`).
#[allow(clippy::too_many_arguments)]
pub fn laid_reduction_work(
    prim_name: &str,
    dtype_name: &str,
    capability: Option<(u8, u8)>,
    warp_spread_in: u64,
    warp_spread_out: u64,
    lane_spread_in: u64,
    lane_spread_out: u64,
    every_lane: bool,
    given_elements: u64,
    kept_elements: u64,
    kept_registers: u64,
    reduced_vector_length: u64,
    threads: u64,
) -> Option<Work> {
    if warp_spread_out > warp_spread_in {
        return None;
    }
    if every_lane && supports_warp_redux(prim_name, dtype_name, capability) {
        return None;
    }
    if lane_spread_in == 0 || lane_spread_out < lane_spread_in {
        return None;
    }
    let ratio = lane_spread_out / lane_spread_in;
    let rounds = if ratio <= 1 { 0 } else { ratio.ilog2() as u64 };
    let itemsize = dtype_itemsize(dtype_name)? as u64;
    let bytes_per_vec = reduced_vector_length * itemsize;
    let words_per_reg = bytes_per_vec.div_ceil(4);
    let words = kept_registers * words_per_reg;
    let ops = (given_elements.saturating_sub(kept_elements) + rounds * kept_elements) * threads;
    let shuffles = rounds * words * threads;
    Some(Work {
        operations: ops as f64,
        shuffles: shuffles as f64,
        ..Work::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::target_by_generation;

    #[test]
    fn reduce_precision_op_counts_match_jax_lowering() {
        assert_eq!(reduce_precision_per_element("float32", 8, 23).unwrap(), Work::default());
        assert_eq!(
            reduce_precision_per_element("float32", 8, 7).unwrap().integer_operations,
            8.0
        );
        assert_eq!(
            reduce_precision_per_element("float32", 5, 10).unwrap().integer_operations,
            15.0
        );
    }

    #[test]
    fn operation_work_prices_div_dot_pow_and_laid_reduction() {
        let h100 = target_by_generation("sm90").unwrap();
        let div_req = OpWorkRequest {
            prim_name: "div",
            in_dtypes: &["float32", "float32"],
            in_elements: &[1024.0, 1024.0],
            out_dtypes: &["float32"],
            out_elements: &[1024.0],
            forms_table: FormsTable::None,
            custom_form_override: None,
            fp32_override: None,
            reduce_precision_bits: None,
            int_pow_exponent: None,
            convert_new_dtype: None,
            dot_contracted_elements: None,
            dot_arith: None,
            dot_tpu_preset: None,
            dot_precision_names: &[],
            dot_asks_default: false,
        };
        let div_w = operation_work_rules(&div_req, &h100).unwrap();
        assert_eq!(div_w.exponentials, 1024.0);
        assert_eq!(div_w.operations, 6144.0);

        let pow_req = OpWorkRequest {
            prim_name: "integer_pow",
            int_pow_exponent: Some(-3),
            ..div_req
        };
        let pow_w = operation_work_rules(&pow_req, &h100).unwrap();
        // |-3| = 3 -> bit_len=2, popcount=2 -> 2 squarings + 1 IEEE div (6 ops + 1 exp)
        assert_eq!(pow_w.exponentials, 1024.0);
        assert_eq!(pow_w.operations, 8192.0);

        let red = laid_reduction_work(
            "reduce_sum",
            "float32",
            Some((9, 0)),
            1,
            1,
            1,
            32,
            true,
            16,
            4,
            2,
            2,
            128,
        )
        .unwrap();
        // rounds=5, words=2*ceil(8/4)=4, ops=(16-4 + 5*4)*128=4096, shuffles=5*4*128=2560
        assert_eq!(red.operations, 4096.0);
        assert_eq!(red.shuffles, 2560.0);

        // Complete physical-width dtype table covers narrow ints, FP8/FP4 variants, and opaque zero-byte types.
        assert_eq!(dtype_itemsize("float0"), Some(0));
        assert_eq!(dtype_itemsize("int2"), Some(1));
        assert_eq!(dtype_itemsize("uint2"), Some(1));
        assert_eq!(dtype_itemsize("int4"), Some(1));
        assert_eq!(dtype_itemsize("uint4"), Some(1));
        assert_eq!(dtype_itemsize("float8_e8m0fnu"), Some(1));
        assert_eq!(dtype_itemsize("float8_e4m3b11fnuz"), Some(1));
        assert_eq!(dtype_itemsize("float8_e3m4"), Some(1));
        assert_eq!(dtype_itemsize("float6_e2m3fn"), Some(1));
        assert_eq!(dtype_itemsize("float6_e3m2fn"), Some(1));
        assert_eq!(float_format_bits("float6_e2m3fn"), Some((2, 3)));
        assert_eq!(float_format_bits("float6_e3m2fn"), Some((3, 2)));
        assert_eq!(DtypeInfo::F64.finfo_max(), Some(f64::MAX));
        assert_eq!(DtypeInfo::F32.finfo_max(), Some(f64::from(f32::MAX)));
        assert_eq!(DtypeInfo::F6_E2M3FN.finfo_max(), Some(7.5));
        assert_eq!(DtypeInfo::F6_E3M2FN.finfo_max(), Some(28.0));
        assert!(DtypeInfo::F6_E2M3FN.lossless_float_in(&DtypeInfo::F32));
        assert!(DtypeInfo::F6_E3M2FN.lossless_float_in(&DtypeInfo::F32));
        assert!(dtype_lossless_in("bfloat16", "float32"));
        assert!(dtype_lossless_in("float32", "complex64"));
        assert!(dtype_lossless_in("complex64", "complex128"));
        assert!(!dtype_lossless_in("complex64", "float64"));
        assert!(!dtype_lossless_in("float64", "complex64"));
        assert!(!dtype_lossless_in("int32", "float32"));
        assert!(dtype_lossless_in("int32", "int32"));
        assert!(!dtype_lossless_in("float8_e8m0fnu", "float32"));
        assert!(dtype_lossless_in("float8_e8m0fnu", "float64"));
        assert!(!dtype_lossless_in("float8_e4m3fn", "float8_e4m3fnuz"));
        assert!(!dtype_lossless_in("float8_e4m3fnuz", "float8_e4m3fn"));
        // FNUZ formats hold no `-0.0` and no infinity, so a round trip through one would lose them.
        assert!(!dtype_lossless_in("float8_e5m2", "float8_e5m2fnuz"));
        assert!(!dtype_lossless_in("float4_e2m1fn", "float8_e4m3fnuz"));
        assert!(!dtype_lossless_in("float6_e3m2fn", "float8_e5m2fnuz"));
        assert!(dtype_lossless_in("float8_e4m3fnuz", "float16"));
        assert!(dtype_lossless_in("float4_e2m1fn", "float8_e4m3fn"));
        // A cast keeps a NaN a NaN, not its code: only a format whose NaN has one code (or none)
        // gets each code back.
        assert!(dtype_lossless_in("float8_e5m2", "float16"));
        assert!(!dtype_round_trips_in("float8_e5m2", "float16"));
        assert!(!dtype_round_trips_in("bfloat16", "float32"));
        assert!(!dtype_round_trips_in("float8_e4m3fn", "float16"));
        assert!(!dtype_round_trips_in("float32", "complex64"));
        assert!(dtype_round_trips_in("float8_e4m3fnuz", "float16"));
        assert!(dtype_round_trips_in("float8_e8m0fnu", "float64"));
        assert!(dtype_round_trips_in("float4_e2m1fn", "float8_e4m3fn"));
        assert!(!dtype_round_trips_in("float8_e5m2", "float8_e5m2fnuz"));
        assert_eq!(dtype_itemsize("float4_e2m1fn"), Some(1));
        assert_eq!(dtype_itemsize("bogus_dtype"), None);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_reduce_precision_and_laid_reduction_no_panic() {
        let exp: u32 = kani::any();
        let mant: u32 = kani::any();
        kani::assume(exp <= 16 && mant <= 64);
        let w = reduce_precision_per_element("float32", exp, mant).unwrap();
        assert!(w.integer_operations >= 0.0 && w.integer_operations <= 15.0);

        let lane_in_pow: u32 = kani::any();
        let lane_out_pow: u32 = kani::any();
        kani::assume(lane_in_pow <= 5 && lane_out_pow >= lane_in_pow && lane_out_pow <= 5);
        let lane_in = 1u64 << lane_in_pow;
        let lane_out = 1u64 << lane_out_pow;
        let given: u64 = kani::any();
        let kept: u64 = kani::any();
        kani::assume(given <= 64 && kept <= given);
        let _ = laid_reduction_work(
            "reduce_sum",
            "float32",
            Some((9, 0)),
            1,
            1,
            lane_in,
            lane_out,
            false,
            given,
            kept,
            4,
            2,
            128,
        );
    }
}
