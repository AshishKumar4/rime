//! Typed PTX statements: what every kernel body holds, their one printer and their one strict parser
//! (`#![forbid(unsafe_code)]`).
//!
//! A statement outside this vocabulary does not exist for Rime: [`parse_ptx_body`] rejects it, so an
//! audit is a total match over [`PtxInst`] and never has to skip a line it does not understand. An
//! opcode is accepted only where the typed instruction prints back to it exactly, so no modifier is
//! ever dropped in passing. To emit a new instruction, add it here with its meaning in `machine`.
//!
//! Instructions are generic over the register name `R`: emitters and printers use [`Reg`]; the
//! executor lowers the same statements to dense register indices through [`PtxInst::map_regs`],
//! which is also the one place that says which operands an instruction defines and which it reads.

use std::fmt::{self, Display};

use crate::codegen::ir::PtxType;
use crate::codegen::semantics::{self, BF16, E2M1, E4M3, E5M2, F16, F32, F64, Format, Rounding};

/// A virtual register by its full PTX name (`%r_stage`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Reg(String);

impl Reg {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Reg {
    fn from(name: &str) -> Self {
        Self(name.to_string())
    }
}

impl From<String> for Reg {
    fn from(name: String) -> Self {
        Self(name)
    }
}

impl Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// How an instruction touches a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Def,
    Use,
    /// Read and written in place (a WGMMA accumulator).
    Update,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    pub const fn index(self) -> usize {
        self as usize
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// Architectural read-only registers the emitters use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecialReg {
    Tid(Axis),
    Ntid(Axis),
    Ctaid(Axis),
    Nctaid(Axis),
    LaneId,
    ClusterCtaRank,
}

impl SpecialReg {
    fn parse(token: &str) -> Option<Self> {
        match token {
            "%laneid" => return Some(Self::LaneId),
            "%cluster_ctarank" => return Some(Self::ClusterCtaRank),
            _ => {}
        }
        let (name, axis) = token.split_once('.')?;
        let axis = Axis::ALL.into_iter().find(|a| a.suffix() == axis)?;
        match name {
            "%tid" => Some(Self::Tid(axis)),
            "%ntid" => Some(Self::Ntid(axis)),
            "%ctaid" => Some(Self::Ctaid(axis)),
            "%nctaid" => Some(Self::Nctaid(axis)),
            _ => None,
        }
    }
}

impl Display for SpecialReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tid(a) => write!(f, "%tid.{}", a.suffix()),
            Self::Ntid(a) => write!(f, "%ntid.{}", a.suffix()),
            Self::Ctaid(a) => write!(f, "%ctaid.{}", a.suffix()),
            Self::Nctaid(a) => write!(f, "%nctaid.{}", a.suffix()),
            Self::LaneId => f.write_str("%laneid"),
            Self::ClusterCtaRank => f.write_str("%cluster_ctarank"),
        }
    }
}

/// An immediate, keeping the radix that makes masks and floats readable in the printed kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Imm {
    Dec(u64),
    Neg(i64),
    Hex(u64),
    /// Single-precision bit pattern (`0f3f800000`).
    F32(u32),
    /// Double-precision bit pattern (`0d3ff0000000000000`).
    F64(u64),
}

impl Imm {
    /// The 64-bit register image of the immediate (two's complement where negative).
    pub const fn bits(self) -> u64 {
        match self {
            Self::Dec(v) | Self::Hex(v) | Self::F64(v) => v,
            Self::Neg(v) => v as u64,
            Self::F32(bits) => bits as u64,
        }
    }

    fn parse(token: &str) -> Option<Self> {
        if let Some(hex) = token.strip_prefix("0f") {
            return (hex.len() == 8)
                .then(|| u32::from_str_radix(hex, 16).ok())
                .flatten()
                .map(Self::F32);
        }
        if let Some(hex) = token.strip_prefix("0d") {
            return (hex.len() == 16)
                .then(|| u64::from_str_radix(hex, 16).ok())
                .flatten()
                .map(Self::F64);
        }
        if let Some(hex) = token.strip_prefix("0x") {
            return u64::from_str_radix(hex, 16).ok().map(Self::Hex);
        }
        if token.starts_with('-') {
            return token.parse().ok().map(Self::Neg);
        }
        token.parse().ok().map(Self::Dec)
    }
}

impl Display for Imm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dec(v) => write!(f, "{v}"),
            Self::Neg(v) => write!(f, "{v}"),
            Self::Hex(v) => write!(f, "{v:#x}"),
            Self::F32(bits) => write!(f, "0f{bits:08x}"),
            Self::F64(bits) => write!(f, "0d{bits:016x}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand<R = Reg> {
    Reg(R),
    Special(SpecialReg),
    Imm(Imm),
    /// The address of a `.param` or `.shared` symbol.
    Symbol(String),
}

impl<R> Operand<R> {
    fn map<S>(&self, f: &mut dyn FnMut(Access, &R) -> S) -> Operand<S> {
        match self {
            Self::Reg(r) => Operand::Reg(f(Access::Use, r)),
            Self::Special(s) => Operand::Special(*s),
            Self::Imm(i) => Operand::Imm(*i),
            Self::Symbol(s) => Operand::Symbol(s.clone()),
        }
    }
}

impl<R: Display> Display for Operand<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) => r.fmt(f),
            Self::Special(s) => s.fmt(f),
            Self::Imm(i) => i.fmt(f),
            Self::Symbol(s) => f.write_str(s),
        }
    }
}

/// `[base]` or `[base + offset]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Addr<R = Reg> {
    /// A register or symbol; never an immediate or special register.
    pub base: Operand<R>,
    pub offset: i64,
}

impl From<&str> for Addr {
    fn from(base: &str) -> Self { Self { base: register(base), offset: 0 } }
}

impl From<(&str, u32)> for Addr {
    fn from((base, offset): (&str, u32)) -> Self { Self { base: register(base), offset: offset.into() } }
}

impl<R> Addr<R> {
    fn map<S>(&self, f: &mut dyn FnMut(Access, &R) -> S) -> Addr<S> {
        Addr {
            base: self.base.map(f),
            offset: self.offset,
        }
    }
}

impl<R: Display> Display for Addr<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.offset == 0 {
            write!(f, "[{}]", self.base)
        } else {
            write!(f, "[{} + {}]", self.base, self.offset)
        }
    }
}

/// `{a, b, ...}`
struct Tuple<'a, T>(&'a [T]);

impl<T: Display> Display for Tuple<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (i, item) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            item.fmt(f)?;
        }
        f.write_str("}")
    }
}

/// Declares a closed set of spellings once: the variants, their exact text and the lookup back.
macro_rules! spelled {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = $text:literal),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $($(#[$vmeta])* $variant),*
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];

            pub const fn text(self) -> &'static str {
                match self {
                    $(Self::$variant => $text),*
                }
            }

            pub fn from_text(text: &str) -> Option<Self> {
                match text {
                    $($text => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    };
}

spelled! {
    /// A pure function of its operands into one register: no memory, no other lane, no state. Its operands' and
    /// result's types are nvgpu-lean's checker's ([`ScalarOp::typing`]).
    ScalarOp {
        AbsF32 = "abs.f32",
        AbsF64 = "abs.f64",
        AbsS32 = "abs.s32",
        AbsS64 = "abs.s64",
        AddF32 = "add.f32",
        AddRnF32 = "add.rn.f32",
        AddF32x2 = "add.rn.f32x2",
        AddF64 = "add.f64",
        AddU32 = "add.u32",
        AddU64 = "add.u64",
        AndB32 = "and.b32",
        AndB64 = "and.b64",
        AndPred = "and.pred",
        ClzB32 = "clz.b32",
        ClzB64 = "clz.b64",
        CvtF32Bf16 = "cvt.f32.bf16",
        CvtF32F16 = "cvt.f32.f16",
        CvtF64F32 = "cvt.f64.f32",
        FloorF32 = "cvt.rmi.f32.f32",
        FloorF64 = "cvt.rmi.f64.f64",
        CvtBf16F32 = "cvt.rn.bf16.f32",
        CvtBf16x2F32 = "cvt.rn.bf16x2.f32",
        CvtF16F32 = "cvt.rn.f16.f32",
        CvtF16x2E2m1x2 = "cvt.rn.f16x2.e2m1x2",
        CvtF16x2E4m3x2 = "cvt.rn.f16x2.e4m3x2",
        CvtF16x2E5m2x2 = "cvt.rn.f16x2.e5m2x2",
        CvtF16x2F32 = "cvt.rn.f16x2.f32",
        CvtF32F64 = "cvt.rn.f32.f64",
        CvtF32S32 = "cvt.rn.f32.s32",
        CvtF32S64 = "cvt.rn.f32.s64",
        CvtF32U32 = "cvt.rn.f32.u32",
        CvtF32U64 = "cvt.rn.f32.u64",
        CvtF64S32 = "cvt.rn.f64.s32",
        CvtF64S64 = "cvt.rn.f64.s64",
        CvtF64U32 = "cvt.rn.f64.u32",
        CvtF64U64 = "cvt.rn.f64.u64",
        CvtE2m1x2F32 = "cvt.rn.satfinite.e2m1x2.f32",
        CvtE4m3x2F32 = "cvt.rn.satfinite.e4m3x2.f32",
        CvtE5m2x2F32 = "cvt.rn.satfinite.e5m2x2.f32",
        RoundF32 = "cvt.rni.f32.f32",
        RoundF64 = "cvt.rni.f64.f64",
        CeilF32 = "cvt.rpi.f32.f32",
        CeilF64 = "cvt.rpi.f64.f64",
        CutF32F64 = "cvt.rz.f32.f64",
        CutF32S32 = "cvt.rz.f32.s32",
        CutF32S64 = "cvt.rz.f32.s64",
        CutF32U32 = "cvt.rz.f32.u32",
        CutF32U64 = "cvt.rz.f32.u64",
        TruncF32 = "cvt.rzi.f32.f32",
        TruncF64 = "cvt.rzi.f64.f64",
        CvtS32F32 = "cvt.rzi.s32.f32",
        CvtS32F64 = "cvt.rzi.s32.f64",
        CvtS64F32 = "cvt.rzi.s64.f32",
        CvtS64F64 = "cvt.rzi.s64.f64",
        CvtU32F32 = "cvt.rzi.u32.f32",
        CvtU32F64 = "cvt.rzi.u32.f64",
        CvtU64F32 = "cvt.rzi.u64.f32",
        CvtU64F64 = "cvt.rzi.u64.f64",
        CvtS32U32 = "cvt.s32.u32",
        CvtS64S32 = "cvt.s64.s32",
        CvtU16U32 = "cvt.u16.u32",
        CvtU32S32 = "cvt.u32.s32",
        CvtU32U16 = "cvt.u32.u16",
        CvtU32U64 = "cvt.u32.u64",
        CvtU64U32 = "cvt.u64.u32",
        CvtaParamU64 = "cvta.param.u64",
        CvtaGlobalU64 = "cvta.to.global.u64",
        DivApproxF32 = "div.approx.f32",
        DivFullF32 = "div.full.f32",
        DivF32 = "div.rn.f32",
        DivF64 = "div.rn.f64",
        DivS32 = "div.s32",
        DivS64 = "div.s64",
        DivU32 = "div.u32",
        DivU64 = "div.u64",
        Ex2F32 = "ex2.approx.f32",
        Ex2FtzF32 = "ex2.approx.ftz.f32",
        FmaBf16x2 = "fma.rn.bf16x2",
        FmaF32 = "fma.rn.f32",
        FmaF32x2 = "fma.rn.f32x2",
        FmaF64 = "fma.rn.f64",
        Lg2F32 = "lg2.approx.f32",
        Lg2FtzF32 = "lg2.approx.ftz.f32",
        MadLoU32 = "mad.lo.u32",
        MadLoU64 = "mad.lo.u64",
        MadWideU32 = "mad.wide.u32",
        MaxF32 = "max.f32",
        MaxNanF32 = "max.NaN.f32",
        MaxS32 = "max.s32",
        MaxS64 = "max.s64",
        MaxU32 = "max.u32",
        MaxU64 = "max.u64",
        MinF32 = "min.f32",
        MinNanF32 = "min.NaN.f32",
        MinS32 = "min.s32",
        MinS64 = "min.s64",
        MinU32 = "min.u32",
        MinU64 = "min.u64",
        MovB16 = "mov.b16",
        MovB32 = "mov.b32",
        MovB64 = "mov.b64",
        MovF32 = "mov.f32",
        MovPred = "mov.pred",
        MovS32 = "mov.s32",
        MovU16 = "mov.u16",
        MovU32 = "mov.u32",
        MovU64 = "mov.u64",
        MulF32 = "mul.f32",
        MulF64 = "mul.f64",
        MulHiU64 = "mul.hi.u64",
        MulLoU32 = "mul.lo.u32",
        MulLoU64 = "mul.lo.u64",
        MulRnF32 = "mul.rn.f32",
        MulRnF32x2 = "mul.rn.f32x2",
        MulWideU32 = "mul.wide.u32",
        NegF32 = "neg.f32",
        NegF64 = "neg.f64",
        NegS32 = "neg.s32",
        NegS64 = "neg.s64",
        NotB32 = "not.b32",
        NotB64 = "not.b64",
        NotPred = "not.pred",
        OrB32 = "or.b32",
        OrB64 = "or.b64",
        OrPred = "or.pred",
        PopcB32 = "popc.b32",
        PopcB64 = "popc.b64",
        PrmtB32 = "prmt.b32",
        RcpF32 = "rcp.approx.f32",
        RcpFtzF32 = "rcp.approx.ftz.f32",
        RemS32 = "rem.s32",
        RemS64 = "rem.s64",
        RemU32 = "rem.u32",
        RemU64 = "rem.u64",
        RsqrtF32 = "rsqrt.approx.f32",
        RsqrtFtzF32 = "rsqrt.approx.ftz.f32",
        SelpB32 = "selp.b32",
        SelpB64 = "selp.b64",
        SelpF32 = "selp.f32",
        SelpU16 = "selp.u16",
        SelpU32 = "selp.u32",
        SetpEqF32 = "setp.eq.f32",
        SetpEqF64 = "setp.eq.f64",
        SetpEqS32 = "setp.eq.s32",
        SetpEqU32 = "setp.eq.u32",
        SetpEqU64 = "setp.eq.u64",
        SetpGeF32 = "setp.ge.f32",
        SetpGeF64 = "setp.ge.f64",
        SetpGeS32 = "setp.ge.s32",
        SetpGeS64 = "setp.ge.s64",
        SetpGeU32 = "setp.ge.u32",
        SetpGeU64 = "setp.ge.u64",
        SetpGtF32 = "setp.gt.f32",
        SetpGtF64 = "setp.gt.f64",
        SetpGtS32 = "setp.gt.s32",
        SetpGtS64 = "setp.gt.s64",
        SetpGtU32 = "setp.gt.u32",
        SetpGtU64 = "setp.gt.u64",
        SetpLeF32 = "setp.le.f32",
        SetpLeF64 = "setp.le.f64",
        SetpLeS32 = "setp.le.s32",
        SetpLeS64 = "setp.le.s64",
        SetpLeU32 = "setp.le.u32",
        SetpLeU64 = "setp.le.u64",
        SetpLtF32 = "setp.lt.f32",
        SetpLtF64 = "setp.lt.f64",
        SetpLtS32 = "setp.lt.s32",
        SetpLtS64 = "setp.lt.s64",
        SetpLtU32 = "setp.lt.u32",
        SetpLtU64 = "setp.lt.u64",
        SetpNanF32 = "setp.nan.f32",
        SetpNeF32 = "setp.ne.f32",
        SetpNeU32 = "setp.ne.u32",
        SetpNeU64 = "setp.ne.u64",
        SetpNeuF32 = "setp.neu.f32",
        SetpNeuF64 = "setp.neu.f64",
        ShfRB32 = "shf.r.clamp.b32",
        ShlB32 = "shl.b32",
        ShlB64 = "shl.b64",
        ShrS32 = "shr.s32",
        ShrS64 = "shr.s64",
        ShrU32 = "shr.u32",
        ShrU64 = "shr.u64",
        SqrtApproxF32 = "sqrt.approx.f32",
        SqrtF32 = "sqrt.rn.f32",
        SqrtF64 = "sqrt.rn.f64",
        SubF32 = "sub.f32",
        SubRnF32 = "sub.rn.f32",
        SubF64 = "sub.f64",
        SubU32 = "sub.u32",
        SubU64 = "sub.u64",
        TanhF32 = "tanh.approx.f32",
        XorB32 = "xor.b32",
        XorB64 = "xor.b64",
        XorPred = "xor.pred",
    }
}

spelled! {
    /// PTX ISA 9.0 §9.7.9.1 cache operators and the non-coherent
    /// load path. These qualifiers belong only to global accesses.
    GlobalCache {
        All = "ca",
        Levels = "cg",
        Streaming = "cs",
        LastUse = "lu",
        Refetch = "cv",
        NonCoherent = "nc",
        WriteBack = "wb",
        WriteThrough = "wt",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Space {
    Global,
    Cached(GlobalCache),
    Shared,
    SharedCluster,
    Param,
}

impl Space {
    pub const fn is_global(self) -> bool {
        matches!(self, Self::Global | Self::Cached(_))
    }

    /// Allocation/eviction hints leave address identity unchanged.
    /// A refetch invalidates L2 and a non-coherent read samples a
    /// separate cache. Neither can consume or publish a forwarded value.
    pub const fn forwarding_space(self) -> Option<Self> {
        match self {
            Self::Cached(GlobalCache::Refetch | GlobalCache::NonCoherent) => None,
            Self::Cached(_) => Some(Self::Global),
            other => Some(other),
        }
    }

    fn parse(s: &str, load: bool) -> Option<(Self, &str)> {
        let (space, rest) = s.split_once('.')?;
        let space = match space {
            "global" => Self::Global,
            "shared" => Self::Shared,
            "shared::cluster" => Self::SharedCluster,
            "param" if load => Self::Param,
            _ => return None,
        };
        if let Some((hint, tail)) = rest.split_once('.')
            && let Some(cache) = GlobalCache::from_text(hint)
        {
            let valid = match cache {
                GlobalCache::Streaming | GlobalCache::Levels => true,
                GlobalCache::WriteBack | GlobalCache::WriteThrough => !load,
                _ => load,
            };
            return (space == Self::Global && valid).then_some((Self::Cached(cache), tail));
        }
        Some((space, rest))
    }
}

impl fmt::Display for Space {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Global => f.write_str("global"),
            Self::Cached(op) => write!(f, "global.{}", op.text()),
            Self::Shared => f.write_str("shared"),
            Self::SharedCluster => f.write_str("shared::cluster"),
            Self::Param => f.write_str("param"),
        }
    }
}

spelled! {
    ShflMode {
        Bfly = "bfly",
        Up = "up",
        Down = "down",
        Idx = "idx",
    }
}

spelled! {
    /// Matrix operand element as PTX spells it.
    Elem {
        Bf16 = "bf16",
        F16 = "f16",
        Tf32 = "tf32",
        E4m3 = "e4m3",
        E5m2 = "e5m2",
        E2m1 = "e2m1",
    }
}

spelled! {
    /// Block-scaled `mma.sync` forms; each fixes its scale vector and scale dtype.
    MmaSyncKind {
        Mxf4Nvf4 = "kind::mxf4nvf4.block_scale.scale_vec::4X",
        Mxf4 = "kind::mxf4.block_scale.scale_vec::2X",
        Mxf8f6f4 = "kind::mxf8f6f4.block_scale.scale_vec::1X",
    }
}

impl MmaSyncKind {
    const fn scale_elem(self) -> &'static str {
        match self {
            Self::Mxf4Nvf4 => "ue4m3",
            Self::Mxf4 | Self::Mxf8f6f4 => "ue8m0",
        }
    }
}

spelled! {
    /// `tcgen05.mma` product kinds.
    Tcgen05Kind {
        F16 = "kind::f16",
        Tf32 = "kind::tf32",
        F8f6f4 = "kind::f8f6f4",
        Mxf8f6f4 = "kind::mxf8f6f4.block_scale.scale_vec::1X",
        Mxf4 = "kind::mxf4.block_scale.scale_vec::2X",
        Mxf4Nvf4 = "kind::mxf4nvf4.block_scale.scale_vec::4X",
        Mxf4Nvf4Block16 = "kind::mxf4nvf4.block_scale.block16",
    }
}

impl Tcgen05Kind {
    pub const fn is_block_scaled(self) -> bool {
        matches!(self, Self::Mxf8f6f4 | Self::Mxf4 | Self::Mxf4Nvf4 | Self::Mxf4Nvf4Block16)
    }
}

spelled! {
    /// Blackwell `tcgen05.mma` A-collector lifecycle hint (PTX ISA §9.7.18; `.collector::b0..b3`
    /// is restricted to `.mma.ws.cta_group::1` and rejected on ordinary `tcgen05.mma`).
    Tcgen05Collector {
        AFill = "collector::a::fill",
        AUse = "collector::a::use",
        ALastUse = "collector::a::lastuse",
        ADiscard = "collector::a::discard",
    }
}

spelled! {
    /// Blackwell `tcgen05.{ld,st}` register-to-TMEM transfer shape (PTX ISA §9.7.18).
    Tcgen05LdShape {
        S32x32b = "32x32b",
        S16x256b = "16x256b",
    }
}

impl Tcgen05LdShape {
    /// Number of `.b32` registers per thread for one `.x1` repetition (`NV/Async/Tcgen05.lean`).
    pub const fn regs_per_rep(self) -> usize {
        match self {
            Self::S32x32b => 1,
            Self::S16x256b => 4,
        }
    }

    /// Number of TMEM columns accessed across one `.x1` repetition.
    pub const fn cols_per_rep(self) -> u32 {
        match self {
            Self::S32x32b => 1,
            Self::S16x256b => 8,
        }
    }

    /// Maximum legal `.x{rep}` repetition factor per PTX ISA §9.7.18 (`128` for `32x32b`, `32` for `16x256b`).
    pub const fn max_rep(self) -> usize {
        match self {
            Self::S32x32b => 128,
            Self::S16x256b => 32,
        }
    }
}

spelled! {
    /// Who a memory barrier operation synchronizes: this CTA, or every CTA of the cluster; `Plain`, this CTA in
    /// Ampere's forms, which state no scope (`mbarrier.arrive.shared.b64`, `mbarrier.test_wait.parity.shared.b64`).
    Scope {
        Cta = "cta",
        Cluster = "cluster",
        Plain = "plain",
    }
}

spelled! {
    /// What memory that others change at the same time is combined with.
    RedOp {
        AddBf16 = "add.noftz.bf16",
        AddBf16x2 = "add.noftz.bf16x2",
        AddF16 = "add.noftz.f16",
        AddF16x2 = "add.noftz.f16x2",
        AddF32 = "add.f32",
        AddF64 = "add.f64",
        AddU32 = "add.u32",
        AddU64 = "add.u64",
        AndB32 = "and.b32",
        AndB64 = "and.b64",
        MaxS32 = "max.s32",
        MaxS64 = "max.s64",
        MaxU32 = "max.u32",
        MaxU64 = "max.u64",
        MinS32 = "min.s32",
        MinS64 = "min.s64",
        MinU32 = "min.u32",
        MinU64 = "min.u64",
        OrB32 = "or.b32",
        OrB64 = "or.b64",
        XorB32 = "xor.b32",
        XorB64 = "xor.b64",
    }
}

impl RedOp {
    pub const fn bytes(self) -> u32 {
        match self {
            Self::AddBf16 | Self::AddF16 => 2,
            Self::AddBf16x2 | Self::AddF16x2 | Self::AddF32 | Self::AddU32 | Self::AndB32 | Self::MaxS32
            | Self::MaxU32 | Self::MinS32 | Self::MinU32 | Self::OrB32 | Self::XorB32 => 4,
            Self::AddF64 | Self::AddU64 | Self::AndB64 | Self::MaxS64 | Self::MaxU64 | Self::MinS64 | Self::MinU64
            | Self::OrB64 | Self::XorB64 => 8,
        }
    }
}

/// Block scales of one `mma.sync`: the packed scale register and its `{index, half}` selector, for
/// A then B.
pub type MmaScales<R> = [(Operand<R>, Vec<Operand<R>>); 2];

/// Left factor of a WGMMA: a shared-memory descriptor, or 4 registers per lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgmmaA<R = Reg> {
    Desc(R),
    Regs(Vec<R>),
}

/// Left factor of a `tcgen05.mma`: a shared-memory descriptor, or its rows in tensor memory at an address
/// (PTX ISA 9.7.18.10: `[a-tmem]`, in the lanes of D, `32 / bits` elements a column).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tcgen05A<R = Reg> {
    Desc(R),
    Tmem(Addr<R>),
}

/// The order of an atomic read-modify-write of global memory at GPU scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemOrder {
    Relaxed,
    AcqRel,
}

impl MemOrder {
    pub const fn text(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::AcqRel => "acq_rel",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxInst<R = Reg> {
    // --- values -------------------------------------------------------------------------------
    Scalar { op: ScalarOp, dst: R, srcs: Vec<Operand<R>> },
    /// `mov.b32` / `mov.b64` `{lo, .., hi}, src`
    Unpack { wide: bool, dst: Vec<R>, src: R },
    /// `mov.b32` / `mov.b64` `dst, {lo, .., hi}`
    Pack { wide: bool, dst: R, srcs: Vec<R> },
    // --- memory -------------------------------------------------------------------------------
    Load { space: Space, ty: PtxType, dst: Vec<R>, addr: Addr<R> },
    Store { space: Space, ty: PtxType, addr: Addr<R>, src: Vec<Operand<R>> },
    AtomSharedAddU32 { dst: R, addr: Addr<R>, src: Operand<R> },
    /// `atom.global.cas`: where memory is `old` it becomes `new`, and what was there is in `dst`.
    AtomGlobalCas { ty: PtxType, dst: R, addr: Addr<R>, old: Operand<R>, new: Operand<R> },
    /// Vectors are supported for `AddF32` (`v2`/`v4`) and `sm_90+` `AddBf16x2` / `AddF16x2` (`v2`/`v4`).
    RedGlobal { op: RedOp, addr: Addr<R>, src: Vec<Operand<R>> },
    /// `atom.{relaxed,acq_rel}.gpu.global.add.u32`: adds `src` to the word, and what was there is in `dst`.
    AtomGlobalAddU32 { order: MemOrder, dst: R, addr: Addr<R>, src: Operand<R> },
    /// `ld.acquire.gpu.global.u32`: a load that what is written before a release of the word happens before.
    LoadAcquireU32 { dst: R, addr: Addr<R> },
    /// `st.release.gpu.global.u32`: a store after all that is written before it.
    StoreReleaseU32 { addr: Addr<R>, src: Operand<R> },
    // --- collectives --------------------------------------------------------------------------
    Shfl { mode: ShflMode, dst: R, src: R, lane: Operand<R>, limit: Operand<R>, mask: Operand<R> },
    VoteBallot { dst: R, pred: R, mask: Operand<R> },
    ElectSync { dst: Option<R>, pred: R, mask: Operand<R> },
    BarWarpSync { mask: Operand<R> },
    /// `bar.sync id` over the whole CTA, or over the first `threads` arrivals.
    BarSync { id: u32, threads: Option<u32>, aligned: bool },
    LdMatrix { trans: bool, dst: Vec<R>, addr: Addr<R> },
    StMatrix { trans: bool, addr: Addr<R>, src: Vec<R> },
    MmaSync {
        k: u32,
        kind: Option<MmaSyncKind>,
        a_elem: Elem,
        b_elem: Elem,
        d: Vec<R>,
        a: Vec<R>,
        b: Vec<R>,
        c: Vec<R>,
        scales: Option<Box<MmaScales<R>>>,
    },
    // --- memory barriers ----------------------------------------------------------------------
    MbarInit { addr: Addr<R>, arrivals: Operand<R> },
    MbarInval { addr: Addr<R> },
    /// `mbarrier.arrive`, crediting `expect_tx` more transaction bytes where given.
    MbarArrive { scope: Scope, relaxed: bool, addr: Addr<R>, expect_tx: Option<Operand<R>> },
    MbarTryWait { scope: Scope, pred: R, addr: Addr<R>, parity: Operand<R> },
    /// `fence.proxy.async.shared::{cta,cluster}`: generic shared writes become visible to the async proxy.
    ProxyFence { cluster: bool },
    GlobalProxyFence,
    /// `fence.proxy.async::generic.{release.sync_restrict::shared::cta,acquire.sync_restrict::shared::cluster}.cluster`:
    /// directional generic-to-async proxy fence pair across cluster mbarrier synchronization.
    AsyncGenericFence { acquire: bool },
    /// `fence.mbarrier_init.release.cluster`: initialized barriers become visible to peer CTAs.
    MbarInitFence,
    /// `mapa.shared::cluster.{u64,u32}`: this CTA's shared address as seen in cluster peer `cta`.
    MapaCluster { dst: R, addr: Operand<R>, cta: Operand<R>, bits64: bool },
    ClusterArrive,
    ClusterWait,
    // --- asynchronous copies ------------------------------------------------------------------
    /// Tiled TMA load of the copy box at `coords` (innermost first) into the shared memory at `dst` and onto the
    /// barrier at `bar` of its own CTA, or of every CTA of its cluster that `peers` names (`.multicast::cluster`, a mask
    /// of ranks), or onto partner-leader `bar` when `cta_group_2` holds (`.cta_group::2.shared::cluster`).
    TmaLoad {
        dst: Addr<R>,
        map: R,
        coords: Vec<Operand<R>>,
        bar: Addr<R>,
        peers: Option<Operand<R>>,
        cta_group_2: bool,
        gather4: bool,
    },
    /// 1D TMA bulk copy from global memory into CTA/cluster shared memory with mbarrier byte completion
    /// (`cp.async.bulk.shared::{cta,cluster}.global.mbarrier::complete_tx::bytes [dst], [src], bytes, [bar]`).
    BulkLoad { dst: Addr<R>, src: Addr<R>, bytes: Operand<R>, bar: Addr<R>, cluster: bool },
    /// Tiled TMA store of the copy box at `coords` (innermost first) from shared memory at `src`
    /// into the global tensor of `map`, tracked by the bulk async-group (`.bulk_group`).
    TmaStore { map: R, coords: Vec<Operand<R>>, src: Addr<R> },
    /// Tiled TMA reduction: the copy box at the shared memory at `src`, laid out as a load of it lands, added into the
    /// tensor of `map` at `coords` (innermost first), into the issuing thread's open bulk group. What lies outside the
    /// tensor goes nowhere.
    TmaReduceAdd { map: R, coords: Vec<Operand<R>>, src: Addr<R> },
    /// `cp.async.bulk.commit_group`: the thread's bulk copies since its last commit form a group.
    BulkCommit,
    /// `cp.async.bulk.wait_group[.read] pending`: all but the `pending` most recent of the thread's bulk groups are
    /// done, or with `read`, done reading their sources.
    BulkWait { pending: u32, read: bool },
    /// 4-, 8-, or 16-byte `cp.async`, zero-filled past `src_bytes`.
    CpAsync { dst: Addr<R>, src: Addr<R>, bytes: u32, cache_global: bool, src_bytes: Option<Operand<R>> },
    CpAsyncCommit,
    CpAsyncWait { pending: u32 },
    /// `cp.async.mbarrier.arrive`: an arrival at `addr` once the `cp.async` copies the lane issued so far are done. The
    /// arrivals the barrier waits for go up by one for it, unless it is `noinc`: only then does it bring the phase
    /// closer to its end, and the barrier's count has to include it.
    CpAsyncMbarArrive { addr: Addr<R>, noinc: bool },
    // --- Hopper -------------------------------------------------------------------------------
    WgmmaFence,
    WgmmaMma {
        n: u32,
        k: u32,
        a_elem: Elem,
        b_elem: Elem,
        acc: Vec<R>,
        a: WgmmaA<R>,
        b: R,
        /// Scale and transpose immediates, as PTX orders them.
        flags: Vec<Operand<R>>,
    },
    WgmmaCommit,
    WgmmaWait { pending: u32 },
    SetMaxNReg { raise: bool, count: u32 },
    // --- Blackwell tensor memory --------------------------------------------------------------
    Tcgen05Alloc { group: u32, dst: Addr<R>, columns: u32 },
    Tcgen05Relinquish { group: u32 },
    Tcgen05Dealloc { group: u32, base: Operand<R>, columns: u32 },
    /// `tcgen05.fence::{before,after}_thread_sync`
    Tcgen05Fence { after_sync: bool },
    Tcgen05Mma {
        group: u32,
        kind: Tcgen05Kind,
        collector: Option<Tcgen05Collector>,
        dst: Addr<R>,
        a: Tcgen05A<R>,
        b: R,
        idesc: R,
        scales: Option<Box<[Addr<R>; 2]>>,
        accumulate: Operand<R>,
    },
    /// Arrives on `bar` once this thread's earlier `tcgen05` products finish; with `peers`, on that
    /// barrier in every CTA of the mask.
    Tcgen05Commit { group: u32, bar: Addr<R>, peers: Option<Operand<R>> },
    /// `tcgen05.cp ... .32x128b.warpx4`: block scales from shared to tensor memory.
    Tcgen05Cp { group: u32, dst: Addr<R>, src: R },
    Tcgen05Ld { shape: Tcgen05LdShape, dst: Vec<R>, addr: Addr<R> },
    Tcgen05St { shape: Tcgen05LdShape, addr: Addr<R>, src: Vec<R> },
    /// `tcgen05.wait::{ld,st}`: this warp's earlier tensor-memory loads (stores) finished.
    Tcgen05Wait { store: bool },
    // --- launch control -----------------------------------------------------------------------
    DependencyWait,
    LaunchDependents,
    /// `.pragma "nounroll"` for the loop that follows.
    NoUnroll,
    ClcTryCancel { cluster: bool, dst: Addr<R>, bar: Addr<R> },
    ClcIsCanceled { pred: R, query: R },
    ClcFirstCtaid { axis: Axis, dst: R, query: R },
    // --- control flow -------------------------------------------------------------------------
    Bra { target: String },
    Ret,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Guard<R = Reg> {
    pub pred: R,
    pub negated: bool,
}

impl<R: Display> Display for Guard<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "@{}{}", if self.negated { "!" } else { "" }, self.pred)
    }
}

/// Two numbers of a narrower type side by side, the first of them in the higher bits.
const fn pair(to: Format, saturates: bool, high: u64, low: u64) -> u64 {
    let high = semantics::convert(F32, to, Rounding::Nearest, saturates, high);
    let low = semantics::convert(F32, to, Rounding::Nearest, saturates, low);
    semantics::joined(to.width(), high, low)
}

/// `op` on known operands, by [`semantics`]. `None` where a target only comes near to the result.
#[inline(always)]
pub(crate) fn eval_scalar(op: ScalarOp, s: [u64; 3]) -> Option<u64> {
    use crate::codegen::typing::Compare;
    use Rounding::{Down, Nearest, Up, Zero};
    use semantics as sem;
    let [a, b, c] = s;
    // Of a register of 64 bits, those that one of 32 has.
    let (x, y, z) = (sem::low(32, a), sem::low(32, b), sem::low(32, c));
    Some(match op {
        ScalarOp::MovU64 | ScalarOp::MovB64 | ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 => a,
        ScalarOp::MovB32 | ScalarOp::MovF32 | ScalarOp::MovS32 | ScalarOp::MovU32 => x,
        ScalarOp::CvtS32U32 | ScalarOp::CvtU32S32 | ScalarOp::CvtU32U64 | ScalarOp::CvtU64U32 => x,
        ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => sem::low(16, a),
        ScalarOp::CvtS64S32 => sem::extended(32, a),
        ScalarOp::MovPred => sem::low(1, a),
        ScalarOp::SelpF32 | ScalarOp::SelpU32 | ScalarOp::SelpB32 => sem::select(c != 0, x, y),
        ScalarOp::SelpU16 => sem::low(16, sem::select(c != 0, a, b)),
        ScalarOp::SelpB64 => sem::select(c != 0, a, b),

        ScalarOp::AndPred | ScalarOp::AndB64 => a & b,
        ScalarOp::OrPred | ScalarOp::OrB64 => a | b,
        ScalarOp::XorPred | ScalarOp::XorB64 => a ^ b,
        ScalarOp::NotPred => sem::not(1, a),
        ScalarOp::AndB32 => x & y,
        ScalarOp::OrB32 => x | y,
        ScalarOp::XorB32 => x ^ y,
        ScalarOp::NotB32 => sem::not(32, a),
        ScalarOp::NotB64 => sem::not(64, a),
        ScalarOp::ShlB32 => sem::shl(32, a, b),
        ScalarOp::ShlB64 => sem::shl(64, a, b),
        ScalarOp::ShrU32 => sem::shr(false, 32, a, b),
        ScalarOp::ShrU64 => sem::shr(false, 64, a, b),
        ScalarOp::ShrS32 => sem::shr(true, 32, a, b),
        ScalarOp::ShrS64 => sem::shr(true, 64, a, b),
        ScalarOp::ShfRB32 => sem::funnel(a, b, c),
        ScalarOp::PrmtB32 => sem::prmt(a, b, c),
        ScalarOp::ClzB32 => sem::clz(32, a),
        ScalarOp::ClzB64 => sem::clz(64, a),
        ScalarOp::PopcB32 => sem::popc(32, a),
        ScalarOp::PopcB64 => sem::popc(64, a),

        ScalarOp::AddU32 => sem::int_add(32, a, b),
        ScalarOp::AddU64 => sem::int_add(64, a, b),
        ScalarOp::SubU32 => sem::int_sub(32, a, b),
        ScalarOp::SubU64 => sem::int_sub(64, a, b),
        ScalarOp::NegS32 => sem::int_neg(32, a),
        ScalarOp::NegS64 => sem::int_neg(64, a),
        ScalarOp::AbsS32 => sem::int_abs(32, a),
        ScalarOp::AbsS64 => sem::int_abs(64, a),
        ScalarOp::MulLoU32 => sem::mul_lo(32, a, b),
        ScalarOp::MulLoU64 => sem::mul_lo(64, a, b),
        ScalarOp::MulHiU64 => sem::mul_hi(64, a, b),
        ScalarOp::MulWideU32 => sem::mul_wide(a, b),
        ScalarOp::MadWideU32 => sem::mul_wide(a, b).wrapping_add(c),
        ScalarOp::MadLoU32 => sem::mad_lo(32, a, b, c),
        ScalarOp::MadLoU64 => sem::mad_lo(64, a, b, c),
        ScalarOp::DivU32 => sem::int_div(false, 32, a, b),
        ScalarOp::DivU64 => sem::int_div(false, 64, a, b),
        ScalarOp::DivS32 => sem::int_div(true, 32, a, b),
        ScalarOp::DivS64 => sem::int_div(true, 64, a, b),
        ScalarOp::RemU32 => sem::int_rem(false, 32, a, b),
        ScalarOp::RemU64 => sem::int_rem(false, 64, a, b),
        ScalarOp::RemS32 => sem::int_rem(true, 32, a, b),
        ScalarOp::RemS64 => sem::int_rem(true, 64, a, b),
        ScalarOp::MaxU32 => sem::int_min_max(false, true, 32, a, b),
        ScalarOp::MaxU64 => sem::int_min_max(false, true, 64, a, b),
        ScalarOp::MaxS32 => sem::int_min_max(true, true, 32, a, b),
        ScalarOp::MaxS64 => sem::int_min_max(true, true, 64, a, b),
        ScalarOp::MinU32 => sem::int_min_max(false, false, 32, a, b),
        ScalarOp::MinU64 => sem::int_min_max(false, false, 64, a, b),
        ScalarOp::MinS32 => sem::int_min_max(true, false, 32, a, b),
        ScalarOp::MinS64 => sem::int_min_max(true, false, 64, a, b),
        ScalarOp::SetpEqS32 | ScalarOp::SetpEqU32 | ScalarOp::SetpEqU64
        | ScalarOp::SetpNeU32 | ScalarOp::SetpNeU64 | ScalarOp::SetpLtU32
        | ScalarOp::SetpLtU64 | ScalarOp::SetpLtS32 | ScalarOp::SetpLtS64
        | ScalarOp::SetpLeU32 | ScalarOp::SetpLeU64 | ScalarOp::SetpLeS32
        | ScalarOp::SetpLeS64 | ScalarOp::SetpGtU32 | ScalarOp::SetpGtU64
        | ScalarOp::SetpGtS32 | ScalarOp::SetpGtS64 | ScalarOp::SetpGeU32
        | ScalarOp::SetpGeU64 | ScalarOp::SetpGeS32 | ScalarOp::SetpGeS64
        | ScalarOp::SetpEqF32 | ScalarOp::SetpEqF64 | ScalarOp::SetpNeF32
        | ScalarOp::SetpNeuF32 | ScalarOp::SetpNeuF64 | ScalarOp::SetpLtF32
        | ScalarOp::SetpLtF64 | ScalarOp::SetpLeF32 | ScalarOp::SetpLeF64
        | ScalarOp::SetpGtF32 | ScalarOp::SetpGtF64 | ScalarOp::SetpGeF32
        | ScalarOp::SetpGeF64 | ScalarOp::SetpNanF32 => {
            let ty = op.typing();
            if let Some((by, input)) = ty.int_order() {
                sem::holds(by, input.integer(a), input.integer(b)) as u64
            } else {
                let (format, a, b) = if ty.inputs.first()?.bits == 32 { (F32, x, y) } else { (F64, a, b) };
                (match ty.compare? {
                    Compare::Ordered(by) => sem::compare(format, by, false, a, b),
                    Compare::Unordered(by) => sem::compare(format, by, true, a, b),
                    Compare::Numbers => !format.is_nan(a) && !format.is_nan(b),
                    Compare::NotNumbers => format.is_nan(a) || format.is_nan(b),
                }) as u64
            }
        }

        ScalarOp::AbsF32 => sem::abs(F32, x),
        ScalarOp::AbsF64 => sem::abs(F64, a),
        ScalarOp::NegF32 => sem::neg(F32, x),
        ScalarOp::NegF64 => sem::neg(F64, a),
        ScalarOp::AddF32 | ScalarOp::AddRnF32 => sem::add(F32, Nearest, x, y),
        ScalarOp::AddF32x2 => {
            let high = sem::add(F32, Nearest, sem::low(32, a >> 32), sem::low(32, b >> 32));
            let low = sem::add(F32, Nearest, x, y);
            sem::joined(32, high, low)
        }
        ScalarOp::AddF64 => sem::add(F64, Nearest, a, b),
        ScalarOp::SubF32 | ScalarOp::SubRnF32 => sem::sub(F32, Nearest, x, y),
        ScalarOp::SubF64 => sem::sub(F64, Nearest, a, b),
        ScalarOp::MulF32 | ScalarOp::MulRnF32 => sem::mul(F32, Nearest, x, y),
        ScalarOp::MulRnF32x2 => {
            let high = sem::mul(F32, Nearest, sem::low(32, a >> 32), sem::low(32, b >> 32));
            let low = sem::mul(F32, Nearest, x, y);
            sem::joined(32, high, low)
        }
        ScalarOp::MulF64 => sem::mul(F64, Nearest, a, b),
        ScalarOp::FmaF32 => sem::fma(F32, Nearest, x, y, z),
        ScalarOp::FmaF32x2 => {
            let high = sem::fma(F32, Nearest, sem::low(32, a >> 32), sem::low(32, b >> 32), sem::low(32, c >> 32));
            let low = sem::fma(F32, Nearest, x, y, z);
            sem::joined(32, high, low)
        }
        // Each half its own BF16 `a * b + c`, rounded once; PTX keeps a subnormal operand as it is.
        ScalarOp::FmaBf16x2 => {
            let high = sem::fma(BF16, Nearest, sem::low(16, x >> 16), sem::low(16, y >> 16), sem::low(16, z >> 16));
            let low = sem::fma(BF16, Nearest, sem::low(16, x), sem::low(16, y), sem::low(16, z));
            sem::joined(16, high, low)
        }
        ScalarOp::FmaF64 => sem::fma(F64, Nearest, a, b, c),
        ScalarOp::DivF32 => sem::div(F32, Nearest, x, y),
        ScalarOp::DivF64 => sem::div(F64, Nearest, a, b),
        ScalarOp::SqrtApproxF32 | ScalarOp::SqrtF32 => sem::sqrt(F32, Nearest, x),
        ScalarOp::SqrtF64 => sem::sqrt(F64, Nearest, a),
        ScalarOp::MaxF32 => sem::min_max(F32, true, false, x, y),
        ScalarOp::MinF32 => sem::min_max(F32, false, false, x, y),
        ScalarOp::MaxNanF32 => sem::min_max(F32, true, true, x, y),
        ScalarOp::MinNanF32 => sem::min_max(F32, false, true, x, y),
        ScalarOp::RoundF32 => sem::whole(F32, Nearest, x),
        ScalarOp::RoundF64 => sem::whole(F64, Nearest, a),
        ScalarOp::FloorF32 => sem::whole(F32, Down, x),
        ScalarOp::FloorF64 => sem::whole(F64, Down, a),
        ScalarOp::CeilF32 => sem::whole(F32, Up, x),
        ScalarOp::CeilF64 => sem::whole(F64, Up, a),
        ScalarOp::TruncF32 => sem::whole(F32, Zero, x),
        ScalarOp::TruncF64 => sem::whole(F64, Zero, a),

        ScalarOp::CvtF64F32 => sem::convert(F32, F64, Nearest, false, x),
        ScalarOp::CvtF32F64 => sem::convert(F64, F32, Nearest, false, a),
        ScalarOp::CutF32F64 => sem::convert(F64, F32, Zero, false, a),
        ScalarOp::CvtF32U32 => sem::int_to_float(F32, Nearest, false, 32, a),
        ScalarOp::CvtF32S32 => sem::int_to_float(F32, Nearest, true, 32, a),
        ScalarOp::CvtF32U64 => sem::int_to_float(F32, Nearest, false, 64, a),
        ScalarOp::CvtF32S64 => sem::int_to_float(F32, Nearest, true, 64, a),
        ScalarOp::CutF32U32 => sem::int_to_float(F32, Zero, false, 32, a),
        ScalarOp::CutF32S32 => sem::int_to_float(F32, Zero, true, 32, a),
        ScalarOp::CutF32U64 => sem::int_to_float(F32, Zero, false, 64, a),
        ScalarOp::CutF32S64 => sem::int_to_float(F32, Zero, true, 64, a),
        ScalarOp::CvtF64U32 => sem::int_to_float(F64, Nearest, false, 32, a),
        ScalarOp::CvtF64S32 => sem::int_to_float(F64, Nearest, true, 32, a),
        ScalarOp::CvtF64U64 => sem::int_to_float(F64, Nearest, false, 64, a),
        ScalarOp::CvtF64S64 => sem::int_to_float(F64, Nearest, true, 64, a),
        ScalarOp::CvtU32F32 => sem::float_to_int(F32, Zero, false, 32, x),
        ScalarOp::CvtS32F32 => sem::float_to_int(F32, Zero, true, 32, x),
        ScalarOp::CvtU64F32 => sem::float_to_int(F32, Zero, false, 64, x),
        ScalarOp::CvtS64F32 => sem::float_to_int(F32, Zero, true, 64, x),
        ScalarOp::CvtU32F64 => sem::float_to_int(F64, Zero, false, 32, a),
        ScalarOp::CvtS32F64 => sem::float_to_int(F64, Zero, true, 32, a),
        ScalarOp::CvtU64F64 => sem::float_to_int(F64, Zero, false, 64, a),
        ScalarOp::CvtS64F64 => sem::float_to_int(F64, Zero, true, 64, a),

        ScalarOp::CvtF32Bf16 => sem::convert(BF16, F32, Nearest, false, sem::low(16, a)),
        ScalarOp::CvtF32F16 => sem::convert(F16, F32, Nearest, false, sem::low(16, a)),
        ScalarOp::CvtBf16F32 => sem::convert(F32, BF16, Nearest, false, x),
        ScalarOp::CvtF16F32 => sem::convert(F32, F16, Nearest, false, x),
        ScalarOp::CvtBf16x2F32 => pair(BF16, false, x, y),
        ScalarOp::CvtF16x2F32 => pair(F16, false, x, y),
        ScalarOp::CvtE4m3x2F32 => pair(E4M3, true, x, y),
        ScalarOp::CvtE5m2x2F32 => pair(E5M2, true, x, y),
        ScalarOp::CvtE2m1x2F32 => pair(E2M1, true, x, y),
        ScalarOp::CvtF16x2E2m1x2 | ScalarOp::CvtF16x2E4m3x2 | ScalarOp::CvtF16x2E5m2x2 => {
            let from = match op {
                ScalarOp::CvtF16x2E2m1x2 => E2M1,
                ScalarOp::CvtF16x2E4m3x2 => E4M3,
                _ => E5M2,
            };
            let convert = |bits| sem::convert(from, F16, Nearest, false, sem::low(from.width(), bits));
            sem::joined(16, convert(a >> from.width()), convert(a))
        }

        ScalarOp::DivApproxF32
        | ScalarOp::DivFullF32
        | ScalarOp::Ex2F32
        | ScalarOp::Ex2FtzF32
        | ScalarOp::Lg2F32
        | ScalarOp::Lg2FtzF32
        | ScalarOp::RcpF32
        | ScalarOp::RcpFtzF32
        | ScalarOp::RsqrtF32
        | ScalarOp::RsqrtFtzF32
        | ScalarOp::TanhF32 => return None,
    })
}

/// One line of a kernel body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PtxStmt<R = Reg> {
    Label(String),
    Op { guard: Option<Guard<R>>, inst: PtxInst<R> },
}

pub fn register(name: &str) -> Operand { Operand::Reg(name.into()) }
pub fn immediate(value: u64) -> Operand { Operand::Imm(Imm::Dec(value)) }

/// The coordinate and copy builders write typed instructions. Kernels
/// retaining a textual prologue use the same printer as the module.
pub trait EmitPtx {
    fn position(&self) -> usize;
    fn emit(&mut self, op: PtxStmt);
    fn emit_all<const N: usize>(&mut self, ops: [PtxStmt; N]) {
        for op in ops { self.emit(op); }
    }
}

/// A contiguous partition of a runtime tile count. The first
/// remainder partitions own one extra tile. A later ring turn can
/// recompute just the count without touching the current tile origin.
#[derive(Clone, Copy)]
pub(crate) struct TileQuotient<'a> {
    pub whole: &'a str,
    pub remainder: &'a str,
}

impl TileQuotient<'_> {
    pub(crate) fn divide(self, body: &mut impl EmitPtx, tiles: &str, parts: u32) {
        body.emit_all([
            PtxStmt::scalar(ScalarOp::DivU32, self.whole, [register(tiles), immediate(parts.into())]),
            PtxStmt::scalar(ScalarOp::RemU32, self.remainder, [register(tiles), immediate(parts.into())]),
        ]);
    }

    pub(crate) fn start(self, body: &mut impl EmitPtx, index: &str, temp: &str, dst: &str) {
        body.emit_all([
            PtxStmt::scalar(ScalarOp::MinU32, temp, [register(index), register(self.remainder)]),
            PtxStmt::scalar(ScalarOp::MadLoU32, dst, [register(index), register(self.whole), register(temp)]),
        ]);
    }

    pub(crate) fn count(self, body: &mut impl EmitPtx, index: &str, pred: &str, dst: &str) {
        body.emit_all([
            PtxStmt::scalar(ScalarOp::SetpLtU32, pred, [register(index), register(self.remainder)]),
            PtxStmt::scalar(ScalarOp::SelpU32, dst, [immediate(1), immediate(0), register(pred)]),
            PtxStmt::scalar(ScalarOp::AddU32, dst, [register(dst), register(self.whole)]),
        ]);
    }
}

impl EmitPtx for Vec<PtxStmt> {
    fn position(&self) -> usize { self.len() }
    fn emit(&mut self, op: PtxStmt) { self.push(op); }
}

impl EmitPtx for Vec<String> {
    fn position(&self) -> usize { self.len() }
    fn emit(&mut self, op: PtxStmt) { self.push(op.to_string()); }
}

impl ScalarOp {
    pub(crate) const fn pack_16x2(bf16: bool) -> Self {
        if bf16 { Self::CvtBf16x2F32 } else { Self::CvtF16x2F32 }
    }

    pub(crate) const fn ex2(accurate: bool) -> Self {
        if accurate { Self::Ex2F32 } else { Self::Ex2FtzF32 }
    }
}

impl PtxInst {
    /// Register order and vector width travel with the transfer, including singletons.
    pub(crate) fn read(space: Space, ty: PtxType, addr: impl Into<Addr>, regs: &[impl AsRef<str>]) -> Self {
        Self::Load { space, ty, addr: addr.into(), dst: regs.iter().map(|r| Reg::from(r.as_ref())).collect() }
    }

    pub(crate) fn write(space: Space, ty: PtxType, addr: impl Into<Addr>, regs: &[impl AsRef<str>]) -> Self {
        Self::Store { space, ty, addr: addr.into(), src: regs.iter().map(|r| register(r.as_ref())).collect() }
    }
}

impl PtxStmt {
    pub fn instruction(inst: PtxInst) -> Self {
        Self::Op { inst, guard: None }
    }

    pub fn scalar<const N: usize>(op: ScalarOp, dst: &str, srcs: [Operand; N]) -> Self {
        Self::instruction(PtxInst::Scalar { op, dst: dst.into(), srcs: Vec::from(srcs) })
    }

    pub(crate) fn predicated(pred: Option<&str>, inst: PtxInst) -> Self {
        Self::Op { guard: pred.map(|p| Guard { pred: p.into(), negated: false }), inst }
    }

    pub fn guarded(pred: &str, negated: bool, inst: PtxInst) -> Self {
        Self::Op { guard: Some(Guard { pred: pred.into(), negated }), inst }
    }
}

impl<R: Display> Display for PtxStmt<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Label(name) => write!(f, "{name}:"),
            Self::Op { guard: Some(guard), inst } => write!(f, "{guard} {inst};"),
            Self::Op { guard: None, inst } => write!(f, "{inst};"),
        }
    }
}

fn map_all<R, S>(
    access: Access,
    regs: &[R],
    f: &mut dyn FnMut(Access, &R) -> S,
) -> Vec<S> {
    regs.iter().map(|r| f(access, r)).collect()
}

fn map_operands<R, S>(
    operands: &[Operand<R>],
    f: &mut dyn FnMut(Access, &R) -> S,
) -> Vec<Operand<S>> {
    operands.iter().map(|o| o.map(f)).collect()
}

impl<R> PtxInst<R> {
    /// The same instruction over registers `f` names, telling it how each is accessed.
    pub fn map_regs<S>(&self, f: &mut dyn FnMut(Access, &R) -> S) -> PtxInst<S> {
        use Access::{Def, Update, Use};
        match self {
            Self::Scalar { op, dst, srcs } => {
                let srcs = map_operands(srcs, f);
                PtxInst::Scalar { op: *op, dst: f(Def, dst), srcs }
            }
            Self::Unpack { wide, dst, src } => {
                let src = f(Use, src);
                PtxInst::Unpack { wide: *wide, dst: map_all(Def, dst, f), src }
            }
            Self::Pack { wide, dst, srcs } => {
                let srcs = map_all(Use, srcs, f);
                PtxInst::Pack { wide: *wide, dst: f(Def, dst), srcs }
            }
            Self::Load { space, ty, dst, addr } => {
                let addr = addr.map(f);
                PtxInst::Load { space: *space, ty: *ty, dst: map_all(Def, dst, f), addr }
            }
            Self::Store { space, ty, addr, src } => PtxInst::Store {
                space: *space,
                ty: *ty,
                addr: addr.map(f),
                src: map_operands(src, f),
            },
            Self::AtomSharedAddU32 { dst, addr, src } => {
                let (addr, src) = (addr.map(f), src.map(f));
                PtxInst::AtomSharedAddU32 { dst: f(Def, dst), addr, src }
            }
            Self::AtomGlobalCas { ty, dst, addr, old, new } => {
                let (addr, old, new) = (addr.map(f), old.map(f), new.map(f));
                PtxInst::AtomGlobalCas { ty: *ty, dst: f(Def, dst), addr, old, new }
            }
            Self::RedGlobal { op, addr, src } => {
                PtxInst::RedGlobal { op: *op, addr: addr.map(f), src: map_operands(src, f) }
            }
            Self::AtomGlobalAddU32 { order, dst, addr, src } => {
                let (addr, src) = (addr.map(f), src.map(f));
                PtxInst::AtomGlobalAddU32 { order: *order, dst: f(Def, dst), addr, src }
            }
            Self::LoadAcquireU32 { dst, addr } => {
                let addr = addr.map(f);
                PtxInst::LoadAcquireU32 { dst: f(Def, dst), addr }
            }
            Self::StoreReleaseU32 { addr, src } => PtxInst::StoreReleaseU32 { addr: addr.map(f), src: src.map(f) },
            Self::Shfl { mode, dst, src, lane, limit, mask } => {
                let src = f(Use, src);
                let (lane, limit, mask) = (lane.map(f), limit.map(f), mask.map(f));
                PtxInst::Shfl { mode: *mode, dst: f(Def, dst), src, lane, limit, mask }
            }
            Self::VoteBallot { dst, pred, mask } => {
                let (pred, mask) = (f(Use, pred), mask.map(f));
                PtxInst::VoteBallot { dst: f(Def, dst), pred, mask }
            }
            Self::ElectSync { dst, pred, mask } => {
                let mask = mask.map(f);
                PtxInst::ElectSync { dst: dst.as_ref().map(|d| f(Def, d)), pred: f(Def, pred), mask }
            }
            Self::BarWarpSync { mask } => PtxInst::BarWarpSync { mask: mask.map(f) },
            Self::BarSync { id, threads, aligned } => {
                PtxInst::BarSync { id: *id, threads: *threads, aligned: *aligned }
            }
            Self::LdMatrix { trans, dst, addr } => {
                let addr = addr.map(f);
                PtxInst::LdMatrix { trans: *trans, dst: map_all(Def, dst, f), addr }
            }
            Self::StMatrix { trans, addr, src } => PtxInst::StMatrix {
                trans: *trans,
                addr: addr.map(f),
                src: map_all(Use, src, f),
            },
            Self::MmaSync { k, kind, a_elem, b_elem, d, a, b, c, scales } => {
                let (a, b, c) = (map_all(Use, a, f), map_all(Use, b, f), map_all(Use, c, f));
                let scales = scales.as_deref().map(|[(sa, ia), (sb, ib)]| {
                    Box::new([
                        (sa.map(f), map_operands(ia, f)),
                        (sb.map(f), map_operands(ib, f)),
                    ])
                });
                PtxInst::MmaSync {
                    k: *k,
                    kind: *kind,
                    a_elem: *a_elem,
                    b_elem: *b_elem,
                    d: map_all(Def, d, f),
                    a,
                    b,
                    c,
                    scales,
                }
            }
            Self::MbarInval { addr } => PtxInst::MbarInval { addr: addr.map(f) },
            Self::GlobalProxyFence => PtxInst::GlobalProxyFence,
            Self::MbarInit { addr, arrivals } => {
                PtxInst::MbarInit { addr: addr.map(f), arrivals: arrivals.map(f) }
            }
            Self::MbarArrive { scope, relaxed, addr, expect_tx } => PtxInst::MbarArrive {
                scope: *scope,
                relaxed: *relaxed,
                addr: addr.map(f),
                expect_tx: expect_tx.as_ref().map(|tx| tx.map(f)),
            },
            Self::MbarTryWait { scope, pred, addr, parity } => {
                let (addr, parity) = (addr.map(f), parity.map(f));
                PtxInst::MbarTryWait { scope: *scope, pred: f(Def, pred), addr, parity }
            }
            Self::ProxyFence { cluster } => PtxInst::ProxyFence { cluster: *cluster },
            Self::AsyncGenericFence { acquire } => PtxInst::AsyncGenericFence { acquire: *acquire },
            Self::MbarInitFence => PtxInst::MbarInitFence,
            Self::MapaCluster { dst, addr, cta, bits64 } => {
                let (addr, cta) = (addr.map(f), cta.map(f));
                PtxInst::MapaCluster { dst: f(Def, dst), addr, cta, bits64: *bits64 }
            }
            Self::ClusterArrive => PtxInst::ClusterArrive,
            Self::ClusterWait => PtxInst::ClusterWait,
            Self::TmaLoad { dst, map, coords, bar, peers, cta_group_2, gather4 } => PtxInst::TmaLoad {
                dst: dst.map(f),
                map: f(Use, map),
                coords: map_operands(coords, f),
                bar: bar.map(f),
                peers: peers.as_ref().map(|p| p.map(f)),
                cta_group_2: *cta_group_2,
                gather4: *gather4,
            },
            Self::BulkLoad { dst, src, bytes, bar, cluster } => PtxInst::BulkLoad {
                dst: dst.map(f),
                src: src.map(f),
                bytes: bytes.map(f),
                bar: bar.map(f),
                cluster: *cluster,
            },
            Self::TmaStore { map, coords, src } => PtxInst::TmaStore {
                map: f(Use, map),
                coords: map_operands(coords, f),
                src: src.map(f),
            },
            Self::TmaReduceAdd { map, coords, src } => {
                PtxInst::TmaReduceAdd { map: f(Use, map), coords: map_operands(coords, f), src: src.map(f) }
            }
            Self::BulkCommit => PtxInst::BulkCommit,
            Self::BulkWait { pending, read } => PtxInst::BulkWait { pending: *pending, read: *read },
            Self::CpAsync { dst, src, bytes, cache_global, src_bytes } => PtxInst::CpAsync {
                dst: dst.map(f),
                src: src.map(f),
                bytes: *bytes,
                cache_global: *cache_global,
                src_bytes: src_bytes.as_ref().map(|b| b.map(f)),
            },
            Self::CpAsyncCommit => PtxInst::CpAsyncCommit,
            Self::CpAsyncWait { pending } => PtxInst::CpAsyncWait { pending: *pending },
            Self::CpAsyncMbarArrive { addr, noinc } => {
                PtxInst::CpAsyncMbarArrive { addr: addr.map(f), noinc: *noinc }
            }
            Self::WgmmaFence => PtxInst::WgmmaFence,
            Self::WgmmaMma { n, k, a_elem, b_elem, acc, a, b, flags } => {
                let a = match a {
                    WgmmaA::Desc(desc) => WgmmaA::Desc(f(Use, desc)),
                    WgmmaA::Regs(regs) => WgmmaA::Regs(map_all(Use, regs, f)),
                };
                PtxInst::WgmmaMma {
                    n: *n,
                    k: *k,
                    a_elem: *a_elem,
                    b_elem: *b_elem,
                    a,
                    b: f(Use, b),
                    flags: map_operands(flags, f),
                    acc: map_all(Update, acc, f),
                }
            }
            Self::WgmmaCommit => PtxInst::WgmmaCommit,
            Self::WgmmaWait { pending } => PtxInst::WgmmaWait { pending: *pending },
            Self::SetMaxNReg { raise, count } => {
                PtxInst::SetMaxNReg { raise: *raise, count: *count }
            }
            Self::Tcgen05Alloc { group, dst, columns } => PtxInst::Tcgen05Alloc {
                group: *group,
                dst: dst.map(f),
                columns: *columns,
            },
            Self::Tcgen05Relinquish { group } => PtxInst::Tcgen05Relinquish { group: *group },
            Self::Tcgen05Dealloc { group, base, columns } => PtxInst::Tcgen05Dealloc {
                group: *group,
                base: base.map(f),
                columns: *columns,
            },
            Self::Tcgen05Fence { after_sync } => PtxInst::Tcgen05Fence { after_sync: *after_sync },
            Self::Tcgen05Mma { group, kind, collector, dst, a, b, idesc, scales, accumulate } => {
                PtxInst::Tcgen05Mma {
                    group: *group,
                    kind: *kind,
                    collector: *collector,
                    dst: dst.map(f),
                    a: match a {
                        Tcgen05A::Desc(desc) => Tcgen05A::Desc(f(Use, desc)),
                        Tcgen05A::Tmem(at) => Tcgen05A::Tmem(at.map(f)),
                    },
                    b: f(Use, b),
                    idesc: f(Use, idesc),
                    scales: scales.as_deref().map(|[sa, sb]| Box::new([sa.map(f), sb.map(f)])),
                    accumulate: accumulate.map(f),
                }
            }
            Self::Tcgen05Commit { group, bar, peers } => PtxInst::Tcgen05Commit {
                group: *group,
                bar: bar.map(f),
                peers: peers.as_ref().map(|p| p.map(f)),
            },
            Self::Tcgen05Cp { group, dst, src } => {
                PtxInst::Tcgen05Cp { group: *group, dst: dst.map(f), src: f(Use, src) }
            }
            Self::Tcgen05Ld { shape, dst, addr } => {
                let addr = addr.map(f);
                PtxInst::Tcgen05Ld { shape: *shape, dst: map_all(Def, dst, f), addr }
            }
            Self::Tcgen05St { shape, addr, src } => {
                PtxInst::Tcgen05St { shape: *shape, addr: addr.map(f), src: map_all(Use, src, f) }
            }
            Self::Tcgen05Wait { store } => PtxInst::Tcgen05Wait { store: *store },
            Self::DependencyWait => PtxInst::DependencyWait,
            Self::LaunchDependents => PtxInst::LaunchDependents,
            Self::NoUnroll => PtxInst::NoUnroll,
            Self::ClcTryCancel { cluster, dst, bar } => PtxInst::ClcTryCancel {
                cluster: *cluster,
                dst: dst.map(f),
                bar: bar.map(f),
            },
            Self::ClcIsCanceled { pred, query } => {
                let query = f(Use, query);
                PtxInst::ClcIsCanceled { pred: f(Def, pred), query }
            }
            Self::ClcFirstCtaid { axis, dst, query } => {
                let query = f(Use, query);
                PtxInst::ClcFirstCtaid { axis: *axis, dst: f(Def, dst), query }
            }
            Self::Bra { target } => PtxInst::Bra { target: target.clone() },
            Self::Ret => PtxInst::Ret,
        }
    }

    /// The operands that need not be registers.
    pub(crate) fn operands_mut(&mut self) -> Vec<&mut Operand<R>> {
        use std::iter::once;
        match self {
            Self::Scalar { srcs, .. } => srcs.iter_mut().collect(),
            Self::Load { addr, .. }
            | Self::LdMatrix { addr, .. }
            | Self::StMatrix { addr, .. }
            | Self::Tcgen05Ld { addr, .. }
            | Self::Tcgen05St { addr, .. } => vec![&mut addr.base],
            Self::Store { addr, src, .. } | Self::RedGlobal { addr, src, .. } => {
                once(&mut addr.base).chain(src).collect()
            }
            Self::AtomSharedAddU32 { addr, src, .. }
            | Self::AtomGlobalAddU32 { addr, src, .. }
            | Self::StoreReleaseU32 { addr, src } => vec![&mut addr.base, src],
            Self::LoadAcquireU32 { addr, .. } => vec![&mut addr.base],
            Self::AtomGlobalCas { addr, old, new, .. } => vec![&mut addr.base, old, new],
            Self::Shfl { lane, limit, mask, .. } => vec![lane, limit, mask],
            Self::VoteBallot { mask, .. } | Self::ElectSync { mask, .. } | Self::BarWarpSync { mask } => vec![mask],
            Self::MmaSync { scales, .. } => {
                let scales = scales.iter_mut().flat_map(|scales| scales.iter_mut());
                scales.flat_map(|(scale, index)| once(scale).chain(index)).collect()
            }
            Self::MbarInval { addr } => vec![&mut addr.base],
            Self::MbarInit { addr, arrivals } => vec![&mut addr.base, arrivals],
            Self::CpAsyncMbarArrive { addr, .. } => vec![&mut addr.base],
            Self::MbarArrive { addr, expect_tx, .. } => once(&mut addr.base).chain(expect_tx).collect(),
            Self::MbarTryWait { addr, parity, .. } => vec![&mut addr.base, parity],
            Self::MapaCluster { addr, cta, .. } => vec![addr, cta],
            Self::TmaLoad { dst, coords, bar, peers, .. } => {
                once(&mut dst.base).chain(coords).chain(once(&mut bar.base)).chain(peers).collect()
            }
            Self::BulkLoad { dst, src, bytes, bar, .. } => {
                vec![&mut dst.base, &mut src.base, bytes, &mut bar.base]
            }
            Self::TmaStore { coords, src, .. } | Self::TmaReduceAdd { coords, src, .. } => {
                coords.iter_mut().chain(once(&mut src.base)).collect()
            }
            Self::CpAsync { dst, src, src_bytes, .. } => {
                [&mut dst.base, &mut src.base].into_iter().chain(src_bytes).collect()
            }
            Self::WgmmaMma { flags, .. } => flags.iter_mut().collect(),
            Self::Tcgen05Alloc { dst, .. } | Self::Tcgen05Cp { dst, .. } => vec![&mut dst.base],
            Self::Tcgen05Dealloc { base, .. } => vec![base],
            Self::Tcgen05Mma { dst, a, scales, accumulate, .. } => {
                let a = match a {
                    Tcgen05A::Tmem(at) => Some(&mut at.base),
                    Tcgen05A::Desc(_) => None,
                };
                let scales = scales.iter_mut().flat_map(|scales| scales.iter_mut());
                once(&mut dst.base)
                    .chain(a)
                    .chain(scales.map(|scale| &mut scale.base))
                    .chain(once(accumulate))
                    .collect()
            }
            Self::Tcgen05Commit { bar, peers, .. } => once(&mut bar.base).chain(peers).collect(),
            Self::ClcTryCancel { dst, bar, .. } => vec![&mut dst.base, &mut bar.base],
            Self::Unpack { .. }
            | Self::Pack { .. }
            | Self::BarSync { .. }
            | Self::ProxyFence { .. }
            | Self::AsyncGenericFence { .. }
            | Self::GlobalProxyFence
            | Self::MbarInitFence
            | Self::ClusterArrive
            | Self::ClusterWait
            | Self::CpAsyncCommit
            | Self::CpAsyncWait { .. }
            | Self::BulkCommit
            | Self::BulkWait { .. }
            | Self::WgmmaFence
            | Self::WgmmaCommit
            | Self::WgmmaWait { .. }
            | Self::SetMaxNReg { .. }
            | Self::Tcgen05Relinquish { .. }
            | Self::Tcgen05Fence { .. }
            | Self::Tcgen05Wait { .. }
            | Self::DependencyWait
            | Self::LaunchDependents
            | Self::NoUnroll
            | Self::ClcIsCanceled { .. }
            | Self::ClcFirstCtaid { .. }
            | Self::Bra { .. }
            | Self::Ret => Vec::new(),
        }
    }

    /// Whether this instruction only computes or moves values for the lane that runs it.
    pub const fn is_local(&self) -> bool {
        matches!(
            self,
            Self::Scalar { .. }
                | Self::Unpack { .. }
                | Self::Pack { .. }
                | Self::Load { .. }
                | Self::Store { .. }
                | Self::AtomSharedAddU32 { .. }
                | Self::AtomGlobalCas { .. }
                | Self::RedGlobal { .. }
                | Self::AtomGlobalAddU32 { .. }
                | Self::LoadAcquireU32 { .. }
                | Self::StoreReleaseU32 { .. }
                | Self::NoUnroll
        )
    }

    /// Whether this instruction synchronizes, or moves data that others synchronize on, without
    /// being [`Self::is_collective`].
    pub const fn is_protocol(&self) -> bool {
        matches!(
            self,
            Self::BarSync { .. }
                | Self::MbarInit { .. }
                | Self::MbarInval { .. }
                | Self::MbarArrive { .. }
                | Self::MbarTryWait { .. }
                | Self::ProxyFence { .. }
                | Self::AsyncGenericFence { .. }
                | Self::GlobalProxyFence
                | Self::MbarInitFence
                | Self::TmaLoad { .. }
                | Self::BulkLoad { .. }
                | Self::TmaStore { .. }
                | Self::TmaReduceAdd { .. }
                | Self::BulkCommit
                | Self::BulkWait { .. }
                | Self::CpAsync { .. }
                | Self::CpAsyncCommit
                | Self::CpAsyncWait { .. }
                | Self::CpAsyncMbarArrive { .. }
                | Self::Tcgen05Fence { .. }
                | Self::Tcgen05Mma { .. }
                | Self::Tcgen05Commit { .. }
                | Self::Tcgen05Cp { .. }
                | Self::ClcTryCancel { .. }
        )
    }

    /// Whether every lane of the warp (or warpgroup) must execute this instruction together.
    pub const fn is_collective(&self) -> bool {
        matches!(
            self,
            Self::Shfl { .. }
                | Self::VoteBallot { .. }
                | Self::ElectSync { .. }
                | Self::BarWarpSync { .. }
                | Self::LdMatrix { .. }
                | Self::StMatrix { .. }
                | Self::MmaSync { .. }
                | Self::ClusterArrive
                | Self::ClusterWait
                | Self::WgmmaFence
                | Self::WgmmaMma { .. }
                | Self::WgmmaCommit
                | Self::WgmmaWait { .. }
                | Self::SetMaxNReg { .. }
                | Self::Tcgen05Alloc { .. }
                | Self::Tcgen05Relinquish { .. }
                | Self::Tcgen05Dealloc { .. }
                | Self::Tcgen05Ld { .. }
                | Self::Tcgen05St { .. }
                | Self::Tcgen05Wait { .. }
        )
    }
}

fn vector_modifier(lanes: usize) -> &'static str {
    match lanes {
        2 => "v2.",
        4 => "v4.",
        _ => "",
    }
}

impl<R> PtxInst<R> {
    /// Whether this instruction performs an unordered floating-point or CAS global reduction
    /// whose rounding can vary across runs under non-deterministic thread scheduling.
    pub const fn is_unordered_float_atomic(&self) -> bool {
        matches!(
            self,
            Self::RedGlobal {
                op: RedOp::AddBf16
                    | RedOp::AddBf16x2
                    | RedOp::AddF16
                    | RedOp::AddF16x2
                    | RedOp::AddF32
                    | RedOp::AddF64,
                ..
            } | Self::TmaReduceAdd { .. }
                | Self::AtomGlobalCas { .. }
        )
    }

    /// The exact PTX opcode with all its modifiers.
    pub fn opcode(&self) -> String {
        match self {
            Self::Scalar { op, .. } => op.text().into(),
            Self::Unpack { wide, .. } | Self::Pack { wide, .. } => {
                if *wide { "mov.b64" } else { "mov.b32" }.into()
            }
            Self::Load { space, ty, dst, .. } => {
                format!("ld.{}.{}{}", space, vector_modifier(dst.len()), &ty.as_ptx()[1..])
            }
            Self::Store { space, ty, src, .. } => {
                format!("st.{}.{}{}", space, vector_modifier(src.len()), &ty.as_ptx()[1..])
            }
            Self::AtomSharedAddU32 { .. } => "atom.shared.add.u32".into(),
            Self::AtomGlobalCas { ty, .. } => format!("atom.global.cas{}", ty.as_ptx()),
            Self::RedGlobal { op: RedOp::AddF32, src, .. } => {
                format!("red.global.add.{}f32", vector_modifier(src.len()))
            }
            Self::RedGlobal { op: RedOp::AddBf16x2, src, .. } => {
                format!("red.global.add.noftz.{}bf16x2", vector_modifier(src.len()))
            }
            Self::RedGlobal { op: RedOp::AddF16x2, src, .. } => {
                format!("red.global.add.noftz.{}f16x2", vector_modifier(src.len()))
            }
            Self::RedGlobal { op, .. } => format!("red.global.{}", op.text()),
            Self::AtomGlobalAddU32 { order, .. } => format!("atom.{}.gpu.global.add.u32", order.text()),
            Self::LoadAcquireU32 { .. } => "ld.acquire.gpu.global.u32".into(),
            Self::StoreReleaseU32 { .. } => "st.release.gpu.global.u32".into(),
            Self::Shfl { mode, .. } => format!("shfl.sync.{}.b32", mode.text()),
            Self::VoteBallot { .. } => "vote.sync.ballot.b32".into(),
            Self::ElectSync { .. } => "elect.sync".into(),
            Self::BarWarpSync { .. } => "bar.warp.sync".into(),
            Self::BarSync { aligned: true, .. } => "bar.sync".into(),
            Self::BarSync { aligned: false, .. } => "barrier.sync".into(),
            Self::LdMatrix { trans, dst, .. } => format!(
                "ldmatrix.sync.aligned.m8n8.x{}{}.shared.b16",
                dst.len(),
                if *trans { ".trans" } else { "" }
            ),
            Self::StMatrix { trans, src, .. } => format!(
                "stmatrix.sync.aligned.m8n8.x{}{}.shared.b16",
                src.len(),
                if *trans { ".trans" } else { "" }
            ),
            Self::MmaSync { k, kind: None, a_elem, b_elem, .. } => format!(
                "mma.sync.aligned.m16n8k{k}.row.col.f32.{}.{}.f32",
                a_elem.text(),
                b_elem.text()
            ),
            Self::MmaSync { k, kind: Some(kind), a_elem, b_elem, .. } => format!(
                "mma.sync.aligned.m16n8k{k}.row.col.{}.f32.{}.{}.f32.{}",
                kind.text(),
                a_elem.text(),
                b_elem.text(),
                kind.scale_elem()
            ),
            Self::GlobalProxyFence => "fence.proxy.async.global".into(),
            Self::MbarInval { .. } => "mbarrier.inval.shared::cta.b64".into(),
            Self::MbarInit { .. } => "mbarrier.init.shared::cta.b64".into(),
            Self::MbarArrive { scope: Scope::Plain, .. } => "mbarrier.arrive.shared.b64".into(),
            Self::MbarArrive { scope, relaxed, expect_tx, .. } => {
                let scope = scope.text();
                let sem = if *relaxed { "relaxed" } else { "release" };
                let expect = if expect_tx.is_some() { ".expect_tx" } else { "" };
                format!("mbarrier.arrive{expect}.{sem}.{scope}.shared::{scope}.b64")
            }
            Self::MbarTryWait { scope: Scope::Plain, .. } => "mbarrier.test_wait.parity.shared.b64".into(),
            Self::MbarTryWait { scope, .. } => {
                format!("mbarrier.try_wait.parity.acquire.{}.shared::cta.b64", scope.text())
            }
            Self::ProxyFence { cluster: false } => "fence.proxy.async.shared::cta".into(),
            Self::ProxyFence { cluster: true } => "fence.proxy.async.shared::cluster".into(),
            Self::AsyncGenericFence { acquire: false } => {
                "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster".into()
            }
            Self::AsyncGenericFence { acquire: true } => {
                "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster".into()
            }
            Self::MbarInitFence => "fence.mbarrier_init.release.cluster".into(),
            Self::MapaCluster { bits64: true, .. } => "mapa.shared::cluster.u64".into(),
            Self::MapaCluster { bits64: false, .. } => "mapa.shared::cluster.u32".into(),
            Self::ClusterArrive => "barrier.cluster.arrive.release.aligned".into(),
            Self::ClusterWait => "barrier.cluster.wait.acquire.aligned".into(),
            Self::TmaLoad { coords, peers, cta_group_2, gather4, .. } => {
                let dim = if *gather4 { 2 } else { coords.len() };
                let mcast = if peers.is_some() { ".multicast::cluster" } else { "" };
                match (*cta_group_2, *gather4, peers.is_some()) {
                    (false, false, false) => format!(
                        "cp.async.bulk.tensor.{dim}d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                    ),
                    (false, false, true) => format!(
                        "cp.async.bulk.tensor.{dim}d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
                    ),
                    (false, true, false) => {
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
                            .to_string()
                    }
                    (false, true, true) => {
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.multicast::cluster"
                            .to_string()
                    }
                    (true, false, _) => format!(
                        "cp.async.bulk.tensor.{dim}d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes{mcast}"
                    ),
                    (true, true, _) => format!(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes{mcast}.cta_group::2"
                    ),
                }
            }
            Self::BulkLoad { cluster: true, .. } => {
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes".into()
            }
            Self::BulkLoad { cluster: false, .. } => {
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes".into()
            }
            Self::TmaStore { coords, .. } => format!(
                "cp.async.bulk.tensor.{}d.global.shared::cta.bulk_group",
                coords.len()
            ),
            Self::TmaReduceAdd { coords, .. } => {
                format!("cp.reduce.async.bulk.tensor.{}d.global.shared::cta.add.tile.bulk_group", coords.len())
            }
            Self::BulkCommit => "cp.async.bulk.commit_group".into(),
            Self::BulkWait { read: false, .. } => "cp.async.bulk.wait_group".into(),
            Self::BulkWait { read: true, .. } => "cp.async.bulk.wait_group.read".into(),
            Self::CpAsync { cache_global: true, .. } => "cp.async.cg.shared.global".into(),
            Self::CpAsync { cache_global: false, .. } => "cp.async.ca.shared.global".into(),
            Self::CpAsyncCommit => "cp.async.commit_group".into(),
            Self::CpAsyncWait { .. } => "cp.async.wait_group".into(),
            Self::CpAsyncMbarArrive { noinc: true, .. } => "cp.async.mbarrier.arrive.noinc.shared::cta.b64".into(),
            Self::CpAsyncMbarArrive { noinc: false, .. } => "cp.async.mbarrier.arrive.shared::cta.b64".into(),
            Self::WgmmaFence => "wgmma.fence.sync.aligned".into(),
            Self::WgmmaMma { n, k, a_elem, b_elem, .. } => format!(
                "wgmma.mma_async.sync.aligned.m64n{n}k{k}.f32.{}.{}",
                a_elem.text(),
                b_elem.text()
            ),
            Self::WgmmaCommit => "wgmma.commit_group.sync.aligned".into(),
            Self::WgmmaWait { .. } => "wgmma.wait_group.sync.aligned".into(),
            Self::SetMaxNReg { raise, .. } => {
                format!("setmaxnreg.{}.sync.aligned.u32", if *raise { "inc" } else { "dec" })
            }
            Self::Tcgen05Alloc { group, .. } => {
                format!("tcgen05.alloc.cta_group::{group}.sync.aligned.shared::cta.b32")
            }
            Self::Tcgen05Relinquish { group } => {
                format!("tcgen05.relinquish_alloc_permit.cta_group::{group}.sync.aligned")
            }
            Self::Tcgen05Dealloc { group, .. } => {
                format!("tcgen05.dealloc.cta_group::{group}.sync.aligned.b32")
            }
            Self::Tcgen05Fence { after_sync } => format!(
                "tcgen05.fence::{}_thread_sync",
                if *after_sync { "after" } else { "before" }
            ),
            Self::Tcgen05Mma { group, kind, collector, .. } => {
                let mut op = format!("tcgen05.mma.cta_group::{group}.{}", kind.text());
                if let Some(c) = collector {
                    op.push('.');
                    op.push_str(c.text());
                }
                op
            }
            Self::Tcgen05Commit { group, peers, .. } => format!(
                "tcgen05.commit.cta_group::{group}.mbarrier::arrive::one.shared::cluster{}.b64",
                if peers.is_some() { ".multicast::cluster" } else { "" }
            ),
            Self::Tcgen05Cp { group, .. } => {
                format!("tcgen05.cp.cta_group::{group}.32x128b.warpx4")
            }
            Self::Tcgen05Ld { shape, dst, .. } => format!(
                "tcgen05.ld.sync.aligned.{}.x{}.b32",
                shape.text(),
                dst.len() / shape.regs_per_rep()
            ),
            Self::Tcgen05St { shape, src, .. } => format!(
                "tcgen05.st.sync.aligned.{}.x{}.b32",
                shape.text(),
                src.len() / shape.regs_per_rep()
            ),
            Self::Tcgen05Wait { store } => {
                format!("tcgen05.wait::{}.sync.aligned", if *store { "st" } else { "ld" })
            }
            Self::DependencyWait => "griddepcontrol.wait".into(),
            Self::LaunchDependents => "griddepcontrol.launch_dependents".into(),
            Self::NoUnroll => ".pragma \"nounroll\"".into(),
            Self::ClcTryCancel { cluster, .. } => format!(
                "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes{}.b128",
                if *cluster { ".multicast::cluster::all" } else { "" }
            ),
            Self::ClcIsCanceled { .. } => {
                "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128".into()
            }
            Self::ClcFirstCtaid { axis, .. } => format!(
                "clusterlaunchcontrol.query_cancel.get_first_ctaid::{}.b32.b128",
                axis.suffix()
            ),
            Self::Bra { .. } => "bra".into(),
            Self::Ret => "ret".into(),
        }
    }
}

/// One register bare, several as a tuple: how PTX writes scalar and vector operands.
struct Lanes<'a, T>(&'a [T]);

impl<T: Display> Display for Lanes<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            [one] => one.fmt(f),
            many => Tuple(many).fmt(f),
        }
    }
}

impl<R: Display> Display for PtxInst<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.opcode())?;
        match self {
            Self::Scalar { dst, srcs, .. } => {
                write!(f, " {dst}")?;
                for src in srcs {
                    write!(f, ", {src}")?;
                }
                Ok(())
            }
            Self::Unpack { dst, src, .. } => write!(f, " {}, {src}", Tuple(dst)),
            Self::Pack { dst, srcs, .. } => write!(f, " {dst}, {}", Tuple(srcs)),
            Self::Load { dst, addr, .. } => write!(f, " {}, {addr}", Lanes(dst)),
            Self::Store { addr, src, .. } => write!(f, " {addr}, {}", Lanes(src)),
            Self::AtomSharedAddU32 { dst, addr, src } => write!(f, " {dst}, {addr}, {src}"),
            Self::AtomGlobalCas { dst, addr, old, new, .. } => write!(f, " {dst}, {addr}, {old}, {new}"),
            Self::RedGlobal { addr, src, .. } => write!(f, " {addr}, {}", Lanes(src)),
            Self::AtomGlobalAddU32 { dst, addr, src, .. } => write!(f, " {dst}, {addr}, {src}"),
            Self::LoadAcquireU32 { dst, addr } => write!(f, " {dst}, {addr}"),
            Self::StoreReleaseU32 { addr, src } => write!(f, " {addr}, {src}"),
            Self::Shfl { dst, src, lane, limit, mask, .. } => {
                write!(f, " {dst}, {src}, {lane}, {limit}, {mask}")
            }
            Self::VoteBallot { dst, pred, mask } => write!(f, " {dst}, {pred}, {mask}"),
            Self::ElectSync { dst: None, pred, mask } => write!(f, " _|{pred}, {mask}"),
            Self::ElectSync { dst: Some(dst), pred, mask } => write!(f, " {dst}|{pred}, {mask}"),
            Self::BarWarpSync { mask } => write!(f, " {mask}"),
            Self::BarSync { id, threads: None, .. } => write!(f, " {id}"),
            Self::BarSync { id, threads: Some(threads), .. } => write!(f, " {id}, {threads}"),
            Self::LdMatrix { dst, addr, .. } => write!(f, " {}, {addr}", Tuple(dst)),
            Self::StMatrix { addr, src, .. } => write!(f, " {addr}, {}", Tuple(src)),
            Self::MmaSync { d, a, b, c, scales, .. } => {
                write!(f, " {}, {}, {}, {}", Tuple(d), Tuple(a), Tuple(b), Tuple(c))?;
                if let Some(scales) = scales {
                    let [(sa, ia), (sb, ib)] = &**scales;
                    write!(f, ", {sa}, {}, {sb}, {}", Tuple(ia), Tuple(ib))?;
                }
                Ok(())
            }
            Self::MbarInval { addr } => write!(f, " {addr}"),
            Self::MbarInit { addr, arrivals } => write!(f, " {addr}, {arrivals}"),
            Self::MbarArrive { addr, expect_tx: None, .. } => write!(f, " _, {addr}"),
            Self::MbarArrive { addr, expect_tx: Some(tx), .. } => write!(f, " _, {addr}, {tx}"),
            Self::MbarTryWait { pred, addr, parity, .. } => {
                write!(f, " {pred}, {addr}, {parity}")
            }
            Self::MapaCluster { dst, addr, cta, .. } => write!(f, " {dst}, {addr}, {cta}"),
            Self::TmaLoad { dst, map, coords, bar, peers: None, .. } => {
                write!(f, " {dst}, [{map}, {}], {bar}", Tuple(coords))
            }
            Self::TmaLoad { dst, map, coords, bar, peers: Some(peers), .. } => {
                write!(f, " {dst}, [{map}, {}], {bar}, {peers}", Tuple(coords))
            }
            Self::BulkLoad { dst, src, bytes, bar, .. } => {
                write!(f, " {dst}, {src}, {bytes}, {bar}")
            }
            Self::TmaStore { map, coords, src } => {
                write!(f, " [{map}, {}], {src}", Tuple(coords))
            }
            Self::CpAsync { dst, src, bytes, src_bytes: None, .. } => write!(f, " {dst}, {src}, {bytes}"),
            Self::CpAsync { dst, src, bytes, src_bytes: Some(src_bytes), .. } => {
                write!(f, " {dst}, {src}, {bytes}, {src_bytes}")
            }
            Self::TmaReduceAdd { map, coords, src } => write!(f, " [{map}, {}], {src}", Tuple(coords)),
            Self::CpAsyncWait { pending } | Self::WgmmaWait { pending } | Self::BulkWait { pending, .. } => {
                write!(f, " {pending}")
            }
            Self::CpAsyncMbarArrive { addr, .. } => write!(f, " {addr}"),
            Self::WgmmaMma { acc, a, b, flags, .. } => {
                match a {
                    WgmmaA::Desc(desc) => write!(f, " {}, {desc}, {b}", Tuple(acc))?,
                    WgmmaA::Regs(regs) => write!(f, " {}, {}, {b}", Tuple(acc), Tuple(regs))?,
                }
                for flag in flags {
                    write!(f, ", {flag}")?;
                }
                Ok(())
            }
            Self::SetMaxNReg { count, .. } => write!(f, " {count}"),
            Self::Tcgen05Alloc { dst, columns, .. } => write!(f, " {dst}, {columns}"),
            Self::Tcgen05Dealloc { base, columns, .. } => write!(f, " {base}, {columns}"),
            Self::Tcgen05Mma { dst, a, b, idesc, scales, accumulate, .. } => {
                match a {
                    Tcgen05A::Desc(desc) => write!(f, " {dst}, {desc}, {b}, {idesc}")?,
                    Tcgen05A::Tmem(at) => write!(f, " {dst}, {at}, {b}, {idesc}")?,
                }
                if let Some([sa, sb]) = scales.as_deref() {
                    write!(f, ", {sa}, {sb}")?;
                }
                write!(f, ", {accumulate}")
            }
            Self::Tcgen05Commit { bar, peers: None, .. } => write!(f, " {bar}"),
            Self::Tcgen05Commit { bar, peers: Some(peers), .. } => write!(f, " {bar}, {peers}"),
            Self::Tcgen05Cp { dst, src, .. } => write!(f, " {dst}, {src}"),
            Self::Tcgen05Ld { dst, addr, .. } => write!(f, " {}, {addr}", Tuple(dst)),
            Self::Tcgen05St { addr, src, .. } => write!(f, " {addr}, {}", Tuple(src)),
            Self::ClcTryCancel { dst, bar, .. } => write!(f, " {dst}, {bar}"),
            Self::ClcIsCanceled { pred, query } => write!(f, " {pred}, {query}"),
            Self::ClcFirstCtaid { dst, query, .. } => write!(f, " {dst}, {query}"),
            Self::Bra { target } => write!(f, " {target}"),
            Self::ProxyFence { .. }
            | Self::AsyncGenericFence { .. }
            | Self::GlobalProxyFence
            | Self::MbarInitFence
            | Self::ClusterArrive
            | Self::ClusterWait
            | Self::CpAsyncCommit
            | Self::BulkCommit
            | Self::WgmmaFence
            | Self::WgmmaCommit
            | Self::Tcgen05Relinquish { .. }
            | Self::Tcgen05Fence { .. }
            | Self::Tcgen05Wait { .. }
            | Self::DependencyWait
            | Self::LaunchDependents
            | Self::NoUnroll
            | Self::Ret => Ok(()),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Parsing
// ------------------------------------------------------------------------------------------------

fn is_ident(token: &str) -> bool {
    let mut bytes = token.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

fn parse_reg(token: &str) -> Option<Reg> {
    let name = token.strip_prefix('%')?;
    let valid = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$');
    (valid && SpecialReg::parse(token).is_none()).then(|| Reg(token.to_string()))
}

fn parse_operand(token: &str) -> Option<Operand> {
    if token.starts_with('%') {
        return SpecialReg::parse(token)
            .map(Operand::Special)
            .or_else(|| parse_reg(token).map(Operand::Reg));
    }
    Imm::parse(token)
        .map(Operand::Imm)
        .or_else(|| is_ident(token).then(|| Operand::Symbol(token.to_string())))
}

/// Splits `text` at commas outside brackets and braces.
fn split_operands(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0usize, 0usize);
    for (i, byte) in text.bytes().enumerate() {
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = text[start..].trim();
    if !last.is_empty() || !out.is_empty() {
        out.push(last);
    }
    out
}

/// One syntactic operand.
enum Arg {
    Plain(Operand),
    Addr(Addr),
    /// `[%map, {coords}]`
    Tile(Reg, Vec<Operand>),
    Tuple(Vec<Operand>),
    /// `d|p` or `_|p`
    Pair(Option<Reg>, Reg),
    /// `_`
    Discard,
}

fn enclosed(token: &str, open: char, close: char) -> Option<&str> {
    token
        .strip_prefix(open)?
        .strip_suffix(close)
        .map(str::trim)
}

fn parse_tuple(token: &str) -> Option<Vec<Operand>> {
    split_operands(enclosed(token, '{', '}')?)
        .into_iter()
        .map(parse_operand)
        .collect()
}

fn parse_arg(token: &str) -> Option<Arg> {
    if token == "_" {
        return Some(Arg::Discard);
    }
    if token.starts_with('{') {
        return parse_tuple(token).map(Arg::Tuple);
    }
    if let Some(inner) = enclosed(token, '[', ']') {
        if let [map, coords] = split_operands(inner)[..] {
            return Some(Arg::Tile(parse_reg(map)?, parse_tuple(coords)?));
        }
        // What an address adds to its register is a signed word of 32 bits (PTX ISA, "Addresses as Operands").
        let (base, offset) = match inner.split_once('+') {
            Some((base, offset)) => (base.trim(), i64::from(offset.trim().parse::<i32>().ok()?)),
            None => (inner, 0),
        };
        let base = parse_operand(base)?;
        return matches!(base, Operand::Reg(_) | Operand::Symbol(_))
            .then_some(Arg::Addr(Addr { base, offset }));
    }
    if let Some((left, right)) = token.split_once('|') {
        let dst = if left == "_" { None } else { Some(parse_reg(left)?) };
        return Some(Arg::Pair(dst, parse_reg(right)?));
    }
    parse_operand(token).map(Arg::Plain)
}

/// The operands of one instruction, taken in order.
struct Args {
    left: std::vec::IntoIter<Arg>,
}

impl Args {
    fn operand(&mut self) -> Option<Operand> {
        match self.left.next()? {
            Arg::Plain(operand) => Some(operand),
            _ => None,
        }
    }

    fn reg(&mut self) -> Option<Reg> {
        match self.operand()? {
            Operand::Reg(reg) => Some(reg),
            _ => None,
        }
    }

    fn count(&mut self) -> Option<u32> {
        match self.operand()? {
            Operand::Imm(Imm::Dec(v)) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    fn addr(&mut self) -> Option<Addr> {
        match self.left.next()? {
            Arg::Addr(addr) => Some(addr),
            _ => None,
        }
    }

    /// A `tcgen05.mma`'s A: a descriptor register, or `[a-tmem]`.
    fn tcgen05_a(&mut self) -> Option<Tcgen05A> {
        match self.left.next()? {
            Arg::Addr(addr) => Some(Tcgen05A::Tmem(addr)),
            Arg::Plain(Operand::Reg(reg)) => Some(Tcgen05A::Desc(reg)),
            _ => None,
        }
    }

    fn tuple(&mut self) -> Option<Vec<Operand>> {
        match self.left.next()? {
            Arg::Tuple(items) => Some(items),
            _ => None,
        }
    }

    fn regs(&mut self) -> Option<Vec<Reg>> {
        self.tuple()?.into_iter().map(into_reg).collect()
    }

    /// `n` lanes: one bare operand, or a tuple of `n`.
    fn lanes(&mut self, n: usize) -> Option<Vec<Operand>> {
        let lanes = match self.left.next()? {
            Arg::Plain(one) => vec![one],
            Arg::Tuple(many) if many.len() > 1 => many,
            _ => return None,
        };
        (lanes.len() == n).then_some(lanes)
    }

    fn discard(&mut self) -> Option<()> {
        matches!(self.left.next()?, Arg::Discard).then_some(())
    }

    fn pair(&mut self) -> Option<(Option<Reg>, Reg)> {
        match self.left.next()? {
            Arg::Pair(dst, pred) => Some((dst, pred)),
            _ => None,
        }
    }

    /// The remaining operands, all plain.
    fn rest(&mut self) -> Option<Vec<Operand>> {
        self.left
            .by_ref()
            .map(|arg| match arg {
                Arg::Plain(operand) => Some(operand),
                _ => None,
            })
            .collect()
    }

    fn is_empty(&self) -> bool {
        self.left.as_slice().is_empty()
    }
}

fn into_reg(operand: Operand) -> Option<Reg> {
    match operand {
        Operand::Reg(reg) => Some(reg),
        _ => None,
    }
}

fn parse_memory(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    let (is_load, rest) = match opcode.strip_prefix("ld.") {
        Some(rest) => (true, rest),
        None => (false, opcode.strip_prefix("st.")?),
    };
    let (space, ty) = Space::parse(rest, is_load)?;
    let (n, ty) = match ty.split_once('.') {
        Some(("v2", ty)) => (2, ty),
        Some(("v4", ty)) => (4, ty),
        Some(_) => return None,
        None => (1, ty),
    };
    let ty = PtxType::from_ptx(ty)?;
    if is_load {
        let dst = args.lanes(n)?.into_iter().map(into_reg).collect::<Option<_>>()?;
        Some(PtxInst::Load { space, ty, dst, addr: args.addr()? })
    } else {
        let addr = args.addr()?;
        Some(PtxInst::Store { space, ty, addr, src: args.lanes(n)? })
    }
}

fn parse_elems(text: &str) -> Option<(Elem, Elem)> {
    let (a, b) = text.split_once('.')?;
    Some((Elem::from_text(a)?, Elem::from_text(b)?))
}

fn parse_mma_sync(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    let shape = opcode.strip_prefix("mma.sync.aligned.m16n8k")?;
    let (k, rest) = shape.split_once(".row.col.")?;
    let kind = MmaSyncKind::ALL
        .iter()
        .copied()
        .find(|kind| rest.starts_with(kind.text()));
    let types = match kind {
        Some(kind) => rest
            .strip_prefix(kind.text())?
            .strip_prefix(".f32.")?
            .strip_suffix(kind.scale_elem())?
            .strip_suffix(".f32.")?,
        None => rest.strip_prefix("f32.")?.strip_suffix(".f32")?,
    };
    let (a_elem, b_elem) = parse_elems(types)?;
    let (d, a, b, c) = (args.regs()?, args.regs()?, args.regs()?, args.regs()?);
    let scales = match kind {
        Some(_) => {
            let scale_a = (args.operand()?, args.tuple()?);
            let scale_b = (args.operand()?, args.tuple()?);
            Some(Box::new([scale_a, scale_b]))
        }
        None => None,
    };
    Some(PtxInst::MmaSync { k: k.parse().ok()?, kind, a_elem, b_elem, d, a, b, c, scales })
}

fn parse_wgmma(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    match opcode {
        "wgmma.fence.sync.aligned" => return Some(PtxInst::WgmmaFence),
        "wgmma.commit_group.sync.aligned" => return Some(PtxInst::WgmmaCommit),
        "wgmma.wait_group.sync.aligned" => {
            return Some(PtxInst::WgmmaWait { pending: args.count()? });
        }
        _ => {}
    }
    let shape = opcode.strip_prefix("wgmma.mma_async.sync.aligned.m64n")?;
    let (n, rest) = shape.split_once('k')?;
    let (k, types) = rest.split_once(".f32.")?;
    let (a_elem, b_elem) = parse_elems(types)?;
    let acc = args.regs()?;
    let a = match args.left.next()? {
        Arg::Plain(Operand::Reg(desc)) => WgmmaA::Desc(desc),
        Arg::Tuple(regs) => WgmmaA::Regs(regs.into_iter().map(into_reg).collect::<Option<_>>()?),
        _ => return None,
    };
    Some(PtxInst::WgmmaMma {
        n: n.parse().ok()?,
        k: k.parse().ok()?,
        a_elem,
        b_elem,
        acc,
        a,
        b: args.reg()?,
        flags: args.rest()?,
    })
}

fn parse_tcgen05(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    let rest = opcode.strip_prefix("tcgen05.")?;
    match rest {
        "fence::before_thread_sync" => return Some(PtxInst::Tcgen05Fence { after_sync: false }),
        "fence::after_thread_sync" => return Some(PtxInst::Tcgen05Fence { after_sync: true }),
        "wait::ld.sync.aligned" => return Some(PtxInst::Tcgen05Wait { store: false }),
        "wait::st.sync.aligned" => return Some(PtxInst::Tcgen05Wait { store: true }),
        _ => {}
    }
    let parse_ld_st = |after: &str| -> Option<(Tcgen05LdShape, usize)> {
        let mut parts = after.split('.');
        let shape = Tcgen05LdShape::from_text(parts.next()?)?;
        let rep = parts.next()?.strip_prefix('x')?.parse::<usize>().ok()?;
        if parts.next()? != "b32" || parts.next().is_some() {
            return None;
        }
        if !rep.is_power_of_two() || rep > shape.max_rep() {
            return None;
        }
        Some((shape, rep))
    };
    if let Some(after) = rest.strip_prefix("ld.sync.aligned.") {
        let (shape, rep) = parse_ld_st(after)?;
        let dst = args.regs()?;
        if dst.len() != rep * shape.regs_per_rep() {
            return None;
        }
        return Some(PtxInst::Tcgen05Ld { shape, dst, addr: args.addr()? });
    }
    if let Some(after) = rest.strip_prefix("st.sync.aligned.") {
        let (shape, rep) = parse_ld_st(after)?;
        let addr = args.addr()?;
        let src = args.regs()?;
        if src.len() != rep * shape.regs_per_rep() {
            return None;
        }
        return Some(PtxInst::Tcgen05St { shape, addr, src });
    }
    let (name, modifiers) = rest.split_once(".cta_group::")?;
    let (group, modifiers) = modifiers.split_once('.').unwrap_or((modifiers, ""));
    let group = match group {
        "1" => 1,
        "2" => 2,
        _ => return None,
    };
    match name {
        "alloc" => Some(PtxInst::Tcgen05Alloc {
            group,
            dst: args.addr()?,
            columns: args.count()?,
        }),
        "relinquish_alloc_permit" => Some(PtxInst::Tcgen05Relinquish { group }),
        "dealloc" => Some(PtxInst::Tcgen05Dealloc {
            group,
            base: args.operand()?,
            columns: args.count()?,
        }),
        "commit" => Some(PtxInst::Tcgen05Commit {
            group,
            bar: args.addr()?,
            peers: if args.is_empty() { None } else { Some(args.operand()?) },
        }),
        "cp" => Some(PtxInst::Tcgen05Cp { group, dst: args.addr()?, src: args.reg()? }),
        "mma" => {
            let (kind_text, collector) = if let Some((head, tail)) = modifiers.split_once(".collector::") {
                let col_text = format!("collector::{tail}");
                (head, Some(Tcgen05Collector::from_text(&col_text)?))
            } else {
                (modifiers, None)
            };
            let kind = Tcgen05Kind::from_text(kind_text)?;
            let dst = args.addr()?;
            let a = args.tcgen05_a()?;
            if collector.is_some() && !matches!(a, Tcgen05A::Desc(_)) {
                return None;
            }
            let (b, idesc) = (args.reg()?, args.reg()?);
            let scales = if kind.is_block_scaled() {
                Some(Box::new([args.addr()?, args.addr()?]))
            } else {
                None
            };
            Some(PtxInst::Tcgen05Mma {
                group,
                kind,
                collector,
                dst,
                a,
                b,
                idesc,
                scales,
                accumulate: args.operand()?,
            })
        }
        _ => None,
    }
}

fn parse_mbarrier(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    let rest = opcode.strip_prefix("mbarrier.")?;
    let scope = if rest.contains(".cluster.") {
        Scope::Cluster
    } else if rest.contains(".cta.") {
        Scope::Cta
    } else {
        Scope::Plain
    };
    if rest == "inval.shared::cta.b64" {
        return Some(PtxInst::MbarInval { addr: args.addr()? });
    }
    if rest.starts_with("init.") {
        return Some(PtxInst::MbarInit { addr: args.addr()?, arrivals: args.operand()? });
    }
    if rest.starts_with("try_wait.") || rest.starts_with("test_wait.") {
        return Some(PtxInst::MbarTryWait {
            scope,
            pred: args.reg()?,
            addr: args.addr()?,
            parity: args.operand()?,
        });
    }
    let expects = rest.starts_with("arrive.expect_tx.");
    if !expects && !rest.starts_with("arrive.") {
        return None;
    }
    let relaxed = rest.contains(".relaxed.");
    args.discard()?;
    let addr = args.addr()?;
    let expect_tx = if expects { Some(args.operand()?) } else { None };
    Some(PtxInst::MbarArrive { scope, relaxed, addr, expect_tx })
}

fn parse_launch_control(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    let rest = opcode.strip_prefix("clusterlaunchcontrol.")?;
    if rest.starts_with("try_cancel.") {
        return Some(PtxInst::ClcTryCancel {
            cluster: rest.contains(".multicast::"),
            dst: args.addr()?,
            bar: args.addr()?,
        });
    }
    let query = rest.strip_prefix("query_cancel.")?;
    if query.starts_with("is_canceled.") {
        return Some(PtxInst::ClcIsCanceled { pred: args.reg()?, query: args.reg()? });
    }
    let axis = query.strip_prefix("get_first_ctaid::")?.split('.').next()?;
    let axis = Axis::ALL.into_iter().find(|a| a.suffix() == axis)?;
    Some(PtxInst::ClcFirstCtaid { axis, dst: args.reg()?, query: args.reg()? })
}

/// The instruction `opcode` names, taking its operands from `args`. Families read only the
/// modifiers that select operands; [`parse_op`] then holds the opcode to its exact printed form.
fn parse_inst(opcode: &str, args: &mut Args) -> Option<PtxInst> {
    if let Some(op) = ScalarOp::from_text(opcode) {
        // `mov.b32` / `mov.b64` also pack and unpack narrow registers.
        if matches!(op, ScalarOp::MovB32 | ScalarOp::MovB64) {
            let wide = matches!(op, ScalarOp::MovB64);
            match args.left.as_slice() {
                [Arg::Tuple(_), _] => {
                    let dst = args.regs()?;
                    if !matches!(dst.len(), 2 | 4) {
                        return None;
                    }
                    return Some(PtxInst::Unpack { wide, dst, src: args.reg()? });
                }
                [_, Arg::Tuple(_)] => {
                    let dst = args.reg()?;
                    let srcs = args.regs()?;
                    if !matches!(srcs.len(), 2 | 4) {
                        return None;
                    }
                    return Some(PtxInst::Pack { wide, dst, srcs });
                }
                _ => {}
            }
        }
        let dst = args.reg()?;
        let srcs = args.rest()?;
        return (srcs.len() == op.typing().inputs.len()).then_some(PtxInst::Scalar { op, dst, srcs });
    }
    let family = opcode.split(['.', ':']).next()?;
    match (family, opcode) {
        (_, "ld.acquire.gpu.global.u32") => Some(PtxInst::LoadAcquireU32 { dst: args.reg()?, addr: args.addr()? }),
        (_, "st.release.gpu.global.u32") => Some(PtxInst::StoreReleaseU32 { addr: args.addr()?, src: args.operand()? }),
        ("ld" | "st", _) => parse_memory(opcode, args),
        (_, "atom.relaxed.gpu.global.add.u32" | "atom.acq_rel.gpu.global.add.u32") => Some(PtxInst::AtomGlobalAddU32 {
            order: if opcode.contains(".acq_rel.") { MemOrder::AcqRel } else { MemOrder::Relaxed },
            dst: args.reg()?,
            addr: args.addr()?,
            src: args.operand()?,
        }),
        ("mma", _) => parse_mma_sync(opcode, args),
        ("wgmma", _) => parse_wgmma(opcode, args),
        ("tcgen05", _) => parse_tcgen05(opcode, args),
        ("mbarrier", _) => parse_mbarrier(opcode, args),
        ("clusterlaunchcontrol", _) => parse_launch_control(opcode, args),
        ("shfl", _) => {
            let mode = opcode.strip_prefix("shfl.sync.")?.strip_suffix(".b32")?;
            Some(PtxInst::Shfl {
                mode: ShflMode::from_text(mode)?,
                dst: args.reg()?,
                src: args.reg()?,
                lane: args.operand()?,
                limit: args.operand()?,
                mask: args.operand()?,
            })
        }
        ("ldmatrix", _) => Some(PtxInst::LdMatrix {
            trans: opcode.contains(".trans."),
            dst: args.regs()?,
            addr: args.addr()?,
        }),
        ("stmatrix", _) => Some(PtxInst::StMatrix {
            trans: opcode.contains(".trans."),
            addr: args.addr()?,
            src: args.regs()?,
        }),
        ("setmaxnreg", _) => Some(PtxInst::SetMaxNReg {
            raise: opcode.starts_with("setmaxnreg.inc."),
            count: args.count()?,
        }),
        (_, "atom.shared.add.u32") => Some(PtxInst::AtomSharedAddU32 {
            dst: args.reg()?,
            addr: args.addr()?,
            src: args.operand()?,
        }),
        (_, "atom.global.cas.b32" | "atom.global.cas.b64") => Some(PtxInst::AtomGlobalCas {
            ty: if opcode.ends_with("b64") { PtxType::B64 } else { PtxType::B32 },
            dst: args.reg()?,
            addr: args.addr()?,
            old: args.operand()?,
            new: args.operand()?,
        }),
        (_, "red.global.add.v2.f32") => {
            Some(PtxInst::RedGlobal { op: RedOp::AddF32, addr: args.addr()?, src: args.lanes(2)? })
        }
        (_, "red.global.add.v4.f32") => {
            Some(PtxInst::RedGlobal { op: RedOp::AddF32, addr: args.addr()?, src: args.lanes(4)? })
        }
        (_, "red.global.add.noftz.v2.bf16x2") => {
            Some(PtxInst::RedGlobal { op: RedOp::AddBf16x2, addr: args.addr()?, src: args.lanes(2)? })
        }
        (_, "red.global.add.noftz.v4.bf16x2") => {
            Some(PtxInst::RedGlobal { op: RedOp::AddBf16x2, addr: args.addr()?, src: args.lanes(4)? })
        }
        (_, "red.global.add.noftz.v2.f16x2") => {
            Some(PtxInst::RedGlobal { op: RedOp::AddF16x2, addr: args.addr()?, src: args.lanes(2)? })
        }
        (_, "red.global.add.noftz.v4.f16x2") => {
            Some(PtxInst::RedGlobal { op: RedOp::AddF16x2, addr: args.addr()?, src: args.lanes(4)? })
        }
        ("red", _) => {
            let op = RedOp::from_text(opcode.strip_prefix("red.global.")?)?;
            Some(PtxInst::RedGlobal { op, addr: args.addr()?, src: args.lanes(1)? })
        }
        (_, "vote.sync.ballot.b32") => Some(PtxInst::VoteBallot {
            dst: args.reg()?,
            pred: args.reg()?,
            mask: args.operand()?,
        }),
        (_, "elect.sync") => {
            let (dst, pred) = args.pair()?;
            Some(PtxInst::ElectSync { dst, pred, mask: args.operand()? })
        }
        (_, "bar.warp.sync") => Some(PtxInst::BarWarpSync { mask: args.operand()? }),
        (_, "bar.sync") => Some(PtxInst::BarSync {
            id: args.count()?,
            threads: if args.is_empty() { None } else { Some(args.count()?) },
            aligned: true,
        }),
        (_, "barrier.sync") => Some(PtxInst::BarSync {
            id: args.count()?,
            threads: if args.is_empty() { None } else { Some(args.count()?) },
            aligned: false,
        }),
        (_, "fence.proxy.async.global") => Some(PtxInst::GlobalProxyFence),
        (_, "fence.proxy.async.shared::cta") => Some(PtxInst::ProxyFence { cluster: false }),
        (_, "fence.proxy.async.shared::cluster") => Some(PtxInst::ProxyFence { cluster: true }),
        (_, "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster") => {
            Some(PtxInst::AsyncGenericFence { acquire: false })
        }
        (_, "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster") => {
            Some(PtxInst::AsyncGenericFence { acquire: true })
        }
        (_, "fence.mbarrier_init.release.cluster") => Some(PtxInst::MbarInitFence),
        (_, "mapa.shared::cluster.u64") => Some(PtxInst::MapaCluster {
            dst: args.reg()?,
            addr: args.operand()?,
            cta: args.operand()?,
            bits64: true,
        }),
        (_, "mapa.shared::cluster.u32") => Some(PtxInst::MapaCluster {
            dst: args.reg()?,
            addr: args.operand()?,
            cta: args.operand()?,
            bits64: false,
        }),
        (_, "barrier.cluster.arrive.release.aligned") => Some(PtxInst::ClusterArrive),
        (_, "barrier.cluster.wait.acquire.aligned") => Some(PtxInst::ClusterWait),
        (_, "cp.async.commit_group") => Some(PtxInst::CpAsyncCommit),
        (_, "cp.async.wait_group") => Some(PtxInst::CpAsyncWait { pending: args.count()? }),
        (_, "cp.async.mbarrier.arrive.shared::cta.b64") => {
            Some(PtxInst::CpAsyncMbarArrive { addr: args.addr()?, noinc: false })
        }
        (_, "cp.async.mbarrier.arrive.noinc.shared::cta.b64") => {
            Some(PtxInst::CpAsyncMbarArrive { addr: args.addr()?, noinc: true })
        }
        (_, "cp.async.cg.shared.global" | "cp.async.cg.shared::cta.global") => {
            let (dst, src) = (args.addr()?, args.addr()?);
            if args.count()? != 16 {
                return None;
            }
            let src_bytes = if args.is_empty() { None } else { Some(args.operand()?) };
            Some(PtxInst::CpAsync { dst, src, bytes: 16, cache_global: true, src_bytes })
        }
        (_, "cp.async.ca.shared.global" | "cp.async.ca.shared::cta.global") => {
            let (dst, src) = (args.addr()?, args.addr()?);
            let bytes = args.count()?;
            if !matches!(bytes, 4 | 8 | 16) {
                return None;
            }
            let src_bytes = if args.is_empty() { None } else { Some(args.operand()?) };
            Some(PtxInst::CpAsync { dst, src, bytes, cache_global: false, src_bytes })
        }
        ("cp", _) if opcode.starts_with("cp.reduce.async.bulk.tensor.") => {
            let Arg::Tile(map, coords) = args.left.next()? else {
                return None;
            };
            Some(PtxInst::TmaReduceAdd { map, coords, src: args.addr()? })
        }
        (_, "cp.async.bulk.commit_group") => Some(PtxInst::BulkCommit),
        (_, "cp.async.bulk.wait_group") => Some(PtxInst::BulkWait { pending: args.count()?, read: false }),
        (_, "cp.async.bulk.wait_group.read") => Some(PtxInst::BulkWait { pending: args.count()?, read: true }),
        (_, "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes") => {
            let (dst, src, bytes, bar) = (args.addr()?, args.addr()?, args.operand()?, args.addr()?);
            Some(PtxInst::BulkLoad { dst, src, bytes, bar, cluster: false })
        }
        (_, "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes") => {
            let (dst, src, bytes, bar) = (args.addr()?, args.addr()?, args.operand()?, args.addr()?);
            Some(PtxInst::BulkLoad { dst, src, bytes, bar, cluster: true })
        }
        ("cp", _) if opcode.starts_with("cp.async.bulk.tensor.") && opcode.contains(".global.shared::cta.") => {
            let Arg::Tile(map, coords) = args.left.next()? else {
                return None;
            };
            let src = args.addr()?;
            Some(PtxInst::TmaStore { map, coords, src })
        }
        ("cp", _) if opcode.starts_with("cp.async.bulk.tensor.") => {
            let dst = args.addr()?;
            let Arg::Tile(map, coords) = args.left.next()? else {
                return None;
            };
            let bar = args.addr()?;
            let peers = if opcode.contains(".multicast::cluster") { Some(args.operand()?) } else { None };
            let cta_group_2 = opcode.contains(".cta_group::2");
            let gather4 = opcode.contains(".tile::gather4");
            Some(PtxInst::TmaLoad { dst, map, coords, bar, peers, cta_group_2, gather4 })
        }
        (_, "griddepcontrol.wait") => Some(PtxInst::DependencyWait),
        (_, "griddepcontrol.launch_dependents") => Some(PtxInst::LaunchDependents),
        (_, "bra" | "bra.uni") => match args.operand()? {
            Operand::Symbol(target) => Some(PtxInst::Bra { target }),
            _ => None,
        },
        (_, "ret") => Some(PtxInst::Ret),
        _ => None,
    }
}

/// Parses one instruction with its guard, without the terminating `;`.
fn parse_op(text: &str) -> Result<PtxStmt, String> {
    let unknown = || format!("unknown PTX statement `{text}`");
    // The one statement whose operand is a string.
    if text == PtxInst::<Reg>::NoUnroll.opcode() {
        return Ok(PtxStmt::Op { guard: None, inst: PtxInst::NoUnroll });
    }
    let (guard, rest) = match text.strip_prefix('@') {
        Some(guarded) => {
            let (pred, rest) = guarded
                .split_once(char::is_whitespace)
                .ok_or_else(unknown)?;
            let (negated, pred) = match pred.strip_prefix('!') {
                Some(pred) => (true, pred),
                None => (false, pred),
            };
            let pred = parse_reg(pred).ok_or_else(unknown)?;
            (Some(Guard { pred, negated }), rest.trim())
        }
        None => (None, text),
    };
    let (opcode, operands) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    let args = split_operands(operands)
        .into_iter()
        .map(parse_arg)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(unknown)?;
    let mut args = Args { left: args.into_iter() };
    let inst = parse_inst(opcode, &mut args).ok_or_else(unknown)?;
    // `bra.uni` states a uniformity the executor checks for itself; it prints as `bra`.
    let exact = inst.opcode() == opcode || opcode == "bra.uni";
    if !exact || !args.is_empty() {
        return Err(unknown());
    }
    Ok(PtxStmt::Op { guard, inst })
}

/// A leading `label:`, with what follows it.
fn split_label(text: &str) -> Option<(&str, &str)> {
    let (name, rest) = text.split_once(':')?;
    (is_ident(name) && !rest.starts_with(':')).then_some((name, rest.trim_start()))
}

/// Parses emitter text, where one item may hold several labels and `;`-terminated instructions and
/// `//` comments, into statements. Any statement outside the typed vocabulary is an error.
pub fn parse_ptx_body<T: AsRef<str>>(items: &[T]) -> Result<Vec<PtxStmt>, String> {
    let mut stmts = Vec::with_capacity(items.len());
    for line in items.iter().flat_map(|item| item.as_ref().lines()) {
        let mut rest = line.split("//").next().unwrap_or("").trim();
        while !rest.is_empty() {
            if let Some((label, after)) = split_label(rest) {
                stmts.push(PtxStmt::Label(label.to_string()));
                rest = after;
                continue;
            }
            let (stmt, after) = rest
                .split_once(';')
                .ok_or_else(|| format!("unterminated PTX statement `{rest}`"))?;
            stmts.push(parse_op(stmt.trim())?);
            rest = after.trim_start();
        }
    }
    Ok(stmts)
}

/// A kernel body: its typed statements, or the first emitted statement that is not one, and the rings its engines
/// printed in it (`sync_check`), which `certify_kernel` checks against the kernel's ABI.
///
/// Emitters assemble text and convert it here; the defect travels with the kernel so that
/// `certify_kernel` reports it as the codegen defect it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxBody {
    statements: Result<Vec<PtxStmt>, String>,
    rings: Vec<crate::codegen::sync_check::Ring>,
    pub(super) samples: AuditSamples,
}

/// Logical tile ordering retained in the PTX module, including
/// standalone audit builds which have no template emitters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum TileOrder {
    Banded {
        peers: u32,
        copies: u32,
        reverse: bool,
        /// Scalar extent parameter, resident rows, copies per head, minimum band.
        band: Option<(&'static str, u32, u32, u32)>,
    },
    Plane(rime_schedule::tile_graph::SupportPlane),
    Linear { axis: rime_schedule::tile_graph::GridAxis, peers: u32, copies: u32, reverse: bool },
}

/// Launch cases supplied by an emitter in addition to the ABI sweeps.
/// Keep them with the audited body so cached certificates also agree on
/// which parts of the launch space they exercised.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub(super) struct AuditSamples {
    /// Header operand and the control field or external table this
    /// launch reads. Preserved with the optimized body and audit key.
    pub work: Option<(u8, rime_schedule::dynamic_work::WorkSource)>,
    /// Position of the scalar logical extent that controls strided
    /// row or token iteration, independent of any storage argument.
    pub extent_operand: Option<(usize, rime_schedule::tile_graph::GridAxis)>,
    pub tile_order: Option<TileOrder>,
    /// Blocks containing the boundaries of a cooperative fold.
    pub fold_blocks: Vec<u32>,
    /// Distinct roles on the innermost grid axis beyond its first.
    pub extra_x_roles: u32,
    /// Argument dimensions that give each persistent consumer a turn
    /// with a nonempty reduction. The ABI fixes any packed dimensions.
    pub turns: Vec<(u8, u8, u64)>,
    /// An extent that walks a ring past its first lap, in the units
    /// of a caller-supplied buffer dimension.
    pub walk: Option<WalkExtent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct WalkExtent {
    pub arg: u8,
    pub elements: u64,
    pub lengths: u8,
    pub keys: u32,
    pub spans: Option<u8>,
    pub bits: Option<u8>,
}

impl EmitPtx for PtxBody {
    fn position(&self) -> usize {
        self.statements.as_ref().map_or(0, Vec::len)
    }

    fn emit(&mut self, op: PtxStmt) {
        if let Ok(stmts) = &mut self.statements {
            stmts.push(op);
        }
    }
}

impl PtxBody {
    pub(crate) fn record_defect(&mut self, error: String) {
        if self.statements.is_ok() {
            self.statements = Err(error);
        }
    }

    /// A body refused for `defect`, which travels with the kernel as a parse defect does.
    pub(crate) fn refused(defect: String) -> Self {
        Self { statements: Err(defect), rings: Vec::new(), samples: AuditSamples::default() }
    }

    /// This body, holding the `rings` it was checked against.
    pub(crate) fn with_rings(self, rings: &[crate::codegen::sync_check::Ring]) -> Self {
        Self { rings: rings.to_vec(), ..self }
    }

    pub fn stmts(&self) -> Result<&[PtxStmt], String> {
        match &self.statements {
            Ok(stmts) => Ok(stmts),
            Err(defect) => Err(defect.clone()),
        }
    }

    /// The rings its engines printed in it.
    pub(crate) fn rings(&self) -> &[crate::codegen::sync_check::Ring] {
        &self.rings
    }
}

impl From<Vec<String>> for PtxBody {
    fn from(text: Vec<String>) -> Self {
        Self { statements: parse_ptx_body(&text), rings: Vec::new(), samples: AuditSamples::default() }
    }
}

impl From<Vec<PtxStmt>> for PtxBody {
    fn from(stmts: Vec<PtxStmt>) -> Self {
        Self { statements: Ok(stmts), rings: Vec::new(), samples: AuditSamples::default() }
    }
}
