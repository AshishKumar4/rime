//! Single closed compile-time schema for Rime's native typed relational e-graph (`rime-algebra`).
//!
//! Single source of truth for all:
//! - 9 sorts (4 EQ-sorts: `Term`, `Token`, `Affine`, `Chunk`; 5 value sorts: `I64`, `F64`, `Str`,
//!   `I64Vec`, `TermVec`),
//! - 67 closed constructors (`CtorId`: 66 extractable + 1 search/proof-only `FormOf`),
//! - 51 `:merge old` functions (`FuncId`: 25 term + 21 derive + 5 scan),
//! - 63 finite relations (`RelId`: 14 term + 48 derive + 1 scan),
//! - 9 pure partial primitives (`PrimId`: `+`, `-`, `max`, `<=`, `vec-empty`, `vec-of`,
//!   `vec-length`, `vec-get`, `vec-remove`).
//!
//! Each symbol table derives its enum discriminants, count, `ALL_*` table, signature metadata,
//! and name lookup from one declaration per symbol so order or name drift is structurally
//! impossible.

use crate::validate::{
    CheckedOp, binary_prim_str, compare_prim_str, parse_binary_prim, parse_compare_prim,
    parse_reduce_prim, parse_shaped_prim, parse_unary_prim, reduce_prim_str, shaped_prim_str,
    unary_prim_str,
};

/// Closed value and equivalence-class sort system of Dew's algebra languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Sort {
    // Equivalence-class sorts (backed by sort-typed dense u32 union-finds).
    Term = 0,
    Token = 1,
    Affine = 2,
    Chunk = 3,
    // Value / container sorts.
    I64 = 4,
    F64 = 5,
    Str = 6,
    I64Vec = 7,
    TermVec = 8,
}

impl Sort {
    #[inline]
    pub const fn is_eq_sort(self) -> bool {
        matches!(self, Self::Term | Self::Token | Self::Affine | Self::Chunk)
    }

    #[inline]
    pub const fn is_vec_sort(self) -> bool {
        matches!(self, Self::I64Vec | Self::TermVec)
    }

    #[inline]
    pub const fn eq_sort_index(self) -> Option<usize> {
        match self {
            Self::Term => Some(0),
            Self::Token => Some(1),
            Self::Affine => Some(2),
            Self::Chunk => Some(3),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Term => "Term",
            Self::Token => "Token",
            Self::Affine => "Affine",
            Self::Chunk => "Chunk",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Str => "String",
            Self::I64Vec => "I64Vec",
            Self::TermVec => "TermVec",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Term" => Some(Self::Term),
            "Token" => Some(Self::Token),
            "Affine" => Some(Self::Affine),
            "Chunk" => Some(Self::Chunk),
            "i64" | "int" => Some(Self::I64),
            "f64" | "float" => Some(Self::F64),
            "String" | "str" => Some(Self::Str),
            "I64Vec" => Some(Self::I64Vec),
            "TermVec" => Some(Self::TermVec),
            _ => None,
        }
    }
}

/// Static signature + extraction metadata for one constructor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtorSig {
    pub name: &'static str,
    pub args: &'static [Sort],
    pub ret: Sort,
    pub default_cost: u64,
    pub extractable: bool,
}

/// Static signature for one `:merge old` function table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncSig {
    pub name: &'static str,
    pub args: &'static [Sort],
    pub ret: Sort,
}

/// Static signature for one finite relation table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelSig {
    pub name: &'static str,
    pub args: &'static [Sort],
}

macro_rules! define_ctors {
    ( $( $variant:ident => ($name:literal, [$($arg:expr),* $(,)?], $ret:expr, $cost:expr, $extractable:expr) ),* $(,)? ) => {
        /// All closed e-graph constructors (`66` extractable + `FormOf` search/proof-only).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum CtorId {
            $( $variant ),*
        }

        pub const CTOR_COUNT: usize = [ $( CtorId::$variant ),* ].len();
        pub const ALL_CTORS: [CtorId; CTOR_COUNT] = [ $( CtorId::$variant ),* ];

        const CTOR_SIGS: [CtorSig; CTOR_COUNT] = [
            $(
                CtorSig {
                    name: $name,
                    args: &[$($arg),*],
                    ret: $ret,
                    default_cost: $cost,
                    extractable: $extractable,
                }
            ),*
        ];

        pub const EXTRACTABLE_CTOR_COUNT: usize = {
            let mut count = 0usize;
            let mut i = 0usize;
            while i < CTOR_COUNT {
                if CTOR_SIGS[i].extractable {
                    count += 1;
                }
                i += 1;
            }
            count
        };

        impl CtorId {
            #[inline]
            pub const fn sig(self) -> &'static CtorSig {
                &CTOR_SIGS[self as usize]
            }

            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $( $name => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

macro_rules! define_funcs {
    ( $( $variant:ident => ($name:literal, [$($arg:expr),* $(,)?], $ret:expr) ),* $(,)? ) => {
        /// All closed `:merge old` function tables (`25` term + `21` derive + `5` scan).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum FuncId {
            $( $variant ),*
        }

        pub const FUNC_COUNT: usize = [ $( FuncId::$variant ),* ].len();
        pub const ALL_FUNCS: [FuncId; FUNC_COUNT] = [ $( FuncId::$variant ),* ];

        const FUNC_SIGS: [FuncSig; FUNC_COUNT] = [
            $( FuncSig { name: $name, args: &[$($arg),*], ret: $ret } ),*
        ];

        impl FuncId {
            #[inline]
            pub const fn sig(self) -> &'static FuncSig {
                &FUNC_SIGS[self as usize]
            }

            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $( $name => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

macro_rules! define_rels {
    ( $( $variant:ident => ($name:literal, [$($arg:expr),* $(,)?]) ),* $(,)? ) => {
        /// All closed finite relation tables (`14` term + `48` derive + `1` scan).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum RelId {
            $( $variant ),*
        }

        pub const REL_COUNT: usize = [ $( RelId::$variant ),* ].len();
        pub const ALL_RELS: [RelId; REL_COUNT] = [ $( RelId::$variant ),* ];

        const REL_SIGS: [RelSig; REL_COUNT] = [
            $( RelSig { name: $name, args: &[$($arg),*] } ),*
        ];

        impl RelId {
            #[inline]
            pub const fn sig(self) -> &'static RelSig {
                &REL_SIGS[self as usize]
            }

            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $( $name => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

macro_rules! define_prims {
    ( $( $variant:ident => $name:literal ),* $(,)? ) => {
        /// All 9 built-in partial primitive operations (`<=` is a predicate, never a Boolean value).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum PrimId {
            $( $variant ),*
        }

        impl PrimId {
            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $( $name => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

define_ctors! {
    // Term language (17 extractable)
    TermLeaf => ("TermLeaf", [Sort::I64], Sort::Term, 1, true),
    TermLiteral => ("TermLiteral", [Sort::I64], Sort::Term, 1, true),
    TermBinary => ("TermBinary", [Sort::Term, Sort::Str, Sort::Term, Sort::I64], Sort::Term, 1, true),
    TermCompare => ("TermCompare", [Sort::Term, Sort::Str, Sort::Term, Sort::I64], Sort::Term, 1, true),
    TermUnary => ("TermUnary", [Sort::Term, Sort::Str, Sort::I64], Sort::Term, 1, true),
    TermSelect => ("TermSelect", [Sort::Term, Sort::Term, Sort::Term], Sort::Term, 1, true),
    TermClamp => ("TermClamp", [Sort::Term, Sort::Term, Sort::Term], Sort::Term, 1, true),
    TermConvert => ("TermConvert", [Sort::Term, Sort::I64], Sort::Term, 1, true),
    TermShaped => ("TermShaped", [Sort::Term, Sort::Str, Sort::I64], Sort::Term, 1, true),
    TermReduce => ("TermReduce", [Sort::Term, Sort::Str, Sort::I64Vec, Sort::I64], Sort::Term, 1, true),
    TermDot => ("TermDot", [Sort::Term, Sort::Term, Sort::I64], Sort::Term, 1, true),
    TermState => ("TermState", [Sort::I64, Sort::I64], Sort::Term, 1, true),
    TermHeld => ("TermHeld", [Sort::Term, Sort::I64], Sort::Term, 1, true),
    TermStepped => ("TermStepped", [Sort::Term], Sort::Term, 1, true),
    TermMerged => ("TermMerged", [Sort::Term], Sort::Term, 1, true),
    TermFinished => ("TermFinished", [Sort::Term], Sort::Term, 1, true),
    TermBundle => ("TermBundle", [Sort::TermVec], Sort::Term, 1, true),
    // Token language (15 extractable)
    TokenState => ("TokenState", [], Sort::Token, 1, true),
    TokenSecond => ("TokenSecond", [], Sort::Token, 1, true),
    TokenPair => ("TokenPair", [Sort::Token, Sort::Token], Sort::Token, 1, true),
    TokenValue => ("TokenValue", [Sort::I64], Sort::Token, 1, true),
    TokenLiteral => ("TokenLiteral", [Sort::F64], Sort::Token, 1, true),
    TokenZero => ("TokenZero", [], Sort::Token, 1, true),
    TokenScalar => ("TokenScalar", [Sort::Token], Sort::Token, 1, true),
    TokenColumn => ("TokenColumn", [Sort::Token], Sort::Token, 1, true),
    TokenRow => ("TokenRow", [Sort::Token], Sort::Token, 1, true),
    TokenTimes => ("TokenTimes", [Sort::Token, Sort::Token], Sort::Token, 1, true),
    TokenPlus => ("TokenPlus", [Sort::Token, Sort::Token], Sort::Token, 1, true),
    TokenRead => ("TokenRead", [Sort::Token, Sort::Token], Sort::Token, 1, true),
    TokenApplied => ("TokenApplied", [Sort::Token, Sort::Token], Sort::Token, 1, true),
    TokenExp => ("TokenExp", [Sort::Token], Sort::Token, 1, true),
    TokenExp2 => ("TokenExp2", [Sort::Token], Sort::Token, 1, true),
    // Affine language (8 extractable + 1 non-extractable FormOf)
    AffineDecayed => ("AffineDecayed", [Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token], Sort::Affine, 1, true),
    AffineDecayedAcross => ("AffineDecayedAcross", [Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token], Sort::Affine, 1, true),
    AffineCorrected => ("AffineCorrected", [Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token], Sort::Affine, 1, true),
    AffineErasedBefore => ("AffineErasedBefore", [Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token, Sort::Token], Sort::Affine, 3, true),
    AffineCorrectedBefore => ("AffineCorrectedBefore", [Sort::I64, Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token], Sort::Affine, 2, true),
    AffineCoupled => ("AffineCoupled", [Sort::I64, Sort::Token, Sort::Token, Sort::Token, Sort::Token, Sort::Token, Sort::Token], Sort::Affine, 1, true),
    AffineReadout => ("AffineReadout", [Sort::Token, Sort::Token], Sort::Affine, 1, true),
    AffineApplied => ("AffineApplied", [Sort::Token, Sort::Token], Sort::Affine, 1, true),
    FormOf => ("form_of", [Sort::Token], Sort::Affine, 1u64 << 40, false),
    // Chunk language (26 extractable)
    ChunkToken => ("ChunkToken", [Sort::Str], Sort::Chunk, 1, true),
    ChunkEntering => ("ChunkEntering", [], Sort::Chunk, 1, true),
    ChunkPrefix => ("ChunkPrefix", [], Sort::Chunk, 1, true),
    ChunkDecay => ("ChunkDecay", [Sort::Str, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkAcrossPrefix => ("ChunkAcrossPrefix", [], Sort::Chunk, 1, true),
    ChunkAcross => ("ChunkAcross", [Sort::Str, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkLoop => ("ChunkLoop", [Sort::Chunk], Sort::Chunk, 1, true),
    ChunkPlain => ("ChunkPlain", [Sort::Chunk], Sort::Chunk, 1, true),
    ChunkPair => ("ChunkPair", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkOutputs => ("ChunkOutputs", [Sort::Chunk], Sort::Chunk, 1, true),
    ChunkState => ("ChunkState", [Sort::Chunk], Sort::Chunk, 1, true),
    ChunkGram => ("ChunkGram", [Sort::Chunk, Sort::Chunk, Sort::I64, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkRows => ("ChunkRows", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkTimes => ("ChunkTimes", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkMatmul => ("ChunkMatmul", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkPlus => ("ChunkPlus", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkMinus => ("ChunkMinus", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkSpread => ("ChunkSpread", [Sort::Chunk, Sort::Chunk, Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkWeighed => ("ChunkWeighed", [Sort::Chunk, Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkColumns => ("ChunkColumns", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkApplied => ("ChunkApplied", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkDecayed => ("ChunkDecayed", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkWritten => ("ChunkWritten", [Sort::Chunk, Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkSolve => ("ChunkSolve", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
    ChunkDoubled => ("ChunkDoubled", [Sort::Chunk], Sort::Chunk, 1, true),
    ChunkSubstituted => ("ChunkSubstituted", [Sort::Chunk, Sort::Chunk], Sort::Chunk, 1, true),
}

impl CtorId {
    /// Whether this constructor carries its primitive/monoid symbol at e-graph arg index 1, which
    /// is lifted into the closed `CheckedOp` enum in `validate::kernel::CheckedDag`.
    #[inline]
    pub const fn has_embedded_prim(self) -> bool {
        matches!(
            self,
            Self::TermBinary
                | Self::TermCompare
                | Self::TermUnary
                | Self::TermShaped
                | Self::TermReduce
        )
    }

    /// Maps an extractable constructor (and its primitive/monoid symbol for the 5 prim-bearing
    /// term ops) to its closed Lean-proved [`CheckedOp`] (returns `None` for non-extractable
    /// `CtorId::FormOf` or an unrecognized primitive symbol).
    pub fn to_checked_op_with_prim(self, prim: Option<&str>) -> Option<CheckedOp> {
        match self {
            Self::TermLeaf => Some(CheckedOp::TermLeaf),
            Self::TermLiteral => Some(CheckedOp::TermLiteral),
            Self::TermBinary => prim.and_then(parse_binary_prim).map(CheckedOp::TermBinary),
            Self::TermCompare => prim.and_then(parse_compare_prim).map(CheckedOp::TermCompare),
            Self::TermUnary => prim.and_then(parse_unary_prim).map(CheckedOp::TermUnary),
            Self::TermSelect => Some(CheckedOp::TermSelect),
            Self::TermClamp => Some(CheckedOp::TermClamp),
            Self::TermConvert => Some(CheckedOp::TermConvert),
            Self::TermShaped => prim.and_then(parse_shaped_prim).map(CheckedOp::TermShaped),
            Self::TermReduce => prim.and_then(parse_reduce_prim).map(CheckedOp::TermReduce),
            Self::TermDot => Some(CheckedOp::TermDot),
            Self::TermState => Some(CheckedOp::TermState),
            Self::TermHeld => Some(CheckedOp::TermHeld),
            Self::TermStepped => Some(CheckedOp::TermStepped),
            Self::TermMerged => Some(CheckedOp::TermMerged),
            Self::TermFinished => Some(CheckedOp::TermFinished),
            Self::TermBundle => Some(CheckedOp::TermBundle),
            Self::TokenState => Some(CheckedOp::TokenState),
            Self::TokenSecond => Some(CheckedOp::TokenSecond),
            Self::TokenPair => Some(CheckedOp::TokenPair),
            Self::TokenValue => Some(CheckedOp::TokenValue),
            Self::TokenLiteral => Some(CheckedOp::TokenLiteral),
            Self::TokenZero => Some(CheckedOp::TokenZero),
            Self::TokenScalar => Some(CheckedOp::TokenScalar),
            Self::TokenColumn => Some(CheckedOp::TokenColumn),
            Self::TokenRow => Some(CheckedOp::TokenRow),
            Self::TokenTimes => Some(CheckedOp::TokenTimes),
            Self::TokenPlus => Some(CheckedOp::TokenPlus),
            Self::TokenRead => Some(CheckedOp::TokenRead),
            Self::TokenApplied => Some(CheckedOp::TokenApplied),
            Self::TokenExp => Some(CheckedOp::TokenExp),
            Self::TokenExp2 => Some(CheckedOp::TokenExp2),
            Self::AffineDecayed => Some(CheckedOp::AffineDecayed),
            Self::AffineDecayedAcross => Some(CheckedOp::AffineDecayedAcross),
            Self::AffineCorrected => Some(CheckedOp::AffineCorrected),
            Self::AffineErasedBefore => Some(CheckedOp::AffineErasedBefore),
            Self::AffineCorrectedBefore => Some(CheckedOp::AffineCorrectedBefore),
            Self::AffineCoupled => Some(CheckedOp::AffineCoupled),
            Self::AffineReadout => Some(CheckedOp::AffineReadout),
            Self::AffineApplied => Some(CheckedOp::AffineApplied),
            Self::FormOf => None,
            Self::ChunkToken => Some(CheckedOp::ChunkToken),
            Self::ChunkEntering => Some(CheckedOp::ChunkEntering),
            Self::ChunkPrefix => Some(CheckedOp::ChunkPrefix),
            Self::ChunkDecay => Some(CheckedOp::ChunkDecay),
            Self::ChunkAcrossPrefix => Some(CheckedOp::ChunkAcrossPrefix),
            Self::ChunkAcross => Some(CheckedOp::ChunkAcross),
            Self::ChunkLoop => Some(CheckedOp::ChunkLoop),
            Self::ChunkPlain => Some(CheckedOp::ChunkPlain),
            Self::ChunkPair => Some(CheckedOp::ChunkPair),
            Self::ChunkOutputs => Some(CheckedOp::ChunkOutputs),
            Self::ChunkState => Some(CheckedOp::ChunkState),
            Self::ChunkGram => Some(CheckedOp::ChunkGram),
            Self::ChunkRows => Some(CheckedOp::ChunkRows),
            Self::ChunkTimes => Some(CheckedOp::ChunkTimes),
            Self::ChunkMatmul => Some(CheckedOp::ChunkMatmul),
            Self::ChunkPlus => Some(CheckedOp::ChunkPlus),
            Self::ChunkMinus => Some(CheckedOp::ChunkMinus),
            Self::ChunkSpread => Some(CheckedOp::ChunkSpread),
            Self::ChunkWeighed => Some(CheckedOp::ChunkWeighed),
            Self::ChunkColumns => Some(CheckedOp::ChunkColumns),
            Self::ChunkApplied => Some(CheckedOp::ChunkApplied),
            Self::ChunkDecayed => Some(CheckedOp::ChunkDecayed),
            Self::ChunkWritten => Some(CheckedOp::ChunkWritten),
            Self::ChunkSolve => Some(CheckedOp::ChunkSolve),
            Self::ChunkDoubled => Some(CheckedOp::ChunkDoubled),
            Self::ChunkSubstituted => Some(CheckedOp::ChunkSubstituted),
        }
    }

    /// Maps a closed [`CheckedOp`] back to its [`CtorId`] and optional embedded primitive/monoid
    /// string (returns `None` for atoms and vectors).
    #[inline]
    pub const fn from_checked_op(op: CheckedOp) -> Option<(Self, Option<&'static str>)> {
        match op {
            CheckedOp::TermLeaf => Some((Self::TermLeaf, None)),
            CheckedOp::TermLiteral => Some((Self::TermLiteral, None)),
            CheckedOp::TermBinary(p) => Some((Self::TermBinary, Some(binary_prim_str(p)))),
            CheckedOp::TermCompare(p) => Some((Self::TermCompare, Some(compare_prim_str(p)))),
            CheckedOp::TermUnary(p) => Some((Self::TermUnary, Some(unary_prim_str(p)))),
            CheckedOp::TermSelect => Some((Self::TermSelect, None)),
            CheckedOp::TermClamp => Some((Self::TermClamp, None)),
            CheckedOp::TermConvert => Some((Self::TermConvert, None)),
            CheckedOp::TermShaped(p) => Some((Self::TermShaped, Some(shaped_prim_str(p)))),
            CheckedOp::TermReduce(p) => Some((Self::TermReduce, Some(reduce_prim_str(p)))),
            CheckedOp::TermDot => Some((Self::TermDot, None)),
            CheckedOp::TermState => Some((Self::TermState, None)),
            CheckedOp::TermHeld => Some((Self::TermHeld, None)),
            CheckedOp::TermStepped => Some((Self::TermStepped, None)),
            CheckedOp::TermMerged => Some((Self::TermMerged, None)),
            CheckedOp::TermFinished => Some((Self::TermFinished, None)),
            CheckedOp::TermBundle => Some((Self::TermBundle, None)),
            CheckedOp::TokenState => Some((Self::TokenState, None)),
            CheckedOp::TokenSecond => Some((Self::TokenSecond, None)),
            CheckedOp::TokenPair => Some((Self::TokenPair, None)),
            CheckedOp::TokenValue => Some((Self::TokenValue, None)),
            CheckedOp::TokenLiteral => Some((Self::TokenLiteral, None)),
            CheckedOp::TokenZero => Some((Self::TokenZero, None)),
            CheckedOp::TokenScalar => Some((Self::TokenScalar, None)),
            CheckedOp::TokenColumn => Some((Self::TokenColumn, None)),
            CheckedOp::TokenRow => Some((Self::TokenRow, None)),
            CheckedOp::TokenTimes => Some((Self::TokenTimes, None)),
            CheckedOp::TokenPlus => Some((Self::TokenPlus, None)),
            CheckedOp::TokenRead => Some((Self::TokenRead, None)),
            CheckedOp::TokenApplied => Some((Self::TokenApplied, None)),
            CheckedOp::TokenExp => Some((Self::TokenExp, None)),
            CheckedOp::TokenExp2 => Some((Self::TokenExp2, None)),
            CheckedOp::AffineDecayed => Some((Self::AffineDecayed, None)),
            CheckedOp::AffineDecayedAcross => Some((Self::AffineDecayedAcross, None)),
            CheckedOp::AffineCorrected => Some((Self::AffineCorrected, None)),
            CheckedOp::AffineErasedBefore => Some((Self::AffineErasedBefore, None)),
            CheckedOp::AffineCorrectedBefore => Some((Self::AffineCorrectedBefore, None)),
            CheckedOp::AffineCoupled => Some((Self::AffineCoupled, None)),
            CheckedOp::AffineReadout => Some((Self::AffineReadout, None)),
            CheckedOp::AffineApplied => Some((Self::AffineApplied, None)),
            CheckedOp::ChunkToken => Some((Self::ChunkToken, None)),
            CheckedOp::ChunkEntering => Some((Self::ChunkEntering, None)),
            CheckedOp::ChunkPrefix => Some((Self::ChunkPrefix, None)),
            CheckedOp::ChunkDecay => Some((Self::ChunkDecay, None)),
            CheckedOp::ChunkAcrossPrefix => Some((Self::ChunkAcrossPrefix, None)),
            CheckedOp::ChunkAcross => Some((Self::ChunkAcross, None)),
            CheckedOp::ChunkLoop => Some((Self::ChunkLoop, None)),
            CheckedOp::ChunkPlain => Some((Self::ChunkPlain, None)),
            CheckedOp::ChunkPair => Some((Self::ChunkPair, None)),
            CheckedOp::ChunkOutputs => Some((Self::ChunkOutputs, None)),
            CheckedOp::ChunkState => Some((Self::ChunkState, None)),
            CheckedOp::ChunkGram => Some((Self::ChunkGram, None)),
            CheckedOp::ChunkRows => Some((Self::ChunkRows, None)),
            CheckedOp::ChunkTimes => Some((Self::ChunkTimes, None)),
            CheckedOp::ChunkMatmul => Some((Self::ChunkMatmul, None)),
            CheckedOp::ChunkPlus => Some((Self::ChunkPlus, None)),
            CheckedOp::ChunkMinus => Some((Self::ChunkMinus, None)),
            CheckedOp::ChunkSpread => Some((Self::ChunkSpread, None)),
            CheckedOp::ChunkWeighed => Some((Self::ChunkWeighed, None)),
            CheckedOp::ChunkColumns => Some((Self::ChunkColumns, None)),
            CheckedOp::ChunkApplied => Some((Self::ChunkApplied, None)),
            CheckedOp::ChunkDecayed => Some((Self::ChunkDecayed, None)),
            CheckedOp::ChunkWritten => Some((Self::ChunkWritten, None)),
            CheckedOp::ChunkSolve => Some((Self::ChunkSolve, None)),
            CheckedOp::ChunkDoubled => Some((Self::ChunkDoubled, None)),
            CheckedOp::ChunkSubstituted => Some((Self::ChunkSubstituted, None)),
            CheckedOp::IntLit(_)
            | CheckedOp::FloatLit(_)
            | CheckedOp::StrLit(_)
            | CheckedOp::VecEmpty
            | CheckedOp::VecOf => None,
        }
    }
}

define_funcs! {
    // Term & carry (25)
    Shape => ("shape", [Sort::Term], Sort::I64Vec),
    Dtype => ("dtype", [Sort::Term], Sort::Str),
    ParamDtype => ("param_dtype", [Sort::I64], Sort::Str),
    MatrixProduct => ("matrix_product", [Sort::I64], Sort::I64),
    Lifted => ("lifted", [Sort::I64Vec, Sort::I64], Sort::I64),
    SummedExtent => ("summed_extent", [Sort::I64, Sort::I64Vec, Sort::I64Vec], Sort::I64Vec),
    SummedAxes => ("summed_axes", [Sort::I64, Sort::I64Vec, Sort::I64Vec], Sort::I64Vec),
    SummedSum => ("summed_sum", [Sort::I64, Sort::I64Vec, Sort::I64Vec], Sort::I64),
    SummedSpread => ("summed_spread", [Sort::I64, Sort::I64Vec, Sort::I64Vec, Sort::I64], Sort::I64),
    SummedLaid => ("summed_laid", [Sort::I64, Sort::I64Vec, Sort::I64Vec, Sort::I64], Sort::I64),
    SummedLaidExtent => ("summed_laid_extent", [Sort::I64, Sort::I64Vec, Sort::I64Vec, Sort::I64], Sort::I64Vec),
    Stock => ("stock", [Sort::Str], Sort::I64),
    Log2Bound => ("log2_bound", [Sort::Term], Sort::I64),
    Log2Floor => ("log2_floor", [Sort::Term], Sort::I64),
    Least => ("least", [], Sort::I64),
    Narrowed => ("narrowed", [Sort::Term], Sort::I64),
    Reach => ("reach", [], Sort::I64),
    Log2Of => ("log2_of", [Sort::I64], Sort::I64),
    ModePower => ("mode_power", [Sort::I64], Sort::I64),
    ContractedLength => ("contracted_length", [Sort::Term], Sort::I64),
    SumLength => ("sum_length", [Sort::Term], Sort::I64),
    Reads => ("reads", [Sort::Term], Sort::I64),
    PlainOf => ("plain_of", [Sort::I64], Sort::I64),
    SwapOf => ("swap_of", [Sort::I64], Sort::I64),
    RimeRoot => ("rime_root", [Sort::Str], Sort::Term),
    // Derive & moments (21)
    Walked => ("walked", [Sort::Term], Sort::I64),
    Anchored => ("anchored", [Sort::Term], Sort::I64),
    Lifts => ("lifts", [Sort::I64Vec, Sort::I64Vec, Sort::I64], Sort::I64),
    Retype => ("retype", [Sort::I64], Sort::I64),
    LeastAnchor => ("least_anchor", [Sort::Term], Sort::I64),
    RescaledBy => ("rescaled_by", [Sort::Term], Sort::Term),
    Weighed => ("weighed", [Sort::Term], Sort::Term),
    Weighted => ("weighted", [Sort::Term], Sort::Term),
    Summand => ("summand", [Sort::Term], Sort::Term),
    MergeFactors => ("merge_factors", [Sort::Term], Sort::Term),
    MergeSecond => ("merge_second", [Sort::Term], Sort::Term),
    SummedTerms => ("summed_terms", [Sort::Term], Sort::Term),
    Slot => ("slot", [Sort::Term], Sort::I64),
    AtLeast => ("at_least", [Sort::Term], Sort::I64),
    FloorOf => ("floor_of", [Sort::Term], Sort::I64),
    Lagging => ("lagging", [Sort::Term], Sort::I64),
    ZeroOf => ("zero_of", [Sort::Term], Sort::I64),
    OneOf => ("one_of", [Sort::Term], Sort::I64),
    Filled => ("filled", [Sort::I64Vec], Sort::I64),
    Unreduced => ("unreduced", [Sort::I64Vec, Sort::I64], Sort::I64),
    CompGt => ("comp_gt", [], Sort::I64),
    // Scan Token/Chunk (5)
    RimeTokenRoot => ("rime_token_root", [Sort::Str], Sort::Affine),
    RowsOf => ("rows_of", [Sort::Chunk], Sort::I64),
    ColumnsOf => ("columns_of", [Sort::Chunk], Sort::I64),
    Stateful => ("stateful", [Sort::Chunk], Sort::I64),
    RimeChunkRoot => ("rime_chunk_root", [Sort::Str], Sort::Chunk),
}

define_rels! {
    // Term (14)
    SameDtype => ("same_dtype", [Sort::I64]),
    Along => ("along", [Sort::I64, Sort::I64]),
    ExactInt8Product => ("exact_int8_product", [Sort::Term]),
    Int8Values => ("int8_values", [Sort::Term]),
    ExactRoundtrip => ("exact_roundtrip", [Sort::Term, Sort::Term]),
    DyadicScale => ("dyadic_scale", [Sort::Term]),
    Matrix => ("matrix", [Sort::Term]),
    SummedDirect => ("summed_direct", [Sort::I64, Sort::I64Vec, Sort::I64Vec]),
    Plain => ("plain", [Sort::I64]),
    Unit => ("unit", [Sort::Term]),
    PositiveScale => ("positive_scale", [Sort::Term]),
    NormalScale => ("normal_scale", [Sort::Term]),
    CountingSum => ("counting_sum", [Sort::Term]),
    Positive => ("positive", [Sort::Term]),
    Nonzero => ("nonzero", [Sort::Term]),
    // Derive & moments (48)
    Keeps => ("keeps", [Sort::I64]),
    Lays => ("lays", [Sort::I64, Sort::I64, Sort::I64]),
    Reduces => ("reduces", [Sort::I64, Sort::I64, Sort::I64]),
    LeftOf => ("left_of", [Sort::I64, Sort::I64, Sort::I64]),
    RightOf => ("right_of", [Sort::I64, Sort::I64, Sort::I64]),
    ContractsLeft => ("contracts_left", [Sort::I64, Sort::I64]),
    ContractsRight => ("contracts_right", [Sort::I64, Sort::I64]),
    Local => ("local", [Sort::Term]),
    Unwalked => ("unwalked", [Sort::Term]),
    Summed => ("summed", [Sort::Term]),
    Peaked => ("peaked", [Sort::Term]),
    Anchor => ("anchor", [Sort::Term]),
    Scales => ("scales", [Sort::Term, Sort::Term, Sort::Str, Sort::I64, Sort::I64, Sort::I64]),
    Zero => ("zero", [Sort::Term]),
    LocalOf => ("local_of", [Sort::Term]),
    Prompt => ("prompt", [Sort::Term]),
    UnitArray => ("unit_array", [Sort::Term]),
    Boolean => ("boolean", [Sort::Term]),
    Nonnegative => ("nonnegative", [Sort::Term]),
    IsSquare => ("is_square", [Sort::I64]),
    InsertsAxis => ("inserts_axis", [Sort::I64, Sort::I64]),
    IdentityBroadcast => ("identity_broadcast", [Sort::I64]),
    PositiveGuard => ("positive_guard", [Sort::Term]),
    Indicator => ("indicator", [Sort::Term, Sort::Term]),
    Counts => ("counts", [Sort::Term, Sort::Term, Sort::I64]),
    MaskedCounts => ("masked_counts", [Sort::Term, Sort::Term, Sort::I64]),
    FirstSum => ("first_sum", [Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    MaskedFirstSum => ("masked_first_sum", [Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    SafeCount => ("safe_count", [Sort::Term, Sort::Term]),
    GuardedCount => ("guarded_count", [Sort::Term, Sort::Term]),
    CountLifted => ("count_lifted", [Sort::Term, Sort::Term, Sort::I64]),
    SafeCountLifted => ("safe_count_lifted", [Sort::Term, Sort::Term, Sort::I64]),
    GuardedCountLifted => ("guarded_count_lifted", [Sort::Term, Sort::Term, Sort::I64]),
    FirstLifted => ("first_lifted", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    MaskedFirstLifted => ("masked_first_lifted", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    MeanOf => ("mean_of", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    MaskedMeanOf => ("masked_mean_of", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    MeanLifted => ("mean_lifted", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    MaskedMeanLifted => ("masked_mean_lifted", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64]),
    Centered => ("centered", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    MaskedCentered => ("masked_centered", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    CenteredPair => ("centered_pair", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    MaskedCenteredPair => ("masked_centered_pair", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    WeightedCentral => ("weighted_central", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    MaskedWeightedCentral => ("masked_weighted_central", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    CentralMoment => ("central_moment", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    MaskedCentralMoment => ("masked_central_moment", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    MomentSecondOf => ("moment_second_of", [Sort::Term, Sort::Term, Sort::Term, Sort::Term, Sort::I64, Sort::I64]),
    // Scan (1)
    Free => ("free", [Sort::Token]),
    // Appended after v0.1.1 wire IDs to preserve existing RelId numbering.
    UnsignedNonneg => ("unsigned_nonneg", [Sort::Term]),
}

define_prims! {
    AddI64 => "+",
    SubI64 => "-",
    MaxI64 => "max",
    LeI64 => "<=",
    VecEmpty => "vec-empty",
    VecOf => "vec-of",
    VecLength => "vec-length",
    VecGet => "vec-get",
    VecRemove => "vec-remove",
}

/// Closed lookup across constructors, `:merge old` functions, finite relations, and primitives.
///
/// Maximum argument arity across all declared constructors, functions, and relations, derived
/// directly from `CTOR_SIGS`, `FUNC_SIGS`, and `REL_SIGS`.
pub const MAX_SCHEMA_ARITY: usize = {
    let mut max = 0usize;
    let mut i = 0usize;
    while i < CTOR_COUNT {
        if CTOR_SIGS[i].args.len() > max {
            max = CTOR_SIGS[i].args.len();
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < FUNC_COUNT {
        if FUNC_SIGS[j].args.len() > max {
            max = FUNC_SIGS[j].args.len();
        }
        j += 1;
    }
    let mut k = 0usize;
    while k < REL_COUNT {
        if REL_SIGS[k].args.len() > max {
            max = REL_SIGS[k].args.len();
        }
        k += 1;
    }
    max
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Symbol {
    Ctor(CtorId),
    Func(FuncId),
    Rel(RelId),
    Prim(PrimId),
}

impl Symbol {
    pub fn from_name(name: &str) -> Option<Self> {
        if let Some(c) = CtorId::from_name(name) {
            return Some(Self::Ctor(c));
        }
        if let Some(f) = FuncId::from_name(name) {
            return Some(Self::Func(f));
        }
        if let Some(r) = RelId::from_name(name) {
            return Some(Self::Rel(r));
        }
        PrimId::from_name(name).map(Self::Prim)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn schema_symbol_tables_are_bijective_and_disjoint() {
        let mut seen = HashSet::new();
        assert_eq!(CTOR_COUNT, 67);
        assert_eq!(EXTRACTABLE_CTOR_COUNT, 66);
        let mut max_arity = 0usize;
        for (idx, &ctor) in ALL_CTORS.iter().enumerate() {
            assert_eq!(ctor as usize, idx);
            max_arity = max_arity.max(ctor.sig().args.len());
            let name = ctor.sig().name;
            assert!(seen.insert(name), "duplicate symbol name {name}");
            assert_eq!(CtorId::from_name(name), Some(ctor));
            assert_eq!(Symbol::from_name(name), Some(Symbol::Ctor(ctor)));
        }
        assert_eq!(FUNC_COUNT, 51);
        for (idx, &func) in ALL_FUNCS.iter().enumerate() {
            assert_eq!(func as usize, idx);
            max_arity = max_arity.max(func.sig().args.len());
            let name = func.sig().name;
            assert!(seen.insert(name), "duplicate symbol name {name}");
            assert_eq!(FuncId::from_name(name), Some(func));
            assert_eq!(Symbol::from_name(name), Some(Symbol::Func(func)));
        }
        assert_eq!(REL_COUNT, 65);
        for (idx, &rel) in ALL_RELS.iter().enumerate() {
            assert_eq!(rel as usize, idx);
            max_arity = max_arity.max(rel.sig().args.len());
            let name = rel.sig().name;
            assert!(seen.insert(name), "duplicate symbol name {name}");
            assert_eq!(RelId::from_name(name), Some(rel));
            assert_eq!(Symbol::from_name(name), Some(Symbol::Rel(rel)));
        }
        assert_eq!(MAX_SCHEMA_ARITY, max_arity);
    }
}
