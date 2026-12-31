//! What the operands and the result of each [`ScalarOp`] are, as nvgpu-lean's PTX checker types its spelling
//! (`#![forbid(unsafe_code)]`).
//!
//! `data/ptx_ops.json` is what `nvgpu-lean-ptx-ops` (`NV.PTX.ScalarTypes.project`) prints for the spellings of
//! [`ScalarOp::ALL`], from the bundle that `tools/ptx_ops.sh` names and that writes it again. Rime states none of this
//! itself: how many operands an operation reads, how wide they and its result are, which are signed, and what a
//! comparison asks all come from that file, so they are nvgpu-lean's checker's own (PTX ISA §9.7).

use std::collections::BTreeMap;
use std::sync::LazyLock;

use rime_facts::json::{self, JsonVal};

use crate::codegen::inst::ScalarOp;
use crate::codegen::semantics::Comparison;

/// What kind of value a type holds (`NV.PTX.Ty.basic`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Basic {
    Bits,
    Unsigned,
    Signed,
    Float,
    Pred,
    /// An alternate or packed format, held in bit-typed registers (`.bf16`, `.e4m3x2`).
    Format,
}

/// An operand's or a result's type: how wide it is (`NV.PTX.Ty.bits`) and what it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ty {
    pub bits: u32,
    pub basic: Basic,
}

impl Ty {
    /// The integers of `bits` bits, signed or not.
    pub const fn int(bits: u32, signed: bool) -> Self {
        Self { bits, basic: if signed { Basic::Signed } else { Basic::Unsigned } }
    }

    /// The least and the greatest number its bits are ([`Ty::integer`]).
    pub const fn integers(self) -> (i128, i128) {
        if matches!(self.basic, Basic::Signed) {
            (-(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1)
        } else {
            (0, (1 << self.bits) - 1)
        }
    }

    /// Whether its values are integers (`NV.PTX.Ty.isInt`).
    pub const fn is_int(self) -> bool {
        matches!(self.basic, Basic::Unsigned | Basic::Signed)
    }

    /// The number that the low `bits` of `raw` are: signed where this type is, else not.
    pub const fn integer(self, raw: u64) -> i128 {
        let shift = 128 - self.bits;
        let high = (raw as i128) << shift;
        if matches!(self.basic, Basic::Signed) { high >> shift } else { ((high as u128) >> shift) as i128 }
    }
}

/// What a comparison asks of its operands (`NV.PTX.CmpOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    /// That they are so ordered; never where either is no number.
    Ordered(Comparison),
    /// That they are so ordered, or that either is no number.
    Unordered(Comparison),
    /// That both are numbers.
    Numbers,
    /// That either is no number.
    NotNumbers,
}

impl Compare {
    fn named(name: &str) -> Option<Self> {
        use Comparison::{Eq, Ge, Gt, Le, Lt, Ne};
        Some(match name {
            "eq" => Self::Ordered(Eq),
            "ne" => Self::Ordered(Ne),
            "lt" | "lo" => Self::Ordered(Lt),
            "le" | "ls" => Self::Ordered(Le),
            "gt" | "hi" => Self::Ordered(Gt),
            "ge" | "hs" => Self::Ordered(Ge),
            "equ" => Self::Unordered(Eq),
            "neu" => Self::Unordered(Ne),
            "ltu" => Self::Unordered(Lt),
            "leu" => Self::Unordered(Le),
            "gtu" => Self::Unordered(Gt),
            "geu" => Self::Unordered(Ge),
            "num" => Self::Numbers,
            "nan" => Self::NotNumbers,
            _ => return None,
        })
    }
}

/// The types of one spelling's operands, in order, and of its result, and what it asks where it compares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Typing {
    pub inputs: Vec<Ty>,
    pub result: Ty,
    pub compare: Option<Compare>,
}

impl Typing {
    /// The order an integer comparison asks for, and the type it reads its operands as.
    pub fn int_order(&self) -> Option<(Comparison, Ty)> {
        match (self.compare?, *self.inputs.first()?) {
            (Compare::Ordered(order), ty) if ty.is_int() => Some((order, ty)),
            _ => None,
        }
    }
}

impl ScalarOp {
    /// How nvgpu-lean's PTX checker types this spelling.
    pub fn typing(self) -> &'static Typing {
        // `ScalarOp::ALL` holds the variants in the order they are declared, so a variant's discriminant is its place.
        &TYPINGS[self as usize]
    }
}

/// `nvgpu-lean-ptx-ops` of [`ScalarOp::ALL`]'s spellings, by their places there.
static TYPINGS: LazyLock<Vec<Typing>> = LazyLock::new(|| {
    read(include_str!("../../data/ptx_ops.json")).unwrap_or_else(|why| panic!("data/ptx_ops.json: {why}"))
});

/// The typing of each of [`ScalarOp::ALL`] in `text`, by its place there: of each exactly once, typed.
fn read(text: &str) -> Result<Vec<Typing>, String> {
    let root = json::parse(text).map_err(|why| why.to_string())?;
    let mut by_spelling = BTreeMap::new();
    for row in root.as_arr().ok_or("not an array")? {
        let row = row.as_obj().ok_or("an entry that is no object")?;
        let opcode = row.get("opcode").and_then(JsonVal::as_str).ok_or("an entry with no opcode")?;
        if let Some(why) = row.get("unsupported").and_then(JsonVal::as_str) {
            return Err(format!("nvgpu-lean types no `{opcode}`: {why}"));
        }
        let typed = |field: &str, of: &JsonVal| ty(of).ok_or_else(|| format!("`{opcode}`'s {field} is no type: {of:?}"));
        let inputs = row.get("inputs").and_then(JsonVal::as_arr).ok_or_else(|| format!("`{opcode}` has no inputs"))?;
        let compare = match row.get("compare") {
            None | Some(JsonVal::Null) => None,
            Some(name) => Some(
                name.as_str().and_then(Compare::named).ok_or_else(|| format!("`{opcode}` compares by {name:?}"))?,
            ),
        };
        let typing = Typing {
            inputs: inputs.iter().map(|input| typed("input", input)).collect::<Result<_, _>>()?,
            result: typed("result", row.get("result").unwrap_or(&JsonVal::Null))?,
            compare,
        };
        if by_spelling.insert(opcode, typing).is_some() {
            return Err(format!("`{opcode}` is typed twice"));
        }
    }
    let typings = ScalarOp::ALL
        .iter()
        .map(|op| by_spelling.remove(op.text()).ok_or_else(|| format!("nothing types `{}`", op.text())))
        .collect::<Result<Vec<_>, _>>()?;
    match by_spelling.keys().next() {
        Some(stale) => Err(format!("`{stale}` is typed, which no ScalarOp spells")),
        None => Ok(typings),
    }
}

/// A type as `nvgpu-lean-ptx-ops` prints it: `{"type", "bits", "basic"}`.
fn ty(of: &JsonVal) -> Option<Ty> {
    let of = of.as_obj()?;
    let bits = of.get("bits")?.as_f64()?;
    let basic = match of.get("basic")?.as_str()? {
        "bits" => Basic::Bits,
        "unsigned" => Basic::Unsigned,
        "signed" => Basic::Signed,
        "float" => Basic::Float,
        "pred" => Basic::Pred,
        "format" => Basic::Format,
        _ => return None,
    };
    // A register of the machine is 64 bits (`machine::values::Val`).
    ((1.0..=64.0).contains(&bits) && bits.fract() == 0.0).then_some(Ty { bits: bits as u32, basic })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation Rime emits is one nvgpu-lean's checker types, and what Rime parses of a statement of it is that
    /// many operands.
    #[test]
    fn every_scalar_op_is_typed_by_nvgpu_lean() {
        for &op in ScalarOp::ALL {
            let typing = op.typing();
            assert!(!typing.inputs.is_empty() && typing.inputs.len() <= 3, "{op:?}: {typing:?}");
            let operands: Vec<String> = (0..typing.inputs.len()).map(|nth| format!("%r{nth}")).collect();
            let text = format!("{} %d, {};", op.text(), operands.join(", "));
            let stmts = crate::codegen::inst::parse_ptx_body(&[&text]).unwrap_or_else(|why| panic!("{op:?}: {why}"));
            assert!(
                stmts.iter().any(|stmt| matches!(
                    stmt,
                    crate::codegen::inst::PtxStmt::Op { inst: crate::codegen::inst::PtxInst::Scalar { op: parsed, .. }, .. }
                        if *parsed == op
                )),
                "{op:?} with {} operands parses to {stmts:?}",
                typing.inputs.len()
            );
        }
    }

    /// The number a register's bits are, read as each integer type, at the ends of their ranges.
    #[test]
    fn integers_read_their_low_bits() {
        for (ty, raw, number) in [
            (Ty::int(32, false), u64::MAX, i128::from(u32::MAX)),
            (Ty::int(32, true), 0xffff_ffff, -1),
            (Ty::int(32, true), 0x1_7fff_ffff, i128::from(i32::MAX)),
            (Ty::int(64, true), 1 << 63, i128::from(i64::MIN)),
            (Ty::int(64, false), u64::MAX, i128::from(u64::MAX)),
            (Ty::int(16, false), 0x1_8001, 0x8001),
        ] {
            assert_eq!(ty.integer(raw), number, "{ty:?} {raw:#x}");
            let (least, most) = ty.integers();
            assert!((least..=most).contains(&number), "{ty:?}");
        }
    }

    /// A file that types a spelling no operation has, leaves one out, or does not type one is not read.
    #[test]
    fn a_stale_typing_is_refused() {
        let row = |op: ScalarOp| {
            let typing = op.typing();
            let ty = |ty: &Ty| format!(r#"{{"type": "t", "bits": {}, "basic": "{}"}}"#, ty.bits, basic(ty.basic));
            let inputs: Vec<String> = typing.inputs.iter().map(ty).collect();
            format!(r#"{{"opcode": "{}", "inputs": [{}], "result": {}, "compare": null}}"#, op.text(), inputs.join(", "), ty(&typing.result))
        };
        let all: Vec<String> = ScalarOp::ALL.iter().map(|op| row(*op)).collect();
        assert!(read(&format!("[{}]", all.join(", "))).is_ok());
        assert!(read(&format!("[{}]", all[1..].join(", "))).unwrap_err().contains("nothing types"));
        let extra = r#"{"opcode": "add.s16", "inputs": [], "result": {"type": "s16", "bits": 16, "basic": "signed"}}"#;
        assert!(read(&format!("[{}, {extra}]", all.join(", "))).unwrap_err().contains("no ScalarOp spells"));
        let unsupported = format!(r#"{{"opcode": "{}", "unsupported": "why"}}"#, ScalarOp::ALL[0].text());
        assert!(read(&format!("[{unsupported}, {}]", all[1..].join(", "))).unwrap_err().contains("types no"));
    }

    fn basic(basic: Basic) -> &'static str {
        match basic {
            Basic::Bits => "bits",
            Basic::Unsigned => "unsigned",
            Basic::Signed => "signed",
            Basic::Float => "float",
            Basic::Pred => "pred",
            Basic::Format => "format",
        }
    }
}
