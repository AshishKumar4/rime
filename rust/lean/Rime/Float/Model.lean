module
public import Aeneas
public import Rime.Discriminant
public import Mathlib.Data.Int.Log
public import Mathlib.Data.Rat.Floor
@[expose] public section

/-!
# IEEE 754 binary floating point, as Rust's `f32` and `f64` compute it

A datum is its IEEE class (`IEEEFloat.repr`): its bit pattern, except that every NaN is the one quiet
NaN `qnan`. Every operation is defined from its exact result: a finite datum denotes a rational
(`toRat`), an exact rational result is rounded to the nearest datum with ties to even (`round`,
overflowing to infinity and underflowing to a signed zero), and infinities, signed zeros and NaN
follow IEEE 754-2019 §6 and §7.

Rust leaves a NaN result's sign and payload to each evaluation (RFC 3514). No operation modelled
here reads them (no `to_bits`, `is_sign_positive`, `copysign`), and each is a function of its
operands' classes, so the classes a program computes are the ones every execution of it computes:
a theorem about the model's data is a theorem about Rust's values, NaNs taken as one. Operations
whose result Rust leaves to each evaluation beyond that are not modelled, and the translation
(rust/lean/aeneas-ieee754.patch) does not map them: `max` and `min`, which may return either zero
of a `+0`/`-0` tie.

The assumption this model carries is that rustc, LLVM and the target implement binary32 and
binary64 arithmetic in round-to-nearest-even without flushing subnormals, as Rust documents for
every target Rime builds on.
-/

namespace Aeneas.Std

set_option linter.dupNamespace false

/-- An IEEE 754 binary interchange format: `e` exponent bits and `m` trailing significand bits. -/
structure FloatFormat where
  e : ℕ
  m : ℕ

abbrev binary32 : FloatFormat := ⟨8, 23⟩
abbrev binary64 : FloatFormat := ⟨11, 52⟩

namespace FloatFormat

variable (f : FloatFormat)

/-- The width of a datum in bits. -/
abbrev width : ℕ := f.e + f.m + 1

/-- The biased exponent of infinities and NaNs: all ones. -/
def top : ℕ := 2 ^ f.e - 1

/-- The exponent bias. -/
def bias : ℕ := 2 ^ (f.e - 1) - 1

/-- The exponent of the unit of a subnormal's (and the smallest normal binade's) significand. -/
def qmin : ℤ := 1 - (f.bias : ℤ) - f.m

end FloatFormat

/-- A datum of format `f`: its IEEE class, represented by its bit pattern, every NaN by `qnan`'s. -/
structure IEEEFloat (f : FloatFormat) where
  repr : BitVec f.width

abbrev F32 := IEEEFloat binary32
abbrev F64 := IEEEFloat binary64


namespace IEEEFloat

variable {f : FloatFormat}

/-- The biased exponent field. -/
def expField (x : IEEEFloat f) : ℕ := x.repr.toNat / 2 ^ f.m % 2 ^ f.e

/-- The trailing significand field. -/
def fracField (x : IEEEFloat f) : ℕ := x.repr.toNat % 2 ^ f.m

/-- The sign bit. -/
def sign (x : IEEEFloat f) : Bool := decide (2 ^ (f.e + f.m) ≤ x.repr.toNat)

def isNaN (x : IEEEFloat f) : Bool := x.expField == f.top && x.fracField != 0
def isInf (x : IEEEFloat f) : Bool := x.expField == f.top && x.fracField == 0
def isFinite (x : IEEEFloat f) : Bool := x.expField != f.top
def isZero (x : IEEEFloat f) : Bool := x.expField == 0 && x.fracField == 0

/-- The significand of a finite datum, its hidden bit included where it is normal. -/
def mant (x : IEEEFloat f) : ℕ := if x.expField = 0 then x.fracField else x.fracField + 2 ^ f.m

/-- The exponent of the unit of a finite datum's significand. -/
def expo (x : IEEEFloat f) : ℤ := (if x.expField = 0 then 1 else (x.expField : ℤ)) + f.qmin - 1

/-- The exact value of a finite datum; both zeros are `0`. -/
def toRat (x : IEEEFloat f) : ℚ := (if x.sign then -1 else 1) * (x.mant : ℚ) * (2 : ℚ) ^ x.expo

/-- The datum of sign `s`, biased exponent `e` and trailing significand `t`. -/
def ofFields (s : Bool) (e t : ℕ) : IEEEFloat f :=
  ⟨BitVec.ofNat _ ((if s then 2 ^ (f.e + f.m) else 0) + e % 2 ^ f.e * 2 ^ f.m + t % 2 ^ f.m)⟩

def zero (s : Bool) : IEEEFloat f := ofFields s 0 0

instance : Inhabited (IEEEFloat f) := ⟨zero false⟩
def inf (s : Bool) : IEEEFloat f := ofFields s f.top 0

/-- The quiet NaN, which stands for every NaN. -/
def qnan : IEEEFloat f := ofFields false f.top (2 ^ (f.m - 1))

/-- The class of a bit pattern: itself, or `qnan` where it is a NaN. -/
def ofRepr (b : BitVec f.width) : IEEEFloat f :=
  if (⟨b⟩ : IEEEFloat f).isNaN then qnan else ⟨b⟩

/-- `q` rounded to the nearest natural number, ties to even (`0 ≤ q`). -/
def rne (q : ℚ) : ℕ :=
  let n := ⌊q⌋₊
  if q - n < 1 / 2 then n else if 1 / 2 < q - n then n + 1 else if n % 2 = 0 then n else n + 1

/-- The exponent of the quantum of the binade holding the positive magnitude `a`, never below the
subnormals'. -/
def quantum (f : FloatFormat) (a : ℚ) : ℤ := max (Int.log 2 a - f.m) f.qmin

/-- The datum `±m · 2^q`, for a significand `m ≤ 2^(f.m+1)` rounded at quantum `q ≥ qmin`: a
significand carried to `2^(f.m+1)` renormalises, and a biased exponent reaching `top` overflows to
infinity. -/
def encode (s : Bool) (m : ℕ) (q : ℤ) : IEEEFloat f :=
  if m = 0 then zero s
  else
    let m' := if m = 2 ^ (f.m + 1) then 2 ^ f.m else m
    let q' := if m = 2 ^ (f.m + 1) then q + 1 else q
    if m' < 2 ^ f.m then ofFields s 0 m'
    else
      let e := q' - f.qmin + 1
      if (f.top : ℤ) ≤ e then inf s else ofFields s e.toNat (m' - 2 ^ f.m)

/-- The datum nearest the rational `q`, ties to even, overflowing to infinity and underflowing to
a zero of `q`'s sign; an exact `0` is `zero z`. -/
def round (q : ℚ) (z : Bool) : IEEEFloat f :=
  if q = 0 then zero z
  else
    let a := |q|
    let e := quantum f a
    encode (decide (q < 0)) (rne (a / 2 ^ e)) e

def neg (x : IEEEFloat f) : IEEEFloat f := if x.isNaN then x else ofFields (!x.sign) x.expField x.fracField
def abs (x : IEEEFloat f) : IEEEFloat f := if x.isNaN then x else ofFields false x.expField x.fracField

def add (x y : IEEEFloat f) : IEEEFloat f :=
  if x.isNaN || y.isNaN then qnan
  else if x.isInf then (if y.isInf && x.sign != y.sign then qnan else x)
  else if y.isInf then y
  else
    let r := x.toRat + y.toRat
    if r = 0 then zero (x.isZero && y.isZero && x.sign && y.sign) else round r false

def sub (x y : IEEEFloat f) : IEEEFloat f := add x (neg y)

def mul (x y : IEEEFloat f) : IEEEFloat f :=
  let s := x.sign != y.sign
  if x.isNaN || y.isNaN then qnan
  else if x.isInf || y.isInf then (if x.isZero || y.isZero then qnan else inf s)
  else
    let r := x.toRat * y.toRat
    if r = 0 then zero s else round r false

def div (x y : IEEEFloat f) : IEEEFloat f :=
  let s := x.sign != y.sign
  if x.isNaN || y.isNaN then qnan
  else if x.isInf then (if y.isInf then qnan else inf s)
  else if y.isInf then zero s
  else if y.isZero then (if x.isZero then qnan else inf s)
  else
    let r := x.toRat / y.toRat
    if r = 0 then zero s else round r false

/-- The quotient of a rational, truncated toward zero. -/
def truncRat (q : ℚ) : ℤ := if 0 ≤ q then ⌊q⌋ else ⌈q⌉

/-- Rust's `%`: `x - trunc(x / y) * y`, exact, with `x`'s sign where it is zero. -/
def rem (x y : IEEEFloat f) : IEEEFloat f :=
  if x.isNaN || y.isNaN || x.isInf || y.isZero then qnan
  else if y.isInf then x
  else
    let r := x.toRat - truncRat (x.toRat / y.toRat) * y.toRat
    if r = 0 then zero x.sign else round r false

/-- `x < y`, ordering data that are not NaN as extended reals (`-0 = +0`); false where either is
NaN. -/
def lt (x y : IEEEFloat f) : Bool :=
  if x.isNaN || y.isNaN then false
  else if x.isInf then x.sign && !(y.isInf && y.sign)
  else if y.isInf then !y.sign
  else decide (x.toRat < y.toRat)

def le (x y : IEEEFloat f) : Bool := !(x.isNaN || y.isNaN) && !(lt y x)

/-- IEEE equality: false where either is NaN, true between `+0` and `-0`. -/
def eq (x y : IEEEFloat f) : Bool := le x y && le y x

instance : LT (IEEEFloat f) := ⟨fun x y => x.lt y = true⟩
instance : LE (IEEEFloat f) := ⟨fun x y => x.le y = true⟩
instance (x y : IEEEFloat f) : Decidable (x < y) := inferInstanceAs (Decidable (x.lt y = true))
instance (x y : IEEEFloat f) : Decidable (x ≤ y) := inferInstanceAs (Decidable (x.le y = true))
instance : BEq (IEEEFloat f) := ⟨eq⟩

/-- `n as` a float of format `f`. -/
def ofInt (f : FloatFormat) (n : ℤ) : IEEEFloat f := round n false

def ofIScalar (f : FloatFormat) {ty : IScalarTy} (x : IScalar ty) : IEEEFloat f := ofInt f x.val
def ofUScalar (f : FloatFormat) {ty : UScalarTy} (x : UScalar ty) : IEEEFloat f := ofInt f x.val

/-- Rust's float-to-integer `as` into `[lo, hi]`: toward zero, saturating, NaN to zero. -/
def toIntSat (lo hi : ℤ) (x : IEEEFloat f) : ℤ :=
  if x.isNaN then 0
  else if x.isInf then (if x.sign then lo else hi)
  else Max.max lo (Min.min hi (truncRat x.toRat))

def toIScalar (ty : IScalarTy) (x : IEEEFloat f) : IScalar ty :=
  ⟨BitVec.ofInt _ (toIntSat (IScalar.min ty) (IScalar.max ty) x)⟩

def toUScalar (ty : UScalarTy) (x : IEEEFloat f) : UScalar ty :=
  ⟨BitVec.ofNat _ (toIntSat 0 (UScalar.max ty) x).toNat⟩

/-- Rust's `as` between float formats: a NaN stays a NaN, every other datum rounds its value. -/
def convert (g : FloatFormat) (x : IEEEFloat f) : IEEEFloat g :=
  if x.isNaN then qnan
  else if x.isInf then inf x.sign
  else round x.toRat x.sign

end IEEEFloat

/-- The datum a literal's bit pattern denotes. -/
def F32.ofBits (b : BitVec 32) : F32 := IEEEFloat.ofRepr b
def F64.ofBits (b : BitVec 64) : F64 := IEEEFloat.ofRepr b

/-! Rust's `f64` methods and trait impls, as the extraction names them. -/

def core.f64.abs (x : F64) : F64 := IEEEFloat.abs x
def core.f64.is_nan (x : F64) : Bool := x.isNaN
def core.f64.is_infinite (x : F64) : Bool := x.isInf
def core.f64.is_finite (x : F64) : Bool := x.isFinite
def core.f64.from_bits (b : U64) : F64 := IEEEFloat.ofRepr b.bv

def core.clone.impls.CloneF64.clone (x : F64) : F64 := x

@[reducible] def core.clone.CloneF64 : core.clone.Clone F64 := {
  clone := fun x => .ok x
  clone_from := fun _ x => .ok x
}

@[reducible] def core.marker.CopyF64 : core.marker.Copy F64 := {
  cloneInst := core.clone.CloneF64
}

def core.cmp.impls.PartialEqF64.eq (x y : F64) : Result Bool := .ok (x == y)

@[reducible] def core.cmp.PartialEqF64 : core.cmp.PartialEq F64 F64 := {
  eq := core.cmp.impls.PartialEqF64.eq
}

/-- An interpretation of float `/`, which every generated file takes as a section variable (the
patch translates `/` to `Division.quot`). Rust's is `Division.exact`: IEEE division on every
operand. Theorems over the extraction hold for every interpretation that is IEEE division wherever
the divisor is not zero (`LawfulDivision`), `Division.strict` among them, which fails on a zero one:
such a theorem's program never divides by zero. -/
class Division where
  quot {f : FloatFormat} : IEEEFloat f → IEEEFloat f → Result (IEEEFloat f)

/-- A division that is IEEE division wherever the divisor is not zero. -/
class LawfulDivision [Division] : Prop where
  quot_eq {f : FloatFormat} (a b : IEEEFloat f) :
    b.isZero = false → Division.quot a b = .ok (IEEEFloat.div a b)

/-- Rust's `/`: IEEE division on every operand. -/
@[reducible] def Division.exact : Division := ⟨fun a b => .ok (IEEEFloat.div a b)⟩

/-- `/` failing, as an outer `Result` failure no program catches, wherever the divisor is zero. -/
@[reducible] def Division.strict : Division :=
  ⟨fun a b => if b.isZero then .fail .divisionByZero else .ok (IEEEFloat.div a b)⟩

instance Division.exact_lawful : @LawfulDivision Division.exact :=
  @LawfulDivision.mk Division.exact fun _ _ _ => rfl

instance Division.strict_lawful : @LawfulDivision Division.strict :=
  @LawfulDivision.mk Division.strict fun a b h => by
    show (if b.isZero then Result.fail .divisionByZero else Result.ok (IEEEFloat.div a b)) = _
    rw [h]
    rfl

end Aeneas.Std
