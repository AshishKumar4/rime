-- Models of the external functions `rime_ptx`'s extracted chain calls (`str::as_bytes` is `Rime.Models.Std`'s)
-- (`FunsExternal.template`): pure definitions matching `core` bit-for-bit, with zero axioms.
-- Cross-crate `rime_facts::TargetSm` methods (`min_ptx_isa`, `compute_capability`, `supports_tma`)
-- are extracted directly into `RimePtx.Funs` via `charon-args` (`--include=rime_facts::_::*`), as is
-- `rime_schedule::plan::snake_band`. `rime_facts::work::split_parts` is `rime_facts`' own extraction, and
-- `u64::saturating_mul` `rime_schedule`'s model.
module
public import Aeneas
public import Rime.Float.Model
public import RimePtx.Types
public import RimeFacts.Funs
public import RimeSchedule.FunsExternal
public import Rime.Models.Std
@[expose] public section
open Aeneas Aeneas.Std Result rime_ptx

/-- `i128::div_euclid`: the quotient whose remainder is non-negative (`Int.ediv`); a zero divisor, or `i128::MIN` by
`-1`, whose quotient overflows, panics. -/
def core.num.I128.div_euclid (x y : Std.I128) : Result Std.I128 :=
  if y.val = 0 ∨ (x.val = IScalar.min .I128 ∧ y.val = -1) then fail .panic
  else ok ⟨BitVec.ofInt _ (x.val / y.val)⟩

/-- `i128::rem_euclid`: the least non-negative remainder (`Int.emod`); a zero divisor, or `i128::MIN` by `-1`, whose
division overflows, panics. -/
def core.num.I128.rem_euclid (x y : Std.I128) : Result Std.I128 :=
  if y.val = 0 ∨ (x.val = IScalar.min .I128 ∧ y.val = -1) then fail .panic
  else ok ⟨BitVec.ofInt _ (x.val % y.val)⟩

/-- `i128::unsigned_abs`: magnitude of a signed 128-bit integer as `u128`. -/
def core.num.I128.unsigned_abs (x : Std.I128) : Result Std.U128 :=
  ok ⟨BitVec.ofNat _ x.val.natAbs⟩

/-- `i32::rem_euclid`: the least non-negative remainder (`Int.emod`); a zero divisor, or `i32::MIN` by `-1`, whose
division overflows, panics. -/
def core.num.I32.rem_euclid (x y : Std.I32) : Result Std.I32 :=
  if y.val = 0 ∨ (x.val = IScalar.min .I32 ∧ y.val = -1) then fail .panic
  else ok ⟨BitVec.ofInt _ (x.val % y.val)⟩

/-- `u8::is_ascii_alphabetic`: ASCII `'A'..'Z'` or `'a'..'z'`. -/
def core.num.U8.is_ascii_alphabetic (b : Std.U8) : Result Bool :=
  ok (decide ((65 ≤ b.val ∧ b.val ≤ 90) ∨ (97 ≤ b.val ∧ b.val ≤ 122)))

/-- `u8::is_ascii_alphanumeric`: ASCII `'0'..'9'`, `'A'..'Z'`, or `'a'..'z'`. -/
def core.num.U8.is_ascii_alphanumeric (b : Std.U8) : Result Bool :=
  ok (decide ((48 ≤ b.val ∧ b.val ≤ 57) ∨ (65 ≤ b.val ∧ b.val ≤ 90) ∨ (97 ≤ b.val ∧ b.val ≤ 122)))

/-- `u64::isqrt`: the integer square root. -/
def core.num.U64.isqrt (x : Std.U64) : Result Std.U64 :=
  ok ⟨BitVec.ofNat _ (Nat.sqrt x.val)⟩
