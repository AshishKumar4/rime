-- Models of the three `core` external functions `rime_ptx`'s extracted chain calls
-- (`FunsExternal.template`): pure definitions matching `core` bit-for-bit, with zero axioms.
-- Cross-crate `rime_facts::TargetSm` methods (`min_ptx_isa`, `compute_capability`, `supports_tma`)
-- are extracted directly into `RimePtx.Funs` via `charon-args` (`--include=rime_facts::_::*`).
module
public import Aeneas
public import Rime.Float.Model
public import RimePtx.Types
@[expose] public section
open Aeneas Aeneas.Std Result rime_ptx

/-- `u8::is_ascii_alphabetic`: ASCII `'A'..'Z'` or `'a'..'z'`. -/
def core.num.U8.is_ascii_alphabetic (b : Std.U8) : Result Bool :=
  ok (decide ((65 ≤ b.val ∧ b.val ≤ 90) ∨ (97 ≤ b.val ∧ b.val ≤ 122)))

/-- `u8::is_ascii_alphanumeric`: ASCII `'0'..'9'`, `'A'..'Z'`, or `'a'..'z'`. -/
def core.num.U8.is_ascii_alphanumeric (b : Std.U8) : Result Bool :=
  ok (decide ((48 ≤ b.val ∧ b.val ≤ 57) ∨ (65 ≤ b.val ∧ b.val ≤ 90) ∨ (97 ≤ b.val ∧ b.val ≤ 122)))

/-- `str::as_bytes`: `Str` in Aeneas is already its UTF-8 `Slice Std.U8`. -/
def core.str.Str.as_bytes (s : Str) : Result (Slice Std.U8) :=
  ok s
