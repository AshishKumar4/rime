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

/-- `u8::is_ascii_alphabetic`: ASCII `'A'..'Z'` or `'a'..'z'`. -/
def core.num.U8.is_ascii_alphabetic (b : Std.U8) : Result Bool :=
  ok (decide ((65 ≤ b.val ∧ b.val ≤ 90) ∨ (97 ≤ b.val ∧ b.val ≤ 122)))

/-- `u8::is_ascii_alphanumeric`: ASCII `'0'..'9'`, `'A'..'Z'`, or `'a'..'z'`. -/
def core.num.U8.is_ascii_alphanumeric (b : Std.U8) : Result Bool :=
  ok (decide ((48 ≤ b.val ∧ b.val ≤ 57) ∨ (65 ≤ b.val ∧ b.val ≤ 90) ∨ (97 ≤ b.val ∧ b.val ≤ 122)))

/-- `u32::saturating_mul`: the product, clamped to `u32::MAX`. -/
def core.num.U32.saturating_mul (x y : Std.U32) : Result Std.U32 :=
  ok ⟨BitVec.ofNat _ (Min.min (UScalar.max .U32) (x.val * y.val))⟩

/-- `u64::isqrt`: the integer square root. -/
def core.num.U64.isqrt (x : Std.U64) : Result Std.U64 :=
  ok ⟨BitVec.ofNat _ (Nat.sqrt x.val)⟩
