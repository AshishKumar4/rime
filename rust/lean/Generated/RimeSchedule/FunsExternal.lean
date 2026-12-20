-- Models of the external functions `rime_schedule`'s extracted chain calls (FunsExternal.template):
-- pure definitions matching `core` and `alloc` bit-for-bit, with zero axioms.
module
public import Aeneas
public import Rime.Float.Model
public import RimeSchedule.Types
public import Rime.Models.Std
@[expose] public section
open Aeneas Aeneas.Std Result rime_schedule

/-- `u32::checked_next_power_of_two`: smallest power of two `>= x`, or `none` if `x > 2^31`. -/
def core.num.U32.checked_next_power_of_two (x : Std.U32) : Result (Option Std.U32) :=
  if x.val ≤ 1 then
    ok (some 1#u32)
  else if x.val > 2 ^ 31 then
    ok none
  else
    let k := Nat.log 2 (x.val - 1) + 1
    ok (some ⟨BitVec.ofNat 32 (2 ^ k)⟩)

/-- `u64::saturating_mul`: product clamped to `u64::MAX`. -/
def core.num.U64.saturating_mul (x y : Std.U64) : Result Std.U64 :=
  ok ⟨BitVec.ofNat _ (Min.min (UScalar.max .U64) (x.val * y.val))⟩

/-- `u128::saturating_mul`: product clamped to `u128::MAX`. -/
def core.num.U128.saturating_mul (x y : Std.U128) : Result Std.U128 :=
  ok ⟨BitVec.ofNat _ (Min.min (UScalar.max .U128) (x.val * y.val))⟩

/-- `Option<T>::eq`: structural equality delegating to `T`'s `PartialEq`. -/
def core.option.Option.Insts.CoreCmpPartialEqOption.eq
    {T : Type _} (cmpPartialEqInst : core.cmp.PartialEq T T)
    (a b : Option T) : Result Bool :=
  match a, b with
  | none, none => ok true
  | some x, some y => cmpPartialEqInst.eq x y
  | _, _ => ok false

/-- `Option<T> as Try::branch`: `some v` continues with `v`; `none` breaks with `none`. -/
def core.option.Option.Insts.CoreOpsTry_traitTry.branch
    {T : Type _} (o : Option T) :
    Result (core.ops.control_flow.ControlFlow (Option Never) T) :=
  match o with
  | some v => ok (.Continue v)
  | none => ok (.Break none)

/-- `Option<T> as FromResidual<Option<!>>::from_residual`: propagates `none`. -/
def core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
    (T : Type _) (r : Option Never) : Result (Option T) :=
  match r with
  | none => ok none
  | some n => nomatch n

/-- `String::is_empty`: true iff the string has zero bytes. -/
def alloc.string.String.is_empty (s : String) : Result Bool :=
  ok s.isEmpty

/-- `Vec::pop`: removes and returns the last element, or `(none, v)` when empty. -/
def alloc.vec.Vec.pop {T : Type _} (_A : Type _) (v : alloc.vec.Vec T) :
    Result ((Option T) × (alloc.vec.Vec T)) :=
  ok (v.val.getLast?,
    alloc.vec.Vec.from v.val.dropLast
      (by simp only [List.length_dropLast]; exact le_trans (Nat.sub_le _ _) v.property))
