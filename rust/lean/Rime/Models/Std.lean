module
public import Aeneas
@[expose] public section
open Aeneas Aeneas.Std Result

/-!
# Models of the standard library functions more than one extracted crate calls

Aeneas's library does not translate these; each extracted crate's external models import them from
here, so a model is written once. Capacity is not modelled: what `reserve` asks of the allocator is
the allocator-success assumption the audit states.
-/

/-- `size_of::<T>()`: `T`'s size in bytes, which the target's layout fixes; uninterpreted, so a
theorem holds for every size. -/
opaque core.mem.size_of.read (T : Type) : Std.Usize

def core.mem.size_of (T : Type) : Result Std.Usize :=
  ok (core.mem.size_of.read T)

/-- `Vec::truncate`: the first `len` elements, all of them where there are fewer. -/
def alloc.vec.Vec.truncate {T : Type} (_A : Type) (v : alloc.vec.Vec T) (len : Std.Usize) :
    Result (alloc.vec.Vec T) :=
  ok (alloc.vec.Vec.from (v.val.take len.val)
    (by simp only [List.length_take]; exact le_trans (Nat.min_le_right _ _) v.property))

/-- `Vec::reserve`: the same elements (room for more is the allocator's). -/
def alloc.vec.Vec.reserve {T : Type} (_A : Type) (v : alloc.vec.Vec T) (_additional : Std.Usize) :
    Result (alloc.vec.Vec T) :=
  ok v

/-- `Vec::clear`: no elements. -/
def alloc.vec.Vec.clear {T : Type} (_A : Type) (_v : alloc.vec.Vec T) : Result (alloc.vec.Vec T) :=
  ok (alloc.vec.Vec.new T)

/-- `str::as_bytes`: `Str` in Aeneas is already its UTF-8 `Slice Std.U8`. -/
def core.str.Str.as_bytes (s : Str) : Result (Slice Std.U8) :=
  ok s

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

/-- `MaybeUninit<T>`, which the extracted chain names but never reads: its initialized value. -/
abbrev core.mem.maybe_uninit.MaybeUninit (T : Type) : Type := T

/-- `Option<T>::eq`: structural equality delegating to `T`'s `PartialEq`. -/
def core.option.Option.Insts.CoreCmpPartialEqOption.eq
    {T : Type _} (cmpPartialEqInst : core.cmp.PartialEq T T)
    (a b : Option T) : Result Bool :=
  match a, b with
  | none, none => ok true
  | some x, some y => cmpPartialEqInst.eq x y
  | _, _ => ok false

/-- `u32::saturating_mul`: the product, clamped to `u32::MAX`. -/
def core.num.U32.saturating_mul (x y : Std.U32) : Result Std.U32 :=
  ok ⟨BitVec.ofNat _ (Min.min (UScalar.max .U32) (x.val * y.val))⟩
