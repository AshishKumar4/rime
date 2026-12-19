-- The models of the external types `rime_facts`'s extracted chain names (TypesExternal.template).
module
public import Aeneas
public import Rime.Float.Model
@[expose] public section
open Aeneas Aeneas.Std Result

/-- `core::num::NonZero<T>`: its niche (`Inner`), which holds the value and the core library's type
invariant that it is not zero. -/
abbrev core.num.nonzero.NonZero (_T : Type) (Inner : Type) : Type := Inner

/-- The value a niche holds (`NonZero::get`). -/
class core.num.niche_types.Niche (Inner : Type) (T : outParam Type) where
  value : Inner → T

/-- The niche behind `NonZero<u32>`: a `u32` other than zero. -/
abbrev core.num.niche_types.NonZeroU32Inner : Type := {x : Std.U32 // x.val ≠ 0}

/-- The niche behind `NonZero<u64>`: a `u64` other than zero. -/
abbrev core.num.niche_types.NonZeroU64Inner : Type := {x : Std.U64 // x.val ≠ 0}

instance : core.num.niche_types.Niche core.num.niche_types.NonZeroU32Inner Std.U32 := ⟨Subtype.val⟩
instance : core.num.niche_types.Niche core.num.niche_types.NonZeroU64Inner Std.U64 := ⟨Subtype.val⟩

/-- `BTreeMap<K, V>`: its entries in key order. The target facts' tables are maps, which only
`TargetSpec`'s accessors read (`FunsExternal.lean`): no extracted code inspects one. -/
abbrev alloc.collections.btree.map.BTreeMap (K : Type) (V : Type) (_A : Type) : Type := List (K × V)

/-- `MaybeUninit<T>`, which the extracted chain names but never reads: its initialized value. -/
abbrev core.mem.maybe_uninit.MaybeUninit (T : Type) : Type := T
