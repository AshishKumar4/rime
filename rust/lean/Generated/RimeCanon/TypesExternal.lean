-- The models of the external types `rime_canon`'s extracted chain names (TypesExternal.template).
module
public import Aeneas
public import Rime.Float.Model
@[expose] public section
open Aeneas Aeneas.Std Result

/-- `blake3::Hasher`: the bytes it has been given, in order. -/
abbrev blake3.Hasher : Type := List Std.U8

/-- `blake3::Hash`: a 32-byte digest. -/
abbrev blake3.Hash : Type := Std.Array Std.U8 32#usize
