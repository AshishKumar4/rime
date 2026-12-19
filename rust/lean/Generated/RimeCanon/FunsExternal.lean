-- The models of the external functions `rime_canon`'s extracted chain calls (FunsExternal.template).
module
public import Aeneas
public import RimeCanon.Types
public import Rime.Models.Std
@[expose] public section
open Aeneas Aeneas.Std Result

/-- BLAKE3's digest of a byte stream: uninterpreted. No guarantee rests on two digests' equality;
what the framing proofs read is the stream (`blake3.Hasher`). -/
opaque blake3.digest : List Std.U8 → Std.Array Std.U8 32#usize

/-- `Hasher::new`: nothing hashed yet. -/
def blake3.Hasher.new : Result blake3.Hasher := ok ([] : List Std.U8)

/-- `Hasher::update(bytes)`: the stream with `bytes` after it (and the `&mut Self` it returns, given
back as it is). -/
def blake3.Hasher.update (h : blake3.Hasher) (bytes : Slice Std.U8) :
    Result (blake3.Hasher × (blake3.Hasher → blake3.Hasher)) :=
  ok (((h : List Std.U8) ++ bytes.val : List Std.U8), fun h' => h')

/-- `Hasher::finalize()`: the digest of the stream. -/
def blake3.Hasher.finalize (h : blake3.Hasher) : Result blake3.Hash := ok (blake3.digest h)

/-- `Hash::as_bytes()`: its 32 bytes. -/
def blake3.Hash.as_bytes (x : blake3.Hash) : Result (Std.Array Std.U8 32#usize) := ok x
