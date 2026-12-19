import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Frame
import Rime.Canon.Slices

/-!
# The bytes a `DigestWriter` hashes (`rime_canon::framing`)

A `DigestWriter` hashes one byte stream (`stream`) and counts it (`bytes_written`): each write puts
its value's bytes after the stream's, integers little-endian in their widths (`le`), variable-length
fields after their `u64` lengths (`lenPrefixed`). BLAKE3 itself is uninterpreted
(`blake3.digest`); what the canonicalization proves of its digests is what each stream holds
(`Rime.Canon.Frame` decodes it).
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- The bytes a writer has hashed, as numbers. -/
def stream (w : framing.DigestWriter) : List ℕ := (w.hasher : List Std.U8).map (·.val)

/-- A writer counts what it has hashed. -/
def Counted (w : framing.DigestWriter) : Prop := w.bytes_written.val = (stream w).length

/-- An integer's little-endian bytes are `le` of its value. -/
theorem toLEBytes_le : ∀ (k w : ℕ) (b : BitVec w), w = 8 * k →
    b.toLEBytes.map BitVec.toNat = le k b.toNat
  | 0, w, b, h => by subst h; simp [BitVec.toLEBytes, le]
  | k + 1, w, b, h => by
    have hw : w > 0 := by omega
    rw [BitVec.toLEBytes]
    simp only [gt_iff_lt, hw, ↓reduceIte, List.map_cons, le]
    rw [toLEBytes_le k (w - 8) _ (by omega)]
    congr 1
    · simp [BitVec.toNat_setWidth]
    · congr 1
      have hb : b.toNat < 2 ^ ((w - 8) + 8) := by
        rw [show (w - 8) + 8 = w by omega]; exact b.isLt
      rw [pow_add] at hb
      simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
      apply Nat.mod_eq_of_lt
      exact Nat.div_lt_of_lt_mul (by simpa [mul_comm] using hb)

/-- The bytes `U64::to_le_bytes` gives, as numbers. -/
theorem u64_le_bytes (x : Std.U64) :
    (x.bv.toLEBytes.map (@UScalar.mk UScalarTy.U8)).map (·.val) = le 8 x.val := by
  rw [List.map_map]
  exact toLEBytes_le 8 64 x.bv rfl

theorem u32_le_bytes (x : Std.U32) :
    (x.bv.toLEBytes.map (@UScalar.mk UScalarTy.U8)).map (·.val) = le 4 x.val := by
  rw [List.map_map]
  exact toLEBytes_le 4 32 x.bv rfl

/-- `Hasher::update(bytes)`: the stream with `bytes` after it. -/
@[step]
theorem hasher_update_spec (h : blake3.Hasher) (bytes : Slice Std.U8) :
    blake3.Hasher.update h bytes ⦃ r back => r = (h ++ bytes.val : List Std.U8) ∧ back = id ⦄ := by
  simp only [blake3.Hasher.update, WP.spec_ok]
  exact ⟨rfl, rfl⟩

theorem stream_mk (h : blake3.Hasher) (n : Std.U64) :
    stream { hasher := h, bytes_written := n } = (h : List Std.U8).map (·.val) := rfl

/-- `write_u8(x)`: `x` after the stream. -/
@[step]
theorem write_u8_spec (w : framing.DigestWriter) (x : Std.U8)
    (h : w.bytes_written.val + 1 ≤ U64.max) :
    framing.DigestWriter.write_u8 w x ⦃ w' => stream w' = stream w ++ [x.val] ∧
      w'.bytes_written.val = w.bytes_written.val + 1 ⦄ := by
  unfold framing.DigestWriter.write_u8
  simp only [lift, bind_ok]
  step as ⟨r, back, hr, hback⟩
  step as ⟨n, hn⟩
  refine ⟨?_, hn⟩
  simp [hr, hback, stream, Std.Array.to_slice, Std.Array.make]

/-- `write_u32(x)`: `x`'s 4 little-endian bytes after the stream. -/
@[step]
theorem write_u32_spec (w : framing.DigestWriter) (x : Std.U32)
    (h : w.bytes_written.val + 4 ≤ U64.max) :
    framing.DigestWriter.write_u32 w x ⦃ w' => stream w' = stream w ++ le 4 x.val ∧
      w'.bytes_written.val = w.bytes_written.val + 4 ⦄ := by
  unfold framing.DigestWriter.write_u32
  step as ⟨a, ha⟩
  simp only [lift, bind_ok]
  step as ⟨r, back, hr, hback⟩
  step as ⟨n, hn⟩
  refine ⟨?_, hn⟩
  rw [← u32_le_bytes x, ← ha]
  simp [hr, hback, stream, Std.Array.to_slice]

/-- `write_u64(x)`: `x`'s 8 little-endian bytes after the stream. -/
@[step]
theorem write_u64_spec (w : framing.DigestWriter) (x : Std.U64)
    (h : w.bytes_written.val + 8 ≤ U64.max) :
    framing.DigestWriter.write_u64 w x ⦃ w' => stream w' = stream w ++ le 8 x.val ∧
      w'.bytes_written.val = w.bytes_written.val + 8 ⦄ := by
  unfold framing.DigestWriter.write_u64
  step as ⟨a, ha⟩
  simp only [lift, bind_ok]
  step as ⟨r, back, hr, hback⟩
  step as ⟨n, hn⟩
  refine ⟨?_, hn⟩
  rw [← u64_le_bytes x, ← ha]
  simp [hr, hback, stream, Std.Array.to_slice]

/-- `write_hash32(h)`: the digest's 32 bytes after the stream. -/
@[step]
theorem write_hash32_spec (w : framing.DigestWriter) (x : Std.Array Std.U8 32#usize)
    (h : w.bytes_written.val + 32 ≤ U64.max) :
    framing.DigestWriter.write_hash32 w x ⦃ w' => stream w' = stream w ++ x.val.map (·.val) ∧
      w'.bytes_written.val = w.bytes_written.val + 32 ⦄ := by
  unfold framing.DigestWriter.write_hash32
  simp only [lift, bind_ok]
  step as ⟨r, back, hr, hback⟩
  step as ⟨n, hn⟩
  refine ⟨?_, hn⟩
  simp [hr, hback, stream, Std.Array.to_slice]

/-- `write_bytes(b)`: `b` after its `u64` length, after the stream. -/
@[step]
theorem write_bytes_spec (w : framing.DigestWriter) (b : Slice Std.U8)
    (h : w.bytes_written.val + 8 + b.length ≤ U64.max) :
    framing.DigestWriter.write_bytes w b ⦃ w' =>
      stream w' = stream w ++ lenPrefixed (b.val.map (·.val)) ∧
      w'.bytes_written.val = w.bytes_written.val + 8 + b.length ⦄ := by
  unfold framing.DigestWriter.write_bytes
  have hl : (UScalar.cast .U64 (Slice.len b)).val = b.length := by
    rw [cast_usize_u64]; simp [Slice.len, Slice.length]
  have h8 : w.bytes_written.val + 8 ≤ U64.max := by omega
  simp only [lift, bind_ok]
  step as ⟨w1, hw1, hn1⟩
  step as ⟨r, back, hr, hback⟩
  have hpre : w1.bytes_written.val + (UScalar.cast .U64 (Slice.len b)).val ≤ U64.max := by
    rw [hn1, hl]; omega
  step as ⟨n, hn⟩
  refine ⟨?_, by rw [hn, hn1, hl]⟩
  rw [hl] at hw1
  simp only [hr, hback, id, stream] at hw1 ⊢
  rw [List.map_append, hw1, lenPrefixed, List.length_map, List.append_assoc]

/-- `write_range(b, from, to)`: `b[from..to]` after its length, after the stream. -/
@[step]
theorem write_range_spec (w : framing.DigestWriter) (b : Slice Std.U8) (lo hi : Std.Usize)
    (hlo : lo.val ≤ hi.val) (hhi : hi.val ≤ b.length)
    (h : w.bytes_written.val + 8 + (hi.val - lo.val) ≤ U64.max) :
    framing.DigestWriter.write_range w b lo hi ⦃ w' =>
      stream w' = stream w ++ lenPrefixed ((b.val.slice lo.val hi.val).map (·.val)) ∧
      w'.bytes_written.val = w.bytes_written.val + 8 + (hi.val - lo.val) ⦄ := by
  unfold framing.DigestWriter.write_range
  simp only [Slice.index_SliceIndexRangeUsizeSliceInst]
  step as ⟨s, hs, hsl⟩
  have hpre : w.bytes_written.val + 8 + s.length ≤ U64.max := by rw [hsl]; omega
  step as ⟨w', hw', hn'⟩
  rw [← hs, ← hsl]
  exact ⟨hw', hn'⟩

/-- `DigestWriter::new(domain)`: a stream holding the domain after its length. -/
@[step]
theorem new_spec (domain : Slice Std.U8) (h : 8 + domain.length ≤ U64.max) :
    framing.DigestWriter.new domain ⦃ w => stream w = lenPrefixed (domain.val.map (·.val)) ∧
      w.bytes_written.val = 8 + domain.length ⦄ := by
  unfold framing.DigestWriter.new
  simp only [blake3.Hasher.new, bind_ok]
  have hpre : (0#u64 : Std.U64).val + 8 + domain.length ≤ U64.max := by simp; exact h
  step as ⟨w, hw, hn⟩
  refine ⟨by rw [hw]; rfl, by rw [hn]⟩

/-- `finalize()`: the stream's digest, and its length. -/
@[step]
theorem finalize_spec (w : framing.DigestWriter) :
    framing.DigestWriter.finalize w ⦃ h b =>
      h = blake3.digest w.hasher ∧ b = w.bytes_written ⦄ := by
  unfold framing.DigestWriter.finalize
  simp [blake3.Hasher.finalize, blake3.Hash.as_bytes]

end Rime.Canon
