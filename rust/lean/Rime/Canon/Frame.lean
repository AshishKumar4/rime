import Aeneas

/-!
# Length-delimited framing, decoded

`DigestWriter` (`rime_canon::framing`) writes integers little-endian in fixed widths and each
variable-length field after its `u64` byte length. Its stream is not injective over arbitrary call
sequences (`write_u16(1)` and `write_u8(1); write_u8(0)` write the same bytes), so what is proved is
decoding: for each fixed production schema, the fields are recovered from the bytes. These are the
pieces every schema decodes with: a fixed-width integer, and a length-prefixed field, each followed
by the rest of the stream.
-/

namespace Rime.Canon

/-- `n`'s low `k` bytes, little-endian. -/
def le : ℕ → ℕ → List ℕ
  | 0, _ => []
  | k + 1, n => n % 256 :: le k (n / 256)

/-- The number `k` little-endian bytes spell. -/
def unle : List ℕ → ℕ
  | [] => 0
  | b :: bs => b + 256 * unle bs

@[simp] theorem le_length (k n : ℕ) : (le k n).length = k := by
  induction k generalizing n with
  | zero => rfl
  | succ k ih => simp [le, ih]

theorem unle_le (k n : ℕ) : unle (le k n) = n % 256 ^ k := by
  induction k generalizing n with
  | zero => simp [le, unle, Nat.mod_one]
  | succ k ih =>
    simp only [le, unle, ih, pow_succ]
    rw [mul_comm (256 ^ k) 256, Nat.mod_mul]

/-- A fixed-width integer below `256^k` is the one its bytes spell. -/
theorem unle_le_of_lt {k n : ℕ} (h : n < 256 ^ k) : unle (le k n) = n := by
  rw [unle_le, Nat.mod_eq_of_lt h]

/-- Splits off a `k`-byte little-endian integer. -/
def takeLe (k : ℕ) (bs : List ℕ) : Option (ℕ × List ℕ) :=
  if k ≤ bs.length then some (unle (bs.take k), bs.drop k) else none

theorem takeLe_le {k n : ℕ} (h : n < 256 ^ k) (rest : List ℕ) :
    takeLe k (le k n ++ rest) = some (n, rest) := by
  simp [takeLe, List.take_left' (le_length k n), List.drop_left' (le_length k n),
    unle_le_of_lt h]

/-- A field after its `u64` byte length. -/
def lenPrefixed (field : List ℕ) : List ℕ := le 8 field.length ++ field

/-- Splits off a length-prefixed field. -/
def takeField (bs : List ℕ) : Option (List ℕ × List ℕ) :=
  match takeLe 8 bs with
  | some (len, rest) => if len ≤ rest.length then some (rest.take len, rest.drop len) else none
  | none => none

theorem takeField_lenPrefixed {field : List ℕ} (h : field.length < 256 ^ 8) (rest : List ℕ) :
    takeField (lenPrefixed field ++ rest) = some (field, rest) := by
  simp [takeField, lenPrefixed, List.append_assoc, takeLe_le h]

end Rime.Canon
