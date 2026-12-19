import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Slices

/-!
# A digest's hex digits (`rime_canon::framing`)

`hex_digits` writes a digest's 32 bytes as 64 lowercase hex digits, high nibble first, and
`from_hex_digits` reads back exactly the digests 64 hex digits of either case spell: `none` for any
other bytes. So reading a digest's digits gives the digest back.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- The lowercase hex digit (ASCII) of a nibble. -/
def digit (x : ℕ) : ℕ := if x < 10 then 48 + x else 87 + x

/-- The nibble an ASCII hex digit of either case names, or `none`. -/
def nibble (b : ℕ) : Option ℕ :=
  if 48 ≤ b ∧ b ≤ 57 then some (b - 48)
  else if 97 ≤ b ∧ b ≤ 102 then some (b - 87)
  else if 65 ≤ b ∧ b ≤ 70 then some (b - 55)
  else none

theorem nibble_digit : ∀ x < 16, nibble (digit x) = some x := by decide

theorem nibble_lt {b x : ℕ} (h : nibble b = some x) : x < 16 := by
  unfold nibble at h
  split_ifs at h <;> simp only [Option.some.injEq] at h <;> omega

theorem byte_nibbles (x : ℕ) : x >>> 4 = x / 16 ∧ x &&& 15 = x % 16 :=
  ⟨Nat.shiftRight_eq_div_pow x 4, Nat.and_two_pow_sub_one_eq_mod x 4⟩

set_option maxRecDepth 100000 in
theorem nibbles_byte : ∀ hi < 16, ∀ lo < 16, (hi <<< 4) % 256 ||| lo = 16 * hi + lo := by decide

/-- `hex_digit(x)`: the digit of a nibble. -/
@[step]
theorem hex_digit_spec (x : Std.U8) (h : x.val < 16) :
    framing.hex_digit x ⦃ d => d.val = digit x.val ⦄ := by
  unfold framing.hex_digit digit
  split <;> step*

set_option linter.unusedTactic false in
/-- `hex_nibble(b)`: the nibble `b` names, if any. -/
@[step]
theorem hex_nibble_spec (b : Std.U8) :
    framing.hex_nibble b ⦃ r => r.map (·.val) = nibble b.val ⦄ := by
  unfold framing.hex_nibble nibble
  split_ifs <;> step*
  all_goals (simp_all <;> scalar_tac)

/-- What `hex_digits` has written by byte `i`. -/
def Written (d : Std.Array Std.U8 32#usize) (out : Std.Array Std.U8 64#usize) (i : ℕ) : Prop :=
  ∀ j < i, (out.val[2 * j]!).val = digit ((d.val[j]!).val / 16) ∧
    (out.val[2 * j + 1]!).val = digit ((d.val[j]!).val % 16)

/-- `hex_digits`'s loop: the digits of the bytes before `s.2` written. -/
def DigitsWritten (d : Std.Array Std.U8 32#usize) (s : Std.Array Std.U8 64#usize × Std.Usize) :
    Prop :=
  s.2.val ≤ 32 ∧ Written d s.1 s.2.val

/-- `hex_digits(d)`: two lowercase digits a byte, high nibble first. -/
@[step]
theorem hex_digits_spec (d : Std.Array Std.U8 32#usize) :
    framing.hex_digits d ⦃ out => Written d out 32 ⦄ := by
  unfold framing.hex_digits framing.hex_digits_loop
  apply loop.spec_decr_nat
    (fun (s : Std.Array Std.U8 64#usize × Std.Usize) => 32 - s.2.val)
    (DigitsWritten d)
  · rintro ⟨out, i⟩ ⟨hi, hw⟩
    dsimp only at hi hw ⊢
    unfold framing.hex_digits_loop.body
    split
    · rename_i hlt
      have hb := byte_nibbles (d.val[i.val]!).val
      step*
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      intro j hj
      have hd : (d.val[i.val]!) = i1 := by
        rw [i1_post, getElem!_pos d.val i.val (by scalar_tac)]
      have hb' := byte_nibbles i1.val
      have hdig1 : i2.val = i1.val / 16 := by rw [i2_post, hb'.1]
      have hdig2 : i5.val = i1.val % 16 := by
        have := i5_post
        simp at this
        rw [this]
        exact hb'.2
      have hl : out.val.length = 64 := by simp
      have hl1 : out1.val.length = 64 := by simp
      have e4 : i4.val = 2 * i.val := by scalar_tac
      have e7 : i7.val = 2 * i.val + 1 := by scalar_tac
      rw [a_post, array_get!_set _ _ _ _ (by scalar_tac), array_get!_set _ _ _ _ (by scalar_tac),
        out1_post, array_get!_set _ _ _ _ (by scalar_tac), array_get!_set _ _ _ _ (by scalar_tac),
        e4, e7]
      by_cases hji : j < i.val
      · obtain ⟨h1, h2⟩ := hw j hji
        simp only [show ¬ (2 * j = 2 * i.val + 1) by omega, show ¬ (2 * j = 2 * i.val) by omega,
          show ¬ (2 * j + 1 = 2 * i.val + 1) by omega, show ¬ (2 * j + 1 = 2 * i.val) by omega,
          ↓reduceIte]
        exact ⟨h1, h2⟩
      · have hj' : j = i.val := by scalar_tac
        subst hj'
        simp only [show ¬ (2 * i.val = 2 * i.val + 1) by omega, ↓reduceIte, hd]
        exact ⟨by rw [i3_post, hdig1], by rw [i6_post, hdig2]⟩
    · rename_i hge
      have : i.val = 32 := by scalar_tac
      simpa [this] using hw
  · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩

/-- What `from_hex_digits` has read by byte `i`. -/
def Read (bytes : Slice Std.U8) (out : Std.Array Std.U8 32#usize) (i : ℕ) : Prop :=
  ∀ j < i, nibble (bytes.val[2 * j]!).val = some ((out.val[j]!).val / 16) ∧
    nibble (bytes.val[2 * j + 1]!).val = some ((out.val[j]!).val % 16)

/-- `from_hex_digits`'s loop: while valid, the bytes before `s.2.2` read; once not, a byte
that is no hex digit. -/
def DigitsRead (bytes : Slice Std.U8) (s : Std.Array Std.U8 32#usize × Bool × Std.Usize) :
    Prop :=
  s.2.2.val ≤ 32 ∧ (s.2.1 = true → Read bytes s.1 s.2.2.val) ∧
    (s.2.1 = false → ∃ j < 64, nibble (bytes.val[j]!).val = none)

/-- `from_hex_digits(bytes)`: the digest 64 hex digits spell, and `none` for any other bytes. -/
@[step]
theorem from_hex_digits_spec (bytes : Slice Std.U8) :
    framing.from_hex_digits bytes ⦃ r => match r with
      | some out => bytes.length = 64 ∧ Read bytes out 32
      | none => bytes.length ≠ 64 ∨ ∃ j < 64, nibble (bytes.val[j]!).val = none ⦄ := by
  unfold framing.from_hex_digits
  dsimp only
  split
  · rename_i hne
    simp only [WP.spec_ok]
    left
    simpa [Slice.len] using hne
  rename_i heq
  have hlen : bytes.length = 64 := by simpa [Slice.len] using heq
  unfold framing.from_hex_digits_loop
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Std.Array Std.U8 32#usize × Bool × Std.Usize) => 32 - s.2.2.val)
    (DigitsRead bytes)
    (fun r => (r.2 = true → Read bytes r.1 32) ∧
      (r.2 = false → ∃ j < 64, nibble (bytes.val[j]!).val = none)) _ _ ?_ ?_)
  · rintro ⟨out, valid⟩ ⟨hv, hf⟩
    simp only [Std.uncurry_apply_pair]
    rcases valid with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact Or.inr (hf rfl)
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨hlen, hv rfl⟩
  · rintro ⟨out, valid, i⟩ ⟨hi, hv, hf⟩
    dsimp only at hi hv hf ⊢
    unfold framing.from_hex_digits_loop.body
    rcases valid with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨fun h => by simp at h, fun _ => hf rfl⟩
    simp only [↓reduceIte]
    split
    · rename_i hlt
      have hlt' : i.val < 32 := by scalar_tac
      step as ⟨i1, hi1⟩
      step as ⟨b0, hb0⟩
      step as ⟨o, ho⟩
      step as ⟨i3, hi3⟩
      step as ⟨b1, hb1⟩
      step as ⟨o1, ho1⟩
      have hb0' : (bytes.val[2 * i.val]!).val = b0.val := by
        rw [hb0, at!_eq _ _ (by scalar_tac), hi1]
      have hb1' : (bytes.val[2 * i.val + 1]!).val = b1.val := by
        rw [hb1, at!_eq _ _ (by scalar_tac), hi3, hi1]
      rcases o with _ | hn
      · dsimp only
        simp only [bind_ok]
        step as ⟨i5, hi5⟩
        refine ⟨⟨by scalar_tac, fun h => by simp at h, fun _ => ⟨2 * i.val, by omega, ?_⟩⟩,
          by scalar_tac⟩
        rw [hb0', ← ho]
        rfl
      rcases o1 with _ | lo
      · dsimp only
        simp only [bind_ok]
        step as ⟨i5, hi5⟩
        refine ⟨⟨by scalar_tac, fun h => by simp at h, fun _ => ⟨2 * i.val + 1, by omega, ?_⟩⟩,
          by scalar_tac⟩
        rw [hb1', ← ho1]
        rfl
      simp only [Option.map_some] at ho ho1
      have hhn : hn.val < 16 := nibble_lt ho.symm
      have hlo : lo.val < 16 := nibble_lt ho1.symm
      dsimp only
      step as ⟨i5, hi5, hi5'⟩
      step as ⟨i6, hi6, hi6'⟩
      step as ⟨a, ha⟩
      step as ⟨i7, hi7⟩
      have hbyte : i6.val = 16 * hn.val + lo.val := by
        have hsize : U8.size = 256 := by simp [U8.size_def, U8.numBits_def]
        rw [hi6, UScalar.val_or, hi5, hsize]
        exact nibbles_byte hn.val hhn lo.val hlo
      refine ⟨⟨by scalar_tac, fun _ j hj => ?_, fun h => by simp at h⟩, by scalar_tac⟩
      rw [ha, array_get!_set _ _ _ _ (by scalar_tac)]
      by_cases hji : j = i.val
      · subst hji
        simp only [↓reduceIte]
        rw [hb0', hb1', ← ho, ← ho1, hbyte]
        constructor <;> congr 1 <;> omega
      · simp only [hji, ↓reduceIte]
        exact hv rfl j (by scalar_tac)
    · rename_i hge
      simp only [WP.spec_ok]
      have : i.val = 32 := by scalar_tac
      exact ⟨fun _ => this ▸ hv rfl, fun h => by simp at h⟩
  · refine ⟨by simp, fun _ j hj => absurd hj (by simp), fun h => by simp at h⟩

/-- Reading a digest's hex digits gives the digest back. -/
theorem from_hex_digits_hex_digits (d : Std.Array Std.U8 32#usize) :
    framing.hex_digits d ⦃ out => framing.from_hex_digits (Std.Array.to_slice out)
      ⦃ r => r = some d ⦄ ⦄ := by
  step as ⟨out, hw⟩
  step as ⟨r, hr⟩
  have hts : (Std.Array.to_slice out).val = out.val := by simp [Std.Array.to_slice]
  have hlen : (Std.Array.to_slice out).length = 64 := by
    simp only [Slice.length, hts, Array.length_eq]; rfl
  have hdig : ∀ k < 32, nibble ((Std.Array.to_slice out).val[2 * k]!).val =
      some ((d.val[k]!).val / 16) ∧
      nibble ((Std.Array.to_slice out).val[2 * k + 1]!).val = some ((d.val[k]!).val % 16) := by
    intro k hk
    have hd : (d.val[k]!).val < 256 := by scalar_tac
    obtain ⟨h1, h2⟩ := hw k hk
    rw [hts, h1, h2]
    exact ⟨nibble_digit _ (by omega), nibble_digit _ (by omega)⟩
  rcases r with _ | out'
  · rcases hr with h | ⟨j, hj, hn⟩
    · exact absurd hlen h
    · obtain ⟨k, hk⟩ := Nat.even_or_odd' j
      rcases hk with rfl | rfl
      · rw [(hdig k (by omega)).1] at hn; simp at hn
      · rw [(hdig k (by omega)).2] at hn; simp at hn
  · obtain ⟨-, hread⟩ := hr
    congr 1
    rw [Array.eq_iff]
    apply List.ext_getElem (by simp)
    intro k hk1 hk2
    have hk : k < 32 := by simpa using hk1
    rw [← getElem!_pos out'.val k hk1, ← getElem!_pos d.val k hk2]
    obtain ⟨h1, h2⟩ := hread k hk
    obtain ⟨e₁, e2⟩ := hdig k hk
    rw [h1, Option.some.injEq] at e₁
    rw [h2, Option.some.injEq] at e2
    apply scalar_eq_of_val
    omega

end Rime.Canon
