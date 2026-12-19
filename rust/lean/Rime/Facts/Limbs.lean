import Aeneas

/-!
# Numbers held in 64-bit limbs

`ExactSum` keeps an integer in 64-bit limbs, least significant first (`limbsVal`), read as two's
complement over all of them. These are the facts its proofs use: a limb's value inside the number,
what writing one limb does to it, and its bits.
-/

open Aeneas Aeneas.Std

namespace Rime.Facts

/-- The number limbs `l` hold, least significant first. -/
def limbsVal : List Std.U64 → ℕ
  | [] => 0
  | x :: xs => x.val + 2 ^ 64 * limbsVal xs

theorem u64_lt (x : Std.U64) : x.val < 2 ^ 64 := x.hBounds

/-- `x + a·v` modulo `a·b`, for a digit `x < a`. -/
theorem add_mul_mod_mul {x a v b : ℕ} (hx : x < a) (hb : 0 < b) :
    (x + a * v) % (a * b) = x + a * (v % b) := by
  conv_lhs => rw [← Nat.mod_add_div v b]
  rw [mul_add, ← add_assoc, ← mul_assoc, Nat.add_mul_mod_self_left]
  apply Nat.mod_eq_of_lt
  have := Nat.mod_lt v hb
  calc x + a * (v % b) < a + a * (v % b) := by omega
    _ = a * (v % b + 1) := by ring
    _ ≤ a * b := Nat.mul_le_mul_left _ this

theorem limbsVal_lt : ∀ l : List Std.U64, limbsVal l < 2 ^ (64 * l.length)
  | [] => by simp [limbsVal]
  | x :: xs => by
    have hx := u64_lt x
    have ih := limbsVal_lt xs
    rw [limbsVal, List.length_cons, Nat.mul_succ, pow_add]
    calc x.val + 2 ^ 64 * limbsVal xs < 2 ^ 64 + 2 ^ 64 * limbsVal xs := by omega
      _ = 2 ^ 64 * (limbsVal xs + 1) := by ring
      _ ≤ 2 ^ 64 * 2 ^ (64 * xs.length) := Nat.mul_le_mul_left _ ih
      _ = 2 ^ (64 * xs.length) * 2 ^ 64 := by ring

/-- Writing limb `i` moves the number by the difference at the limb's weight. -/
theorem limbsVal_set : ∀ (l : List Std.U64) (i : ℕ) (v : Std.U64), i < l.length →
    (limbsVal (l.set i v) : ℤ) = limbsVal l + ((v.val : ℤ) - (l[i]!).val) * 2 ^ (64 * i)
  | [], _, _, h => absurd h (Nat.not_lt_zero _)
  | x :: xs, 0, v, _ => by
    simp only [List.set_cons_zero, limbsVal, Nat.cast_add, Nat.cast_mul, Nat.cast_pow,
      List.getElem!_cons_zero, Nat.mul_zero, pow_zero, mul_one]
    ring
  | x :: xs, i + 1, v, h => by
    have ih := limbsVal_set xs i v (by simp at h; omega)
    simp only [List.set_cons_succ, limbsVal, Nat.cast_add, Nat.cast_mul, Nat.cast_pow,
      List.getElem!_cons_succ]
    rw [ih, Nat.mul_succ, pow_add]
    ring

/-- Limb `i` is the number's `i`th base-`2^64` digit. -/
theorem limbsVal_digit : ∀ (l : List Std.U64) (i : ℕ), i < l.length →
    limbsVal l / 2 ^ (64 * i) % 2 ^ 64 = (l[i]!).val
  | [], _, h => absurd h (Nat.not_lt_zero _)
  | x :: xs, 0, _ => by
    simp only [limbsVal, Nat.mul_zero, pow_zero, Nat.div_one, List.getElem!_cons_zero]
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (u64_lt x)]
  | x :: xs, i + 1, h => by
    have ih := limbsVal_digit xs i (by simp at h; omega)
    have hdiv : (x.val + 2 ^ 64 * limbsVal xs) / 2 ^ 64 = limbsVal xs := by
      rw [Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt (u64_lt x), Nat.zero_add]
    simp only [limbsVal, List.getElem!_cons_succ]
    rw [Nat.mul_succ, pow_add, Nat.mul_comm (2 ^ (64 * i)) (2 ^ 64), ← Nat.div_div_eq_div_mul,
      hdiv]
    exact ih

/-- The limbs below `i` hold the number modulo `2^(64 i)`. -/
theorem limbsVal_take : ∀ (l : List Std.U64) (i : ℕ),
    limbsVal (l.take i) = limbsVal l % 2 ^ (64 * i)
  | [], i => by simp [limbsVal]
  | x :: xs, 0 => by rw [List.take_zero, Nat.mul_zero, pow_zero, Nat.mod_one]; rfl
  | x :: xs, i + 1 => by
    have ih := limbsVal_take xs i
    simp only [List.take_succ_cons, limbsVal]
    rw [ih, Nat.mul_succ, pow_add, Nat.mul_comm (2 ^ (64 * i)) (2 ^ 64),
      add_mul_mod_mul (u64_lt x) (by positivity)]


theorem limbsVal_cons (x : Std.U64) (xs : List Std.U64) :
    limbsVal (x :: xs) = x.val + 2 ^ 64 * limbsVal xs := rfl

theorem cons_div_digit (x : Std.U64) (v : ℕ) : (x.val + 2 ^ 64 * v) / 2 ^ 64 = v := by
  rw [Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt (u64_lt x), Nat.zero_add]

/-- The limbs from `q` on hold the number's digits from `q` on. -/
theorem limbsVal_drop : ∀ (l : List Std.U64) (q : ℕ),
    limbsVal (l.drop q) = limbsVal l / 2 ^ (64 * q)
  | [], q => by simp [limbsVal]
  | x :: xs, 0 => by simp
  | x :: xs, q + 1 => by
    simp only [List.drop_succ_cons, limbsVal]
    rw [limbsVal_drop xs q, Nat.mul_succ, pow_add, Nat.mul_comm (2 ^ (64 * q)) (2 ^ 64),
      ← Nat.div_div_eq_div_mul, cons_div_digit]

/-- The number is zero exactly where every limb is. -/
theorem limbsVal_eq_zero : ∀ l : List Std.U64, limbsVal l = 0 ↔ ∀ x ∈ l, x.val = 0
  | [] => by simp [limbsVal]
  | x :: xs => by
    rw [limbsVal_cons, List.forall_mem_cons, ← limbsVal_eq_zero xs]
    constructor
    · intro h
      exact ⟨by omega, by
        have : 2 ^ 64 * limbsVal xs = 0 := by omega
        simpa using this⟩
    · rintro ⟨h1, h2⟩
      simp [h1, h2]

/-- The number's bits below `64 q + r` (`r ≤ 64`): the limbs below `q` and limb `q`'s low `r`
bits. -/
theorem limbsVal_mod (l : List Std.U64) (q r : ℕ) (hq : q < l.length) (hr : r ≤ 64) :
    limbsVal l % 2 ^ (64 * q + r) =
      limbsVal (l.take q) + 2 ^ (64 * q) * ((l[q]!).val % 2 ^ r) := by
  have hdrop : l.drop q = l[q]! :: l.drop (q + 1) := by
    rw [List.drop_eq_getElem_cons hq, getElem!_pos l q hq]
  have hsplit : limbsVal l = limbsVal (l.take q) +
      2 ^ (64 * q) * ((l[q]!).val + 2 ^ 64 * limbsVal (l.drop (q + 1))) := by
    rw [limbsVal_take, ← limbsVal_cons, ← hdrop, limbsVal_drop, Nat.mod_add_div]
  have htake : limbsVal (l.take q) < 2 ^ (64 * q) := by
    have := limbsVal_lt (l.take q)
    rwa [List.length_take, min_eq_left hq.le] at this
  set a := (l[q]!).val
  set D := limbsVal (l.drop (q + 1))
  have hlow : (a + 2 ^ 64 * D) % 2 ^ r = a % 2 ^ r := by
    rw [show 2 ^ 64 * D = 2 ^ r * (2 ^ (64 - r) * D) by
      rw [← mul_assoc, ← pow_add]; congr 2; omega, Nat.add_mul_mod_self_left]
  rw [hsplit, pow_add, add_mul_mod_mul htake (by positivity), hlow]

/-- The 64 bits of the number from bit `64 q + r` (`0 < r < 64`, a limb above `q`): limb `q`'s
high bits and limb `q + 1`'s low ones, which are disjoint. -/
theorem limbsVal_window (l : List Std.U64) (q r : ℕ) (hq : q + 1 < l.length) (hr : 0 < r)
    (hr64 : r < 64) :
    limbsVal l / 2 ^ (64 * q + r) % 2 ^ 64 =
      (l[q]!).val / 2 ^ r + (l[q + 1]!).val * 2 ^ (64 - r) % 2 ^ 64 := by
  have hdrop : l.drop q = l[q]! :: l[q + 1]! :: l.drop (q + 2) := by
    rw [List.drop_eq_getElem_cons (by omega), List.drop_eq_getElem_cons hq,
      getElem!_pos l q (by omega), getElem!_pos l (q + 1) hq]
  have hv : limbsVal l / 2 ^ (64 * q) = (l[q]!).val + 2 ^ 64 * ((l[q + 1]!).val +
      2 ^ 64 * limbsVal (l.drop (q + 2))) := by
    rw [← limbsVal_drop, hdrop, limbsVal_cons, limbsVal_cons]
  have hax := u64_lt (l[q]!)
  set a := (l[q]!).val
  set b := (l[q + 1]!).val
  set T := b + 2 ^ 64 * limbsVal (l.drop (q + 2)) with hT
  have h64 : (2 : ℕ) ^ 64 = 2 ^ (64 - r) * 2 ^ r := by rw [← pow_add]; congr 1; omega
  have hab : a / 2 ^ r < 2 ^ (64 - r) := Nat.div_lt_of_lt_mul (by rw [mul_comm, ← h64]; exact hax)
  have step1 : limbsVal l / 2 ^ (64 * q + r) = a / 2 ^ r + 2 ^ (64 - r) * T := by
    rw [pow_add, ← Nat.div_div_eq_div_mul, hv,
      show a + 2 ^ 64 * T = a + 2 ^ r * (2 ^ (64 - r) * T) by rw [h64]; ring,
      Nat.add_mul_div_left _ _ (by positivity)]
  have step3 : T % 2 ^ r = b % 2 ^ r := by
    rw [hT, show 2 ^ 64 * limbsVal (l.drop (q + 2)) =
      2 ^ r * (2 ^ (64 - r) * limbsVal (l.drop (q + 2))) by rw [h64]; ring,
      Nat.add_mul_mod_self_left]
  have step4 : b * 2 ^ (64 - r) % 2 ^ 64 = b % 2 ^ r * 2 ^ (64 - r) := by
    rw [show (2 : ℕ) ^ 64 = 2 ^ r * 2 ^ (64 - r) by rw [h64, mul_comm], Nat.mul_mod_mul_right]
  rw [step1, step4, h64, add_mul_mod_mul hab (by positivity), step3,
    Nat.mul_comm (2 ^ (64 - r)) (b % 2 ^ r)]

/-- Limbs zero from `q` on hold what the limbs below `q` do. -/
theorem limbsVal_of_zero_from : ∀ (l : List Std.U64) (q : ℕ),
    (∀ j, q ≤ j → j < l.length → (l[j]!).val = 0) → limbsVal l = limbsVal (l.take q)
  | [], _, _ => by rw [List.take_nil]
  | x :: xs, 0, h => by
    have hx : x.val = 0 := h 0 le_rfl (by simp)
    have ih := limbsVal_of_zero_from xs 0 (fun j _ hj => by
      simpa using h (j + 1) (by omega) (by simp; omega))
    simp [limbsVal, hx, ih]
  | x :: xs, q + 1, h => by
    have ih := limbsVal_of_zero_from xs q (fun j hj hjl => by
      simpa using h (j + 1) (by omega) (by simp; omega))
    simp only [List.take_succ_cons, limbsVal, ih]

/-- Limbs zero from `top` on, the limb below `top` nonzero: a positive number below `2^(64 top)`,
whose highest bit is that limb's at its weight. -/
theorem top_limb (l : List Std.U64) (hl : l.length = 34) (top : ℕ) (htop : 0 < top)
    (h34 : top ≤ 34) (hz : ∀ j, top ≤ j → j < 34 → (l[j]!).val = 0)
    (hnz : (l[top - 1]!).val ≠ 0) :
    0 < limbsVal l ∧ limbsVal l < 2 ^ (64 * top) ∧
      Nat.log 2 (limbsVal l) = 64 * (top - 1) + Nat.log 2 (l[top - 1]!).val := by
  have hv : limbsVal l = limbsVal (l.take top) :=
    limbsVal_of_zero_from l top (fun j h1 h2 => hz j h1 (by omega))
  set x := (l[top - 1]!).val with hxdef
  set P := 2 ^ (64 * (top - 1)) with hP
  set A := limbsVal (l.take (top - 1)) with hA
  have hAlt : A < P := by
    have := limbsVal_lt (l.take (top - 1))
    rwa [List.length_take, min_eq_left (by omega)] at this
  have hval : limbsVal l = A + P * x := by
    have h := limbsVal_mod l (top - 1) 64 (by omega) le_rfl
    rw [Nat.mod_eq_of_lt (u64_lt _), show 64 * (top - 1) + 64 = 64 * top by omega,
      ← limbsVal_take, ← hv] at h
    exact h
  have hxl : x < 2 ^ 64 := u64_lt _
  have hlx1 : 2 ^ Nat.log 2 x ≤ x := Nat.pow_log_le_self 2 hnz
  have hlx2 : x < 2 ^ (Nat.log 2 x + 1) := Nat.lt_pow_succ_log_self (by norm_num) x
  have hPpos : 0 < P := by positivity
  have hPx : P * 2 ^ Nat.log 2 x ≤ P * x := Nat.mul_le_mul_left _ hlx1
  have hPx1 : P * (x + 1) ≤ P * 2 ^ (Nat.log 2 x + 1) := Nat.mul_le_mul_left _ hlx2
  have hPx2 : P * (x + 1) ≤ P * 2 ^ 64 := Nat.mul_le_mul_left _ (by omega)
  have hlow : A + P * x < P * (x + 1) :=
    calc A + P * x < P + P * x := Nat.add_lt_add_right hAlt _
      _ = P * (x + 1) := by ring
  refine ⟨?_, ?_, ?_⟩
  · rw [hval]
    exact lt_of_lt_of_le (Nat.mul_pos hPpos (Nat.pos_of_ne_zero hnz)) (Nat.le_add_left _ _)
  · rw [hval]
    calc A + P * x < P * 2 ^ 64 := lt_of_lt_of_le hlow hPx2
      _ = 2 ^ (64 * top) := by rw [hP, ← pow_add]; congr 1; omega
  · rw [hval]
    apply Nat.log_eq_of_pow_le_of_lt_pow
    · rw [pow_add]
      exact le_trans hPx (Nat.le_add_left _ _)
    · rw [show 64 * (top - 1) + Nat.log 2 x + 1 = 64 * (top - 1) + (Nat.log 2 x + 1) by ring,
        pow_add]
      exact lt_of_lt_of_le hlow hPx1

end Rime.Facts
