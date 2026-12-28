import RimeCute.Funs

/-!
# Checked shared-memory storage cursor (`rime_cute::storage::SmemStorage`)

Unbounded Lean 4 proofs over the Aeneas-extracted `rime_cute::storage::SmemStorage` operations
for any positive alignment `a > 0`:
- `smem_storage_new_spec`: rejects `alignment = 0`, starts an aligned empty cursor at `0` otherwise.
- `smem_storage_bytes_spec`: returns the cursor's current aligned extent.
- `smem_storage_extend_to_spec`: preserves alignment, rounds up to the least multiple of `a`,
  and leaves the cursor untouched on `u32` overflow.
- `smem_storage_tile_spec`: returns the exact pre-reservation offset `s.end`, advances by
  `alignUpNat (rows * columns * elem) a` (so successive tiles never overlap and each tile fits
  inside `[off, next_end)`), and leaves `s` unchanged on any arithmetic overflow.
- `smem_storage_overlay_spec`: joins two disjoint lifetimes at the larger aligned extent
  `max s.end (alignUpNat other.end a)`, leaving `s` unchanged on overflow.
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-- Least multiple of `a` at least `n` (for `a > 0`). -/
def alignUpNat (n a : ℕ) : ℕ :=
  if n % a = 0 then n else n + (a - n % a)

theorem alignUpNat_ge (n a : ℕ) : n ≤ alignUpNat n a := by
  unfold alignUpNat
  split_ifs <;> omega

theorem alignUpNat_dvd (n a : ℕ) (ha : 0 < a) : alignUpNat n a % a = 0 := by
  unfold alignUpNat
  split_ifs with h
  · exact h
  · have hlt : n % a < a := Nat.mod_lt n ha
    have hmul : (n / a + 1) * a = a * (n / a) + a := by ring
    have hdiv : n + (a - n % a) = (n / a + 1) * a := by
      have := Nat.div_add_mod n a
      omega
    rw [hdiv, Nat.mul_mod_left]

theorem alignUpNat_id {n a : ℕ} (h : n % a = 0) : alignUpNat n a = n := by
  unfold alignUpNat
  simp [h]

theorem alignUpNat_add_mul {s b a : ℕ} (ha : 0 < a) (hs : s % a = 0) :
    alignUpNat (s + b) a = s + alignUpNat b a := by
  have hmod : (s + b) % a = b % a := by
    rw [Nat.add_mod, hs, Nat.zero_add, Nat.mod_mod]
  have hlt : b % a < a := Nat.mod_lt b ha
  unfold alignUpNat
  rw [hmod]
  split_ifs <;> omega

theorem alignUpNat_le {n m a : ℕ} (ha : 0 < a) (hnm : n ≤ m) (hm : m % a = 0) :
    alignUpNat n a ≤ m := by
  unfold alignUpNat
  split_ifs with h
  · exact hnm
  · have hlt : n % a < a := Nat.mod_lt n ha
    have hn : n = a * (n / a) + n % a := (Nat.div_add_mod n a).symm
    have hmd : m = a * (m / a) := by
      have := Nat.div_add_mod m a
      omega
    have hq : n / a < m / a := by
      by_contra hge
      have hge' : m / a ≤ n / a := Nat.le_of_not_lt hge
      have : a * (m / a) ≤ a * (n / a) := Nat.mul_le_mul_left a hge'
      omega
    have hq1 : n / a + 1 ≤ m / a := hq
    have hm1 : a * (n / a + 1) ≤ a * (m / a) := Nat.mul_le_mul_left a hq1
    have hm2 : a * (n / a + 1) = a * (n / a) + a := Nat.mul_succ a (n / a)
    omega

/-- Invariant of a valid `SmemStorage` cursor with positive alignment `a`. -/
def SmemStorageOk (s : storage.SmemStorage) (a : ℕ) : Prop :=
  s.alignment.val = a ∧ 0 < a ∧ s.end.val % a = 0

private theorem u32_checked_add_some {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u32_checked_add_none {a b : U32} (h : U32.checked_add a b = none) :
    U32.max < a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  omega

theorem u32_checked_mul_some {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

theorem u32_checked_mul_none {a b : U32} (h : U32.checked_mul a b = none) :
    U32.max < a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  omega

@[step]
theorem smem_storage_new_spec (alignment : U32) :
    storage.SmemStorage.new alignment ⦃ r =>
      match r with
      | .Err e => alignment.val = 0 ∧ e = .ZeroExtent
      | .Ok s => 0 < alignment.val ∧ s.end.val = 0 ∧ SmemStorageOk s alignment.val ⦄ := by
  unfold storage.SmemStorage.new
  by_cases hz : alignment = 0#u32
  · simp [hz, WP.spec_ok]
  · have hpos : 0 < alignment.val := by scalar_tac
    simp only [hz, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨hpos, rfl, rfl, hpos, Nat.zero_mod _⟩

@[step]
theorem smem_storage_bytes_spec (s : storage.SmemStorage) :
    storage.SmemStorage.bytes s ⦃ b => b = s.end ⦄ := by
  simp [storage.SmemStorage.bytes, WP.spec_ok]

theorem smem_storage_extend_to_spec (s : storage.SmemStorage) (next : U32) {a : ℕ}
    (hs : SmemStorageOk s a) :
    storage.SmemStorage.extend_to s next ⦃ p =>
      match p.1 with
      | .Err e => e = .Overflow ∧ p.2 = s ∧ U32.max < alignUpNat next.val a
      | .Ok start =>
          start = s.end ∧ SmemStorageOk p.2 a ∧ p.2.end.val = alignUpNat next.val a ∧
            next.val ≤ p.2.end.val ⦄ := by
  obtain ⟨ha, hpos, _⟩ := hs
  unfold storage.SmemStorage.extend_to
  apply WP.spec_bind (U32.rem_spec next (by rw [ha]; omega))
  intro rest hr
  rw [ha] at hr
  have hpad_spec :
      (if rest = 0#u32 then ok (0#u32 : U32) else s.alignment - rest) ⦃ pad =>
        next.val + pad.val = alignUpNat next.val a ⦄ := by
    have hlt : rest.val < a := by rw [hr]; exact Nat.mod_lt _ hpos
    by_cases hz : rest = 0#u32
    · have hzero : next.val % a = 0 := by rw [← hr, hz]; rfl
      simp only [hz, ↓reduceIte, WP.spec_ok]
      change next.val + 0 = alignUpNat next.val a
      unfold alignUpNat
      simp [hzero]
    · have hrpos : 0 < rest.val := by scalar_tac
      have hnz : next.val % a ≠ 0 := by omega
      simp only [hz, ↓reduceIte]
      apply WP.spec_mono (UScalar.sub_spec (x := s.alignment) (y := rest) (by omega))
      rintro pad ⟨hp, _⟩
      unfold alignUpNat
      simp only [hnz, ↓reduceIte]
      omega
  apply WP.spec_bind hpad_spec
  intro pad hpad
  simp only [lift, bind_ok]
  cases he : U32.checked_add next pad with
  | none =>
    rw [WP.spec_ok]
    exact ⟨rfl, rfl, by rw [← hpad]; exact u32_checked_add_none he⟩
  | some stop =>
    have hend := u32_checked_add_some he
    rw [hpad] at hend
    rw [WP.spec_ok]
    exact ⟨rfl, ⟨ha, hpos, by rw [hend]; exact alignUpNat_dvd next.val a hpos⟩, hend,
      by rw [hend]; exact alignUpNat_ge next.val a⟩

@[step]
theorem smem_storage_tile_spec (s : storage.SmemStorage) (rows columns elem : U32) {a : ℕ}
    (hs : SmemStorageOk s a) :
    storage.SmemStorage.tile s rows columns elem ⦃ p =>
      match p.1 with
      | .Err e => e = .Overflow ∧ p.2 = s
      | .Ok off =>
          off = s.end ∧ SmemStorageOk p.2 a ∧
            p.2.end.val = s.end.val + alignUpNat (rows.val * columns.val * elem.val) a ∧
            off.val + rows.val * columns.val * elem.val ≤ p.2.end.val ⦄ := by
  unfold storage.SmemStorage.tile
  simp only [lift, bind_ok]
  cases hm : U32.checked_mul rows columns with
  | none => rw [WP.spec_ok]; exact ⟨rfl, rfl⟩
  | some elems =>
    dsimp only
    cases hb : U32.checked_mul elems elem with
    | none => rw [WP.spec_ok]; exact ⟨rfl, rfl⟩
    | some bytes =>
      dsimp only
      cases he : U32.checked_add s.end bytes with
      | none => rw [WP.spec_ok]; exact ⟨rfl, rfl⟩
      | some next =>
        apply WP.spec_mono (smem_storage_extend_to_spec s next hs)
        rintro ⟨r, out⟩ h
        cases r with
        | Err e => exact ⟨h.1, h.2.1⟩
        | Ok off =>
          dsimp only at h ⊢
          have hnext : next.val = s.end.val + rows.val * columns.val * elem.val := by
            rw [u32_checked_add_some he, u32_checked_mul_some hb, u32_checked_mul_some hm]
          have hadd : alignUpNat next.val a = s.end.val + alignUpNat (rows.val * columns.val * elem.val) a := by
            rw [hnext]
            exact alignUpNat_add_mul hs.2.1 hs.2.2
          refine ⟨h.1, h.2.1, by rw [h.2.2.1, hadd], ?_⟩
          rw [h.1, ← hnext]
          exact h.2.2.2

@[step]
theorem smem_storage_overlay_spec (s other : storage.SmemStorage) {a : ℕ}
    (hs : SmemStorageOk s a) :
    storage.SmemStorage.overlay s other ⦃ p =>
      match p.1 with
      | .Err e => e = .Overflow ∧ p.2 = s
      | .Ok () =>
          SmemStorageOk p.2 a ∧ s.end.val ≤ p.2.end.val ∧ other.end.val ≤ p.2.end.val ∧
            p.2.end.val = max s.end.val (alignUpNat other.end.val a) ⦄ := by
  unfold storage.SmemStorage.overlay
  by_cases hle : other.end ≤ s.end
  · have hle' : other.end.val ≤ s.end.val := by scalar_tac
    have hal : alignUpNat other.end.val a ≤ s.end.val := alignUpNat_le hs.2.1 hle' hs.2.2
    simp only [hle, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨hs, le_rfl, hle', (max_eq_left hal).symm⟩
  · have hlt : s.end.val < other.end.val := by scalar_tac
    have hal : s.end.val ≤ alignUpNat other.end.val a :=
      le_trans (le_of_lt hlt) (alignUpNat_ge other.end.val a)
    simp only [hle, ↓reduceIte]
    apply WP.spec_bind (smem_storage_extend_to_spec s other.end hs)
    rintro ⟨r, out⟩ h
    rcases r with _ | _
    · simpa [h.2.2.1, max_eq_right hal] using And.intro h.2.1 (And.intro hal h.2.2.2)
    · simpa using And.intro h.1 h.2.1

end Rime.Cute
