import RimePtx.Funs
import Rime.Cute.Storage

/-!
# Shared `SmemStorage` lemmas for `RimePtx` planners

`RimePtx` extracts `rime_ptx.rime_cute.storage.SmemStorage` as a distinct Lean type from `RimeCute`'s
`rime_cute.storage.SmemStorage`, which the bare name resolves to under `open rime_ptx`, so every statement
here names the `RimePtx` type in full. This module exports the general `a > 0` specs over the `RimePtx`
extraction using `Rime.Cute.alignUpNat`, so `Recurrence`, `Rows`, `Gemm`, and `Attention` planner
proofs share one set of cursor theorems instead of duplicating private copies.
-/

open Aeneas Aeneas.Std Result rime_ptx Rime.Cute

namespace Rime.Ptx

/-- Invariant of a valid `RimePtx`-extracted `SmemStorage` cursor with positive alignment `a`. -/
def PtxSmemStorageOk (s : rime_ptx.rime_cute.storage.SmemStorage) (a : ℕ) : Prop :=
  s.alignment.val = a ∧ 0 < a ∧ s.end.val % a = 0

private theorem ptx_u32_checked_add_some {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem ptx_u32_checked_add_none {a b : U32} (h : U32.checked_add a b = none) :
    U32.max < a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  omega

private theorem ptx_u32_checked_mul_some {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
theorem ptx_smem_storage_new_spec (alignment : U32) :
    rime_ptx.rime_cute.storage.SmemStorage.new alignment ⦃ r =>
      match r with
      | .Err e => alignment.val = 0 ∧ e = .ZeroExtent
      | .Ok s => 0 < alignment.val ∧ s.end.val = 0 ∧ PtxSmemStorageOk s alignment.val ⦄ := by
  unfold rime_ptx.rime_cute.storage.SmemStorage.new
  by_cases hz : alignment = 0#u32
  · simp [hz, WP.spec_ok]
  · have hpos : 0 < alignment.val := by scalar_tac
    simp only [hz, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨hpos, rfl, rfl, hpos, Nat.zero_mod _⟩

@[step]
theorem ptx_smem_storage_bytes_spec (s : rime_ptx.rime_cute.storage.SmemStorage) :
    rime_ptx.rime_cute.storage.SmemStorage.bytes s ⦃ b => b = s.end ⦄ := by
  simp [rime_ptx.rime_cute.storage.SmemStorage.bytes, WP.spec_ok]

theorem ptx_smem_storage_extend_to_spec (s : rime_ptx.rime_cute.storage.SmemStorage) (next : U32) {a : ℕ}
    (hs : PtxSmemStorageOk s a) :
    rime_ptx.rime_cute.storage.SmemStorage.extend_to s next ⦃ p =>
      match p.1 with
      | .Err e => e = .Overflow ∧ p.2 = s ∧ U32.max < alignUpNat next.val a
      | .Ok start =>
          start = s.end ∧ PtxSmemStorageOk p.2 a ∧ p.2.end.val = alignUpNat next.val a ∧
            next.val ≤ p.2.end.val ⦄ := by
  obtain ⟨ha, hpos, _⟩ := hs
  unfold rime_ptx.rime_cute.storage.SmemStorage.extend_to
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
    exact ⟨rfl, rfl, by rw [← hpad]; exact ptx_u32_checked_add_none he⟩
  | some stop =>
    have hend := ptx_u32_checked_add_some he
    rw [hpad] at hend
    rw [WP.spec_ok]
    exact ⟨rfl, ⟨ha, hpos, by rw [hend]; exact alignUpNat_dvd next.val a hpos⟩, hend,
      by rw [hend]; exact alignUpNat_ge next.val a⟩

@[step]
theorem ptx_smem_storage_tile_spec (s : rime_ptx.rime_cute.storage.SmemStorage) (rows columns elem : U32)
    {a : ℕ} (hs : PtxSmemStorageOk s a) :
    rime_ptx.rime_cute.storage.SmemStorage.tile s rows columns elem ⦃ p =>
      match p.1 with
      | .Err e => e = .Overflow ∧ p.2 = s
      | .Ok off =>
          off = s.end ∧ PtxSmemStorageOk p.2 a ∧
            p.2.end.val = s.end.val + alignUpNat (rows.val * columns.val * elem.val) a ∧
            off.val + rows.val * columns.val * elem.val ≤ p.2.end.val ⦄ := by
  unfold rime_ptx.rime_cute.storage.SmemStorage.tile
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
        apply WP.spec_mono (ptx_smem_storage_extend_to_spec s next hs)
        rintro ⟨r, out⟩ h
        cases r with
        | Err e => exact ⟨h.1, h.2.1⟩
        | Ok off =>
          dsimp only at h ⊢
          have hnext : next.val = s.end.val + rows.val * columns.val * elem.val := by
            rw [ptx_u32_checked_add_some he, ptx_u32_checked_mul_some hb, ptx_u32_checked_mul_some hm]
          have hadd : alignUpNat next.val a = s.end.val + alignUpNat (rows.val * columns.val * elem.val) a := by
            rw [hnext]
            exact alignUpNat_add_mul hs.2.1 hs.2.2
          refine ⟨h.1, h.2.1, by rw [h.2.2.1, hadd], ?_⟩
          rw [h.1, ← hnext]
          exact h.2.2.2

@[step]
theorem ptx_smem_storage_overlay_spec (s other : rime_ptx.rime_cute.storage.SmemStorage) {a : ℕ}
    (hs : PtxSmemStorageOk s a) :
    rime_ptx.rime_cute.storage.SmemStorage.overlay s other ⦃ p =>
      match p.1 with
      | .Err e => e = .Overflow ∧ p.2 = s
      | .Ok () =>
          PtxSmemStorageOk p.2 a ∧ s.end.val ≤ p.2.end.val ∧ other.end.val ≤ p.2.end.val ∧
            p.2.end.val = max s.end.val (alignUpNat other.end.val a) ⦄ := by
  unfold rime_ptx.rime_cute.storage.SmemStorage.overlay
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
    apply WP.spec_bind (ptx_smem_storage_extend_to_spec s other.end hs)
    rintro ⟨r, out⟩ h
    rcases r with _ | _
    · simpa [h.2.2.1, max_eq_right hal] using And.intro h.2.1 (And.intro hal h.2.2.2)
    · simpa using And.intro h.1 h.2.1

end Rime.Ptx
