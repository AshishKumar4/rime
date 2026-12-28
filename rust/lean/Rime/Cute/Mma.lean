import RimeCute.Funs
import Rime.Cute.Storage
import Rime.Cute.Subbyte

/-!
# CuTe `MmaAtom` and `TiledMma` geometry & Blackwell TMEM columns (`rime_cute::mma`)

Unbounded Lean 4 proofs over `rime_cute::mma` covering Ampere/Ada `mma.sync`, Hopper `wgmma`,
and Blackwell `tcgen05.mma`:
- `mma_atom_mma_sync_spec`: every `MmaOperandType` produces `m = 16, n = 8, k * elemBits = 256`.
- `mma_atom_threads_spec` / `mma_atom_cta_group_spec` / `mma_atom_tmem_accum_columns_spec`:
  exact hardware thread participation (`32`/`128`), CTA cooperation (`1`/`cta_group`), and
  per-CTA TMEM accumulator column footprint (`n / 2` for 2-CTA M128, `n` for other `tcgen05`, `0` otherwise).
- `tiled_mma_new_spec`: exact positivity contract (`TiledMmaOk`).
- `tiled_mma_tile_mnk_spec` / `tiled_mma_consumer_threads_spec` / `tiled_mma_tmem_columns_spec`:
  exact tile dimensions, consumer thread count, and per-CTA Blackwell TMEM column count
  (including M64 two-band lane pairing `⌈rows / 2⌉`), with mutually exclusive exact overflow conditions.
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-- Bit width of an `MmaOperandType`. -/
def mmaOperandBitsNat : mma.MmaOperandType → ℕ
  | .Bf16 | .F16 => 16
  | .Tf32 => 32
  | .Fp8 => 8
  | .NvFp4 | .MxFp4 => 4

/-- Threads participating in one MMA atom (`32` for `MmaSync`, `128` for `Wgmma`/`Tcgen05`). -/
def atomThreadsNat (a : mma.MmaAtom) : ℕ :=
  match a.kind with
  | .MmaSync => 32
  | .Wgmma => 128
  | .Tcgen05 _ _ => 128

/-- Cooperating CTA count for one MMA atom. -/
def atomCtaGroupNat (a : mma.MmaAtom) : ℕ :=
  match a.kind with
  | .MmaSync => 1
  | .Wgmma => 1
  | .Tcgen05 g _ => g.val

/-- Per-CTA TMEM accumulator columns for one D tile. -/
def tmemAccumColsNat (a : mma.MmaAtom) : ℕ :=
  match a.kind with
  | .MmaSync => 0
  | .Wgmma => 0
  | .Tcgen05 g _ => if g.val = 2 ∧ a.m.val = 128 then a.n.val / 2 else a.n.val

/-- TMEM lane-band factor: M64 destinations pair at lane bases 0 and 16 (`⌈rows / 2⌉`). -/
def tmemBandsNat (m rows : ℕ) : ℕ :=
  if m = 64 then (rows + 1) / 2 else rows

/-- Positivity invariant enforced by `TiledMma::new`. -/
def TiledMmaOk (t : mma.TiledMma) : Prop :=
  0 < t.atom.m.val ∧ 0 < t.atom.n.val ∧ 0 < t.atom.k.val ∧
  0 < (t.atom_grid.val[0]!).val ∧ 0 < (t.atom_grid.val[1]!).val ∧ 0 < (t.atom_grid.val[2]!).val ∧
  0 < (t.val_reps.val[0]!).val ∧ 0 < (t.val_reps.val[1]!).val ∧ 0 < (t.val_reps.val[2]!).val

private theorem u32_val_le_max_mma (x : U32) : x.val ≤ U32.max := by
  have h : x.val < 2 ^ 32 := by scalar_tac
  rw [U32.max_eq]; omega

private theorem array3_get_val (arr : Array U32 3#usize) (i : Usize) (hi : i.val < 3) :
    Array.index_usize arr i ⦃ v => v = arr.val[i.val]! ⦄ := by
  have hlen : arr.val.length = 3 := arr.property
  step with Array.index_usize_spec as ⟨v, hv⟩
  rw [getElem!_pos arr.val i.val (by omega), hv]

/-- `MmaAtom::mma_sync` produces `m = 16, n = 8` with `k * elemBits = 256` for every operand type. -/
theorem mma_atom_mma_sync_spec (op : mma.MmaOperandType) :
    mma.MmaAtom.mma_sync op ⦃ a =>
      a.kind = .MmaSync ∧ a.operand_type = op ∧
      a.m.val = 16 ∧ a.n.val = 8 ∧
      a.k.val * mmaOperandBitsNat op = 256 ⦄ := by
  have h16 : (16#u32).val ≠ 0 := by show 16 ≠ 0; omega
  have h32 : (32#u32).val ≠ 0 := by show 32 ≠ 0; omega
  have h8 : (8#u32).val ≠ 0 := by show 8 ≠ 0; omega
  have h4 : (4#u32).val ≠ 0 := by show 4 ≠ 0; omega
  cases op <;>
    unfold mma.MmaAtom.mma_sync mma.MmaOperandType.elem_bits subbyte.ElementBits.bits mmaOperandBitsNat <;>
    simp only [bind_ok]
  · apply WP.spec_bind (U32.div_spec 256#u32 h16); intro k hk; rw [WP.spec_ok]; refine ⟨rfl, rfl, rfl, rfl, ?_⟩; rw [hk]; rfl
  · apply WP.spec_bind (U32.div_spec 256#u32 h16); intro k hk; rw [WP.spec_ok]; refine ⟨rfl, rfl, rfl, rfl, ?_⟩; rw [hk]; rfl
  · apply WP.spec_bind (U32.div_spec 256#u32 h32); intro k hk; rw [WP.spec_ok]; refine ⟨rfl, rfl, rfl, rfl, ?_⟩; rw [hk]; rfl
  · apply WP.spec_bind (U32.div_spec 256#u32 h8); intro k hk; rw [WP.spec_ok]; refine ⟨rfl, rfl, rfl, rfl, ?_⟩; rw [hk]; rfl
  · apply WP.spec_bind (U32.div_spec 256#u32 h4); intro k hk; rw [WP.spec_ok]; refine ⟨rfl, rfl, rfl, rfl, ?_⟩; rw [hk]; rfl
  · apply WP.spec_bind (U32.div_spec 256#u32 h4); intro k hk; rw [WP.spec_ok]; refine ⟨rfl, rfl, rfl, rfl, ?_⟩; rw [hk]; rfl

/-- `MmaAtom::wgmma` produces a `Wgmma` atom with `m = 64` and exact `(operand_type, n, k)`. -/
theorem mma_atom_wgmma_spec (op : mma.MmaOperandType) (n k : U32) :
    mma.MmaAtom.wgmma op n k ⦃ a =>
      a.kind = .Wgmma ∧ a.operand_type = op ∧ a.m.val = 64 ∧ a.n = n ∧ a.k = k ⦄ := by
  simp [mma.MmaAtom.wgmma, WP.spec_ok]

/-- `MmaAtom::tcgen05` produces a `Tcgen05` atom with exact `(cta_group, block_scaled, operand_type, m, n, k)`. -/
theorem mma_atom_tcgen05_spec (op : mma.MmaOperandType) (cta_group : U8)
    (m n k : U32) (block_scaled : Bool) :
    mma.MmaAtom.tcgen05 op cta_group m n k block_scaled ⦃ a =>
      a.kind = .Tcgen05 cta_group block_scaled ∧ a.operand_type = op ∧
      a.m = m ∧ a.n = n ∧ a.k = k ⦄ := by
  simp [mma.MmaAtom.tcgen05, WP.spec_ok]

/-- `MmaAtom::threads` returns `32` for `MmaSync` and `128` for `Wgmma`/`Tcgen05`. -/
@[step]
theorem mma_atom_threads_spec (a : mma.MmaAtom) :
    mma.MmaAtom.threads a ⦃ t => t.val = atomThreadsNat a ⦄ := by
  cases hk : a.kind <;> simp [mma.MmaAtom.threads, atomThreadsNat, hk, WP.spec_ok]

/-- `MmaAtom::cta_group` returns `1` for `MmaSync`/`Wgmma` and `cta_group` for `Tcgen05`. -/
theorem mma_atom_cta_group_spec (a : mma.MmaAtom) :
    mma.MmaAtom.cta_group a ⦃ g => g.val = atomCtaGroupNat a ⦄ := by
  unfold mma.MmaAtom.cta_group atomCtaGroupNat
  cases a.kind with
  | MmaSync => simp [WP.spec_ok]
  | Wgmma => simp [WP.spec_ok]
  | Tcgen05 cg bs =>
    simp only [WP.spec_ok]
    have hlt : cg.val < 2 ^ 8 := by scalar_tac
    rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq, Nat.mod_eq_of_lt (by omega)]

/-- `MmaAtom::tmem_accum_columns` returns `0` outside `Tcgen05`, `n / 2` for 2-CTA M128, and `n` otherwise. -/
@[step]
theorem mma_atom_tmem_accum_columns_spec (a : mma.MmaAtom) :
    mma.MmaAtom.tmem_accum_columns a ⦃ c => c.val = tmemAccumColsNat a ⦄ := by
  unfold mma.MmaAtom.tmem_accum_columns tmemAccumColsNat
  cases hk : a.kind with
  | MmaSync => simp [WP.spec_ok]
  | Wgmma => simp [WP.spec_ok]
  | Tcgen05 cg bs =>
    dsimp only
    by_cases h2 : cg = 2#u8
    · subst h2
      change (if a.m = 128#u32 then a.n / 2#u32 else ok a.n) ⦃ c =>
        c.val = if (2#u8).val = 2 ∧ a.m.val = 128 then a.n.val / 2 else a.n.val ⦄
      by_cases hm : a.m = 128#u32
      · rw [ite_eq_left hm]
        have hnz : (2#u32).val ≠ 0 := by show 2 ≠ 0; omega
        apply WP.spec_mono (U32.div_spec a.n hnz)
        intro q hq
        have hmv : a.m.val = 128 := by rw [hm]; rfl
        have h2v : (2#u8).val = 2 := rfl
        rw [hq, h2v, hmv, ite_eq_left ⟨rfl, rfl⟩]; rfl
      · rw [ite_eq_right hm, WP.spec_ok]
        have hmv : a.m.val ≠ 128 := fun h => hm (UScalar.eq_of_val_eq h)
        have hne : ¬((2#u8).val = 2 ∧ a.m.val = 128) := fun h => hmv h.2
        rw [ite_eq_right hne]
    · have h2v : cg.val ≠ 2 := fun h => h2 (UScalar.eq_of_val_eq h)
      have hne : ¬(cg.val = 2 ∧ a.m.val = 128) := fun h => h2v h.1
      split
      · exact absurd rfl h2
      · simp [hne, WP.spec_ok]

/-- `TiledMma::new` accepts `(atom, atom_grid, val_reps)` iff all 9 extents/factors are positive. -/
theorem tiled_mma_new_spec (atom : mma.MmaAtom)
    (atom_grid val_reps : Array U32 3#usize) :
    mma.TiledMma.new atom atom_grid val_reps ⦃ r =>
      match r with
      | none => ¬TiledMmaOk { atom, atom_grid, val_reps }
      | some tm => TiledMmaOk tm ∧ tm = { atom, atom_grid, val_reps } ⦄ := by
  have hpos_iff : ∀ x : U32, x ≠ 0#u32 ↔ 0 < x.val := fun x =>
    ⟨fun h => by by_contra h0; apply h; apply UScalar.eq_of_val_eq; change x.val = 0; omega,
     fun h heq => by
       have h0 : x.val = 0 := by rw [heq]; rfl
       omega⟩
  unfold mma.TiledMma.new
  by_cases hm : atom.m = 0#u32
  · simp only [hm, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have h0 : (0#u32).val = 0 := rfl
    omega
  simp only [hm, ↓reduceIte]
  by_cases hn : atom.n = 0#u32
  · simp only [hn, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have h0 : (0#u32).val = 0 := rfl
    omega
  simp only [hn, ↓reduceIte]
  by_cases hk : atom.k = 0#u32
  · simp only [hk, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have h0 : (0#u32).val = 0 := rfl
    omega
  simp only [hk, ↓reduceIte]
  step with array3_get_val atom_grid 0#usize (by show 0 < 3; omega) as ⟨g0, hg0⟩
  by_cases hg0z : g0 = 0#u32
  · simp only [hg0z, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have : (atom_grid.val[0]!).val = 0 := by rw [← hg0, hg0z]; rfl
    omega
  simp only [hg0z, ↓reduceIte]
  step with array3_get_val atom_grid 1#usize (by show 1 < 3; omega) as ⟨g1, hg1⟩
  by_cases hg1z : g1 = 0#u32
  · simp only [hg1z, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have : (atom_grid.val[1]!).val = 0 := by rw [← hg1, hg1z]; rfl
    omega
  simp only [hg1z, ↓reduceIte]
  step with array3_get_val atom_grid 2#usize (by show 2 < 3; omega) as ⟨g2, hg2⟩
  by_cases hg2z : g2 = 0#u32
  · simp only [hg2z, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have : (atom_grid.val[2]!).val = 0 := by rw [← hg2, hg2z]; rfl
    omega
  simp only [hg2z, ↓reduceIte]
  step with array3_get_val val_reps 0#usize (by show 0 < 3; omega) as ⟨r0, hr0⟩
  by_cases hr0z : r0 = 0#u32
  · simp only [hr0z, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have : (val_reps.val[0]!).val = 0 := by rw [← hr0, hr0z]; rfl
    omega
  simp only [hr0z, ↓reduceIte]
  step with array3_get_val val_reps 1#usize (by show 1 < 3; omega) as ⟨r1, hr1⟩
  by_cases hr1z : r1 = 0#u32
  · simp only [hr1z, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have : (val_reps.val[1]!).val = 0 := by rw [← hr1, hr1z]; rfl
    omega
  simp only [hr1z, ↓reduceIte]
  step with array3_get_val val_reps 2#usize (by show 2 < 3; omega) as ⟨r2, hr2⟩
  by_cases hr2z : r2 = 0#u32
  · simp only [hr2z, ↓reduceIte, WP.spec_ok, TiledMmaOk]
    have : (val_reps.val[2]!).val = 0 := by rw [← hr2, hr2z]; rfl
    omega
  simp only [hr2z, ↓reduceIte, WP.spec_ok]
  refine ⟨⟨(hpos_iff _).mp hm, (hpos_iff _).mp hn, (hpos_iff _).mp hk, ?_, ?_, ?_, ?_, ?_, ?_⟩, trivial⟩
  · rw [← hg0]; exact (hpos_iff _).mp hg0z
  · rw [← hg1]; exact (hpos_iff _).mp hg1z
  · rw [← hg2]; exact (hpos_iff _).mp hg2z
  · rw [← hr0]; exact (hpos_iff _).mp hr0z
  · rw [← hr1]; exact (hpos_iff _).mp hr1z
  · rw [← hr2]; exact (hpos_iff _).mp hr2z

/-- `TiledMma::tile_mnk` computes exact `[m * g0 * r0, n * g1 * r1, k * g2 * r2]`, returning
`none` iff an intermediate or final tile product exceeds `u32::MAX` (mutually exclusive). -/
theorem tiled_mma_tile_mnk_spec (self : mma.TiledMma) :
    mma.TiledMma.tile_mnk self ⦃ r =>
      let m := self.atom.m.val
      let n := self.atom.n.val
      let k := self.atom.k.val
      let g0 := (self.atom_grid.val[0]!).val
      let g1 := (self.atom_grid.val[1]!).val
      let g2 := (self.atom_grid.val[2]!).val
      let r0 := (self.val_reps.val[0]!).val
      let r1 := (self.val_reps.val[1]!).val
      let r2 := (self.val_reps.val[2]!).val
      match r with
      | none =>
          U32.max < m * g0 ∨ U32.max < m * g0 * r0 ∨
          U32.max < n * g1 ∨ U32.max < n * g1 * r1 ∨
          U32.max < k * g2 ∨ U32.max < k * g2 * r2
      | some tile =>
          m * g0 ≤ U32.max ∧ m * g0 * r0 ≤ U32.max ∧
          n * g1 ≤ U32.max ∧ n * g1 * r1 ≤ U32.max ∧
          k * g2 ≤ U32.max ∧ k * g2 * r2 ≤ U32.max ∧
          (tile.val[0]!).val = m * g0 * r0 ∧
          (tile.val[1]!).val = n * g1 * r1 ∧
          (tile.val[2]!).val = k * g2 * r2 ⦄ := by
  unfold mma.TiledMma.tile_mnk
  step with array3_get_val self.atom_grid 0#usize (by show 0 < 3; omega) as ⟨g0, hg0⟩
  simp only [lift, bind_ok]
  cases hm0 : U32.checked_mul self.atom.m g0 with
  | none =>
    rw [WP.spec_ok]; left; have h := u32_checked_mul_none hm0; rwa [hg0] at h
  | some tm =>
    have htm := u32_checked_mul_some hm0
    have htm_le : self.atom.m.val * (self.atom_grid.val[0]!).val ≤ U32.max := by
      rw [← hg0, ← htm]; exact u32_val_le_max_mma tm
    dsimp only
    step with array3_get_val self.val_reps 0#usize (by show 0 < 3; omega) as ⟨r0, hr0⟩
    cases hm1 : U32.checked_mul tm r0 with
    | none =>
      rw [WP.spec_ok]; right; left
      have h := u32_checked_mul_none hm1; rwa [htm, hg0, hr0] at h
    | some tm1 =>
      have htm1 := u32_checked_mul_some hm1
      have htm1_le : self.atom.m.val * (self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val ≤ U32.max := by
        rw [← hg0, ← hr0, ← htm, ← htm1]; exact u32_val_le_max_mma tm1
      dsimp only
      step with array3_get_val self.atom_grid 1#usize (by show 1 < 3; omega) as ⟨g1, hg1⟩
      cases hn0 : U32.checked_mul self.atom.n g1 with
      | none =>
        rw [WP.spec_ok]; right; right; left
        have h := u32_checked_mul_none hn0; rwa [hg1] at h
      | some tn =>
        have htn := u32_checked_mul_some hn0
        have htn_le : self.atom.n.val * (self.atom_grid.val[1]!).val ≤ U32.max := by
          rw [← hg1, ← htn]; exact u32_val_le_max_mma tn
        dsimp only
        step with array3_get_val self.val_reps 1#usize (by show 1 < 3; omega) as ⟨r1, hr1⟩
        cases hn1 : U32.checked_mul tn r1 with
        | none =>
          rw [WP.spec_ok]; right; right; right; left
          have h := u32_checked_mul_none hn1; rwa [htn, hg1, hr1] at h
        | some tn1 =>
          have htn1 := u32_checked_mul_some hn1
          have htn1_le : self.atom.n.val * (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val ≤ U32.max := by
            rw [← hg1, ← hr1, ← htn, ← htn1]; exact u32_val_le_max_mma tn1
          dsimp only
          step with array3_get_val self.atom_grid 2#usize (by show 2 < 3; omega) as ⟨g2, hg2⟩
          cases hk0 : U32.checked_mul self.atom.k g2 with
          | none =>
            rw [WP.spec_ok]; right; right; right; right; left
            have h := u32_checked_mul_none hk0; rwa [hg2] at h
          | some tk =>
            have htk := u32_checked_mul_some hk0
            have htk_le : self.atom.k.val * (self.atom_grid.val[2]!).val ≤ U32.max := by
              rw [← hg2, ← htk]; exact u32_val_le_max_mma tk
            dsimp only
            step with array3_get_val self.val_reps 2#usize (by show 2 < 3; omega) as ⟨r2, hr2⟩
            cases hk1 : U32.checked_mul tk r2 with
            | none =>
              rw [WP.spec_ok]; right; right; right; right; right
              have h := u32_checked_mul_none hk1; rwa [htk, hg2, hr2] at h
            | some tk1 =>
              have htk1 := u32_checked_mul_some hk1
              have htk1_le : self.atom.k.val * (self.atom_grid.val[2]!).val * (self.val_reps.val[2]!).val ≤ U32.max := by
                rw [← hg2, ← hr2, ← htk, ← htk1]; exact u32_val_le_max_mma tk1
              rw [WP.spec_ok]
              refine ⟨htm_le, htm1_le, htn_le, htn1_le, htk_le, htk1_le, ?_, ?_, ?_⟩
              · simp [Array.make, htm1, htm, hg0, hr0]
              · simp [Array.make, htn1, htn, hg1, hr1]
              · simp [Array.make, htk1, htk, hg2, hr2]

/-- `TiledMma::consumer_threads` computes `g0 * g1 * g2 * atom.threads()`, returning `none`
iff a prefix or total thread count exceeds `u32::MAX` (mutually exclusive). -/
theorem tiled_mma_consumer_threads_spec (self : mma.TiledMma) :
    mma.TiledMma.consumer_threads self ⦃ r =>
      let g0 := (self.atom_grid.val[0]!).val
      let g1 := (self.atom_grid.val[1]!).val
      let g2 := (self.atom_grid.val[2]!).val
      let th := atomThreadsNat self.atom
      match r with
      | none => U32.max < g0 * g1 ∨ U32.max < g0 * g1 * g2 ∨ U32.max < g0 * g1 * g2 * th
      | some tot =>
          g0 * g1 ≤ U32.max ∧ g0 * g1 * g2 ≤ U32.max ∧ tot.val = g0 * g1 * g2 * th ⦄ := by
  unfold mma.TiledMma.consumer_threads
  step with array3_get_val self.atom_grid 0#usize (by show 0 < 3; omega) as ⟨g0, hg0⟩
  step with array3_get_val self.atom_grid 1#usize (by show 1 < 3; omega) as ⟨g1, hg1⟩
  simp only [lift, bind_ok]
  cases hm0 : U32.checked_mul g0 g1 with
  | none =>
    rw [WP.spec_ok]; left; have h := u32_checked_mul_none hm0; rwa [hg0, hg1] at h
  | some g =>
    have hg := u32_checked_mul_some hm0
    have hg_le : (self.atom_grid.val[0]!).val * (self.atom_grid.val[1]!).val ≤ U32.max := by
      rw [← hg0, ← hg1, ← hg]; exact u32_val_le_max_mma g
    dsimp only
    step with array3_get_val self.atom_grid 2#usize (by show 2 < 3; omega) as ⟨g2, hg2⟩
    cases hm1 : U32.checked_mul g g2 with
    | none =>
      rw [WP.spec_ok]; right; left
      have h := u32_checked_mul_none hm1; rwa [hg, hg0, hg1, hg2] at h
    | some gp =>
      have hgp := u32_checked_mul_some hm1
      have hgp_le : (self.atom_grid.val[0]!).val * (self.atom_grid.val[1]!).val * (self.atom_grid.val[2]!).val ≤ U32.max := by
        rw [← hg0, ← hg1, ← hg2, ← hg, ← hgp]; exact u32_val_le_max_mma gp
      dsimp only
      step with mma_atom_threads_spec self.atom as ⟨th, hth⟩
      cases hm2 : U32.checked_mul gp th with
      | none =>
        right; right; have h := u32_checked_mul_none hm2; rwa [hgp, hg, hg0, hg1, hg2, hth] at h
      | some tot =>
        have htot := u32_checked_mul_some hm2
        exact ⟨hg_le, hgp_le, by rw [htot, hgp, hg, hg0, hg1, hg2, hth]⟩

/-- `TiledMma::tmem_columns` returns `some 0` when the atom uses no TMEM (`MmaSync`/`Wgmma` or
`tmem_accum_columns = 0`), and otherwise computes exact `cols * bands * g1 * r1 * g2 * accum_buffers`
with M64 band pairing `bands = ⌈(g0 * r0) / 2⌉` and mutually exclusive exact overflow conditions. -/
theorem tiled_mma_tmem_columns_spec (self : mma.TiledMma) (accum_buffers : U32) :
    mma.TiledMma.tmem_columns self accum_buffers ⦃ r =>
      let cols := tmemAccumColsNat self.atom
      let g0 := (self.atom_grid.val[0]!).val
      let g1 := (self.atom_grid.val[1]!).val
      let g2 := (self.atom_grid.val[2]!).val
      let r0 := (self.val_reps.val[0]!).val
      let r1 := (self.val_reps.val[1]!).val
      let bands := tmemBandsNat self.atom.m.val (g0 * r0)
      match r with
      | none =>
          0 < cols ∧
            (U32.max < g0 * r0 ∨
             U32.max < cols * bands ∨
             U32.max < cols * bands * g1 ∨
             U32.max < cols * bands * g1 * r1 ∨
             U32.max < cols * bands * g1 * r1 * g2 ∨
             U32.max < cols * bands * g1 * r1 * g2 * accum_buffers.val)
      | some tot =>
          (cols = 0 ∧ tot.val = 0) ∨
          (0 < cols ∧
            g0 * r0 ≤ U32.max ∧
            cols * bands ≤ U32.max ∧
            cols * bands * g1 ≤ U32.max ∧
            cols * bands * g1 * r1 ≤ U32.max ∧
            cols * bands * g1 * r1 * g2 ≤ U32.max ∧
            tot.val = cols * bands * g1 * r1 * g2 * accum_buffers.val) ⦄ := by
  unfold mma.TiledMma.tmem_columns
  step with mma_atom_tmem_accum_columns_spec self.atom as ⟨cols, hcols⟩
  by_cases hcz : cols = 0#u32
  · simp only [hcz, ↓reduceIte, WP.spec_ok]
    left; exact ⟨by rw [← hcols, hcz]; rfl, rfl⟩
  have hcpos : 0 < tmemAccumColsNat self.atom := by
    rw [← hcols]; by_contra h0; apply hcz; apply UScalar.eq_of_val_eq; change cols.val = 0; omega
  simp only [hcz, ↓reduceIte]
  step with array3_get_val self.atom_grid 0#usize (by show 0 < 3; omega) as ⟨g0, hg0⟩
  step with array3_get_val self.val_reps 0#usize (by show 0 < 3; omega) as ⟨r0, hr0⟩
  simp only [lift, bind_ok]
  cases hrows : U32.checked_mul g0 r0 with
  | none =>
    rw [WP.spec_ok]
    refine ⟨hcpos, Or.inl ?_⟩
    have h := u32_checked_mul_none hrows; rwa [hg0, hr0] at h
  | some rows =>
    have hrv := u32_checked_mul_some hrows
    have hrv_eq : rows.val = (self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val := by
      rw [hrv, hg0, hr0]
    have hrv_le : (self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val ≤ U32.max := by
      rw [← hrv_eq]; exact u32_val_le_max_mma rows
    dsimp only
    have hbands_spec :
        (if self.atom.m = 64#u32 then core.num.U32.div_ceil rows 2#u32 else ok rows) ⦃ b =>
          b.val = tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) ⦄ := by
      unfold tmemBandsNat
      by_cases hm64 : self.atom.m = 64#u32
      · simp only [hm64, ↓reduceIte]
        step as ⟨b, hb⟩
        rw [hb, show (64#u32).val = 64 from rfl, ite_eq_left rfl, Nat.ceilDiv_eq_add_pred_div, hrv_eq]
        congr 1
      · have hm64v : self.atom.m.val ≠ 64 := fun h => hm64 (UScalar.eq_of_val_eq h)
        simp only [hm64, hm64v, ↓reduceIte, WP.spec_ok, hrv_eq]
    apply WP.spec_bind hbands_spec
    intro bands hbands
    cases hm1 : U32.checked_mul cols bands with
    | none =>
      rw [WP.spec_ok]; refine ⟨hcpos, Or.inr (Or.inl ?_)⟩
      have h := u32_checked_mul_none hm1; rwa [hcols, hbands] at h
    | some c1 =>
      have hc1 := u32_checked_mul_some hm1
      have hc1_eq : c1.val = tmemAccumColsNat self.atom *
          tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) := by
        rw [hc1, hcols, hbands]
      have hc1_le : tmemAccumColsNat self.atom *
          tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) ≤ U32.max := by
        rw [← hc1_eq]; exact u32_val_le_max_mma c1
      dsimp only
      step with array3_get_val self.atom_grid 1#usize (by show 1 < 3; omega) as ⟨g1, hg1⟩
      cases hm2 : U32.checked_mul c1 g1 with
      | none =>
        rw [WP.spec_ok]; refine ⟨hcpos, Or.inr (Or.inr (Or.inl ?_))⟩
        have h := u32_checked_mul_none hm2; rwa [hc1_eq, hg1] at h
      | some c2 =>
        have hc2 := u32_checked_mul_some hm2
        have hc2_eq : c2.val = tmemAccumColsNat self.atom *
            tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) *
            (self.atom_grid.val[1]!).val := by
          rw [hc2, hc1_eq, hg1]
        have hc2_le : tmemAccumColsNat self.atom *
            tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) *
            (self.atom_grid.val[1]!).val ≤ U32.max := by
          rw [← hc2_eq]; exact u32_val_le_max_mma c2
        dsimp only
        step with array3_get_val self.val_reps 1#usize (by show 1 < 3; omega) as ⟨r1, hr1⟩
        cases hm3 : U32.checked_mul c2 r1 with
        | none =>
          rw [WP.spec_ok]; refine ⟨hcpos, Or.inr (Or.inr (Or.inr (Or.inl ?_)))⟩
          have h := u32_checked_mul_none hm3; rwa [hc2_eq, hr1] at h
        | some c3 =>
          have hc3 := u32_checked_mul_some hm3
          have hc3_eq : c3.val = tmemAccumColsNat self.atom *
              tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) *
              (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val := by
            rw [hc3, hc2_eq, hr1]
          have hc3_le : tmemAccumColsNat self.atom *
              tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) *
              (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val ≤ U32.max := by
            rw [← hc3_eq]; exact u32_val_le_max_mma c3
          dsimp only
          step with array3_get_val self.atom_grid 2#usize (by show 2 < 3; omega) as ⟨g2, hg2⟩
          cases hm4 : U32.checked_mul c3 g2 with
          | none =>
            rw [WP.spec_ok]; refine ⟨hcpos, Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_))))⟩
            have h := u32_checked_mul_none hm4; rwa [hc3_eq, hg2] at h
          | some c4 =>
            have hc4 := u32_checked_mul_some hm4
            have hc4_eq : c4.val = tmemAccumColsNat self.atom *
                tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) *
                (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val * (self.atom_grid.val[2]!).val := by
              rw [hc4, hc3_eq, hg2]
            have hc4_le : tmemAccumColsNat self.atom *
                tmemBandsNat self.atom.m.val ((self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val) *
                (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val * (self.atom_grid.val[2]!).val ≤ U32.max := by
              rw [← hc4_eq]; exact u32_val_le_max_mma c4
            rw [WP.spec_ok]
            cases hm5 : U32.checked_mul c4 accum_buffers with
            | none =>
              refine ⟨hcpos, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_))))⟩
              have h := u32_checked_mul_none hm5; rwa [hc4_eq] at h
            | some tot =>
              right
              have htot := u32_checked_mul_some hm5
              exact ⟨hcpos, hrv_le, hc1_le, hc2_le, hc3_le, hc4_le, by rw [htot, hc4_eq]⟩

/-- `MmaOperandType::elem_bits` maps each hardware MMA operand type to its exact bit width. -/
theorem mma_operand_type_elem_bits_spec (op : mma.MmaOperandType) :
    mma.MmaOperandType.elem_bits op ⦃ e =>
      elemBitsNat e = mmaOperandBitsNat op ⦄ := by
  cases op <;> simp [mma.MmaOperandType.elem_bits, elemBitsNat, mmaOperandBitsNat, WP.spec_ok]

/-- `MmaOperandType::is_block_scaled_fp4` is `true` iff `op` is `NvFp4` or `MxFp4`. -/
theorem mma_operand_type_is_block_scaled_fp4_spec (op : mma.MmaOperandType) :
    mma.MmaOperandType.is_block_scaled_fp4 op ⦃ b =>
      b = true ↔ (op = .NvFp4 ∨ op = .MxFp4) ⦄ := by
  cases op <;> simp [mma.MmaOperandType.is_block_scaled_fp4, WP.spec_ok]

end Rime.Cute
