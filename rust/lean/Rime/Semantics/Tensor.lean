import Mathlib.Tactic

/-!
# Tensor coordinates, memory projection, and bijective grid remaps (`Rime.Semantics.Tensor`)

Shared mathematical foundation for the end-to-end `StableHLO/RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS`
semantic equivalence chain:
- Flat global byte memory (`GlobalMem := Nat → UInt8`, matching the global-space projection
  `fun a => m ⟨.global, 0, a⟩` of `NV.Formal.Outcomes`) and per-buffer word memory
  (`WordMem := BufferId → Nat → UInt64`, matching `NV.PTX.Sem.Int` & `Rime.Ptx.Semantics`).
- Row-major multi-dimensional indexing (`ravel` / `unravel`) with proved bijection theorems for
  arbitrary tensor ranks.
- Exact Lean 4 model of `rime_schedule::tile_graph::GridRemap` (`Identity`, `SwizzleGroup`,
  `CausalBandPartition`) with an unbounded mechanization of `swizzle2d_bijective` and
  `gridRemap_bijective`, proving every CTA tile is covered exactly once across all grid dimensions
  and swizzle panel widths.
-/

namespace Rime.Semantics

/-- Logical buffer identifier matching `rime_schedule::ir::BufferId`. -/
abbrev BufferId := Nat

/-- Flat global-address-space byte memory, matching the global projection `a ↦ m ⟨.global, 0, a⟩`
of `NV.Formal.Program` (`NV/Formal/Outcomes.lean`). -/
abbrev GlobalMem := Nat → UInt8

/-- Typed logical memory mapping `(bufferId, linearElemIdx) ↦ value`. -/
abbrev TypedMem (V : Type) := BufferId → Nat → V

/-- Word-level per-buffer memory (`UInt64` words matching `NV.PTX.Sem.Int` & `Rime.Ptx.Semantics`). -/
abbrev WordMem := TypedMem UInt64

/-- Disjointness-checkable layout mapping logical `(BufferId, elemIdx)` into flat global byte
addresses (`GlobalMem`). -/
structure BufferLayout where
  base : BufferId → Nat
  elemBytes : BufferId → Nat
  elemBytes_pos : ∀ b, 0 < elemBytes b

/-- Little-endian read of `k` bytes starting at byte address `addr` in `GlobalMem`. -/
def readLeNat (mem : GlobalMem) (addr : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => (mem addr).toNat + 256 * readLeNat mem (addr + 1) k

/-- Projects flat global byte memory `GlobalMem` to word-level `WordMem` using `layout`. -/
def projectWordMem (layout : BufferLayout) (mem : GlobalMem) : WordMem :=
  fun b idx => UInt64.ofNat (readLeNat mem (layout.base b + idx * layout.elemBytes b) (layout.elemBytes b))

theorem projectWordMem_congr (layout : BufferLayout) {m1 m2 : GlobalMem}
    (h : ∀ a, m1 a = m2 a) : projectWordMem layout m1 = projectWordMem layout m2 := by
  funext b idx
  simp only [projectWordMem]
  congr 1
  suffices ∀ addr k, readLeNat m1 addr k = readLeNat m2 addr k from this _ _
  intro addr k
  induction k generalizing addr with
  | zero => rfl
  | succ k ih => simp [readLeNat, h addr, ih (addr + 1)]

/-! ## Row-major tensor shapes and indexing -/

/-- Total element count of a tensor shape. -/
def shapeSize : List Nat → Nat
  | [] => 1
  | d :: ds => d * shapeSize ds

theorem shapeSize_pos {shape : List Nat} (h : ∀ d ∈ shape, 0 < d) : 0 < shapeSize shape := by
  induction shape with
  | nil => simp [shapeSize]
  | cons d ds ih =>
    simp only [shapeSize]
    exact Nat.mul_pos (h d (by simp)) (ih (fun x hx => h x (by simp [hx])))

/-- 2D row-major linearization `(r, c) ↦ r * n + c`. -/
def ravel2 (n r c : Nat) : Nat := r * n + c

/-- 2D row-major inverse `idx ↦ (idx / n, idx % n)`. -/
def unravel2 (n idx : Nat) : Nat × Nat := (idx / n, idx % n)

theorem ravel2_lt {m n r c : Nat} (hr : r < m) (hc : c < n) : ravel2 n r c < m * n := by
  unfold ravel2
  have h1 : (r + 1) * n ≤ m * n := Nat.mul_le_mul_right n hr
  have h2 : r * n + c < r * n + n := Nat.add_lt_add_left hc (r * n)
  have h3 : r * n + n = (r + 1) * n := by ring
  omega

theorem unravel2_ravel2 {n r c : Nat} (hc : c < n) : unravel2 n (ravel2 n r c) = (r, c) := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le c) hc
  unfold unravel2 ravel2
  ext
  · rw [Nat.mul_comm r n, Nat.mul_add_div hn, Nat.div_eq_of_lt hc, Nat.add_zero]
  · rw [Nat.mul_comm r n, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]

theorem ravel2_unravel2 {n idx : Nat} :
    ravel2 n (unravel2 n idx).1 (unravel2 n idx).2 = idx := by
  unfold ravel2 unravel2
  simpa [Nat.mul_comm] using Nat.div_add_mod idx n

theorem ravel2_inj {n r1 c1 r2 c2 : Nat} (hc1 : c1 < n) (hc2 : c2 < n)
    (h : ravel2 n r1 c1 = ravel2 n r2 c2) : r1 = r2 ∧ c1 = c2 := by
  have h1 := unravel2_ravel2 (r := r1) hc1
  have h2 := unravel2_ravel2 (r := r2) hc2
  rw [h] at h1
  rw [h1] at h2
  exact Prod.mk.inj h2

/-- Arbitrary-rank row-major linearization. -/
def ravel : List Nat → List Nat → Nat
  | [], _ => 0
  | _ :: ds, c :: cs => c * shapeSize ds + ravel ds cs
  | _ :: _, [] => 0

/-- Arbitrary-rank row-major inverse. -/
def unravel : List Nat → Nat → List Nat
  | [], _ => []
  | _ :: ds, idx => (idx / shapeSize ds) :: unravel ds (idx % shapeSize ds)

/-- Valid coordinate vector within `shape`. -/
def InBounds : List Nat → List Nat → Prop
  | [], [] => True
  | d :: ds, c :: cs => c < d ∧ InBounds ds cs
  | _, _ => False

theorem ravel_lt {shape coords : List Nat} (h : InBounds shape coords) :
    ravel shape coords < shapeSize shape := by
  induction shape generalizing coords with
  | nil =>
    cases coords with
    | nil => simp [ravel, shapeSize]
    | cons _ _ => exact False.elim h
  | cons d ds ih =>
    cases coords with
    | nil => exact False.elim h
    | cons c cs =>
      rcases h with ⟨hc, hcs⟩
      have hrest : ravel ds cs < shapeSize ds := ih hcs
      simp only [ravel, shapeSize]
      have h1 : (c + 1) * shapeSize ds ≤ d * shapeSize ds := Nat.mul_le_mul_right _ hc
      have h2 : c * shapeSize ds + shapeSize ds = (c + 1) * shapeSize ds := by ring
      omega

theorem unravel_ravel {shape coords : List Nat} (h : InBounds shape coords) :
    unravel shape (ravel shape coords) = coords := by
  induction shape generalizing coords with
  | nil =>
    cases coords with
    | nil => rfl
    | cons _ _ => exact False.elim h
  | cons d ds ih =>
    cases coords with
    | nil => exact False.elim h
    | cons c cs =>
      rcases h with ⟨hc, hcs⟩
      have hrest : ravel ds cs < shapeSize ds := ravel_lt hcs
      have hpos : 0 < shapeSize ds := Nat.lt_of_le_of_lt (Nat.zero_le _) hrest
      simp only [unravel, ravel]
      have hdiv : (c * shapeSize ds + ravel ds cs) / shapeSize ds = c := by
        rw [Nat.mul_comm c (shapeSize ds), Nat.mul_add_div hpos, Nat.div_eq_of_lt hrest, Nat.add_zero]
      have hmod : (c * shapeSize ds + ravel ds cs) % shapeSize ds = ravel ds cs := by
        rw [Nat.mul_comm c (shapeSize ds), Nat.mul_add_mod, Nat.mod_eq_of_lt hrest]
      rw [hdiv, hmod, ih hcs]

theorem ravel_unravel {shape : List Nat} {idx : Nat} (hidx : idx < shapeSize shape) :
    ravel shape (unravel shape idx) = idx := by
  induction shape generalizing idx with
  | nil =>
    simp only [shapeSize] at hidx
    simp only [ravel]
    omega
  | cons d ds ih =>
    simp only [shapeSize] at hidx
    have hpos : 0 < shapeSize ds := by
      by_contra h0
      have hz : shapeSize ds = 0 := by omega
      rw [hz, Nat.mul_zero] at hidx
      omega
    simp only [ravel, unravel]
    have hmod : idx % shapeSize ds < shapeSize ds := Nat.mod_lt idx hpos
    rw [ih hmod]
    simpa [Nat.mul_comm] using Nat.div_add_mod idx (shapeSize ds)

theorem ravel_inj {shape c1 c2 : List Nat} (h1 : InBounds shape c1) (h2 : InBounds shape c2)
    (heq : ravel shape c1 = ravel shape c2) : c1 = c2 := by
  have u1 := unravel_ravel h1
  have u2 := unravel_ravel h2
  rw [heq] at u1
  exact u1.symm.trans u2

/-! ## Bijective `GridRemap` (`rime_schedule::tile_graph::GridRemap`) -/

/-- Exact Lean 4 model of `rime_schedule::tile_graph::GridRemap`. -/
inductive GridRemap where
  | identity
  | swizzleGroup (groupX : Nat)
  | causalBandPartition (groupX : Nat) (longestFirst : Bool)
  deriving DecidableEq, Repr

/-- Exact Lean 4 model of `rime_schedule::tile_graph::swizzle_2d`. -/
def swizzle2d (gx gy groupX rx ry : Nat) : Nat × Nat :=
  if gx ≤ 1 ∨ gy ≤ 1 ∨ groupX ≤ 1 then
    (rx, ry)
  else
    let linear := ry * gx + rx
    let panelTiles := groupX * gy
    let panel := linear / panelTiles
    let rem := linear % panelTiles
    let panelX0 := panel * groupX
    let panelW := min (gx - panelX0) groupX
    let ly := rem / panelW
    let lx := panelX0 + rem % panelW
    (lx, ly)

/-- Explicit inverse of `swizzle2d`. -/
def unswizzle2d (gx gy groupX lx ly : Nat) : Nat × Nat :=
  if gx ≤ 1 ∨ gy ≤ 1 ∨ groupX ≤ 1 then
    (lx, ly)
  else
    let panel := lx / groupX
    let panelX0 := panel * groupX
    let panelW := min (gx - panelX0) groupX
    let colInPanel := lx % groupX
    let rem := ly * panelW + colInPanel
    let linear := panel * (groupX * gy) + rem
    (linear % gx, linear / gx)

private theorem panel_mul_lt {gx gy grp linear : Nat} (hlin : linear < gx * gy)
    (hgy : 0 < gy) (hgrp : 0 < grp) :
    (linear / (grp * gy)) * grp < gx := by
  have hpt : 0 < grp * gy := Nat.mul_pos hgrp hgy
  have hle : (linear / (grp * gy)) * (grp * gy) ≤ linear := Nat.div_mul_le_self linear (grp * gy)
  have hlt : (linear / (grp * gy)) * grp * gy < gx * gy := by
    calc (linear / (grp * gy)) * grp * gy
        = (linear / (grp * gy)) * (grp * gy) := by ring
      _ ≤ linear := hle
      _ < gx * gy := hlin
  exact Nat.lt_of_mul_lt_mul_right hlt

private theorem rem_lt_panelW_mul_gy {gx gy grp linear : Nat} (hlin : linear < gx * gy)
    (hgy : 0 < gy) (hgrp : 0 < grp) :
    linear % (grp * gy) < min (gx - (linear / (grp * gy)) * grp) grp * gy := by
  have hpt : 0 < grp * gy := Nat.mul_pos hgrp hgy
  have hrem_pt : linear % (grp * gy) < grp * gy := Nat.mod_lt linear hpt
  have hdiv_mod : (linear / (grp * gy)) * (grp * gy) + linear % (grp * gy) = linear := by
    simpa [Nat.mul_comm] using Nat.div_add_mod linear (grp * gy)
  by_cases hcase : gx - (linear / (grp * gy)) * grp ≤ grp
  · rw [Nat.min_eq_left hcase]
    have hpx : (linear / (grp * gy)) * grp < gx := panel_mul_lt hlin hgy hgrp
    have hsub : (gx - (linear / (grp * gy)) * grp) * gy = gx * gy - (linear / (grp * gy)) * grp * gy :=
      Nat.sub_mul gx ((linear / (grp * gy)) * grp) gy
    have heq : (linear / (grp * gy)) * grp * gy = (linear / (grp * gy)) * (grp * gy) := by ring
    omega
  · rw [Nat.min_eq_right (by omega)]
    exact hrem_pt

theorem swizzle2d_bounds {gx gy grp rx ry : Nat} (hrx : rx < gx) (hry : ry < gy) :
    (swizzle2d gx gy grp rx ry).1 < gx ∧ (swizzle2d gx gy grp rx ry).2 < gy := by
  unfold swizzle2d
  split_ifs with h
  · exact ⟨hrx, hry⟩
  · have ⟨hgx, hgy, hgrp⟩ : 1 < gx ∧ 1 < gy ∧ 1 < grp := by omega
    have hlin : ry * gx + rx < gx * gy := by
      have := ravel2_lt hry hrx
      simpa [ravel2, Nat.mul_comm] using this
    set linear := ry * gx + rx
    set panel := linear / (grp * gy)
    set rem := linear % (grp * gy)
    set panelX0 := panel * grp
    set panelW := min (gx - panelX0) grp
    have hpx : panelX0 < gx := panel_mul_lt hlin (by omega) (by omega)
    have hpw_pos : 0 < panelW := by
      show 0 < min (gx - panelX0) grp
      omega
    have hpw_le : panelW ≤ gx - panelX0 := Nat.min_le_left _ _
    have hrem_lt : rem < panelW * gy := rem_lt_panelW_mul_gy hlin (by omega) (by omega)
    dsimp only
    constructor
    · have hmod : rem % panelW < panelW := Nat.mod_lt rem hpw_pos
      show panelX0 + rem % panelW < gx
      omega
    · show rem / panelW < gy
      exact (Nat.div_lt_iff_lt_mul hpw_pos).mpr (by rw [Nat.mul_comm gy panelW]; exact hrem_lt)

theorem unswizzle2d_bounds {gx gy grp lx ly : Nat} (hlx : lx < gx) (hly : ly < gy) :
    (unswizzle2d gx gy grp lx ly).1 < gx ∧ (unswizzle2d gx gy grp lx ly).2 < gy := by
  unfold unswizzle2d
  split_ifs with h
  · exact ⟨hlx, hly⟩
  · have ⟨hgx, hgy, hgrp⟩ : 1 < gx ∧ 1 < gy ∧ 1 < grp := by omega
    set panel := lx / grp
    set panelX0 := panel * grp
    set panelW := min (gx - panelX0) grp
    set colInPanel := lx % grp
    set rem := ly * panelW + colInPanel
    set linear := panel * (grp * gy) + rem
    have hdm : panelX0 + colInPanel = lx := by
      simpa [panel, panelX0, colInPanel, Nat.mul_comm] using Nat.div_add_mod lx grp
    have hcol_lt_grp : colInPanel < grp := Nat.mod_lt lx (by omega)
    have hcol_lt_pw : colInPanel < panelW := by
      show colInPanel < min (gx - panelX0) grp
      omega
    have hrem_lt_pwgy : rem < panelW * gy := by
      have h1 := ravel2_lt hly hcol_lt_pw
      simpa [ravel2, rem, Nat.mul_comm] using h1
    have hlin_lt : linear < gx * gy := by
      have hpw_le_sub : panelW ≤ gx - panelX0 := Nat.min_le_left _ _
      have hpw_le_sub_gy : panelW * gy ≤ (gx - panelX0) * gy := Nat.mul_le_mul_right gy hpw_le_sub
      have hsub : (gx - panelX0) * gy = gx * gy - panelX0 * gy := Nat.sub_mul gx panelX0 gy
      have hle_px : panelX0 * gy ≤ gx * gy := Nat.mul_le_mul_right gy (by omega)
      have heq : panel * (grp * gy) = panelX0 * gy := by
        show panel * (grp * gy) = (panel * grp) * gy
        ring
      omega
    dsimp only
    constructor
    · show linear % gx < gx
      exact Nat.mod_lt linear (by omega)
    · show linear / gx < gy
      exact (Nat.div_lt_iff_lt_mul (by omega)).mpr (by rw [Nat.mul_comm gy gx]; exact hlin_lt)

theorem unswizzle2d_swizzle2d {gx gy grp rx ry : Nat} (hrx : rx < gx) (hry : ry < gy) :
    unswizzle2d gx gy grp (swizzle2d gx gy grp rx ry).1 (swizzle2d gx gy grp rx ry).2 = (rx, ry) := by
  unfold swizzle2d unswizzle2d
  split_ifs with h
  · rfl
  · have ⟨hgx, hgy, hgrp⟩ : 1 < gx ∧ 1 < gy ∧ 1 < grp := by omega
    have hlin : ry * gx + rx < gx * gy := by
      have := ravel2_lt hry hrx
      simpa [ravel2, Nat.mul_comm] using this
    set linear := ry * gx + rx
    set panel := linear / (grp * gy)
    set rem := linear % (grp * gy)
    set panelX0 := panel * grp
    set panelW := min (gx - panelX0) grp
    have hpx : panelX0 < gx := panel_mul_lt hlin (by omega) (by omega)
    have hpw_pos : 0 < panelW := by show 0 < min (gx - panelX0) grp; omega
    have hpw_le_grp : panelW ≤ grp := Nat.min_le_right _ _
    have hmod_lt_pw : rem % panelW < panelW := Nat.mod_lt rem hpw_pos
    have hmod_lt_grp : rem % panelW < grp := lt_of_lt_of_le hmod_lt_pw hpw_le_grp
    have hlx_div : (panelX0 + rem % panelW) / grp = panel := by
      show (panel * grp + rem % panelW) / grp = panel
      rw [Nat.mul_comm panel grp, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hmod_lt_grp, Nat.add_zero]
    have hlx_mod : (panelX0 + rem % panelW) % grp = rem % panelW := by
      show (panel * grp + rem % panelW) % grp = rem % panelW
      rw [Nat.mul_comm panel grp, Nat.mul_add_mod, Nat.mod_eq_of_lt hmod_lt_grp]
    dsimp only
    rw [hlx_div, hlx_mod]
    have hrem_eq : rem / panelW * panelW + rem % panelW = rem := by
      simpa [Nat.mul_comm] using Nat.div_add_mod rem panelW
    have hlin_eq : panel * (grp * gy) + rem = linear := by
      simpa [panel, rem, Nat.mul_comm] using Nat.div_add_mod linear (grp * gy)
    rw [hrem_eq, hlin_eq]
    have hrx_eq : linear % gx = rx := by
      show (ry * gx + rx) % gx = rx
      rw [Nat.mul_comm ry gx, Nat.mul_add_mod, Nat.mod_eq_of_lt hrx]
    have hry_eq : linear / gx = ry := by
      show (ry * gx + rx) / gx = ry
      rw [Nat.mul_comm ry gx, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hrx, Nat.add_zero]
    rw [hrx_eq, hry_eq]

theorem swizzle2d_unswizzle2d {gx gy grp lx ly : Nat} (hlx : lx < gx) (hly : ly < gy) :
    swizzle2d gx gy grp (unswizzle2d gx gy grp lx ly).1 (unswizzle2d gx gy grp lx ly).2 = (lx, ly) := by
  unfold swizzle2d unswizzle2d
  split_ifs with h
  · rfl
  · have ⟨hgx, hgy, hgrp⟩ : 1 < gx ∧ 1 < gy ∧ 1 < grp := by omega
    set panel := lx / grp
    set panelX0 := panel * grp
    set panelW := min (gx - panelX0) grp
    set colInPanel := lx % grp
    set rem := ly * panelW + colInPanel
    set linear := panel * (grp * gy) + rem
    have hdm_lx : panelX0 + colInPanel = lx := by
      simpa [panel, panelX0, colInPanel, Nat.mul_comm] using Nat.div_add_mod lx grp
    have hcol_lt_grp : colInPanel < grp := Nat.mod_lt lx (by omega)
    have hcol_lt_pw : colInPanel < panelW := by
      show colInPanel < min (gx - panelX0) grp
      omega
    have hpw_pos : 0 < panelW := Nat.lt_of_le_of_lt (Nat.zero_le _) hcol_lt_pw
    have hpw_le_grp : panelW ≤ grp := Nat.min_le_right _ _
    have hrem_lt_pwgy : rem < panelW * gy := by
      have h1 := ravel2_lt hly hcol_lt_pw
      simpa [ravel2, rem, Nat.mul_comm] using h1
    have hrem_lt_pt : rem < grp * gy :=
      lt_of_lt_of_le hrem_lt_pwgy (Nat.mul_le_mul_right gy hpw_le_grp)
    have hpt_pos : 0 < grp * gy := Nat.mul_pos (by omega) (by omega)
    dsimp only
    have hlin_re : linear / gx * gx + linear % gx = linear := by
      simpa [Nat.mul_comm] using Nat.div_add_mod linear gx
    rw [hlin_re]
    have hdiv_lin : linear / (grp * gy) = panel := by
      show (panel * (grp * gy) + rem) / (grp * gy) = panel
      rw [Nat.mul_comm panel (grp * gy), Nat.mul_add_div hpt_pos, Nat.div_eq_of_lt hrem_lt_pt, Nat.add_zero]
    have hmod_lin : linear % (grp * gy) = rem := by
      show (panel * (grp * gy) + rem) % (grp * gy) = rem
      rw [Nat.mul_comm panel (grp * gy), Nat.mul_add_mod, Nat.mod_eq_of_lt hrem_lt_pt]
    rw [hdiv_lin, hmod_lin]
    have hly_eq : rem / panelW = ly := by
      show (ly * panelW + colInPanel) / panelW = ly
      rw [Nat.mul_comm ly panelW, Nat.mul_add_div hpw_pos, Nat.div_eq_of_lt hcol_lt_pw, Nat.add_zero]
    have hcol_eq : rem % panelW = colInPanel := by
      show (ly * panelW + colInPanel) % panelW = colInPanel
      rw [Nat.mul_comm ly panelW, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol_lt_pw]
    rw [hly_eq, hcol_eq, hdm_lx]

/-- Evaluates `GridRemap` on `(rx, ry, rz)` over `grid = (gx, gy, gz)`. -/
def GridRemap.eval (remap : GridRemap) (gx gy _gz rx ry rz : Nat) : Nat × Nat × Nat :=
  match remap with
  | .identity => (rx, ry, rz)
  | .swizzleGroup grp =>
    let p := swizzle2d gx gy (max grp 1) rx ry
    (p.1, p.2, rz)
  | .causalBandPartition grp longestFirst =>
    let p := swizzle2d gx gy (max grp 1) rx ry
    let lx := if longestFirst ∧ gx > 0 then gx - 1 - p.1 else p.1
    (lx, p.2, rz)

/-- Explicit inverse of `GridRemap.eval`. -/
def GridRemap.inv (remap : GridRemap) (gx gy _gz lx ly lz : Nat) : Nat × Nat × Nat :=
  match remap with
  | .identity => (lx, ly, lz)
  | .swizzleGroup grp =>
    let p := unswizzle2d gx gy (max grp 1) lx ly
    (p.1, p.2, lz)
  | .causalBandPartition grp longestFirst =>
    let sx := if longestFirst ∧ gx > 0 then gx - 1 - lx else lx
    let p := unswizzle2d gx gy (max grp 1) sx ly
    (p.1, p.2, lz)

/-- Every `GridRemap` maps `[0, gx) × [0, gy) × [0, gz)` into itself. -/
theorem gridRemap_bounds (remap : GridRemap) {gx gy gz rx ry rz : Nat}
    (hrx : rx < gx) (hry : ry < gy) (hrz : rz < gz) :
    let out := remap.eval gx gy gz rx ry rz
    out.1 < gx ∧ out.2.1 < gy ∧ out.2.2 < gz := by
  cases remap with
  | identity => exact ⟨hrx, hry, hrz⟩
  | swizzleGroup grp =>
    have hb := swizzle2d_bounds (grp := max grp 1) hrx hry
    exact ⟨hb.1, hb.2, hrz⟩
  | causalBandPartition grp lf =>
    have hb := swizzle2d_bounds (grp := max grp 1) hrx hry
    dsimp only [GridRemap.eval]
    refine ⟨?_, hb.2, hrz⟩
    split_ifs <;> omega

/-- Every `GridRemap` is a bijection on `[0, gx) × [0, gy) × [0, gz)` (left and right inverse). -/
theorem gridRemap_bijective (remap : GridRemap) (gx gy gz : Nat) :
    (∀ rx ry rz, rx < gx → ry < gy → rz < gz →
      let p := remap.eval gx gy gz rx ry rz
      remap.inv gx gy gz p.1 p.2.1 p.2.2 = (rx, ry, rz)) ∧
    (∀ lx ly lz, lx < gx → ly < gy → lz < gz →
      let p := remap.inv gx gy gz lx ly lz
      remap.eval gx gy gz p.1 p.2.1 p.2.2 = (lx, ly, lz)) := by
  constructor
  · intro rx ry rz hrx hry _
    cases remap with
    | identity => rfl
    | swizzleGroup grp =>
      simp only [GridRemap.eval, GridRemap.inv, unswizzle2d_swizzle2d hrx hry]
    | causalBandPartition grp lf =>
      have hb := swizzle2d_bounds (grp := max grp 1) hrx hry
      dsimp only [GridRemap.eval, GridRemap.inv]
      by_cases hcond : lf = true ∧ gx > 0
      · simp only [hcond, and_self, ↓reduceIte]
        have hrev : gx - 1 - (gx - 1 - (swizzle2d gx gy (max grp 1) rx ry).1) =
            (swizzle2d gx gy (max grp 1) rx ry).1 := by
          have := hb.1; omega
        rw [hrev, unswizzle2d_swizzle2d hrx hry]
      · simp only [hcond, ↓reduceIte, unswizzle2d_swizzle2d hrx hry]
  · intro lx ly lz hlx hly _
    cases remap with
    | identity => rfl
    | swizzleGroup grp =>
      simp only [GridRemap.eval, GridRemap.inv, swizzle2d_unswizzle2d hlx hly]
    | causalBandPartition grp lf =>
      dsimp only [GridRemap.eval, GridRemap.inv]
      by_cases hcond : lf = true ∧ gx > 0
      · simp only [hcond, and_self, ↓reduceIte]
        have hsx : gx - 1 - lx < gx := by omega
        rw [swizzle2d_unswizzle2d hsx hly]
        have hrev : gx - 1 - (gx - 1 - lx) = lx := by omega
        simp [hrev]
      · simp only [hcond, ↓reduceIte, swizzle2d_unswizzle2d hlx hly]

end Rime.Semantics
