import RimeXla.Funs
import Rime.Canon.Slices

/-!
# HLO region planning, byte-overflow bounds, and CUDA grid derivation (`rime_xla::plan`)

Unbounded Lean 4 proofs over every Aeneas-extracted planning function in `rime-xla` (and the shared
`rime_ptx::leaf::gemm_leaf_grid_dims` function extracted alongside it):
- `supports_bf16_gemm_leaf`: panic-free; accepts exactly CUDA `sm_80..sm_121a` (rejects `sm_75` and
  all TPU targets).
- `driver_ptx_supports_target`: panic-free; accepts `(0, 0)` unconstrained AOT and otherwise holds
  iff `(driver_major, driver_minor) ≥ target.min_ptx_isa()` lexicographically.
- `bf16_tensor_bytes_fit` & `first_bf16_matrix_byte_overflow`: panic-free; returns `none` iff
  every BF16 operand's exact byte size `2 * rows * cols ≤ U64.max`, else the first overflowing
  operand (`MatrixA`, `MatrixB`, `MatrixC`).
- `rime_ptx.leaf.gemm_leaf_grid_dims` & `validated_gemm_leaf_grid_dims_opt`: panic-free for ALL
  `m, n : u64` (including `u64::MAX`), returning `[gx, gy, 1]` with `1 ≤ gx ≤ 2^31 - 1`,
  `1 ≤ gy ≤ 65535`, `gx = min(ceil(n/16), 2^31 - 1)`, and `gy = min(ceil(m/16), 65535)`.
-/

open Aeneas Aeneas.Std Result rime_xla Rime.Canon

namespace Rime.Xla

/-- Mechanical proof that `toRimeFactsTargetSm` preserves every `TargetSm` discriminant between
`RimeXla`'s and `RimeFacts`'s extracted definitions. -/
theorem toRimeFactsTargetSm_discriminant (t : rime_xla.rime_facts.TargetSm) :
    rime_xla.rime_facts.TargetSm.read_discriminant t =
      _root_.rime_facts.TargetSm.read_discriminant (toRimeFactsTargetSm t) := by
  cases t <;> rfl

private theorem min_ptx_isa_total (s : _root_.rime_facts.TargetSm) :
    ∃ req, _root_.rime_facts.TargetSm.min_ptx_isa s = ok req := by
  cases s <;> exact ⟨_, rfl⟩

/-- `supports_bf16_gemm_leaf` accepts exactly CUDA `sm_80` and newer (rejecting `sm_75` and TPUs). -/
theorem supports_bf16_gemm_leaf_spec (t : rime_xla.rime_facts.TargetSm) :
    plan.supports_bf16_gemm_leaf t ⦃ ok_sm =>
      ok_sm = true ↔
        match t with
        | .Sm75 | .TpuV2 | .TpuV3 | .TpuV4 | .TpuV5e | .TpuV5p | .TpuV6e | .Tpu7x => False
        | _ => True ⦄ := by
  cases t <;> simp [plan.supports_bf16_gemm_leaf, WP.spec_ok]

/-- `driver_ptx_supports_target` never panics; accepts unconstrained `(0, 0)` AOT and otherwise
holds iff `(driver_major, driver_minor) ≥ min_ptx_isa(target)` directly against the extracted
`RimeFacts.Funs` `TargetSm::min_ptx_isa` definition (zero duplicated PTX table). -/
theorem driver_ptx_supports_target_spec (t : rime_xla.rime_facts.TargetSm)
    (dmaj dmin : Std.U16) :
    plan.driver_ptx_supports_target t dmaj dmin ⦃ ok_drv =>
      ∃ req, _root_.rime_facts.TargetSm.min_ptx_isa (toRimeFactsTargetSm t) = ok req ∧
        (ok_drv = true ↔
          (dmaj.val = 0 ∧ dmin.val = 0) ∨
          match req with
          | none => True
          | some (req_maj, req_min) =>
            dmaj.val > req_maj.val ∨ (dmaj.val = req_maj.val ∧ dmin.val ≥ req_min.val)) ⦄ := by
  obtain ⟨req, hreq⟩ := min_ptx_isa_total (toRimeFactsTargetSm t)
  have hbridge : rime_xla.rime_facts.TargetSm.min_ptx_isa t = ok req := hreq
  unfold plan.driver_ptx_supports_target
  have hcast : ∀ (x : Std.U16), (UScalar.cast .U32 x).val = x.val := by
    intro x
    have hsp := UScalar.cast_inBounds_spec .U32 x (by
      rw [UScalar.max_UScalarTy_U32_eq, U32.max_eq]; scalar_tac)
    simp only [lift, WP.spec_ok] at hsp
    exact hsp
  have hcmp : ∀ (req_maj req_min : Std.U32),
      (if UScalar.cast .U32 dmaj > req_maj then ok true
       else if UScalar.cast .U32 dmaj = req_maj then ok (decide (UScalar.cast .U32 dmin ≥ req_min))
       else ok false) ⦃ ok_drv =>
         ok_drv = true ↔
           dmaj.val > req_maj.val ∨ (dmaj.val = req_maj.val ∧ dmin.val ≥ req_min.val) ⦄ := by
    intro req_maj req_min
    have h1 := hcast dmaj
    have h2 := hcast dmin
    split
    · rename_i hgt
      simp only [WP.spec_ok, true_iff]
      left; scalar_tac
    · split
      · rename_i hle heq
        simp only [WP.spec_ok, decide_eq_true_eq]
        constructor
        · intro hge; right; exact ⟨by scalar_tac, by scalar_tac⟩
        · rintro (hgt | ⟨_, hge⟩)
          · exfalso; scalar_tac
          · scalar_tac
      · rename_i hle hne
        simp only [WP.spec_ok, Bool.false_eq_true, false_iff]
        rintro (hgt | ⟨heq, _⟩)
        · scalar_tac
        · exact hne (scalar_eq_of_val (by omega))
  by_cases hmaj0 : dmaj = 0#u16
  · subst hmaj0
    simp only [↓reduceIte]
    by_cases hmin0 : dmin = 0#u16
    · subst hmin0
      simp only [↓reduceIte, WP.spec_ok]
      exact ⟨req, hreq, by simp⟩
    · simp only [hmin0, ↓reduceIte, hbridge, bind_ok, lift]
      have hmin_ne : dmin.val ≠ 0 := fun hz => hmin0 (scalar_eq_of_val hz)
      cases req with
      | none =>
        simp only [WP.spec_ok]
        exact ⟨none, hreq, by simp⟩
      | some p =>
        rcases p with ⟨req_maj, req_min⟩
        apply WP.spec_mono (hcmp req_maj req_min)
        intro r hr
        refine ⟨some (req_maj, req_min), hreq, ?_⟩
        rw [hr]
        constructor
        · intro h; right; exact h
        · rintro (⟨_, hz⟩ | h)
          · exact absurd hz hmin_ne
          · exact h
  · simp only [hmaj0, ↓reduceIte, hbridge, bind_ok, lift]
    have hmaj_ne : dmaj.val ≠ 0 := fun hz => hmaj0 (scalar_eq_of_val hz)
    cases req with
    | none =>
      simp only [WP.spec_ok]
      exact ⟨none, hreq, by simp⟩
    | some p =>
      rcases p with ⟨req_maj, req_min⟩
      apply WP.spec_mono (hcmp req_maj req_min)
      intro r hr
      refine ⟨some (req_maj, req_min), hreq, ?_⟩
      rw [hr]
      constructor
      · intro h; right; exact h
      · rintro (⟨hz, _⟩ | h)
        · exact absurd hz hmaj_ne
        · exact h

/-- `bf16_tensor_bytes_fit` returns `true` iff `2 * rows * cols ≤ U64.max`. -/
@[step]
theorem bf16_tensor_bytes_fit_spec (rows cols : Std.U64) :
    plan.bf16_tensor_bytes_fit rows cols ⦃ ok_fit =>
      ok_fit = true ↔ rows.val * cols.val * 2 ≤ U64.max ⦄ := by
  unfold plan.bf16_tensor_bytes_fit
  simp only [lift, bind_ok]
  have h2v : (2#u64).val = 2 := rfl
  have h1 := U64.checked_mul_bv_spec rows cols
  cases hm1 : U64.checked_mul rows cols with
  | none =>
    rw [hm1] at h1
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff]
    omega
  | some elems =>
    rw [hm1] at h1
    have h2 := U64.checked_mul_bv_spec elems 2#u64
    cases hm2 : U64.checked_mul elems 2#u64 with
    | none =>
      rw [hm2] at h2
      rw [h2v] at h2
      dsimp only
      rw [hm2]
      have hnone : core.option.Option.is_some (none : Option Std.U64) = false := rfl
      rw [hnone]
      simp only [WP.spec_ok, Bool.false_eq_true, false_iff]
      omega
    | some bytes =>
      rw [hm2] at h2
      rw [h2v] at h2
      dsimp only
      rw [hm2]
      have hsome : core.option.Option.is_some (some bytes) = true := rfl
      rw [hsome]
      simp only [WP.spec_ok, true_iff]
      omega

/-- `first_bf16_matrix_byte_overflow` (consumed directly by `check_bf16_matrix_byte_bounds`)
returns `none` iff all three BF16 operands `A`, `B`, `C` fit in `u64`, and otherwise names the
exact first overflowing operand (`MatrixA`, `MatrixB`, or `MatrixC`). -/
theorem first_bf16_matrix_byte_overflow_spec (m n k : Std.U64) :
    plan.first_bf16_matrix_byte_overflow m n k ⦃ res =>
      (res = none ↔
        m.val * k.val * 2 ≤ U64.max ∧
        k.val * n.val * 2 ≤ U64.max ∧
        m.val * n.val * 2 ≤ U64.max) ∧
      (res = some .MatrixA ↔ m.val * k.val * 2 > U64.max) ∧
      (res = some .MatrixB ↔ m.val * k.val * 2 ≤ U64.max ∧ k.val * n.val * 2 > U64.max) ∧
      (res = some .MatrixC ↔
        m.val * k.val * 2 ≤ U64.max ∧ k.val * n.val * 2 ≤ U64.max ∧
        m.val * n.val * 2 > U64.max) ⦄ := by
  unfold plan.first_bf16_matrix_byte_overflow
  step with bf16_tensor_bytes_fit_spec m k as ⟨b1, hb1⟩
  cases b1
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    have ha : m.val * k.val * 2 > U64.max := by
      have hnot : ¬ (m.val * k.val * 2 ≤ U64.max) := fun h => by
        have := hb1.2 h; cases this
      omega
    refine ⟨⟨(fun h => by cases h), (fun ⟨h1, _, _⟩ => by omega)⟩,
      ⟨(fun _ => ha), (fun _ => trivial)⟩,
      ⟨(fun h => by cases h), (fun ⟨h1, _⟩ => by omega)⟩,
      ⟨(fun h => by cases h), (fun ⟨h1, _, _⟩ => by omega)⟩⟩
  · simp only [↓reduceIte]
    have ha : m.val * k.val * 2 ≤ U64.max := hb1.1 rfl
    step with bf16_tensor_bytes_fit_spec k n as ⟨b2, hb2⟩
    cases b2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      have hb : k.val * n.val * 2 > U64.max := by
        have hnot : ¬ (k.val * n.val * 2 ≤ U64.max) := fun h => by
          have := hb2.2 h; cases this
        omega
      refine ⟨⟨(fun h => by cases h), (fun ⟨_, h2, _⟩ => by omega)⟩,
        ⟨(fun h => by cases h), (fun h1 => by omega)⟩,
        ⟨(fun _ => ⟨ha, hb⟩), (fun _ => trivial)⟩,
        ⟨(fun h => by cases h), (fun ⟨_, h2, _⟩ => by omega)⟩⟩
    · simp only [↓reduceIte]
      have hb : k.val * n.val * 2 ≤ U64.max := hb2.1 rfl
      step with bf16_tensor_bytes_fit_spec m n as ⟨b3, hb3⟩
      cases b3
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        have hc : m.val * n.val * 2 > U64.max := by
          have hnot : ¬ (m.val * n.val * 2 ≤ U64.max) := fun h => by
            have := hb3.2 h; cases this
          omega
        refine ⟨⟨(fun h => by cases h), (fun ⟨_, _, h3⟩ => by omega)⟩,
          ⟨(fun h => by cases h), (fun h1 => by omega)⟩,
          ⟨(fun h => by cases h), (fun ⟨_, h2⟩ => by omega)⟩,
          ⟨(fun _ => ⟨ha, hb, hc⟩), (fun _ => trivial)⟩⟩
      · simp only [↓reduceIte, WP.spec_ok]
        have hc : m.val * n.val * 2 ≤ U64.max := hb3.1 rfl
        refine ⟨⟨(fun _ => ⟨ha, hb, hc⟩), (fun _ => trivial)⟩,
          ⟨(fun h => by cases h), (fun h1 => by omega)⟩,
          ⟨(fun h => by cases h), (fun ⟨_, h2⟩ => by omega)⟩,
          ⟨(fun h => by cases h), (fun ⟨_, _, h3⟩ => by omega)⟩⟩

private theorem m_or_n_tiles_spec (extent : Std.U64) (hpos : 1 ≤ extent.val) :
    rime_ptx.leaf.m_or_n_tiles extent 16#u64 ⦃ t =>
      t.val = (extent.val - 1) / 16 + 1 ∧ 1 ≤ t.val ∧ t.val ≤ 2 ^ 60 ⦄ := by
  unfold rime_ptx.leaf.m_or_n_tiles
  step as ⟨ext1, hext1⟩
  step as ⟨q, hq⟩
  have hq_le : q.val ≤ 2 ^ 60 - 1 := by
    have : extent.val ≤ U64.max := by scalar_tac
    rw [U64.max_eq] at this
    omega
  step as ⟨t, ht⟩
  omega

/-- `rime_ptx::leaf::gemm_leaf_grid_dims` never panics or overflows for ANY `(m, n) : u64 × u64`,
and always returns legal CUDA grid dims `[gx, gy, 1]` with `1 ≤ gx ≤ 2^31 - 1` and
`1 ≤ gy ≤ 65535`, matching the exact clamped 16×16 tile counts when `m > 0 ∧ n > 0`. -/
@[step]
theorem gemm_leaf_grid_dims_spec (m n : Std.U64) :
    rime_ptx.leaf.gemm_leaf_grid_dims m n ⦃ g =>
      1 ≤ (g.val[0]!).val ∧ (g.val[0]!).val ≤ 2147483647 ∧
      1 ≤ (g.val[1]!).val ∧ (g.val[1]!).val ≤ 65535 ∧
      (g.val[2]!).val = 1 ∧
      (m.val > 0 → n.val > 0 →
        (g.val[0]!).val = min ((n.val - 1) / 16 + 1) 2147483647 ∧
        (g.val[1]!).val = min ((m.val - 1) / 16 + 1) 65535) ⦄ := by
  have harr0 : ∀ a b c : Std.U32, (Array.make 3#usize [a, b, c]).val[0]! = a := fun _ _ _ => rfl
  have harr1 : ∀ a b c : Std.U32, (Array.make 3#usize [a, b, c]).val[1]! = b := fun _ _ _ => rfl
  have harr2 : ∀ a b c : Std.U32, (Array.make 3#usize [a, b, c]).val[2]! = c := fun _ _ _ => rfl
  unfold rime_ptx.leaf.gemm_leaf_grid_dims
  by_cases hm0 : m = 0#u64
  · subst hm0
    simp only [↓reduceIte, WP.spec_ok, Array.repeat_val]
    refine ⟨by decide, by decide, by decide, by decide, by decide, ?_⟩
    intro hm _; scalar_tac
  · simp only [hm0, ↓reduceIte]
    have hm_pos : 1 ≤ m.val := by
      have : m.val ≠ 0 := fun h => hm0 (scalar_eq_of_val h)
      omega
    by_cases hn0 : n = 0#u64
    · subst hn0
      simp only [↓reduceIte, WP.spec_ok, Array.repeat_val]
      refine ⟨by decide, by decide, by decide, by decide, by decide, ?_⟩
      intro _ hn; scalar_tac
    · simp only [hn0, ↓reduceIte]
      have hn_pos : 1 ≤ n.val := by
        have : n.val ≠ 0 := fun h => hn0 (scalar_eq_of_val h)
        omega
      have hcgx : rime_ptx.leaf.CUDA_MAX_GRID_X = ok 2147483647#u32 := by
        unfold rime_ptx.leaf.CUDA_MAX_GRID_X
        congr 1
      simp only [rime_ptx.leaf.GEMM_LEAF_TILE, hcgx,
        rime_ptx.leaf.CUDA_MAX_GRID_Y, bind_ok, lift]
      have htile : (UScalar.cast .U64 16#u32) = 16#u64 := by decide
      rw [htile]
      step with m_or_n_tiles_spec n hn_pos as ⟨tx, htx_eq, htx_lo, _⟩
      step with m_or_n_tiles_spec m hm_pos as ⟨ty, hty_eq, hty_lo, _⟩
      have hmaxx : (UScalar.cast .U64 2147483647#u32) = 2147483647#u64 := by decide
      have hmaxy : (UScalar.cast .U64 65535#u32) = 65535#u64 := by decide
      rw [hmaxx, hmaxy]
      have hcast_u32 : ∀ (x : Std.U64), x.val ≤ 2147483647 → (UScalar.cast .U32 x).val = x.val := by
        intro x hx
        have hsp := UScalar.cast_inBounds_spec .U32 x (by
          rw [UScalar.max_UScalarTy_U32_eq, U32.max_eq]; omega)
        simp only [lift, WP.spec_ok] at hsp
        exact hsp
      have h1v : (1#u32).val = 1 := rfl
      have hxv : (2147483647#u32).val = 2147483647 := rfl
      have hyv : (65535#u32).val = 65535 := rfl
      by_cases htx_gt : tx > 2147483647#u64
      · simp only [htx_gt, ↓reduceIte, bind_ok]
        have htx_big : tx.val > 2147483647 := by scalar_tac
        have hminx : min ((n.val - 1) / 16 + 1) 2147483647 = 2147483647 :=
          Nat.min_eq_right (by omega)
        by_cases hty_gt : ty > 65535#u64
        · simp only [hty_gt, ↓reduceIte, WP.spec_ok, harr0, harr1, harr2, h1v, hxv, hyv]
          have hty_big : ty.val > 65535 := by scalar_tac
          have hminy : min ((m.val - 1) / 16 + 1) 65535 = 65535 :=
            Nat.min_eq_right (by omega)
          refine ⟨by omega, by omega, by omega, by omega, trivial, ?_⟩
          intro _ _; rw [hminx, hminy]; exact ⟨rfl, rfl⟩
        · simp only [hty_gt, ↓reduceIte, WP.spec_ok, harr0, harr1, harr2, h1v, hxv]
          have hty_le : ty.val ≤ 65535 := by scalar_tac
          have hgy : (UScalar.cast .U32 ty).val = ty.val := hcast_u32 ty (by omega)
          have hminy : min ((m.val - 1) / 16 + 1) 65535 = (m.val - 1) / 16 + 1 :=
            Nat.min_eq_left (by omega)
          refine ⟨by omega, by omega, hgy.symm ▸ hty_lo, hgy.symm ▸ hty_le, trivial, ?_⟩
          intro _ _; rw [hminx, hminy]; exact ⟨rfl, hgy.trans hty_eq⟩
      · simp only [htx_gt, ↓reduceIte, bind_ok]
        have htx_le : tx.val ≤ 2147483647 := by scalar_tac
        have hgx : (UScalar.cast .U32 tx).val = tx.val := hcast_u32 tx htx_le
        have hminx : min ((n.val - 1) / 16 + 1) 2147483647 = (n.val - 1) / 16 + 1 :=
          Nat.min_eq_left (by omega)
        by_cases hty_gt : ty > 65535#u64
        · simp only [hty_gt, ↓reduceIte, WP.spec_ok, harr0, harr1, harr2, h1v, hyv]
          have hty_big : ty.val > 65535 := by scalar_tac
          have hminy : min ((m.val - 1) / 16 + 1) 65535 = 65535 :=
            Nat.min_eq_right (by omega)
          refine ⟨hgx.symm ▸ htx_lo, hgx.symm ▸ htx_le, by omega, by omega, trivial, ?_⟩
          intro _ _; rw [hminx, hminy]; exact ⟨hgx.trans htx_eq, rfl⟩
        · simp only [hty_gt, ↓reduceIte, WP.spec_ok, harr0, harr1, harr2, h1v]
          have hty_le : ty.val ≤ 65535 := by scalar_tac
          have hgy : (UScalar.cast .U32 ty).val = ty.val := hcast_u32 ty (by omega)
          have hminy : min ((m.val - 1) / 16 + 1) 65535 = (m.val - 1) / 16 + 1 :=
            Nat.min_eq_left (by omega)
          refine ⟨hgx.symm ▸ htx_lo, hgx.symm ▸ htx_le, hgy.symm ▸ hty_lo, hgy.symm ▸ hty_le,
            trivial, ?_⟩
          intro _ _; rw [hminx, hminy]; exact ⟨hgx.trans htx_eq, hgy.trans hty_eq⟩

/-- `validated_gemm_leaf_grid_dims_opt` returns `none` iff `m = 0 ∨ n = 0`, and otherwise returns
legal CUDA grid dims `[gx, gy, 1]` matching `gemm_leaf_grid_dims`. -/
theorem validated_gemm_leaf_grid_dims_opt_spec (m n : Std.U64) :
    plan.validated_gemm_leaf_grid_dims_opt m n ⦃ res =>
      (res = none ↔ m.val = 0 ∨ n.val = 0) ∧
      ∀ g, res = some g →
        1 ≤ (g.val[0]!).val ∧ (g.val[0]!).val ≤ 2147483647 ∧
        1 ≤ (g.val[1]!).val ∧ (g.val[1]!).val ≤ 65535 ∧
        (g.val[2]!).val = 1 ∧
        (g.val[0]!).val = min ((n.val - 1) / 16 + 1) 2147483647 ∧
        (g.val[1]!).val = min ((m.val - 1) / 16 + 1) 65535 ⦄ := by
  unfold plan.validated_gemm_leaf_grid_dims_opt
  by_cases hm0 : m = 0#u64
  · subst hm0; simp [WP.spec_ok]
  · simp only [hm0, ↓reduceIte]
    have hm_ne : m.val ≠ 0 := fun h => hm0 (scalar_eq_of_val h)
    by_cases hn0 : n = 0#u64
    · subst hn0; simp [WP.spec_ok]
    · simp only [hn0, ↓reduceIte]
      have hn_ne : n.val ≠ 0 := fun h => hn0 (scalar_eq_of_val h)
      step with gemm_leaf_grid_dims_spec m n as ⟨g, hg1, hg2, hg3, hg4, hg5, hgt⟩
      refine ⟨by simp [hm_ne, hn_ne], ?_⟩
      intro g' hg'
      injection hg' with heq; subst heq
      have ⟨hxt, hyt⟩ := hgt (by omega) (by omega)
      exact ⟨hg1, hg2, hg3, hg4, hg5, hxt, hyt⟩

end Rime.Xla
