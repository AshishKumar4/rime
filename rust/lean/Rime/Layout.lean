import Aeneas

/-!
# `isize::MAX` as a `usize`

`Layout::array`'s bound, past which `Vec` panics, read as the `usize` Rust casts it to.
-/

open Aeneas Aeneas.Std

namespace Rime

theorem isize_max_hcast :
    ((IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val : ℤ) = Isize.max := by
  rw [IScalar.hcast_val_eq]
  have hv : (core.num.Isize.MAX).val = Isize.max := by
    simp only [core.num.Isize.MAX]
    exact Isize.ofInt_val_eq _
  rw [hv]
  have hb : 0 ≤ Isize.max ∧ Isize.max < 2 ^ UScalarTy.Usize.numBits := by
    simp only [Isize.max_def, Isize.numBits_def, IScalarTy.Isize_numBits_eq,
      UScalarTy.Usize_numBits_eq]
    rcases System.Platform.numBits_eq with h | h <;> simp [h]
  rw [Int.emod_eq_of_lt hb.1 (by exact_mod_cast hb.2), Int.toNat_of_nonneg hb.1]

theorem isize_max_le_usize_max : Isize.max ≤ (Usize.max : ℤ) := by
  simp only [Isize.max_def, Usize.max_def, Isize.numBits_def, Usize.numBits_def,
    IScalarTy.Isize_numBits_eq, UScalarTy.Usize_numBits_eq]
  rcases System.Platform.numBits_eq with h | h <;> simp [h]

end Rime
