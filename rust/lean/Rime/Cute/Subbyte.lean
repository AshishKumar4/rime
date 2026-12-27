import RimeCute.Funs

/-!
# Sub-byte packing and Blackwell `128×4` block-scale layouts (`rime_cute::subbyte`)

Unbounded Lean 4 proofs over `rime_cute::subbyte`:
- `element_bits_spec`: exact bit width in `{2, 4, 8, 16, 32, 64}`.
- `packed_row_bytes_checked_spec`: exact bit-to-byte conservation (`bytes * 8 = elements * bits`)
  when accepted, and rejection on overflow or non-byte-aligned rows.
- `block_scale_tiled_offset_128x4_spec`: exact 512-byte swizzled tile offset formula for Blackwell
  `128×4` `tcgen05` block-scale factors, plus injectivity (`block_scale_tiled_offset_128x4_injective`)
  and exact buffer containment (`block_scale_tiled_offset_128x4_lt`).
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-- Bit width of an `ElementBits` variant. -/
def elemBitsNat : subbyte.ElementBits → ℕ
  | .Bits2 => 2
  | .Bits4 => 4
  | .Bits8 => 8
  | .Bits16 => 16
  | .Bits32 => 32
  | .Bits64 => 64

@[step]
theorem element_bits_spec (e : subbyte.ElementBits) :
    subbyte.ElementBits.bits e ⦃ b => b.val = elemBitsNat e ⦄ := by
  cases e <;> simp [subbyte.ElementBits.bits, elemBitsNat, WP.spec_ok]

private theorem u64_checked_mul_some_sub {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u64_checked_mul_none_sub {a b : U64} (h : U64.checked_mul a b = none) :
    U64.max < a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  omega

private theorem u64_checked_add_some_sub {a b r : U64} (h : U64.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

/-- Checked byte width of a packed row conserves total bits (`bytes * 8 = elements * bits`)
and rejects overflow or partial-byte rows. -/
theorem packed_row_bytes_checked_spec (elem : subbyte.ElementBits) (elements : U64) :
    subbyte.packed_row_bytes_checked elem elements ⦃ r =>
      match r with
      | none => U64.max < elements.val * elemBitsNat elem ∨ (elements.val * elemBitsNat elem) % 8 ≠ 0
      | some bytes =>
          elements.val * elemBitsNat elem ≤ U64.max ∧
            bytes.val * 8 = elements.val * elemBitsNat elem ⦄ := by
  unfold subbyte.packed_row_bytes_checked
  step with element_bits_spec elem as ⟨b, hb⟩
  simp only [lift, bind_ok]
  have hcast : (UScalar.cast .U64 b).val = elemBitsNat elem := by
    rw [UScalar.cast_val_eq]
    have hlt : b.val < 2 ^ 64 := by
      have : b.val < 2 ^ 32 := by scalar_tac
      omega
    rw [UScalarTy.U64_numBits_eq, Nat.mod_eq_of_lt hlt, hb]
  cases hm : U64.checked_mul elements (UScalar.cast .U64 b) with
  | none =>
    simp only [WP.spec_ok]
    left
    have hnone := u64_checked_mul_none_sub hm
    rwa [hcast] at hnone
  | some total_bits =>
    have htot : total_bits.val = elements.val * elemBitsNat elem := by
      rw [u64_checked_mul_some_sub hm, hcast]
    have hfit : elements.val * elemBitsNat elem ≤ U64.max := by
      rw [← htot]; scalar_tac
    apply WP.spec_bind (core.num.U64.is_multiple_of.spec total_bits 8#u64)
    intro is_mul his
    have h8 : (8#u64).val = 8 := rfl
    rw [h8] at his
    by_cases hmod : total_bits.val % 8 = 0
    · have ht : is_mul = true := by simpa [hmod] using his
      simp only [ht, ↓reduceIte]
      apply WP.spec_bind (U64.div_spec total_bits (by decide : (8#u64).val ≠ 0))
      intro q hq
      simp only [WP.spec_ok]
      refine ⟨hfit, ?_⟩
      rw [hq, h8, ← htot]
      omega
    · have hf : is_mul = false := by
        cases is_mul
        · rfl
        · exact absurd (his.mp rfl) hmod
      simp only [hf, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      right
      rwa [← htot]

/-- Mathematical byte offset of Blackwell's `128×4` tiled block-scale factor layout. -/
def blockScaleOffsetNat (row k_block k_sf_tiles : ℕ) : ℕ :=
  ((row / 128) * k_sf_tiles + (k_block / 4)) * 512 +
    ((row % 128) % 32) * 16 + ((row % 128) / 32) * 4 + (k_block % 4)

/-- Injectivity of Blackwell `128×4` tiled scale offsets: distinct `(row, k_block)` pairs inside
`k_block < 4 * k_sf_tiles` never alias the same byte in the tiled scale buffer. -/
theorem block_scale_tiled_offset_128x4_injective {row1 row2 kb1 kb2 k_sf_tiles : ℕ}
    (hk1 : kb1 < 4 * k_sf_tiles) (hk2 : kb2 < 4 * k_sf_tiles)
    (heq : blockScaleOffsetNat row1 kb1 k_sf_tiles = blockScaleOffsetNat row2 kb2 k_sf_tiles) :
    row1 = row2 ∧ kb1 = kb2 := by
  unfold blockScaleOffsetNat at heq
  have h1 : kb1 / 4 < k_sf_tiles := by omega
  have h2 : kb2 / 4 < k_sf_tiles := by omega
  have hpos : 0 < k_sf_tiles := by omega
  set t1 := (row1 / 128) * k_sf_tiles + kb1 / 4
  set t2 := (row2 / 128) * k_sf_tiles + kb2 / 4
  set in1 := ((row1 % 128) % 32) * 16 + ((row1 % 128) / 32) * 4 + (kb1 % 4)
  set in2 := ((row2 % 128) % 32) * 16 + ((row2 % 128) / 32) * 4 + (kb2 % 4)
  have hin1 : in1 < 512 := by omega
  have hin2 : in2 < 512 := by omega
  have heq_lin : t1 * 512 + in1 = t2 * 512 + in2 := by
    simpa only [t1, t2, in1, in2, Nat.add_assoc] using heq
  have htile : t1 = t2 := by omega
  have hin_eq : in1 = in2 := by omega
  have hm_tile : row1 / 128 = row2 / 128 := by
    have hd1 : t1 / k_sf_tiles = row1 / 128 := by
      show ((row1 / 128) * k_sf_tiles + kb1 / 4) / k_sf_tiles = row1 / 128
      rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt h1, Nat.add_zero]
    have hd2 : t2 / k_sf_tiles = row2 / 128 := by
      show ((row2 / 128) * k_sf_tiles + kb2 / 4) / k_sf_tiles = row2 / 128
      rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt h2, Nat.add_zero]
    rw [← hd1, ← hd2, htile]
  have hk_tile : kb1 / 4 = kb2 / 4 := by
    have ht' : (row1 / 128) * k_sf_tiles + kb1 / 4 = (row2 / 128) * k_sf_tiles + kb2 / 4 := htile
    rw [hm_tile] at ht'
    omega
  have hin_raw :
      ((row1 % 128) % 32) * 16 + ((row1 % 128) / 32) * 4 + (kb1 % 4) =
        ((row2 % 128) % 32) * 16 + ((row2 % 128) / 32) * 4 + (kb2 % 4) := hin_eq
  clear heq heq_lin htile hin1 hin2 hin_eq in1 in2 t1 t2 hk1 hk2 h1 h2 hpos
  have hk_in : kb1 % 4 = kb2 % 4 := by omega
  have hrep : (row1 % 128) / 32 = (row2 % 128) / 32 := by omega
  have hlane : (row1 % 128) % 32 = (row2 % 128) % 32 := by omega
  have hm_in : row1 % 128 = row2 % 128 := by omega
  exact ⟨by omega, by omega⟩

/-- Every valid `(row, k_block)` in `[0, 128 * m_tiles) × [0, 4 * k_sf_tiles)` stays strictly
within the `m_tiles * k_sf_tiles * 512`-byte tiled scale buffer. -/
theorem block_scale_tiled_offset_128x4_lt {row kb m_tiles k_sf_tiles : ℕ}
    (hr : row < 128 * m_tiles) (hk : kb < 4 * k_sf_tiles) :
    blockScaleOffsetNat row kb k_sf_tiles < m_tiles * k_sf_tiles * 512 := by
  unfold blockScaleOffsetNat
  have hmt : row / 128 < m_tiles := by omega
  have hkt : kb / 4 < k_sf_tiles := by omega
  have htile : (row / 128) * k_sf_tiles + kb / 4 + 1 ≤ m_tiles * k_sf_tiles := by
    have : (row / 128 + 1) * k_sf_tiles ≤ m_tiles * k_sf_tiles :=
      Nat.mul_le_mul_right k_sf_tiles hmt
    have : (row / 128 + 1) * k_sf_tiles = (row / 128) * k_sf_tiles + k_sf_tiles :=
      Nat.succ_mul _ _
    omega
  have hin : ((row % 128) % 32) * 16 + ((row % 128) / 32) * 4 + (kb % 4) < 512 := by omega
  nlinarith

private theorem u64_checked_add_none_sub {a b : U64} (h : U64.checked_add a b = none) :
    U64.max < a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  omega

/-- `block_scale_tiled_offset_128x4` computes `blockScaleOffsetNat` exactly without panicking,
returning `none` iff the true byte offset exceeds `u64::MAX`. -/
theorem block_scale_tiled_offset_128x4_spec (row k_block k_sf_tiles : U64) :
    subbyte.block_scale_tiled_offset_128x4 row k_block k_sf_tiles ⦃ r =>
      match r with
      | none => U64.max < blockScaleOffsetNat row.val k_block.val k_sf_tiles.val
      | some off => off.val = blockScaleOffsetNat row.val k_block.val k_sf_tiles.val ⦄ := by
  unfold subbyte.block_scale_tiled_offset_128x4
  apply WP.spec_bind (U64.div_spec row (by decide : (128#u64).val ≠ 0))
  intro m_tile hm_tile
  apply WP.spec_bind (U64.rem_spec row (by decide : (128#u64).val ≠ 0))
  intro m_in_tile hm_in
  apply WP.spec_bind (U64.rem_spec m_in_tile (by decide : (32#u64).val ≠ 0))
  intro lane hlane
  apply WP.spec_bind (U64.div_spec m_in_tile (by decide : (32#u64).val ≠ 0))
  intro rep hrep
  apply WP.spec_bind (U64.div_spec k_block (by decide : (4#u64).val ≠ 0))
  intro k_tile hk_tile
  apply WP.spec_bind (U64.rem_spec k_block (by decide : (4#u64).val ≠ 0))
  intro k_in_tile hk_in
  have h128 : (128#u64).val = 128 := rfl
  have h32 : (32#u64).val = 32 := rfl
  have h4 : (4#u64).val = 4 := rfl
  have h16 : (16#u64).val = 16 := rfl
  have h512 : (512#u64).val = 512 := rfl
  have hm_tile' : m_tile.val = row.val / 128 := by rw [hm_tile, h128]
  have hm_in' : m_in_tile.val = row.val % 128 := by rw [hm_in, h128]
  have hlane' : lane.val = row.val % 128 % 32 := by rw [hlane, hm_in', h32]
  have hrep' : rep.val = row.val % 128 / 32 := by rw [hrep, hm_in', h32]
  have hk_tile' : k_tile.val = k_block.val / 4 := by rw [hk_tile, h4]
  have hk_in' : k_in_tile.val = k_block.val % 4 := by rw [hk_in, h4]
  have hlane_lt : lane.val < 32 := by rw [hlane']; omega
  have hrep_lt : rep.val < 4 := by rw [hrep']; omega
  have hkin_lt : k_in_tile.val < 4 := by rw [hk_in']; omega
  simp only [lift, bind_ok]
  cases h0 : U64.checked_mul m_tile k_sf_tiles with
  | none =>
    rw [WP.spec_ok]
    have hgt := u64_checked_mul_none_sub h0
    rw [hm_tile'] at hgt
    unfold blockScaleOffsetNat
    set prod := (row.val / 128) * k_sf_tiles.val
    omega
  | some tile_idx =>
    dsimp only
    have hti0 := u64_checked_mul_some_sub h0
    cases h1 : U64.checked_add tile_idx k_tile with
    | none =>
      rw [WP.spec_ok]
      have hgt := u64_checked_add_none_sub h1
      rw [hti0, hm_tile', hk_tile'] at hgt
      unfold blockScaleOffsetNat
      set prod := (row.val / 128) * k_sf_tiles.val
      omega
    | some tile_idx1 =>
      dsimp only
      have hti1 := u64_checked_add_some_sub h1
      cases h2 : U64.checked_mul tile_idx1 512#u64 with
      | none =>
        rw [WP.spec_ok]
        have hgt := u64_checked_mul_none_sub h2
        rw [hti1, hti0, hm_tile', hk_tile', h512] at hgt
        unfold blockScaleOffsetNat
        exact Nat.lt_of_lt_of_le hgt
          (Nat.le_trans (Nat.le_add_right _ _)
            (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _)))
      | some tile_base =>
        dsimp only
        have htb := u64_checked_mul_some_sub h2
        cases h3 : U64.checked_mul lane 16#u64 with
        | none =>
          exfalso
          have hgt := u64_checked_mul_none_sub h3
          rw [h16, U64.max_eq] at hgt
          omega
        | some in_tile =>
          dsimp only
          have hin0 := u64_checked_mul_some_sub h3
          have h4_fit : rep.val * (4#u64).val ≤ U64.max := by
            rw [h4, U64.max_eq]; omega
          step as ⟨r4, hr4⟩
          have hr4_add : r4.val + k_in_tile.val ≤ U64.max := by
            rw [hr4, U64.max_eq]; omega
          step as ⟨r4k, hr4k⟩
          cases h4c : U64.checked_add in_tile r4k with
          | none =>
            exfalso
            have hgt := u64_checked_add_none_sub h4c
            rw [hin0, h16, hr4k, hr4, U64.max_eq] at hgt
            omega
          | some in_tile1 =>
            dsimp only
            have hin1 := u64_checked_add_some_sub h4c
            rw [WP.spec_ok]
            cases h5 : U64.checked_add tile_base in_tile1 with
            | none =>
              have hgt := u64_checked_add_none_sub h5
              unfold blockScaleOffsetNat
              rw [htb, h512, hti1, hti0, hm_tile', hk_tile', hin1, hin0, h16, hr4k, hr4,
                hlane', hrep', hk_in'] at hgt
              simpa [Nat.add_assoc] using hgt
            | some off =>
              dsimp only
              have hoff := u64_checked_add_some_sub h5
              unfold blockScaleOffsetNat
              rw [hoff, htb, h512, hti1, hti0, hm_tile', hk_tile', hin1, hin0, h16, hr4k, hr4,
                hlane', hrep', hk_in']
              simp [Nat.add_assoc]

end Rime.Cute
