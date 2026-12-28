import RimeCute.Funs
import Rime.Cute.Layout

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
  simp only [subbyte.BLACKWELL_SCALE_TILE_128X4]
  have hm_rows_fit : (32#u64).val * (4#u64).val ≤ U64.max := by rw [U64.max_eq]; decide
  step as ⟨m_tile_rows, hm_rows⟩
  have hm_rows_eq : m_tile_rows.val = 128 := by rw [hm_rows]
  have hm_rows_ne : m_tile_rows.val ≠ 0 := by omega
  apply WP.spec_bind (U64.div_spec row hm_rows_ne)
  intro m_tile hm_tile
  apply WP.spec_bind (U64.rem_spec row hm_rows_ne)
  intro m_in_tile hm_in
  apply WP.spec_bind (U64.rem_spec m_in_tile (by decide : (32#u64).val ≠ 0))
  intro lane hlane
  apply WP.spec_bind (U64.div_spec m_in_tile (by decide : (32#u64).val ≠ 0))
  intro rep hrep
  apply WP.spec_bind (U64.div_spec k_block (by decide : (4#u64).val ≠ 0))
  intro k_tile hk_tile
  apply WP.spec_bind (U64.rem_spec k_block (by decide : (4#u64).val ≠ 0))
  intro k_in_tile hk_in
  have h128 : m_tile_rows.val = 128 := hm_rows_eq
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
          have h1 : (1#u64).val = 1 := rfl
          have h1_fit : k_in_tile.val * (1#u64).val ≤ U64.max := by
            rw [h1, U64.max_eq]; omega
          step as ⟨k1, hk1⟩
          have hk1_eq : k1.val = k_in_tile.val := by
            rw [hk1]; omega
          have hr4_add : r4.val + k1.val ≤ U64.max := by
            rw [hr4, hk1_eq, U64.max_eq]; omega
          step as ⟨r4k, hr4k⟩
          have hr4k' : r4k.val = r4.val + k_in_tile.val := by rw [hr4k, hk1_eq]
          cases h4c : U64.checked_add in_tile r4k with
          | none =>
            exfalso
            have hgt := u64_checked_add_none_sub h4c
            rw [hin0, h16, hr4k', hr4, U64.max_eq] at hgt
            omega
          | some in_tile1 =>
            dsimp only
            have hin1 := u64_checked_add_some_sub h4c
            rw [WP.spec_ok]
            cases h5 : U64.checked_add tile_base in_tile1 with
            | none =>
              have hgt := u64_checked_add_none_sub h5
              unfold blockScaleOffsetNat
              rw [htb, h512, hti1, hti0, hm_tile', hk_tile', hin1, hin0, h16, hr4k', hr4,
                hlane', hrep', hk_in'] at hgt
              simpa [Nat.add_assoc] using hgt
            | some off =>
              dsimp only
              have hoff := u64_checked_add_some_sub h5
              unfold blockScaleOffsetNat
              rw [hoff, htb, h512, hti1, hti0, hm_tile', hk_tile', hin1, hin0, h16, hr4k', hr4,
                hlane', hrep', hk_in']
              simp [Nat.add_assoc]

/-- Exact 5-mode flat layout list of Blackwell's `128×4` block-scale factor layout. -/
def blackwell128x4Modes (m_tiles k_sf_tiles m_stride : U64) : List layout.Mode :=
  [ { shape := 32#u64, stride := 16#u64 },
    { shape := 4#u64, stride := 4#u64 },
    { shape := m_tiles, stride := m_stride },
    { shape := 4#u64, stride := 1#u64 },
    { shape := k_sf_tiles, stride := 512#u64 } ]

theorem blackwell128x4_crd2idx_eq (m_tiles k_sf_tiles m_stride : U64) (idx : ℕ)
    (hm : 0 < m_tiles.val) (_hk : 0 < k_sf_tiles.val) (hstr : m_stride.val = k_sf_tiles.val * 512)
    (hidx : idx < 512 * m_tiles.val * k_sf_tiles.val) :
    let ms := blackwell128x4Modes m_tiles k_sf_tiles m_stride
    let lane := idx % 32
    let rep := (idx / 32) % 4
    let m_tile := (idx / 128) % m_tiles.val
    let k_in := (idx / (128 * m_tiles.val)) % 4
    let k_tile := idx / (512 * m_tiles.val)
    crd2idxPrefix ms idx 5 =
      blockScaleOffsetNat (m_tile * 128 + rep * 32 + lane) (k_tile * 4 + k_in) k_sf_tiles.val := by
  intro ms lane rep m_tile k_in k_tile
  have h128 : 32 * 4 = 128 := rfl
  have h512 : 128 * 4 = 512 := rfl
  have hlt_kt : k_tile < k_sf_tiles.val := by
    have hpos : 0 < 512 * m_tiles.val := by nlinarith
    exact Nat.div_lt_of_lt_mul (by nlinarith)
  have hcrd :
      crd2idxPrefix ms idx 5 =
        lane * 16 + rep * 4 + m_tile * (k_sf_tiles.val * 512) + k_in * 1 + k_tile * 512 := by
    simp only [crd2idxPrefix, ms, blackwell128x4Modes, modeListSize, List.take, List.foldl,
      List.length_cons, List.length_nil, List.getElem!_cons_zero, List.getElem!_cons_succ]
    change (((0 + idx / 1 % 32 * 16) + idx / 32 % 4 * 4) +
        idx / (128) % m_tiles.val * m_stride.val) +
        idx / (128 * m_tiles.val) % 4 * 1 +
        idx / (128 * m_tiles.val * 4) * 512 = _
    rw [hstr, show 128 * m_tiles.val * 4 = 512 * m_tiles.val by ring]
    simp only [Nat.div_one, Nat.zero_add, lane, rep, m_tile, k_in, k_tile]
  rw [hcrd]
  unfold blockScaleOffsetNat
  have hlane_lt : lane < 32 := Nat.mod_lt _ (by decide)
  have hrep_lt : rep < 4 := Nat.mod_lt _ (by decide)
  have hkin_lt : k_in < 4 := Nat.mod_lt _ (by decide)
  have hrow_div : (m_tile * 128 + rep * 32 + lane) / 128 = m_tile := by omega
  have hrow_mod : (m_tile * 128 + rep * 32 + lane) % 128 = rep * 32 + lane := by omega
  have hkb_div : (k_tile * 4 + k_in) / 4 = k_tile := by omega
  have hkb_mod : (k_tile * 4 + k_in) % 4 = k_in := by omega
  rw [hrow_div, hrow_mod, hkb_div, hkb_mod]
  have hsub_mod : (rep * 32 + lane) % 32 = lane := by omega
  have hsub_div : (rep * 32 + lane) / 32 = rep := by omega
  rw [hsub_mod, hsub_div]
  ring

/-- Shared spec for `blackwell_scale_factor_modes_128x4`: validates non-zero tile counts and
`k_sf_tiles * 512 ≤ U64.max`, returning the exact 5-mode array from `BLACKWELL_SCALE_TILE_128X4`. -/
theorem blackwell_scale_factor_modes_128x4_spec (m_tiles k_sf_tiles : U64) :
    subbyte.blackwell_scale_factor_modes_128x4 m_tiles k_sf_tiles ⦃ r =>
      match r with
      | .Err .ZeroExtent => m_tiles.val = 0 ∨ k_sf_tiles.val = 0
      | .Err .Overflow => 0 < m_tiles.val ∧ 0 < k_sf_tiles.val ∧ U64.max < k_sf_tiles.val * 512
      | .Err _ => False
      | .Ok modes =>
          0 < m_tiles.val ∧ 0 < k_sf_tiles.val ∧ k_sf_tiles.val * 512 ≤ U64.max ∧
            ∃ m_stride : U64,
              m_stride.val = k_sf_tiles.val * 512 ∧
              modes.val = blackwell128x4Modes m_tiles k_sf_tiles m_stride ⦄ := by
  unfold subbyte.blackwell_scale_factor_modes_128x4
  simp only [subbyte.BLACKWELL_SCALE_TILE_128X4]
  by_cases hm0 : m_tiles = 0#u64
  · simp only [hm0, ↓reduceIte, WP.spec_ok]
    exact Or.inl rfl
  have hm_pos : 0 < m_tiles.val := by
    by_contra h0; apply hm0; apply UScalar.eq_of_val_eq; change m_tiles.val = 0; omega
  simp only [hm0, ↓reduceIte]
  by_cases hk0 : k_sf_tiles = 0#u64
  · simp only [hk0, ↓reduceIte, WP.spec_ok]
    exact Or.inr rfl
  have hk_pos : 0 < k_sf_tiles.val := by
    by_contra h0; apply hk0; apply UScalar.eq_of_val_eq; change k_sf_tiles.val = 0; omega
  simp only [hk0, ↓reduceIte, lift, bind_ok]
  cases hmul : U64.checked_mul k_sf_tiles 512#u64 with
  | none =>
    rw [WP.spec_ok]
    exact ⟨hm_pos, hk_pos, u64_checked_mul_none_sub hmul⟩
  | some m_stride =>
    have hstr_eq : m_stride.val = k_sf_tiles.val * 512 := u64_checked_mul_some_sub hmul
    have hstr_le : k_sf_tiles.val * 512 ≤ U64.max := by rw [← hstr_eq]; exact u64_val_le_max m_stride
    rw [WP.spec_ok]
    exact ⟨hm_pos, hk_pos, hstr_le, m_stride, hstr_eq, by rfl⟩

/-- `blackwell_scale_factor_flat_128x4` characterizes `ZeroExtent` and `Overflow` exactly, produces
a valid 5-mode `FlatLayout` of size and cosize `512 * m_tiles * k_sf_tiles`, agrees with
`blockScaleOffsetNat`, and maps `[0, 512 * m_tiles * k_sf_tiles)` bijectively onto itself. -/
theorem blackwell_scale_factor_flat_128x4_spec (m_tiles k_sf_tiles : U64) :
    subbyte.blackwell_scale_factor_flat_128x4 m_tiles k_sf_tiles ⦃ r =>
      match r with
      | .Err .ZeroExtent => m_tiles.val = 0 ∨ k_sf_tiles.val = 0
      | .Err .Overflow => 0 < m_tiles.val ∧ 0 < k_sf_tiles.val ∧ U64.max < k_sf_tiles.val * 512
      | .Err _ => False
      | .Ok flat =>
          0 < m_tiles.val ∧ 0 < k_sf_tiles.val ∧ k_sf_tiles.val * 512 ≤ U64.max ∧
            FlatLayoutOk flat ∧
            (∃ m_stride : U64,
              m_stride.val = k_sf_tiles.val * 512 ∧
              flat.modes.val = blackwell128x4Modes m_tiles k_sf_tiles m_stride) ∧
            flat.modes.val.length = 5 ∧
            modeListSize flat.modes.val = 512 * m_tiles.val * k_sf_tiles.val ∧
            modeListSpanSum flat.modes.val + 1 = 512 * m_tiles.val * k_sf_tiles.val ∧
            (∀ idx < 512 * m_tiles.val * k_sf_tiles.val,
              crd2idxPrefix flat.modes.val idx 5 =
                blockScaleOffsetNat
                  ((idx / 128) % m_tiles.val * 128 + (idx / 32) % 4 * 32 + idx % 32)
                  (idx / (512 * m_tiles.val) * 4 + (idx / (128 * m_tiles.val)) % 4)
                  k_sf_tiles.val) ∧
            (∀ idx < 512 * m_tiles.val * k_sf_tiles.val,
              crd2idxPrefix flat.modes.val idx 5 < 512 * m_tiles.val * k_sf_tiles.val) ∧
            (∀ i j, i < 512 * m_tiles.val * k_sf_tiles.val →
              j < 512 * m_tiles.val * k_sf_tiles.val →
              crd2idxPrefix flat.modes.val i 5 = crd2idxPrefix flat.modes.val j 5 → i = j) ∧
            (∀ off < 512 * m_tiles.val * k_sf_tiles.val,
              ∃ idx < 512 * m_tiles.val * k_sf_tiles.val,
                crd2idxPrefix flat.modes.val idx 5 = off) ⦄ := by
  unfold subbyte.blackwell_scale_factor_flat_128x4
  apply WP.spec_bind (blackwell_scale_factor_modes_128x4_spec m_tiles k_sf_tiles)
  intro r hr
  cases r with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
      core.convert.FromSame.from, WP.spec_ok] at hr ⊢ <;> exact hr
  | Ok modes =>
    obtain ⟨hm_pos, hk_pos, hstr_le, m_stride, hstr_eq, hmodes_eq⟩ := hr
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    have hmax_usize : 5 < Usize.max := by scalar_tac
    step with Array.index_usize_spec as ⟨m0, hm0⟩
    have hroom0 : (alloc.vec.Vec.new layout.Mode).val.length < Usize.max := by
      simp [alloc.vec.Vec.new]; omega
    step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
    step with Array.index_usize_spec as ⟨m1, hm1⟩
    have hroom1 : v1.val.length < Usize.max := by rw [hv1]; simp [alloc.vec.Vec.new]; omega
    step with alloc.vec.Vec.push_spec as ⟨v2, hv2⟩
    step with Array.index_usize_spec as ⟨m2, hm2⟩
    have hroom2 : v2.val.length < Usize.max := by rw [hv2, hv1]; simp [alloc.vec.Vec.new]; omega
    step with alloc.vec.Vec.push_spec as ⟨v3, hv3⟩
    step with Array.index_usize_spec as ⟨m3, hm3⟩
    have hroom3 : v3.val.length < Usize.max := by rw [hv3, hv2, hv1]; simp [alloc.vec.Vec.new]; omega
    step with alloc.vec.Vec.push_spec as ⟨v4, hv4⟩
    step with Array.index_usize_spec as ⟨m4, hm4⟩
    have hroom4 : v4.val.length < Usize.max := by rw [hv4, hv3, hv2, hv1]; simp [alloc.vec.Vec.new]; omega
    step with alloc.vec.Vec.push_spec as ⟨v5, hv5⟩
    have hv5_eq : v5.val = blackwell128x4Modes m_tiles k_sf_tiles m_stride := by
      rw [hv5, hv4, hv3, hv2, hv1]
      simp [alloc.vec.Vec.new, hm0, hm1, hm2, hm3, hm4, hmodes_eq, blackwell128x4Modes]
    apply WP.spec_mono (flat_layout_new_spec v5)
    rintro r hr
    cases r with
    | Err e =>
      exfalso
      dsimp only at hr
      obtain ⟨_, m, hm_in, hm_z⟩ := hr
      rw [hv5_eq] at hm_in
      simp only [blackwell128x4Modes, List.mem_cons, List.not_mem_nil, or_false] at hm_in
      rcases hm_in with rfl | rfl | rfl | rfl | rfl <;> simp at hm_z <;> omega
    | Ok flat =>
      dsimp only at hr ⊢
      obtain ⟨hok, _, hmodes⟩ := hr
      rw [hv5_eq] at hmodes
      change flat.modes.val = blackwell128x4Modes m_tiles k_sf_tiles m_stride at hmodes
      have hlen : flat.modes.val.length = 5 := by rw [hmodes]; rfl
      have hsz : modeListSize flat.modes.val = 512 * m_tiles.val * k_sf_tiles.val := by
        rw [hmodes]
        change 1 * 32 * 4 * m_tiles.val * 4 * k_sf_tiles.val = 512 * m_tiles.val * k_sf_tiles.val
        ring
      have hspan : modeListSpanSum flat.modes.val + 1 = 512 * m_tiles.val * k_sf_tiles.val := by
        rw [hmodes]
        simp only [blackwell128x4Modes, modeListSpanSum]
        change 0 + (32 - 1) * 16 + (4 - 1) * 4 + (m_tiles.val - 1) * m_stride.val +
          (4 - 1) * 1 + (k_sf_tiles.val - 1) * 512 + 1 = 512 * m_tiles.val * k_sf_tiles.val
        rw [hstr_eq]
        have hm1 : m_tiles.val = (m_tiles.val - 1) + 1 := by omega
        have hk1 : k_sf_tiles.val = (k_sf_tiles.val - 1) + 1 := by omega
        calc 0 + (32 - 1) * 16 + (4 - 1) * 4 + (m_tiles.val - 1) * (k_sf_tiles.val * 512) +
              (4 - 1) * 1 + (k_sf_tiles.val - 1) * 512 + 1
          _ = 512 + (m_tiles.val - 1) * (k_sf_tiles.val * 512) + (k_sf_tiles.val - 1) * 512 := by omega
          _ = ((k_sf_tiles.val - 1) + 1) * 512 + (m_tiles.val - 1) * (k_sf_tiles.val * 512) := by ring
          _ = k_sf_tiles.val * 512 + (m_tiles.val - 1) * (k_sf_tiles.val * 512) := by rw [← hk1]
          _ = ((m_tiles.val - 1) + 1) * (k_sf_tiles.val * 512) := by ring
          _ = m_tiles.val * (k_sf_tiles.val * 512) := by rw [← hm1]
          _ = 512 * m_tiles.val * k_sf_tiles.val := by ring
      refine ⟨hm_pos, hk_pos, hstr_le, hok, ⟨m_stride, hstr_eq, hmodes⟩, hlen, hsz, hspan,
        fun idx hidx => by rw [hmodes]; exact blackwell128x4_crd2idx_eq m_tiles k_sf_tiles m_stride idx hm_pos hk_pos hstr_eq hidx,
        ?_, ?_, ?_⟩
      · intro idx hidx
        rw [hmodes, blackwell128x4_crd2idx_eq m_tiles k_sf_tiles m_stride idx hm_pos hk_pos hstr_eq hidx]
        have hlt_m : (idx / 128) % m_tiles.val < m_tiles.val := Nat.mod_lt _ hm_pos
        have hlt_k : idx / (512 * m_tiles.val) < k_sf_tiles.val :=
          Nat.div_lt_of_lt_mul (by nlinarith)
        have hlt_r : (idx / 128) % m_tiles.val * 128 + (idx / 32) % 4 * 32 + idx % 32 < 128 * m_tiles.val := by
          have : ((idx / 128) % m_tiles.val + 1) * 128 ≤ m_tiles.val * 128 := Nat.mul_le_mul_right 128 hlt_m
          have h1 : (idx / 32) % 4 < 4 := Nat.mod_lt _ (by decide)
          have h2 : idx % 32 < 32 := Nat.mod_lt _ (by decide)
          omega
        have hlt_kb : idx / (512 * m_tiles.val) * 4 + idx / (128 * m_tiles.val) % 4 < 4 * k_sf_tiles.val := by
          have : (idx / (512 * m_tiles.val) + 1) * 4 ≤ k_sf_tiles.val * 4 := Nat.mul_le_mul_right 4 hlt_k
          have h1 : idx / (128 * m_tiles.val) % 4 < 4 := Nat.mod_lt _ (by decide)
          omega
        have := block_scale_tiled_offset_128x4_lt hlt_r hlt_kb
        linarith
      · intro i j hi hj heq
        rw [hmodes, blackwell128x4_crd2idx_eq m_tiles k_sf_tiles m_stride i hm_pos hk_pos hstr_eq hi,
          blackwell128x4_crd2idx_eq m_tiles k_sf_tiles m_stride j hm_pos hk_pos hstr_eq hj] at heq
        have hlt_ki : i / (512 * m_tiles.val) < k_sf_tiles.val := Nat.div_lt_of_lt_mul (by nlinarith)
        have hlt_kj : j / (512 * m_tiles.val) < k_sf_tiles.val := Nat.div_lt_of_lt_mul (by nlinarith)
        have hki : i / (512 * m_tiles.val) * 4 + i / (128 * m_tiles.val) % 4 < 4 * k_sf_tiles.val := by
          have : (i / (512 * m_tiles.val) + 1) * 4 ≤ k_sf_tiles.val * 4 := Nat.mul_le_mul_right 4 hlt_ki
          have : i / (128 * m_tiles.val) % 4 < 4 := Nat.mod_lt _ (by decide); omega
        have hkj : j / (512 * m_tiles.val) * 4 + j / (128 * m_tiles.val) % 4 < 4 * k_sf_tiles.val := by
          have : (j / (512 * m_tiles.val) + 1) * 4 ≤ k_sf_tiles.val * 4 := Nat.mul_le_mul_right 4 hlt_kj
          have : j / (128 * m_tiles.val) % 4 < 4 := Nat.mod_lt _ (by decide); omega
        obtain ⟨hrow_eq, hkb_eq⟩ := block_scale_tiled_offset_128x4_injective hki hkj heq
        have hi_rem : i % 128 = (i / 32) % 4 * 32 + i % 32 := by omega
        have hj_rem : j % 128 = (j / 32) % 4 * 32 + j % 32 := by omega
        have hmt_eq : (i / 128) % m_tiles.val = (j / 128) % m_tiles.val := by omega
        have h128_eq : i % 128 = j % 128 := by omega
        have hkt_eq : i / (512 * m_tiles.val) = j / (512 * m_tiles.val) := by omega
        have hkin_eq : i / (128 * m_tiles.val) % 4 = j / (128 * m_tiles.val) % 4 := by omega
        have hq_i : i / (128 * m_tiles.val) = i / (512 * m_tiles.val) * 4 + i / (128 * m_tiles.val) % 4 := by
          have h4 := Nat.div_add_mod (i / (128 * m_tiles.val)) 4
          have hdiv : i / (128 * m_tiles.val) / 4 = i / (512 * m_tiles.val) := by
            rw [Nat.div_div_eq_div_mul, show 128 * m_tiles.val * 4 = 512 * m_tiles.val by ring]
          rw [hdiv] at h4; omega
        have hq_j : j / (128 * m_tiles.val) = j / (512 * m_tiles.val) * 4 + j / (128 * m_tiles.val) % 4 := by
          have h4 := Nat.div_add_mod (j / (128 * m_tiles.val)) 4
          have hdiv : j / (128 * m_tiles.val) / 4 = j / (512 * m_tiles.val) := by
            rw [Nat.div_div_eq_div_mul, show 128 * m_tiles.val * 4 = 512 * m_tiles.val by ring]
          rw [hdiv] at h4; omega
        have hq_eq : i / (128 * m_tiles.val) = j / (128 * m_tiles.val) := by omega
        have hd_i : i / 128 = i / (128 * m_tiles.val) * m_tiles.val + (i / 128) % m_tiles.val := by
          have hm' := Nat.div_add_mod (i / 128) m_tiles.val
          rw [Nat.div_div_eq_div_mul] at hm'; linarith
        have hd_j : j / 128 = j / (128 * m_tiles.val) * m_tiles.val + (j / 128) % m_tiles.val := by
          have hm' := Nat.div_add_mod (j / 128) m_tiles.val
          rw [Nat.div_div_eq_div_mul] at hm'; linarith
        have hd_eq : i / 128 = j / 128 := by rw [hd_i, hd_j, hq_eq, hmt_eq]
        omega
      · intro off hoff
        set tile := off / 512
        set rem := off % 512
        set m_tile := tile / k_sf_tiles.val
        set k_tile := tile % k_sf_tiles.val
        set lane := rem / 16
        set rep := (rem % 16) / 4
        set k_in := rem % 4
        have htile_lt : tile < m_tiles.val * k_sf_tiles.val :=
          Nat.div_lt_of_lt_mul (by linarith)
        have hmt_lt : m_tile < m_tiles.val := Nat.div_lt_of_lt_mul (by linarith)
        have hkt_lt : k_tile < k_sf_tiles.val := Nat.mod_lt _ hk_pos
        have hlane_lt : lane < 32 := by omega
        have hrep_lt : rep < 4 := by omega
        have hkin_lt : k_in < 4 := by omega
        set blk := (k_tile * 4 + k_in) * m_tiles.val + m_tile
        set idx := blk * 128 + rep * 32 + lane
        have hidx_lt : idx < 512 * m_tiles.val * k_sf_tiles.val := by
          have h1 : k_tile * 4 + k_in + 1 ≤ 4 * k_sf_tiles.val := by omega
          have h2 : blk + 1 ≤ 4 * k_sf_tiles.val * m_tiles.val := by
            have hm1 := Nat.mul_le_mul_right m_tiles.val h1
            have hm2 : (k_tile * 4 + k_in + 1) * m_tiles.val = (k_tile * 4 + k_in) * m_tiles.val + m_tiles.val :=
              Nat.succ_mul _ _
            have hblk : blk = (k_tile * 4 + k_in) * m_tiles.val + m_tile := rfl
            omega
          have h3 : (blk + 1) * 128 ≤ 4 * k_sf_tiles.val * m_tiles.val * 128 := Nat.mul_le_mul_right 128 h2
          have h4 : 4 * k_sf_tiles.val * m_tiles.val * 128 = 512 * m_tiles.val * k_sf_tiles.val := by ring
          have hidx_def : idx = blk * 128 + rep * 32 + lane := rfl
          omega
        refine ⟨idx, hidx_lt, ?_⟩
        rw [hmodes, blackwell128x4_crd2idx_eq m_tiles k_sf_tiles m_stride idx hm_pos hk_pos hstr_eq hidx_lt]
        have hsplit_blk : ∀ (B r l : ℕ), l < 32 → r < 4 →
            (B * 128 + r * 32 + l) % 32 = l ∧
            (B * 128 + r * 32 + l) / 32 % 4 = r ∧
            (B * 128 + r * 32 + l) / 128 = B := fun B r l hl hr => by omega
        obtain ⟨hd1, hd2, hidx_128⟩ := hsplit_blk blk rep lane hlane_lt hrep_lt
        have hd3 : (idx / 128) % m_tiles.val = m_tile := by
          rw [hidx_128]; show ((k_tile * 4 + k_in) * m_tiles.val + m_tile) % m_tiles.val = m_tile
          rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hmt_lt]
        have hidx_128m : idx / (128 * m_tiles.val) = k_tile * 4 + k_in := by
          rw [← Nat.div_div_eq_div_mul, hidx_128]
          show ((k_tile * 4 + k_in) * m_tiles.val + m_tile) / m_tiles.val = k_tile * 4 + k_in
          rw [Nat.mul_comm (k_tile * 4 + k_in), Nat.mul_add_div hm_pos, Nat.div_eq_of_lt hmt_lt, Nat.add_zero]
        have hd4 : (idx / (128 * m_tiles.val)) % 4 = k_in := by rw [hidx_128m]; omega
        have hd5 : idx / (512 * m_tiles.val) = k_tile := by
          rw [show 512 * m_tiles.val = 128 * m_tiles.val * 4 by ring, ← Nat.div_div_eq_div_mul, hidx_128m]
          omega
        rw [hd1, hd2, hd3, hd4, hd5]
        unfold blockScaleOffsetNat
        have hrow_s : ∀ (mt r l : ℕ), l < 32 → r < 4 →
            (mt * 128 + r * 32 + l) / 128 = mt ∧
            (mt * 128 + r * 32 + l) % 128 = r * 32 + l ∧
            (r * 32 + l) % 32 = l ∧
            (r * 32 + l) / 32 = r := fun mt r l hl hr => by omega
        obtain ⟨h1, h2, h5, h6⟩ := hrow_s m_tile rep lane hlane_lt hrep_lt
        have hkb_s : ∀ (kt ki : ℕ), ki < 4 →
            (kt * 4 + ki) / 4 = kt ∧ (kt * 4 + ki) % 4 = ki := fun kt ki hki => by omega
        obtain ⟨h3, h4⟩ := hkb_s k_tile k_in hkin_lt
        rw [h1, h2, h3, h4, h5, h6]
        have ht_rec : m_tile * k_sf_tiles.val + k_tile = tile := by
          have h := Nat.div_add_mod tile k_sf_tiles.val
          rw [Nat.mul_comm] at h; exact h
        rw [ht_rec]
        have hoff_rec : ∀ (x : ℕ), (x / 512) * 512 + (x % 512 / 16) * 16 + (x % 512 % 16 / 4) * 4 + x % 512 % 4 = x :=
          fun x => by omega
        exact hoff_rec off

/-- Elements per TMA inner-extent group (`1` for dense scalar dtypes, `16` for packed FP4/FP6). -/
def tmaGroupElemsNat : copy.TmaDataType → ℕ
  | .U4x16Align8B | .U4x16Align16B | .U6x16Align16B => 16
  | _ => 1

/-- Bytes per TMA inner-extent group (`1/2/4/8` for dense dtypes; `8/16/16` for packed FP4/FP6). -/
def tmaGroupBytesNat : copy.TmaDataType → ℕ
  | .Uint8 => 1
  | .Uint16 | .Float16 | .BFloat16 => 2
  | .Uint32 | .Int32 | .Float32 | .Float32Ftz | .TFloat32 | .TFloat32Ftz => 4
  | .Uint64 | .Int64 | .Float64 => 8
  | .U4x16Align8B => 8
  | .U4x16Align16B | .U6x16Align16B => 16

/-- `TmaDataType::inner_extent_bytes` computes exact inner byte width for all 16 CUDA TMA dtypes
(including Blackwell 16-element sub-byte packed formats), with mutually exclusive error conditions. -/
theorem tma_data_type_inner_extent_bytes_spec (dt : copy.TmaDataType) (elems : U64) :
    copy.TmaDataType.inner_extent_bytes dt elems ⦃ r =>
      let ge := tmaGroupElemsNat dt
      let gb := tmaGroupBytesNat dt
      match r with
      | .Err (.InnerBoxBytesInvalid b) =>
          b = 0#u64 ∧ ge = 16 ∧ (elems.val = 0 ∨ elems.val % 16 ≠ 0)
      | .Err .ArithmeticOverflow =>
          (ge = 1 ∨ (0 < elems.val ∧ elems.val % 16 = 0)) ∧
            U64.max < (elems.val / ge) * gb
      | .Err _ => False
      | .Ok bytes =>
          (ge = 1 ∨ (0 < elems.val ∧ elems.val % 16 = 0)) ∧
            bytes.val = (elems.val / ge) * gb ⦄ := by
  unfold copy.TmaDataType.inner_extent_bytes copy.TmaDataType.element_bytes
  cases dt <;> simp only [bind_ok, tmaGroupElemsNat, tmaGroupBytesNat]
  -- Dense scalar variants (13 cases): all follow the exact same checked_mul pattern.
  all_goals first
    | (simp only [lift, bind_ok]
       cases hm : U64.checked_mul elems _ with
       | none =>
         rw [WP.spec_ok]; exact ⟨Or.inl trivial, by simpa [Nat.div_one] using u64_checked_mul_none_sub hm⟩
       | some b =>
         rw [WP.spec_ok]; exact ⟨Or.inl trivial, by simpa [Nat.div_one] using u64_checked_mul_some_sub hm⟩)
    | (by_cases hz : elems = 0#u64
       · rw [ite_eq_left hz, WP.spec_ok]
         exact ⟨rfl, trivial, Or.inl (by rw [hz]; rfl)⟩
       · have hpos : 0 < elems.val := by
           by_contra h0; apply hz; apply UScalar.eq_of_val_eq; change elems.val = 0; omega
         rw [ite_eq_right hz]
         apply WP.spec_bind (core.num.U64.is_multiple_of.spec elems 16#u64)
         intro is_mul his
         have h16 : (16#u64).val = 16 := rfl
         rw [h16] at his
         by_cases hmod : elems.val % 16 = 0
         · have ht : is_mul = true := by simpa [hmod] using his
           simp only [ht, ↓reduceIte]
           apply WP.spec_bind (U64.div_spec elems (by show (16#u64).val ≠ 0; rw [h16]; omega))
           intro grps hgrps
           simp only [lift, bind_ok]
           cases hm : U64.checked_mul grps _ with
           | none =>
             rw [WP.spec_ok]
             have hgt := u64_checked_mul_none_sub hm
             rw [hgrps, h16] at hgt
             exact ⟨Or.inr ⟨hpos, hmod⟩, hgt⟩
           | some b =>
             rw [WP.spec_ok]
             have hb := u64_checked_mul_some_sub hm
             rw [hgrps, h16] at hb
             exact ⟨Or.inr ⟨hpos, hmod⟩, hb⟩
         · have hf : is_mul = false := by
             cases is_mul
             · rfl
             · exact absurd (his.mp rfl) hmod
           simp only [hf, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
           exact ⟨trivial, trivial, Or.inr hmod⟩)

private theorem tma_elems_check_range (bytes : U64) (gb ge : ℕ) (el : U64)
    (hmod : bytes.val % gb = 0) (_hgb_pos : 0 < gb) (hge_pos : 0 < ge)
    (hel : el.val = (bytes.val / gb) * ge) :
    (if el = 0#u64
      then ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
      else
        if el > UScalar.cast .U64 core.num.U32.MAX
        then ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
        else ok (core.result.Result.Ok (UScalar.cast .U32 el))) ⦃ r =>
      match r with
      | .Err (.InnerBoxBytesInvalid b) => b = bytes ∧ bytes.val % gb ≠ 0
      | .Err .ArithmeticOverflow =>
          bytes.val % gb = 0 ∧ (bytes.val = 0 ∨ U32.max < (bytes.val / gb) * ge)
      | .Err _ => False
      | .Ok elems =>
          bytes.val % gb = 0 ∧ 0 < elems.val ∧ elems.val = (bytes.val / gb) * ge ⦄ := by
  have hu32max : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
    have hmax : core.num.U32.MAX.val = U32.max := by rw [core.num.U32.MAX, U32.max_eq]; rfl
    rw [UScalar.cast_val_eq, UScalarTy.U64_numBits_eq, hmax, U32.max_eq]
    omega
  by_cases hez : el = 0#u64
  · simp only [hez, ↓reduceIte, WP.spec_ok]
    have hel0 : el.val = 0 := by rw [hez]; rfl
    rw [hel] at hel0
    have hq0 : bytes.val / gb = 0 := by
      rcases Nat.mul_eq_zero.mp hel0 with h | h
      · exact h
      · omega
    have hb0 : bytes.val = 0 := by
      have hdm := Nat.div_add_mod bytes.val gb
      rw [hq0, hmod] at hdm; omega
    exact ⟨hmod, Or.inl hb0⟩
  · have hel_pos : 0 < el.val := by
      by_contra h0; apply hez; apply UScalar.eq_of_val_eq; change el.val = 0; omega
    simp only [hez, ↓reduceIte]
    by_cases hgt : el > UScalar.cast .U64 core.num.U32.MAX
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
      have hgtv : U32.max < el.val := by
        have := (UScalar.lt_equiv (UScalar.cast .U64 core.num.U32.MAX) el).mp hgt
        rwa [hu32max] at this
      rw [hel] at hgtv
      exact ⟨hmod, Or.inr hgtv⟩
    · have hle : el.val ≤ U32.max := by
        have := mt (UScalar.lt_equiv (UScalar.cast .U64 core.num.U32.MAX) el).mpr hgt
        rw [hu32max] at this; change ¬(U32.max < el.val) at this; omega
      simp only [hgt, ↓reduceIte, WP.spec_ok]
      have hcast : (UScalar.cast .U32 el).val = el.val := by
        rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq,
          Nat.mod_eq_of_lt (by rw [U32.max_eq] at hle; omega)]
      exact ⟨hmod, by rw [hcast]; exact hel_pos, by rw [hcast, hel]⟩

private theorem tma_dense_elems_step (bytes gb : U64) (hgb_pos : 0 < gb.val) :
    (if gb = 0#u64
      then ok (core.result.Result.Err (copy.TmaSpecError.InnerBoxBytesInvalid bytes))
      else do
        let b ← core.num.U64.is_multiple_of bytes gb
        if b
        then do
          let elems ← bytes / gb
          if elems = 0#u64
          then ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
          else do
            let i ← lift (UScalar.cast .U64 core.num.U32.MAX)
            if elems > i
            then ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
            else do
              let i1 ← lift (UScalar.cast .U32 elems)
              ok (core.result.Result.Ok i1)
        else ok (core.result.Result.Err (copy.TmaSpecError.InnerBoxBytesInvalid bytes))) ⦃ r =>
      match r with
      | .Err (.InnerBoxBytesInvalid b) => b = bytes ∧ bytes.val % gb.val ≠ 0
      | .Err .ArithmeticOverflow =>
          bytes.val % gb.val = 0 ∧ (bytes.val = 0 ∨ U32.max < (bytes.val / gb.val) * 1)
      | .Err _ => False
      | .Ok elems =>
          bytes.val % gb.val = 0 ∧ 0 < elems.val ∧ elems.val = (bytes.val / gb.val) * 1 ⦄ := by
  have hnz : gb ≠ 0#u64 := fun h => by
    have h0 : gb.val = 0 := by rw [h]; rfl
    omega
  simp only [hnz, ↓reduceIte]
  apply WP.spec_bind (core.num.U64.is_multiple_of.spec bytes gb)
  intro is_mul his
  by_cases hmod : bytes.val % gb.val = 0
  · have ht : is_mul = true := by simpa [hmod] using his
    simp only [ht, ↓reduceIte]
    apply WP.spec_bind (U64.div_spec bytes (by omega))
    intro el hel
    simp only [lift, bind_ok]
    exact tma_elems_check_range bytes gb.val 1 el hmod hgb_pos (by decide) (by rw [hel, Nat.mul_one])
  · have hf : is_mul = false := by
      cases is_mul
      · rfl
      · exact absurd (his.mp rfl) hmod
    simp only [hf, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨trivial, hmod⟩

private theorem tma_subbyte_elems_step (bytes gb : U64) (hgb_pos : 0 < gb.val) :
    (do
      let b ← core.num.U64.is_multiple_of bytes gb
      if b
      then do
        let i ← bytes / gb
        let o1 ← lift (U64.checked_mul i 16#u64)
        match o1 with
        | none => ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
        | some e =>
          if e = 0#u64
          then ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
          else do
            let i1 ← lift (UScalar.cast .U64 core.num.U32.MAX)
            if e > i1
            then ok (core.result.Result.Err copy.TmaSpecError.ArithmeticOverflow)
            else do
              let i2 ← lift (UScalar.cast .U32 e)
              ok (core.result.Result.Ok i2)
      else ok (core.result.Result.Err (copy.TmaSpecError.InnerBoxBytesInvalid bytes))) ⦃ r =>
      match r with
      | .Err (.InnerBoxBytesInvalid b) => b = bytes ∧ bytes.val % gb.val ≠ 0
      | .Err .ArithmeticOverflow =>
          bytes.val % gb.val = 0 ∧ (bytes.val = 0 ∨ U32.max < (bytes.val / gb.val) * 16)
      | .Err _ => False
      | .Ok elems =>
          bytes.val % gb.val = 0 ∧ 0 < elems.val ∧ elems.val = (bytes.val / gb.val) * 16 ⦄ := by
  apply WP.spec_bind (core.num.U64.is_multiple_of.spec bytes gb)
  intro is_mul his
  by_cases hmod : bytes.val % gb.val = 0
  · have ht : is_mul = true := by simpa [hmod] using his
    simp only [ht, ↓reduceIte]
    apply WP.spec_bind (U64.div_spec bytes (by omega))
    intro grps hgrps
    simp only [lift, bind_ok]
    cases hm : U64.checked_mul grps 16#u64 with
    | none =>
      rw [WP.spec_ok]
      have hgt := u64_checked_mul_none_sub hm
      rw [hgrps] at hgt
      have h32lt64 : U32.max < U64.max := by rw [U32.max_eq, U64.max_eq]; decide
      exact ⟨hmod, Or.inr (by change U64.max < (bytes.val / gb.val) * 16 at hgt; omega)⟩
    | some el =>
      have hel := u64_checked_mul_some_sub hm
      rw [hgrps] at hel
      exact tma_elems_check_range bytes gb.val 16 el hmod hgb_pos (by decide) hel
  · have hf : is_mul = false := by
      cases is_mul
      · rfl
      · exact absurd (his.mp rfl) hmod
    simp only [hf, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨trivial, hmod⟩

/-- `TmaDataType::inner_elems_for_bytes` computes the exact inverse element count for all 16 CUDA
TMA dtypes with mutually exclusive error conditions (`InnerBoxBytesInvalid`, `ArithmeticOverflow`). -/
theorem tma_data_type_inner_elems_for_bytes_spec (dt : copy.TmaDataType) (bytes : U64) :
    copy.TmaDataType.inner_elems_for_bytes dt bytes ⦃ r =>
      let ge := tmaGroupElemsNat dt
      let gb := tmaGroupBytesNat dt
      match r with
      | .Err (.InnerBoxBytesInvalid b) => b = bytes ∧ bytes.val % gb ≠ 0
      | .Err .ArithmeticOverflow =>
          bytes.val % gb = 0 ∧
            (bytes.val = 0 ∨ U32.max < (bytes.val / gb) * ge)
      | .Err _ => False
      | .Ok elems =>
          bytes.val % gb = 0 ∧ 0 < elems.val ∧
            elems.val = (bytes.val / gb) * ge ⦄ := by
  unfold copy.TmaDataType.inner_elems_for_bytes copy.TmaDataType.element_bytes
  cases dt <;> simp only [bind_ok, tmaGroupElemsNat, tmaGroupBytesNat]
  · exact tma_dense_elems_step bytes 1#u64 (by show 0 < 1; omega)
  · exact tma_dense_elems_step bytes 2#u64 (by show 0 < 2; omega)
  · exact tma_dense_elems_step bytes 4#u64 (by show 0 < 4; omega)
  · exact tma_dense_elems_step bytes 4#u64 (by show 0 < 4; omega)
  · exact tma_dense_elems_step bytes 8#u64 (by show 0 < 8; omega)
  · exact tma_dense_elems_step bytes 8#u64 (by show 0 < 8; omega)
  · exact tma_dense_elems_step bytes 2#u64 (by show 0 < 2; omega)
  · exact tma_dense_elems_step bytes 4#u64 (by show 0 < 4; omega)
  · exact tma_dense_elems_step bytes 8#u64 (by show 0 < 8; omega)
  · exact tma_dense_elems_step bytes 2#u64 (by show 0 < 2; omega)
  · exact tma_dense_elems_step bytes 4#u64 (by show 0 < 4; omega)
  · exact tma_dense_elems_step bytes 4#u64 (by show 0 < 4; omega)
  · exact tma_dense_elems_step bytes 4#u64 (by show 0 < 4; omega)
  · exact tma_subbyte_elems_step bytes 8#u64 (by show 0 < 8; omega)
  · exact tma_subbyte_elems_step bytes 16#u64 (by show 0 < 16; omega)
  · exact tma_subbyte_elems_step bytes 16#u64 (by show 0 < 16; omega)

/-- Exact round-trip: for every `TmaDataType` and positive `u32`-bounded element count divisible
by `tmaGroupElemsNat dt`, `inner_extent_bytes` followed by `inner_elems_for_bytes` recovers `elems`. -/
theorem tma_inner_extent_elems_roundtrip (dt : copy.TmaDataType) (elems : U64)
    (hpos : 0 < elems.val) (hle : elems.val ≤ U32.max)
    (hdiv : elems.val % tmaGroupElemsNat dt = 0) :
    (do
      let r1 ← copy.TmaDataType.inner_extent_bytes dt elems
      match r1 with
      | core.result.Result.Err e => ok (core.result.Result.Err e)
      | core.result.Result.Ok b => copy.TmaDataType.inner_elems_for_bytes dt b) ⦃ r =>
      match r with
      | core.result.Result.Ok out => out.val = elems.val
      | core.result.Result.Err _ => False ⦄ := by
  have hgb_pos : 0 < tmaGroupBytesNat dt := by cases dt <;> decide
  have hgb_le : tmaGroupBytesNat dt ≤ 16 := by cases dt <;> decide
  have hge_pos : 0 < tmaGroupElemsNat dt := by cases dt <;> decide
  have hfit : (elems.val / tmaGroupElemsNat dt) * tmaGroupBytesNat dt ≤ U64.max := by
    have hq : elems.val / tmaGroupElemsNat dt ≤ U32.max := Nat.le_trans (Nat.div_le_self _ _) hle
    have h1 : (elems.val / tmaGroupElemsNat dt) * tmaGroupBytesNat dt ≤ U32.max * 16 :=
      Nat.mul_le_mul hq hgb_le
    rw [U32.max_eq] at h1
    rw [U64.max_eq]
    omega
  step with tma_data_type_inner_extent_bytes_spec dt elems as ⟨res, hres⟩
  cases res with
  | Err e =>
    cases e <;> simp only at hres
    · rcases hres with ⟨_, hge16, hz | hnd⟩
      · omega
      · rw [hge16] at hdiv; exact absurd hdiv hnd
    · omega
  | Ok bytes =>
    obtain ⟨_, hbytes⟩ := hres
    step with tma_data_type_inner_elems_for_bytes_spec dt bytes as ⟨res2, hres2⟩
    have hbmod : bytes.val % tmaGroupBytesNat dt = 0 := by rw [hbytes]; exact Nat.mul_mod_left _ _
    have hdiv_back : (bytes.val / tmaGroupBytesNat dt) * tmaGroupElemsNat dt = elems.val := by
      rw [hbytes, Nat.mul_div_cancel _ hgb_pos]
      have := Nat.div_add_mod elems.val (tmaGroupElemsNat dt)
      rw [hdiv, Nat.add_zero, Nat.mul_comm] at this
      exact this
    have hb_pos : 0 < bytes.val := by
      have hq_pos : 0 < elems.val / tmaGroupElemsNat dt := by
        have hdm := Nat.div_add_mod elems.val (tmaGroupElemsNat dt)
        rw [hdiv, Nat.add_zero] at hdm
        cases hq : elems.val / tmaGroupElemsNat dt with
        | zero => rw [hq, Nat.mul_zero] at hdm; omega
        | succ _ => exact Nat.succ_pos _
      rw [hbytes]; exact Nat.mul_pos hq_pos hgb_pos
    cases res2 with
    | Err e =>
      cases e <;> simp only at hres2
      · exact absurd hbmod hres2.2
      · rcases hres2.2 with hz | hgt
        · omega
        · rw [hdiv_back] at hgt; omega
    | Ok out =>
      dsimp only at hres2 ⊢
      rw [hres2.2.2, hdiv_back]

/-- `TmaDataType::element_bytes` returns `none` iff the dtype is a sub-byte packed Blackwell
format (`tmaGroupElemsNat = 16`), and `some gb` matching `tmaGroupBytesNat` for dense types. -/
theorem tma_data_type_element_bytes_spec (dt : copy.TmaDataType) :
    copy.TmaDataType.element_bytes dt ⦃ r =>
      match r with
      | none => tmaGroupElemsNat dt = 16
      | some b => tmaGroupElemsNat dt = 1 ∧ b.val = tmaGroupBytesNat dt ⦄ := by
  cases dt <;> simp [copy.TmaDataType.element_bytes, tmaGroupElemsNat, tmaGroupBytesNat, WP.spec_ok]

/-- `TmaDataType::inner_box_bytes` computes exact inner box width for `u32` box extents by
widening to `u64` and delegating to `inner_extent_bytes`. -/
theorem tma_data_type_inner_box_bytes_spec (dt : copy.TmaDataType) (box_dim_0 : U32) :
    copy.TmaDataType.inner_box_bytes dt box_dim_0 ⦃ r =>
      let ge := tmaGroupElemsNat dt
      let gb := tmaGroupBytesNat dt
      match r with
      | .Err (.InnerBoxBytesInvalid b) =>
          b = 0#u64 ∧ ge = 16 ∧ (box_dim_0.val = 0 ∨ box_dim_0.val % 16 ≠ 0)
      | .Err .ArithmeticOverflow =>
          (ge = 1 ∨ (0 < box_dim_0.val ∧ box_dim_0.val % 16 = 0)) ∧
            U64.max < (box_dim_0.val / ge) * gb
      | .Err _ => False
      | .Ok bytes =>
          (ge = 1 ∨ (0 < box_dim_0.val ∧ box_dim_0.val % 16 = 0)) ∧
            bytes.val = (box_dim_0.val / ge) * gb ⦄ := by
  unfold copy.TmaDataType.inner_box_bytes
  simp only [lift, bind_ok]
  have hcast : (UScalar.cast .U64 box_dim_0).val = box_dim_0.val := by scalar_tac
  apply WP.spec_mono (tma_data_type_inner_extent_bytes_spec dt (UScalar.cast .U64 box_dim_0))
  intro r hr
  simpa only [hcast] using hr

/-- `TmaDataType::requires_blackwell` is `true` iff the dtype is one of the 3 sub-byte packed formats. -/
theorem tma_data_type_requires_blackwell_spec (dt : copy.TmaDataType) :
    copy.TmaDataType.requires_blackwell dt ⦃ b =>
      b = true ↔ tmaGroupElemsNat dt = 16 ⦄ := by
  cases dt <;> simp [copy.TmaDataType.requires_blackwell, tmaGroupElemsNat, WP.spec_ok]

/-- `TmaDataType::is_float_for_nan_oob` is `true` iff the dtype is one of the 7 CUDA float TMA formats. -/
theorem tma_data_type_is_float_for_nan_oob_spec (dt : copy.TmaDataType) :
    copy.TmaDataType.is_float_for_nan_oob dt ⦃ b =>
      b = true ↔ (dt = .Float16 ∨ dt = .Float32 ∨ dt = .Float64 ∨ dt = .BFloat16 ∨
        dt = .Float32Ftz ∨ dt = .TFloat32 ∨ dt = .TFloat32Ftz) ⦄ := by
  cases dt <;> simp [copy.TmaDataType.is_float_for_nan_oob, WP.spec_ok]

/-- `TmaDataType::from_code` is an exact bijection between `0..=15` and the 16 CUDA TMA dtypes. -/
theorem tma_data_type_from_code_spec (code : U32) :
    copy.TmaDataType.from_code code ⦃ r =>
      match r with
      | none => 15 < code.val
      | some .Uint8 => code.val = 0
      | some .Uint16 => code.val = 1
      | some .Uint32 => code.val = 2
      | some .Int32 => code.val = 3
      | some .Uint64 => code.val = 4
      | some .Int64 => code.val = 5
      | some .Float16 => code.val = 6
      | some .Float32 => code.val = 7
      | some .Float64 => code.val = 8
      | some .BFloat16 => code.val = 9
      | some .Float32Ftz => code.val = 10
      | some .TFloat32 => code.val = 11
      | some .TFloat32Ftz => code.val = 12
      | some .U4x16Align8B => code.val = 13
      | some .U4x16Align16B => code.val = 14
      | some .U6x16Align16B => code.val = 15 ⦄ := by
  unfold copy.TmaDataType.from_code
  split <;> simp only [WP.spec_ok]
  all_goals first | decide | (
    next h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 =>
    by_contra h
    have hcases : code.val = 0 ∨ code.val = 1 ∨ code.val = 2 ∨ code.val = 3 ∨
        code.val = 4 ∨ code.val = 5 ∨ code.val = 6 ∨ code.val = 7 ∨
        code.val = 8 ∨ code.val = 9 ∨ code.val = 10 ∨ code.val = 11 ∨
        code.val = 12 ∨ code.val = 13 ∨ code.val = 14 ∨ code.val = 15 := by omega
    rcases hcases with hv | hv | hv | hv | hv | hv | hv | hv | hv | hv | hv | hv | hv | hv | hv | hv
    · exact h0 (UScalar.eq_of_val_eq hv)
    · exact h1 (UScalar.eq_of_val_eq hv)
    · exact h2 (UScalar.eq_of_val_eq hv)
    · exact h3 (UScalar.eq_of_val_eq hv)
    · exact h4 (UScalar.eq_of_val_eq hv)
    · exact h5 (UScalar.eq_of_val_eq hv)
    · exact h6 (UScalar.eq_of_val_eq hv)
    · exact h7 (UScalar.eq_of_val_eq hv)
    · exact h8 (UScalar.eq_of_val_eq hv)
    · exact h9 (UScalar.eq_of_val_eq hv)
    · exact h10 (UScalar.eq_of_val_eq hv)
    · exact h11 (UScalar.eq_of_val_eq hv)
    · exact h12 (UScalar.eq_of_val_eq hv)
    · exact h13 (UScalar.eq_of_val_eq hv)
    · exact h14 (UScalar.eq_of_val_eq hv)
    · exact h15 (UScalar.eq_of_val_eq hv))

/-- `TmaInterleave::required_addr_alignment` returns `32` for `B32` and `16` otherwise. -/
theorem tma_interleave_required_addr_alignment_spec (il : copy.TmaInterleave) :
    copy.TmaInterleave.required_addr_alignment il ⦃ a =>
      a.val = match il with | .B32 => 32 | .None | .B16 => 16 ⦄ := by
  cases il <;> simp [copy.TmaInterleave.required_addr_alignment, WP.spec_ok]

/-- `TmaInterleave::from_code` is an exact bijection on `0..=2`. -/
theorem tma_interleave_from_code_spec (code : U32) :
    copy.TmaInterleave.from_code code ⦃ r =>
      match r with
      | none => 2 < code.val
      | some .None => code.val = 0
      | some .B16 => code.val = 1
      | some .B32 => code.val = 2 ⦄ := by
  unfold copy.TmaInterleave.from_code
  split <;> simp only [WP.spec_ok]
  all_goals first | decide | (
    next h0 h1 h2 =>
    by_contra h
    have hcases : code.val = 0 ∨ code.val = 1 ∨ code.val = 2 := by omega
    rcases hcases with hv | hv | hv
    · exact h0 (UScalar.eq_of_val_eq hv)
    · exact h1 (UScalar.eq_of_val_eq hv)
    · exact h2 (UScalar.eq_of_val_eq hv))

/-- `TmaL2Promotion::from_code` is an exact bijection on `0..=3`. -/
theorem tma_l2_promotion_from_code_spec (code : U32) :
    copy.TmaL2Promotion.from_code code ⦃ r =>
      match r with
      | none => 3 < code.val
      | some .None => code.val = 0
      | some .B64 => code.val = 1
      | some .B128 => code.val = 2
      | some .B256 => code.val = 3 ⦄ := by
  unfold copy.TmaL2Promotion.from_code
  split <;> simp only [WP.spec_ok]
  all_goals first | decide | (
    next h0 h1 h2 h3 =>
    by_contra h
    have hcases : code.val = 0 ∨ code.val = 1 ∨ code.val = 2 ∨ code.val = 3 := by omega
    rcases hcases with hv | hv | hv | hv
    · exact h0 (UScalar.eq_of_val_eq hv)
    · exact h1 (UScalar.eq_of_val_eq hv)
    · exact h2 (UScalar.eq_of_val_eq hv)
    · exact h3 (UScalar.eq_of_val_eq hv))

/-- `TmaOobFill::from_code` is an exact bijection on `0..=1`. -/
theorem tma_oob_fill_from_code_spec (code : U32) :
    copy.TmaOobFill.from_code code ⦃ r =>
      match r with
      | none => 1 < code.val
      | some .Zero => code.val = 0
      | some .NanRequestZeroFma => code.val = 1 ⦄ := by
  unfold copy.TmaOobFill.from_code
  split <;> simp only [WP.spec_ok]
  all_goals first | decide | (
    next h0 h1 =>
    by_contra h
    have hcases : code.val = 0 ∨ code.val = 1 := by omega
    rcases hcases with hv | hv
    · exact h0 (UScalar.eq_of_val_eq hv)
    · exact h1 (UScalar.eq_of_val_eq hv))

end Rime.Cute
