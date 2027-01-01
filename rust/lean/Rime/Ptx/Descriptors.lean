import Rime.Ptx.Ir
import Rime.Schedule.Plan
import NV.Async.Tcgen05

/-!
# What the tensor cores read from the descriptors `rime_ptx` encodes, by nvgpu-lean's semantics

`rime_ptx::codegen::ir` packs a shared-memory matrix descriptor from a start address, a leading and a stride offset,
a base offset and a swizzle. nvgpu-lean (`NV`) decodes one as `wgmma` (`NV.Async.Wgmma.Desc.decode`) and as
`tcgen05.mma` (`NV.Async.Tcgen05.sdesc`) do, and says where an operand's element `(mn, k)` then sits in shared memory
(`NV.Async.Wgmma.Desc.addrOf`), swizzled as a TMA copy stores it (`NV.Async.Swizzle.apply`). These theorems take
nvgpu-lean's reading of the bits, not a second one of Rime's:
- `encode_smem_matrix_desc_spec` / `encode_tcgen05_smem_desc_spec`: every descriptor Rime encodes decodes to its own
  fields (the offsets as the 16-byte units they keep), on Hopper and on Blackwell.
- `k_major_swizzled_reads_rows_of_the_span`: with the stride offset of 8 rows of a swizzle's span, element `(mn, k)` of
  a matrix by rows of K is where a TMA copy of rows one span wide put it.
- `k_major_swizzled_descriptor_reads_tma_rows`, `mn_major_descriptor_reads_tma_atoms` and
  `core_matrix_descriptor_reads_core_matrices`: the offsets `swizzle_lbo_sbo`, `swizzle_mn_major_lbo_sbo` and
  `core_matrix_lbo_sbo` give, encoded for `tcgen05.mma`, read every element where Rime's stagers and TMA copies put it.
- `decode_smem_matrix_desc_spec` / `decode_tcgen05_idesc_reads_as_nv`: the audit reads descriptors as nvgpu-lean's
  decoders do, the block-scaled kinds' instruction descriptors as every one `IDesc.decodeScaled` accepts.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

/-- The swizzle nvgpu-lean names for each of Rime's. -/
def nvSwizzle : _root_.rime_cute.swizzle.SwizzleMode → NV.Async.Swizzle
  | .None => .none
  | .B32 => .b32
  | .B64 => .b64
  | .B128 => .b128

private theorem tma_mask (bits : Std.U8) (x : Std.U64)
    (width : bits = 1#u8 ∨ bits = 2#u8 ∨ bits = 3#u8) :
    _root_.rime_cute.swizzle.Swizzle.apply_u64 ⟨bits, 4#u8, 3#u8⟩ x ⦃ y =>
      y.val = x.val ^^^ (((x.val >>> 7) &&& (2 ^ bits.val - 1)) <<< 4) ⦄ := by
  have nz : bits ≠ 0#u8 := by rcases width with rfl | rfl | rfl <;> decide
  unfold _root_.rime_cute.swizzle.Swizzle.apply_u64
  simp only [nz, ↓reduceIte]
  have small : bits.val ≤ 3 := by rcases width with rfl | rfl | rfl <;> decide
  have power : 1 ≤ 2 ^ bits.val ∧ 2 ^ bits.val ≤ (8 : Nat) := by
    rcases width with rfl | rfl | rfl <;> decide
  step as ⟨p, hp⟩
  have hpv : p.val = 2 ^ bits.val := by
    rw [hp, U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq, Nat.shiftLeft_eq]
    rcases width with rfl | rfl | rfl <;> decide
  step as ⟨mask, hm⟩
  step as ⟨shift, hs⟩
  step as ⟨line, hl⟩
  simp only [lift, bind_ok]
  step as ⟨delta, hd⟩
  have hhigh : (line &&& mask).val = (x.val >>> 7) &&& (2 ^ bits.val - 1) := by
    rw [UScalar.val_and, hl, hs, hm, hpv]
  have fit : (line &&& mask).val ≤ 7 := by rw [hhigh]; exact le_trans Nat.and_le_right (by omega)
  show (x ^^^ delta).val = _
  rw [UScalar.val_xor, hd, U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]
  have bounded : (line &&& mask).val <<< 4 < 2 ^ 64 := by rw [Nat.shiftLeft_eq]; omega
  rw [Nat.mod_eq_of_lt bounded, hhigh]

/-- The four hardware mode addresses agree with the TMA store and
applying the same mode to the physical address recovers every byte. -/
theorem swizzle_addresses (mode : _root_.rime_cute.swizzle.SwizzleMode) (x : Std.U64) :
    (do let sw ← _root_.rime_cute.swizzle.SwizzleMode.swizzle mode
        _root_.rime_cute.swizzle.Swizzle.apply_u64 sw x) ⦃ y =>
      y.val = (nvSwizzle mode).apply x.val ∧ (nvSwizzle mode).apply y.val = x.val ⦄ := by
  have same : (do let sw ← _root_.rime_cute.swizzle.SwizzleMode.swizzle mode
                  _root_.rime_cute.swizzle.Swizzle.apply_u64 sw x) ⦃ y =>
      y.val = (nvSwizzle mode).apply x.val ⦄ := by
    cases mode
    · simp [_root_.rime_cute.swizzle.SwizzleMode.swizzle, _root_.rime_cute.swizzle.Swizzle.NONE,
        _root_.rime_cute.swizzle.Swizzle.apply_u64, nvSwizzle, NV.Async.Swizzle.apply]
    · simp only [_root_.rime_cute.swizzle.SwizzleMode.swizzle, _root_.rime_cute.swizzle.Swizzle.B32, bind_ok]
      exact tma_mask 1#u8 x (Or.inl rfl)
    · simp only [_root_.rime_cute.swizzle.SwizzleMode.swizzle, _root_.rime_cute.swizzle.Swizzle.B64, bind_ok]
      exact tma_mask 2#u8 x (Or.inr (Or.inl rfl))
    · simp only [_root_.rime_cute.swizzle.SwizzleMode.swizzle, _root_.rime_cute.swizzle.Swizzle.B128, bind_ok]
      exact tma_mask 3#u8 x (Or.inr (Or.inr rfl))
  apply WP.spec_mono same
  intro y hy
  refine ⟨hy, ?_⟩
  rw [hy]
  have inv := Rime.Schedule.tmaSwizzleXor_involutive x.val
  cases mode
  · rfl
  · simpa [nvSwizzle, NV.Async.Swizzle.apply, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow,
      Rime.Schedule.tmaSwizzleXor] using inv 1 (by decide)
  · simpa [nvSwizzle, NV.Async.Swizzle.apply, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow,
      Rime.Schedule.tmaSwizzleXor] using inv 3 (by decide)
  · simpa [nvSwizzle, NV.Async.Swizzle.apply, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow,
      Rime.Schedule.tmaSwizzleXor] using inv 7 (by decide)

/-- Column bits selecting a 16-byte atom within one matrix row. -/
def columnBits : _root_.rime_cute.swizzle.SwizzleMode → ℕ
  | .None => 0
  | .B32 => 1
  | .B64 => 2
  | .B128 => 3

private theorem field_bit {x y lo width i : ℕ}
    (h : x / 2 ^ lo % 2 ^ width = y / 2 ^ lo % 2 ^ width)
    (low : lo ≤ i) (high : i < lo + width) : x.testBit i = y.testBit i := by
  rw [← Nat.and_two_pow_sub_one_eq_mod, ← Nat.and_two_pow_sub_one_eq_mod] at h
  have bit := congrArg (fun z : ℕ => z.testBit (i - lo)) h
  have keep : i - lo < width := by omega
  simpa only [Nat.testBit_and, Nat.testBit_two_pow_sub_one, keep, decide_true, Bool.and_true,
    Nat.testBit_div_two_pow, Nat.sub_add_cancel low] using bit

private theorem physical_bit (mode : _root_.rime_cute.swizzle.SwizzleMode) (x i : ℕ) :
    ((nvSwizzle mode).apply x).testBit i =
      if 4 ≤ i ∧ i < 4 + columnBits mode then Bool.xor (x.testBit i) (x.testBit (i + 3)) else x.testBit i := by
  have addr : (nvSwizzle mode).apply x =
      x ^^^ (((x / 2 ^ 7) &&& (2 ^ columnBits mode - 1)) <<< 4) := by
    cases mode <;> simp [nvSwizzle, NV.Async.Swizzle.apply, columnBits, Nat.shiftRight_eq_div_pow]
  rw [addr, Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_and,
    Nat.testBit_two_pow_sub_one, Nat.testBit_div_two_pow]
  by_cases low : 4 ≤ i
  · have hi : i - 4 + 7 = i + 3 := by omega
    have active : i - 4 < columnBits mode ↔ i < 4 + columnBits mode := by omega
    by_cases high : i < 4 + columnBits mode <;> simp [low, hi, active, high]
  · simp [low]

/-- A warp phase transfers eight 16-byte atoms from the same column
in an aligned eight-row tile. Each of their 32 words reaches a different
four-byte bank. Bits 2 through 6 select the bank in NV's memory model.
The two low bits here only require matching byte positions within words. -/
theorem swizzle_banks (mode : _root_.rime_cute.swizzle.SwizzleMode) (a b : Std.U64)
    (tile : a.val / 2 ^ (7 + columnBits mode) = b.val / 2 ^ (7 + columnBits mode))
    (col : a.val / 16 % 2 ^ columnBits mode = b.val / 16 % 2 ^ columnBits mode)
    (byte : a.val % 4 = b.val % 4) :
    (do let sw ← _root_.rime_cute.swizzle.SwizzleMode.swizzle mode
        let x ← _root_.rime_cute.swizzle.Swizzle.apply_u64 sw a
        let y ← _root_.rime_cute.swizzle.Swizzle.apply_u64 sw b
        ok (x, y)) ⦃ p => p.1.val / 4 % 32 = p.2.val / 4 % 32 → a = b ⦄ := by
  have x := swizzle_addresses mode a
  have y := swizzle_addresses mode b
  obtain ⟨sw, hs⟩ : ∃ sw, _root_.rime_cute.swizzle.SwizzleMode.swizzle mode = ok sw := by
    cases mode <;> exact ⟨_, rfl⟩
  simp only [hs, bind_ok] at x y ⊢
  apply WP.spec_bind x
  intro left hl
  apply WP.spec_bind y
  intro right hr
  simp only [WP.spec_ok, hl.1, hr.1]
  intro bank
  have width : columnBits mode ≤ 3 := by cases mode <;> decide
  have same (i : ℕ) (low : 2 ≤ i) (high : i < 7) :=
    field_bit (lo := 2) (width := 5) (i := i) bank low high
  have column (i : ℕ) (low : 4 ≤ i) (high : i < 4 + columnBits mode) :=
    field_bit (lo := 4) (width := columnBits mode) (i := i) col low high
  apply UScalar.eq_of_val_eq
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases small : i < 2
  · apply field_bit (lo := 0) (width := 2) _ (by omega) small
    simpa using byte
  by_cases line : i < 7
  · have h := same i (by omega) line
    rw [physical_bit, physical_bit] at h
    by_cases within : 4 ≤ i ∧ i < 4 + columnBits mode
    · exact column i within.1 within.2
    · simpa only [within, ↓reduceIte] using h
  by_cases outer : 7 + columnBits mode ≤ i
  · have h := congrArg (fun z : ℕ => z.testBit (i - (7 + columnBits mode))) tile
    simpa only [Nat.testBit_div_two_pow, Nat.sub_add_cancel outer] using h
  have lo : 4 ≤ i - 3 := by omega
  have hi : i - 3 < 4 + columnBits mode := by omega
  have h := same (i - 3) (by omega) (by omega)
  rw [physical_bit, physical_bit, ite_eq_left ⟨lo, hi⟩, ite_eq_left ⟨lo, hi⟩, column _ lo hi,
    Nat.sub_add_cancel (by omega : 3 ≤ i)] at h
  cases e : b.val.testBit (i - 3) <;> simpa [e] using h


/-- The fields a descriptor of these arguments holds: each offset in the 16-byte units it keeps, 14 bits of them. -/
def descOf (start lbo sbo : Std.U32) (base : Std.U8) (swz : _root_.rime_cute.swizzle.SwizzleMode) : NV.Async.Wgmma.Desc :=
  { start := start.val / 16 % 2 ^ 14 * 16, lbo := lbo.val / 16 % 2 ^ 14 * 16, sbo := sbo.val / 16 % 2 ^ 14 * 16,
    baseOffset := base.val % 8, swizzle := nvSwizzle swz }

private theorem field_ofNat (n lo w : Nat) (hn : n < 2 ^ 64) (hlo : lo < 64) :
    NV.Async.Wgmma.field (UInt64.ofNat n) lo w = n / 2 ^ lo % 2 ^ w := by
  unfold NV.Async.Wgmma.field
  rw [UInt64.toNat_shiftRight, Nat.toUInt64_eq, UInt64.toNat_ofNat', UInt64.toNat_ofNat', Nat.mod_eq_of_lt hn,
    Nat.mod_eq_of_lt (show lo < 2 ^ 64 by omega), Nat.mod_eq_of_lt hlo, Nat.shiftRight_eq_div_pow]

/-- How `wgmma` and `tcgen05.mma` read the fields of `d`, whose value is `F`. -/
private theorem decode_fields (d : Std.U64) (start_addr lbo sbo : Std.U32) (base_off : Std.U8)
    (swz : _root_.rime_cute.swizzle.SwizzleMode) (extra : Nat)
    (hextra : extra = 0 ∨ extra = 2 ^ 46 ∨ extra = 2 ^ 46 + 2 ^ 52)
    (hd : d.val = start_addr.val / 16 % 2 ^ 14 + lbo.val / 16 % 2 ^ 14 * 2 ^ 16 + sbo.val / 16 % 2 ^ 14 * 2 ^ 32 +
      base_off.val % 8 * 2 ^ 49 + swizzleCode swz * 2 ^ 62 + extra) :
    NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val) = descOf start_addr lbo sbo base_off swz := by
  have hlt : d.val < 2 ^ 64 := by scalar_tac
  have hsw := swizzleCode_lt swz
  have f := fun lo w (h : lo < 64) => field_ofNat d.val lo w hlt h
  have hcode : d.val / 2 ^ 62 % 2 ^ 2 = swizzleCode swz := by rw [hd]; omega
  unfold NV.Async.Wgmma.Desc.decode descOf
  rw [f 0 14 (by decide), f 16 14 (by decide), f 32 14 (by decide), f 49 3 (by decide), f 62 2 (by decide), hcode]
  simp only [NV.Async.Wgmma.Desc.mk.injEq, Nat.shiftLeft_eq]
  -- The fields in order, the last (`absLbo`) `false` in both: `wgmma` reads no absolute leading address.
  refine ⟨?_, ?_, ?_, ?_, ?_, trivial⟩
  · rw [hd]; omega
  · rw [hd]; omega
  · rw [hd]; omega
  · rw [hd]; omega
  · cases swz <;> rfl

/-- A Hopper `wgmma` reads every field of the descriptor `encode_smem_matrix_desc` packs as it was given. -/
theorem encode_smem_matrix_desc_spec
    (start_addr lbo sbo : Std.U32) (base_off : Std.U8) (swz : _root_.rime_cute.swizzle.SwizzleMode) :
    _root_.rime_cute.swizzle.encode_smem_matrix_desc start_addr lbo sbo base_off swz ⦃ d =>
      NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val) = descOf start_addr lbo sbo base_off swz ⦄ := by
  apply WP.spec_mono (encode_smem_matrix_desc_val start_addr lbo sbo base_off swz)
  intro d hd
  exact decode_fields d start_addr lbo sbo base_off swz 0 (Or.inl rfl) (by rw [Nat.add_zero]; exact hd)

/-- A Blackwell `tcgen05.mma` reads the descriptor `encode_tcgen05_smem_desc` packs as the same fields: its version
bits are `0b001`, its leading offset relative, and its swizzle one of the four Rime names. -/
theorem encode_tcgen05_smem_desc_spec
    (start_addr lbo sbo : Std.U32) (base_off : Std.U8) (swz : _root_.rime_cute.swizzle.SwizzleMode) :
    _root_.rime_cute.swizzle.encode_tcgen05_smem_desc start_addr lbo sbo base_off swz ⦃ d =>
      NV.Async.Tcgen05.sdesc (UInt64.ofNat d.val) = .ok (descOf start_addr lbo sbo base_off swz) ⦄ := by
  apply WP.spec_mono (encode_tcgen05_smem_desc_val start_addr lbo sbo base_off swz)
  intro d hd
  have hlt : d.val < 2 ^ 64 := by scalar_tac
  have hsw := swizzleCode_lt swz
  have f := fun lo w (h : lo < 64) => field_ofNat d.val lo w hlt h
  have hversion : d.val / 2 ^ 46 % 2 ^ 3 = 1 := by rw [hd]; omega
  have habsolute : d.val / 2 ^ 52 % 2 ^ 1 = 0 := by rw [hd]; omega
  have hmode : d.val / 2 ^ 61 % 2 ^ 3 = 2 * swizzleCode swz := by rw [hd]; omega
  have hdecode := decode_fields d start_addr lbo sbo base_off swz (2 ^ 46) (Or.inr (Or.inl rfl)) hd
  unfold NV.Async.Tcgen05.sdesc
  rw [f 46 3 (by decide), f 52 1 (by decide), f 61 3 (by decide), hversion, habsolute, hmode]
  cases swz <;> simp [swizzleCode, hdecode] <;> rfl

/-- Blackwell K96 absolute-leading `tcgen05` descriptor packs the same `descOf` fields (with `second_buf` in the
leading field and `base_off = 0`), sets version bits `46..48` to `0b001`, sets absolute bit `52` to `1`, and encodes
the same swizzle mode bits `61..63`. -/
theorem encode_tcgen05_smem_desc_abs_spec
    (start_addr second_buf sbo : Std.U32) (swz : _root_.rime_cute.swizzle.SwizzleMode) :
    _root_.rime_cute.swizzle.encode_tcgen05_smem_desc_abs start_addr second_buf sbo swz ⦃ d =>
      NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val) = descOf start_addr second_buf sbo 0#u8 swz ∧
      NV.Async.Wgmma.field (UInt64.ofNat d.val) 46 3 = 1 ∧
      NV.Async.Wgmma.field (UInt64.ofNat d.val) 52 1 = 1 ∧
      NV.Async.Wgmma.field (UInt64.ofNat d.val) 61 3 = 2 * swizzleCode swz ⦄ := by
  unfold _root_.rime_cute.swizzle.encode_tcgen05_smem_desc_abs
  apply WP.spec_bind (encode_tcgen05_smem_desc_val start_addr second_buf sbo 0#u8 swz)
  intro base hbase
  have h0u8 : (0#u8).val = 0 := rfl
  rw [h0u8] at hbase
  have hsw := swizzleCode_lt swz
  have hbit52 : (base.val / 2 ^ 52) % 2 = 0 := by rw [hbase]; omega
  step as ⟨bit52, hbit52_val⟩
  have hb52 : bit52.val = 2 ^ 52 := by
    rw [hbit52_val, U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq, Nat.shiftLeft_eq]
    decide
  have hor : (base ||| bit52).val = base.val + 2 ^ 52 := by
    rw [UScalar.val_or, hb52]
    exact nat_or_pow2_eq_add base.val 52 hbit52
  set d := base ||| bit52
  have hd : d.val = start_addr.val / 16 % 2 ^ 14 + second_buf.val / 16 % 2 ^ 14 * 2 ^ 16 +
      sbo.val / 16 % 2 ^ 14 * 2 ^ 32 + (0#u8).val % 8 * 2 ^ 49 +
      swizzleCode swz * 2 ^ 62 + (2 ^ 46 + 2 ^ 52) := by
    rw [hor, hbase, h0u8]; omega
  have hlt : d.val < 2 ^ 64 := by scalar_tac
  have f := fun lo w (h : lo < 64) => field_ofNat d.val lo w hlt h
  refine ⟨decode_fields d start_addr second_buf sbo 0#u8 swz (2 ^ 46 + 2 ^ 52) (Or.inr (Or.inr rfl)) hd,
    ?_, ?_, ?_⟩
  · rw [f 46 3 (by decide), hd, h0u8]; omega
  · rw [f 52 1 (by decide), hd, h0u8]; omega
  · rw [f 61 3 (by decide), hd, h0u8]; omega

/-- Without a base offset, nvgpu-lean reads element `(mn, k)` of a matrix by rows of K, under a swizzle of span `W`
and a stride offset of 8 rows of it, where a TMA copy of rows `W` bytes wide stores the byte row `mn` holds `k`
elements in: the swizzle of `start + mn * W + k * bytes`. -/
theorem k_major_swizzled_reads_rows_of_the_span (start lbo : Nat) (s : NV.Async.Swizzle) (t : NV.Async.Wgmma.InType)
    (mn k : Nat) (hspan : s.span ≠ 0) :
    NV.Async.Wgmma.Desc.addrOf { start, lbo, sbo := 8 * s.span, baseOffset := 0, swizzle := s } t true mn k =
      s.apply (start + mn * s.span + k * (t.bits / 8)) := by
  have hrows : mn % 8 * s.span + mn / 8 * (8 * s.span) = mn * s.span :=
    calc mn % 8 * s.span + mn / 8 * (8 * s.span) = (mn % 8 + 8 * (mn / 8)) * s.span := by ring
      _ = mn * s.span := by rw [Nat.mod_add_div]
  have hbeq : (s.span == 0) = false := by simp [hspan]
  unfold NV.Async.Wgmma.Desc.addrOf
  simp only [hbeq, Bool.false_eq_true, ↓reduceIte, Nat.zero_mod, Nat.sub_zero, Nat.mod_self, Nat.mul_zero,
    Nat.add_zero]
  rw [hrows, Nat.add_assoc]

/-- Every operand element is 1, 2 or 4 bytes, a whole fraction of a 16-byte chunk. -/
private theorem bytes_fill_a_chunk (t : NV.Async.Wgmma.InType) :
    0 < t.bits / 8 ∧ t.bits / 8 * (16 / (t.bits / 8)) = 16 := by
  cases t <;> decide

/-- Where the stagers of unswizzled matrices put byte `b` of row `r`, rows being `rb` bytes long: in the core matrix (8
rows of 16 bytes) of its 8 rows and 16 bytes, those of 8 rows `8 * rb` apart and those along a row 128 apart. -/
def coreMatrixOffset (rb r b : Nat) : Nat := r / 8 * (8 * rb) + b / 16 * 128 + r % 8 * 16 + b % 16

/-- An unswizzled matrix by rows of K with a leading offset of 128 and a stride offset of 8 rows: nvgpu-lean reads its
element `(mn, k)` at the byte row `mn` holds `k` elements in, laid out in core matrices (`coreMatrixOffset`). -/
theorem k_major_core_matrices (start rb : Nat) (t : NV.Async.Wgmma.InType) (mn k : Nat) :
    NV.Async.Wgmma.Desc.addrOf { start, lbo := 128, sbo := 8 * rb, baseOffset := 0, swizzle := .none } t true mn k =
      start + coreMatrixOffset rb mn (k * (t.bits / 8)) := by
  obtain ⟨hpos, hfill⟩ := bytes_fill_a_chunk t
  have hchunk : 16 / (t.bits / 8) * (t.bits / 8) = 16 := by rw [Nat.mul_comm]; exact hfill
  have hmod : k % (16 / (t.bits / 8)) * (t.bits / 8) = k * (t.bits / 8) % 16 := by
    have h := Nat.mul_mod_mul_right (t.bits / 8) k (16 / (t.bits / 8))
    rw [hchunk] at h
    exact h.symm
  have hdiv : k / (16 / (t.bits / 8)) = k * (t.bits / 8) / 16 := by
    have h := Nat.mul_div_mul_right k (16 / (t.bits / 8)) hpos
    rw [hchunk] at h
    exact h.symm
  unfold NV.Async.Wgmma.Desc.addrOf coreMatrixOffset
  simp only [NV.Async.Swizzle.span, NV.Async.Swizzle.apply, beq_self_eq_true, ↓reduceIte, Nat.zero_mod,
    Nat.sub_zero, Nat.mod_self, Nat.mul_zero, Nat.add_zero, hmod, hdiv]
  omega

/-- An unswizzled matrix by rows of MN, of `rows` rows of K: with a leading offset of 128 along K and a stride offset of
`16 * rows` along MN, nvgpu-lean reads element `(mn, k)` where the stagers of such matrices put byte `mn * bytes` of row
`k`: each 16 bytes of MN `rows` rows of 16 bytes tall, in core matrices of 8 rows. -/
theorem mn_major_core_matrices (start rows : Nat) (t : NV.Async.Wgmma.InType) (mn k : Nat) :
    NV.Async.Wgmma.Desc.addrOf { start, lbo := 128, sbo := rows * 16, baseOffset := 0, swizzle := .none } t false mn k =
      start + mn * (t.bits / 8) / 16 * (rows * 16) + k / 8 * 128 + k % 8 * 16 + mn * (t.bits / 8) % 16 := by
  obtain ⟨hpos, hfill⟩ := bytes_fill_a_chunk t
  have hchunk : 16 / (t.bits / 8) * (t.bits / 8) = 16 := by rw [Nat.mul_comm]; exact hfill
  have hmod : mn % (16 / (t.bits / 8)) * (t.bits / 8) = mn * (t.bits / 8) % 16 := by
    have h := Nat.mul_mod_mul_right (t.bits / 8) mn (16 / (t.bits / 8))
    rw [hchunk] at h
    exact h.symm
  have hdiv : mn / (16 / (t.bits / 8)) = mn * (t.bits / 8) / 16 := by
    have h := Nat.mul_div_mul_right mn (16 / (t.bits / 8)) hpos
    rw [hchunk] at h
    exact h.symm
  unfold NV.Async.Wgmma.Desc.addrOf
  simp only [NV.Async.Swizzle.span, NV.Async.Swizzle.apply, Bool.false_eq_true, beq_self_eq_true, ↓reduceIte,
    Nat.zero_mod, Nat.sub_zero, Nat.mod_self, Nat.mul_zero, Nat.add_zero, hmod, hdiv]
  omega

/-- `swizzle_lbo_sbo` gives a swizzled matrix by rows of K a stride offset of 8 rows of its swizzle's span. -/
theorem swizzle_lbo_sbo_spec (swz : _root_.rime_cute.swizzle.SwizzleMode) (h : swz ≠ .None) :
    _root_.rime_cute.swizzle.swizzle_lbo_sbo swz ⦃ p => p.1.val = 16 ∧ p.2.val = 8 * (nvSwizzle swz).span ⦄ := by
  cases swz with
  | None => exact absurd rfl h
  | B32 => simp only [_root_.rime_cute.swizzle.swizzle_lbo_sbo, WP.spec_ok]; decide
  | B64 => simp only [_root_.rime_cute.swizzle.swizzle_lbo_sbo, WP.spec_ok]; decide
  | B128 => simp only [_root_.rime_cute.swizzle.swizzle_lbo_sbo, WP.spec_ok]; decide

/-- `core_matrix_lbo_sbo` steps 128 bytes from a core matrix to the next along a row, and `8 * row_bytes` to the next 8
rows: the leading offset is the step along K, so a matrix by rows of MN takes them the other way round. -/
theorem core_matrix_lbo_sbo_spec (rb : Std.U32) (mn_major : Bool) (h : 8 * rb.val ≤ U32.max) :
    codegen.ir.core_matrix_lbo_sbo rb mn_major ⦃ p =>
      if mn_major then p.1.val = 8 * rb.val ∧ p.2.val = 128 else p.1.val = 128 ∧ p.2.val = 8 * rb.val ⦄ := by
  unfold codegen.ir.core_matrix_lbo_sbo
  step as ⟨along, halong⟩
  step as ⟨down, hdown⟩
  cases mn_major
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact ⟨by omega, hdown⟩
  · simp only [↓reduceIte, WP.spec_ok]; exact ⟨hdown, by omega⟩

/-- An unswizzled matrix by rows of MN laid out as the core-matrix stagers lay out rows of `rb` bytes, row `k` holding
the bytes of MN: with a leading offset of `8 * rb` along K and a stride offset of 128 along MN, nvgpu-lean reads its
element `(mn, k)` at byte `mn * bytes` of row `k` (`coreMatrixOffset`). -/
theorem mn_major_core_matrix_rows (start rb : Nat) (t : NV.Async.Wgmma.InType) (mn k : Nat) :
    NV.Async.Wgmma.Desc.addrOf { start, lbo := 8 * rb, sbo := 128, baseOffset := 0, swizzle := .none } t false mn k =
      start + coreMatrixOffset rb k (mn * (t.bits / 8)) := by
  obtain ⟨hpos, hfill⟩ := bytes_fill_a_chunk t
  have hchunk : 16 / (t.bits / 8) * (t.bits / 8) = 16 := by rw [Nat.mul_comm]; exact hfill
  have hmod : mn % (16 / (t.bits / 8)) * (t.bits / 8) = mn * (t.bits / 8) % 16 := by
    have h := Nat.mul_mod_mul_right (t.bits / 8) mn (16 / (t.bits / 8))
    rw [hchunk] at h
    exact h.symm
  have hdiv : mn / (16 / (t.bits / 8)) = mn * (t.bits / 8) / 16 := by
    have h := Nat.mul_div_mul_right mn (16 / (t.bits / 8)) hpos
    rw [hchunk] at h
    exact h.symm
  unfold NV.Async.Wgmma.Desc.addrOf coreMatrixOffset
  simp only [NV.Async.Swizzle.span, NV.Async.Swizzle.apply, Bool.false_eq_true, beq_self_eq_true, ↓reduceIte,
    Nat.zero_mod, Nat.sub_zero, Nat.mod_self, Nat.mul_zero, Nat.add_zero, hmod, hdiv]
  omega

/-- An unswizzled matrix of rows of `rb` bytes, described by `core_matrix_lbo_sbo` and encoded for `tcgen05.mma`:
nvgpu-lean reads its element `(mn, k)` where the core-matrix stagers put it, byte `k * bytes` of row `mn` of a matrix by
rows of K and byte `mn * bytes` of row `k` of one by rows of MN (`mn_major`). -/
theorem core_matrix_descriptor_reads_core_matrices (start rb : Std.U32) (mn_major : Bool) (t : NV.Async.Wgmma.InType)
    (mn k : Nat) (hstart : start.val % 16 = 0 ∧ start.val < 2 ^ 18) (hrb : rb.val % 2 = 0 ∧ 8 * rb.val < 2 ^ 18) :
    (do
      let offsets ← codegen.ir.core_matrix_lbo_sbo rb mn_major
      _root_.rime_cute.swizzle.encode_tcgen05_smem_desc start offsets.1 offsets.2 0#u8 .None) ⦃ d =>
      ∃ desc, NV.Async.Tcgen05.sdesc (UInt64.ofNat d.val) = .ok desc ∧
        desc.addrOf t (!mn_major) mn k =
          start.val + (if mn_major then coreMatrixOffset rb.val k (mn * (t.bits / 8))
            else coreMatrixOffset rb.val mn (k * (t.bits / 8))) ⦄ := by
  have hmax : 8 * rb.val ≤ U32.max := by rw [U32.max_eq]; omega
  apply WP.spec_bind (core_matrix_lbo_sbo_spec rb mn_major hmax)
  intro offsets hp
  apply WP.spec_mono (encode_tcgen05_smem_desc_spec start offsets.1 offsets.2 0#u8 .None)
  intro d hd
  refine ⟨_, hd, ?_⟩
  have h0 : (0#u8 : Std.U8).val = 0 := by decide
  cases mn_major
  · simp only [Bool.false_eq_true, ↓reduceIte] at hp ⊢
    obtain ⟨hlbo, hsbo⟩ := hp
    have hdesc : descOf start offsets.1 offsets.2 0#u8 .None =
        { start := start.val, lbo := 128, sbo := 8 * rb.val, baseOffset := 0, swizzle := .none } := by
      unfold descOf
      rw [hlbo, hsbo, h0]
      congr 1 <;> omega
    rw [hdesc]
    exact k_major_core_matrices start.val rb.val t mn k
  · simp only [↓reduceIte] at hp ⊢
    obtain ⟨hlbo, hsbo⟩ := hp
    have hdesc : descOf start offsets.1 offsets.2 0#u8 .None =
        { start := start.val, lbo := 8 * rb.val, sbo := 128, baseOffset := 0, swizzle := .none } := by
      unfold descOf
      rw [hlbo, hsbo, h0]
      congr 1 <;> omega
    rw [hdesc]
    exact mn_major_core_matrix_rows start.val rb.val t mn k

/-- A swizzled matrix by rows of K, described by `swizzle_lbo_sbo` and encoded for `tcgen05.mma` from a start that keeps
16-byte units: nvgpu-lean reads its element `(mn, k)` where a TMA copy of rows one span wide stored it. -/
theorem k_major_swizzled_descriptor_reads_tma_rows (start : Std.U32) (swz : _root_.rime_cute.swizzle.SwizzleMode) (h : swz ≠ .None)
    (t : NV.Async.Wgmma.InType) (mn k : Nat) (hstart : start.val % 16 = 0 ∧ start.val < 2 ^ 18) :
    (do
      let offsets ← _root_.rime_cute.swizzle.swizzle_lbo_sbo swz
      _root_.rime_cute.swizzle.encode_tcgen05_smem_desc start offsets.1 offsets.2 0#u8 swz) ⦃ d =>
      ∃ desc, NV.Async.Tcgen05.sdesc (UInt64.ofNat d.val) = .ok desc ∧
        desc.addrOf t true mn k =
          (nvSwizzle swz).apply (start.val + mn * (nvSwizzle swz).span + k * (t.bits / 8)) ⦄ := by
  have hspan : (nvSwizzle swz).span ≠ 0 := by cases swz <;> simp_all [nvSwizzle, NV.Async.Swizzle.span]
  have hsmall : (nvSwizzle swz).span ≤ 128 ∧ (nvSwizzle swz).span % 2 = 0 := by
    cases swz <;> simp [nvSwizzle, NV.Async.Swizzle.span]
  apply WP.spec_bind (swizzle_lbo_sbo_spec swz h)
  intro offsets hp
  obtain ⟨hlbo, hsbo⟩ := hp
  apply WP.spec_mono (encode_tcgen05_smem_desc_spec start offsets.1 offsets.2 0#u8 swz)
  intro d hd
  refine ⟨_, hd, ?_⟩
  have h0 : (0#u8 : Std.U8).val = 0 := by decide
  have hdesc : descOf start offsets.1 offsets.2 0#u8 swz =
      { start := start.val, lbo := 16, sbo := 8 * (nvSwizzle swz).span, baseOffset := 0,
        swizzle := nvSwizzle swz } := by
    unfold descOf
    rw [hlbo, hsbo, h0]
    congr 1 <;> omega
  rw [hdesc]
  exact k_major_swizzled_reads_rows_of_the_span start.val 16 (nvSwizzle swz) t mn k hspan

/-- A swizzled matrix by rows of MN, `rows` rows of K tall in atoms one span wide (`swizzle_mn_major_lbo_sbo`'s
offsets): nvgpu-lean reads its element `(mn, k)` where a TMA copy of those atoms stored byte `mn * bytes` of row `k`:
the atom of that byte, row `k` of it, and the byte within the span. -/
theorem mn_major_swizzled_reads_atoms_of_rows (start rows : Nat) (s : NV.Async.Swizzle) (t : NV.Async.Wgmma.InType)
    (mn k : Nat) (hs : s = .b32 ∨ s = .b64 ∨ s = .b128) :
    NV.Async.Wgmma.Desc.addrOf { start, lbo := rows * s.span, sbo := 8 * s.span, baseOffset := 0, swizzle := s } t
        false mn k =
      s.apply (start + mn * (t.bits / 8) / s.span * (rows * s.span) + k * s.span + mn * (t.bits / 8) % s.span) := by
  obtain ⟨hpos, hfill⟩ := bytes_fill_a_chunk t
  have hchunk : 16 / (t.bits / 8) * (t.bits / 8) = 16 := by rw [Nat.mul_comm]; exact hfill
  have hmod : mn % (16 / (t.bits / 8)) * (t.bits / 8) = mn * (t.bits / 8) % 16 := by
    have h := Nat.mul_mod_mul_right (t.bits / 8) mn (16 / (t.bits / 8))
    rw [hchunk] at h
    exact h.symm
  have hdiv : mn / (16 / (t.bits / 8)) = mn * (t.bits / 8) / 16 := by
    have h := Nat.mul_div_mul_right mn (16 / (t.bits / 8)) hpos
    rw [hchunk] at h
    exact h.symm
  rcases hs with rfl | rfl | rfl <;>
  · unfold NV.Async.Wgmma.Desc.addrOf
    simp only [NV.Async.Swizzle.span, beq_iff_eq, reduceCtorEq, Bool.false_eq_true, ↓reduceIte, Nat.zero_mod,
      Nat.sub_zero, Nat.mod_self, Nat.mul_zero, Nat.add_zero, ← Nat.div_div_eq_div_mul, hmod, hdiv]
    simp only [Nat.div_div_eq_div_mul, Nat.reduceMul, Nat.reduceDiv]
    congr 1
    omega

/-- `u32::saturating_mul`: the product, or `u32::MAX` where it does not fit. -/
private theorem u32_saturating_mul (x y : Std.U32) :
    core.num.U32.saturating_mul x y ⦃ r => r.val = min U32.max (x.val * y.val) ⦄ := by
  have h : U32.max < 2 ^ 32 := by simp [U32.max_eq]
  simp only [core.num.U32.saturating_mul, WP.spec_ok, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U32_eq, UScalarTy.U32_numBits_eq]
  exact Nat.mod_eq_of_lt (lt_of_le_of_lt (min_le_left _ _) h)

/-- The leading and stride offsets of a matrix by rows of MN, `rows` rows of K tall: unswizzled, 128 bytes along K and
`rows` rows of 16 bytes along MN; swizzled, `rows` rows of the span to the next atom along MN and 8 rows of it down K. -/
def mnMajorOffsets : _root_.rime_cute.swizzle.SwizzleMode → Nat → Nat × Nat
  | .None, rows => (128, rows * 16)
  | .B32, rows => (rows * 32, 256)
  | .B64, rows => (rows * 64, 512)
  | .B128, rows => (rows * 128, 1024)

/-- `swizzle_mn_major_lbo_sbo` gives a matrix by rows of MN the offsets `mnMajorOffsets` says, where they fit in the
256 KiB its descriptors reach. -/
theorem swizzle_mn_major_lbo_sbo_spec (swz : _root_.rime_cute.swizzle.SwizzleMode) (rows : Std.U32) (h : rows.val * 128 < 2 ^ 18) :
    _root_.rime_cute.swizzle.swizzle_mn_major_lbo_sbo swz rows ⦃ p => (p.1.val, p.2.val) = mnMajorOffsets swz rows.val ⦄ := by
  have sat : ∀ c : Std.U32, c.val ≤ 128 → core.num.U32.saturating_mul rows c ⦃ r => r.val = rows.val * c.val ⦄ := by
    intro c hc
    apply WP.spec_mono (u32_saturating_mul rows c)
    intro r hr
    have hle : rows.val * c.val ≤ rows.val * 128 := Nat.mul_le_mul_left _ hc
    rw [hr, U32.max_eq]
    omega
  cases swz with
  | None =>
    simp only [_root_.rime_cute.swizzle.swizzle_mn_major_lbo_sbo]
    step as ⟨i, hi⟩
    apply WP.spec_bind (sat 16#u32 (by decide))
    intro i1 hi1
    have h16 : (16#u32 : Std.U32).val = 16 := by decide
    simp only [WP.spec_ok, mnMajorOffsets, Prod.mk.injEq]
    exact ⟨by omega, by rw [hi1, h16]⟩
  | B32 =>
    simp only [_root_.rime_cute.swizzle.swizzle_mn_major_lbo_sbo]
    apply WP.spec_bind (sat 32#u32 (by decide))
    intro i hi
    step as ⟨i1, hi1⟩
    have hw : (32#u32 : Std.U32).val = 32 := by decide
    simp only [mnMajorOffsets, Prod.mk.injEq]
    exact ⟨by rw [hi, hw], by omega⟩
  | B64 =>
    simp only [_root_.rime_cute.swizzle.swizzle_mn_major_lbo_sbo]
    apply WP.spec_bind (sat 64#u32 (by decide))
    intro i hi
    step as ⟨i1, hi1⟩
    have hw : (64#u32 : Std.U32).val = 64 := by decide
    simp only [mnMajorOffsets, Prod.mk.injEq]
    exact ⟨by rw [hi, hw], by omega⟩
  | B128 =>
    simp only [_root_.rime_cute.swizzle.swizzle_mn_major_lbo_sbo]
    apply WP.spec_bind (sat 128#u32 (by decide))
    intro i hi
    step as ⟨i1, hi1⟩
    have hw : (128#u32 : Std.U32).val = 128 := by decide
    simp only [mnMajorOffsets, Prod.mk.injEq]
    exact ⟨by rw [hi, hw], by omega⟩

/-- Where a TMA copy of atoms one span `s` wide and `rows` rows tall stores byte `mn * bytes` of row `k` of a matrix
by rows of MN: the atom of that byte, row `k` of it, the byte within the span, swizzled. -/
def swizzledAtomAddr (s : NV.Async.Swizzle) (start rows bytes mn k : Nat) : Nat :=
  s.apply (start + mn * bytes / s.span * (rows * s.span) + k * s.span + mn * bytes % s.span)

/-- Where Rime's stagers and TMA copies put element `(mn, k)`, `bytes` bytes wide, of a matrix by rows of MN, `rows` rows
of K tall, under `swizzle_mn_major_lbo_sbo`'s offsets: unswizzled, each 16 bytes of MN `rows` rows of 16 bytes tall in
core matrices of 8 rows; swizzled, in atoms of the swizzle's span (`swizzledAtomAddr`). -/
def mnMajorAtomAddr (swz : _root_.rime_cute.swizzle.SwizzleMode) (start rows bytes mn k : Nat) : Nat :=
  match swz with
  | .None => start + mn * bytes / 16 * (rows * 16) + k / 8 * 128 + k % 8 * 16 + mn * bytes % 16
  | .B32 | .B64 | .B128 => swizzledAtomAddr (nvSwizzle swz) start rows bytes mn k

/-- A swizzled matrix by rows of MN under offsets of `rows` rows of the span along MN and 8 rows of it down K, encoded
from a start that keeps 16-byte units: nvgpu-lean reads its element `(mn, k)` where a TMA copy of atoms stored it. -/
private theorem mn_major_swizzled_descriptor (start rows : Std.U32) (swz : _root_.rime_cute.swizzle.SwizzleMode) (h : swz ≠ .None)
    (offsets : Std.U32 × Std.U32) (hlbo : offsets.1.val = rows.val * (nvSwizzle swz).span)
    (hsbo : offsets.2.val = 8 * (nvSwizzle swz).span) (t : NV.Async.Wgmma.InType) (mn k : Nat)
    (hstart : start.val % 16 = 0 ∧ start.val < 2 ^ 18) (hrows : rows.val * 128 < 2 ^ 18) :
    (descOf start offsets.1 offsets.2 0#u8 swz).addrOf t false mn k =
      swizzledAtomAddr (nvSwizzle swz) start.val rows.val (t.bits / 8) mn k := by
  have hs : nvSwizzle swz = .b32 ∨ nvSwizzle swz = .b64 ∨ nvSwizzle swz = .b128 := by
    cases swz with
    | None => exact absurd rfl h
    | B32 => exact Or.inl rfl
    | B64 => exact Or.inr (Or.inl rfl)
    | B128 => exact Or.inr (Or.inr rfl)
  have hsmall : (nvSwizzle swz).span ≤ 128 ∧ (nvSwizzle swz).span % 16 = 0 := by
    cases swz <;> simp [nvSwizzle, NV.Async.Swizzle.span]
  have hle : rows.val * (nvSwizzle swz).span ≤ rows.val * 128 := Nat.mul_le_mul_left _ hsmall.1
  have hx : rows.val * (nvSwizzle swz).span % 16 = 0 := by
    rw [Nat.mul_mod, hsmall.2, Nat.mul_zero, Nat.zero_mod]
  have h0 : (0#u8 : Std.U8).val = 0 := by decide
  have hdesc : descOf start offsets.1 offsets.2 0#u8 swz =
      { start := start.val, lbo := rows.val * (nvSwizzle swz).span, sbo := 8 * (nvSwizzle swz).span, baseOffset := 0,
        swizzle := nvSwizzle swz } := by
    unfold descOf
    rw [hlbo, hsbo, h0]
    congr 1 <;> omega
  rw [hdesc]
  exact mn_major_swizzled_reads_atoms_of_rows start.val rows.val (nvSwizzle swz) t mn k hs

/-- A matrix by rows of MN, `rows` rows of K tall, described by `swizzle_mn_major_lbo_sbo` and encoded for
`tcgen05.mma` from a start that keeps 16-byte units: nvgpu-lean reads its element `(mn, k)` where Rime's stagers and TMA
copies put it (`mnMajorAtomAddr`). -/
theorem mn_major_descriptor_reads_tma_atoms (start rows : Std.U32) (swz : _root_.rime_cute.swizzle.SwizzleMode)
    (t : NV.Async.Wgmma.InType) (mn k : Nat) (hstart : start.val % 16 = 0 ∧ start.val < 2 ^ 18)
    (hrows : rows.val * 128 < 2 ^ 18) :
    (do
      let offsets ← _root_.rime_cute.swizzle.swizzle_mn_major_lbo_sbo swz rows
      _root_.rime_cute.swizzle.encode_tcgen05_smem_desc start offsets.1 offsets.2 0#u8 swz) ⦃ d =>
      ∃ desc, NV.Async.Tcgen05.sdesc (UInt64.ofNat d.val) = .ok desc ∧
        desc.addrOf t false mn k = mnMajorAtomAddr swz start.val rows.val (t.bits / 8) mn k ⦄ := by
  apply WP.spec_bind (swizzle_mn_major_lbo_sbo_spec swz rows hrows)
  intro offsets hp
  apply WP.spec_mono (encode_tcgen05_smem_desc_spec start offsets.1 offsets.2 0#u8 swz)
  intro d hd
  refine ⟨_, hd, ?_⟩
  cases swz with
  | None =>
    simp only [mnMajorOffsets, Prod.mk.injEq] at hp
    obtain ⟨hlbo, hsbo⟩ := hp
    have h0 : (0#u8 : Std.U8).val = 0 := by decide
    have hdesc : descOf start offsets.1 offsets.2 0#u8 .None =
        { start := start.val, lbo := 128, sbo := rows.val * 16, baseOffset := 0, swizzle := .none } := by
      unfold descOf
      rw [hlbo, hsbo, h0]
      congr 1 <;> omega
    rw [hdesc]
    exact mn_major_core_matrices start.val rows.val t mn k
  | B32 =>
    simp only [mnMajorOffsets, Prod.mk.injEq] at hp
    exact mn_major_swizzled_descriptor start rows .B32 (fun h => nomatch h) offsets hp.1 hp.2 t mn k hstart hrows
  | B64 =>
    simp only [mnMajorOffsets, Prod.mk.injEq] at hp
    exact mn_major_swizzled_descriptor start rows .B64 (fun h => nomatch h) offsets hp.1 hp.2 t mn k hstart hrows
  | B128 =>
    simp only [mnMajorOffsets, Prod.mk.injEq] at hp
    exact mn_major_swizzled_descriptor start rows .B128 (fun h => nomatch h) offsets hp.1 hp.2 t mn k hstart hrows

private theorem u32size' : U32.size = 2 ^ 32 := by
  rw [U32.size_def, U32.numBits_def, UScalarTy.U32_numBits_eq]

private theorem u64size' : U64.size = 2 ^ 64 := by
  rw [U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]

/-- The audit reads M, N and the majors of a `tcgen05.mma` instruction descriptor as nvgpu-lean's decoders do (the
scaled kinds keep M in 128-row units at bits 27 and 28). -/
theorem decode_tcgen05_idesc_spec (d : Std.U32) (scaled : Bool) :
    codegen.ir.decode_tcgen05_idesc d scaled ⦃ r =>
      r.m.val = (if scaled then d.val / 2 ^ 27 % 4 * 128 else (NV.Async.Tcgen05.IDesc.decode d.val).m) ∧
      r.n.val = (NV.Async.Tcgen05.IDesc.decode d.val).n ∧
      r.a_mn_major = (NV.Async.Tcgen05.IDesc.decode d.val).transA ∧
      r.b_mn_major = (NV.Async.Tcgen05.IDesc.decode d.val).transB ⦄ := by
  unfold codegen.ir.decode_tcgen05_idesc
  have hm : (if scaled = true then
        (do let i ← 1#u32 <<< 27#i32; let i1 ← d / i; let i2 ← i1 % 4#u32; i2 * 128#u32)
      else (do let i ← 1#u32 <<< 24#i32; let i1 ← d / i; let i2 ← i1 % 32#u32; i2 * 16#u32)) ⦃ m =>
      m.val = if scaled then d.val / 2 ^ 27 % 4 * 128 else d.val / 2 ^ 24 % 32 * 16 ⦄ := by
    cases scaled
    · simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨i, hi⟩
      have hi' : i.val = 2 ^ 24 := by rw [hi, u32size', Nat.shiftLeft_eq]; decide
      step as ⟨i1, hi1⟩
      step as ⟨i2, hi2⟩
      have hlt : i2.val < 32 := by rw [hi2]; exact Nat.mod_lt _ (by decide)
      step as ⟨m, hmv⟩
      rw [hmv, hi2, hi1, hi']
    · simp only [↓reduceIte]
      step as ⟨i, hi⟩
      have hi' : i.val = 2 ^ 27 := by rw [hi, u32size', Nat.shiftLeft_eq]; decide
      step as ⟨i1, hi1⟩
      step as ⟨i2, hi2⟩
      have hlt : i2.val < 4 := by rw [hi2]; exact Nat.mod_lt _ (by decide)
      step as ⟨m, hmv⟩
      rw [hmv, hi2, hi1, hi']
  apply WP.spec_bind hm
  intro m hmv
  step as ⟨i, hi⟩
  have hi' : i.val = 2 ^ 17 := by rw [hi, u32size', Nat.shiftLeft_eq]; decide
  step as ⟨i1, hi1⟩
  step as ⟨i2, hi2⟩
  have hlt : i2.val < 64 := by rw [hi2]; exact Nat.mod_lt _ (by decide)
  step as ⟨n, hn⟩
  step as ⟨i4, hi4⟩
  have hi4' : i4.val = 2 ^ 15 := by rw [hi4, u32size', Nat.shiftLeft_eq]; decide
  step as ⟨i5, hi5⟩
  step as ⟨a, ha⟩
  step as ⟨i7, hi7⟩
  have hi7' : i7.val = 2 ^ 16 := by rw [hi7, u32size', Nat.shiftLeft_eq]; decide
  step as ⟨i8, hi8⟩
  step as ⟨b, hb⟩
  have hone : ∀ x : Std.U32, (x = 1#u32) ↔ x.val = 1 := fun x => by
    constructor
    · intro h; rw [h]; decide
    · intro h; scalar_tac
  simp only [NV.Async.Tcgen05.IDesc.decode, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hmv]
  · rw [hn, hi2, hi1, hi']
  · simp [hone, ha, hi5, hi4']
    rcases Nat.mod_two_eq_zero_or_one (d.val / 32768) with h | h <;> simp [h]
  · simp [hone, hb, hi8, hi7']
    rcases Nat.mod_two_eq_zero_or_one (d.val / 65536) with h | h <;> simp [h]

/-- Every result `x` succeeds with satisfies `p`. Irreducible, so that `intro` takes apart only the binds' continuations
of a do block, not this. -/
@[irreducible] private def OkThen {ε α : Type} (p : α → Prop) (x : Except ε α) : Prop := ∀ a, x = .ok a → p a

private theorem okThen_pure {ε α : Type} {p : α → Prop} {a : α} (h : p a) : OkThen p (pure a : Except ε α) := by
  unfold OkThen
  intro b hb
  cases Except.ok.inj hb
  exact h

private theorem okThen_throw {ε α : Type} {p : α → Prop} {e : ε} : OkThen p (throw e : Except ε α) := by
  unfold OkThen
  intro b hb
  cases hb

private theorem okThen_throw_bind {ε α β : Type} {p : β → Prop} {e : ε} {f : α → Except ε β} :
    OkThen p (throw e >>= f) := by
  unfold OkThen
  intro b hb
  cases hb

private theorem okThen_bind {ε α β : Type} {p : β → Prop} {x : Except ε α} {f : α → Except ε β}
    (h : ∀ a, OkThen p (f a)) : OkThen p (x >>= f) := by
  unfold OkThen at h ⊢
  intro b hb
  cases x with
  | error e => cases hb
  | ok a => exact h a b hb

private theorem okThen_ite {ε α : Type} {p : α → Prop} {c : Prop} [Decidable c] {x y : Except ε α}
    (hx : OkThen p x) (hy : OkThen p y) : OkThen p (if c then x else y) := by
  by_cases hc : c
  · rw [ite_eq_left hc]
    exact hx
  · rw [ite_eq_right hc]
    exact hy

/-- What nvgpu-lean's `IDesc.decodeScaled` makes of a block-scaled kind's instruction descriptor it accepts: M from bits
27 and 28 in 128-row units, and N and the majors where `IDesc.decode` reads them. -/
private theorem decodeScaled_shape {kind : NV.Async.Tcgen05.Kind} {vec d : Nat} {idesc : NV.Async.Tcgen05.IDesc}
    {form : NV.Async.Tcgen05.ScaleForm} (h : NV.Async.Tcgen05.IDesc.decodeScaled kind vec d = .ok (idesc, form)) :
    idesc.m = d / 2 ^ 27 % 4 * 128 ∧ idesc.n = (NV.Async.Tcgen05.IDesc.decode d).n ∧
      idesc.transA = (NV.Async.Tcgen05.IDesc.decode d).transA ∧
      idesc.transB = (NV.Async.Tcgen05.IDesc.decode d).transB := by
  have hm : ((d >>> 27) % 2 ^ 2) <<< 7 = d / 2 ^ 27 % 4 * 128 := by
    rw [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
    omega
  -- Every path through the do block either throws or returns the descriptor its fields build, whatever the
  -- conditions, the scale-factor type and the K-of-96 count (`k96`) it takes on the way: peel it bind by bind.
  have hok : OkThen (fun r : NV.Async.Tcgen05.IDesc × NV.Async.Tcgen05.ScaleForm =>
      r.1.m = d / 2 ^ 27 % 4 * 128 ∧ r.1.n = (NV.Async.Tcgen05.IDesc.decode d).n ∧
        r.1.transA = (NV.Async.Tcgen05.IDesc.decode d).transA ∧
        r.1.transB = (NV.Async.Tcgen05.IDesc.decode d).transB)
      (NV.Async.Tcgen05.IDesc.decodeScaled kind vec d) := by
    unfold NV.Async.Tcgen05.IDesc.decodeScaled
    dsimp only
    repeat' (first
      | exact ⟨hm, rfl, rfl, rfl⟩
      | apply okThen_ite
      | apply okThen_throw_bind
      | apply okThen_bind
      | apply okThen_throw
      | apply okThen_pure
      | intro
      | split)
  unfold OkThen at hok
  exact hok _ h

/-- The audit reads M, N and the majors of a `tcgen05.mma` instruction descriptor as nvgpu-lean does: as
`IDesc.decode` reads them, and for the block-scaled kinds as every descriptor `IDesc.decodeScaled` accepts gives them. -/
theorem decode_tcgen05_idesc_reads_as_nv (d : Std.U32) (scaled : Bool) :
    codegen.ir.decode_tcgen05_idesc d scaled ⦃ r =>
      (scaled = false →
        r.m.val = (NV.Async.Tcgen05.IDesc.decode d.val).m ∧ r.n.val = (NV.Async.Tcgen05.IDesc.decode d.val).n ∧
        r.a_mn_major = (NV.Async.Tcgen05.IDesc.decode d.val).transA ∧
        r.b_mn_major = (NV.Async.Tcgen05.IDesc.decode d.val).transB) ∧
      (∀ kind vec idesc form, scaled = true →
        NV.Async.Tcgen05.IDesc.decodeScaled kind vec d.val = .ok (idesc, form) →
        r.m.val = idesc.m ∧ r.n.val = idesc.n ∧ r.a_mn_major = idesc.transA ∧ r.b_mn_major = idesc.transB) ⦄ := by
  apply WP.spec_mono (decode_tcgen05_idesc_spec d scaled)
  intro r hr
  obtain ⟨hm, hn, ha, hb⟩ := hr
  refine ⟨fun hs => ?_, fun kind vec idesc form hs h => ?_⟩
  · subst hs
    simp only [Bool.false_eq_true, ↓reduceIte] at hm
    exact ⟨hm, hn, ha, hb⟩
  · subst hs
    simp only [↓reduceIte] at hm
    obtain ⟨hm', hn', ha', hb'⟩ := decodeScaled_shape h
    exact ⟨hm.trans hm'.symm, hn.trans hn'.symm, ha.trans ha'.symm, hb.trans hb'.symm⟩

/-- The swizzle nvgpu-lean's `wgmma` decoder names for each value of bits 62 and 63. -/
def nvOfCode : Nat → NV.Async.Swizzle
  | 0 => .none
  | 1 => .b128
  | 2 => .b64
  | _ => .b32

/-- The audit reads a descriptor's fields as nvgpu-lean's `wgmma` decoder does. -/
theorem decode_smem_matrix_desc_spec (d : Std.U64) :
    _root_.rime_cute.swizzle.decode_smem_matrix_desc d ⦃ r =>
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).start = r.start.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).lbo = r.lbo.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).sbo = r.sbo.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).baseOffset = r.base_offset.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).swizzle = nvSwizzle r.swizzle ⦄ := by
  have hlt : d.val < 2 ^ 64 := by scalar_tac
  have f := fun lo w (h : lo < 64) => field_ofNat d.val lo w hlt h
  unfold _root_.rime_cute.swizzle.decode_smem_matrix_desc
  step as ⟨i, hi⟩
  have hi' : i.val = 2 ^ 62 := by rw [hi, u64size', Nat.shiftLeft_eq]; decide
  step as ⟨code, hcode⟩
  have hc : code.val = d.val / 2 ^ 62 := by rw [hcode, hi']
  have hc4 : code.val < 4 := by rw [hc]; omega
  have hsw : _root_.rime_cute.swizzle.SwizzleMode.from_desc_code code ⦃ sw =>
      nvSwizzle sw = nvOfCode code.val ⦄ := by
    have codes : code = 0#u64 ∨ code = 1#u64 ∨ code = 2#u64 ∨ code = 3#u64 := by
      scalar_tac
    have mask : code &&& 3#u64 = code := by
      apply UScalar.eq_of_val_eq
      rw [UScalar.val_and]
      exact (Nat.and_two_pow_sub_one_eq_mod code.val 2).trans (Nat.mod_eq_of_lt hc4)
    simp only [_root_.rime_cute.swizzle.SwizzleMode.from_desc_code, lift, bind_ok, mask]
    rcases codes with rfl | rfl | rfl | rfl
    · change (ok _root_.rime_cute.swizzle.SwizzleMode.None) ⦃ sw => nvSwizzle sw = nvOfCode 0 ⦄
      rw [WP.spec_ok]
      rfl
    · change (ok _root_.rime_cute.swizzle.SwizzleMode.B128) ⦃ sw => nvSwizzle sw = nvOfCode 1 ⦄
      rw [WP.spec_ok]
      rfl
    · change (ok _root_.rime_cute.swizzle.SwizzleMode.B64) ⦃ sw => nvSwizzle sw = nvOfCode 2 ⦄
      rw [WP.spec_ok]
      rfl
    · change (ok _root_.rime_cute.swizzle.SwizzleMode.B32) ⦃ sw => nvSwizzle sw = nvOfCode 3 ⦄
      rw [WP.spec_ok]
      rfl
  apply WP.spec_bind hsw
  intro sw hswv
  step as ⟨i1, hi1⟩
  have hi1' : i1.val = 2 ^ 14 := by rw [hi1, u64size', Nat.shiftLeft_eq]; decide
  step as ⟨i2, hi2⟩
  have hi2lt : i2.val < 2 ^ 14 := by rw [hi2, hi1']; exact Nat.mod_lt _ (by decide)
  step as ⟨i3, hi3⟩
  step as ⟨i4, hi4⟩
  have hi4v : i4.val = i3.val := by scalar_tac
  step as ⟨i5, hi5⟩
  have hi5' : i5.val = 2 ^ 16 := by rw [hi5, u64size', Nat.shiftLeft_eq]; decide
  step as ⟨i6, hi6⟩
  step as ⟨i7, hi7⟩
  have hi7lt : i7.val < 2 ^ 14 := by rw [hi7, hi1']; exact Nat.mod_lt _ (by decide)
  step as ⟨i8, hi8⟩
  step as ⟨i9, hi9⟩
  have hi9v : i9.val = i8.val := by scalar_tac
  step as ⟨i10, hi10⟩
  have hi10' : i10.val = 2 ^ 32 := by rw [hi10, u64size', Nat.shiftLeft_eq]; decide
  step as ⟨i11, hi11⟩
  step as ⟨i12, hi12⟩
  have hi12lt : i12.val < 2 ^ 14 := by rw [hi12, hi1']; exact Nat.mod_lt _ (by decide)
  step as ⟨i13, hi13⟩
  step as ⟨i14, hi14⟩
  have hi14v : i14.val = i13.val := by scalar_tac
  step as ⟨i15, hi15⟩
  have hi15' : i15.val = 2 ^ 49 := by rw [hi15, u64size', Nat.shiftLeft_eq]; decide
  step as ⟨i16, hi16⟩
  step as ⟨i17, hi17⟩
  have hi17lt : i17.val < 8 := by rw [hi17]; exact Nat.mod_lt _ (by decide)
  step as ⟨i18, hi18⟩
  have hi18v : i18.val = i17.val := by scalar_tac
  unfold NV.Async.Wgmma.Desc.decode
  rw [f 0 14 (by decide), f 16 14 (by decide), f 32 14 (by decide), f 49 3 (by decide), f 62 2 (by decide)]
  have hcode : d.val / 2 ^ 62 % 2 ^ 2 = code.val := by rw [hc]; omega
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [Nat.shiftLeft_eq]; rw [hi4v, hi3, hi2, hi1']; omega
  · simp only [Nat.shiftLeft_eq]; rw [hi9v, hi8, hi7, hi6, hi5', hi1']
  · simp only [Nat.shiftLeft_eq]; rw [hi14v, hi13, hi12, hi11, hi10', hi1']
  · show d.val / 2 ^ 49 % 2 ^ 3 = i18.val
    rw [hi15'] at hi16; omega
  · rw [hcode, hswv]
    rcases (show code.val = 0 ∨ code.val = 1 ∨ code.val = 2 ∨ code.val = 3 by omega) with h | h | h | h <;>
      rw [h] <;> rfl

end Rime.Ptx
