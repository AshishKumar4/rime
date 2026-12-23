import Rime.Ptx.Ir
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
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

/-- The swizzle nvgpu-lean names for each of Rime's. -/
def nvSwizzle : codegen.ir.SwizzleMode → NV.Async.Swizzle
  | .None => .none
  | .B32 => .b32
  | .B64 => .b64
  | .B128 => .b128

/-- The fields a descriptor of these arguments holds: each offset in the 16-byte units it keeps, 14 bits of them. -/
def descOf (start lbo sbo : Std.U32) (base : Std.U8) (swz : codegen.ir.SwizzleMode) : NV.Async.Wgmma.Desc :=
  { start := start.val / 16 % 2 ^ 14 * 16, lbo := lbo.val / 16 % 2 ^ 14 * 16, sbo := sbo.val / 16 % 2 ^ 14 * 16,
    baseOffset := base.val % 8, swizzle := nvSwizzle swz }

private theorem field_ofNat (n lo w : Nat) (hn : n < 2 ^ 64) (hlo : lo < 64) :
    NV.Async.Wgmma.field (UInt64.ofNat n) lo w = n / 2 ^ lo % 2 ^ w := by
  unfold NV.Async.Wgmma.field
  rw [UInt64.toNat_shiftRight, Nat.toUInt64_eq, UInt64.toNat_ofNat', UInt64.toNat_ofNat', Nat.mod_eq_of_lt hn,
    Nat.mod_eq_of_lt (show lo < 2 ^ 64 by omega), Nat.mod_eq_of_lt hlo, Nat.shiftRight_eq_div_pow]

/-- How `wgmma` and `tcgen05.mma` read the fields of `d`, whose value is `F`. -/
private theorem decode_fields (d : Std.U64) (start_addr lbo sbo : Std.U32) (base_off : Std.U8)
    (swz : codegen.ir.SwizzleMode) (extra : Nat) (hextra : extra = 0 ∨ extra = 2 ^ 46)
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
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [hd]; omega
  · rw [hd]; omega
  · rw [hd]; omega
  · rw [hd]; omega
  · cases swz <;> rfl

/-- A Hopper `wgmma` reads every field of the descriptor `encode_smem_matrix_desc` packs as it was given. -/
theorem encode_smem_matrix_desc_spec
    (start_addr lbo sbo : Std.U32) (base_off : Std.U8) (swz : codegen.ir.SwizzleMode) :
    codegen.ir.encode_smem_matrix_desc start_addr lbo sbo base_off swz ⦃ d =>
      NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val) = descOf start_addr lbo sbo base_off swz ⦄ := by
  apply WP.spec_mono (encode_smem_matrix_desc_val start_addr lbo sbo base_off swz)
  intro d hd
  exact decode_fields d start_addr lbo sbo base_off swz 0 (Or.inl rfl) (by rw [Nat.add_zero]; exact hd)

/-- A Blackwell `tcgen05.mma` reads the descriptor `encode_tcgen05_smem_desc` packs as the same fields: its version
bits are `0b001`, its leading offset relative, and its swizzle one of the four Rime names. -/
theorem encode_tcgen05_smem_desc_spec
    (start_addr lbo sbo : Std.U32) (base_off : Std.U8) (swz : codegen.ir.SwizzleMode) :
    codegen.ir.encode_tcgen05_smem_desc start_addr lbo sbo base_off swz ⦃ d =>
      NV.Async.Tcgen05.sdesc (UInt64.ofNat d.val) = .ok (descOf start_addr lbo sbo base_off swz) ⦄ := by
  apply WP.spec_mono (encode_tcgen05_smem_desc_val start_addr lbo sbo base_off swz)
  intro d hd
  have hlt : d.val < 2 ^ 64 := by scalar_tac
  have hsw := swizzleCode_lt swz
  have f := fun lo w (h : lo < 64) => field_ofNat d.val lo w hlt h
  have hversion : d.val / 2 ^ 46 % 2 ^ 3 = 1 := by rw [hd]; omega
  have habsolute : d.val / 2 ^ 52 % 2 ^ 1 = 0 := by rw [hd]; omega
  have hmode : d.val / 2 ^ 61 % 2 ^ 3 = 2 * swizzleCode swz := by rw [hd]; omega
  have hdecode := decode_fields d start_addr lbo sbo base_off swz (2 ^ 46) (Or.inr rfl) hd
  unfold NV.Async.Tcgen05.sdesc
  rw [f 46 3 (by decide), f 52 1 (by decide), f 61 3 (by decide), hversion, habsolute, hmode]
  cases swz <;> simp [swizzleCode, hdecode] <;> rfl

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
theorem swizzle_lbo_sbo_spec (swz : codegen.ir.SwizzleMode) (h : swz ≠ .None) :
    codegen.ir.swizzle_lbo_sbo swz ⦃ p => p.1.val = 16 ∧ p.2.val = 8 * (nvSwizzle swz).span ⦄ := by
  cases swz with
  | None => exact absurd rfl h
  | B32 => simp only [codegen.ir.swizzle_lbo_sbo, WP.spec_ok]; decide
  | B64 => simp only [codegen.ir.swizzle_lbo_sbo, WP.spec_ok]; decide
  | B128 => simp only [codegen.ir.swizzle_lbo_sbo, WP.spec_ok]; decide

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

/-- An unswizzled matrix by rows of K, described by `core_matrix_lbo_sbo` and encoded for `tcgen05.mma`: nvgpu-lean
reads its element `(mn, k)` where the core-matrix stagers put byte `k * bytes` of row `mn`. -/
theorem k_major_core_matrix_descriptor_reads_core_matrices (start rb : Std.U32) (t : NV.Async.Wgmma.InType)
    (mn k : Nat) (hstart : start.val % 16 = 0 ∧ start.val < 2 ^ 18) (hrb : rb.val % 2 = 0 ∧ 8 * rb.val < 2 ^ 18) :
    (do
      let offsets ← codegen.ir.core_matrix_lbo_sbo rb false
      codegen.ir.encode_tcgen05_smem_desc start offsets.1 offsets.2 0#u8 .None) ⦃ d =>
      ∃ desc, NV.Async.Tcgen05.sdesc (UInt64.ofNat d.val) = .ok desc ∧
        desc.addrOf t true mn k = start.val + coreMatrixOffset rb.val mn (k * (t.bits / 8)) ⦄ := by
  have hmax : 8 * rb.val ≤ U32.max := by rw [U32.max_eq]; omega
  apply WP.spec_bind (core_matrix_lbo_sbo_spec rb false hmax)
  intro offsets hp
  simp only [Bool.false_eq_true, ↓reduceIte] at hp
  obtain ⟨hlbo, hsbo⟩ := hp
  apply WP.spec_mono (encode_tcgen05_smem_desc_spec start offsets.1 offsets.2 0#u8 .None)
  intro d hd
  refine ⟨_, hd, ?_⟩
  have h0 : (0#u8 : Std.U8).val = 0 := by decide
  have hdesc : descOf start offsets.1 offsets.2 0#u8 .None =
      { start := start.val, lbo := 128, sbo := 8 * rb.val, baseOffset := 0, swizzle := .none } := by
    unfold descOf
    rw [hlbo, hsbo, h0]
    congr 1 <;> omega
  rw [hdesc]
  exact k_major_core_matrices start.val rb.val t mn k

/-- A swizzled matrix by rows of K, described by `swizzle_lbo_sbo` and encoded for `tcgen05.mma` from a start that keeps
16-byte units: nvgpu-lean reads its element `(mn, k)` where a TMA copy of rows one span wide stored it. -/
theorem k_major_swizzled_descriptor_reads_tma_rows (start : Std.U32) (swz : codegen.ir.SwizzleMode) (h : swz ≠ .None)
    (t : NV.Async.Wgmma.InType) (mn k : Nat) (hstart : start.val % 16 = 0 ∧ start.val < 2 ^ 18) :
    (do
      let offsets ← codegen.ir.swizzle_lbo_sbo swz
      codegen.ir.encode_tcgen05_smem_desc start offsets.1 offsets.2 0#u8 swz) ⦃ d =>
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

/-- The audit reads a descriptor's fields as nvgpu-lean's `wgmma` decoder does. -/
theorem decode_smem_matrix_desc_spec (d : Std.U64) :
    codegen.ir.decode_smem_matrix_desc d ⦃ r =>
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).start = r.start.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).lbo = r.lbo.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).sbo = r.sbo.val ∧
      (NV.Async.Wgmma.Desc.decode (UInt64.ofNat d.val)).swizzle = nvSwizzle r.swizzle ⦄ := by
  unfold codegen.ir.decode_smem_matrix_desc
  step*

/-- The audit reads M, N and the majors of a `tcgen05.mma` instruction descriptor as nvgpu-lean's decoders do. -/
theorem decode_tcgen05_idesc_spec (d : Std.U32) (scaled : Bool) :
    codegen.ir.decode_tcgen05_idesc d scaled ⦃ r =>
      (if scaled then (d.val >>> 27 % 2 ^ 2) <<< 7 else (NV.Async.Tcgen05.IDesc.decode d.val).m) = r.m.val ∧
      (NV.Async.Tcgen05.IDesc.decode d.val).n = r.n.val ∧
      (NV.Async.Tcgen05.IDesc.decode d.val).transA = r.a_mn_major ∧
      (NV.Async.Tcgen05.IDesc.decode d.val).transB = r.b_mn_major ⦄ := by
  unfold codegen.ir.decode_tcgen05_idesc
  step*

end Rime.Ptx
