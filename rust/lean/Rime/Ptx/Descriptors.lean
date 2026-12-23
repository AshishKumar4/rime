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
  exact decode_fields d start_addr lbo sbo base_off swz 0 (Or.inl rfl) (by omega)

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
  cases swz <;> simp [swizzleCode, hdecode]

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
  simp only [hbeq, eq_self_iff_true, Bool.false_eq_true, ↓reduceIte, Nat.zero_mod, Nat.sub_zero, Nat.mod_self,
    Nat.mul_zero, Nat.add_zero]
  rw [hrows, Nat.add_assoc]

end Rime.Ptx
