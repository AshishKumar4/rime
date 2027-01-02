import RimePtx.Funs
import Rime.Canon.Slices
import Rime.Ptx.Ir

/-!
# TMA descriptor legality & canonical wire codecs (`rime_ptx::codegen::tma`)

Unbounded Lean 4 proofs over all 5 Aeneas-extracted certifying functions of `rime_ptx::codegen::tma`:
- `validate_tma_tiled_spec`: panic-free on all inputs; every accepted descriptor satisfies all
  NVIDIA TMA hardware invariants (target support, Blackwell dtype/swizzle gating, rank `1..=5`,
  16B/32B base-address & stride alignment, active dim/box/stride ranges, canonical unused slots,
  and inner-box byte width & swizzle cap).
- `TmaTiledSpec.encode_wire` & `TmaTiledSpec.decode_wire`: panic-free on all inputs, exact
  136-byte canonical little-endian layout, and exact roundtrip `decode_wire (encode_wire s) = Ok s`
  for every canonical `TmaTiledSpec`.
- `encode_param_bindings` & `decode_param_bindings`: panic-free, rejects truncation/trailing bytes
  and unknown tags, and exact roundtrip `decode_param_bindings (encode_param_bindings bs) = Ok bs`.
-/

open Aeneas Aeneas.Std Result rime_ptx Rime.Canon

namespace Rime.Ptx

private theorem u64size_tma : U64.size = 2 ^ 64 := by
  rw [U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]

private theorem usize_checked_add_some_tma {a b r : Usize} (h : Usize.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := Usize.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem usize_checked_add_of_le {a b : Usize} (h : a.val + b.val ≤ Usize.max) :
    ∃ r, Usize.checked_add a b = some r ∧ r.val = a.val + b.val := by
  have hs := Usize.checked_add_bv_spec a b
  cases ho : Usize.checked_add a b with
  | none =>
    rw [ho] at hs
    omega
  | some r =>
    rw [ho] at hs
    exact ⟨r, rfl, hs.2.1⟩

@[step] private theorem tma_max_global_dim_spec :
    codegen.tma.TMA_MAX_GLOBAL_DIM ⦃ m => m.val = 2 ^ 32 ⦄ := by
  unfold codegen.tma.TMA_MAX_GLOBAL_DIM
  step as ⟨x, hx⟩
  rw [hx, u64size_tma, Nat.shiftLeft_eq]; decide

@[step] private theorem tma_max_stride_bytes_spec :
    codegen.tma.TMA_MAX_STRIDE_BYTES ⦃ m => m.val = 2 ^ 40 ⦄ := by
  unfold codegen.tma.TMA_MAX_STRIDE_BYTES
  step as ⟨x, hx⟩
  rw [hx, u64size_tma, Nat.shiftLeft_eq]; decide

@[step] private theorem tma_data_type_from_code_spec (c : U32) :
    rime_ptx.rime_cute.copy.TmaDataType.from_code c ⦃ _ => True ⦄ := by
  unfold rime_ptx.rime_cute.copy.TmaDataType.from_code; split <;> simp [WP.spec_ok]

@[step] private theorem tma_interleave_from_code_spec (c : U32) :
    rime_ptx.rime_cute.copy.TmaInterleave.from_code c ⦃ _ => True ⦄ := by
  unfold rime_ptx.rime_cute.copy.TmaInterleave.from_code; split <;> simp [WP.spec_ok]

@[step] private theorem tma_swizzle_from_code_spec (c : U32) :
    rime_ptx.rime_cute.swizzle.TmaSwizzle.from_code c ⦃ _ => True ⦄ := by
  unfold rime_ptx.rime_cute.swizzle.TmaSwizzle.from_code; split <;> simp [WP.spec_ok]

@[step] private theorem tma_l2_from_code_spec (c : U32) :
    rime_ptx.rime_cute.copy.TmaL2Promotion.from_code c ⦃ _ => True ⦄ := by
  unfold rime_ptx.rime_cute.copy.TmaL2Promotion.from_code; split <;> simp [WP.spec_ok]

@[step] private theorem tma_oob_from_code_spec (c : U32) :
    rime_ptx.rime_cute.copy.TmaOobFill.from_code c ⦃ _ => True ⦄ := by
  unfold rime_ptx.rime_cute.copy.TmaOobFill.from_code; split <;> simp [WP.spec_ok]

/-- Little-endian byte list of a `u16`, `u32`, or `u64` (exactly what `to_le_bytes` emits). -/
def u16LeBytes (v : Std.U16) : List Std.U8 := (core.num.U16.to_le_bytes v).val
def u32LeBytes (v : Std.U32) : List Std.U8 := (core.num.U32.to_le_bytes v).val
def u64LeBytes (v : Std.U64) : List Std.U8 := (core.num.U64.to_le_bytes v).val

theorem u16LeBytes_length (v : Std.U16) : (u16LeBytes v).length = 2 := by
  simp [u16LeBytes]

theorem u32LeBytes_length (v : Std.U32) : (u32LeBytes v).length = 4 := by
  simp [u32LeBytes]

theorem u64LeBytes_length (v : Std.U64) : (u64LeBytes v).length = 8 := by
  simp [u64LeBytes]

private theorem bitvec_fromLEBytes_nil : (BitVec.fromLEBytes []).toNat = 0 := rfl

private theorem bitvec_fromLEBytes_cons (x : BitVec 8) (xs : List (BitVec 8)) :
    (BitVec.fromLEBytes (x :: xs)).toNat = x.toNat + (BitVec.fromLEBytes xs).toNat * 256 := by
  simp only [BitVec.fromLEBytes, List.length_cons, BitVec.toNat_or, BitVec.toNat_shiftLeft,
    BitVec.toNat_setWidth, Nat.shiftLeft_eq]
  have hx : x.toNat < 256 := x.isLt
  have hxs : (BitVec.fromLEBytes xs).toNat < 2 ^ (8 * xs.length) := (BitVec.fromLEBytes xs).isLt
  have hpow : 2 ^ (8 * (xs.length + 1)) = 2 ^ (8 * xs.length) * 256 := by
    rw [Nat.mul_add, Nat.pow_add]
  have h1 : x.toNat % 2 ^ (8 * (xs.length + 1)) = x.toNat :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le hx (by rw [hpow]; exact Nat.le_mul_of_pos_left _ (Nat.two_pow_pos _)))
  have h2 : (BitVec.fromLEBytes xs).toNat % 2 ^ (8 * (xs.length + 1)) = (BitVec.fromLEBytes xs).toNat :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le hxs (by rw [hpow]; omega))
  have h3 : ((BitVec.fromLEBytes xs).toNat * 2 ^ 8) % 2 ^ (8 * (xs.length + 1)) =
      (BitVec.fromLEBytes xs).toNat * 2 ^ 8 := by
    rw [hpow]; exact Nat.mod_eq_of_lt (by omega)
  rw [h1, h2, h3]
  exact nat_or_mul_pow_eq_add (k := 8) hx

private theorem fromLEBytes_toLEBytes_16 (b : BitVec 16) :
    (BitVec.fromLEBytes b.toLEBytes).toNat = b.toNat := by
  have h1 : b.toLEBytes = [b.setWidth 8, ((b >>> 8).setWidth 8).setWidth 8] := by
    rw [BitVec.toLEBytes]; simp only [show (16 : ℕ) > 0 by decide, ↓reduceIte]
    congr 1
    rw [BitVec.toLEBytes]; simp only [show (8 : ℕ) > 0 by decide, ↓reduceIte]
    congr 1
    rw [BitVec.toLEBytes]; simp
  rw [h1, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_nil]
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.reducePow]
  have hb := b.isLt
  omega

private theorem fromLEBytes_toLEBytes_32 (b : BitVec 32) :
    (BitVec.fromLEBytes b.toLEBytes).toNat = b.toNat := by
  have h1 : b.toLEBytes = [
      b.setWidth 8,
      ((b >>> 8).setWidth 24).setWidth 8,
      ((((b >>> 8).setWidth 24) >>> 8).setWidth 16).setWidth 8,
      ((((((b >>> 8).setWidth 24) >>> 8).setWidth 16) >>> 8).setWidth 8).setWidth 8] := by
    rw [BitVec.toLEBytes]; simp only [show (32 : ℕ) > 0 by decide, ↓reduceIte]; congr 1
    rw [BitVec.toLEBytes]; simp only [show (24 : ℕ) > 0 by decide, ↓reduceIte]; congr 1
    rw [BitVec.toLEBytes]; simp only [show (16 : ℕ) > 0 by decide, ↓reduceIte]; congr 1
    rw [BitVec.toLEBytes]; simp only [show (8 : ℕ) > 0 by decide, ↓reduceIte]; congr 1
    rw [BitVec.toLEBytes]; simp
  rw [h1, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons,
    bitvec_fromLEBytes_cons, bitvec_fromLEBytes_nil]
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.reducePow]
  have hb := b.isLt
  omega

private theorem fromLEBytes_toLEBytes_64 (b : BitVec 64) :
    (BitVec.fromLEBytes b.toLEBytes).toNat = b.toNat := by
  have hstep : ∀ (w : ℕ) (x : BitVec w), w > 0 →
      x.toLEBytes = x.setWidth 8 :: ((x >>> 8).setWidth (w - 8)).toLEBytes := by
    intro w x hw; rw [BitVec.toLEBytes]; simp [hw]
  have hnil : ∀ (x : BitVec 0), x.toLEBytes = [] := by
    intro x; rw [BitVec.toLEBytes]; simp
  rw [hstep 64 b (by decide), hstep 56 _ (by decide), hstep 48 _ (by decide),
      hstep 40 _ (by decide), hstep 32 _ (by decide), hstep 24 _ (by decide),
      hstep 16 _ (by decide), hstep 8 _ (by decide), hnil,
      bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons,
      bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons,
      bitvec_fromLEBytes_cons, bitvec_fromLEBytes_cons, bitvec_fromLEBytes_nil]
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.reducePow]
  have hb := b.isLt
  omega

theorem from_le_bytes_u16 (v : Std.U16) :
    core.num.U16.from_le_bytes (core.num.U16.to_le_bytes v) = v := by
  apply scalar_eq_of_val
  simp only [core.num.U16.from_le_bytes, UScalar.val, BitVec.toNat_cast]
  have hval : (core.num.U16.to_le_bytes v).val = List.map (@UScalar.mk UScalarTy.U8) v.bv.toLEBytes := by
    simp [core.num.U16.to_le_bytes]
  rw [hval, List.map_map]
  have hid : (U8.bv ∘ @UScalar.mk UScalarTy.U8) = id := rfl
  rw [hid, List.map_id]
  exact fromLEBytes_toLEBytes_16 v.bv

theorem from_le_bytes_u32 (v : Std.U32) :
    core.num.U32.from_le_bytes (core.num.U32.to_le_bytes v) = v := by
  apply scalar_eq_of_val
  simp only [core.num.U32.from_le_bytes, UScalar.val, BitVec.toNat_cast]
  have hval : (core.num.U32.to_le_bytes v).val = List.map (@UScalar.mk UScalarTy.U8) v.bv.toLEBytes := by
    simp [core.num.U32.to_le_bytes]
  rw [hval, List.map_map]
  have hid : (U8.bv ∘ @UScalar.mk UScalarTy.U8) = id := rfl
  rw [hid, List.map_id]
  exact fromLEBytes_toLEBytes_32 v.bv

theorem from_le_bytes_u64 (v : Std.U64) :
    core.num.U64.from_le_bytes (core.num.U64.to_le_bytes v) = v := by
  apply scalar_eq_of_val
  simp only [core.num.U64.from_le_bytes, UScalar.val, BitVec.toNat_cast]
  have hval : (core.num.U64.to_le_bytes v).val = List.map (@UScalar.mk UScalarTy.U8) v.bv.toLEBytes := by
    simp [core.num.U64.to_le_bytes]
  rw [hval, List.map_map]
  have hid : (U8.bv ∘ @UScalar.mk UScalarTy.U8) = id := rfl
  rw [hid, List.map_id]
  exact fromLEBytes_toLEBytes_64 v.bv

/-- Canonicality of a `TmaTiledSpec` on the wire: rank in `1..=5`, unused dim/box/element_stride
slots equal `1`, and unused global stride slots equal `0`. -/
def CanonicalTmaSpec (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) : Prop :=
  1 ≤ spec.rank.val ∧ spec.rank.val ≤ 5 ∧
  (∀ d, spec.rank.val ≤ d → d < 5 →
    (spec.global_dim.val[d]!).val = 1 ∧
    (spec.box_dim.val[d]!).val = 1 ∧
    (spec.element_stride.val[d]!).val = 1) ∧
  (∀ s, spec.rank.val - 1 ≤ s → s < 4 →
    (spec.global_stride_bytes.val[s]!).val = 0)

/-- Exact discriminant roundtrips for all 5 TMA wire enums. -/
theorem data_type_from_code_disc (dt : rime_ptx.rime_cute.copy.TmaDataType) :
    rime_ptx.rime_cute.copy.TmaDataType.from_code (UScalar.cast .U32 (read_discriminant dt)) = ok (some dt) := by
  cases dt <;> rfl

theorem interleave_from_code_disc (x : rime_ptx.rime_cute.copy.TmaInterleave) :
    rime_ptx.rime_cute.copy.TmaInterleave.from_code (UScalar.cast .U32 (read_discriminant x)) = ok (some x) := by
  cases x <;> rfl

theorem swizzle_from_code_disc (x : rime_ptx.rime_cute.swizzle.TmaSwizzle) :
    rime_ptx.rime_cute.swizzle.TmaSwizzle.from_code (UScalar.cast .U32 (read_discriminant x)) = ok (some x) := by
  cases x <;> rfl

theorem l2_from_code_disc (x : rime_ptx.rime_cute.copy.TmaL2Promotion) :
    rime_ptx.rime_cute.copy.TmaL2Promotion.from_code (UScalar.cast .U32 (read_discriminant x)) = ok (some x) := by
  cases x <;> rfl

theorem oob_from_code_disc (x : rime_ptx.rime_cute.copy.TmaOobFill) :
    rime_ptx.rime_cute.copy.TmaOobFill.from_code (UScalar.cast .U32 (read_discriminant x)) = ok (some x) := by
  cases x <;> rfl

/-- `put_u32_le` writes `v`'s 4 little-endian bytes at `[off .. off + 4)` without touching other bytes. -/
@[step]
theorem put_u32_le_spec (dst : Slice Std.U8) (off : Std.Usize) (v : Std.U32)
    (h : off.val + 4 ≤ dst.length) :
    rime_ptx.rime_cute.copy.put_u32_le dst off v ⦃ dst' =>
      dst'.length = dst.length ∧
      (∀ k < 4, get! dst' (off.val + k) = (u32LeBytes v)[k]!) ∧
      (∀ j < dst.length, (j < off.val ∨ off.val + 4 ≤ j) → get! dst' j = get! dst j) ⦄ := by
  unfold rime_ptx.rime_cute.copy.put_u32_le
  simp only [lift, bind_ok]
  step as ⟨b0, hb0⟩
  apply WP.spec_bind (Slice.update_spec dst off b0 (by omega))
  intro d1 hd1
  have hl1 : d1.length = dst.length := by rw [hd1]; simp
  step as ⟨b1, hb1⟩
  step as ⟨o1, ho1⟩
  apply WP.spec_bind (Slice.update_spec d1 o1 b1 (by omega))
  intro d2 hd2
  have hl2 : d2.length = dst.length := by rw [hd2]; simp [hl1]
  step as ⟨b2, hb2⟩
  step as ⟨o2, ho2⟩
  apply WP.spec_bind (Slice.update_spec d2 o2 b2 (by omega))
  intro d3 hd3
  have hl3 : d3.length = dst.length := by rw [hd3]; simp [hl2]
  step as ⟨b3, hb3⟩
  step as ⟨o3, ho3⟩
  apply WP.spec_mono (Slice.update_spec d3 o3 b3 (by omega))
  intro d4 hd4
  have hl4 : d4.length = dst.length := by rw [hd4]; simp [hl3]
  refine ⟨hl4, ?_, ?_⟩
  · intro k hk
    have hkcases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
    rcases hkcases with rfl | rfl | rfl | rfl
    · rw [hd4, get!_set _ _ _ _ (by omega), if_neg' (by omega),
          hd3, get!_set _ _ _ _ (by omega), if_neg' (by omega),
          hd2, get!_set _ _ _ _ (by omega), if_neg' (by omega),
          hd1, get!_set _ _ _ _ (by omega), if_pos' (by omega)]
      simpa [u32LeBytes, getElem!_pos] using hb0
    · rw [hd4, get!_set _ _ _ _ (by omega), if_neg' (by omega),
          hd3, get!_set _ _ _ _ (by omega), if_neg' (by omega),
          hd2, get!_set _ _ _ _ (by omega), if_pos' (by omega)]
      simpa [u32LeBytes, getElem!_pos] using hb1
    · rw [hd4, get!_set _ _ _ _ (by omega), if_neg' (by omega),
          hd3, get!_set _ _ _ _ (by omega), if_pos' (by omega)]
      simpa [u32LeBytes, getElem!_pos] using hb2
    · rw [hd4, get!_set _ _ _ _ (by omega), if_pos' (by omega)]
      simpa [u32LeBytes, getElem!_pos] using hb3
  · intro j hj hout
    rw [hd4, get!_set _ _ _ _ (by omega), if_neg' (by omega),
        hd3, get!_set _ _ _ _ (by omega), if_neg' (by omega),
        hd2, get!_set _ _ _ _ (by omega), if_neg' (by omega),
        hd1, get!_set _ _ _ _ (by omega), if_neg' (by omega)]

/-- `put_u64_le` writes `v`'s 8 little-endian bytes at `[off .. off + 8)` without touching other bytes. -/
@[step]
theorem put_u64_le_spec (dst : Slice Std.U8) (off : Std.Usize) (v : Std.U64)
    (h : off.val + 8 ≤ dst.length) :
    rime_ptx.rime_cute.copy.put_u64_le dst off v ⦃ dst' =>
      dst'.length = dst.length ∧
      (∀ k < 8, get! dst' (off.val + k) = (u64LeBytes v)[k]!) ∧
      (∀ j < dst.length, (j < off.val ∨ off.val + 8 ≤ j) → get! dst' j = get! dst j) ⦄ := by
  unfold rime_ptx.rime_cute.copy.put_u64_le rime_ptx.rime_cute.copy.put_u64_le_loop
  simp only [lift, bind_ok]
  set b := core.num.U64.to_le_bytes v
  apply loop.spec_decr_nat
    (fun (s : Slice Std.U8 × Std.Usize) => 8 - s.2.val)
    (fun s => s.2.val ≤ 8 ∧ s.1.length = dst.length ∧
      (∀ k < s.2.val, get! s.1 (off.val + k) = (u64LeBytes v)[k]!) ∧
      (∀ j < dst.length, (j < off.val ∨ off.val + s.2.val ≤ j) → get! s.1 j = get! dst j))
  · rintro ⟨d, i⟩ ⟨hle, hlen, hwr, hkeep⟩
    dsimp only at hle hlen hwr hkeep ⊢
    unfold rime_ptx.rime_cute.copy.put_u64_le_loop.body
    split
    · rename_i hlt
      have hilt : i.val < 8 := by scalar_tac
      step as ⟨bi, hbi⟩
      step as ⟨idx, hidx⟩
      apply WP.spec_bind (Slice.update_spec d idx bi (by omega))
      intro d' hd'
      step as ⟨i1, hi1⟩
      have hlen' : d'.length = dst.length := by rw [hd']; simp [hlen]
      refine ⟨by omega, hlen', ?_, ?_, by omega⟩
      · intro k hk
        rw [hd', get!_set _ _ _ _ (by omega)]
        by_cases hki : k = i.val
        · rw [if_pos' (by omega)]; subst hki
          rw [hbi, u64LeBytes, getElem!_pos (core.num.U64.to_le_bytes v).val i.val (by rw [Std.Array.length_eq]; scalar_tac)]
        · rw [if_neg' (by omega)]; exact hwr k (by omega)
      · intro j hj hout
        rw [hd', get!_set _ _ _ _ (by omega), if_neg' (by omega)]
        exact hkeep j hj (by omega)
    · rename_i hge
      have hi8 : i.val = 8 := by scalar_tac
      simp only [WP.spec_ok]
      exact ⟨hlen, fun k hk => hwr k (by omega), fun j hj hout => hkeep j hj (by omega)⟩
  · exact ⟨by scalar_tac, rfl, fun k hk => by scalar_tac, fun j _ _ => rfl⟩

/-- `get_u32_le` reads 4 bytes at `[off .. off + 4)` without panicking and decodes `u32::from_le_bytes`. -/
@[step]
theorem get_u32_le_spec (src : Slice Std.U8) (off : Std.Usize) (h : off.val + 4 ≤ src.length) :
    rime_ptx.rime_cute.copy.get_u32_le src off ⦃ v =>
      v = core.num.U32.from_le_bytes
        (Array.make 4#usize [get! src off.val, get! src (off.val + 1),
          get! src (off.val + 2), get! src (off.val + 3)]) ⦄ := by
  unfold rime_ptx.rime_cute.copy.get_u32_le
  step as ⟨b0, hb0⟩
  step as ⟨o1, ho1⟩
  step as ⟨b1, hb1⟩
  step as ⟨o2, ho2⟩
  step as ⟨b2, hb2⟩
  step as ⟨o3, ho3⟩
  step as ⟨b3, hb3⟩
  have eq0 : b0 = get! src off.val := by rw [hb0, get!_eq _ _ (by omega)]
  have eq1 : b1 = get! src (off.val + 1) := by rw [hb1, get!_eq _ _ (by omega), ho1]
  have eq2 : b2 = get! src (off.val + 2) := by rw [hb2, get!_eq _ _ (by omega), ho2]
  have eq3 : b3 = get! src (off.val + 3) := by rw [hb3, get!_eq _ _ (by omega), ho3]
  rw [eq0, eq1, eq2, eq3]

/-- `get_u64_le` reads 8 bytes at `[off .. off + 8)` without panicking and decodes `u64::from_le_bytes`. -/
@[step]
theorem get_u64_le_spec (src : Slice Std.U8) (off : Std.Usize) (h : off.val + 8 ≤ src.length) :
    rime_ptx.rime_cute.copy.get_u64_le src off ⦃ v =>
      v = core.num.U64.from_le_bytes
        (Array.make 8#usize [get! src off.val, get! src (off.val + 1),
          get! src (off.val + 2), get! src (off.val + 3),
          get! src (off.val + 4), get! src (off.val + 5),
          get! src (off.val + 6), get! src (off.val + 7)]) ⦄ := by
  unfold rime_ptx.rime_cute.copy.get_u64_le
  step as ⟨b0, hb0⟩
  step as ⟨o1, ho1⟩; step as ⟨b1, hb1⟩
  step as ⟨o2, ho2⟩; step as ⟨b2, hb2⟩
  step as ⟨o3, ho3⟩; step as ⟨b3, hb3⟩
  step as ⟨o4, ho4⟩; step as ⟨b4, hb4⟩
  step as ⟨o5, ho5⟩; step as ⟨b5, hb5⟩
  step as ⟨o6, ho6⟩; step as ⟨b6, hb6⟩
  step as ⟨o7, ho7⟩; step as ⟨b7, hb7⟩
  have eq0 : b0 = get! src off.val := by rw [hb0, get!_eq _ _ (by omega)]
  have eq1 : b1 = get! src (off.val + 1) := by rw [hb1, get!_eq _ _ (by omega), ho1]
  have eq2 : b2 = get! src (off.val + 2) := by rw [hb2, get!_eq _ _ (by omega), ho2]
  have eq3 : b3 = get! src (off.val + 3) := by rw [hb3, get!_eq _ _ (by omega), ho3]
  have eq4 : b4 = get! src (off.val + 4) := by rw [hb4, get!_eq _ _ (by omega), ho4]
  have eq5 : b5 = get! src (off.val + 5) := by rw [hb5, get!_eq _ _ (by omega), ho5]
  have eq6 : b6 = get! src (off.val + 6) := by rw [hb6, get!_eq _ _ (by omega), ho6]
  have eq7 : b7 = get! src (off.val + 7) := by rw [hb7, get!_eq _ _ (by omega), ho7]
  rw [eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7]

/-- Helper: reading back a `u32` written by `put_u32_le` recovers `v`. -/
theorem get_u32_le_of_eq (src : Slice Std.U8) (off : Std.Usize) (v : Std.U32)
    (h : off.val + 4 ≤ src.length)
    (hbytes : ∀ k < 4, get! src (off.val + k) = (u32LeBytes v)[k]!) :
    rime_ptx.rime_cute.copy.get_u32_le src off ⦃ r => r = v ⦄ := by
  step with get_u32_le_spec src off h as ⟨r, hr⟩
  rw [hr]
  have ha : Array.make 4#usize [get! src off.val, get! src (off.val + 1),
      get! src (off.val + 2), get! src (off.val + 3)] = core.num.U32.to_le_bytes v := by
    apply Std.Array.ext
    have hlen : (core.num.U32.to_le_bytes v).val.length = 4 := u32LeBytes_length v
    have h0 := hbytes 0 (by decide)
    have h1 := hbytes 1 (by decide)
    have h2 := hbytes 2 (by decide)
    have h3 := hbytes 3 (by decide)
    rcases hlist : (core.num.U32.to_le_bytes v).val with _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | _⟩⟩⟩⟩
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp only [Std.Array.make_val, u32LeBytes, hlist, Nat.add_zero] at h0 h1 h2 h3 ⊢
      rw [h0, h1, h2, h3]; rfl
    · simp [hlist] at hlen
  rw [ha, from_le_bytes_u32]

/-- Helper: reading back a `u64` written by `put_u64_le` recovers `v`. -/
theorem get_u64_le_of_eq (src : Slice Std.U8) (off : Std.Usize) (v : Std.U64)
    (h : off.val + 8 ≤ src.length)
    (hbytes : ∀ k < 8, get! src (off.val + k) = (u64LeBytes v)[k]!) :
    rime_ptx.rime_cute.copy.get_u64_le src off ⦃ r => r = v ⦄ := by
  step with get_u64_le_spec src off h as ⟨r, hr⟩
  rw [hr]
  have ha : Array.make 8#usize [get! src off.val, get! src (off.val + 1),
      get! src (off.val + 2), get! src (off.val + 3),
      get! src (off.val + 4), get! src (off.val + 5),
      get! src (off.val + 6), get! src (off.val + 7)] = core.num.U64.to_le_bytes v := by
    apply Std.Array.ext
    have hlen : (core.num.U64.to_le_bytes v).val.length = 8 := u64LeBytes_length v
    rcases hlist : (core.num.U64.to_le_bytes v).val with
      _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | ⟨x4, _ | ⟨x5, _ | ⟨x6, _ | ⟨x7, _ | _⟩⟩⟩⟩⟩⟩⟩⟩
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · simp [hlist] at hlen
    · have h0 := hbytes 0 (by decide)
      have h1 := hbytes 1 (by decide)
      have h2 := hbytes 2 (by decide)
      have h3 := hbytes 3 (by decide)
      have h4 := hbytes 4 (by decide)
      have h5 := hbytes 5 (by decide)
      have h6 := hbytes 6 (by decide)
      have h7 := hbytes 7 (by decide)
      simp only [Std.Array.make_val, u64LeBytes, hlist, Nat.add_zero] at h0 h1 h2 h3 h4 h5 h6 h7 ⊢
      rw [h0, h1, h2, h3, h4, h5, h6, h7]; rfl
    · simp [hlist] at hlen
  rw [ha, from_le_bytes_u64]

/-- Expected canonical 136-byte wire representation of a `TmaTiledSpec`. -/
def TmaWireMatches (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) (s : Slice Std.U8) : Prop :=
  s.length = 136 ∧
  (∀ k < 4, get! s k = (u32LeBytes spec.rank)[k]!) ∧
  (∀ k < 4, get! s (4 + k) = (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
  (∀ i < 5, ∀ k < 8, get! s (8 + i * 8 + k) = (u64LeBytes (spec.global_dim.val[i]!))[k]!) ∧
  (∀ i < 4, ∀ k < 8, get! s (48 + i * 8 + k) = (u64LeBytes (spec.global_stride_bytes.val[i]!))[k]!) ∧
  (∀ i < 5, ∀ k < 4, get! s (80 + i * 4 + k) = (u32LeBytes (spec.box_dim.val[i]!))[k]!) ∧
  (∀ i < 5, ∀ k < 4, get! s (100 + i * 4 + k) = (u32LeBytes (spec.element_stride.val[i]!))[k]!) ∧
  (∀ k < 4, get! s (120 + k) = (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.interleave)))[k]!) ∧
  (∀ k < 4, get! s (124 + k) = (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.swizzle)))[k]!) ∧
  (∀ k < 4, get! s (128 + k) = (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.l2_promotion)))[k]!) ∧
  (∀ k < 4, get! s (132 + k) = (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.oob_fill)))[k]!)

/-- `TmaTiledSpec.encode_wire` never panics and writes the exact canonical 136-byte wire frame. -/
@[step]
theorem tma_encode_wire_spec (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) :
    rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire spec ⦃ wire =>
      TmaWireMatches spec (Array.to_slice wire) ⦄ := by
  have hlen136 : ∀ a : Array Std.U8 136#usize, (Array.to_slice a).length = 136 := fun a => by
    simp [Slice.length, Std.Array.val_to_slice]
  have hfs : ∀ {n : Usize} (a : Array Std.U8 n) (s : Slice Std.U8),
      s.length = n.val → get! (Array.to_slice (a.from_slice s)) = get! s := by
    intro n a s hlen
    funext j
    have hlen' : s.val.length = n.val := by simpa [Slice.length] using hlen
    simp [get!, Std.Array.val_to_slice, Std.Array.from_slice, hlen']
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire
  dsimp only
  simp only [lift, bind_ok, Array.to_slice_mut]
  step as ⟨s1, hs1_len, hs1_wr, hs1_keep⟩
  have hs1_136 : s1.length = (136#usize).val := by rw [hs1_len]; simp [Slice.length, Std.Array.val_to_slice]
  step as ⟨s3, hs3_len, hs3_wr, hs3_keep⟩
  have hs3_136 : s3.length = (136#usize).val := by rw [hs3_len]; simp [Slice.length, Std.Array.val_to_slice]
  -- loop0: global_dim[0..5] at bytes 8..48
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire_loop0
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Array Std.U8 136#usize × Std.Usize) => 5 - st.2.val)
      (fun st => st.2.val ≤ 5 ∧
        (∀ k < 4, get! (Array.to_slice st.1) k = (u32LeBytes spec.rank)[k]!) ∧
        (∀ k < 4, get! (Array.to_slice st.1) (4 + k) =
          (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
        (∀ i < st.2.val, ∀ k < 8, get! (Array.to_slice st.1) (8 + i * 8 + k) =
          (u64LeBytes (spec.global_dim.val[i]!))[k]!))
      (fun out =>
        (∀ k < 4, get! (Array.to_slice out) k = (u32LeBytes spec.rank)[k]!) ∧
        (∀ k < 4, get! (Array.to_slice out) (4 + k) =
          (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
        (∀ i < 5, ∀ k < 8, get! (Array.to_slice out) (8 + i * 8 + k) =
          (u64LeBytes (spec.global_dim.val[i]!))[k]!)) _ _
      (by
        rintro ⟨arr, i⟩ ⟨hile, h0, h4, hgd⟩
        dsimp only at hile h0 h4 hgd ⊢
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire_loop0.body
        split
        · rename_i hlt
          have hilt : i.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
          simp only [lift, bind_ok, Array.to_slice_mut]
          step as ⟨mul8, hmul8⟩
          step as ⟨off, hoff⟩
          step as ⟨v, hv⟩
          step as ⟨s', hs'_len, hs'_wr, hs'_keep⟩
          have hs'_136 : s'.length = (136#usize).val := by rw [hs'_len]; simp [Slice.length, Std.Array.val_to_slice]
          step as ⟨i1, hi1⟩
          have hv_eq : v = spec.global_dim.val[i.val]! := by
            rw [hv, getElem!_pos spec.global_dim.val i.val (by rw [Std.Array.length_eq]; scalar_tac)]
          refine ⟨by omega, ?_, ?_, ?_, by omega⟩
          · intro k hk
            rw [congrFun (hfs arr s' hs'_136) k]
            exact (hs'_keep k (by rw [hlen136]; omega) (by omega)).trans (h0 k hk)
          · intro k hk
            rw [congrFun (hfs arr s' hs'_136) (4 + k)]
            exact (hs'_keep (4 + k) (by rw [hlen136]; omega) (by omega)).trans (h4 k hk)
          · intro j hj k hk
            rw [congrFun (hfs arr s' hs'_136) (8 + j * 8 + k)]
            by_cases hji : j = i.val
            · subst hji
              have hidx : off.val + k = 8 + i.val * 8 + k := by omega
              rw [← hidx, ← hv_eq]
              exact hs'_wr k hk
            · exact (hs'_keep (8 + j * 8 + k) (by rw [hlen136]; omega) (by omega)).trans (hgd j (by omega) k hk)
        · rename_i hge
          have hi5 : i.val = 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hge; scalar_tac
          simp only [WP.spec_ok]; exact ⟨h0, h4, fun j hj => hgd j (by omega)⟩)
      ⟨by dsimp only; scalar_tac,
       fun k hk => by
         dsimp only
         rw [congrFun (hfs _ s3 hs3_136) k]
         have := hs3_keep k (by rw [hlen136]; omega) (by omega)
         rw [congrFun (hfs _ s1 hs1_136) k] at this
         have h1 := hs1_wr k hk
         rw [Nat.zero_add] at h1
         simpa using this.trans h1,
       fun k hk => by
         dsimp only
         rw [congrFun (hfs _ s3 hs3_136) (4 + k)]
         exact hs3_wr k hk,
       fun j hj => by dsimp only at hj; scalar_tac⟩)
  rintro out3 ⟨h0_3, h4_3, hgd_3⟩
  -- loop1: global_stride_bytes[0..4] at bytes 48..80
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire_loop1
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Array Std.U8 136#usize × Std.Usize) => 4 - st.2.val)
      (fun st => st.2.val ≤ 4 ∧
        (∀ k < 4, get! (Array.to_slice st.1) k = (u32LeBytes spec.rank)[k]!) ∧
        (∀ k < 4, get! (Array.to_slice st.1) (4 + k) =
          (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
        (∀ i < 5, ∀ k < 8, get! (Array.to_slice st.1) (8 + i * 8 + k) =
          (u64LeBytes (spec.global_dim.val[i]!))[k]!) ∧
        (∀ i < st.2.val, ∀ k < 8, get! (Array.to_slice st.1) (48 + i * 8 + k) =
          (u64LeBytes (spec.global_stride_bytes.val[i]!))[k]!))
      (fun out =>
        (∀ k < 4, get! (Array.to_slice out) k = (u32LeBytes spec.rank)[k]!) ∧
        (∀ k < 4, get! (Array.to_slice out) (4 + k) =
          (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
        (∀ i < 5, ∀ k < 8, get! (Array.to_slice out) (8 + i * 8 + k) =
          (u64LeBytes (spec.global_dim.val[i]!))[k]!) ∧
        (∀ i < 4, ∀ k < 8, get! (Array.to_slice out) (48 + i * 8 + k) =
          (u64LeBytes (spec.global_stride_bytes.val[i]!))[k]!)) _ _
      (by
        rintro ⟨arr, s⟩ ⟨hsle, h0, h4, hgd, hgs⟩
        dsimp only at hsle h0 h4 hgd hgs ⊢
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire_loop1.body
        have hmr1 : (1#usize).val ≤ rime_ptx.rime_cute.copy.TMA_MAX_RANK.val := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]
        step as ⟨four, hfour⟩
        split
        · rename_i hlt
          have hslt : s.val < 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
          simp only [lift, bind_ok, Array.to_slice_mut]
          step as ⟨mul8, hmul8⟩
          step as ⟨off, hoff⟩
          step as ⟨v, hv⟩
          step as ⟨s', hs'_len, hs'_wr, hs'_keep⟩
          have hs'_136 : s'.length = (136#usize).val := by rw [hs'_len]; simp [Slice.length, Std.Array.val_to_slice]
          step as ⟨s1, hs1⟩
          have hv_eq : v = spec.global_stride_bytes.val[s.val]! := by
            rw [hv, getElem!_pos spec.global_stride_bytes.val s.val (by rw [Std.Array.length_eq]; scalar_tac)]
          refine ⟨by omega, ?_, ?_, ?_, ?_, by omega⟩
          · intro k hk
            rw [congrFun (hfs arr s' hs'_136) k]
            exact (hs'_keep k (by rw [hlen136]; omega) (by omega)).trans (h0 k hk)
          · intro k hk
            rw [congrFun (hfs arr s' hs'_136) (4 + k)]
            exact (hs'_keep (4 + k) (by rw [hlen136]; omega) (by omega)).trans (h4 k hk)
          · intro j hj k hk
            rw [congrFun (hfs arr s' hs'_136) (8 + j * 8 + k)]
            exact (hs'_keep (8 + j * 8 + k) (by rw [hlen136]; omega) (by omega)).trans (hgd j hj k hk)
          · intro j hj k hk
            rw [congrFun (hfs arr s' hs'_136) (48 + j * 8 + k)]
            by_cases hjs : j = s.val
            · subst hjs
              have hidx : off.val + k = 48 + s.val * 8 + k := by omega
              rw [← hidx, ← hv_eq]
              exact hs'_wr k hk
            · exact (hs'_keep (48 + j * 8 + k) (by rw [hlen136]; omega) (by omega)).trans (hgs j (by omega) k hk)
        · rename_i hge
          have hs4 : s.val = 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
          simp only [WP.spec_ok]; exact ⟨h0, h4, hgd, fun j hj => hgs j (by omega)⟩)
      ⟨by dsimp only; scalar_tac, h0_3, h4_3, hgd_3, fun j hj => by dsimp only at hj; scalar_tac⟩)
  rintro out4 ⟨h0_4, h4_4, hgd_4, hgs_4⟩
  -- loop2: box_dim[0..5] at 80..100 and element_stride[0..5] at 100..120
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire_loop2
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Array Std.U8 136#usize × Std.Usize) => 5 - st.2.val)
      (fun st => st.2.val ≤ 5 ∧
        (∀ k < 4, get! (Array.to_slice st.1) k = (u32LeBytes spec.rank)[k]!) ∧
        (∀ k < 4, get! (Array.to_slice st.1) (4 + k) =
          (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
        (∀ i < 5, ∀ k < 8, get! (Array.to_slice st.1) (8 + i * 8 + k) =
          (u64LeBytes (spec.global_dim.val[i]!))[k]!) ∧
        (∀ i < 4, ∀ k < 8, get! (Array.to_slice st.1) (48 + i * 8 + k) =
          (u64LeBytes (spec.global_stride_bytes.val[i]!))[k]!) ∧
        (∀ i < st.2.val, ∀ k < 4, get! (Array.to_slice st.1) (80 + i * 4 + k) =
          (u32LeBytes (spec.box_dim.val[i]!))[k]!) ∧
        (∀ i < st.2.val, ∀ k < 4, get! (Array.to_slice st.1) (100 + i * 4 + k) =
          (u32LeBytes (spec.element_stride.val[i]!))[k]!))
      (fun out =>
        (∀ k < 4, get! (Array.to_slice out) k = (u32LeBytes spec.rank)[k]!) ∧
        (∀ k < 4, get! (Array.to_slice out) (4 + k) =
          (u32LeBytes (UScalar.cast .U32 (read_discriminant spec.data_type)))[k]!) ∧
        (∀ i < 5, ∀ k < 8, get! (Array.to_slice out) (8 + i * 8 + k) =
          (u64LeBytes (spec.global_dim.val[i]!))[k]!) ∧
        (∀ i < 4, ∀ k < 8, get! (Array.to_slice out) (48 + i * 8 + k) =
          (u64LeBytes (spec.global_stride_bytes.val[i]!))[k]!) ∧
        (∀ i < 5, ∀ k < 4, get! (Array.to_slice out) (80 + i * 4 + k) =
          (u32LeBytes (spec.box_dim.val[i]!))[k]!) ∧
        (∀ i < 5, ∀ k < 4, get! (Array.to_slice out) (100 + i * 4 + k) =
          (u32LeBytes (spec.element_stride.val[i]!))[k]!)) _ _
      (by
        rintro ⟨arr, j⟩ ⟨hjle, h0, h4, hgd, hgs, hbd, hes⟩
        dsimp only at hjle h0 h4 hgd hgs hbd hes ⊢
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire_loop2.body
        split
        · rename_i hlt
          have hjlt : j.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
          simp only [lift, bind_ok, Array.to_slice_mut]
          step as ⟨mul4, hmul4⟩
          step as ⟨off1, hoff1⟩
          step as ⟨vb, hvb⟩
          step as ⟨sa, hsa_len, hsa_wr, hsa_keep⟩
          have hsa_136 : sa.length = (136#usize).val := by rw [hsa_len]; simp [Slice.length, Std.Array.val_to_slice]
          step as ⟨off2, hoff2⟩
          step as ⟨ve, hve⟩
          step as ⟨sb, hsb_len, hsb_wr, hsb_keep⟩
          have hsb_136 : sb.length = (136#usize).val := by rw [hsb_len]; simp [Slice.length, Std.Array.val_to_slice]
          step as ⟨j1, hj1⟩
          have hvb_eq : vb = spec.box_dim.val[j.val]! := by
            rw [hvb, getElem!_pos spec.box_dim.val j.val (by rw [Std.Array.length_eq]; scalar_tac)]
          have hve_eq : ve = spec.element_stride.val[j.val]! := by
            rw [hve, getElem!_pos spec.element_stride.val j.val (by rw [Std.Array.length_eq]; scalar_tac)]
          refine ⟨by omega, ?_, ?_, ?_, ?_, ?_, ?_, by omega⟩
          · intro k hk
            rw [congrFun (hfs _ sb hsb_136) k]
            have ka := hsb_keep k (by rw [hlen136]; omega) (by omega)
            rw [congrFun (hfs _ sa hsa_136) k] at ka
            exact ka.trans ((hsa_keep k (by rw [hlen136]; omega) (by omega)).trans (h0 k hk))
          · intro k hk
            rw [congrFun (hfs _ sb hsb_136) (4 + k)]
            have ka := hsb_keep (4 + k) (by rw [hlen136]; omega) (by omega)
            rw [congrFun (hfs _ sa hsa_136) (4 + k)] at ka
            exact ka.trans ((hsa_keep (4 + k) (by rw [hlen136]; omega) (by omega)).trans (h4 k hk))
          · intro i hi k hk
            rw [congrFun (hfs _ sb hsb_136) (8 + i * 8 + k)]
            have ka := hsb_keep (8 + i * 8 + k) (by rw [hlen136]; omega) (by omega)
            rw [congrFun (hfs _ sa hsa_136) (8 + i * 8 + k)] at ka
            exact ka.trans ((hsa_keep (8 + i * 8 + k) (by rw [hlen136]; omega) (by omega)).trans (hgd i hi k hk))
          · intro i hi k hk
            rw [congrFun (hfs _ sb hsb_136) (48 + i * 8 + k)]
            have ka := hsb_keep (48 + i * 8 + k) (by rw [hlen136]; omega) (by omega)
            rw [congrFun (hfs _ sa hsa_136) (48 + i * 8 + k)] at ka
            exact ka.trans ((hsa_keep (48 + i * 8 + k) (by rw [hlen136]; omega) (by omega)).trans (hgs i hi k hk))
          · intro i hi k hk
            rw [congrFun (hfs _ sb hsb_136) (80 + i * 4 + k)]
            have ka := hsb_keep (80 + i * 4 + k) (by rw [hlen136]; omega) (by omega)
            rw [congrFun (hfs _ sa hsa_136) (80 + i * 4 + k)] at ka
            by_cases hij : i = j.val
            · subst hij
              have hidx : off1.val + k = 80 + j.val * 4 + k := by omega
              rw [← hidx] at ka ⊢
              rw [← hvb_eq]
              exact ka.trans (hsa_wr k hk)
            · exact ka.trans ((hsa_keep (80 + i * 4 + k) (by rw [hlen136]; omega) (by omega)).trans (hbd i (by omega) k hk))
          · intro i hi k hk
            rw [congrFun (hfs _ sb hsb_136) (100 + i * 4 + k)]
            by_cases hij : i = j.val
            · subst hij
              have hidx : off2.val + k = 100 + j.val * 4 + k := by omega
              rw [← hidx, ← hve_eq]
              exact hsb_wr k hk
            · have ka := hsb_keep (100 + i * 4 + k) (by rw [hlen136]; omega) (by omega)
              rw [congrFun (hfs _ sa hsa_136) (100 + i * 4 + k)] at ka
              exact ka.trans ((hsa_keep (100 + i * 4 + k) (by rw [hlen136]; omega) (by omega)).trans (hes i (by omega) k hk))
        · rename_i hge
          have hj5 : j.val = 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hge; scalar_tac
          simp only [WP.spec_ok]
          exact ⟨h0, h4, hgd, hgs, fun i hi => hbd i (by omega), fun i hi => hes i (by omega)⟩)
      ⟨by dsimp only; scalar_tac, h0_4, h4_4, hgd_4, hgs_4,
        fun i hi => by dsimp only at hi; scalar_tac, fun i hi => by dsimp only at hi; scalar_tac⟩)
  rintro out5 ⟨h0_5, h4_5, hgd_5, hgs_5, hbd_5, hes_5⟩
  -- 4 trailing u32 enum fields at offsets 120, 124, 128, 132
  step as ⟨s5, hs5_len, hs5_wr, hs5_keep⟩
  have hs5_136 : s5.length = (136#usize).val := by rw [hs5_len]; simp [Slice.length, Std.Array.val_to_slice]
  step as ⟨s7, hs7_len, hs7_wr, hs7_keep⟩
  have hs7_136 : s7.length = (136#usize).val := by rw [hs7_len]; simp [Slice.length, Std.Array.val_to_slice]
  step as ⟨s9, hs9_len, hs9_wr, hs9_keep⟩
  have hs9_136 : s9.length = (136#usize).val := by rw [hs9_len]; simp [Slice.length, Std.Array.val_to_slice]
  step as ⟨s11, hs11_len, hs11_wr, hs11_keep⟩
  have hs11_136 : s11.length = (136#usize).val := by rw [hs11_len]; simp [Slice.length, Std.Array.val_to_slice]
  simp only [TmaWireMatches]
  have keep4 : ∀ (idx : ℕ), idx < 120 →
      get! (Array.to_slice ((((out5.from_slice s5).from_slice s7).from_slice s9).from_slice s11)) idx =
      get! (Array.to_slice out5) idx := by
    intro idx hlt
    rw [congrFun (hfs _ s11 hs11_136) idx]
    have ka := hs11_keep idx (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s9 hs9_136) idx] at ka
    have kb := hs9_keep idx (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s7 hs7_136) idx] at kb
    have kc := hs7_keep idx (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s5 hs5_136) idx] at kc
    have kd := hs5_keep idx (by rw [hlen136]; omega) (by omega)
    exact ka.trans (kb.trans (kc.trans kd))
  refine ⟨by simp [Slice.length, Std.Array.val_to_slice], ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k hk; exact (keep4 k (by omega)).trans (h0_5 k hk)
  · intro k hk; exact (keep4 (4 + k) (by omega)).trans (h4_5 k hk)
  · intro i hi k hk; exact (keep4 (8 + i * 8 + k) (by omega)).trans (hgd_5 i hi k hk)
  · intro i hi k hk; exact (keep4 (48 + i * 8 + k) (by omega)).trans (hgs_5 i hi k hk)
  · intro i hi k hk; exact (keep4 (80 + i * 4 + k) (by omega)).trans (hbd_5 i hi k hk)
  · intro i hi k hk; exact (keep4 (100 + i * 4 + k) (by omega)).trans (hes_5 i hi k hk)
  · intro k hk
    rw [congrFun (hfs _ s11 hs11_136) (120 + k)]
    have ka := hs11_keep (120 + k) (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s9 hs9_136) (120 + k)] at ka
    have kb := hs9_keep (120 + k) (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s7 hs7_136) (120 + k)] at kb
    have kc := hs7_keep (120 + k) (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s5 hs5_136) (120 + k)] at kc
    exact ka.trans (kb.trans (kc.trans (hs5_wr k hk)))
  · intro k hk
    rw [congrFun (hfs _ s11 hs11_136) (124 + k)]
    have ka := hs11_keep (124 + k) (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s9 hs9_136) (124 + k)] at ka
    have kb := hs9_keep (124 + k) (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s7 hs7_136) (124 + k)] at kb
    exact ka.trans (kb.trans (hs7_wr k hk))
  · intro k hk
    rw [congrFun (hfs _ s11 hs11_136) (128 + k)]
    have ka := hs11_keep (128 + k) (by rw [hlen136]; omega) (by omega)
    rw [congrFun (hfs _ s9 hs9_136) (128 + k)] at ka
    exact ka.trans (hs9_wr k hk)
  · intro k hk
    rw [congrFun (hfs _ s11 hs11_136) (132 + k)]
    exact hs11_wr k hk

/-- `TmaTiledSpec.decode_wire` never panics on ANY byte slice; rejects wrong length and invalid
frames, and every accepted `TmaTiledSpec` is canonical (`1 ≤ rank ≤ 5` and canonical unused slots). -/
@[step]
theorem tma_decode_wire_spec (bytes : Slice Std.U8) :
    rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire bytes ⦃ r =>
      match r with
      | .Err .UnexpectedEof => bytes.length < 136
      | .Err .TrailingBytes => bytes.length > 136
      | .Err _ => bytes.length = 136
      | .Ok spec => bytes.length = 136 ∧ CanonicalTmaSpec spec ⦄ := by
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire
  dsimp only
  split
  · rename_i hlt
    simp only [WP.spec_ok]; simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, Slice.len] at hlt; omega
  · rename_i hge
    split
    · rename_i hgt
      simp only [WP.spec_ok]; simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, Slice.len] at hgt; omega
    · rename_i hle
      have hlen : bytes.length = 136 := by
        simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, Slice.len] at hge hle; scalar_tac
      step as ⟨rank, _⟩
      split
      · simp only [WP.spec_ok]; exact hlen
      · rename_i hrnz
        simp only [lift, bind_ok]
        have hrcast : (UScalar.cast .Usize rank).val = rank.val := cast_u32_usize rank
        split
        · simp only [WP.spec_ok]; exact hlen
        · rename_i hrle
          have hr_bounds : 1 ≤ rank.val ∧ rank.val ≤ 5 := by
            simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hrle; scalar_tac
          step as ⟨dt_code, _⟩
          step as ⟨odt⟩
          cases odt with
          | none =>
            simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, hlen]
          | some dt =>
            simp only [bind_ok, core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch]
            -- decode_wire_loop0
            unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop0
            apply WP.spec_bind
              (loop.spec_decr_nat
                (fun (st : Array Std.U64 5#usize × Std.Usize) => 5 - st.2.val)
                (fun st => st.2.val ≤ 5) (fun _ => True) _ _
                (by
                  rintro ⟨gd, i⟩ hile
                  dsimp only at hile ⊢
                  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop0.body
                  split
                  · rename_i hlt
                    have hilt : i.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
                    step*
                  · simp only [WP.spec_ok])
                (by scalar_tac))
            intro gd1 _
            -- decode_wire_loop1
            unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop1
            apply WP.spec_bind
              (loop.spec_decr_nat
                (fun (st : Array Std.U64 4#usize × Std.Usize) => 4 - st.2.val)
                (fun st => st.2.val ≤ 4) (fun _ => True) _ _
                (by
                  rintro ⟨gs, s⟩ hsle
                  dsimp only at hsle ⊢
                  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop1.body
                  have hmr1 : (1#usize).val ≤ rime_ptx.rime_cute.copy.TMA_MAX_RANK.val := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]
                  step as ⟨four, hfour⟩
                  split
                  · rename_i hlt
                    have hslt : s.val < 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
                    step*
                  · simp only [WP.spec_ok])
                (by scalar_tac))
            intro gs1 _
            -- decode_wire_loop2
            unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop2
            apply WP.spec_bind
              (loop.spec_decr_nat
                (fun (st : Array Std.U32 5#usize × Array Std.U32 5#usize × Std.Usize) => 5 - st.2.2.val)
                (fun st => st.2.2.val ≤ 5) (fun _ => True) _ _
                (by
                  rintro ⟨bd, es, j⟩ hjle
                  dsimp only at hjle ⊢
                  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop2.body
                  split
                  · rename_i hlt
                    have hjlt : j.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
                    step*
                  · simp only [WP.spec_ok])
                (by scalar_tac))
            rintro ⟨bd1, es1⟩ _
            step as ⟨ic, _⟩
            step as ⟨oi⟩
            cases oi with
            | none =>
              simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, hlen]
            | some il =>
              simp only [bind_ok]
              step as ⟨sc, _⟩
              step as ⟨os⟩
              cases os with
              | none =>
                simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, hlen]
              | some swz =>
                simp only [bind_ok]
                step as ⟨lc, _⟩
                step as ⟨ol⟩
                cases ol with
                | none =>
                  simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, hlen]
                | some l2 =>
                  simp only [bind_ok]
                  step as ⟨oc, _⟩
                  step as ⟨oo⟩
                  cases oo with
                  | none =>
                    simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, hlen]
                  | some oob =>
                    simp only [bind_ok]
                    -- decode_wire_loop3: verifies unused dim/box/element_stride slots = 1
                    unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop3
                    apply WP.spec_bind
                      (loop.spec_decr_nat
                        (fun (st : Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) => 5 - st.2.val)
                        (fun st => rank.val ≤ st.2.val ∧ st.2.val ≤ 5 ∧
                          (∀ e, st.1 = some e → e ≠ .UnexpectedEof ∧ e ≠ .TrailingBytes) ∧
                          (st.1 = none → ∀ d, rank.val ≤ d → d < st.2.val →
                            (gd1.val[d]!).val = 1 ∧ (bd1.val[d]!).val = 1 ∧ (es1.val[d]!).val = 1))
                        (fun err =>
                          (∀ e, err = some e → e ≠ .UnexpectedEof ∧ e ≠ .TrailingBytes) ∧
                          (err = none → ∀ d, rank.val ≤ d → d < 5 →
                            (gd1.val[d]!).val = 1 ∧ (bd1.val[d]!).val = 1 ∧ (es1.val[d]!).val = 1)) _ _
                        (by
                          rintro ⟨err, d⟩ ⟨hge_r, hdle, herr_ne, hinv⟩
                          dsimp only at hge_r hdle herr_ne hinv ⊢
                          unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop3.body
                          cases err with
                          | some e =>
                            simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                            exact ⟨herr_ne, fun h => by cases h⟩
                          | none =>
                            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                            split
                            · rename_i hlt
                              have hdlt : d.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
                              step as ⟨vg, hvg⟩
                              split
                              · simp only [lift, bind_ok]; step as ⟨d1, hd1⟩
                                exact ⟨by omega, by omega, (fun e he => by cases he; simp), (fun h => by cases h), by omega⟩
                              · step as ⟨vb, hvb⟩
                                split
                                · simp only [lift, bind_ok]; step as ⟨d1, hd1⟩
                                  exact ⟨by omega, by omega, (fun e he => by cases he; simp), (fun h => by cases h), by omega⟩
                                · step as ⟨ve, hve⟩
                                  split
                                  · simp only [lift, bind_ok]; step as ⟨d1, hd1⟩
                                    exact ⟨by omega, by omega, (fun e he => by cases he; simp), (fun h => by cases h), by omega⟩
                                  · step as ⟨d1, hd1⟩
                                    refine ⟨by omega, by omega, (fun _ h => by cases h), fun _ k hk1 hk2 => ?_, by omega⟩
                                    by_cases hkd : k = d.val
                                    · subst hkd
                                      have eg : vg = gd1.val[d.val]! := by rw [hvg, getElem!_pos gd1.val d.val (by rw [Std.Array.length_eq]; scalar_tac)]
                                      have eb : vb = bd1.val[d.val]! := by rw [hvb, getElem!_pos bd1.val d.val (by rw [Std.Array.length_eq]; scalar_tac)]
                                      have ee : ve = es1.val[d.val]! := by rw [hve, getElem!_pos es1.val d.val (by rw [Std.Array.length_eq]; scalar_tac)]
                                      rw [← eg, ← eb, ← ee]; refine ⟨by scalar_tac, by scalar_tac, by scalar_tac⟩
                                    · exact hinv rfl k hk1 (by omega)
                            · rename_i hge
                              have hd5 : d.val = 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hge; scalar_tac
                              simp only [WP.spec_ok]; exact ⟨herr_ne, fun _ k hk1 hk2 => hinv rfl k hk1 (by omega)⟩)
                        ⟨by dsimp only; omega, by dsimp only; omega, (fun _ h => by cases h), fun _ d h1 h2 => by dsimp only at h2; omega⟩)
                    intro err ⟨herr_ne, hloop3⟩
                    step as ⟨su, hsu⟩
                    -- decode_wire_loop4: verifies unused stride slots = 0
                    unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop4
                    apply WP.spec_bind
                      (loop.spec_decr_nat
                        (fun (st : Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) => 4 - st.2.val)
                        (fun st => rank.val - 1 ≤ st.2.val ∧ st.2.val ≤ 4 ∧
                          (∀ e, st.1 = some e → e ≠ .UnexpectedEof ∧ e ≠ .TrailingBytes) ∧
                          (st.1 = none → err = none ∧ ∀ s, rank.val - 1 ≤ s → s < st.2.val →
                            (gs1.val[s]!).val = 0))
                        (fun err1 =>
                          (∀ e, err1 = some e → e ≠ .UnexpectedEof ∧ e ≠ .TrailingBytes) ∧
                          (err1 = none → err = none ∧ ∀ s, rank.val - 1 ≤ s → s < 4 →
                            (gs1.val[s]!).val = 0)) _ _
                        (by
                          rintro ⟨e2, s⟩ ⟨hge_s, hsle, he2_ne, hinv⟩
                          dsimp only at hge_s hsle he2_ne hinv ⊢
                          unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop4.body
                          cases e2 with
                          | some e =>
                            simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                            exact ⟨he2_ne, fun h => by cases h⟩
                          | none =>
                            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                            have hmr1 : (1#usize).val ≤ rime_ptx.rime_cute.copy.TMA_MAX_RANK.val := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]
                            step as ⟨four, hfour⟩
                            split
                            · rename_i hlt
                              have hslt : s.val < 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
                              step as ⟨vs, hvs⟩
                              split
                              · step as ⟨s2, hs2⟩; simp only [lift, bind_ok]; step as ⟨s1, hs1⟩
                                exact ⟨by omega, by omega, (fun e he => by cases he; simp), (fun h => by cases h), by omega⟩
                              · step as ⟨s1, hs1⟩
                                refine ⟨by omega, by omega, (fun _ h => by cases h), fun _ => ⟨(hinv rfl).1, fun k hk1 hk2 => ?_⟩, by omega⟩
                                by_cases hks : k = s.val
                                · subst hks
                                  have es : vs = gs1.val[s.val]! := by rw [hvs, getElem!_pos gs1.val s.val (by rw [Std.Array.length_eq]; scalar_tac)]
                                  rw [← es]; scalar_tac
                                · exact (hinv rfl).2 k hk1 (by omega)
                            · rename_i hge
                              have hs4 : s.val = 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
                              simp only [WP.spec_ok]
                              exact ⟨he2_ne, fun _ => ⟨(hinv rfl).1, fun k hk1 hk2 => (hinv rfl).2 k hk1 (by omega)⟩⟩)
                        ⟨by dsimp only; omega, by dsimp only; omega, herr_ne, fun h => ⟨h, fun s h1 h2 => by dsimp only at h2; omega⟩⟩)
                    intro err1 ⟨herr1_ne, hloop4⟩
                    cases err1 with
                    | some e =>
                      obtain ⟨hne1, hne2⟩ := herr1_ne e rfl
                      simp only [WP.spec_ok]
                      cases e <;> first | exact absurd rfl hne1 | exact absurd rfl hne2 | exact hlen
                    | none =>
                      obtain ⟨herr0, hstrides⟩ := hloop4 rfl
                      simp only [WP.spec_ok]
                      exact ⟨hlen, hr_bounds.1, hr_bounds.2, hloop3 herr0, hstrides⟩

/-- Exact wire roundtrip: decoding ANY 136-byte slice matching `encode_wire spec` recovers `spec`
identically whenever `spec` is canonical (`1 ≤ spec.rank ≤ 5` and canonical unused slots). -/
theorem tma_decode_wire_of_matches (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) (bytes : Slice Std.U8)
    (hcan : CanonicalTmaSpec spec) (hm : TmaWireMatches spec bytes) :
    rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire bytes ⦃ r => r = .Ok spec ⦄ := by
  obtain ⟨hlen, hrank_b, hdt_b, hgd_b, hgs_b, hbd_b, hes_b, hil_b, hswz_b, hl2_b, hoob_b⟩ := hm
  obtain ⟨hr1, hr5, hunused_d, hunused_s⟩ := hcan
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire
  dsimp only
  have hnlt : ¬ Slice.len bytes < rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES := by
    simp only [Slice.len, rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES]; scalar_tac
  have hngt : ¬ Slice.len bytes > rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES := by
    simp only [Slice.len, rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES]; scalar_tac
  simp only [hnlt, hngt, ↓reduceIte]
  step with get_u32_le_of_eq bytes 0#usize spec.rank (by scalar_tac) (by simpa using hrank_b) as ⟨r_rank, hr_rank⟩
  subst hr_rank
  have hrnz : ¬ spec.rank = 0#u32 := by intro h; rw [h] at hr1; simp at hr1
  have hrle : ¬ UScalar.cast .Usize spec.rank > rime_ptx.rime_cute.copy.TMA_MAX_RANK := by
    have := cast_u32_usize spec.rank
    simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]; scalar_tac
  simp only [hrnz, lift, bind_ok, hrle, ↓reduceIte]
  step with get_u32_le_of_eq bytes 4#usize (UScalar.cast .U32 (read_discriminant spec.data_type))
    (by scalar_tac) hdt_b as ⟨dt_c, hdt_c⟩
  subst hdt_c
  rw [data_type_from_code_disc]
  simp only [bind_ok, core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch]
  -- loop0 recovers spec.global_dim
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop0
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Array Std.U64 5#usize × Std.Usize) => 5 - st.2.val)
      (fun st => st.2.val ≤ 5 ∧ ∀ j < st.2.val, st.1.val[j]! = spec.global_dim.val[j]!)
      (fun gd1 => gd1 = spec.global_dim) _ _
      (by
        rintro ⟨gd, i⟩ ⟨hile, hinv⟩
        dsimp only at hile hinv ⊢
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop0.body
        split
        · rename_i hlt
          have hilt : i.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
          step as ⟨mul8, hmul8⟩
          step as ⟨off, hoff⟩
          step with get_u64_le_of_eq bytes off (spec.global_dim.val[i.val]!)
            (by omega) (by intro k hk; simpa [hoff, hmul8] using hgd_b i.val hilt k hk) as ⟨v, hv⟩
          step as ⟨gd', hgd'⟩
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          rw [hgd', array_get!_set gd i v j (by show i.val < gd.val.length; rw [Std.Array.length_eq]; scalar_tac)]
          split_ifs with hji
          · subst hji; exact hv
          · exact hinv j (by omega)
        · rename_i hge
          have hi5 : i.val = 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hge; scalar_tac
          simp only [WP.spec_ok]
          apply Std.Array.ext
          have hl1 : gd.val.length = 5 := by rw [Std.Array.length_eq]; rfl
          have hl2 : spec.global_dim.val.length = 5 := by rw [Std.Array.length_eq]; rfl
          apply List.ext_getElem (by omega)
          intro j hj1 hj2
          have := hinv j (by omega)
          rw [getElem!_pos gd.val j hj1, getElem!_pos spec.global_dim.val j hj2] at this
          exact this)
      ⟨by scalar_tac, fun j hj => by dsimp only at hj; scalar_tac⟩)
  intro gd1 hgd1; subst hgd1
  -- loop1 recovers spec.global_stride_bytes
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop1
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Array Std.U64 4#usize × Std.Usize) => 4 - st.2.val)
      (fun st => st.2.val ≤ 4 ∧ ∀ j < st.2.val, st.1.val[j]! = spec.global_stride_bytes.val[j]!)
      (fun gs1 => gs1 = spec.global_stride_bytes) _ _
      (by
        rintro ⟨gs, s⟩ ⟨hsle, hinv⟩
        dsimp only at hsle hinv ⊢
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop1.body
        have hmr1 : (1#usize).val ≤ rime_ptx.rime_cute.copy.TMA_MAX_RANK.val := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]
        step as ⟨four, hfour⟩
        split
        · rename_i hlt
          have hslt : s.val < 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
          step as ⟨mul8, hmul8⟩
          step as ⟨off, hoff⟩
          step with get_u64_le_of_eq bytes off (spec.global_stride_bytes.val[s.val]!)
            (by omega) (by intro k hk; simpa [hoff, hmul8] using hgs_b s.val hslt k hk) as ⟨v, hv⟩
          step as ⟨gs', hgs'⟩
          step as ⟨s1, hs1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          rw [hgs', array_get!_set gs s v j (by show s.val < gs.val.length; rw [Std.Array.length_eq]; scalar_tac)]
          split_ifs with hjs
          · subst hjs; exact hv
          · exact hinv j (by omega)
        · rename_i hge
          have hs4 : s.val = 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
          simp only [WP.spec_ok]
          apply Std.Array.ext
          have hl1 : gs.val.length = 4 := by rw [Std.Array.length_eq]; rfl
          have hl2 : spec.global_stride_bytes.val.length = 4 := by rw [Std.Array.length_eq]; rfl
          apply List.ext_getElem (by omega)
          intro j hj1 hj2
          have := hinv j (by omega)
          rw [getElem!_pos gs.val j hj1, getElem!_pos spec.global_stride_bytes.val j hj2] at this
          exact this)
      ⟨by scalar_tac, fun j hj => by dsimp only at hj; scalar_tac⟩)
  intro gs1 hgs1; subst hgs1
  -- loop2 recovers spec.box_dim and spec.element_stride
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop2
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Array Std.U32 5#usize × Array Std.U32 5#usize × Std.Usize) => 5 - st.2.2.val)
      (fun st => st.2.2.val ≤ 5 ∧
        (∀ j < st.2.2.val, st.1.val[j]! = spec.box_dim.val[j]!) ∧
        (∀ j < st.2.2.val, st.2.1.val[j]! = spec.element_stride.val[j]!))
      (fun p => p.1 = spec.box_dim ∧ p.2 = spec.element_stride) _ _
      (by
        rintro ⟨bd, es, i⟩ ⟨hile, hinv1, hinv2⟩
        dsimp only at hile hinv1 hinv2 ⊢
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop2.body
        split
        · rename_i hlt
          have hilt : i.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
          step as ⟨mul4, hmul4⟩
          step as ⟨off1, hoff1⟩
          step with get_u32_le_of_eq bytes off1 (spec.box_dim.val[i.val]!)
            (by omega) (by intro k hk; simpa [hoff1, hmul4] using hbd_b i.val hilt k hk) as ⟨vb, hvb⟩
          step as ⟨bd', hbd'⟩
          step as ⟨off2, hoff2⟩
          step with get_u32_le_of_eq bytes off2 (spec.element_stride.val[i.val]!)
            (by omega) (by intro k hk; simpa [hoff2, hmul4] using hes_b i.val hilt k hk) as ⟨ve, hve⟩
          step as ⟨es', hes'⟩
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun j hj => ?_, fun j hj => ?_, by omega⟩
          · rw [hbd', array_get!_set bd i vb j (by show i.val < bd.val.length; rw [Std.Array.length_eq]; scalar_tac)]
            split_ifs with hji
            · subst hji; exact hvb
            · exact hinv1 j (by omega)
          · rw [hes', array_get!_set es i ve j (by show i.val < es.val.length; rw [Std.Array.length_eq]; scalar_tac)]
            split_ifs with hji
            · subst hji; exact hve
            · exact hinv2 j (by omega)
        · rename_i hge
          have hi5 : i.val = 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hge; scalar_tac
          simp only [WP.spec_ok]
          constructor
          · apply Std.Array.ext
            have hl1 : bd.val.length = 5 := by rw [Std.Array.length_eq]; rfl
            have hl2 : spec.box_dim.val.length = 5 := by rw [Std.Array.length_eq]; rfl
            apply List.ext_getElem (by omega)
            intro j hj1 hj2
            have := hinv1 j (by omega)
            rw [getElem!_pos bd.val j hj1, getElem!_pos spec.box_dim.val j hj2] at this
            exact this
          · apply Std.Array.ext
            have hl1 : es.val.length = 5 := by rw [Std.Array.length_eq]; rfl
            have hl2 : spec.element_stride.val.length = 5 := by rw [Std.Array.length_eq]; rfl
            apply List.ext_getElem (by omega)
            intro j hj1 hj2
            have := hinv2 j (by omega)
            rw [getElem!_pos es.val j hj1, getElem!_pos spec.element_stride.val j hj2] at this
            exact this)
      ⟨by scalar_tac, fun j hj => by dsimp only at hj; scalar_tac, fun j hj => by dsimp only at hj; scalar_tac⟩)
  rintro ⟨bd1, es1⟩ ⟨hbd1, hes1⟩; subst hbd1; subst hes1
  -- trailing 4 enum fields
  step with get_u32_le_of_eq bytes 120#usize (UScalar.cast .U32 (read_discriminant spec.interleave))
    (by scalar_tac) hil_b as ⟨il_c, hil_c⟩
  subst hil_c; rw [interleave_from_code_disc]
  simp only [bind_ok]
  step with get_u32_le_of_eq bytes 124#usize (UScalar.cast .U32 (read_discriminant spec.swizzle))
    (by scalar_tac) hswz_b as ⟨swz_c, hswz_c⟩
  subst hswz_c; rw [swizzle_from_code_disc]
  simp only [bind_ok]
  step with get_u32_le_of_eq bytes 128#usize (UScalar.cast .U32 (read_discriminant spec.l2_promotion))
    (by scalar_tac) hl2_b as ⟨l2_c, hl2_c⟩
  subst hl2_c; rw [l2_from_code_disc]
  simp only [bind_ok]
  step with get_u32_le_of_eq bytes 132#usize (UScalar.cast .U32 (read_discriminant spec.oob_fill))
    (by scalar_tac) hoob_b as ⟨oob_c, hoob_c⟩
  subst hoob_c; rw [oob_from_code_disc]
  simp only [bind_ok]
  have hrcast : (UScalar.cast .Usize spec.rank).val = spec.rank.val := cast_u32_usize spec.rank
  -- loop3 and loop4 both return `none` because `spec` is canonical
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop3
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) => 5 - st.2.val)
      (fun st => st.1 = none ∧ spec.rank.val ≤ st.2.val ∧ st.2.val ≤ 5)
      (fun err => err = none) _ _
      (by
        rintro ⟨e, d⟩ ⟨he, hdge, hdle⟩
        dsimp only at he hdge hdle ⊢; subst he
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop3.body
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        split
        · rename_i hlt
          have hdlt : d.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
          obtain ⟨hgd1, hbd1, hes1⟩ := hunused_d d.val hdge hdlt
          step as ⟨vg, hvg⟩
          have hvg1 : vg = 1#u64 := scalar_eq_of_val (by rw [hvg, getElem!_pos spec.global_dim.val d.val (by rw [Std.Array.length_eq]; scalar_tac)] at *; exact hgd1)
          simp only [hvg1, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
          step as ⟨vb, hvb⟩
          have hvb1 : vb = 1#u32 := scalar_eq_of_val (by rw [hvb, getElem!_pos spec.box_dim.val d.val (by rw [Std.Array.length_eq]; scalar_tac)] at *; exact hbd1)
          simp only [hvb1, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
          step as ⟨ve, hve⟩
          have hve1 : ve = 1#u32 := scalar_eq_of_val (by rw [hve, getElem!_pos spec.element_stride.val d.val (by rw [Std.Array.length_eq]; scalar_tac)] at *; exact hes1)
          simp only [hve1, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
          step as ⟨d1, hd1⟩
          exact ⟨by omega, by omega, by omega⟩
        · simp only [WP.spec_ok])
      ⟨rfl, by dsimp only; omega, by dsimp only; omega⟩)
  intro err herr; subst herr
  step as ⟨su, hsu⟩
  unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop4
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) => 4 - st.2.val)
      (fun st => st.1 = none ∧ spec.rank.val - 1 ≤ st.2.val ∧ st.2.val ≤ 4)
      (fun err1 => err1 = none) _ _
      (by
        rintro ⟨e, s⟩ ⟨he, hsge, hsle⟩
        dsimp only at he hsge hsle ⊢; subst he
        unfold rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire_loop4.body
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        have hmr1 : (1#usize).val ≤ rime_ptx.rime_cute.copy.TMA_MAX_RANK.val := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]
        step as ⟨four, hfour⟩
        split
        · rename_i hlt
          have hslt : s.val < 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
          have hgs0 := hunused_s s.val hsge hslt
          step as ⟨vs, hvs⟩
          have hvs0 : vs = 0#u64 := scalar_eq_of_val (by rw [hvs, getElem!_pos spec.global_stride_bytes.val s.val (by rw [Std.Array.length_eq]; scalar_tac)] at *; exact hgs0)
          simp only [hvs0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
          step as ⟨s1, hs1⟩
          exact ⟨by omega, by omega, by omega⟩
        · simp only [WP.spec_ok])
      ⟨rfl, by dsimp only; omega, by dsimp only; omega⟩)
  intro err1 herr1; subst herr1
  simp only [WP.spec_ok]

/-- Top-level `TmaTiledSpec` wire codec roundtrip: for EVERY canonical `TmaTiledSpec`,
`decode_wire (encode_wire spec) = Ok spec`. -/
theorem tma_wire_roundtrip (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) (hcan : CanonicalTmaSpec spec) :
    rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire spec ⦃ wire =>
      rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire (Array.to_slice wire) ⦃ r => r = .Ok spec ⦄ ⦄ := by
  step with tma_encode_wire_spec spec as ⟨wire, hwire⟩
  exact tma_decode_wire_of_matches spec (Array.to_slice wire) hcan hwire

private def indexLo (i : Std.U16) : Std.U8 := (u16LeBytes i)[0]!
private def indexHi (i : Std.U16) : Std.U8 := (u16LeBytes i)[1]!

private theorem index_bytes (i : Std.U16) :
    (core.num.U16.to_le_bytes i).val = [indexLo i, indexHi i] := by
  have hl := u16LeBytes_length i
  unfold indexLo indexHi
  change u16LeBytes i = _
  rcases hx : u16LeBytes i with _ | ⟨_, _ | ⟨_, _ | _⟩⟩ <;> simp [hx] at hl ⊢

private theorem push_index_spec (out : alloc.vec.Vec Std.U8) (idx : Std.U16)
    (h : out.length + 2 ≤ Usize.max) :
    codegen.tma.push_index out idx ⦃ out' =>
      out'.val = out.val ++ [indexLo idx, indexHi idx] ⦄ := by
  unfold codegen.tma.push_index
  simp only [lift, bind_ok]
  step as ⟨lo, hlo⟩
  step as ⟨mid, hmid⟩
  have hm : mid.length = out.length + 1 := by simp [alloc.vec.Vec.length, hmid]
  step as ⟨hi, hhi⟩
  step as ⟨last, hlast⟩
  simp [index_bytes] at hlo hhi
  simp [hlast, hmid, hlo, hhi, List.append_assoc]

private theorem read_index_spec (bytes : Slice Std.U8) (p : Std.Usize)
    (h : p.val + 2 ≤ bytes.length) :
    codegen.tma.read_index bytes p ⦃ idx =>
      idx = core.num.U16.from_le_bytes
        (Array.make 2#usize [bytes.val[p.val]!, bytes.val[p.val + 1]!]) ⦄ := by
  unfold codegen.tma.read_index
  step as ⟨lo, hlo⟩
  step as ⟨next, hn⟩
  step as ⟨hi, hhi⟩
  have hlen : bytes.val.length = bytes.length := rfl
  simp only [lift, bind_ok, WP.spec_ok, hlo, hhi, hn,
    getElem!_pos bytes.val p.val (by omega), getElem!_pos bytes.val (p.val + 1) (by omega)]

private theorem read_index_exact (bytes : Slice Std.U8) (p : Std.Usize) (idx : Std.U16)
    (h : p.val + 2 ≤ bytes.length)
    (lo : bytes.val[p.val]! = indexLo idx) (hi : bytes.val[p.val+1]! = indexHi idx) :
    codegen.tma.read_index bytes p ⦃ got => got = idx ⦄ := by
  apply WP.spec_mono (read_index_spec bytes p h)
  intro got eq
  have harr : Array.make 2#usize [indexLo idx, indexHi idx] = core.num.U16.to_le_bytes idx := by
    apply Std.Array.ext
    simp [Std.Array.make_val, index_bytes]
  rw [eq, lo, hi, harr, from_le_bytes_u16]

/-- Wire byte length of a single `KernelParamBinding`. -/
def bindingWireLen : codegen.tma.KernelParamBinding → ℕ
  | .DeviceArg _ => 3
  | .DeviceRet _ => 3
  | .TmaInput _ _ => 139
  | .TmaOutput _ _ => 139
  | .ScalarU32 _ => 5
  | .ScalarU64 _ => 9
  | .ScalarF32Bits _ => 5
  | .ScalarF64Bits _ => 9
  | .Scratch _ => 3

/-- Total wire byte length of a `KernelParamBinding` list (2-byte count header + payloads). -/
def bindingsWireLen (bs : List codegen.tma.KernelParamBinding) : ℕ :=
  2 + (bs.map bindingWireLen).sum

/-- `encode_param_bindings` never panics when the encoded payload fits in `Usize.max`, rejects
slices with `> 65535` bindings, and writes exact length `bindingsWireLen bindings.val`. -/
theorem encode_param_bindings_spec (bindings : Slice codegen.tma.KernelParamBinding)
    (hfit : bindingsWireLen bindings.val ≤ Usize.max) :
    codegen.tma.encode_param_bindings bindings ⦃ r =>
      match r with
      | .Err (.TooManyBindings n) => bindings.length > 65535 ∧ n = Slice.len bindings
      | .Err _ => False
      | .Ok out => bindings.length ≤ 65535 ∧ out.length = bindingsWireLen bindings.val ⦄ := by
  unfold codegen.tma.encode_param_bindings
  dsimp only
  simp only [lift, bind_ok]
  have hu16m : (UScalar.cast .Usize core.num.U16.MAX).val = 65535 := by
    have h1 : (core.num.U16.MAX).val = 65535 := by decide
    have h2 : (core.num.U16.MAX).val ≤ Usize.max :=
      le_trans (by omega) (le_trans (by rw [U32.max_eq]; decide : 65535 ≤ U32.max) u32_le_usize)
    rw [cast_usize_val _ h2, h1]
  split
  · rename_i hgt
    rw [WP.spec_ok]
    refine ⟨?_, rfl⟩
    have : (Slice.len bindings).val > (UScalar.cast .Usize core.num.U16.MAX).val := by scalar_tac
    simp only [Slice.len, Slice.length] at this ⊢; scalar_tac
  · rename_i hle
    have hblen : bindings.length ≤ 65535 := by
      have : (Slice.len bindings).val ≤ (UScalar.cast .Usize core.num.U16.MAX).val := by scalar_tac
      simp only [Slice.len, Slice.length] at this ⊢; scalar_tac
    have hsum_part : ∀ (k : ℕ), k ≤ bindings.length →
        2 + ((bindings.val.take k).map bindingWireLen).sum ≤ bindingsWireLen bindings.val := by
      intro k hk
      unfold bindingsWireLen
      have hsplit : bindings.val = bindings.val.take k ++ bindings.val.drop k := (List.take_append_drop k _).symm
      conv_rhs => rw [hsplit, List.map_append, List.sum_append]
      omega
    step*
    unfold codegen.tma.encode_param_bindings_loop
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => bindings.length - st.2.val)
        (fun st => st.2.val ≤ bindings.length ∧
          st.1.length = 2 + ((bindings.val.take st.2.val).map bindingWireLen).sum)
        (fun out2 => out2.length = bindingsWireLen bindings.val) _ _
        (by
          rintro ⟨out, i⟩ ⟨hile, hol⟩
          dsimp only at hile hol ⊢
          unfold codegen.tma.encode_param_bindings_loop.body
          dsimp only
          split
          · rename_i hlt
            have hilt : i.val < bindings.length := by simpa [Slice.len, Slice.length] using hlt
            step as ⟨b, hb⟩
            have hstep_sum :
                2 + ((bindings.val.take (i.val + 1)).map bindingWireLen).sum =
                out.length + bindingWireLen b := by
              rw [hol, List.take_succ_eq_append_getElem hilt, List.map_append, List.sum_append,
                List.map_singleton, List.sum_singleton, hb]; omega
            have hnext_fit : out.length + bindingWireLen b ≤ Usize.max := by
              have := hsum_part (i.val + 1) (by omega); omega
            -- Prove `encode_one_param_binding` increases length by `bindingWireLen b`.
            have hone : codegen.tma.encode_one_param_binding b out ⦃ out1 =>
                out1.length = out.length + bindingWireLen b ⦄ := by
              unfold codegen.tma.encode_one_param_binding
              cases b with
              | DeviceArg idx =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have hl : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
                simp [alloc.vec.Vec.length, ho2, ho1]
              | DeviceRet idx =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have hl : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
                simp [alloc.vec.Vec.length, ho2, ho1]
              | Scratch idx =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have hl : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
                simp [alloc.vec.Vec.length, ho2, ho1]
              | ScalarU32 v =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                simp only [lift, bind_ok]
                step as ⟨b0, _⟩; step as ⟨o2, ho2⟩
                have ho2_l : o2.length = out.length + 2 := by simp [alloc.vec.Vec.length, ho2, ho1]
                step as ⟨b1, _⟩; step as ⟨o3, ho3⟩
                have ho3_l : o3.length = out.length + 3 := by simp [alloc.vec.Vec.length, ho3, ho2, ho1]
                step as ⟨b2, _⟩; step as ⟨o4, ho4⟩
                have ho4_l : o4.length = out.length + 4 := by simp [alloc.vec.Vec.length, ho4, ho3, ho2, ho1]
                step as ⟨b3, _⟩; step as ⟨o5, ho5⟩
                simp [alloc.vec.Vec.length, ho5, ho4, ho3, ho2, ho1]
              | ScalarF32Bits v =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                simp only [lift, bind_ok]
                step as ⟨b0, _⟩; step as ⟨o2, ho2⟩
                have ho2_l : o2.length = out.length + 2 := by simp [alloc.vec.Vec.length, ho2, ho1]
                step as ⟨b1, _⟩; step as ⟨o3, ho3⟩
                have ho3_l : o3.length = out.length + 3 := by simp [alloc.vec.Vec.length, ho3, ho2, ho1]
                step as ⟨b2, _⟩; step as ⟨o4, ho4⟩
                have ho4_l : o4.length = out.length + 4 := by simp [alloc.vec.Vec.length, ho4, ho3, ho2, ho1]
                step as ⟨b3, _⟩; step as ⟨o5, ho5⟩
                simp [alloc.vec.Vec.length, ho5, ho4, ho3, ho2, ho1]
              | ScalarU64 v =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                simp only [lift, bind_ok]
                unfold codegen.tma.encode_one_param_binding_loop2
                apply loop.spec_decr_nat
                  (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 8 - st.2.val)
                  (fun st => st.2.val ≤ 8 ∧ st.1.length = out.length + 1 + st.2.val)
                · rintro ⟨oo, k⟩ ⟨hkle, hool⟩
                  dsimp only at hkle hool ⊢
                  unfold codegen.tma.encode_one_param_binding_loop2.body
                  split
                  · have hklt : k.val < 8 := by scalar_tac
                    step as ⟨x, _⟩
                    step as ⟨oo1, hoo1⟩
                    step as ⟨k1, hk1⟩
                    have hool' : oo.val.length = out.length + 1 + k.val := by simpa [alloc.vec.Vec.length] using hool
                    exact ⟨by omega, by simp [alloc.vec.Vec.length, hoo1, hool']; omega, by omega⟩
                  · have hk8 : k.val = 8 := by scalar_tac
                    simp only [WP.spec_ok]; omega
                · exact ⟨by scalar_tac, by dsimp only; simp [alloc.vec.Vec.length, ho1]⟩
              | ScalarF64Bits v =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                simp only [lift, bind_ok]
                unfold codegen.tma.encode_one_param_binding_loop3
                apply loop.spec_decr_nat
                  (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 8 - st.2.val)
                  (fun st => st.2.val ≤ 8 ∧ st.1.length = out.length + 1 + st.2.val)
                · rintro ⟨oo, k⟩ ⟨hkle, hool⟩
                  dsimp only at hkle hool ⊢
                  unfold codegen.tma.encode_one_param_binding_loop3.body
                  split
                  · have hklt : k.val < 8 := by scalar_tac
                    step as ⟨x, _⟩
                    step as ⟨oo1, hoo1⟩
                    step as ⟨k1, hk1⟩
                    have hool' : oo.val.length = out.length + 1 + k.val := by simpa [alloc.vec.Vec.length] using hool
                    exact ⟨by omega, by simp [alloc.vec.Vec.length, hoo1, hool']; omega, by omega⟩
                  · have hk8 : k.val = 8 := by scalar_tac
                    simp only [WP.spec_ok]; omega
                · exact ⟨by scalar_tac, by dsimp only; simp [alloc.vec.Vec.length, ho1]⟩
              | TmaInput idx spec =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have hl : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
                step with tma_encode_wire_spec spec as ⟨wire, _⟩
                unfold codegen.tma.encode_one_param_binding_loop0
                apply loop.spec_decr_nat
                  (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 136 - st.2.val)
                  (fun st => st.2.val ≤ 136 ∧ st.1.length = out.length + 3 + st.2.val)
                · rintro ⟨oo, k⟩ ⟨hkle, hool⟩
                  dsimp only at hkle hool ⊢
                  unfold codegen.tma.encode_one_param_binding_loop0.body
                  split
                  · have hklt : k.val < 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
                    step as ⟨x, _⟩
                    step as ⟨oo1, hoo1⟩
                    step as ⟨k1, hk1⟩
                    have hool' : oo.val.length = out.length + 3 + k.val := by simpa [alloc.vec.Vec.length] using hool
                    exact ⟨by omega, by simp [alloc.vec.Vec.length, hoo1, hool']; omega, by omega⟩
                  · have hk136 : k.val = 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
                    simp only [WP.spec_ok]; omega
                · exact ⟨by scalar_tac, by dsimp only; simp [alloc.vec.Vec.length, ho2, ho1]⟩
              | TmaOutput idx spec =>
                simp only [bindingWireLen] at hnext_fit ⊢
                step as ⟨o1, ho1⟩
                have hl : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
                step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
                step with tma_encode_wire_spec spec as ⟨wire, _⟩
                unfold codegen.tma.encode_one_param_binding_loop1
                apply loop.spec_decr_nat
                  (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 136 - st.2.val)
                  (fun st => st.2.val ≤ 136 ∧ st.1.length = out.length + 3 + st.2.val)
                · rintro ⟨oo, k⟩ ⟨hkle, hool⟩
                  dsimp only at hkle hool ⊢
                  unfold codegen.tma.encode_one_param_binding_loop1.body
                  split
                  · have hklt : k.val < 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
                    step as ⟨x, _⟩
                    step as ⟨oo1, hoo1⟩
                    step as ⟨k1, hk1⟩
                    have hool' : oo.val.length = out.length + 3 + k.val := by simpa [alloc.vec.Vec.length] using hool
                    exact ⟨by omega, by simp [alloc.vec.Vec.length, hoo1, hool']; omega, by omega⟩
                  · have hk136 : k.val = 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
                    simp only [WP.spec_ok]; omega
                · exact ⟨by scalar_tac, by dsimp only; simp [alloc.vec.Vec.length, ho2, ho1]⟩
            step with hone as ⟨out1, hout1⟩
            step as ⟨i1, hi1⟩
            exact ⟨by omega, by rw [hout1, ← hstep_sum, hi1], by omega⟩
          · rename_i hge
            have hi_eq : i.val = bindings.length := by
              have : bindings.length ≤ i.val := by simp [Slice.len] at hge; scalar_tac
              omega
            simp only [WP.spec_ok, hi_eq, List.take_length] at hol ⊢
            exact hol)
        ⟨Nat.zero_le _, by simp [alloc.vec.Vec.length, out1_post, out_post, alloc.vec.Vec.new]⟩)
    intro out2 hout2
    simp only [WP.spec_ok]
    exact ⟨hblen, hout2⟩

/-- `decode_one_param_binding` never panics on any byte slice and cursor position, and whenever it
succeeds it advances `pos` strictly (`pos < next_pos ≤ bytes.length`). -/
@[step]
theorem decode_one_param_binding_spec (bytes : Slice Std.U8) (pos : Std.Usize) :
    codegen.tma.decode_one_param_binding bytes pos ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok (b, next_pos) =>
        next_pos.val = pos.val + bindingWireLen b ∧ next_pos.val ≤ bytes.length ⦄ := by
  unfold codegen.tma.decode_one_param_binding
  dsimp only
  split
  · simp only [WP.spec_ok]
  · rename_i hlt
    have hpos_lt : pos.val < bytes.length := by simp [Slice.len] at hlt; omega
    step as ⟨tag, _⟩
    step as ⟨p, hp⟩
    split
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 2#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 2 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step with read_index_spec bytes p (by omega) as ⟨idx, _⟩
          simp only [WP.spec_ok, bindingWireLen]; omega
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 2#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 2 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step with read_index_spec bytes p (by omega) as ⟨idx, _⟩
          simp only [WP.spec_ok, bindingWireLen]; omega
    · simp only [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, lift, bind_ok]
      step as ⟨sz, hsz⟩
      cases ho : Usize.checked_add p sz with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 138 := by
          have h1 := usize_checked_add_some_tma ho; omega
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step with read_index_spec bytes p (by omega) as ⟨idx, _⟩
          step as ⟨start_u, hstart⟩
          step as ⟨sub, hsub⟩
          step as ⟨dec, _⟩
          cases dec with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry.branch,
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
          | Ok spec =>
            simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
            split <;> simp only [WP.spec_ok, bindingWireLen] <;> omega
    · simp only [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, lift, bind_ok]
      step as ⟨sz, hsz⟩
      cases ho : Usize.checked_add p sz with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 138 := by
          have h1 := usize_checked_add_some_tma ho; omega
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step with read_index_spec bytes p (by omega) as ⟨idx, _⟩
          step as ⟨start_u, hstart⟩
          step as ⟨sub, hsub⟩
          step as ⟨dec, _⟩
          cases dec with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry.branch,
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
          | Ok spec =>
            simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
            split <;> simp only [WP.spec_ok, bindingWireLen] <;> omega
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 4#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 4 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step as ⟨v, _⟩
          split <;> simp only [WP.spec_ok, bindingWireLen] <;> omega
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 4#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 4 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step as ⟨v, _⟩
          split <;> simp only [WP.spec_ok, bindingWireLen] <;> omega
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 8#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 8 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step as ⟨v, _⟩
          split <;> simp only [WP.spec_ok, bindingWireLen] <;> omega
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 8#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 8 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step as ⟨v, _⟩
          split <;> simp only [WP.spec_ok, bindingWireLen] <;> omega
    · simp only [lift, bind_ok]
      cases ho : Usize.checked_add p 2#usize with
      | none => dsimp only; simp only [WP.spec_ok]
      | some end_u =>
        dsimp only
        have hend : end_u.val = p.val + 2 := usize_checked_add_some_tma ho
        split
        · simp only [WP.spec_ok]
        · rename_i hle
          have hend_le : end_u.val ≤ bytes.length := by simp [Slice.len] at hle; omega
          step with read_index_spec bytes p (by omega) as ⟨idx, _⟩
          simp only [WP.spec_ok, bindingWireLen]; omega
    · simp only [WP.spec_ok]

/-- `decode_param_bindings` never panics on ANY byte slice; rejects truncated/trailing inputs,
and every accepted binding vector satisfies `bindingsWireLen out.val = bytes.length` (exact
consumption with zero trailing bytes). -/
theorem decode_param_bindings_spec (bytes : Slice Std.U8) :
    codegen.tma.decode_param_bindings bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok out =>
        bytes.length ≥ 2 ∧
        out.length ≤ 65535 ∧
        bindingsWireLen out.val = bytes.length ⦄ := by
  unfold codegen.tma.decode_param_bindings
  dsimp only
  split
  · simp only [WP.spec_ok]
  · rename_i hge2
    have hlen2 : bytes.length ≥ 2 := by simp only [Slice.len, Slice.length] at hge2 ⊢; scalar_tac
    step as ⟨b0, _⟩
    step as ⟨b1, _⟩
    simp only [lift, bind_ok]
    set cnt16 := core.num.U16.from_le_bytes (Array.make 2#usize [b0, b1])
    have hcnt_le : (UScalar.cast .Usize cnt16).val ≤ 65535 := by
      have h1 : cnt16.val ≤ 65535 := by scalar_tac
      have h2 := cast_usize_val cnt16 (le_trans h1 (le_trans (by rw [U32.max_eq]; decide : 65535 ≤ U32.max) u32_le_usize))
      omega
    unfold codegen.tma.decode_param_bindings_loop
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (st : Std.Usize × alloc.vec.Vec codegen.tma.KernelParamBinding ×
            Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) =>
          (UScalar.cast .Usize cnt16).val - st.2.2.2.val)
        (fun st => st.2.2.2.val ≤ (UScalar.cast .Usize cnt16).val ∧
          st.2.1.length ≤ st.2.2.2.val ∧
          (st.2.2.1 = none → st.1.val = bindingsWireLen st.2.1.val ∧ st.1.val ≤ bytes.length))
        (fun p => p.2.1.length ≤ (UScalar.cast .Usize cnt16).val ∧
          (p.2.2 = none → p.1.val = bindingsWireLen p.2.1.val ∧ p.1.val ≤ bytes.length)) _ _
        (by
          rintro ⟨pos, out, err, i⟩ ⟨hile, hlen_out, hinv⟩
          dsimp only at hile hlen_out hinv ⊢
          unfold codegen.tma.decode_param_bindings_loop.body
          cases err with
          | some e =>
            simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨by omega, (fun h => by cases h)⟩
          | none =>
            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
            split
            · rename_i hlt
              have hilt : i.val < (UScalar.cast .Usize cnt16).val := by scalar_tac
              step as ⟨res, hres⟩
              cases res with
              | Err e =>
                step as ⟨i1, hi1⟩
                exact ⟨by omega, by omega, (fun h => by cases h), by omega⟩
              | Ok pair =>
                rcases pair with ⟨b, next_pos⟩
                have hfit_push : out.length + 1 ≤ Usize.max := by
                  have : 65535 ≤ Usize.max := le_trans (by rw [U32.max_eq]; decide) u32_le_usize
                  omega
                step as ⟨out2, hout2⟩
                step as ⟨i1, hi1⟩
                have hout_len' : out.val.length ≤ i.val := by simpa [alloc.vec.Vec.length] using hlen_out
                refine ⟨by omega, by simp [alloc.vec.Vec.length, hout2]; omega, fun _ => ?_, by omega⟩
                obtain ⟨hpos_eq, _⟩ := hinv rfl
                have hbw : bindingsWireLen out2.val = bindingsWireLen out.val + bindingWireLen b := by
                  simp only [bindingsWireLen, hout2, List.map_append, List.sum_append,
                    List.map_singleton, List.sum_singleton]; omega
                exact ⟨by omega, hres.2⟩
            · simp only [WP.spec_ok]
              exact ⟨by omega, fun _ => hinv rfl⟩)
        ⟨Nat.zero_le _, by simp [alloc.vec.Vec.length, alloc.vec.Vec.new],
          fun _ => ⟨by simp [bindingsWireLen, alloc.vec.Vec.new], by simpa using hlen2⟩⟩)
    rintro ⟨pos, out, err⟩ ⟨hout_le, hinv⟩
    dsimp only at hout_le hinv ⊢
    cases err with
    | some e =>
      show (ok (core.result.Result.Err e)) ⦃ _ ⦄
      simp only [WP.spec_ok]
    | none =>
      show (if (pos != bytes.len) = true then ok _ else ok _) ⦃ _ ⦄
      split
      · simp only [WP.spec_ok]
      · rename_i hne
        have hpeq : pos.val = bytes.length := by simp [Slice.len] at hne; scalar_tac
        obtain ⟨hpos_bw, _⟩ := hinv rfl
        simp only [WP.spec_ok]
        exact ⟨hlen2, by omega, by omega⟩

/-- Canonicality of a `KernelParamBinding`: TMA bindings carry canonical `TmaTiledSpec`s. -/
def CanonicalBinding : codegen.tma.KernelParamBinding → Prop
  | .TmaInput _ spec => CanonicalTmaSpec spec
  | .TmaOutput _ spec => CanonicalTmaSpec spec
  | _ => True

/-- Exact canonical wire byte sequence for one `KernelParamBinding`. -/
def BindingChunkMatches : codegen.tma.KernelParamBinding → List Std.U8 → Prop
  | .DeviceArg idx, c => c = [0#u8, indexLo idx, indexHi idx]
  | .DeviceRet idx, c => c = [1#u8, indexLo idx, indexHi idx]
  | .TmaInput idx spec, c =>
    ∃ wire : Array Std.U8 136#usize,
      TmaWireMatches spec (Array.to_slice wire) ∧ c = 2#u8 :: indexLo idx :: indexHi idx :: wire.val
  | .TmaOutput idx spec, c =>
    ∃ wire : Array Std.U8 136#usize,
      TmaWireMatches spec (Array.to_slice wire) ∧ c = 3#u8 :: indexLo idx :: indexHi idx :: wire.val
  | .ScalarU32 v, c => c = 4#u8 :: u32LeBytes v
  | .ScalarU64 v, c => c = 5#u8 :: u64LeBytes v
  | .ScalarF32Bits v, c => c = 6#u8 :: u32LeBytes v
  | .ScalarF64Bits v, c => c = 7#u8 :: u64LeBytes v
  | .Scratch idx, c => c = [8#u8, indexLo idx, indexHi idx]

private theorem bindingChunkMatches_length {b : codegen.tma.KernelParamBinding} {c : List Std.U8}
    (hm : BindingChunkMatches b c) : c.length = bindingWireLen b := by
  cases b with
  | DeviceArg idx => simp [BindingChunkMatches, bindingWireLen] at hm ⊢; rw [hm]; rfl
  | DeviceRet idx => simp [BindingChunkMatches, bindingWireLen] at hm ⊢; rw [hm]; rfl
  | TmaInput idx spec =>
    rcases hm with ⟨wire, _, rfl⟩
    simp [bindingWireLen]
  | TmaOutput idx spec =>
    rcases hm with ⟨wire, _, rfl⟩
    simp [bindingWireLen]
  | ScalarU32 v =>
    simp [BindingChunkMatches, bindingWireLen] at hm ⊢
    rw [hm, List.length_cons, u32LeBytes_length]
  | ScalarU64 v =>
    simp [BindingChunkMatches, bindingWireLen] at hm ⊢
    rw [hm, List.length_cons, u64LeBytes_length]
  | ScalarF32Bits v =>
    simp [BindingChunkMatches, bindingWireLen] at hm ⊢
    rw [hm, List.length_cons, u32LeBytes_length]
  | ScalarF64Bits v =>
    simp [BindingChunkMatches, bindingWireLen] at hm ⊢
    rw [hm, List.length_cons, u64LeBytes_length]
  | Scratch idx => simp [BindingChunkMatches, bindingWireLen] at hm ⊢; rw [hm]; rfl

/-- Exact concatenation of encoded binding chunks for a list of bindings. -/
def BindingsPayloadMatches : List codegen.tma.KernelParamBinding → List Std.U8 → Prop
  | [], payload => payload = []
  | b :: rest, payload =>
    ∃ chunk tail, payload = chunk ++ tail ∧ BindingChunkMatches b chunk ∧ BindingsPayloadMatches rest tail

private theorem bindingsPayloadMatches_append
    {bs : List codegen.tma.KernelParamBinding} {p : List Std.U8}
    (hp : BindingsPayloadMatches bs p)
    {b : codegen.tma.KernelParamBinding} {c : List Std.U8}
    (hc : BindingChunkMatches b c) :
    BindingsPayloadMatches (bs ++ [b]) (p ++ c) := by
  induction bs generalizing p with
  | nil =>
    simp only [BindingsPayloadMatches, List.nil_append] at hp ⊢
    subst hp
    exact ⟨c, [], by simp, hc, rfl⟩
  | cons b0 rest ih =>
    rcases hp with ⟨ch, tl, rfl, hch, htl⟩
    exact ⟨ch, tl ++ c, by simp [List.append_assoc], hch, ih htl⟩

private theorem bindingsPayloadMatches_length
    {bs : List codegen.tma.KernelParamBinding} {p : List Std.U8}
    (hp : BindingsPayloadMatches bs p) :
    p.length = (bs.map bindingWireLen).sum := by
  induction bs generalizing p with
  | nil => simp [BindingsPayloadMatches] at hp; rw [hp]; rfl
  | cons b rest ih =>
    rcases hp with ⟨ch, tl, rfl, hch, htl⟩
    simp [List.length_append, bindingChunkMatches_length hch, ih htl]

private theorem list_drop_append_left {α : Type} (xs ys : List α) :
    (xs ++ ys).drop xs.length = ys := by
  simp

private theorem list_slice_drop_take {α : Type} (xs : List α) (a b : ℕ) (_h : a ≤ b) :
    xs.slice a b = (xs.drop a).take (b - a) := by
  simp [List.slice, List.take_drop]

private theorem encode_one_param_binding_exact
    (b : codegen.tma.KernelParamBinding) (out : alloc.vec.Vec Std.U8)
    (hfit : out.length + bindingWireLen b ≤ Usize.max) :
    codegen.tma.encode_one_param_binding b out ⦃ out1 =>
      ∃ chunk, out1.val = out.val ++ chunk ∧ BindingChunkMatches b chunk ⦄ := by
  unfold codegen.tma.encode_one_param_binding
  cases b with
  | DeviceArg idx =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
    refine ⟨[0#u8, indexLo idx, indexHi idx], ?_, rfl⟩
    simp [ho2, ho1, codegen.tma.BIND_TAG_DEVICE_ARG, List.append_assoc]
  | DeviceRet idx =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
    refine ⟨[1#u8, indexLo idx, indexHi idx], ?_, rfl⟩
    simp [ho2, ho1, codegen.tma.BIND_TAG_DEVICE_RET, List.append_assoc]
  | Scratch idx =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
    refine ⟨[8#u8, indexLo idx, indexHi idx], ?_, rfl⟩
    simp [ho2, ho1, codegen.tma.BIND_TAG_SCRATCH, List.append_assoc]
  | ScalarU32 v =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    simp only [lift, bind_ok]
    step as ⟨b0, hb0⟩; step as ⟨o2, ho2⟩
    have ho2_l : o2.length = out.length + 2 := by simp [alloc.vec.Vec.length, ho2, ho1]
    step as ⟨b1, hb1⟩; step as ⟨o3, ho3⟩
    have ho3_l : o3.length = out.length + 3 := by simp [alloc.vec.Vec.length, ho3, ho2, ho1]
    step as ⟨b2, hb2⟩; step as ⟨o4, ho4⟩
    have ho4_l : o4.length = out.length + 4 := by simp [alloc.vec.Vec.length, ho4, ho3, ho2, ho1]
    step as ⟨b3, hb3⟩; step as ⟨o5, ho5⟩
    have h4 : (core.num.U32.to_le_bytes v).val = [b0, b1, b2, b3] := by
      have hl : (core.num.U32.to_le_bytes v).val.length = 4 := u32LeBytes_length v
      rcases hxs : (core.num.U32.to_le_bytes v).val with _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | _⟩⟩⟩⟩ <;>
        simp [hxs] at hl hb0 hb1 hb2 hb3 ⊢
      exact ⟨hb0.symm, hb1.symm, hb2.symm, hb3.symm⟩
    refine ⟨4#u8 :: u32LeBytes v, ?_, rfl⟩
    simp [ho5, ho4, ho3, ho2, ho1, u32LeBytes, h4, codegen.tma.BIND_TAG_SCALAR_U32, List.append_assoc]
  | ScalarF32Bits v =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    simp only [lift, bind_ok]
    step as ⟨b0, hb0⟩; step as ⟨o2, ho2⟩
    have ho2_l : o2.length = out.length + 2 := by simp [alloc.vec.Vec.length, ho2, ho1]
    step as ⟨b1, hb1⟩; step as ⟨o3, ho3⟩
    have ho3_l : o3.length = out.length + 3 := by simp [alloc.vec.Vec.length, ho3, ho2, ho1]
    step as ⟨b2, hb2⟩; step as ⟨o4, ho4⟩
    have ho4_l : o4.length = out.length + 4 := by simp [alloc.vec.Vec.length, ho4, ho3, ho2, ho1]
    step as ⟨b3, hb3⟩; step as ⟨o5, ho5⟩
    have h4 : (core.num.U32.to_le_bytes v).val = [b0, b1, b2, b3] := by
      have hl : (core.num.U32.to_le_bytes v).val.length = 4 := u32LeBytes_length v
      rcases hxs : (core.num.U32.to_le_bytes v).val with _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, _ | ⟨x3, _ | _⟩⟩⟩⟩ <;>
        simp [hxs] at hl hb0 hb1 hb2 hb3 ⊢
      exact ⟨hb0.symm, hb1.symm, hb2.symm, hb3.symm⟩
    refine ⟨6#u8 :: u32LeBytes v, ?_, rfl⟩
    simp [ho5, ho4, ho3, ho2, ho1, u32LeBytes, h4, codegen.tma.BIND_TAG_SCALAR_F32, List.append_assoc]
  | ScalarU64 v =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    simp only [lift, bind_ok]
    unfold codegen.tma.encode_one_param_binding_loop2
    apply WP.spec_mono
      (loop.spec_decr_nat
        (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 8 - st.2.val)
        (fun st => st.2.val ≤ 8 ∧ st.1.val = out.val ++ [5#u8] ++ (u64LeBytes v).take st.2.val)
        (fun oo => oo.val = out.val ++ (5#u8 :: u64LeBytes v)) _ _
        (by
          rintro ⟨oo, k⟩ ⟨hkle, hval⟩
          dsimp only at hkle hval ⊢
          unfold codegen.tma.encode_one_param_binding_loop2.body
          have hool : oo.length = out.length + 1 + k.val := by
            simp only [alloc.vec.Vec.length, hval, List.length_append, List.length_singleton,
              List.length_take, u64LeBytes_length]; omega
          split
          · have hklt : k.val < 8 := by scalar_tac
            step as ⟨x, hx⟩
            step as ⟨oo1, hoo1⟩
            step as ⟨k1, hk1⟩
            refine ⟨by omega, ?_, by omega⟩
            rw [hoo1, hval, hk1]
            have htk : (u64LeBytes v).take (k.val + 1) = (u64LeBytes v).take k.val ++ [x] := by
              have hlen : k.val < (u64LeBytes v).length := by rw [u64LeBytes_length]; omega
              rw [List.take_succ_eq_append_getElem hlen]; congr 2
              simpa [u64LeBytes] using hx.symm
            rw [htk]; simp [List.append_assoc]
          · have hk8 : k.val = 8 := by scalar_tac
            simp only [WP.spec_ok]
            rw [hval, hk8, show (u64LeBytes v).take 8 = u64LeBytes v by
              rw [List.take_of_length_le (by rw [u64LeBytes_length])]]
            simp [List.append_assoc])
        ⟨by scalar_tac, by simp [ho1, codegen.tma.BIND_TAG_SCALAR_U64]⟩)
    intro oo hoo
    exact ⟨5#u8 :: u64LeBytes v, hoo, rfl⟩
  | ScalarF64Bits v =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    simp only [lift, bind_ok]
    unfold codegen.tma.encode_one_param_binding_loop3
    apply WP.spec_mono
      (loop.spec_decr_nat
        (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 8 - st.2.val)
        (fun st => st.2.val ≤ 8 ∧ st.1.val = out.val ++ [7#u8] ++ (u64LeBytes v).take st.2.val)
        (fun oo => oo.val = out.val ++ (7#u8 :: u64LeBytes v)) _ _
        (by
          rintro ⟨oo, k⟩ ⟨hkle, hval⟩
          dsimp only at hkle hval ⊢
          unfold codegen.tma.encode_one_param_binding_loop3.body
          have hool : oo.length = out.length + 1 + k.val := by
            simp only [alloc.vec.Vec.length, hval, List.length_append, List.length_singleton,
              List.length_take, u64LeBytes_length]; omega
          split
          · have hklt : k.val < 8 := by scalar_tac
            step as ⟨x, hx⟩
            step as ⟨oo1, hoo1⟩
            step as ⟨k1, hk1⟩
            refine ⟨by omega, ?_, by omega⟩
            rw [hoo1, hval, hk1]
            have htk : (u64LeBytes v).take (k.val + 1) = (u64LeBytes v).take k.val ++ [x] := by
              have hlen : k.val < (u64LeBytes v).length := by rw [u64LeBytes_length]; omega
              rw [List.take_succ_eq_append_getElem hlen]; congr 2
              simpa [u64LeBytes] using hx.symm
            rw [htk]; simp [List.append_assoc]
          · have hk8 : k.val = 8 := by scalar_tac
            simp only [WP.spec_ok]
            rw [hval, hk8, show (u64LeBytes v).take 8 = u64LeBytes v by
              rw [List.take_of_length_le (by rw [u64LeBytes_length])]]
            simp [List.append_assoc])
        ⟨by scalar_tac, by simp [ho1, codegen.tma.BIND_TAG_SCALAR_F64]⟩)
    intro oo hoo
    exact ⟨7#u8 :: u64LeBytes v, hoo, rfl⟩
  | TmaInput idx spec =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
    have ho2_l : o2.length = out.length + 3 := by simp [alloc.vec.Vec.length, ho2, ho1]
    step with tma_encode_wire_spec spec as ⟨wire, hwire⟩
    unfold codegen.tma.encode_one_param_binding_loop0
    apply WP.spec_mono
      (loop.spec_decr_nat
        (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 136 - st.2.val)
        (fun st => st.2.val ≤ 136 ∧ st.1.val = out.val ++ [2#u8, indexLo idx, indexHi idx] ++ wire.val.take st.2.val)
        (fun oo => oo.val = out.val ++ (2#u8 :: indexLo idx :: indexHi idx :: wire.val)) _ _
        (by
          rintro ⟨oo, k⟩ ⟨hkle, hval⟩
          dsimp only at hkle hval ⊢
          unfold codegen.tma.encode_one_param_binding_loop0.body
          have h136 : (136#usize).val = 136 := by scalar_tac
          have hool : oo.length = out.length + 3 + k.val := by
            simp only [alloc.vec.Vec.length, hval, List.length_append, List.length_cons,
              List.length_nil, List.length_take, Std.Array.length_eq, h136]; omega
          split
          · have hklt : k.val < 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
            have hool_fit : oo.length + 1 ≤ Usize.max := by omega
            have hk_fit : k.val + 1 ≤ Usize.max := by
              have : 136 ≤ Usize.max := le_trans (by rw [U32.max_eq]; decide) u32_le_usize
              omega
            step as ⟨x, hx⟩
            step as ⟨oo1, hoo1⟩
            step as ⟨k1, hk1⟩
            refine ⟨by omega, ?_, by omega⟩
            rw [hoo1, hval, hk1]
            have htk : wire.val.take (k.val + 1) = wire.val.take k.val ++ [x] := by
              have hlen : k.val < wire.val.length := by rw [Std.Array.length_eq, h136]; omega
              rw [List.take_succ_eq_append_getElem hlen]; congr 2; exact hx.symm
            rw [htk]; simp [List.append_assoc]
          · have hk136 : k.val = 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
            simp only [WP.spec_ok]
            rw [hval, hk136, show wire.val.take 136 = wire.val by
              rw [List.take_of_length_le (by rw [Std.Array.length_eq, h136])]]
            simp [List.append_assoc])
        ⟨by scalar_tac, by simp [ho2, ho1, codegen.tma.BIND_TAG_TMA_INPUT, List.append_assoc]⟩)
    intro oo hoo
    exact ⟨2#u8 :: indexLo idx :: indexHi idx :: wire.val, hoo, ⟨wire, hwire, rfl⟩⟩
  | TmaOutput idx spec =>
    simp only [bindingWireLen] at hfit
    step as ⟨o1, ho1⟩
    have ho1_l : o1.length = out.length + 1 := by simp [alloc.vec.Vec.length, ho1]
    step with push_index_spec o1 idx (by omega) as ⟨o2, ho2⟩
    have ho2_l : o2.length = out.length + 3 := by simp [alloc.vec.Vec.length, ho2, ho1]
    step with tma_encode_wire_spec spec as ⟨wire, hwire⟩
    unfold codegen.tma.encode_one_param_binding_loop1
    apply WP.spec_mono
      (loop.spec_decr_nat
        (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => 136 - st.2.val)
        (fun st => st.2.val ≤ 136 ∧ st.1.val = out.val ++ [3#u8, indexLo idx, indexHi idx] ++ wire.val.take st.2.val)
        (fun oo => oo.val = out.val ++ (3#u8 :: indexLo idx :: indexHi idx :: wire.val)) _ _
        (by
          rintro ⟨oo, k⟩ ⟨hkle, hval⟩
          dsimp only at hkle hval ⊢
          unfold codegen.tma.encode_one_param_binding_loop1.body
          have h136 : (136#usize).val = 136 := by scalar_tac
          have hool : oo.length = out.length + 3 + k.val := by
            simp only [alloc.vec.Vec.length, hval, List.length_append, List.length_cons,
              List.length_nil, List.length_take, Std.Array.length_eq, h136]; omega
          split
          · have hklt : k.val < 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
            have hool_fit : oo.length + 1 ≤ Usize.max := by omega
            have hk_fit : k.val + 1 ≤ Usize.max := by
              have : 136 ≤ Usize.max := le_trans (by rw [U32.max_eq]; decide) u32_le_usize
              omega
            step as ⟨x, hx⟩
            step as ⟨oo1, hoo1⟩
            step as ⟨k1, hk1⟩
            refine ⟨by omega, ?_, by omega⟩
            rw [hoo1, hval, hk1]
            have htk : wire.val.take (k.val + 1) = wire.val.take k.val ++ [x] := by
              have hlen : k.val < wire.val.length := by rw [Std.Array.length_eq, h136]; omega
              rw [List.take_succ_eq_append_getElem hlen]; congr 2; exact hx.symm
            rw [htk]; simp [List.append_assoc]
          · have hk136 : k.val = 136 := by simp [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES] at *; scalar_tac
            simp only [WP.spec_ok]
            rw [hval, hk136, show wire.val.take 136 = wire.val by
              rw [List.take_of_length_le (by rw [Std.Array.length_eq, h136])]]
            simp [List.append_assoc])
        ⟨by scalar_tac, by simp [ho2, ho1, codegen.tma.BIND_TAG_TMA_OUTPUT, List.append_assoc]⟩)
    intro oo hoo
    exact ⟨3#u8 :: indexLo idx :: indexHi idx :: wire.val, hoo, ⟨wire, hwire, rfl⟩⟩

private theorem decode_one_param_binding_exact
    (bytes : Slice Std.U8) (pos : Std.Usize)
    (b : codegen.tma.KernelParamBinding) (chunk tail : List Std.U8)
    (hcan : CanonicalBinding b)
    (hdrop : bytes.val.drop pos.val = chunk ++ tail)
    (hmatch : BindingChunkMatches b chunk) :
    codegen.tma.decode_one_param_binding bytes pos ⦃ r =>
      ∃ next_pos, r = .Ok (b, next_pos) ∧ next_pos.val = pos.val + bindingWireLen b ∧
        bytes.val.drop next_pos.val = tail ⦄ := by
  have hbl : bytes.val.length = bytes.length := rfl
  have hclen : chunk.length = bindingWireLen b := bindingChunkMatches_length hmatch
  have hpos_add : pos.val + bindingWireLen b ≤ bytes.length := by
    have hdlen : (bytes.val.drop pos.val).length = bytes.length - pos.val := by
      rw [List.length_drop, hbl]
    have hctlen : (bytes.val.drop pos.val).length = chunk.length + tail.length := by
      rw [hdrop, List.length_append]
    have hgt0 : 0 < bindingWireLen b := by cases b <;> simp [bindingWireLen]
    omega
  have hpos_lt : pos.val < bytes.length := by
    have hgt0 : 0 < bindingWireLen b := by cases b <;> simp [bindingWireLen]
    omega
  have hget : ∀ k < chunk.length, bytes.val[pos.val + k]! = chunk[k]! := by
    intro k hk
    have h1 : (bytes.val.drop pos.val)[k]! = (chunk ++ tail)[k]! := congrArg (·[k]!) hdrop
    rw [getElem!_pos (bytes.val.drop pos.val) k (by rw [List.length_drop, hbl]; omega),
        List.getElem_drop,
        ← getElem!_pos bytes.val (pos.val + k) (by rw [hbl]; omega)] at h1
    rw [h1, getElem!_pos (chunk ++ tail) k (by simp; omega), List.getElem_append_left hk,
        ← getElem!_pos chunk k hk]
  unfold codegen.tma.decode_one_param_binding
  dsimp only
  have hnlt : ¬ pos ≥ Slice.len bytes := by simp [Slice.len]; omega
  simp only [hnlt, ↓reduceIte]
  step as ⟨tag, htag⟩
  step as ⟨p, hp⟩
  have htag_eq : tag = chunk[0]! := by
    have h0 := hget 0 (by cases b <;> simp [bindingWireLen] at hclen ⊢ <;> omega)
    simpa [getElem!_pos bytes.val pos.val (by rw [hbl]; exact hpos_lt), htag] using h0
  cases b with
  | DeviceArg idx =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag0 : tag = 0#u8 := by simpa using htag_eq
    rw [htag0]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 2#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 3 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with read_index_exact bytes p idx (by simp [bindingWireLen] at hpos_add; omega)
      (by simpa [hp] using hget 1 (by simp))
      (by simpa [hp, Nat.add_assoc] using hget 2 (by simp)) as ⟨idx_r, hidx_eq⟩
    simp only [hidx_eq, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]; rfl
  | DeviceRet idx =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag1 : tag = 1#u8 := by simpa using htag_eq
    rw [htag1]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 2#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 3 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with read_index_exact bytes p idx (by simp [bindingWireLen] at hpos_add; omega)
      (by simpa [hp] using hget 1 (by simp))
      (by simpa [hp, Nat.add_assoc] using hget 2 (by simp)) as ⟨idx_r, hidx_eq⟩
    simp only [hidx_eq, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]; rfl
  | Scratch idx =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag8 : tag = 8#u8 := by simpa using htag_eq
    rw [htag8]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 2#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 3 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with read_index_exact bytes p idx (by simp [bindingWireLen] at hpos_add; omega)
      (by simpa [hp] using hget 1 (by simp))
      (by simpa [hp, Nat.add_assoc] using hget 2 (by simp)) as ⟨idx_r, hidx_eq⟩
    simp only [hidx_eq, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]; rfl
  | TmaInput idx spec =>
    rcases hmatch with ⟨wire, hwire, rfl⟩
    have htag2 : tag = 2#u8 := by simpa using htag_eq
    rw [htag2]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    have hsz_fit : 2 + 136 ≤ Usize.max :=
      le_trans (by decide) (le_trans (by rw [U32.max_eq]; decide : 138 ≤ U32.max) u32_le_usize)
    simp only [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, lift, bind_ok]
    step as ⟨sz, hsz⟩
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := sz) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 139 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    have hp_lt' : p.val < bytes.length := by simp [bindingWireLen] at hpos_add; omega
    step with read_index_exact bytes p idx (by simp [bindingWireLen] at hpos_add; omega)
      (by simpa [hp] using hget 1 (by simp))
      (by simpa [hp, Nat.add_assoc] using hget 2 (by simp)) as ⟨idx_r, hidx_eq⟩
    step as ⟨start_u, hstart_u⟩
    step as ⟨sub, hsub⟩
    have hsub_val : sub.val = wire.val := by
      rw [hsub, list_slice_drop_take _ _ _ (by omega)]
      have hs2 : start_u.val = pos.val + 3 := by omega
      have hd2 : bytes.val.drop start_u.val = wire.val ++ tail := by
        rw [hs2, ← List.drop_drop, hdrop]; rfl
      rw [hd2, show end_u.val - start_u.val = wire.val.length by rw [Std.Array.length_eq]; scalar_tac]
      exact List.take_left
    have hsub_m : TmaWireMatches spec sub := by
      have hts : (Array.to_slice wire).val = wire.val := by simp [Std.Array.to_slice]
      have hlen_s : sub.length = (Array.to_slice wire).length := by
        simp only [Slice.length, hsub_val, hts]
      have hget_s : ∀ k, get! sub k = get! (Array.to_slice wire) k := by
        intro k; simp only [get!, hsub_val, hts]
      simpa only [TmaWireMatches, hlen_s, hget_s] using hwire
    step with tma_decode_wire_of_matches spec sub hcan hsub_m as ⟨rdec, hrdec⟩
    subst hrdec
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, codegen.tma.BIND_TAG_TMA_INPUT,
      ↓reduceIte, WP.spec_ok]
    refine ⟨end_u, by rw [hidx_eq], by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]
    simp
  | TmaOutput idx spec =>
    rcases hmatch with ⟨wire, hwire, rfl⟩
    have htag3 : tag = 3#u8 := by simpa using htag_eq
    rw [htag3]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    have hsz_fit : 2 + 136 ≤ Usize.max :=
      le_trans (by decide) (le_trans (by rw [U32.max_eq]; decide : 138 ≤ U32.max) u32_le_usize)
    simp only [rime_ptx.rime_cute.copy.TMA_SPEC_WIRE_BYTES, lift, bind_ok]
    step as ⟨sz, hsz⟩
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := sz) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 139 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    have hp_lt' : p.val < bytes.length := by simp [bindingWireLen] at hpos_add; omega
    step with read_index_exact bytes p idx (by simp [bindingWireLen] at hpos_add; omega)
      (by simpa [hp] using hget 1 (by simp))
      (by simpa [hp, Nat.add_assoc] using hget 2 (by simp)) as ⟨idx_r, hidx_eq⟩
    step as ⟨start_u, hstart_u⟩
    step as ⟨sub, hsub⟩
    have hsub_val : sub.val = wire.val := by
      rw [hsub, list_slice_drop_take _ _ _ (by omega)]
      have hs2 : start_u.val = pos.val + 3 := by omega
      have hd2 : bytes.val.drop start_u.val = wire.val ++ tail := by
        rw [hs2, ← List.drop_drop, hdrop]; rfl
      rw [hd2, show end_u.val - start_u.val = wire.val.length by rw [Std.Array.length_eq]; scalar_tac]
      exact List.take_left
    have hsub_m : TmaWireMatches spec sub := by
      have hts : (Array.to_slice wire).val = wire.val := by simp [Std.Array.to_slice]
      have hlen_s : sub.length = (Array.to_slice wire).length := by
        simp only [Slice.length, hsub_val, hts]
      have hget_s : ∀ k, get! sub k = get! (Array.to_slice wire) k := by
        intro k; simp only [get!, hsub_val, hts]
      simpa only [TmaWireMatches, hlen_s, hget_s] using hwire
    step with tma_decode_wire_of_matches spec sub hcan hsub_m as ⟨rdec, hrdec⟩
    subst hrdec
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, codegen.tma.BIND_TAG_TMA_INPUT,
      show (3#u8 = 2#u8) = False by decide, ↓reduceIte, WP.spec_ok]
    refine ⟨end_u, by rw [hidx_eq], by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]
    simp
  | ScalarU32 v =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag4 : tag = 4#u8 := by simpa using htag_eq
    rw [htag4]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 4#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 5 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with get_u32_le_of_eq bytes p v (by simp [bindingWireLen] at hpos_add; omega) (by
      intro k hk
      have h1 := hget (k + 1) (by rw [List.length_cons, u32LeBytes_length]; omega)
      have h1' : get! bytes (p.val + k) = (u32LeBytes v)[k]! := by
        simpa [get!, hp, Nat.add_assoc, Nat.add_comm 1 k] using h1
      exact h1') as ⟨vr, hvr⟩
    rw [hvr]
    simp only [codegen.tma.BIND_TAG_SCALAR_U32, ↓reduceIte, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]
    have hlen_w : (4#u8 :: u32LeBytes v).length = 5 := by simp [u32LeBytes_length]
    simpa [hlen_w] using list_drop_append_left (4#u8 :: u32LeBytes v) tail
  | ScalarF32Bits v =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag6 : tag = 6#u8 := by simpa using htag_eq
    rw [htag6]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 4#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 5 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with get_u32_le_of_eq bytes p v (by simp [bindingWireLen] at hpos_add; omega) (by
      intro k hk
      have h1 := hget (k + 1) (by rw [List.length_cons, u32LeBytes_length]; omega)
      have h1' : get! bytes (p.val + k) = (u32LeBytes v)[k]! := by
        simpa [get!, hp, Nat.add_assoc, Nat.add_comm 1 k] using h1
      exact h1') as ⟨vr, hvr⟩
    rw [hvr]
    simp only [codegen.tma.BIND_TAG_SCALAR_U32, show (6#u8 = 4#u8) = False by decide,
      ↓reduceIte, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]
    have hlen_w : (6#u8 :: u32LeBytes v).length = 5 := by simp [u32LeBytes_length]
    simpa [hlen_w] using list_drop_append_left (6#u8 :: u32LeBytes v) tail
  | ScalarU64 v =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag5 : tag = 5#u8 := by simpa using htag_eq
    rw [htag5]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 8#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 9 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with get_u64_le_of_eq bytes p v (by simp [bindingWireLen] at hpos_add; omega) (by
      intro k hk
      have h1 := hget (k + 1) (by rw [List.length_cons, u64LeBytes_length]; omega)
      have h1' : get! bytes (p.val + k) = (u64LeBytes v)[k]! := by
        simpa [get!, hp, Nat.add_assoc, Nat.add_comm 1 k] using h1
      exact h1') as ⟨vr, hvr⟩
    rw [hvr]
    simp only [codegen.tma.BIND_TAG_SCALAR_U64, ↓reduceIte, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]
    have hlen_w : (5#u8 :: u64LeBytes v).length = 9 := by simp [u64LeBytes_length]
    simpa [hlen_w] using list_drop_append_left (5#u8 :: u64LeBytes v) tail
  | ScalarF64Bits v =>
    simp only [BindingChunkMatches] at hmatch; subst hmatch
    have htag7 : tag = 7#u8 := by simpa using htag_eq
    rw [htag7]; split <;> try (first | contradiction | (exfalso; scalar_tac))
    simp only [lift, bind_ok]
    obtain ⟨end_u, ho, hend0⟩ := usize_checked_add_of_le (a := p) (b := 8#usize) (by
      simp [bindingWireLen] at hpos_add; scalar_tac)
    rw [ho]; dsimp only
    have hend : end_u.val = pos.val + 9 := by scalar_tac
    have hnle : ¬ end_u > Slice.len bytes := by simp [Slice.len, bindingWireLen] at hpos_add ⊢; omega
    simp only [hnle, ↓reduceIte]
    step with get_u64_le_of_eq bytes p v (by simp [bindingWireLen] at hpos_add; omega) (by
      intro k hk
      have h1 := hget (k + 1) (by rw [List.length_cons, u64LeBytes_length]; omega)
      have h1' : get! bytes (p.val + k) = (u64LeBytes v)[k]! := by
        simpa [get!, hp, Nat.add_assoc, Nat.add_comm 1 k] using h1
      exact h1') as ⟨vr, hvr⟩
    rw [hvr]
    simp only [codegen.tma.BIND_TAG_SCALAR_U64, show (7#u8 = 5#u8) = False by decide,
      ↓reduceIte, WP.spec_ok]
    refine ⟨end_u, rfl, by simp [bindingWireLen]; omega, ?_⟩
    rw [hend, ← List.drop_drop, hdrop]
    have hlen_w : (7#u8 :: u64LeBytes v).length = 9 := by simp [u64LeBytes_length]
    simpa [hlen_w] using list_drop_append_left (7#u8 :: u64LeBytes v) tail

/-- Exact roundtrip of Stage 4 kernel parameter bindings: for EVERY canonical binding slice
fitting in `u16::MAX` count and `usize::MAX` bytes, `decode_param_bindings (encode_param_bindings bs)`
recovers the exact binding count, order, tags, and payloads (`Ok bs`). -/
theorem param_bindings_wire_roundtrip (bindings : Slice codegen.tma.KernelParamBinding)
    (hlen : bindings.length ≤ 65535)
    (hfit : bindingsWireLen bindings.val ≤ Usize.max)
    (hcan : ∀ b ∈ bindings.val, CanonicalBinding b) :
    codegen.tma.encode_param_bindings bindings ⦃ raw =>
      match raw with
      | .Err _ => False
      | .Ok vec =>
        codegen.tma.decode_param_bindings (alloc.vec.Vec.deref vec) ⦃ r =>
          match r with
          | .Err _ => False
          | .Ok out => out.val = bindings.val ⦄ ⦄ := by
  unfold codegen.tma.encode_param_bindings
  dsimp only
  simp only [lift, bind_ok]
  have hu16m : (UScalar.cast .Usize core.num.U16.MAX).val = 65535 := by
    have h1 : (core.num.U16.MAX).val = 65535 := by decide
    have h2 : (core.num.U16.MAX).val ≤ Usize.max :=
      le_trans (by omega) (le_trans (by rw [U32.max_eq]; decide : 65535 ≤ U32.max) u32_le_usize)
    rw [cast_usize_val _ h2, h1]
  have hngt : ¬ Slice.len bindings > UScalar.cast .Usize core.num.U16.MAX := by
    simp only [Slice.len, Slice.length] at *; scalar_tac
  simp only [hngt, ↓reduceIte]
  have hsum_part : ∀ (k : ℕ), k ≤ bindings.length →
      2 + ((bindings.val.take k).map bindingWireLen).sum ≤ bindingsWireLen bindings.val := by
    intro k hk
    unfold bindingsWireLen
    have hsplit : bindings.val = bindings.val.take k ++ bindings.val.drop k := (List.take_append_drop k _).symm
    conv_rhs => rw [hsplit, List.map_append, List.sum_append]
    omega
  set count16 : Std.U16 := UScalar.cast .U16 (Slice.len bindings)
  have hcnt16_val : count16.val = bindings.length := by
    simp only [count16, Slice.len, Slice.length] at *; scalar_tac
  step as ⟨cb0, hcb0⟩
  step as ⟨o0, ho0⟩
  step as ⟨cb1, hcb1⟩
  step as ⟨o1, ho1⟩
  have hhdr2 : (core.num.U16.to_le_bytes count16).val = [cb0, cb1] := by
    have hl : (core.num.U16.to_le_bytes count16).val.length = 2 := by
      simp [core.num.U16.to_le_bytes, BitVec.toLEBytes]
    rcases hxs : (core.num.U16.to_le_bytes count16).val with _ | ⟨x0, _ | ⟨x1, _ | _⟩⟩ <;>
      simp [hxs] at hl hcb0 hcb1 ⊢
    exact ⟨hcb0.symm, hcb1.symm⟩
  unfold codegen.tma.encode_param_bindings_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => bindings.length - st.2.val)
      (fun st => st.2.val ≤ bindings.length ∧
        ∃ payload, st.1.val = [cb0, cb1] ++ payload ∧
          BindingsPayloadMatches (bindings.val.take st.2.val) payload)
      (fun vec => ∃ payload, vec.val = [cb0, cb1] ++ payload ∧
        BindingsPayloadMatches bindings.val payload) _ _
      (by
        rintro ⟨out, i⟩ ⟨hile, payload, hval, hpm⟩
        dsimp only at hile hval hpm ⊢
        unfold codegen.tma.encode_param_bindings_loop.body
        dsimp only
        have hol : out.length = 2 + ((bindings.val.take i.val).map bindingWireLen).sum := by
          simp only [alloc.vec.Vec.length, hval, List.length_append, List.length_cons,
            List.length_nil, bindingsPayloadMatches_length hpm]
        split
        · rename_i hlt
          have hilt : i.val < bindings.length := by simpa [Slice.len, Slice.length] using hlt
          step as ⟨b, hb⟩
          have hstep_sum :
              2 + ((bindings.val.take (i.val + 1)).map bindingWireLen).sum =
              out.length + bindingWireLen b := by
            rw [hol, List.take_succ_eq_append_getElem hilt, List.map_append, List.sum_append,
              List.map_singleton, List.sum_singleton, hb]; omega
          have hnext_fit : out.length + bindingWireLen b ≤ Usize.max := by
            have := hsum_part (i.val + 1) (by omega); omega
          step with encode_one_param_binding_exact b out hnext_fit as ⟨out1, chunk, hout1, hchunk⟩
          step as ⟨i1, hi1⟩
          refine ⟨by omega, ⟨payload ++ chunk, by rw [hout1, hval, List.append_assoc], ?_⟩, by omega⟩
          rw [hi1, List.take_succ_eq_append_getElem hilt, ← hb]
          exact bindingsPayloadMatches_append hpm hchunk
        · rename_i hge
          have hi_eq : i.val = bindings.length := by
            have : bindings.length ≤ i.val := by simp [Slice.len] at hge; scalar_tac
            omega
          simp only [WP.spec_ok]
          rw [hi_eq, List.take_length] at hpm
          exact ⟨payload, hval, hpm⟩)
      ⟨Nat.zero_le _, ⟨[], by simp [ho1, ho0, alloc.vec.Vec.new], by simp [BindingsPayloadMatches]⟩⟩)
  rintro vec ⟨payload, hvec_val, hpayload⟩
  simp only [WP.spec_ok]
  set bytes : Slice Std.U8 := alloc.vec.Vec.deref vec
  have hbl : bytes.val.length = bytes.length := rfl
  have hbytes_val : bytes.val = [cb0, cb1] ++ payload := by
    rw [deref_val, hvec_val]
  have hblen : bytes.length = bindingsWireLen bindings.val := by
    have : bytes.val.length = 2 + payload.length := by rw [hbytes_val]; simp; omega
    have hp := bindingsPayloadMatches_length hpayload
    show bytes.val.length = bindingsWireLen bindings.val
    unfold bindingsWireLen; omega
  have hblen2 : 2 ≤ bytes.length := by rw [hblen]; unfold bindingsWireLen; omega
  unfold codegen.tma.decode_param_bindings
  dsimp only
  have hnlt2 : ¬ Slice.len bytes < 2#usize := by simp [Slice.len]; omega
  simp only [hnlt2, ↓reduceIte]
  step as ⟨rb0, hrb0⟩
  step as ⟨rb1, hrb1⟩
  have hrb : Array.make 2#usize [rb0, rb1] = core.num.U16.to_le_bytes count16 := by
    apply Std.Array.ext
    have h0 : rb0 = cb0 := by rw [hrb0]; simp [hbytes_val]
    have h1 : rb1 = cb1 := by rw [hrb1]; simp [hbytes_val]
    simp [Std.Array.make_val, hhdr2, h0, h1]
  simp only [lift, bind_ok, hrb, from_le_bytes_u16]
  have hcnt_us : (UScalar.cast .Usize count16).val = bindings.length := by
    have hle_us : count16.val ≤ Usize.max :=
      le_trans (by omega) (le_trans (by rw [U32.max_eq]; decide : 65535 ≤ U32.max) u32_le_usize)
    rw [cast_usize_val _ hle_us, hcnt16_val]
  unfold codegen.tma.decode_param_bindings_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Std.Usize × alloc.vec.Vec codegen.tma.KernelParamBinding ×
          Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) =>
        bindings.length - st.2.2.2.val)
      (fun st => st.2.2.2.val ≤ bindings.length ∧
        st.2.2.1 = none ∧
        st.2.1.val = bindings.val.take st.2.2.2.val ∧
        st.1.val ≤ bytes.length ∧
        BindingsPayloadMatches (bindings.val.drop st.2.2.2.val) (bytes.val.drop st.1.val))
      (fun p => p.2.2 = none ∧ p.2.1.val = bindings.val ∧ p.1.val = bytes.length) _ _
      (by
        rintro ⟨pos, out, err, i⟩ ⟨hile, herr, hout_eq, hpos_le, hrem⟩
        dsimp only at hile herr hout_eq hpos_le hrem ⊢
        subst herr
        unfold codegen.tma.decode_param_bindings_loop.body
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        split
        · rename_i hlt
          have hilt : i.val < bindings.length := by
            have : i.val < (UScalar.cast .Usize count16).val := by scalar_tac
            omega
          have hdrop_cons : bindings.val.drop i.val = bindings.val[i.val] :: bindings.val.drop (i.val + 1) :=
            List.drop_eq_getElem_cons hilt
          rw [hdrop_cons] at hrem
          rcases hrem with ⟨chunk, tail, hdrop_eq, hchunk, htail⟩
          have hb_can : CanonicalBinding bindings.val[i.val] := hcan _ (List.getElem_mem hilt)
          step with decode_one_param_binding_exact bytes pos bindings.val[i.val] chunk tail
            hb_can hdrop_eq hchunk as ⟨res, next_pos, hres, hnp_val, hnp_drop⟩
          subst hres
          have hfit_push : out.length + 1 ≤ Usize.max := by
            have hout_len : out.length = i.val := by
              simp [alloc.vec.Vec.length, hout_eq, List.length_take]; omega
            have : 65535 ≤ Usize.max := le_trans (by rw [U32.max_eq]; decide) u32_le_usize
            omega
          step as ⟨out2, hout2⟩
          step as ⟨i1, hi1⟩
          have hnp_le : next_pos.val ≤ bytes.length := by
            have := bindingsPayloadMatches_length htail
            have hdlen : (bytes.val.drop next_pos.val).length = bytes.length - next_pos.val := by
              rw [List.length_drop, hbl]
            have hcl := bindingChunkMatches_length hchunk
            have hd0 : (bytes.val.drop pos.val).length = chunk.length + tail.length := by
              rw [hdrop_eq, List.length_append]
            have hd0' : (bytes.val.drop pos.val).length = bytes.length - pos.val := by
              rw [List.length_drop, hbl]
            omega
          refine ⟨by omega, ?_, hnp_le, by rw [hi1, hnp_drop]; exact htail, by omega⟩
          rw [hout2, hout_eq, hi1, List.take_succ_eq_append_getElem hilt]
        · rename_i hge
          have hieq : i.val = bindings.length := by
            have : (UScalar.cast .Usize count16).val ≤ i.val := by scalar_tac
            omega
          simp only [WP.spec_ok]
          rw [hieq, List.drop_length] at hrem
          have hdrop_nil : bytes.val.drop pos.val = [] := hrem
          have hpeq : pos.val = bytes.length := by
            have := congrArg List.length hdrop_nil
            simp only [List.length_drop, List.length_nil] at this
            omega
          exact ⟨trivial, by rw [hout_eq, hieq, List.take_length], hpeq⟩)
      ⟨Nat.zero_le _, rfl, by simp [alloc.vec.Vec.new],
        by
          dsimp only
          have h2 : (2#usize).val = 2 := by scalar_tac
          omega,
        by simpa [hbytes_val] using hpayload⟩)
  rintro ⟨pos, out, err⟩ ⟨herr, hout_eq, hpeq⟩
  subst herr
  show (if (pos != Slice.len bytes) = true then ok _ else ok _) ⦃ _ ⦄
  have hnbne : ¬ (pos != Slice.len bytes) = true := by
    simp only [bne_iff_ne, ne_eq, not_not]
    apply scalar_eq_of_val; simpa [Slice.len] using hpeq
  simp only [hnbne, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  exact hout_eq

/-- Invalid binding tag rejection: any binding byte `tag ≥ 9` at `pos < bytes.length` is rejected
with `Err (UnknownBindingTag tag)`. -/
theorem decode_one_param_binding_rejects_invalid_tag (bytes : Slice Std.U8) (pos : Std.Usize)
    (hlt : pos.val < bytes.length) (hbad : (bytes.val[pos.val]!).val ≥ 9) :
    codegen.tma.decode_one_param_binding bytes pos ⦃ r =>
      r = .Err (.UnknownBindingTag bytes.val[pos.val]!) ⦄ := by
  have hbl : bytes.val.length = bytes.length := rfl
  unfold codegen.tma.decode_one_param_binding
  dsimp only
  have hnlt : ¬ pos ≥ Slice.len bytes := by simp [Slice.len]; omega
  simp only [hnlt, ↓reduceIte]
  step as ⟨tag, htag⟩
  step as ⟨p, hp⟩
  have htag_eq : tag = bytes.val[pos.val]! := by
    rw [htag, getElem!_pos bytes.val pos.val (by rw [hbl]; exact hlt)]
  have hne : tag ≠ 0#u8 ∧ tag ≠ 1#u8 ∧ tag ≠ 2#u8 ∧ tag ≠ 3#u8 ∧
      tag ≠ 4#u8 ∧ tag ≠ 5#u8 ∧ tag ≠ 6#u8 ∧ tag ≠ 7#u8 ∧ tag ≠ 8#u8 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro h <;> rw [htag_eq] at h <;> scalar_tac
  rcases hne with ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩
  split <;> first
    | exact absurd rfl h0 | exact absurd rfl h1 | exact absurd rfl h2 | exact absurd rfl h3
    | exact absurd rfl h4 | exact absurd rfl h5 | exact absurd rfl h6 | exact absurd rfl h7
    | exact absurd rfl h8
    | (simp only [WP.spec_ok, htag_eq])

/-- Top-level invalid tag rejection for `decode_param_bindings`: any non-empty binding frame
(`count ≥ 1`) whose first binding tag byte is `≥ 9` is rejected with `Err (UnknownBindingTag tag)`. -/
theorem decode_param_bindings_rejects_invalid_first_tag (bytes : Slice Std.U8)
    (hlen : bytes.length ≥ 3)
    (hcnt : (core.num.U16.from_le_bytes (Array.make 2#usize [bytes.val[0]!, bytes.val[1]!])).val ≥ 1)
    (hbad : (bytes.val[2]!).val ≥ 9) :
    codegen.tma.decode_param_bindings bytes ⦃ r =>
      r = .Err (.UnknownBindingTag bytes.val[2]!) ⦄ := by
  have hbl : bytes.val.length = bytes.length := rfl
  unfold codegen.tma.decode_param_bindings
  dsimp only
  have hnlt2 : ¬ Slice.len bytes < 2#usize := by simp [Slice.len]; omega
  simp only [hnlt2, ↓reduceIte]
  step as ⟨b0, hb0⟩
  step as ⟨b1, hb1⟩
  simp only [lift, bind_ok]
  have hb0e : b0 = bytes.val[0]! := by rw [hb0, getElem!_pos bytes.val 0 (by rw [hbl]; omega)]
  have hb1e : b1 = bytes.val[1]! := by rw [hb1, getElem!_pos bytes.val 1 (by rw [hbl]; omega)]
  set cnt16 := core.num.U16.from_le_bytes (Array.make 2#usize [b0, b1])
  have hcnt1 : 1 ≤ (UScalar.cast .Usize cnt16).val := by
    have h1 : cnt16.val ≤ 65535 := by scalar_tac
    have h2 := cast_usize_val cnt16 (le_trans h1 (le_trans (by rw [U32.max_eq]; decide : 65535 ≤ U32.max) u32_le_usize))
    have hc : cnt16.val ≥ 1 := by simpa [cnt16, hb0e, hb1e] using hcnt
    omega
  unfold codegen.tma.decode_param_bindings_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Std.Usize × alloc.vec.Vec codegen.tma.KernelParamBinding ×
          Option rime_ptx.rime_cute.copy.TmaWireError × Std.Usize) =>
        (UScalar.cast .Usize cnt16).val - st.2.2.2.val)
      (fun st => st.2.2.2.val ≤ (UScalar.cast .Usize cnt16).val ∧
        ((st.2.2.2.val = 0 ∧ st.1.val = 2 ∧ st.2.2.1 = none) ∨
         st.2.2.1 = some (.UnknownBindingTag bytes.val[2]!)))
      (fun p => p.2.2 = some (.UnknownBindingTag bytes.val[2]!)) _ _
      (by
        rintro ⟨pos, out, err, i⟩ ⟨hile, hcase⟩
        dsimp only at hile hcase ⊢
        unfold codegen.tma.decode_param_bindings_loop.body
        rcases hcase with ⟨hi0, hp2, herr⟩ | herr
        · subst herr
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          have hilt : i < UScalar.cast .Usize cnt16 := by scalar_tac
          simp only [hilt, ↓reduceIte]
          have hpos2 : pos = 2#usize := scalar_eq_of_val hp2
          subst hpos2
          step with decode_one_param_binding_rejects_invalid_tag bytes 2#usize (by omega) hbad as ⟨r, hr⟩
          subst hr
          step as ⟨i1, hi1⟩
          exact ⟨by omega, Or.inr trivial, by omega⟩
        · subst herr
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok])
      ⟨Nat.zero_le _, Or.inl ⟨rfl, rfl, rfl⟩⟩)
  rintro ⟨pos, out, err⟩ herr
  subst herr
  show (ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaWireError.UnknownBindingTag bytes.val[2]!))) ⦃ _ ⦄
  simp only [WP.spec_ok]

private theorem target_supports_tma_eq_ok (target : rime_ptx.rime_facts.TargetSm) :
    ∃ b, codegen.tma.target_supports_tma target = ok b := by
  cases target <;> exact ⟨_, rfl⟩

@[step] private theorem target_is_blackwell_tma_spec (target : rime_ptx.rime_facts.TargetSm) :
    codegen.tma.target_is_blackwell_tma target ⦃ _ => True ⦄ := by
  cases target <;> simp [codegen.tma.target_is_blackwell_tma,
    rime_ptx.rime_facts.TargetSm.compute_capability, WP.spec_ok]

@[step] private theorem dt_requires_blackwell_spec (dt : rime_ptx.rime_cute.copy.TmaDataType) :
    rime_ptx.rime_cute.copy.TmaDataType.requires_blackwell dt ⦃ _ => True ⦄ := by
  cases dt <;> simp [rime_ptx.rime_cute.copy.TmaDataType.requires_blackwell, WP.spec_ok]

@[step] private theorem swz_requires_blackwell_spec (swz : rime_ptx.rime_cute.swizzle.TmaSwizzle) :
    rime_ptx.rime_cute.swizzle.TmaSwizzle.requires_blackwell swz ⦃ _ => True ⦄ := by
  cases swz <;> simp [rime_ptx.rime_cute.swizzle.TmaSwizzle.requires_blackwell, WP.spec_ok]

@[step] private theorem dt_is_float_nan_spec (dt : rime_ptx.rime_cute.copy.TmaDataType) :
    rime_ptx.rime_cute.copy.TmaDataType.is_float_for_nan_oob dt ⦃ _ => True ⦄ := by
  cases dt <;> simp [rime_ptx.rime_cute.copy.TmaDataType.is_float_for_nan_oob, WP.spec_ok]

/-- Required TMA global pointer, stride, and inner-box alignment in bytes (`32` for `B32`, `16` otherwise). -/
def reqAlignOf : rime_ptx.rime_cute.copy.TmaInterleave → ℕ
  | .B32 => 32
  | _ => 16

def paddedType : rime_ptx.rime_cute.copy.TmaDataType → Bool
  | .U4x16Align16B | .U6x16Align16B => true
  | _ => false

def addressAlignment (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) : ℕ :=
  if paddedType spec.data_type then 32 else reqAlignOf spec.interleave

def packingValid (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) : Prop :=
  (spec.interleave ≠ .None → 3 ≤ spec.rank.val) ∧
  (paddedType spec.data_type = true →
    (spec.global_dim.val[0]!).val % 128 = 0 ∧ (spec.box_dim.val[0]!).val = 128)

/-- Byte width of one fixed-size TMA element (`none` for 16-element sub-byte packed formats). -/
def elemBytesOf : rime_ptx.rime_cute.copy.TmaDataType → Option ℕ
  | .Uint8 => some 1
  | .Uint16 | .Float16 | .BFloat16 => some 2
  | .Uint32 | .Int32 | .Float32 | .Float32Ftz | .TFloat32 | .TFloat32Ftz => some 4
  | .Uint64 | .Int64 | .Float64 => some 8
  | .U4x16Align8B | .U4x16Align16B | .U6x16Align16B => none

/-- Exact inner-dimension box byte width for `(dt, box0)` matching `TmaDataType::inner_box_bytes`. -/
def innerBoxBytes (dt : rime_ptx.rime_cute.copy.TmaDataType) (box0 : Std.U32) : Option ℕ :=
  match elemBytesOf dt with
  | some eb => some (box0.val * eb)
  | none =>
    if box0.val = 0 ∨ box0.val % 16 ≠ 0 then none
    else some ((box0.val / 16) * (match dt with | .U4x16Align8B => 8 | _ => 16))

/-- Maximum legal inner-dimension box byte width under `swz` when `interleave == None`. -/
def maxInnerBoxBytes : rime_ptx.rime_cute.swizzle.TmaSwizzle → Option ℕ
  | .None => none
  | .B32 => some 32
  | .B64 => some 64
  | _ => some 128

@[step] private theorem il_req_align_spec (il : rime_ptx.rime_cute.copy.TmaInterleave) :
    rime_ptx.rime_cute.copy.TmaInterleave.required_addr_alignment il ⦃ a => a.val = reqAlignOf il ⦄ := by
  cases il <;> simp [rime_ptx.rime_cute.copy.TmaInterleave.required_addr_alignment, reqAlignOf, WP.spec_ok]

@[step] private theorem address_alignment_spec (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) :
    rime_ptx.rime_cute.copy.TmaDataType.address_alignment spec.data_type spec.interleave
      ⦃ a => a.val = addressAlignment spec ⦄ := by
  unfold addressAlignment
  cases spec.data_type <;> cases spec.interleave <;>
    simp [rime_ptx.rime_cute.copy.TmaDataType.address_alignment,
      rime_ptx.rime_cute.copy.TmaDataType.is_padded,
      rime_ptx.rime_cute.copy.TmaInterleave.required_addr_alignment, reqAlignOf, paddedType, WP.spec_ok]

@[step] private theorem oob_eq_spec (a b : rime_ptx.rime_cute.copy.TmaOobFill) :
    rime_ptx.rime_cute.copy.TmaOobFill.Insts.CoreCmpPartialEqTmaOobFill.eq a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [rime_ptx.rime_cute.copy.TmaOobFill.Insts.CoreCmpPartialEqTmaOobFill.eq, WP.spec_ok]

@[step] private theorem il_eq_spec (a b : rime_ptx.rime_cute.copy.TmaInterleave) :
    rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave.eq a b ⦃ res => res = true ↔ a = b ⦄ := by
  cases a <;> cases b <;> simp [rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave.eq,
    rime_ptx.rime_cute.copy.TmaInterleave.read_discriminant, WP.spec_ok]

@[step] private theorem il_ne_spec (a b : rime_ptx.rime_cute.copy.TmaInterleave) :
    core.cmp.PartialEq.ne.trait_default rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave.eq, WP.spec_ok]

@[step] private theorem swz_ne_spec (a b : rime_ptx.rime_cute.swizzle.TmaSwizzle) :
    core.cmp.PartialEq.ne.trait_default rime_ptx.rime_cute.swizzle.TmaSwizzle.Insts.CoreCmpPartialEqTmaSwizzle a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    rime_ptx.rime_cute.swizzle.TmaSwizzle.Insts.CoreCmpPartialEqTmaSwizzle.eq, WP.spec_ok]

private theorem u64_checked_mul_some_tma {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step] private theorem inner_box_bytes_spec (dt : rime_ptx.rime_cute.copy.TmaDataType) (box0 : U32) :
    rime_ptx.rime_cute.copy.TmaDataType.inner_box_bytes dt box0 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok val => innerBoxBytes dt box0 = some val.val ⦄ := by
  unfold rime_ptx.rime_cute.copy.TmaDataType.inner_box_bytes rime_ptx.rime_cute.copy.TmaDataType.inner_extent_bytes
  have hcast : (UScalar.cast .U64 box0).val = box0.val := by scalar_tac
  cases dt <;>
    simp only [rime_ptx.rime_cute.copy.TmaDataType.element_bytes, bind_ok, lift, innerBoxBytes, elemBytesOf]
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 1#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 2#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 4#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 4#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 8#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 8#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 2#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 4#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 8#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 2#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 4#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 4#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · cases hm : U64.checked_mul (UScalar.cast .U64 box0) 4#u64 with
    | none => simp [WP.spec_ok]
    | some b => simp only [WP.spec_ok]; rw [u64_checked_mul_some_tma hm, hcast]; simp
  · split
    · simp [WP.spec_ok]
    · rename_i hne0
      apply WP.spec_bind (core.num.U64.is_multiple_of.spec (UScalar.cast .U64 box0) 16#u64)
      intro b hb
      cases b
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        step as ⟨groups, hgroups⟩
        cases hm : U64.checked_mul groups 8#u64 with
        | none => simp [WP.spec_ok]
        | some b1 =>
          simp only [WP.spec_ok]
          have h0 : box0.val ≠ 0 := by scalar_tac
          have hmod : box0.val % 16 = 0 := by have h1 := hb.mp rfl; rw [hcast] at h1; simpa using h1
          have hcond : ¬ (box0.val = 0 ∨ box0.val % 16 ≠ 0) := by omega
          simp only [hcond, ↓reduceIte]
          rw [u64_checked_mul_some_tma hm, hgroups, hcast]; rfl
  · split
    · simp [WP.spec_ok]
    · rename_i hne0
      apply WP.spec_bind (core.num.U64.is_multiple_of.spec (UScalar.cast .U64 box0) 16#u64)
      intro b hb
      cases b
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        step as ⟨groups, hgroups⟩
        cases hm : U64.checked_mul groups 16#u64 with
        | none => simp [WP.spec_ok]
        | some b1 =>
          simp only [WP.spec_ok]
          have h0 : box0.val ≠ 0 := by scalar_tac
          have hmod : box0.val % 16 = 0 := by have h1 := hb.mp rfl; rw [hcast] at h1; simpa using h1
          have hcond : ¬ (box0.val = 0 ∨ box0.val % 16 ≠ 0) := by omega
          simp only [hcond, ↓reduceIte]
          rw [u64_checked_mul_some_tma hm, hgroups, hcast]; rfl
  · split
    · simp [WP.spec_ok]
    · rename_i hne0
      apply WP.spec_bind (core.num.U64.is_multiple_of.spec (UScalar.cast .U64 box0) 16#u64)
      intro b hb
      cases b
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        step as ⟨groups, hgroups⟩
        cases hm : U64.checked_mul groups 16#u64 with
        | none => simp [WP.spec_ok]
        | some b1 =>
          simp only [WP.spec_ok]
          have h0 : box0.val ≠ 0 := by scalar_tac
          have hmod : box0.val % 16 = 0 := by have h1 := hb.mp rfl; rw [hcast] at h1; simpa using h1
          have hcond : ¬ (box0.val = 0 ∨ box0.val % 16 ≠ 0) := by omega
          simp only [hcond, ↓reduceIte]
          rw [u64_checked_mul_some_tma hm, hgroups, hcast]; rfl

@[step] private theorem max_inner_box_bytes_spec (swz : rime_ptx.rime_cute.swizzle.TmaSwizzle) :
    rime_ptx.rime_cute.swizzle.TmaSwizzle.max_inner_box_bytes swz ⦃ r =>
      Option.map UScalar.val r = maxInnerBoxBytes swz ⦄ := by
  cases swz <;> simp [rime_ptx.rime_cute.swizzle.TmaSwizzle.max_inner_box_bytes, maxInnerBoxBytes, WP.spec_ok]

private theorem il_ne_exact (a : rime_ptx.rime_cute.copy.TmaInterleave) :
    core.cmp.PartialEq.ne.trait_default rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave
      a rime_ptx.rime_cute.copy.TmaInterleave.None ⦃ b => b = true ↔ a ≠ .None ⦄ := by
  cases a <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave.eq,
    rime_ptx.rime_cute.copy.TmaInterleave.read_discriminant, WP.spec_ok]

private theorem padded_type_exact (a : rime_ptx.rime_cute.copy.TmaDataType) :
    rime_ptx.rime_cute.copy.TmaDataType.is_padded a ⦃ b => b = paddedType a ⦄ := by
  cases a <;> simp [rime_ptx.rime_cute.copy.TmaDataType.is_padded, paddedType, WP.spec_ok]

private theorem validate_tma_packing_spec (spec : rime_ptx.rime_cute.copy.TmaTiledSpec) :
    codegen.tma.validate_tma_packing spec ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok () => packingValid spec ⦄ := by
  unfold codegen.tma.validate_tma_packing
  step with il_ne_exact spec.interleave as ⟨interleaved, hil⟩
  cases interleaved <;> simp only [Bool.false_eq_true, ↓reduceIte]
  case' true =>
    split
    · simp only [WP.spec_ok]
  all_goals
    have hrank : spec.interleave ≠ .None → 3 ≤ spec.rank.val := by
      intro h
      have := hil.mpr h
      first | contradiction | scalar_tac
    step as ⟨extent, hext⟩
    have heq : extent = spec.global_dim.val[0]! := by
      rw [hext, getElem!_pos spec.global_dim.val 0 (by rw [Std.Array.length_eq]; decide)]
    step with padded_type_exact spec.data_type as ⟨padded, hp⟩
    cases padded
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have validPacking : packingValid spec := ⟨hrank, by simp [← hp]⟩
      step as ⟨bw⟩
      cases bw
      · simp [WP.spec_ok, validPacking]
      · simp only [↓reduceIte]
        apply WP.spec_bind (core.num.U64.is_multiple_of.spec extent 2#u64)
        intro valid _
        cases valid <;> simp [WP.spec_ok, validPacking]
    · simp only [↓reduceIte]
      apply WP.spec_bind (core.num.U64.is_multiple_of.spec extent 128#u64)
      intro valid hvalid
      cases valid
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        step as ⟨box, hbox⟩
        have hboxeq : box = spec.box_dim.val[0]! := by
          rw [hbox, getElem!_pos spec.box_dim.val 0 (by rw [Std.Array.length_eq]; decide)]
        split
        · simp only [WP.spec_ok]
        · simp only [WP.spec_ok]
          refine ⟨hrank, fun _ => ⟨?_, ?_⟩⟩
          · rw [← heq]
            simpa using hvalid.mp rfl
          · rw [← hboxeq]
            scalar_tac

private theorem layout_spec (dt : rime_ptx.rime_cute.copy.TmaDataType)
    (il : rime_ptx.rime_cute.copy.TmaInterleave) (swz : rime_ptx.rime_cute.swizzle.TmaSwizzle) :
    codegen.tma.supports_layout dt il swz ⦃ ok =>
      ok = true → dt = .U6x16Align16B → il = .None ⦄ := by
  cases dt <;> simp [codegen.tma.supports_layout, WP.spec_ok]
  all_goals cases il <;> cases swz <;> simp [WP.spec_ok]

set_option maxHeartbeats 400000 in
/-- `validate_tma_tiled_spec` never panics on ANY `(spec, target, global_addr)`, and every
accepted descriptor satisfies TMA target support, non-zero aligned global address, canonical
unused slots, active dim/box/stride bounds with `req_align` stride alignment, and aligned
swizzle-bounded inner box bytes. -/
theorem validate_tma_tiled_spec_sound
    (spec : rime_ptx.rime_cute.copy.TmaTiledSpec)
    (target : rime_ptx.rime_facts.TargetSm)
    (global_addr : Option Std.U64) :
    codegen.tma.validate_tma_tiled_spec spec target global_addr ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok () =>
        codegen.tma.target_supports_tma target = ok true ∧
        (spec.data_type = .U6x16Align16B → spec.interleave = .None) ∧
        packingValid spec ∧ CanonicalTmaSpec spec ∧
        (∀ addr, global_addr = some addr →
          addr.val ≠ 0 ∧ addr.val % addressAlignment spec = 0) ∧
        (∀ d < spec.rank.val,
          1 ≤ (spec.global_dim.val[d]!).val ∧ (spec.global_dim.val[d]!).val ≤ 2 ^ 32 ∧
          1 ≤ (spec.box_dim.val[d]!).val ∧ (spec.box_dim.val[d]!).val ≤ 256 ∧
          1 ≤ (spec.element_stride.val[d]!).val ∧ (spec.element_stride.val[d]!).val ≤ 8) ∧
        (∀ s, s + 1 < spec.rank.val →
          1 ≤ (spec.global_stride_bytes.val[s]!).val ∧
          (spec.global_stride_bytes.val[s]!).val < 2 ^ 40 ∧
          (spec.global_stride_bytes.val[s]!).val % addressAlignment spec = 0) ∧
        (∃ ib : ℕ,
          innerBoxBytes spec.data_type spec.box_dim.val[0]! = some ib ∧
          ib > 0 ∧
          ib % addressAlignment spec = 0 ∧
          (spec.interleave = .None →
            ∀ sm, maxInnerBoxBytes spec.swizzle = some sm → ib ≤ sm)) ⦄ := by
  unfold codegen.tma.validate_tma_tiled_spec
  have hreq_pos : addressAlignment spec ≠ 0 := by unfold addressAlignment; split <;> cases spec.interleave <;> decide
  -- Step 1: validate_tma_header (zero enum cross-product explosion!)
  have hhdr : codegen.tma.validate_tma_header spec target global_addr ⦃ rh =>
      match rh with
      | .Err _ => True
      | .Ok req_align =>
        codegen.tma.target_supports_tma target = ok true ∧
        1 ≤ spec.rank.val ∧ spec.rank.val ≤ 5 ∧
        req_align.val = addressAlignment spec ∧
        (∀ addr, global_addr = some addr →
          addr.val ≠ 0 ∧ addr.val % addressAlignment spec = 0) ⦄ := by
    unfold codegen.tma.validate_tma_header
    obtain ⟨btma, hbtma⟩ := target_supports_tma_eq_ok target
    rw [hbtma]; simp only [bind_ok]
    cases btma
    · simp [WP.spec_ok]
    · simp only [↓reduceIte]
      let addr_tail : Result (core.result.Result Std.U64 rime_ptx.rime_cute.copy.TmaSpecError) := do
        let req_align ← rime_ptx.rime_cute.copy.TmaDataType.address_alignment spec.data_type spec.interleave
        match global_addr with
        | none => ok (core.result.Result.Ok req_align)
        | some addr =>
          if addr = 0#u64 then
            ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.GlobalAddressMisaligned req_align))
          else do
            let b10 ← core.num.U64.is_multiple_of addr req_align
            if b10 = true then ok (core.result.Result.Ok req_align)
            else ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.GlobalAddressMisaligned req_align))
      let il_tail : Result (core.result.Result Std.U64 rime_ptx.rime_cute.copy.TmaSpecError) := do
        let b6 ← rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave.eq
          spec.interleave rime_ptx.rime_cute.copy.TmaInterleave.B32
        if b6 = true then do
          let b7 ← core.cmp.PartialEq.ne.trait_default
            rime_ptx.rime_cute.swizzle.TmaSwizzle.Insts.CoreCmpPartialEqTmaSwizzle
            spec.swizzle rime_ptx.rime_cute.swizzle.TmaSwizzle.B32
          if b7 = true then
            ok (core.result.Result.Err rime_ptx.rime_cute.copy.TmaSpecError.InterleaveB32RequiresSwizzleB32)
          else addr_tail
        else addr_tail
      let oob_tail : Result (core.result.Result Std.U64 rime_ptx.rime_cute.copy.TmaSpecError) := do
        let b4 ← rime_ptx.rime_cute.copy.TmaOobFill.Insts.CoreCmpPartialEqTmaOobFill.eq
          spec.oob_fill rime_ptx.rime_cute.copy.TmaOobFill.NanRequestZeroFma
        if b4 = true then do
          let b5 ← rime_ptx.rime_cute.copy.TmaDataType.is_float_for_nan_oob spec.data_type
          if b5 = true then il_tail
          else ok (core.result.Result.Err rime_ptx.rime_cute.copy.TmaSpecError.NanOobRequiresFloatType)
        else il_tail
      let rank_tail : Result (core.result.Result Std.U64 rime_ptx.rime_cute.copy.TmaSpecError) :=
        if spec.rank = 0#u32 then
          ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.InvalidRank spec.rank))
        else do
          let i ← lift (UScalar.cast .Usize spec.rank)
          if i > rime_ptx.rime_cute.copy.TMA_MAX_RANK then
            ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.InvalidRank spec.rank))
          else oob_tail
      have hrank_tail : rank_tail ⦃ rh =>
          match rh with
          | .Err _ => True
          | .Ok req_align =>
            1 ≤ spec.rank.val ∧ spec.rank.val ≤ 5 ∧
            req_align.val = addressAlignment spec ∧
            (∀ addr, global_addr = some addr →
              addr.val ≠ 0 ∧ addr.val % addressAlignment spec = 0) ⦄ := by
        dsimp only [rank_tail]
        split
        · simp only [WP.spec_ok]
        · rename_i h0
          simp only [lift, bind_ok]
          have hrc := cast_u32_usize spec.rank
          split
          · simp only [WP.spec_ok]
          · rename_i hgt
            have hr1 : 1 ≤ spec.rank.val := by scalar_tac
            have hr5 : spec.rank.val ≤ 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hgt; scalar_tac
            have haddr : addr_tail ⦃ rh =>
                match rh with
                | .Err _ => True
                | .Ok req_align =>
                  1 ≤ spec.rank.val ∧ spec.rank.val ≤ 5 ∧
                  req_align.val = addressAlignment spec ∧
                  (∀ addr, global_addr = some addr →
                    addr.val ≠ 0 ∧ addr.val % addressAlignment spec = 0) ⦄ := by
              dsimp only [addr_tail]
              step with address_alignment_spec spec as ⟨req_align, hreq⟩
              cases global_addr with
              | none =>
                simp only [WP.spec_ok]
                exact ⟨hr1, hr5, hreq, fun _ h => by cases h⟩
              | some addr =>
                dsimp only
                split
                · simp only [WP.spec_ok]
                · rename_i hne0
                  apply WP.spec_bind (core.num.U64.is_multiple_of.spec addr req_align)
                  intro b10 hb10
                  cases b10
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  · simp only [↓reduceIte, WP.spec_ok]
                    have ha0 : addr.val ≠ 0 := by scalar_tac
                    have hmod : addr.val % addressAlignment spec = 0 := by
                      have h1 := hb10.mp rfl
                      rw [hreq] at h1
                      simpa [hreq_pos] using h1
                    exact ⟨hr1, hr5, hreq, fun a ha => by cases ha; exact ⟨ha0, hmod⟩⟩
            have hil : il_tail ⦃ rh =>
                match rh with
                | .Err _ => True
                | .Ok req_align =>
                  1 ≤ spec.rank.val ∧ spec.rank.val ≤ 5 ∧
                  req_align.val = addressAlignment spec ∧
                  (∀ addr, global_addr = some addr →
                    addr.val ≠ 0 ∧ addr.val % addressAlignment spec = 0) ⦄ := by
              dsimp only [il_tail]
              step as ⟨b6, _⟩
              cases b6
              · simp only [Bool.false_eq_true, ↓reduceIte]; exact haddr
              · simp only [↓reduceIte]
                step as ⟨b7⟩
                cases b7
                · simp only [Bool.false_eq_true, ↓reduceIte]; exact haddr
                · simp only [↓reduceIte, WP.spec_ok]
            dsimp only [oob_tail]
            step as ⟨b4⟩
            cases b4
            · simp only [Bool.false_eq_true, ↓reduceIte]; exact hil
            · simp only [↓reduceIte]
              step as ⟨b5⟩
              cases b5
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]; exact hil
      step as ⟨b1⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨b2⟩
        cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte]; exact hrank_tail
        · simp only [↓reduceIte]
          step as ⟨b3⟩
          cases b3
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]; exact hrank_tail
      · simp only [↓reduceIte]
        step as ⟨b2⟩
        cases b2
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨_⟩
          exact hrank_tail
  step with hhdr as ⟨rh, hrh⟩
  cases rh with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  | Ok req_align =>
    obtain ⟨htma, hr1, hr5, halign, haddr_ok⟩ := hrh
    simp only [core.result.Result.Insts.CoreOpsTry.branch, lift, bind_ok]
    step with validate_tma_packing_spec spec as ⟨packed, hpacked⟩
    cases packed
    case Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
    rename_i packed_unit
    cases packed_unit
    simp only [bind_ok]
    have hrcast : (UScalar.cast .Usize spec.rank).val = spec.rank.val := cast_u32_usize spec.rank
    -- Step 2: validate_tma_dims
    have hdims : codegen.tma.validate_tma_dims spec (UScalar.cast .Usize spec.rank) ⦃ rd =>
        match rd with
        | .Err _ => True
        | .Ok () =>
          (∀ d < spec.rank.val,
            1 ≤ (spec.global_dim.val[d]!).val ∧ (spec.global_dim.val[d]!).val ≤ 2 ^ 32 ∧
            1 ≤ (spec.box_dim.val[d]!).val ∧ (spec.box_dim.val[d]!).val ≤ 256 ∧
            1 ≤ (spec.element_stride.val[d]!).val ∧ (spec.element_stride.val[d]!).val ≤ 8) ∧
          (∀ d, spec.rank.val ≤ d → d < 5 →
            (spec.global_dim.val[d]!).val = 1 ∧ (spec.box_dim.val[d]!).val = 1 ∧
            (spec.element_stride.val[d]!).val = 1) ⦄ := by
      unfold codegen.tma.validate_tma_dims codegen.tma.validate_tma_dims_loop0
      apply WP.spec_bind
        (loop.spec_decr_nat
          (fun (st : Option rime_ptx.rime_cute.copy.TmaSpecError × Std.Usize) => spec.rank.val - st.2.val)
          (fun st => st.2.val ≤ spec.rank.val ∧
            (st.1 = none → ∀ d < st.2.val,
              1 ≤ (spec.global_dim.val[d]!).val ∧ (spec.global_dim.val[d]!).val ≤ 2 ^ 32 ∧
              1 ≤ (spec.box_dim.val[d]!).val ∧ (spec.box_dim.val[d]!).val ≤ 256 ∧
              1 ≤ (spec.element_stride.val[d]!).val ∧ (spec.element_stride.val[d]!).val ≤ 8))
          (fun p => p.1 = spec ∧ p.2.2.val ≤ spec.rank.val ∧
            (p.2.1 = none → p.2.2.val = spec.rank.val) ∧
            (p.2.1 = none → ∀ d < spec.rank.val,
              1 ≤ (spec.global_dim.val[d]!).val ∧ (spec.global_dim.val[d]!).val ≤ 2 ^ 32 ∧
              1 ≤ (spec.box_dim.val[d]!).val ∧ (spec.box_dim.val[d]!).val ≤ 256 ∧
              1 ≤ (spec.element_stride.val[d]!).val ∧ (spec.element_stride.val[d]!).val ≤ 8)) _ _
          (by
            rintro ⟨err, d⟩ ⟨hdle, hinv⟩
            dsimp only at hdle hinv ⊢
            unfold codegen.tma.validate_tma_dims_loop0.body
            cases err with
            | some e =>
              simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨trivial, hdle, (fun h => by cases h), (fun h => by cases h)⟩
            | none =>
              simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
              split
              · rename_i hlt
                have hdlt : d.val < spec.rank.val := by scalar_tac
                step as ⟨gdim, hgdim⟩
                step as ⟨bdim, hbdim⟩
                step as ⟨est, hest⟩
                have herr1 :
                    (if gdim = 0#u64 then do
                      let i ← lift (UScalar.cast .U32 d)
                      ok (some (rime_ptx.rime_cute.copy.TmaSpecError.GlobalDimOutOfRange i gdim))
                    else do
                      let i ← codegen.tma.TMA_MAX_GLOBAL_DIM
                      if gdim > i then do
                        let i1 ← lift (UScalar.cast .U32 d)
                        ok (some (rime_ptx.rime_cute.copy.TmaSpecError.GlobalDimOutOfRange i1 gdim))
                      else if bdim = 0#u32 then do
                        let i1 ← lift (UScalar.cast .U32 d)
                        ok (some (rime_ptx.rime_cute.copy.TmaSpecError.BoxDimOutOfRange i1 bdim))
                      else if bdim > codegen.tma.TMA_MAX_BOX_DIM then do
                        let i1 ← lift (UScalar.cast .U32 d)
                        ok (some (rime_ptx.rime_cute.copy.TmaSpecError.BoxDimOutOfRange i1 bdim))
                      else if est = 0#u32 then do
                        let i1 ← lift (UScalar.cast .U32 d)
                        ok (some (rime_ptx.rime_cute.copy.TmaSpecError.ElementStrideOutOfRange i1 est))
                      else if est > codegen.tma.TMA_MAX_ELEMENT_STRIDE then do
                        let i1 ← lift (UScalar.cast .U32 d)
                        ok (some (rime_ptx.rime_cute.copy.TmaSpecError.ElementStrideOutOfRange i1 est))
                      else ok (none : Option rime_ptx.rime_cute.copy.TmaSpecError)) ⦃ err_out =>
                    err_out = none →
                      1 ≤ gdim.val ∧ gdim.val ≤ 2 ^ 32 ∧
                      1 ≤ bdim.val ∧ bdim.val ≤ 256 ∧
                      1 ≤ est.val ∧ est.val ≤ 8 ⦄ := by
                  split
                  · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                  · rename_i hg0
                    step as ⟨mgd, hmgd⟩
                    split
                    · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                    · rename_i hgle
                      split
                      · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                      · rename_i hb0
                        split
                        · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                        · rename_i hble
                          split
                          · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                          · rename_i he0
                            split
                            · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                            · rename_i hele
                              simp only [WP.spec_ok]
                              intro _
                              simp only [codegen.tma.TMA_MAX_BOX_DIM, codegen.tma.TMA_MAX_ELEMENT_STRIDE] at hble hele
                              refine ⟨by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                                by scalar_tac, by scalar_tac⟩
                apply WP.spec_bind herr1
                intro err_out herr_out
                step as ⟨d1, hd1⟩
                refine ⟨by omega, fun herr_out_n k hk => ?_, by omega⟩
                by_cases hkd : k = d.val
                · subst hkd
                  have eg : gdim = spec.global_dim.val[d.val]! := by
                    rw [hgdim, getElem!_pos spec.global_dim.val d.val (by rw [Std.Array.length_eq]; scalar_tac)]
                  have eb : bdim = spec.box_dim.val[d.val]! := by
                    rw [hbdim, getElem!_pos spec.box_dim.val d.val (by rw [Std.Array.length_eq]; scalar_tac)]
                  have ee : est = spec.element_stride.val[d.val]! := by
                    rw [hest, getElem!_pos spec.element_stride.val d.val (by rw [Std.Array.length_eq]; scalar_tac)]
                  rw [← eg, ← eb, ← ee]
                  exact herr_out herr_out_n
                · exact hinv rfl k (by omega)
              · rename_i hge
                have hdeq : d.val = spec.rank.val := by scalar_tac
                simp only [WP.spec_ok]
                exact ⟨trivial, by omega, fun _ => hdeq, fun _ => by rw [← hdeq]; exact hinv rfl⟩)
          ⟨Nat.zero_le _, fun _ d hd => by dsimp only at hd; scalar_tac⟩)
      rintro ⟨spec1, err, d⟩ ⟨hspec1, hdle, hd_eq_of_none, hactive⟩
      dsimp only at hspec1 hdle hd_eq_of_none hactive
      subst spec1
      unfold codegen.tma.validate_tma_dims_loop1
      apply WP.spec_bind
        (loop.spec_decr_nat
          (fun (st : Option rime_ptx.rime_cute.copy.TmaSpecError × Std.Usize) => 5 - st.2.val)
          (fun st => d.val ≤ st.2.val ∧ st.2.val ≤ 5 ∧
            (st.1 = none → err = none ∧ d.val = spec.rank.val ∧
              ∀ k, d.val ≤ k → k < st.2.val →
                (spec.global_dim.val[k]!).val = 1 ∧ (spec.box_dim.val[k]!).val = 1 ∧
                (spec.element_stride.val[k]!).val = 1))
          (fun err1 => err1 = none → err = none ∧ d.val = spec.rank.val ∧
            ∀ k, d.val ≤ k → k < 5 →
              (spec.global_dim.val[k]!).val = 1 ∧ (spec.box_dim.val[k]!).val = 1 ∧
              (spec.element_stride.val[k]!).val = 1) _ _
          (by
            rintro ⟨err_cur, k⟩ ⟨hkge, hkle, hinv⟩
            dsimp only at hkge hkle hinv ⊢
            unfold codegen.tma.validate_tma_dims_loop1.body
            cases err_cur with
            | some e => simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
            | none =>
              simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
              split
              · rename_i hlt
                have hklt : k.val < 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hlt; scalar_tac
                step as ⟨vg, hvg⟩
                split
                · simp only [lift, bind_ok]; step as ⟨k1, hk1⟩
                  exact ⟨by omega, by omega, (fun h => by cases h), by omega⟩
                · step as ⟨vb, hvb⟩
                  split
                  · simp only [lift, bind_ok]; step as ⟨k1, hk1⟩
                    exact ⟨by omega, by omega, (fun h => by cases h), by omega⟩
                  · step as ⟨ve, hve⟩
                    split
                    · simp only [lift, bind_ok]; step as ⟨k1, hk1⟩
                      exact ⟨by omega, by omega, (fun h => by cases h), by omega⟩
                    · step as ⟨k1, hk1⟩
                      obtain ⟨he0, hdeq, hprev⟩ := hinv rfl
                      refine ⟨by omega, by omega, fun _ => ⟨he0, hdeq, fun m hm1 hm2 => ?_⟩, by omega⟩
                      by_cases hmk : m = k.val
                      · subst hmk
                        have eg : vg = spec.global_dim.val[k.val]! := by rw [hvg, getElem!_pos spec.global_dim.val k.val (by rw [Std.Array.length_eq]; scalar_tac)]
                        have eb : vb = spec.box_dim.val[k.val]! := by rw [hvb, getElem!_pos spec.box_dim.val k.val (by rw [Std.Array.length_eq]; scalar_tac)]
                        have ee : ve = spec.element_stride.val[k.val]! := by rw [hve, getElem!_pos spec.element_stride.val k.val (by rw [Std.Array.length_eq]; scalar_tac)]
                        rw [← eg, ← eb, ← ee]; refine ⟨by scalar_tac, by scalar_tac, by scalar_tac⟩
                      · exact hprev m hm1 (by omega)
              · rename_i hge
                have hk5 : k.val = 5 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hge; scalar_tac
                simp only [WP.spec_ok]
                intro _; obtain ⟨he0, hdeq, hprev⟩ := hinv rfl
                exact ⟨he0, hdeq, fun m hm1 hm2 => hprev m hm1 (by omega)⟩)
          ⟨le_refl _, by dsimp only; omega, fun h => ⟨h, hd_eq_of_none h, fun _ h1 h2 => by dsimp only at h2; omega⟩⟩)
      intro err1 hloop1
      cases err1 with
      | some e => simp only [WP.spec_ok]
      | none =>
        obtain ⟨he0, hdeq, hunused⟩ := hloop1 rfl
        simp only [WP.spec_ok]
        exact ⟨hactive he0, fun m hm1 hm2 => hunused m (by omega) hm2⟩
    step with hdims as ⟨rd, hrd⟩
    cases rd with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
    | Ok _ =>
      obtain ⟨hact, hunused_d⟩ := hrd
      simp only [bind_ok]
      -- Step 3: validate_tma_strides
      have hstrides : codegen.tma.validate_tma_strides spec (UScalar.cast .Usize spec.rank) req_align ⦃ rs =>
          match rs with
          | .Err _ => True
          | .Ok () =>
            (∀ s, s + 1 < spec.rank.val →
              1 ≤ (spec.global_stride_bytes.val[s]!).val ∧
              (spec.global_stride_bytes.val[s]!).val < 2 ^ 40 ∧
              (spec.global_stride_bytes.val[s]!).val % addressAlignment spec = 0) ∧
            (∀ s, spec.rank.val - 1 ≤ s → s < 4 →
              (spec.global_stride_bytes.val[s]!).val = 0) ⦄ := by
        unfold codegen.tma.validate_tma_strides codegen.tma.validate_tma_strides_loop0
        apply WP.spec_bind
          (loop.spec_decr_nat
            (fun (st : Option rime_ptx.rime_cute.copy.TmaSpecError × Std.Usize) => (spec.rank.val - 1) - st.2.val)
            (fun st => st.2.val ≤ spec.rank.val - 1 ∧
              (st.1 = none → ∀ s < st.2.val,
                1 ≤ (spec.global_stride_bytes.val[s]!).val ∧
                (spec.global_stride_bytes.val[s]!).val < 2 ^ 40 ∧
                (spec.global_stride_bytes.val[s]!).val % addressAlignment spec = 0))
            (fun p => p.1 = spec ∧ p.2.2.val ≤ spec.rank.val - 1 ∧
              (p.2.1 = none → p.2.2.val = spec.rank.val - 1) ∧
              (p.2.1 = none → ∀ s < spec.rank.val - 1,
                1 ≤ (spec.global_stride_bytes.val[s]!).val ∧
                (spec.global_stride_bytes.val[s]!).val < 2 ^ 40 ∧
                (spec.global_stride_bytes.val[s]!).val % addressAlignment spec = 0)) _ _
            (by
              rintro ⟨err, s⟩ ⟨hsle, hinv⟩
              dsimp only at hsle hinv ⊢
              unfold codegen.tma.validate_tma_strides_loop0.body
              cases err with
              | some e =>
                simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                exact ⟨trivial, hsle, (fun h => by cases h), (fun h => by cases h)⟩
              | none =>
                simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                step as ⟨s1, hs1⟩
                split
                · rename_i hlt
                  have hslt : s.val + 1 < spec.rank.val := by scalar_tac
                  step as ⟨st, hst⟩
                  have herr1 :
                      (if st = 0#u64 then do
                        let i1 ← lift (UScalar.cast .U32 s)
                        ok (some (rime_ptx.rime_cute.copy.TmaSpecError.GlobalStrideOutOfRange i1 st))
                      else do
                        let i1 ← codegen.tma.TMA_MAX_STRIDE_BYTES
                        if st ≥ i1 then do
                          let i2 ← lift (UScalar.cast .U32 s)
                          ok (some (rime_ptx.rime_cute.copy.TmaSpecError.GlobalStrideOutOfRange i2 st))
                        else do
                          let b1 ← core.num.U64.is_multiple_of st req_align
                          if b1 = true then ok (none : Option rime_ptx.rime_cute.copy.TmaSpecError)
                          else do
                            let i2 ← lift (UScalar.cast .U32 s)
                            ok (some (rime_ptx.rime_cute.copy.TmaSpecError.GlobalStrideUnaligned i2 st))) ⦃ err_out =>
                      err_out = none →
                        1 ≤ st.val ∧ st.val < 2 ^ 40 ∧ st.val % addressAlignment spec = 0 ⦄ := by
                    split
                    · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                    · rename_i hst0
                      step as ⟨maxs, hmaxs⟩
                      split
                      · simp only [lift, bind_ok, WP.spec_ok]; intro h; cases h
                      · rename_i hstlt
                        apply WP.spec_bind (core.num.U64.is_multiple_of.spec st req_align)
                        intro bm hbm
                        cases bm
                        · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok, WP.spec_ok]; intro h; cases h
                        · simp only [↓reduceIte, WP.spec_ok]; intro _
                          have hmod : st.val % addressAlignment spec = 0 := by
                            have h1 := hbm.mp rfl
                            rw [halign] at h1
                            simpa [hreq_pos] using h1
                          exact ⟨by scalar_tac, by scalar_tac, hmod⟩
                  apply WP.spec_bind herr1
                  intro err_out herr_out
                  simp only [WP.spec_ok]
                  refine ⟨by omega, fun herr_out_n k hk => ?_, by omega⟩
                  by_cases hks : k = s.val
                  · subst hks
                    have es : st = spec.global_stride_bytes.val[s.val]! := by
                      rw [hst, getElem!_pos spec.global_stride_bytes.val s.val (by rw [Std.Array.length_eq]; scalar_tac)]
                    rw [← es]; exact herr_out herr_out_n
                  · exact hinv rfl k (by omega)
                · rename_i hge
                  have hseq : s.val = spec.rank.val - 1 := by scalar_tac
                  simp only [WP.spec_ok]
                  exact ⟨trivial, by omega, fun _ => hseq, fun _ => by rw [← hseq]; exact hinv rfl⟩)
            ⟨Nat.zero_le _, fun _ s hs => by dsimp only at hs; scalar_tac⟩)
        rintro ⟨spec1, err, s⟩ ⟨hspec1, hsle, hs_eq_of_none, hact_s⟩
        dsimp only at hspec1 hsle hs_eq_of_none hact_s
        subst spec1
        unfold codegen.tma.validate_tma_strides_loop1
        apply WP.spec_bind
          (loop.spec_decr_nat
            (fun (st : Option rime_ptx.rime_cute.copy.TmaSpecError × Std.Usize) => 4 - st.2.val)
            (fun st => s.val ≤ st.2.val ∧ st.2.val ≤ 4 ∧
              (st.1 = none → err = none ∧ s.val = spec.rank.val - 1 ∧ ∀ k, s.val ≤ k → k < st.2.val →
                (spec.global_stride_bytes.val[k]!).val = 0))
            (fun err1 => err1 = none → err = none ∧ s.val = spec.rank.val - 1 ∧
              ∀ k, s.val ≤ k → k < 4 → (spec.global_stride_bytes.val[k]!).val = 0) _ _
            (by
              rintro ⟨err_cur, k⟩ ⟨hkge, hkle, hinv⟩
              dsimp only at hkge hkle hinv ⊢
              unfold codegen.tma.validate_tma_strides_loop1.body
              cases err_cur with
              | some e => simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
              | none =>
                simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                have hmr1 : (1#usize).val ≤ rime_ptx.rime_cute.copy.TMA_MAX_RANK.val := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK]
                step as ⟨four, hfour⟩
                split
                · rename_i hlt
                  have hklt : k.val < 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
                  step as ⟨vs, hvs⟩
                  split
                  · step as ⟨k2, hk2⟩; simp only [lift, bind_ok]; step as ⟨k1, hk1⟩
                    exact ⟨by omega, by omega, (fun h => by cases h), by omega⟩
                  · step as ⟨k1, hk1⟩
                    obtain ⟨he0, hseq, hprev⟩ := hinv rfl
                    refine ⟨by omega, by omega, fun _ => ⟨he0, hseq, fun m hm1 hm2 => ?_⟩, by omega⟩
                    by_cases hmk : m = k.val
                    · subst hmk
                      have es : vs = spec.global_stride_bytes.val[k.val]! := by
                        rw [hvs, getElem!_pos spec.global_stride_bytes.val k.val (by rw [Std.Array.length_eq]; scalar_tac)]
                      rw [← es]; scalar_tac
                    · exact hprev m hm1 (by omega)
                · rename_i hge
                  have hk4 : k.val = 4 := by simp [rime_ptx.rime_cute.copy.TMA_MAX_RANK] at hfour; scalar_tac
                  simp only [WP.spec_ok]
                  intro _; obtain ⟨he0, hseq, hprev⟩ := hinv rfl
                  exact ⟨he0, hseq, fun m hm1 hm2 => hprev m hm1 (by omega)⟩)
            ⟨le_refl _, by dsimp only; omega, fun h => ⟨h, hs_eq_of_none h, fun k h1 h2 => by dsimp only at h2; omega⟩⟩)
        intro err1 hloop1
        cases err1 with
        | some e => simp only [WP.spec_ok]
        | none =>
          obtain ⟨he0, hseq, hunused⟩ := hloop1 rfl
          simp only [WP.spec_ok]
          exact ⟨fun k hk => hact_s he0 k (by omega), fun k hk1 hk2 => hunused k (by omega) hk2⟩
      step with hstrides as ⟨rs, hrs⟩
      cases rs with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
      | Ok _ =>
        obtain ⟨hact_s, hunused_s⟩ := hrs
        simp only [bind_ok]
        -- Step 4: validate_tma_inner_box (panic-free, zero enum cross-product!)
        unfold codegen.tma.validate_tma_inner_box
        step with layout_spec spec.data_type spec.interleave spec.swizzle as ⟨supported, hs⟩
        cases supported
        case false => simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        simp only [↓reduceIte]
        have hib_tail :
            (do
              let i1 ← Array.index_usize spec.box_dim 0#usize
              let r ← rime_ptx.rime_cute.copy.TmaDataType.inner_box_bytes spec.data_type i1
              let cf ← core.result.Result.Insts.CoreOpsTry.branch r
              match cf with
              | core.ops.control_flow.ControlFlow.Continue val =>
                if val = 0#u64 then
                  ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.InnerBoxBytesInvalid val))
                else do
                  let b1 ← core.num.U64.is_multiple_of val req_align
                  if b1 = true then do
                    let b2 ← rime_ptx.rime_cute.copy.TmaInterleave.Insts.CoreCmpPartialEqTmaInterleave.eq
                      spec.interleave rime_ptx.rime_cute.copy.TmaInterleave.None
                    if b2 = true then do
                      let o ← rime_ptx.rime_cute.swizzle.TmaSwizzle.max_inner_box_bytes spec.swizzle
                      match o with
                      | none => ok (core.result.Result.Ok ())
                      | some swizzle_max =>
                        if val > swizzle_max then
                          ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.InnerBoxExceedsSwizzle val swizzle_max))
                        else ok (core.result.Result.Ok ())
                    else ok (core.result.Result.Ok ())
                  else ok (core.result.Result.Err (rime_ptx.rime_cute.copy.TmaSpecError.InnerBoxBytesInvalid val))
              | core.ops.control_flow.ControlFlow.Break residual =>
                core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                  Unit (core.convert.FromSame rime_ptx.rime_cute.copy.TmaSpecError) residual) ⦃ r =>
            match r with
            | .Err _ => True
            | .Ok () =>
              codegen.tma.target_supports_tma target = ok true ∧
              (spec.data_type = .U6x16Align16B → spec.interleave = .None) ∧
              packingValid spec ∧ CanonicalTmaSpec spec ∧
              (∀ addr, global_addr = some addr →
                addr.val ≠ 0 ∧ addr.val % addressAlignment spec = 0) ∧
              (∀ d < spec.rank.val,
                1 ≤ (spec.global_dim.val[d]!).val ∧ (spec.global_dim.val[d]!).val ≤ 2 ^ 32 ∧
                1 ≤ (spec.box_dim.val[d]!).val ∧ (spec.box_dim.val[d]!).val ≤ 256 ∧
                1 ≤ (spec.element_stride.val[d]!).val ∧ (spec.element_stride.val[d]!).val ≤ 8) ∧
              (∀ s, s + 1 < spec.rank.val →
                1 ≤ (spec.global_stride_bytes.val[s]!).val ∧
                (spec.global_stride_bytes.val[s]!).val < 2 ^ 40 ∧
                (spec.global_stride_bytes.val[s]!).val % addressAlignment spec = 0) ∧
              (∃ ib : ℕ,
                innerBoxBytes spec.data_type spec.box_dim.val[0]! = some ib ∧
                ib > 0 ∧
                ib % addressAlignment spec = 0 ∧
                (spec.interleave = .None →
                  ∀ sm, maxInnerBoxBytes spec.swizzle = some sm → ib ≤ sm)) ⦄ := by
          step as ⟨box0, hbox0⟩
          have hbox0_eq : box0 = spec.box_dim.val[0]! := by
            rw [hbox0, getElem!_pos spec.box_dim.val 0 (by rw [Std.Array.length_eq]; decide)]
          step as ⟨rb, hrb⟩
          cases rb with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry.branch,
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          | Ok val =>
            simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
            split
            · simp only [WP.spec_ok]
            · rename_i hv0
              have hvpos : val.val > 0 := by scalar_tac
              apply WP.spec_bind (core.num.U64.is_multiple_of.spec val req_align)
              intro b1 hb1
              cases b1
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte]
                have hvmod : val.val % addressAlignment spec = 0 := by
                  have h1 := hb1.mp rfl
                  rw [halign] at h1
                  simpa [hreq_pos] using h1
                step as ⟨b2, hb2⟩
                cases b2
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  have hil_ne : spec.interleave ≠ .None := by
                    intro heq; exact absurd (hb2.mpr heq) (by decide)
                  exact ⟨htma, hs rfl, hpacked, ⟨hr1, hr5, hunused_d, hunused_s⟩, haddr_ok, hact, hact_s,
                    ⟨val.val, by rw [← hbox0_eq]; exact hrb, hvpos, hvmod,
                      fun hnone => absurd hnone hil_ne⟩⟩
                · simp only [↓reduceIte]
                  step as ⟨om, hom⟩
                  cases om with
                  | none =>
                    simp only [WP.spec_ok]
                    exact ⟨htma, hs rfl, hpacked, ⟨hr1, hr5, hunused_d, hunused_s⟩, haddr_ok, hact, hact_s,
                      ⟨val.val, by rw [← hbox0_eq]; exact hrb, hvpos, hvmod,
                        fun _ sm hsm => by rw [← hom] at hsm; cases hsm⟩⟩
                  | some sm =>
                    dsimp only
                    split
                    · simp only [WP.spec_ok]
                    · rename_i hvle
                      simp only [WP.spec_ok]
                      exact ⟨htma, hs rfl, hpacked, ⟨hr1, hr5, hunused_d, hunused_s⟩, haddr_ok, hact, hact_s,
                        ⟨val.val, by rw [← hbox0_eq]; exact hrb, hvpos, hvmod,
                          fun _ sm' hsm' => by
                            rw [← hom] at hsm'
                            simp only [Option.map_some, Option.some.injEq] at hsm'
                            subst hsm'
                            scalar_tac⟩⟩
        exact hib_tail

end Rime.Ptx
