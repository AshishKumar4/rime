import RimeXla.Funs
import Rime.Canon.Slices
import Rime.Canon.Frame
import Rime.Canon.Digest

/-!
# XLA binary wire protocol & layout-permutation invariants (`rime_xla::wire`)

Unbounded Lean 4 proofs over every Aeneas-extracted wire function in `rime-xla`:
- `ArchSuffix::from_u8_opt`, `Dtype::from_u8_opt`, `Dtype::byte_width`, `AccumulateMode::to_u8`,
  `AccumulateMode::from_u8`: panic-free, exact discriminant bijections and positive widths.
- `DeviceTarget::to_target_sm`: panic-free, never silently promotes `Base` to `Accelerated`
  (`sm_*a`) or maps unrecognized SM tuples.
- `is_valid_minor_to_major`: panic-free on arbitrary rank and slice; returns `true` iff
  `rank ≤ 16`, `minor_to_major.length = rank`, every axis is `< rank`, and all axes are pairwise
  distinct (a permutation of `0..rank`).
- `KernelPlan::encode_fixed` & `KernelPlan::decode_checked`: panic-free on arbitrary inputs and
  exact inverse `decode_checked (encode_fixed plan) = Ok plan` for every `KernelPlan`.
-/

open Aeneas Aeneas.Std Result rime_xla Rime.Canon

namespace Rime.Xla

/-- Exact discriminant roundtrip for `ArchSuffix`. -/
theorem arch_suffix_from_u8_opt_spec (tag : Std.U8) :
    wire.ArchSuffix.from_u8_opt tag ⦃ r =>
      (r = some .Base ↔ tag.val = 0) ∧
      (r = some .Accelerated ↔ tag.val = 1) ∧
      (r = none ↔ tag.val ≠ 0 ∧ tag.val ≠ 1) ⦄ := by
  unfold wire.ArchSuffix.from_u8_opt
  have _ : (0#8#uscalar : Std.U8).val = 0 := by decide
  have _ : (1#8#uscalar : Std.U8).val = 1 := by decide
  split <;> simp_all [WP.spec_ok]

/-- Exact discriminant roundtrip for `Dtype`. -/
theorem dtype_from_u8_opt_spec (tag : Std.U8) :
    wire.Dtype.from_u8_opt tag ⦃ r =>
      (r.isSome ↔ 1 ≤ tag.val ∧ tag.val ≤ 12) ∧
      ∀ d, r = some d → (UScalar.cast .U8 (wire.Dtype.read_discriminant d)) = tag ⦄ := by
  unfold wire.Dtype.from_u8_opt
  have _ : (1#8#uscalar : Std.U8).val = 1 := by decide
  have _ : (2#8#uscalar : Std.U8).val = 2 := by decide
  have _ : (3#8#uscalar : Std.U8).val = 3 := by decide
  have _ : (4#8#uscalar : Std.U8).val = 4 := by decide
  have _ : (5#8#uscalar : Std.U8).val = 5 := by decide
  have _ : (6#8#uscalar : Std.U8).val = 6 := by decide
  have _ : (7#8#uscalar : Std.U8).val = 7 := by decide
  have _ : (8#8#uscalar : Std.U8).val = 8 := by decide
  have _ : (9#8#uscalar : Std.U8).val = 9 := by decide
  have _ : (10#8#uscalar : Std.U8).val = 10 := by decide
  have _ : (11#8#uscalar : Std.U8).val = 11 := by decide
  have _ : (12#8#uscalar : Std.U8).val = 12 := by decide
  split <;> simp_all [WP.spec_ok, wire.Dtype.read_discriminant, UScalar.cast]; omega

/-- Exact byte width of each `Dtype`. -/
def dtypeWidth : wire.Dtype → ℕ
  | .F8E4M3Fn | .F8E5M2 | .Pred | .U8 => 1
  | .Bf16 | .F16 => 2
  | .F32 | .S32 | .U32 => 4
  | .F64 | .S64 | .U64 => 8

/-- `Dtype::byte_width` never fails and returns each dtype's exact positive byte width. -/
theorem dtype_byte_width_spec (d : wire.Dtype) :
    wire.Dtype.byte_width d ⦃ w => w.val = dtypeWidth d ∧ 1 ≤ w.val ⦄ := by
  cases d <;> simp [wire.Dtype.byte_width, dtypeWidth, WP.spec_ok]

/-- Pure byte tag of `AccumulateMode` (matching `AccumulateMode::to_u8`). -/
def accumulateModeTag : wire.AccumulateMode → Std.U8
  | .None => 0#u8
  | .InplaceFp32 => 1#u8
  | .ResidualBf16 => 2#u8

/-- `AccumulateMode::to_u8` never panics and returns the exact canonical wire tag `0, 1, 2`. -/
@[step]
theorem accumulate_mode_to_u8_spec (m : wire.AccumulateMode) :
    wire.AccumulateMode.to_u8 m ⦃ b => b = accumulateModeTag m ⦄ := by
  cases m <;> simp [wire.AccumulateMode.to_u8, accumulateModeTag, WP.spec_ok]

/-- Exact discriminant roundtrip for `AccumulateMode`. -/
@[step]
theorem accumulate_mode_from_u8_spec (tag : Std.U8) :
    wire.AccumulateMode.from_u8 tag ⦃ r =>
      (r = some .None ↔ tag.val = 0) ∧
      (r = some .InplaceFp32 ↔ tag.val = 1) ∧
      (r = some .ResidualBf16 ↔ tag.val = 2) ∧
      ∀ m, r = some m → accumulateModeTag m = tag ⦄ := by
  unfold wire.AccumulateMode.from_u8
  have h0 : (0#8#uscalar : Std.U8).val = 0 := by decide
  have h1 : (1#8#uscalar : Std.U8).val = 1 := by decide
  have h2 : (2#8#uscalar : Std.U8).val = 2 := by decide
  split <;> simp_all [WP.spec_ok, accumulateModeTag]
  · exact scalar_eq_of_val (by simp [h0])
  · exact scalar_eq_of_val (by simp [h1])
  · exact scalar_eq_of_val (by simp [h2])

/-- `AccumulateMode::from_u8` inverts `accumulateModeTag`. -/
theorem accumulate_mode_from_u8_tag (m : wire.AccumulateMode) :
    wire.AccumulateMode.from_u8 (accumulateModeTag m) ⦃ r => r = some m ⦄ := by
  step with accumulate_mode_from_u8_spec (accumulateModeTag m) as ⟨r, h0, h1, h2, _⟩
  cases m <;> simp_all [accumulateModeTag]

/-- Whether a `TargetSm` is architecture-accelerated (`sm_*a`). -/
def isAccelSm : rime_xla.rime_facts.TargetSm → Bool
  | .Sm90a | .Sm100a | .Sm103a | .Sm110a | .Sm120a | .Sm121a => true
  | _ => false

/-- Whether an `ArchSuffix` is `Accelerated`. -/
def isAccelSuffix : wire.ArchSuffix → Bool
  | .Accelerated => true
  | .Base => false

/-- `DeviceTarget::to_target_sm` never panics, never emits a TPU target, and never promotes a
`Base` target to an accelerated (`sm_*a`) `TargetSm` (or vice versa). -/
theorem device_target_to_target_sm_spec (t : wire.DeviceTarget) :
    wire.DeviceTarget.to_target_sm t ⦃ r =>
      ∀ sm, r = some sm →
        isAccelSm sm = isAccelSuffix t.arch_suffix ∧
        match sm with
        | .TpuV2 | .TpuV3 | .TpuV4 | .TpuV5e | .TpuV5p | .TpuV6e | .Tpu7x => False
        | _ => True ⦄ := by
  unfold wire.DeviceTarget.to_target_sm
  split <;> (try split) <;> (try split) <;> simp_all [WP.spec_ok, isAccelSm, isAccelSuffix]

/-- Predicate characterizing a legal XLA `minor_to_major` layout permutation of `0..rank`. -/
def IsValidMinorToMajor (rank : ℕ) (m2m : Slice Std.U32) : Prop :=
  rank ≤ 16 ∧
  m2m.length = rank ∧
  (∀ j < rank, (get! m2m j).val < rank) ∧
  (∀ j₁ < rank, ∀ j₂ < rank, j₁ ≠ j₂ → (get! m2m j₁).val ≠ (get! m2m j₂).val)

private def SeenInv (rank : ℕ) (m2m : Slice Std.U32) (st : Std.U32 × Std.Usize) : Prop :=
  let (seen, i) := st
  i.val ≤ rank ∧
  (∀ k < 32, seen.bv.getLsbD k = true ↔ ∃ j < i.val, (get! m2m j).val = k) ∧
  (∀ j < i.val, (get! m2m j).val < rank) ∧
  (∀ j₁ < i.val, ∀ j₂ < i.val, j₁ ≠ j₂ → (get! m2m j₁).val ≠ (get! m2m j₂).val)

private theorem testBit_one_of_pos {d : ℕ} (hd : 0 < d) : Nat.testBit 1 d = false := by
  cases d with
  | zero => omega
  | succ m =>
    rw [Nat.testBit_succ]
    simp

private theorem shl1_getLsbD (axis : Std.U32) (k : ℕ) (hk : k < 32) :
    (1#32 <<< axis.val).getLsbD k = decide (k = axis.val) := by
  rw [BitVec.getLsbD_shiftLeft]
  by_cases hke : k = axis.val
  · subst hke; simp [hk]
  · by_cases hlt : k < axis.val
    · simp [hlt, hke]
    · have hgt : 0 < k - axis.val := by omega
      simp [hk, hlt, hke, BitVec.getLsbD_ofNat, testBit_one_of_pos hgt]

private theorem u32_and_shl1_eq_zero_iff (seen : Std.U32) (axis : Std.U32) (hax : axis.val < 32) :
    ((seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)) = 0#u32) ↔
      seen.bv.getLsbD axis.val = false := by
  constructor
  · intro heq
    have hbv : (seen.bv &&& (1#32 <<< axis.val)).getLsbD axis.val = (0#32).getLsbD axis.val := by
      have h0 : (seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)).bv = (0#u32).bv :=
        congrArg UScalar.bv heq
      exact congrArg (fun x => x.getLsbD axis.val) h0
    simp only [BitVec.getLsbD_and, shl1_getLsbD axis axis.val hax, decide_true, Bool.and_true,
      BitVec.getLsbD_zero] at hbv
    exact hbv
  · intro hfalse
    rw [UScalar.eq_equiv_bv_eq]
    apply BitVec.eq_of_getLsbD_eq
    intro k hk
    show (seen.bv &&& (1#32 <<< axis.val)).getLsbD k = (0#32).getLsbD k
    simp only [BitVec.getLsbD_and, shl1_getLsbD axis k hk, BitVec.getLsbD_zero]
    by_cases hke : k = axis.val
    · subst hke; simp [hfalse]
    · simp [hke]

/-- `is_valid_minor_to_major` never panics and returns `true` iff `minor_to_major` is a
permutation of `0..rank` with `rank ≤ 16`. -/
theorem is_valid_minor_to_major_spec (rank : Std.Usize) (minor_to_major : Slice Std.U32) :
    wire.is_valid_minor_to_major rank minor_to_major ⦃ ok_perm =>
      ok_perm = true ↔ IsValidMinorToMajor rank.val minor_to_major ⦄ := by
  unfold wire.is_valid_minor_to_major
  have hmax : wire.MAX_TENSOR_RANK.val = 16 := by simp [wire.MAX_TENSOR_RANK]
  split
  · rename_i hgt
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
    intro hvalid
    have : rank.val > 16 := by scalar_tac
    omega
  · rename_i hle
    have hr16 : rank.val ≤ 16 := by scalar_tac
    dsimp only
    split
    · rename_i hne
      simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
      intro hvalid
      have : minor_to_major.length ≠ rank.val := by
        intro hl
        have h1 : Slice.len minor_to_major = rank := scalar_eq_of_val (by simpa [Slice.len] using hl)
        simp [h1] at hne
      exact this hvalid.2.1
    · rename_i heq
      have hlen : minor_to_major.length = rank.val := by
        simpa [Slice.len] using heq
      unfold wire.is_valid_minor_to_major_loop
      apply loop.spec_decr_nat
        (fun (st : Std.U32 × Std.Usize) => rank.val - st.2.val)
        (SeenInv rank.val minor_to_major)
      · rintro ⟨seen, i⟩ ⟨hi, hseen, hlt, huniq⟩
        dsimp only at hi hseen hlt huniq ⊢
        unfold wire.is_valid_minor_to_major_loop.body
        dsimp only
        split
        · rename_i hilt
          have hival : i.val < rank.val := by
            have : i.val < minor_to_major.length := by simpa [Slice.len] using hilt
            omega
          step as ⟨axis, hax_eq⟩
          have hax_get : axis = get! minor_to_major i.val := by
            rw [hax_eq]; exact get!_eq minor_to_major i.val (by omega)
          simp only [lift, bind_ok]
          have hidx_val : (UScalar.cast .Usize axis).val = axis.val := cast_u32_usize axis
          split
          · rename_i hge
            simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
            intro hvalid
            have hax_ge : axis.val ≥ rank.val := by scalar_tac
            have := hvalid.2.2.1 i.val hival
            rw [← hax_get] at this
            omega
          · rename_i hax_lt_r
            have hax_lt : axis.val < rank.val := by scalar_tac
            have hax32 : axis.val < 32 := by omega
            step as ⟨bit, _, hbit_bv⟩
            have hbit_eq : bit = (UScalar.mk (1#32 <<< axis.val) : Std.U32) := by
              rw [UScalar.eq_equiv_bv_eq]; exact hbit_bv
            split
            · rename_i hdup
              simp only [WP.spec_ok, Bool.false_eq_true, false_iff, IsValidMinorToMajor]
              intro hvalid
              have hne0 : (seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)) ≠ 0#u32 := by
                rw [← hbit_eq]; simpa using hdup
              have hbit_true : seen.bv.getLsbD axis.val = true := by
                cases hgb : seen.bv.getLsbD axis.val
                · exfalso
                  exact hne0 ((u32_and_shl1_eq_zero_iff seen axis hax32).2 hgb)
                · rfl
              obtain ⟨j, hjlt, hjeq⟩ := (hseen axis.val hax32).1 hbit_true
              have hdistinct := hvalid.2.2.2 j (by omega) i.val hival (by omega)
              rw [← hax_get] at hdistinct
              exact hdistinct hjeq
            · rename_i hnodup
              have heq0 : (seen &&& (UScalar.mk (1#32 <<< axis.val) : Std.U32)) = 0#u32 := by
                rw [← hbit_eq]
                apply scalar_eq_of_val
                simpa [UScalar.val_and] using hnodup
              have hbit_false : seen.bv.getLsbD axis.val = false :=
                (u32_and_shl1_eq_zero_iff seen axis hax32).1 heq0
              have hfresh : ∀ j < i.val, (get! minor_to_major j).val ≠ axis.val := by
                intro j hj hjeq
                have ht : seen.bv.getLsbD axis.val = true := (hseen axis.val hax32).2 ⟨j, hj, hjeq⟩
                rw [hbit_false] at ht; contradiction
              step as ⟨i', hi'⟩
              refine ⟨⟨by omega, ?_, ?_, ?_⟩, by omega⟩
              · intro k hk
                show (seen.bv ||| bit.bv).getLsbD k = true ↔
                  ∃ j < i'.val, (get! minor_to_major j).val = k
                rw [BitVec.getLsbD_or, hbit_eq]
                simp only [shl1_getLsbD axis k hk, Bool.or_eq_true, decide_eq_true_eq, hseen k hk]
                constructor
                · rintro (⟨j, hj, hjeq⟩ | hke)
                  · exact ⟨j, by omega, hjeq⟩
                  · exact ⟨i.val, by omega, by rw [← hax_get, hke]⟩
                · rintro ⟨j, hj, hjeq⟩
                  by_cases hji : j < i.val
                  · left; exact ⟨j, hji, hjeq⟩
                  · right
                    have hjei : j = i.val := by omega
                    subst hjei; rw [← hax_get] at hjeq; exact hjeq.symm
              · intro j hj
                by_cases hji : j < i.val
                · exact hlt j hji
                · have hjei : j = i.val := by omega
                  subst hjei; rw [← hax_get]; exact hax_lt
              · intro j₁ hj₁ j₂ hj₂ hne
                by_cases h1 : j₁ < i.val <;> by_cases h2 : j₂ < i.val
                · exact huniq j₁ h1 j₂ h2 hne
                · have : j₂ = i.val := by omega
                  subst this; rw [← hax_get]; exact hfresh j₁ h1
                · have : j₁ = i.val := by omega
                  subst this; rw [← hax_get]; exact Ne.symm (hfresh j₂ h2)
                · omega
        · rename_i hge
          have hieq : i.val = rank.val := by
            have : ¬ (i.val < minor_to_major.length) := by simpa [Slice.len] using hge
            omega
          simp only [WP.spec_ok, true_iff, IsValidMinorToMajor]
          refine ⟨hr16, hlen, ?_, ?_⟩
          · intro j hj; exact hlt j (by omega)
          · intro j₁ hj₁ j₂ hj₂ hne; exact huniq j₁ (by omega) j₂ (by omega) hne
      · refine ⟨by scalar_tac, ?_, ?_, ?_⟩
        · intro k _
          have h0bv : U32.bv 0#u32 = 0#32 := rfl
          rw [h0bv]
          simp only [BitVec.getLsbD_zero, Bool.false_eq_true, false_iff, not_exists, not_and]
          intro j hj; scalar_tac
        · intro j hj; scalar_tac
        · intro j₁ hj₁; scalar_tac

/-- Little-endian byte lists for `u32` and `u64`. -/
def u32LeBytes (v : Std.U32) : List Std.U8 := (core.num.U32.to_le_bytes v).val
def u64LeBytes (v : Std.U64) : List Std.U8 := (core.num.U64.to_le_bytes v).val

private theorem u32LeBytes_length (v : Std.U32) : (u32LeBytes v).length = 4 := by
  simp [u32LeBytes]

private theorem u64LeBytes_length (v : Std.U64) : (u64LeBytes v).length = 8 := by
  simp [u64LeBytes]

private theorem le_unle : ∀ (bs : List ℕ), (∀ b ∈ bs, b < 256) → le bs.length (unle bs) = bs
  | [], _ => rfl
  | b :: bs, h => by
    have hb : b < 256 := h b (by simp)
    have hbs : ∀ x ∈ bs, x < 256 := fun x hx => h x (by simp [hx])
    simp only [List.length_cons, le, unle]
    rw [show (b + 256 * unle bs) % 256 = b by omega,
        show (b + 256 * unle bs) / 256 = unle bs by omega,
        le_unle bs hbs]

private theorem nat_or_shl8_eq_add {a b : ℕ} (ha : a < 256) :
    (a ||| (b <<< 8)) = a + 256 * b := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.add_comm]
  have ha8 : a < 2 ^ 8 := by omega
  rw [show 256 * b + a = 2 ^ 8 * b + a by omega]
  rw [Nat.testBit_two_pow_mul_add _ ha8]
  by_cases hi : i < 8
  · have hge : ¬ (8 ≤ i) := by omega
    simp [hi, hge]
  · have hge : 8 ≤ i := by omega
    have hzero : Nat.testBit a i = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le ha8 (Nat.pow_le_pow_right (by omega) hge))
    simp [hi, hge, hzero]

private theorem fromLEBytes_toNat : ∀ (bs : List (BitVec 8)),
    (BitVec.fromLEBytes bs).toNat = unle (bs.map BitVec.toNat)
  | [] => rfl
  | b :: bs => by
    simp only [BitVec.fromLEBytes, List.map_cons, unle, BitVec.toNat_or, BitVec.toNat_setWidth,
      BitVec.toNat_shiftLeft, List.length_cons]
    have hlen : 8 * (bs.length + 1) = 8 * bs.length + 8 := by omega
    have hpow : 2 ^ (8 * (bs.length + 1)) = 2 ^ (8 * bs.length) * 2 ^ 8 := by
      rw [hlen, pow_add]
    have h8le : 256 ≤ 2 ^ (8 * (bs.length + 1)) := by
      have h1 : 1 ≤ 2 ^ (8 * bs.length) := Nat.one_le_two_pow
      rw [hpow]; omega
    have hb_lt : b.toNat < 256 := b.isLt
    have hlo : b.toNat % 2 ^ (8 * (bs.length + 1)) = b.toNat :=
      Nat.mod_eq_of_lt (by omega)
    have hrest_lt : (BitVec.fromLEBytes bs).toNat < 2 ^ (8 * bs.length) :=
      (BitVec.fromLEBytes bs).isLt
    have hhi_w : (BitVec.fromLEBytes bs).toNat % 2 ^ (8 * (bs.length + 1)) =
        (BitVec.fromLEBytes bs).toNat := by
      apply Nat.mod_eq_of_lt
      rw [hpow]; omega
    have hhi_shl : ((BitVec.fromLEBytes bs).toNat <<< 8) % 2 ^ (8 * (bs.length + 1)) =
        (BitVec.fromLEBytes bs).toNat <<< 8 := by
      apply Nat.mod_eq_of_lt
      rw [Nat.shiftLeft_eq, hpow]
      exact Nat.mul_lt_mul_of_pos_right hrest_lt (by decide)
    rw [hlo, hhi_w, hhi_shl, nat_or_shl8_eq_add hb_lt, fromLEBytes_toNat bs]

private theorem from_le_bytes_u32 (v : Std.U32) :
    core.num.U32.from_le_bytes (core.num.U32.to_le_bytes v) = v := by
  apply scalar_eq_of_val
  simp only [core.num.U32.from_le_bytes, UScalar.val, BitVec.toNat_cast]
  have hval : (core.num.U32.to_le_bytes v).val = List.map (@UScalar.mk UScalarTy.U8) v.bv.toLEBytes := by
    simp [core.num.U32.to_le_bytes]
  rw [hval, List.map_map]
  have hid : (U8.bv ∘ @UScalar.mk UScalarTy.U8) = id := rfl
  rw [hid, List.map_id, fromLEBytes_toNat, Rime.Canon.toLEBytes_le 4 32 v.bv rfl]
  exact unle_le_of_lt (by have := v.bv.isLt; omega)

private theorem from_le_bytes_u64 (v : Std.U64) :
    core.num.U64.from_le_bytes (core.num.U64.to_le_bytes v) = v := by
  apply scalar_eq_of_val
  simp only [core.num.U64.from_le_bytes, UScalar.val, BitVec.toNat_cast]
  have hval : (core.num.U64.to_le_bytes v).val = List.map (@UScalar.mk UScalarTy.U8) v.bv.toLEBytes := by
    simp [core.num.U64.to_le_bytes]
  rw [hval, List.map_map]
  have hid : (U8.bv ∘ @UScalar.mk UScalarTy.U8) = id := rfl
  rw [hid, List.map_id, fromLEBytes_toNat, Rime.Canon.toLEBytes_le 8 64 v.bv rfl]
  exact unle_le_of_lt (by have := v.bv.isLt; omega)

private theorem u32_to_le_from_le (bs : Array Std.U8 4#usize) :
    u32LeBytes (core.num.U32.from_le_bytes bs) = bs.val := by
  have hmap : (u32LeBytes (core.num.U32.from_le_bytes bs)).map (·.val) = bs.val.map (·.val) := by
    have hval : (core.num.U32.from_le_bytes bs).val = unle (bs.val.map (·.val)) := by
      simp only [core.num.U32.from_le_bytes, UScalar.val, BitVec.toNat_cast]
      rw [fromLEBytes_toNat, List.map_map]; rfl
    have hto : u32LeBytes (core.num.U32.from_le_bytes bs) =
        List.map (@UScalar.mk UScalarTy.U8) (core.num.U32.from_le_bytes bs).bv.toLEBytes := by
      simp [u32LeBytes, core.num.U32.to_le_bytes]
    rw [hto, Rime.Canon.u32_le_bytes, hval]
    have hlen : (bs.val.map (·.val)).length = 4 := by simp
    exact (congrArg (fun n => le n _) hlen.symm).trans
      (le_unle _ (by intro x hx; rcases List.mem_map.1 hx with ⟨y, _, rfl⟩; scalar_tac))
  apply List.ext_getElem
  · have := congrArg List.length hmap; simpa using this
  · intro i h1 h2
    apply scalar_eq_of_val
    have := congrArg (fun l => l[i]?) hmap
    simpa [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2] using this

private theorem u64_to_le_from_le (bs : Array Std.U8 8#usize) :
    u64LeBytes (core.num.U64.from_le_bytes bs) = bs.val := by
  have hmap : (u64LeBytes (core.num.U64.from_le_bytes bs)).map (·.val) = bs.val.map (·.val) := by
    have hval : (core.num.U64.from_le_bytes bs).val = unle (bs.val.map (·.val)) := by
      simp only [core.num.U64.from_le_bytes, UScalar.val, BitVec.toNat_cast]
      rw [fromLEBytes_toNat, List.map_map]; rfl
    have hto : u64LeBytes (core.num.U64.from_le_bytes bs) =
        List.map (@UScalar.mk UScalarTy.U8) (core.num.U64.from_le_bytes bs).bv.toLEBytes := by
      simp [u64LeBytes, core.num.U64.to_le_bytes]
    rw [hto, Rime.Canon.u64_le_bytes, hval]
    have hlen : (bs.val.map (·.val)).length = 8 := by simp
    exact (congrArg (fun n => le n _) hlen.symm).trans
      (le_unle _ (by intro x hx; rcases List.mem_map.1 hx with ⟨y, _, rfl⟩; scalar_tac))
  apply List.ext_getElem
  · have := congrArg List.length hmap; simpa using this
  · intro i h1 h2
    apply scalar_eq_of_val
    have := congrArg (fun l => l[i]?) hmap
    simpa [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2] using this

@[step]
private theorem put_u32_le_spec (dst : Slice Std.U8) (off : Std.Usize) (v : Std.U32)
    (h : off.val + 4 ≤ dst.length) :
    wire.put_u32_le dst off v ⦃ dst' =>
      dst'.length = dst.length ∧
      (∀ k < 4, get! dst' (off.val + k) = (u32LeBytes v)[k]!) ∧
      (∀ j < dst.length, (j < off.val ∨ off.val + 4 ≤ j) → get! dst' j = get! dst j) ⦄ := by
  unfold wire.put_u32_le
  simp only [lift, bind_ok]
  step as ⟨b0, hb0⟩
  step as ⟨d1, hd1⟩
  have hl1 : d1.length = dst.length := by rw [hd1]; simp
  step as ⟨b1, hb1⟩
  step as ⟨o1, ho1⟩
  step as ⟨d2, hd2⟩
  have hl2 : d2.length = dst.length := by rw [hd2]; simp [hl1]
  step as ⟨b2, hb2⟩
  step as ⟨o2, ho2⟩
  step as ⟨d3, hd3⟩
  have hl3 : d3.length = dst.length := by rw [hd3]; simp [hl2]
  step as ⟨b3, hb3⟩
  step as ⟨o3, ho3⟩
  step as ⟨d4, hd4⟩
  have hl4 : d4.length = dst.length := by rw [hd4]; simp [hl3]
  have hget : ∀ j < dst.length, get! d4 j =
      if j = off.val + 3 then b3
      else if j = off.val + 2 then b2
      else if j = off.val + 1 then b1
      else if j = off.val then b0
      else get! dst j := by
    intro j _
    rw [hd4, get!_set _ _ _ _ (by omega), ho3]
    split
    · rfl
    · rw [hd3, get!_set _ _ _ _ (by omega), ho2]
      split
      · rfl
      · rw [hd2, get!_set _ _ _ _ (by omega), ho1]
        split
        · rfl
        · rw [hd1, get!_set _ _ _ _ (by omega)]
  refine ⟨hl4, ?_, ?_⟩
  · intro k hk
    rw [hget (off.val + k) (by omega)]
    have hk4 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
    rcases hk4 with rfl | rfl | rfl | rfl
    · simp [hb0, u32LeBytes]
    · simp [hb1, u32LeBytes]
    · simp [hb2, u32LeBytes]
    · simp [hb3, u32LeBytes]
  · intro j hj hrange
    rw [hget j hj]
    have h0 : j ≠ off.val := by omega
    have h1 : j ≠ off.val + 1 := by omega
    have h2 : j ≠ off.val + 2 := by omega
    have h3 : j ≠ off.val + 3 := by omega
    simp [h0, h1, h2, h3]

private def PutU64Inv (dst0 : Slice Std.U8) (off : ℕ) (b : Array Std.U8 8#usize)
    (st : Slice Std.U8 × Std.Usize) : Prop :=
  let (cur, i) := st
  i.val ≤ 8 ∧
  cur.length = dst0.length ∧
  (∀ k < i.val, get! cur (off + k) = b.val[k]!) ∧
  (∀ j < dst0.length, (j < off ∨ off + i.val ≤ j) → get! cur j = get! dst0 j)

@[step]
private theorem put_u64_le_spec (dst : Slice Std.U8) (off : Std.Usize) (v : Std.U64)
    (h : off.val + 8 ≤ dst.length) :
    wire.put_u64_le dst off v ⦃ dst' =>
      dst'.length = dst.length ∧
      (∀ k < 8, get! dst' (off.val + k) = (u64LeBytes v)[k]!) ∧
      (∀ j < dst.length, (j < off.val ∨ off.val + 8 ≤ j) → get! dst' j = get! dst j) ⦄ := by
  unfold wire.put_u64_le wire.put_u64_le_loop
  simp only [lift, bind_ok]
  set b := core.num.U64.to_le_bytes v
  apply loop.spec_decr_nat
    (fun (st : Slice Std.U8 × Std.Usize) => 8 - st.2.val)
    (PutU64Inv dst off.val b)
  · rintro ⟨cur, i⟩ ⟨hi, hlen, hwr, hrest⟩
    dsimp only at hi hlen hwr hrest ⊢
    unfold wire.put_u64_le_loop.body
    split
    · rename_i hilt
      have hival : i.val < 8 := by scalar_tac
      step as ⟨bi, hbi⟩
      step as ⟨oi, hoi⟩
      step as ⟨cur', hcur'⟩
      step as ⟨i', hi'⟩
      refine ⟨⟨by omega, by rw [hcur', set_length', hlen], ?_, ?_⟩, by omega⟩
      · intro k hk
        rw [hcur', get!_set _ _ _ _ (by omega), hoi]
        by_cases hki : k = i.val
        · subst hki; rw [if_pos' rfl, hbi, getElem!_pos]
        · rw [if_neg' (by omega)]; exact hwr k (by omega)
      · intro j hj hrange
        rw [hcur', get!_set _ _ _ _ (by omega), hoi]
        rw [if_neg' (by omega)]; exact hrest j hj (by omega)
    · rename_i hge
      have hieq : i.val = 8 := by scalar_tac
      simp only [WP.spec_ok]
      refine ⟨hlen, ?_, ?_⟩
      · intro k hk; exact hwr k (by omega)
      · intro j hj hr; exact hrest j hj (by omega)
  · refine ⟨by scalar_tac, rfl, ?_, ?_⟩
    · intro k hk; scalar_tac
    · intro j _ _; rfl

@[step]
private theorem get_u32_le_spec (src : Slice Std.U8) (off : Std.Usize)
    (h : off.val + 4 ≤ src.length) :
    wire.get_u32_le src off ⦃ r =>
      r = core.num.U32.from_le_bytes
        (Array.make 4#usize [get! src off.val, get! src (off.val + 1),
          get! src (off.val + 2), get! src (off.val + 3)]) ⦄ := by
  unfold wire.get_u32_le
  step as ⟨b0, hb0⟩
  step as ⟨o1, ho1⟩
  step as ⟨b1, hb1⟩
  step as ⟨o2, ho2⟩
  step as ⟨b2, hb2⟩
  step as ⟨o3, ho3⟩
  step as ⟨b3, hb3⟩
  have eq0 : b0 = get! src off.val := by rw [hb0, get!_eq src off.val (by omega)]
  have eq1 : b1 = get! src (off.val + 1) := by rw [hb1, get!_eq src o1.val (by omega), ho1]
  have eq2 : b2 = get! src (off.val + 2) := by rw [hb2, get!_eq src o2.val (by omega), ho2]
  have eq3 : b3 = get! src (off.val + 3) := by rw [hb3, get!_eq src o3.val (by omega), ho3]
  rw [eq0, eq1, eq2, eq3]

@[step]
private theorem get_u64_le_spec (src : Slice Std.U8) (off : Std.Usize)
    (h : off.val + 8 ≤ src.length) :
    wire.get_u64_le src off ⦃ r =>
      r = core.num.U64.from_le_bytes
        (Array.make 8#usize [get! src off.val, get! src (off.val + 1),
          get! src (off.val + 2), get! src (off.val + 3),
          get! src (off.val + 4), get! src (off.val + 5),
          get! src (off.val + 6), get! src (off.val + 7)]) ⦄ := by
  unfold wire.get_u64_le
  step as ⟨b0, hb0⟩
  step as ⟨o1, ho1⟩
  step as ⟨b1, hb1⟩
  step as ⟨o2, ho2⟩
  step as ⟨b2, hb2⟩
  step as ⟨o3, ho3⟩
  step as ⟨b3, hb3⟩
  step as ⟨o4, ho4⟩
  step as ⟨b4, hb4⟩
  step as ⟨o5, ho5⟩
  step as ⟨b5, hb5⟩
  step as ⟨o6, ho6⟩
  step as ⟨b6, hb6⟩
  step as ⟨o7, ho7⟩
  step as ⟨b7, hb7⟩
  have eq0 : b0 = get! src off.val := by rw [hb0, get!_eq src off.val (by omega)]
  have eq1 : b1 = get! src (off.val + 1) := by rw [hb1, get!_eq src o1.val (by omega), ho1]
  have eq2 : b2 = get! src (off.val + 2) := by rw [hb2, get!_eq src o2.val (by omega), ho2]
  have eq3 : b3 = get! src (off.val + 3) := by rw [hb3, get!_eq src o3.val (by omega), ho3]
  have eq4 : b4 = get! src (off.val + 4) := by rw [hb4, get!_eq src o4.val (by omega), ho4]
  have eq5 : b5 = get! src (off.val + 5) := by rw [hb5, get!_eq src o5.val (by omega), ho5]
  have eq6 : b6 = get! src (off.val + 6) := by rw [hb6, get!_eq src o6.val (by omega), ho6]
  have eq7 : b7 = get! src (off.val + 7) := by rw [hb7, get!_eq src o7.val (by omega), ho7]
  rw [eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7]

private theorem get_u32_le_of_eq (src : Slice Std.U8) (off : Std.Usize) (v : Std.U32)
    (h : off.val + 4 ≤ src.length)
    (hbytes : ∀ k < 4, get! src (off.val + k) = (u32LeBytes v)[k]!) :
    wire.get_u32_le src off ⦃ r => r = v ⦄ := by
  step with get_u32_le_spec src off h as ⟨r, hr⟩
  have ha : Array.make 4#usize [get! src off.val, get! src (off.val + 1),
      get! src (off.val + 2), get! src (off.val + 3)] = core.num.U32.to_le_bytes v := by
    apply Std.Array.ext
    have hb0 : get! src off.val = (u32LeBytes v)[0]! := by simpa using hbytes 0 (by omega)
    have hlen : (core.num.U32.to_le_bytes v).val.length = 4 := u32LeBytes_length v
    match hm : (core.num.U32.to_le_bytes v).val with
    | [a0, a1, a2, a3] =>
      simp only [Array.make, hb0, hbytes 1 (by omega), hbytes 2 (by omega),
        hbytes 3 (by omega), u32LeBytes, hm]; rfl
    | [] | [_] | [_, _] | [_, _, _] | _ :: _ :: _ :: _ :: _ :: _ => simp [hm] at hlen
  rw [hr, ha, from_le_bytes_u32]

private theorem get_u64_le_of_eq (src : Slice Std.U8) (off : Std.Usize) (v : Std.U64)
    (h : off.val + 8 ≤ src.length)
    (hbytes : ∀ k < 8, get! src (off.val + k) = (u64LeBytes v)[k]!) :
    wire.get_u64_le src off ⦃ r => r = v ⦄ := by
  step with get_u64_le_spec src off h as ⟨r, hr⟩
  have ha : Array.make 8#usize [get! src off.val, get! src (off.val + 1),
      get! src (off.val + 2), get! src (off.val + 3),
      get! src (off.val + 4), get! src (off.val + 5),
      get! src (off.val + 6), get! src (off.val + 7)] = core.num.U64.to_le_bytes v := by
    apply Std.Array.ext
    have hb0 : get! src off.val = (u64LeBytes v)[0]! := by simpa using hbytes 0 (by omega)
    have hlen : (core.num.U64.to_le_bytes v).val.length = 8 := u64LeBytes_length v
    match hm : (core.num.U64.to_le_bytes v).val with
    | [a0, a1, a2, a3, a4, a5, a6, a7] =>
      simp only [Array.make, hb0, hbytes 1 (by omega), hbytes 2 (by omega),
        hbytes 3 (by omega), hbytes 4 (by omega), hbytes 5 (by omega),
        hbytes 6 (by omega), hbytes 7 (by omega), u64LeBytes, hm]; rfl
    | [] | [_] | [_, _] | [_, _, _] | [_, _, _, _] | [_, _, _, _, _]
    | [_, _, _, _, _, _] | [_, _, _, _, _, _, _]
    | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ => simp [hm] at hlen
  rw [hr, ha, from_le_bytes_u64]

/-- Exact canonical 36-byte layout of `KernelPlan::encode_fixed`, anchored directly to
exported `MAGIC_KERNEL_PLAN` (`MAGIC_KERNEL_PLAN_LE`) and `RIME_XLA_ABI_VERSION`. -/
def EncodedKernelPlan (plan : wire.KernelPlan) (out : Array Std.U8 36#usize) : Prop :=
  match plan with
  | .GemmBf16Leaf m n k ta tb acc =>
    (∀ j < 4, out.val[j]! = (u32LeBytes wire.MAGIC_KERNEL_PLAN_LE)[j]!) ∧
    (∀ j < 4, out.val[4 + j]! = (u32LeBytes RIME_XLA_ABI_VERSION)[j]!) ∧
    out.val[8]! = 1#u8 ∧
    (∀ j < 8, out.val[9 + j]! = (u64LeBytes m)[j]!) ∧
    (∀ j < 8, out.val[17 + j]! = (u64LeBytes n)[j]!) ∧
    (∀ j < 8, out.val[25 + j]! = (u64LeBytes k)[j]!) ∧
    out.val[33]! = (if ta then 1#u8 else 0#u8) ∧
    out.val[34]! = (if tb then 1#u8 else 0#u8) ∧
    out.val[35]! = accumulateModeTag acc

/-- The little-endian bytes of `MAGIC_KERNEL_PLAN_LE` are exactly `MAGIC_KERNEL_PLAN`. -/
theorem magic_kernel_plan_le_bytes :
    u32LeBytes wire.MAGIC_KERNEL_PLAN_LE = wire.MAGIC_KERNEL_PLAN.val := by
  unfold wire.MAGIC_KERNEL_PLAN_LE
  exact u32_to_le_from_le wire.MAGIC_KERNEL_PLAN

/-- `KernelPlan::encode_fixed` never panics and writes the exact 36-byte canonical frame. -/
@[step]
theorem kernel_plan_encode_fixed_spec (plan : wire.KernelPlan) :
    wire.KernelPlan.encode_fixed plan ⦃ out => EncodedKernelPlan plan out ⦄ := by
  cases plan with
  | GemmBf16Leaf m n k ta tb acc =>
    unfold wire.KernelPlan.encode_fixed
    simp only [lift, bind_ok]
    set o0 := Array.repeat 36#usize 0#u8
    have hto0 : (Array.to_slice_mut o0).1.length = 36 := by simp [Array.to_slice_mut, Slice.length]
    rw [show o0.to_slice_mut = (o0.to_slice_mut.1, o0.to_slice_mut.2) from rfl]
    step with put_u32_le_spec (Array.to_slice_mut o0).1 0#usize wire.MAGIC_KERNEL_PLAN_LE (by scalar_tac)
      as ⟨s0, hs0l, hs0w, _⟩
    set o4 := (Array.to_slice_mut o0).2 s0
    have ho4_get : ∀ j < 36, o4.val[j]! = get! s0 j := by
      intro j _; simp [o4, Array.to_slice_mut, Array.from_slice, get!, hs0l]
    have hto4 : (Array.to_slice_mut o4).1.length = 36 := by simp [Array.to_slice_mut, Slice.length]
    rw [show o4.to_slice_mut = (o4.to_slice_mut.1, o4.to_slice_mut.2) from rfl]
    step with put_u32_le_spec (Array.to_slice_mut o4).1 4#usize RIME_XLA_ABI_VERSION (by scalar_tac)
      as ⟨s1, hs1l, hs1w, hs1r⟩
    set o5 := (Array.to_slice_mut o4).2 s1
    have ho5_get : ∀ j < 36, o5.val[j]! = get! s1 j := by
      intro j _; simp [o5, Array.to_slice_mut, Array.from_slice, get!, hs1l]
    step as ⟨o6, ho6⟩
    have hto6 : (Array.to_slice_mut o6).1.length = 36 := by simp [Array.to_slice_mut, Slice.length]
    rw [show o6.to_slice_mut = (o6.to_slice_mut.1, o6.to_slice_mut.2) from rfl]
    step with put_u64_le_spec (Array.to_slice_mut o6).1 9#usize m (by scalar_tac)
      as ⟨s3, hs3l, hs3w, hs3r⟩
    set o7 := (Array.to_slice_mut o6).2 s3
    have ho7_get : ∀ j < 36, o7.val[j]! = get! s3 j := by
      intro j _; simp [o7, Array.to_slice_mut, Array.from_slice, get!, hs3l]
    have hto7 : (Array.to_slice_mut o7).1.length = 36 := by simp [Array.to_slice_mut, Slice.length]
    rw [show o7.to_slice_mut = (o7.to_slice_mut.1, o7.to_slice_mut.2) from rfl]
    step with put_u64_le_spec (Array.to_slice_mut o7).1 17#usize n (by scalar_tac)
      as ⟨s5, hs5l, hs5w, hs5r⟩
    set o8 := (Array.to_slice_mut o7).2 s5
    have ho8_get : ∀ j < 36, o8.val[j]! = get! s5 j := by
      intro j _; simp [o8, Array.to_slice_mut, Array.from_slice, get!, hs5l]
    have hto8 : (Array.to_slice_mut o8).1.length = 36 := by simp [Array.to_slice_mut, Slice.length]
    rw [show o8.to_slice_mut = (o8.to_slice_mut.1, o8.to_slice_mut.2) from rfl]
    step with put_u64_le_spec (Array.to_slice_mut o8).1 25#usize k (by scalar_tac)
      as ⟨s7, hs7l, hs7w, hs7r⟩
    set o9 := (Array.to_slice_mut o8).2 s7
    have ho9_get : ∀ j < 36, o9.val[j]! = get! s7 j := by
      intro j _; simp [o9, Array.to_slice_mut, Array.from_slice, get!, hs7l]
    have hta_step : (if ta then ok (o9, 1#u8) else ok (o9, 0#u8)) =
        ok (o9, if ta then 1#u8 else 0#u8) := by cases ta <;> rfl
    have htb_step : (if tb then ok 1#u8 else ok 0#u8) = ok (if tb then 1#u8 else 0#u8) := by
      cases tb <;> rfl
    rw [hta_step, bind_ok]
    step as ⟨o10, ho10⟩
    rw [htb_step, bind_ok]
    step as ⟨o11, ho11⟩
    step as ⟨accb, haccb⟩
    rw [haccb]
    step as ⟨o12, ho12⟩
    have hback : ∀ j < 33, o12.val[j]! = o9.val[j]! := by
      intro j hj
      rw [ho12, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac),
        ho11, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac),
        ho10, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac)]
    have hback25 : ∀ j < 25, o9.val[j]! = o8.val[j]! := by
      intro j hj
      have hj' : j < ((o6.to_slice_mut.2 s3).to_slice_mut.2 s5).to_slice_mut.1.length := by
        change j < o8.to_slice_mut.1.length; omega
      rw [ho9_get j (by omega), hs7r j hj' (by scalar_tac)]
      change get! o8.to_slice_mut.1 j = o8.val[j]!
      simp [Array.to_slice_mut, get!]
    have hback17 : ∀ j < 17, o8.val[j]! = o7.val[j]! := by
      intro j hj
      have hj' : j < (o6.to_slice_mut.2 s3).to_slice_mut.1.length := by
        change j < o7.to_slice_mut.1.length; omega
      rw [ho8_get j (by omega), hs5r j hj' (by scalar_tac)]
      change get! o7.to_slice_mut.1 j = o7.val[j]!
      simp [Array.to_slice_mut, get!]
    have hback9 : ∀ j < 9, o7.val[j]! = o6.val[j]! := by
      intro j hj
      rw [ho7_get j (by omega), hs3r j (by omega) (by scalar_tac)]
      simp [Array.to_slice_mut, get!]
    have hback8 : ∀ j < 8, o6.val[j]! = o5.val[j]! := by
      intro j hj
      rw [ho6, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac)]
    have hback4 : ∀ j < 4, o5.val[j]! = o4.val[j]! := by
      intro j hj
      have hj' : j < (o0.to_slice_mut.2 s0).to_slice_mut.1.length := by
        change j < o4.to_slice_mut.1.length; omega
      rw [ho5_get j (by omega), hs1r j hj' (by scalar_tac)]
      change get! o4.to_slice_mut.1 j = o4.val[j]!
      simp [Array.to_slice_mut, get!]
    simp only [EncodedKernelPlan]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro j hj
      rw [hback j (by omega), hback25 j (by omega), hback17 j (by omega),
        hback9 j (by omega), hback8 j (by omega), hback4 j (by omega), ho4_get j (by omega)]
      simpa using hs0w j hj
    · intro j hj
      rw [hback (4 + j) (by omega), hback25 (4 + j) (by omega), hback17 (4 + j) (by omega),
        hback9 (4 + j) (by omega), hback8 (4 + j) (by omega), ho5_get (4 + j) (by omega)]
      simpa using hs1w j hj
    · rw [hback 8 (by omega), hback25 8 (by omega), hback17 8 (by omega),
        hback9 8 (by omega), ho6, array_get!_set _ _ _ _ (by simp)]; rfl
    · intro j hj
      rw [hback (9 + j) (by omega), hback25 (9 + j) (by omega), hback17 (9 + j) (by omega),
        ho7_get (9 + j) (by omega)]
      simpa using hs3w j hj
    · intro j hj
      rw [hback (17 + j) (by omega), hback25 (17 + j) (by omega), ho8_get (17 + j) (by omega)]
      simpa using hs5w j hj
    · intro j hj
      rw [hback (25 + j) (by omega), ho9_get (25 + j) (by omega)]
      simpa using hs7w j hj
    · rw [ho12, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac),
        ho11, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac),
        ho10, array_get!_set _ _ _ _ (by simp)]; rfl
    · rw [ho12, array_get!_set _ _ _ _ (by simp), if_neg' (by scalar_tac),
        ho11, array_get!_set _ _ _ _ (by simp)]; rfl
    · rw [ho12, array_get!_set _ _ _ _ (by simp)]; rfl

private theorem get_u32_le_bytes_eq (bytes : Slice Std.U8) (off : Std.Usize) (v : Std.U32)
    (hv : v = core.num.U32.from_le_bytes (Array.make 4#usize [get! bytes off.val,
      get! bytes (off.val + 1), get! bytes (off.val + 2), get! bytes (off.val + 3)])) :
    ∀ j < 4, (u32LeBytes v)[j]! = get! bytes (off.val + j) := by
  intro j hj
  rw [hv, u32_to_le_from_le]
  have hj4 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases hj4 with rfl | rfl | rfl | rfl <;> rfl

private theorem get_u64_le_bytes_eq (bytes : Slice Std.U8) (off : Std.Usize) (v : Std.U64)
    (hv : v = core.num.U64.from_le_bytes (Array.make 8#usize [get! bytes off.val,
      get! bytes (off.val + 1), get! bytes (off.val + 2), get! bytes (off.val + 3),
      get! bytes (off.val + 4), get! bytes (off.val + 5), get! bytes (off.val + 6),
      get! bytes (off.val + 7)])) :
    ∀ j < 8, (u64LeBytes v)[j]! = get! bytes (off.val + j) := by
  intro j hj
  rw [hv, u64_to_le_from_le]
  have hj8 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 := by omega
  rcases hj8 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

private theorem encoded_eq_bytes_of_fields (bytes : Slice Std.U8) (hlen : bytes.val.length = 36)
    (m n k : Std.U64) (ta tb : Bool) (acc : wire.AccumulateMode)
    (h0 : ∀ j < 4, (u32LeBytes wire.MAGIC_KERNEL_PLAN_LE)[j]! = get! bytes j)
    (h4 : ∀ j < 4, (u32LeBytes RIME_XLA_ABI_VERSION)[j]! = get! bytes (4 + j))
    (h8 : get! bytes 8 = 1#u8)
    (hm : ∀ j < 8, (u64LeBytes m)[j]! = get! bytes (9 + j))
    (hn : ∀ j < 8, (u64LeBytes n)[j]! = get! bytes (17 + j))
    (hk : ∀ j < 8, (u64LeBytes k)[j]! = get! bytes (25 + j))
    (h33 : get! bytes 33 = if ta then 1#u8 else 0#u8)
    (h34 : get! bytes 34 = if tb then 1#u8 else 0#u8)
    (h35 : get! bytes 35 = accumulateModeTag acc) :
    wire.KernelPlan.encode_fixed (wire.KernelPlan.GemmBf16Leaf m n k ta tb acc) ⦃ enc =>
      enc.val = bytes.val ⦄ := by
  apply WP.spec_mono (kernel_plan_encode_fixed_spec (.GemmBf16Leaf m n k ta tb acc))
  intro enc henc
  rcases henc with ⟨f0, f4, f8, fm, fn, fk, f33, f34, f35⟩
  apply List.ext_getElem
  · simp [hlen]
  · intro i hi1 hi2
    have heq : enc.val[i]! = get! bytes i := by
      by_cases lt4 : i < 4
      · rw [f0 i lt4, h0 i lt4]
      · by_cases lt8 : i < 8
        · have hf := f4 (i - 4) (by omega)
          have hb := h4 (i - 4) (by omega)
          simpa [show 4 + (i - 4) = i by omega] using hf.trans hb
        · by_cases eq8 : i = 8
          · subst eq8; rw [f8, h8]
          · by_cases lt17 : i < 17
            · have hf := fm (i - 9) (by omega)
              have hb := hm (i - 9) (by omega)
              simpa [show 9 + (i - 9) = i by omega] using hf.trans hb
            · by_cases lt25 : i < 25
              · have hf := fn (i - 17) (by omega)
                have hb := hn (i - 17) (by omega)
                simpa [show 17 + (i - 17) = i by omega] using hf.trans hb
              · by_cases lt33 : i < 33
                · have hf := fk (i - 25) (by omega)
                  have hb := hk (i - 25) (by omega)
                  simpa [show 25 + (i - 25) = i by omega] using hf.trans hb
                · by_cases eq33 : i = 33
                  · subst eq33; rw [f33, h33]
                  · by_cases eq34 : i = 34
                    · subst eq34; rw [f34, h34]
                    · have eq35 : i = 35 := by omega
                      subst eq35; rw [f35, h35]
    rw [← getElem!_pos enc.val i hi1, heq, ← get!_eq bytes i hi2]

/-- `KernelPlan::decode_checked` never panics on ANY byte slice, rejects truncation and trailing
bytes, and is a canonical right inverse to `encode_fixed`: every accepted byte slice re-encodes
byte-for-byte identically. -/
theorem kernel_plan_decode_checked_spec (bytes : Slice Std.U8) :
    wire.KernelPlan.decode_checked bytes ⦃ res =>
      (bytes.length ≠ 36 → ∀ p, res ≠ core.result.Result.Ok p) ∧
      ∀ p, res = core.result.Result.Ok p →
        wire.KernelPlan.encode_fixed p ⦃ enc => enc.val = bytes.val ⦄ ⦄ := by
  unfold wire.KernelPlan.decode_checked
  have hlen36 : wire.KERNEL_PLAN_GEMM_LEAF_BYTES.val = 36 := by
    simp [wire.KERNEL_PLAN_GEMM_LEAF_BYTES]
  dsimp only
  split
  · simp [WP.spec_ok]
  · rename_i hge9
    have hl9 : 9 ≤ bytes.length := by scalar_tac
    step with get_u32_le_spec bytes 0#usize (by scalar_tac) as ⟨mag, hmag⟩
    split
    · simp [WP.spec_ok]
    · rename_i hmag_eq
      have hmag' : mag = wire.MAGIC_KERNEL_PLAN_LE := by scalar_tac
      step with get_u32_le_spec bytes 4#usize (by scalar_tac) as ⟨ver, hver⟩
      split
      · simp [WP.spec_ok]
      · rename_i hver_eq
        have hver' : ver = RIME_XLA_ABI_VERSION := by scalar_tac
        step as ⟨tag, htag⟩
        split
        · split
          · simp [WP.spec_ok]
          · rename_i hge36
            have hl36 : 36 ≤ bytes.length := by scalar_tac
            split
            · simp [WP.spec_ok]
            · rename_i hle36
              have hle : bytes.length ≤ 36 := by scalar_tac
              have hbl : bytes.val.length = 36 := by change bytes.length = 36; omega
              have hbl' : bytes.length = 36 := hbl
              step with get_u64_le_spec bytes 9#usize (by scalar_tac) as ⟨m, hm⟩
              step with get_u64_le_spec bytes 17#usize (by scalar_tac) as ⟨n, hn⟩
              step with get_u64_le_spec bytes 25#usize (by scalar_tac) as ⟨k, hk⟩
              have hb0 := get_u32_le_bytes_eq bytes 0#usize wire.MAGIC_KERNEL_PLAN_LE
                (by rw [← hmag']; exact hmag)
              have hb4 := get_u32_le_bytes_eq bytes 4#usize RIME_XLA_ABI_VERSION
                (by rw [← hver']; exact hver)
              have hb8 : get! bytes 8 = 1#u8 := by
                rw [← get!_eq bytes 8 (by omega), ← htag]; decide
              have hbm := get_u64_le_bytes_eq bytes 9#usize m hm
              have hbn := get_u64_le_bytes_eq bytes 17#usize n hn
              have hbk := get_u64_le_bytes_eq bytes 25#usize k hk
              step as ⟨b33, hb33⟩
              have hb33' : get! bytes 33 = b33 := (get!_eq bytes 33 (by omega)).symm.trans hb33.symm
              unfold wire.parse_wire_bool
              split
              · simp only [bind_ok, core.result.Result.Insts.CoreOpsTry.branch]
                step as ⟨b34, hb34⟩
                have hb34' : get! bytes 34 = b34 := (get!_eq bytes 34 (by omega)).symm.trans hb34.symm
                split
                · simp only [bind_ok]
                  step as ⟨b35, hb35⟩
                  have hb35' : get! bytes 35 = b35 := (get!_eq bytes 35 (by omega)).symm.trans hb35.symm
                  step with accumulate_mode_from_u8_spec b35 as ⟨acc, _, _, _, hacc_tag⟩
                  cases acc with
                  | none => simp [WP.spec_ok]
                  | some mode =>
                    simp only [WP.spec_ok]
                    refine ⟨fun h => absurd hbl' h, ?_⟩
                    intro p hp; injection hp with hp'; subst hp'
                    exact encoded_eq_bytes_of_fields bytes hbl m n k false false mode
                      (by simpa using hb0) (by simpa using hb4) hb8 (by simpa using hbm)
                      (by simpa using hbn) (by simpa using hbk)
                      (by rw [hb33']; decide) (by rw [hb34']; decide)
                      (by rw [hb35', (hacc_tag mode rfl).symm])
                · simp only [bind_ok]
                  step as ⟨b35, hb35⟩
                  have hb35' : get! bytes 35 = b35 := (get!_eq bytes 35 (by omega)).symm.trans hb35.symm
                  step with accumulate_mode_from_u8_spec b35 as ⟨acc, _, _, _, hacc_tag⟩
                  cases acc with
                  | none => simp [WP.spec_ok]
                  | some mode =>
                    simp only [WP.spec_ok]
                    refine ⟨fun h => absurd hbl' h, ?_⟩
                    intro p hp; injection hp with hp'; subst hp'
                    exact encoded_eq_bytes_of_fields bytes hbl m n k false true mode
                      (by simpa using hb0) (by simpa using hb4) hb8 (by simpa using hbm)
                      (by simpa using hbn) (by simpa using hbk)
                      (by rw [hb33']; decide) (by rw [hb34']; decide)
                      (by rw [hb35', (hacc_tag mode rfl).symm])
                · simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
                    WP.spec_ok]
              · simp only [bind_ok, core.result.Result.Insts.CoreOpsTry.branch]
                step as ⟨b34, hb34⟩
                have hb34' : get! bytes 34 = b34 := (get!_eq bytes 34 (by omega)).symm.trans hb34.symm
                split
                · simp only [bind_ok]
                  step as ⟨b35, hb35⟩
                  have hb35' : get! bytes 35 = b35 := (get!_eq bytes 35 (by omega)).symm.trans hb35.symm
                  step with accumulate_mode_from_u8_spec b35 as ⟨acc, _, _, _, hacc_tag⟩
                  cases acc with
                  | none => simp [WP.spec_ok]
                  | some mode =>
                    simp only [WP.spec_ok]
                    refine ⟨fun h => absurd hbl' h, ?_⟩
                    intro p hp; injection hp with hp'; subst hp'
                    exact encoded_eq_bytes_of_fields bytes hbl m n k true false mode
                      (by simpa using hb0) (by simpa using hb4) hb8 (by simpa using hbm)
                      (by simpa using hbn) (by simpa using hbk)
                      (by rw [hb33']; decide) (by rw [hb34']; decide)
                      (by rw [hb35', (hacc_tag mode rfl).symm])
                · simp only [bind_ok]
                  step as ⟨b35, hb35⟩
                  have hb35' : get! bytes 35 = b35 := (get!_eq bytes 35 (by omega)).symm.trans hb35.symm
                  step with accumulate_mode_from_u8_spec b35 as ⟨acc, _, _, _, hacc_tag⟩
                  cases acc with
                  | none => simp [WP.spec_ok]
                  | some mode =>
                    simp only [WP.spec_ok]
                    refine ⟨fun h => absurd hbl' h, ?_⟩
                    intro p hp; injection hp with hp'; subst hp'
                    exact encoded_eq_bytes_of_fields bytes hbl m n k true true mode
                      (by simpa using hb0) (by simpa using hb4) hb8 (by simpa using hbm)
                      (by simpa using hbn) (by simpa using hbk)
                      (by rw [hb33']; decide) (by rw [hb34']; decide)
                      (by rw [hb35', (hacc_tag mode rfl).symm])
                · simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
                    WP.spec_ok]
              · simp [core.result.Result.Insts.CoreOpsTry.branch,
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
                  WP.spec_ok]
        · simp [WP.spec_ok]

/-- Exact roundtrip: decoding any `KernelPlan::encode_fixed` output returns `Ok plan`. -/
theorem kernel_plan_roundtrip_spec (plan : wire.KernelPlan) :
    (do
      let encoded ← wire.KernelPlan.encode_fixed plan
      wire.KernelPlan.decode_checked (Array.to_slice encoded)) ⦃ res =>
        res = core.result.Result.Ok plan ⦄ := by
  step with kernel_plan_encode_fixed_spec plan as ⟨out, hout⟩
  cases plan with
  | GemmBf16Leaf m n k ta tb acc =>
    rcases hout with ⟨h0, h4, h8, hm, hn, hk, h33, h34, h35⟩
    set s := Array.to_slice out
    have hslen : s.length = 36 := by simp [s, Array.to_slice, Slice.length]
    have hsget : ∀ j < 36, get! s j = out.val[j]! := by
      intro j _; simp [s, Array.to_slice, get!]
    have hlen_us : Slice.len s = 36#usize := by
      apply scalar_eq_of_val; simpa [Slice.len] using hslen
    have h36 : wire.KERNEL_PLAN_GEMM_LEAF_BYTES = 36#usize := by
      simp [wire.KERNEL_PLAN_GEMM_LEAF_BYTES]
    unfold wire.KernelPlan.decode_checked
    dsimp only
    rw [hlen_us, h36]
    simp only [show ¬ (36#usize < 9#usize) by decide, ↓reduceIte]
    step with get_u32_le_of_eq s 0#usize wire.MAGIC_KERNEL_PLAN_LE (by scalar_tac)
      (fun j hj => by rw [show (0#usize).val + j = j by scalar_tac, hsget j (by omega)]; exact h0 j hj)
      as ⟨mag, hmag⟩
    have hne_mag : (wire.MAGIC_KERNEL_PLAN_LE != wire.MAGIC_KERNEL_PLAN_LE) = false := by
      simp
    rw [hmag, hne_mag]
    simp only [Bool.false_eq_true, ↓reduceIte]
    step with get_u32_le_of_eq s 4#usize RIME_XLA_ABI_VERSION (by scalar_tac)
      (fun j hj => by rw [show (4#usize).val + j = 4 + j by scalar_tac, hsget (4 + j) (by omega)]; exact h4 j hj)
      as ⟨ver, hver⟩
    have hne_ver : (RIME_XLA_ABI_VERSION != RIME_XLA_ABI_VERSION) = false := by
      simp [RIME_XLA_ABI_VERSION]
    rw [hver, hne_ver]
    simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨b8, hb8⟩
    have eb8 : b8 = 1#u8 := by rw [hb8, get!_eq s 8 (by omega), hsget 8 (by omega), h8]
    rw [eb8]
    split
    · simp only [show ¬ (36#usize < 36#usize) by decide, ↓reduceIte]
      step with get_u64_le_of_eq s 9#usize m (by scalar_tac)
        (fun j hj => by rw [show (9#usize).val + j = 9 + j by scalar_tac, hsget (9 + j) (by omega)]; exact hm j hj)
        as ⟨m', hm'⟩
      step with get_u64_le_of_eq s 17#usize n (by scalar_tac)
        (fun j hj => by rw [show (17#usize).val + j = 17 + j by scalar_tac, hsget (17 + j) (by omega)]; exact hn j hj)
        as ⟨n', hn'⟩
      step with get_u64_le_of_eq s 25#usize k (by scalar_tac)
        (fun j hj => by rw [show (25#usize).val + j = 25 + j by scalar_tac, hsget (25 + j) (by omega)]; exact hk j hj)
        as ⟨k', hk'⟩
      have hparse_bool : ∀ (b : Bool),
          wire.parse_wire_bool (if b then 1#u8 else 0#u8) = ok (core.result.Result.Ok b) := by
        intro b
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          unfold wire.parse_wire_bool
          split
          · rfl
          · rename_i h; exfalso; exact absurd h (by decide)
          · rename_i h _; exfalso; exact h (by decide)
        · simp only [↓reduceIte]
          unfold wire.parse_wire_bool
          split
          · rename_i h; exfalso; exact absurd h (by decide)
          · rfl
          · rename_i _ h; exfalso; exact h (by decide)
      step as ⟨b33, hb33⟩
      have eb33 : b33 = (if ta then 1#u8 else 0#u8) := by
        rw [hb33, get!_eq s 33 (by omega), hsget 33 (by omega), h33]
      rw [eb33, hparse_bool ta, bind_ok]
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      step as ⟨b34, hb34⟩
      have eb34 : b34 = (if tb then 1#u8 else 0#u8) := by
        rw [hb34, get!_eq s 34 (by omega), hsget 34 (by omega), h34]
      rw [eb34, hparse_bool tb, bind_ok]
      simp only [bind_ok]
      step as ⟨b35, hb35⟩
      have eb35 : b35 = accumulateModeTag acc := by
        rw [hb35, get!_eq s 35 (by omega), hsget 35 (by omega), h35]
      rw [eb35]
      step with accumulate_mode_from_u8_tag acc as ⟨oacc, hoacc⟩
      rw [hoacc, hm', hn', hk']
      simp [WP.spec_ok]
    · rename_i hne1
      exfalso; exact hne1 (by decide)

end Rime.Xla
