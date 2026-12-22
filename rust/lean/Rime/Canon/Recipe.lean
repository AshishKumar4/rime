import RimeCanon.Funs
import Rime.Canon.Tags
import Rime.Canon.Codec

/-!
# The streams a recipe's key hashes (`rime_canon::recipe`)

Each recipe is written field by field after its domain: texts after their lengths, lists after their
counts, named entries by name ascending, sets as their distinct members ascending. A recipe has a
stream exactly where its named fields name nothing twice and its mesh axes have sizes; two recipes
have one stream exactly where they state the same fields, named entries and sets in any order. So
equal recipes have equal keys whatever the hash, and equal keys are of equal recipes unless the two
streams collide.
-/

open Aeneas Aeneas.Std Result ControlFlow rime_canon

namespace Rime.Canon

/-! ## Texts and their bytes -/

/-- A `str`'s bytes, as numbers. -/
def strBytes (s : Str) : List ℕ := (s : Slice Std.U8).val.map (·.val)

/-- A `String`'s bytes, as numbers. -/
def textBytes (s : String) : List ℕ := (alloc.string.String.utf8 s).map (·.val)

/-- A `String` no longer than Rust's are. -/
def TextFits (s : String) : Prop := (alloc.string.String.utf8 s).length ≤ Usize.max

theorem vals_injective : Function.Injective (List.map (fun x : Std.U8 => x.val)) :=
  List.map_injective_iff.mpr fun _ _ h => scalar_eq_of_val h

theorem strBytes_injective : Function.Injective strBytes := fun _ _ h =>
  Slice.ext _ _ (vals_injective h)

theorem textBytes_injective : Function.Injective textBytes := by
  intro s t h
  have h1 : alloc.string.String.utf8 s = alloc.string.String.utf8 t := vals_injective h
  have h2 : s.toByteArray.data.toList = t.toByteArray.data.toList :=
    List.map_injective_iff.mpr (fun x y hxy => UInt8.toBitVec_inj.mp (UScalar.mk.inj hxy)) h1
  exact String.toByteArray_inj.mp (ByteArray.ext (Array.toList_inj.mp h2))

theorem string_bytes_spec (s : String) (h : TextFits s) :
    alloc.string.String.as_bytes s ⦃ b => b.val = alloc.string.String.utf8 s ⦄ := by
  unfold alloc.string.String.as_bytes
  split
  · simp only [WP.spec_ok, Slice.from_val]
  · rename_i hn; exact absurd h hn

/-- A text's encoding: its bytes after their count. -/
def strEnc (s : Str) : List ℕ := lenPrefixed (strBytes s)

/-! ## What a write appends -/

/-- `w'` is `w` with `bs` written after its stream. -/
def Wrote (w : framing.DigestWriter) (bs : List ℕ) (w' : framing.DigestWriter) : Prop :=
  stream w' = stream w ++ bs ∧ w'.bytes_written.val = w.bytes_written.val + bs.length

theorem Wrote.trans {w w1 w2 : framing.DigestWriter} {a b : List ℕ} (h1 : Wrote w a w1)
    (h2 : Wrote w1 b w2) : Wrote w (a ++ b) w2 :=
  ⟨by rw [h2.1, h1.1, List.append_assoc], by rw [h2.2, h1.2, List.length_append, Nat.add_assoc]⟩

theorem Wrote.nil (w : framing.DigestWriter) : Wrote w [] w := ⟨by simp, by simp⟩

theorem lenPrefixed_length (f : List ℕ) : (lenPrefixed f).length = 8 + f.length := by
  simp [lenPrefixed]

theorem wrote_u8 (w : framing.DigestWriter) (x : Std.U8) (h : w.bytes_written.val + 1 ≤ U64.max) :
    framing.DigestWriter.write_u8 w x ⦃ w' => Wrote w [x.val] w' ⦄ := write_u8_spec w x h

theorem wrote_u32 (w : framing.DigestWriter) (x : Std.U32)
    (h : w.bytes_written.val + (le 4 x.val).length ≤ U64.max) :
    framing.DigestWriter.write_u32 w x ⦃ w' => Wrote w (le 4 x.val) w' ⦄ := by
  rw [le_length] at h
  exact WP.spec_mono (write_u32_spec w x h) fun w' hw => ⟨hw.1, by rw [hw.2, le_length]⟩

theorem wrote_u64 (w : framing.DigestWriter) (x : Std.U64)
    (h : w.bytes_written.val + (le 8 x.val).length ≤ U64.max) :
    framing.DigestWriter.write_u64 w x ⦃ w' => Wrote w (le 8 x.val) w' ⦄ := by
  rw [le_length] at h
  exact WP.spec_mono (write_u64_spec w x h) fun w' hw => ⟨hw.1, by rw [hw.2, le_length]⟩

theorem wrote_hash (w : framing.DigestWriter) (x : Std.Array Std.U8 32#usize)
    (h : w.bytes_written.val + (digestBytes x).length ≤ U64.max) :
    framing.DigestWriter.write_hash32 w x ⦃ w' => Wrote w (digestBytes x) w' ⦄ := by
  rw [digestBytes_length] at h
  exact WP.spec_mono (write_hash32_spec w x h) fun w' hw =>
    ⟨hw.1, by rw [hw.2, digestBytes_length]⟩

theorem wrote_bytes (w : framing.DigestWriter) (b : Slice Std.U8)
    (h : w.bytes_written.val + (lenPrefixed (b.val.map (·.val))).length ≤ U64.max) :
    framing.DigestWriter.write_bytes w b ⦃ w' => Wrote w (lenPrefixed (b.val.map (·.val))) w' ⦄ := by
  rw [lenPrefixed_length, List.length_map] at h
  have hl : b.length = b.val.length := rfl
  exact WP.spec_mono (write_bytes_spec w b (by omega)) fun w' hw =>
    ⟨hw.1, by rw [hw.2, lenPrefixed_length, List.length_map, hl, Nat.add_assoc]⟩

theorem wrote_str (w : framing.DigestWriter) (s : Str)
    (h : w.bytes_written.val + (strEnc s).length ≤ U64.max) :
    framing.DigestWriter.write_str w s ⦃ w' => Wrote w (strEnc s) w' ⦄ := by
  unfold framing.DigestWriter.write_str
  exact wrote_bytes w s h

theorem wrote_u16 (w : framing.DigestWriter) (x : Std.U16)
    (h : w.bytes_written.val + (le 2 x.val).length ≤ U64.max) :
    framing.DigestWriter.write_u16 w x ⦃ w' => Wrote w (le 2 x.val) w' ⦄ := by
  rw [le_length] at h
  unfold framing.DigestWriter.write_u16
  step as ⟨a, ha⟩
  simp only [lift, bind_ok]
  step as ⟨r, back, hr, hback⟩
  step as ⟨n, hn⟩
  refine ⟨?_, by rw [hn, le_length]⟩
  have hb : a.val.map (·.val) = le 2 x.val := by
    rw [ha, List.map_map]; exact toLEBytes_le 2 16 x.bv rfl
  rw [← hb]
  simp [hr, hback, stream, Std.Array.to_slice]

/-- An `i64`'s two's complement, as a number. -/
def i64Bits (x : Std.I64) : ℕ := x.bv.toNat

theorem wrote_i64 (w : framing.DigestWriter) (x : Std.I64)
    (h : w.bytes_written.val + (le 8 (i64Bits x)).length ≤ U64.max) :
    framing.DigestWriter.write_i64 w x ⦃ w' => Wrote w (le 8 (i64Bits x)) w' ⦄ := by
  rw [le_length] at h
  unfold framing.DigestWriter.write_i64
  step as ⟨a, ha⟩
  simp only [lift, bind_ok]
  step as ⟨r, back, hr, hback⟩
  step as ⟨n, hn⟩
  refine ⟨?_, by rw [hn, le_length]⟩
  have hb : a.val.map (·.val) = le 8 (i64Bits x) := by
    rw [ha, List.map_map]; exact toLEBytes_le 8 64 x.bv rfl
  rw [← hb]
  simp [hr, hback, stream, Std.Array.to_slice]

/-! ## Loops that write a list -/

/-- A loop whose `i`th step writes `F i` writes them all in order. -/
theorem write_loop (F : ℕ → List ℕ) (n : ℕ)
    (body : framing.DigestWriter × Std.Usize →
      Result (ControlFlow (framing.DigestWriter × Std.Usize) framing.DigestWriter))
    (w0 : framing.DigestWriter)
    (hroom : w0.bytes_written.val + ((List.range n).map F).flatten.length ≤ U64.max)
    (hstep : ∀ (w : framing.DigestWriter) (i : Std.Usize), i.val < n →
      w.bytes_written.val + (F i.val).length ≤ U64.max →
      body (w, i) ⦃ r => ∃ (w' : framing.DigestWriter) (i' : Std.Usize), r = cont (w', i') ∧
        i'.val = i.val + 1 ∧ Wrote w (F i.val) w' ⦄)
    (hdone : ∀ (w : framing.DigestWriter) (i : Std.Usize), i.val = n → body (w, i) = ok (done w)) :
    loop body (w0, 0#usize) ⦃ w' => Wrote w0 ((List.range n).map F).flatten w' ⦄ := by
  have hsucc : ∀ k, ((List.range (k + 1)).map F).flatten =
      ((List.range k).map F).flatten ++ F k := fun k => by simp [List.range_succ]
  have hle : ∀ k m, k ≤ m → ((List.range k).map F).flatten.length ≤
      ((List.range m).map F).flatten.length := by
    intro k m hkm
    induction hkm with
    | refl => exact le_refl _
    | step _ ih => rw [hsucc, List.length_append]; omega
  apply loop.spec_decr_nat (fun s : framing.DigestWriter × Std.Usize => n - s.2.val)
    (fun s => s.2.val ≤ n ∧ Wrote w0 ((List.range s.2.val).map F).flatten s.1)
  · rintro ⟨w, i⟩ ⟨hi, hw⟩
    dsimp only at hi hw
    by_cases hin : i.val < n
    · have h2 := hle (i.val + 1) n hin
      rw [hsucc, List.length_append] at h2
      apply WP.spec_mono (hstep w i hin (by rw [hw.2]; omega))
      rintro _ ⟨w', i', rfl, hi', hw'⟩
      dsimp only
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [hi', hsucc]; exact hw.trans hw'
    · have hin' : i.val = n := by omega
      rw [hdone w i hin', WP.spec_ok]
      dsimp only
      rw [← hin']; exact hw
  · refine ⟨by simp, ?_⟩
    simpa using Wrote.nil w0

theorem map_range_get {α β : Type} [Inhabited α] (l : List α) (f : α → β) :
    ((List.range l.length).map fun i => f l[i]!) = l.map f := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  have hi : i < l.length := by simpa using h1
  rw [List.getElem_map, List.getElem_map, List.getElem_range, getElem!_pos l i hi]

/-- A list written after its count. -/
theorem wrote_listed {α : Type} [Inhabited α] {enc : α → List ℕ} {l : List α}
    {w w1 w2 : framing.DigestWriter} (h1 : Wrote w (le 8 l.length) w1)
    (h2 : Wrote w1 ((List.range l.length).map fun i => enc l[i]!).flatten w2) :
    Wrote w (listed enc l) w2 := by
  rw [map_range_get] at h2
  exact h1.trans h2

/-- What the count and the entries of a list need of a writer's room. -/
theorem listed_room {α : Type} [Inhabited α] {enc : α → List ℕ} {l : List α}
    {w w1 : framing.DigestWriter} (h : w.bytes_written.val + (listed enc l).length ≤ U64.max)
    (h1 : Wrote w (le 8 l.length) w1) : w1.bytes_written.val +
      ((List.range l.length).map fun i => enc l[i]!).flatten.length ≤ U64.max := by
  rw [map_range_get, h1.2]
  rw [listed, List.length_append] at h
  omega

theorem count_room {α : Type} {enc : α → List ℕ} {l : List α} {w : framing.DigestWriter}
    (h : w.bytes_written.val + (listed enc l).length ≤ U64.max) :
    w.bytes_written.val + (le 8 l.length).length ≤ U64.max := by
  rw [listed, List.length_append] at h
  omega

theorem len_u64 {α : Type} (s : Slice α) : (UScalar.cast .U64 (Slice.len s)).val = s.val.length := by
  rw [cast_usize_u64]; simp [Slice.len]

theorem len_lt {α : Type} {s : Slice α} {i : Std.Usize} :
    i < Slice.len s ↔ i.val < s.val.length := by
  rw [UScalar.lt_equiv]; simp [Slice.len]

/-- A text's encoding. -/
def textEnc (s : String) : List ℕ := lenPrefixed (textBytes s)

/-- `write_texts(w, texts)`: how many, then each in order. -/
theorem write_texts_spec (w : framing.DigestWriter) (texts : Slice String)
    (hf : ∀ s ∈ texts.val, TextFits s)
    (h : w.bytes_written.val + (listed textEnc texts.val).length ≤ U64.max) :
    recipe.write_texts w texts ⦃ w' => Wrote w (listed textEnc texts.val) w' ⦄ := by
  unfold recipe.write_texts recipe.write_texts_loop
  simp only [lift, bind_ok]
  apply WP.spec_bind (wrote_u64 w _ (by rw [len_u64]; exact count_room h))
  intro w1 hw1
  rw [len_u64] at hw1
  apply WP.spec_mono (write_loop (fun i => textEnc texts.val[i]!) texts.val.length _ w1
    (listed_room h hw1) ?_ ?_) fun w2 hw2 => wrote_listed hw1 hw2
  · intro w2 i hi hr
    dsimp only
    unfold recipe.write_texts_loop.body
    dsimp only
    rw [if_pos' (len_lt.mpr hi)]
    step with Slice.index_usize_spec as ⟨s, hs⟩
    have hs' : s = texts.val[i.val]! := by rw [hs, getElem!_pos texts.val i.val hi]
    rw [← hs'] at hr ⊢
    apply WP.spec_bind (string_bytes_spec s (hf s (by rw [hs]; exact List.getElem_mem _)))
    intro b hb
    have hbt : lenPrefixed (b.val.map (·.val)) = textEnc s := by rw [hb]; rfl
    apply WP.spec_bind (wrote_bytes w2 b (by rw [hbt]; exact hr))
    intro w3 hw3
    rw [hbt] at hw3
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨w3, i2, rfl, hi2, hw3⟩
  · intro w2 i hi
    dsimp only
    unfold recipe.write_texts_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := len_lt.mp hlt; omega)]

/-- `write_devices(w, devices)`: how many, then each id in order. -/
theorem write_devices_spec (w : framing.DigestWriter) (devices : Slice Std.U32)
    (h : w.bytes_written.val + (listed (fun d : Std.U32 => le 4 d.val) devices.val).length ≤ U64.max) :
    recipe.write_devices w devices ⦃ w' =>
      Wrote w (listed (fun d : Std.U32 => le 4 d.val) devices.val) w' ⦄ := by
  unfold recipe.write_devices recipe.write_devices_loop
  simp only [lift, bind_ok]
  apply WP.spec_bind (wrote_u64 w _ (by rw [len_u64]; exact count_room h))
  intro w1 hw1
  rw [len_u64] at hw1
  apply WP.spec_mono (write_loop (fun i => le 4 (devices.val[i]!).val) devices.val.length _ w1
    (listed_room h hw1) ?_ ?_) fun w2 hw2 =>
      wrote_listed (enc := fun d : Std.U32 => le 4 d.val) hw1 hw2
  · intro w2 i hi hr
    dsimp only
    unfold recipe.write_devices_loop.body
    dsimp only
    rw [if_pos' (len_lt.mpr hi)]
    step with Slice.index_usize_spec as ⟨d, hd⟩
    have hd' : d = devices.val[i.val]! := by rw [hd, getElem!_pos devices.val i.val hi]
    rw [← hd'] at hr ⊢
    apply WP.spec_bind (wrote_u32 w2 d hr)
    intro w3 hw3
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨w3, i2, rfl, hi2, hw3⟩
  · intro w2 i hi
    dsimp only
    unfold recipe.write_devices_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := len_lt.mp hlt; omega)]

/-- `write_splits(w, splits)`: how many, then each in order. -/
theorem write_splits_spec (w : framing.DigestWriter) (splits : Slice Std.I64)
    (h : w.bytes_written.val + (listed (fun s => le 8 (i64Bits s)) splits.val).length ≤ U64.max) :
    recipe.write_splits w splits ⦃ w' =>
      Wrote w (listed (fun s => le 8 (i64Bits s)) splits.val) w' ⦄ := by
  unfold recipe.write_splits recipe.write_splits_loop
  simp only [lift, bind_ok]
  apply WP.spec_bind (wrote_u64 w _ (by rw [len_u64]; exact count_room h))
  intro w1 hw1
  rw [len_u64] at hw1
  apply WP.spec_mono (write_loop (fun i => le 8 (i64Bits splits.val[i]!)) splits.val.length _ w1
    (listed_room h hw1) ?_ ?_) fun w2 hw2 =>
      wrote_listed (enc := fun s => le 8 (i64Bits s)) hw1 hw2
  · intro w2 i hi hr
    dsimp only
    unfold recipe.write_splits_loop.body
    dsimp only
    rw [if_pos' (len_lt.mpr hi)]
    step with Slice.index_usize_spec as ⟨d, hd⟩
    have hd' : d = splits.val[i.val]! := by rw [hd, getElem!_pos splits.val i.val hi]
    rw [← hd'] at hr ⊢
    apply WP.spec_bind (wrote_i64 w2 d hr)
    intro w3 hw3
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨w3, i2, rfl, hi2, hw3⟩
  · intro w2 i hi
    dsimp only
    unfold recipe.write_splits_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := len_lt.mp hlt; omega)]

/-! ## Texts in order -/

/-- `bytes_cmp(a, b)`: the lexicographic order of two byte strings, a proper prefix first. -/
theorem bytes_cmp_spec (a b : Slice Std.U8) :
    recipe.bytes_cmp a b ⦃ r => r = ord3 (a.val.map (·.val)) (b.val.map (·.val)) ⦄ := by
  unfold recipe.bytes_cmp recipe.bytes_cmp_loop
  have hdrop : ∀ (s : Slice Std.U8) (i : ℕ) (h : i < s.val.length), (s.val.map (·.val)).drop i =
      (s.val[i]).val :: (s.val.map (·.val)).drop (i + 1) := by
    intro s i h
    rw [List.drop_eq_getElem_cons (by rw [List.length_map]; exact h), List.getElem_map]
  have hend : ∀ (s : Slice Std.U8) (i : ℕ), s.val.length ≤ i → (s.val.map (·.val)).drop i = [] :=
    fun s i h => List.drop_eq_nil_of_le (by rw [List.length_map]; exact h)
  apply loop.spec_decr_nat (fun i : Std.Usize => a.val.length - i.val)
    (fun i => i.val ≤ a.val.length ∧ i.val ≤ b.val.length ∧
      ord3 (a.val.map (·.val)) (b.val.map (·.val)) =
        ord3 ((a.val.map (·.val)).drop i.val) ((b.val.map (·.val)).drop i.val))
  · rintro i ⟨hia, hib, hord⟩
    unfold recipe.bytes_cmp_loop.body
    dsimp only
    by_cases ha : i.val < a.val.length <;> by_cases hb : i.val < b.val.length
    · rw [if_pos' (len_lt.mpr ha), if_pos' (len_lt.mpr hb)]
      step with Slice.index_usize_spec as ⟨x, hx⟩
      step with Slice.index_usize_spec as ⟨y, hy⟩
      rw [hdrop a _ ha, hdrop b _ hb, ← hx, ← hy, ord3_cons] at hord
      by_cases hxy : x = y
      · rw [if_neg' (by simp [hxy])]
        rw [if_neg' (by rw [hxy]; exact lt_irrefl _), if_pos' (by rw [hxy])] at hord
        step with Usize.add_spec as ⟨i5, hi5⟩
        rw [hi5]
        exact ⟨by omega, by omega, hord, by omega⟩
      · have hxy' : ¬ x.val = y.val := fun h => hxy (scalar_eq_of_val h)
        rw [if_pos' (by simp [hxy])]
        by_cases hlt : x.val < y.val
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt), WP.spec_ok]
          dsimp only
          rw [hord, if_pos' hlt]
        · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
          dsimp only
          rw [hord, if_neg' hlt, if_neg' hxy']
    · have hb' : ¬ i < Slice.len b := fun h => hb (len_lt.mp h)
      rw [if_pos' (len_lt.mpr ha), if_neg' hb', if_neg' hb', if_pos' (len_lt.mpr ha), WP.spec_ok]
      dsimp only
      rw [hord, hdrop a _ ha, hend b _ (by omega)]
      simp [ord3, lexLt]
    · have ha' : ¬ i < Slice.len a := fun h => ha (len_lt.mp h)
      rw [if_neg' ha', if_pos' (len_lt.mpr hb), WP.spec_ok]
      dsimp only
      rw [hord, hdrop b _ hb, hend a _ (by omega)]
      simp [ord3, lexLt]
    · have ha' : ¬ i < Slice.len a := fun h => ha (len_lt.mp h)
      have hb' : ¬ i < Slice.len b := fun h => hb (len_lt.mp h)
      rw [if_neg' ha', if_neg' hb', if_neg' ha', WP.spec_ok]
      dsimp only
      rw [hord, hend a _ (by omega), hend b _ (by omega)]
      simp [ord3, lexLt]
  · exact ⟨by simp, by simp, by simp⟩

instance : Inhabited recipe.TextKey := ⟨⟨alloc.vec.Vec.new Std.U8, 0#usize⟩⟩

/-- A sort key's text, as numbers. -/
def keyText (k : recipe.TextKey) : List ℕ := k.text.val.map (·.val)

/-- Text keys by text, then place. -/
def textKeyLt (a b : recipe.TextKey) : Bool :=
  if keyText a = keyText b then decide (a.place.val < b.place.val)
  else lexLt (keyText a) (keyText b)

theorem textKeyLt_order : WeakOrder textKeyLt := by
  constructor
  · intro a b h
    unfold textKeyLt at h ⊢
    by_cases hab : keyText a = keyText b
    · rw [if_pos' hab] at h
      rw [if_pos' hab.symm]
      simp only [decide_eq_true_eq] at h
      simp only [decide_eq_false_iff_not]
      omega
    · rw [if_neg' hab] at h
      rw [if_neg' (fun h => hab h.symm)]
      exact lexLt_asymm _ _ h
  · intro a b c h1 h2
    unfold textKeyLt at h1 h2 ⊢
    by_cases hca : keyText c = keyText a
    · by_cases hba : keyText b = keyText a
      · rw [if_pos' hba] at h1
        rw [if_pos' (hca.trans hba.symm)] at h2
        rw [if_pos' hca]
        simp only [decide_eq_false_iff_not] at h1 h2 ⊢
        omega
      · rw [if_neg' hba] at h1
        rw [if_neg' (fun h => hba (h.symm.trans hca)), hca] at h2
        exact absurd (lexLt_tie _ _ h1 h2) hba
    · rw [if_neg' hca]
      by_cases hba : keyText b = keyText a
      · rwa [if_neg' (fun h => hca (h.trans hba)), hba] at h2
      · rw [if_neg' hba] at h1
        by_cases hcb : keyText c = keyText b
        · rw [hcb]; exact h1
        · rw [if_neg' hcb] at h2
          exact lexLt_le_trans _ _ _ h1 h2

theorem textKey_compares : Compares recipe.TextKey.Insts.Rime_canonCertSortKey textKeyLt := by
  intro a b c hc
  simp only [recipe.TextKey.Insts.Rime_canonCertSortKey.less]
  step as ⟨c1, hc1⟩
  apply WP.spec_bind (bytes_cmp_spec _ _)
  intro o ho
  rw [deref_val, deref_val] at ho
  by_cases h0 : o = 0#i8
  · rw [if_pos' h0, WP.spec_ok]
    have heq : keyText a = keyText b := (ord3_zero_iff _ _).mp (ho.symm.trans h0)
    refine ⟨?_, hc1⟩
    dsimp only
    rw [textKeyLt, if_pos' heq]
    simp only [UScalar.lt_equiv]
  · rw [if_neg' h0, WP.spec_ok]
    have hne : keyText a ≠ keyText b := fun h => h0 (ho.trans ((ord3_zero_iff _ _).mpr h))
    refine ⟨?_, hc1⟩
    dsimp only
    rw [textKeyLt, if_neg' hne, ho]
    exact ord3_neg _ _ hne

/-- `ks` are the keys of the `n` texts `N`, in the sort's order. -/
def Keyed (N : ℕ → String) (n : ℕ) (ks : List recipe.TextKey) : Prop :=
  (ks.map fun k => (keyText k, k.place.val)).Perm ((List.range n).map fun j => (textBytes (N j), j)) ∧
  ks.Pairwise fun a b => textKeyLt b a = false

theorem Keyed.length {N : ℕ → String} {n : ℕ} {ks : List recipe.TextKey} (h : Keyed N n ks) :
    ks.length = n := by
  simpa using h.1.length_eq

theorem Keyed.key {N : ℕ → String} {n : ℕ} {ks : List recipe.TextKey} (h : Keyed N n ks)
    {k : recipe.TextKey} (hk : k ∈ ks) : k.place.val < n ∧ keyText k = textBytes (N k.place.val) := by
  obtain ⟨j, hj, he⟩ := List.mem_map.mp (h.1.subset (List.mem_map.mpr ⟨k, hk, rfl⟩))
  simp only [Prod.mk.injEq] at he
  rw [← he.2]
  exact ⟨List.mem_range.mp hj, he.1.symm⟩

theorem Keyed.places {N : ℕ → String} {n : ℕ} {ks : List recipe.TextKey} (h : Keyed N n ks) :
    (ks.map fun k => k.place.val).Perm (List.range n) := by
  have h1 := h.1.map Prod.snd
  simpa only [List.map_map, Function.comp_def, List.map_id'] using h1

/-- `sorted(keys)`: the keys in order. -/
theorem sorted_spec (keys : alloc.vec.Vec recipe.TextKey) (hc : heapCost keys.val.length ≤ Usize.max) :
    recipe.sorted keys ⦃ r => r.val.Perm keys.val ∧
      r.val.Pairwise fun a b => textKeyLt b a = false ⦄ := by
  unfold recipe.sorted
  simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
  apply WP.spec_bind (heapsort_spec _ textKeyLt textKey_compares textKeyLt_order keys.slice 0#usize
    (by
      have h0 : (0#usize : Std.Usize).val = 0 := by simp
      rw [h0, Nat.zero_add]; exact hc))
  rintro ⟨s1, c1⟩ ⟨-, -, hp, ho⟩
  simp only [Std.uncurry_apply_pair, WP.spec_ok]
  exact ⟨hp, ho⟩

/-- The keys of the texts before `i` made. -/
def KeysMade (N : ℕ → String) (n : ℕ) : alloc.vec.Vec recipe.TextKey × Std.Usize → Prop
  | (keys, i) => i.val ≤ n ∧ (keys.val.map fun k => (keyText k, k.place.val)) =
      (List.range i.val).map fun j => (textBytes (N j), j)

theorem KeysMade.sorted {N : ℕ → String} {n : ℕ} {keys : alloc.vec.Vec recipe.TextKey}
    (hk : (keys.val.map fun k => (keyText k, k.place.val)) =
      (List.range n).map fun j => (textBytes (N j), j)) (hc : heapCost n ≤ Usize.max) :
    recipe.sorted keys ⦃ r => Keyed N n r.val ⦄ := by
  have hl : keys.val.length = n := by simpa using congrArg List.length hk
  apply WP.spec_mono (sorted_spec keys (by rw [hl]; exact hc))
  rintro r ⟨hp, ho⟩
  exact ⟨by rw [← hk]; exact hp.map _, ho⟩

/-- One more key made. -/
theorem KeysMade.push {N : ℕ → String} {n : ℕ} {keys keys' : alloc.vec.Vec recipe.TextKey}
    {i i' : Std.Usize} (h : KeysMade N n (keys, i)) (hi : i.val < n) (hi' : i'.val = i.val + 1)
    {v : alloc.vec.Vec Std.U8} (hv : v.val.map (·.val) = textBytes (N i.val))
    (hk : keys'.val = keys.val ++ [{ text := v, place := i }]) : KeysMade N n (keys', i') := by
  refine ⟨by omega, ?_⟩
  rw [hk, hi', List.map_append, h.2, List.range_succ, List.map_append]
  simp only [List.map_cons, List.map_nil, keyText, hv]

theorem to_vec_bytes (s : Slice Std.U8) :
    alloc.slice.Slice.to_vec core.clone.CloneU8 s ⦃ v => v.val = s.val ⦄ :=
  WP.spec_mono (alloc.slice.Slice.to_vec_spec core.clone.CloneU8 s fun _ _ => rfl)
    fun v hv => by rw [hv]; rfl

/-- `sorted_texts(texts)`: the texts' keys in order. -/
theorem sorted_texts_spec (texts : Slice String) (hf : ∀ s ∈ texts.val, TextFits s)
    (hc : heapCost texts.val.length ≤ Usize.max) :
    recipe.sorted_texts texts ⦃ r => Keyed (fun i => texts.val[i]!) texts.val.length r.val ⦄ := by
  unfold recipe.sorted_texts recipe.sorted_texts_loop
  dsimp only
  apply WP.spec_bind (loop.spec_decr_nat
    (fun s : alloc.vec.Vec recipe.TextKey × Std.Usize => texts.val.length - s.2.val)
    (KeysMade (fun i => texts.val[i]!) texts.val.length)
    (fun r => (r.val.map fun k => (keyText k, k.place.val)) =
      (List.range texts.val.length).map fun j => (textBytes texts.val[j]!, j)) _ _ ?_ ?_)
  · intro keys hk
    exact KeysMade.sorted (N := fun i => texts.val[i]!) hk hc
  · rintro ⟨keys, i⟩ hinv
    have hi := hinv.1
    dsimp only at hi ⊢
    unfold recipe.sorted_texts_loop.body
    dsimp only
    by_cases hlt : i.val < texts.val.length
    · rw [if_pos' (len_lt.mpr hlt)]
      step with Slice.index_usize_spec as ⟨s, hs⟩
      apply WP.spec_bind (string_bytes_spec s (hf s (by rw [hs]; exact List.getElem_mem _)))
      intro b hb
      apply WP.spec_bind (to_vec_bytes b)
      intro v hv
      have hlen : keys.val.length = i.val := by simpa using congrArg List.length hinv.2
      have hpush : keys.val.length < Usize.max := by
        have := texts.property; omega
      step with alloc.vec.Vec.push_spec as ⟨keys2, hkeys2⟩
      step with Usize.add_spec as ⟨i2, hi2⟩
      refine ⟨hinv.push hlt hi2 ?_ hkeys2, by omega⟩
      rw [hv, hb, hs]
      rw [getElem!_pos texts.val i.val hlt]; rfl
    · rw [if_neg' (fun h => hlt (len_lt.mp h)), WP.spec_ok]
      dsimp only
      have hin : i.val = texts.val.length := by omega
      rw [← hin]; exact hinv.2
  · exact ⟨by simp, by simp [alloc.vec.Vec.with_capacity]⟩

/-- `sorted_names(entries)`: the entries' names' keys in order. -/
theorem sorted_names_spec {V : Type} [Inhabited V] (entries : Slice (String × V))
    (hf : ∀ e ∈ entries.val, TextFits e.1) (hc : heapCost entries.val.length ≤ Usize.max) :
    recipe.sorted_names entries ⦃ r =>
      Keyed (fun i => (entries.val[i]!).1) entries.val.length r.val ⦄ := by
  unfold recipe.sorted_names recipe.sorted_names_loop
  dsimp only
  apply WP.spec_bind (loop.spec_decr_nat
    (fun s : alloc.vec.Vec recipe.TextKey × Std.Usize => entries.val.length - s.2.val)
    (KeysMade (fun i => (entries.val[i]!).1) entries.val.length)
    (fun r => (r.val.map fun k => (keyText k, k.place.val)) =
      (List.range entries.val.length).map fun j => (textBytes (entries.val[j]!).1, j)) _ _ ?_ ?_)
  · intro keys hk
    exact KeysMade.sorted (N := fun i => (entries.val[i]!).1) hk hc
  · rintro ⟨keys, i⟩ hinv
    have hi := hinv.1
    dsimp only at hi ⊢
    unfold recipe.sorted_names_loop.body
    dsimp only
    by_cases hlt : i.val < entries.val.length
    · rw [if_pos' (len_lt.mpr hlt)]
      apply WP.spec_bind (Slice.index_usize_spec entries i hlt)
      rintro ⟨s, x⟩ hs
      simp only [Std.uncurry_apply_pair]
      have hs1 : s = (entries.val[i.val]!).1 := by
        rw [getElem!_pos entries.val i.val hlt, ← hs]
      have hsf : TextFits s := by
        have := hf _ (List.getElem_mem hlt); rw [← hs] at this; exact this
      apply WP.spec_bind (string_bytes_spec s hsf)
      intro b hb
      apply WP.spec_bind (to_vec_bytes b)
      intro v hv
      have hlen : keys.val.length = i.val := by simpa using congrArg List.length hinv.2
      have hpush : keys.val.length < Usize.max := by
        have := entries.property; omega
      step with alloc.vec.Vec.push_spec as ⟨keys2, hkeys2⟩
      step with Usize.add_spec as ⟨i2, hi2⟩
      refine ⟨hinv.push hlt hi2 ?_ hkeys2, by omega⟩
      rw [hv, hb, ← hs1]; rfl
    · rw [if_neg' (fun h => hlt (len_lt.mp h)), WP.spec_ok]
      dsimp only
      have hin : i.val = entries.val.length := by omega
      rw [← hin]; exact hinv.2
  · exact ⟨by simp, by simp [alloc.vec.Vec.with_capacity]⟩

/-! ## Repeated texts in order -/

/-- Text `j` in order repeats the one before it. -/
def Repeats (ks : List recipe.TextKey) (j : ℕ) : Prop :=
  0 < j ∧ keyText ks[j - 1]! = keyText ks[j]!

instance (ks : List recipe.TextKey) (j : ℕ) : Decidable (Repeats ks j) := by
  unfold Repeats; infer_instance

theorem repeats_spec (ks : Slice recipe.TextKey) (i : Std.Usize) (hi : i.val < ks.val.length) :
    recipe.repeats ks i ⦃ b => b = true ↔ Repeats ks.val i.val ⦄ := by
  unfold recipe.repeats
  by_cases h0 : 0 < i.val
  · rw [if_pos' (by rw [gt_iff_lt, UScalar.lt_equiv]; simpa using h0)]
    step with Usize.sub_spec as ⟨i1, hi1⟩
    have hi1' : i1.val = i.val - 1 := by simpa using hi1
    have hlt1 : i1.val < ks.val.length := by omega
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with Slice.index_usize_spec as ⟨b, hb⟩
    apply WP.spec_bind (bytes_cmp_spec _ _)
    intro o ho
    rw [deref_val, deref_val] at ho
    have ha' : ks.val[i.val - 1]! = a := by
      rw [← hi1', getElem!_pos ks.val i1.val hlt1, ha]
    have hb' : ks.val[i.val]! = b := by rw [getElem!_pos ks.val i.val hi, hb]
    simp only [WP.spec_ok, decide_eq_true_eq]
    rw [ho, Repeats, ha', hb', ord3_zero_iff]
    exact ⟨fun h => ⟨h0, h⟩, fun h => h.2⟩
  · rw [if_neg' (by rw [gt_iff_lt, UScalar.lt_equiv]; simpa using h0), WP.spec_ok]
    simp [Repeats, h0]

theorem text_le {ks : List recipe.TextKey} (h : ks.Pairwise fun a b => textKeyLt b a = false)
    {i j : ℕ} (hij : i < j) (hj : j < ks.length) :
    lexLt (keyText ks[j]!) (keyText ks[i]!) = false := by
  have h1 := List.pairwise_iff_getElem.mp h i j (by omega) hj hij
  rw [getElem!_pos ks j hj, getElem!_pos ks i (by omega)]
  unfold textKeyLt at h1
  by_cases he : keyText ks[j] = keyText (ks[i]'(by omega))
  · rw [he]; exact lexLt_irrefl _
  · rwa [if_neg' he] at h1

/-- Two equal texts in order: the later one repeats the one before it. -/
theorem repeats_of_eq {ks : List recipe.TextKey} (h : ks.Pairwise fun a b => textKeyLt b a = false)
    {i j : ℕ} (hij : i < j) (hj : j < ks.length) (he : keyText ks[i]! = keyText ks[j]!) :
    Repeats ks j := by
  refine ⟨by omega, ?_⟩
  by_cases hi : i = j - 1
  · rw [← hi]; exact he
  · have h1 := text_le h (show i < j - 1 by omega) (by omega)
    have h2 := text_le h (show j - 1 < j by omega) hj
    rw [he] at h1
    exact lexLt_tie _ _ h1 h2

/-- Texts in order are strictly so from one that does not repeat the one before it. -/
theorem text_lt {ks : List recipe.TextKey} (h : ks.Pairwise fun a b => textKeyLt b a = false)
    {i j : ℕ} (hij : i < j) (hj : j < ks.length) (hr : ¬ Repeats ks j) :
    lexLt (keyText ks[i]!) (keyText ks[j]!) = true := by
  cases hl : lexLt (keyText ks[i]!) (keyText ks[j]!) with
  | true => rfl
  | false => exact absurd (repeats_of_eq h hij hj (lexLt_tie _ _ hl (text_le h hij hj))) hr

/-- `repeated(sorted)`: the place of a text that repeats, if any does. -/
theorem repeated_spec (ks : Slice recipe.TextKey) :
    recipe.repeated ks ⦃ o => match o with
      | none => ∀ j < ks.val.length, ¬ Repeats ks.val j
      | some p => ∃ j < ks.val.length, Repeats ks.val j ∧ p = (ks.val[j]!).place ⦄ := by
  unfold recipe.repeated recipe.repeated_loop
  apply loop.spec_decr_nat (fun i : Std.Usize => ks.val.length - i.val)
    (fun i => i.val ≤ ks.val.length ∧ ∀ j < i.val, ¬ Repeats ks.val j)
  · rintro i ⟨hi, hno⟩
    unfold recipe.repeated_loop.body
    dsimp only
    by_cases hlt : i.val < ks.val.length
    · rw [if_pos' (len_lt.mpr hlt)]
      apply WP.spec_bind (repeats_spec ks i hlt)
      intro b hb
      cases b with
      | true =>
        rw [if_pos' rfl]
        step with Slice.index_usize_spec as ⟨k, hk⟩
        exact ⟨i.val, hlt, hb.mp rfl, by rw [getElem!_pos ks.val i.val hlt, hk]⟩
      | false =>
        rw [if_neg' (by decide)]
        step with Usize.add_spec as ⟨i2, hi2⟩
        refine ⟨by omega, fun j hj => ?_, by omega⟩
        by_cases hji : j = i.val
        · rw [hji]; exact fun h => absurd (hb.mpr h) (by decide)
        · exact hno j (by omega)
    · rw [if_neg' (fun h => hlt (len_lt.mp h)), WP.spec_ok]
      exact fun j hj => hno j (by omega)
  · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩

/-! ## Named entries -/

/-- Entries by name, each strictly after the one before it. -/
def Ascending {V : Type} (s : List (String × V)) : Prop :=
  s.Pairwise fun a b => lexLt (textBytes a.1) (textBytes b.1) = true

/-- `s` is the entries `l` by name ascending. -/
def ByName {V : Type} (l s : List (String × V)) : Prop := s.Perm l ∧ Ascending s

theorem ByName.unique {V : Type} {l l' s s' : List (String × V)} (h : ByName l s)
    (h' : ByName l' s') (hp : l.Perm l') : s = s' :=
  List.Perm.eq_of_pairwise
    (fun a b _ _ h1 h2 => absurd (lexLt_asymm _ _ h1) (by rw [h2]; decide)) h.2 h'.2
    (h.1.trans (hp.trans h'.1.symm))

theorem ByName.nodup {V : Type} {l s : List (String × V)} (h : ByName l s) :
    (l.map (·.1)).Nodup := by
  rw [← (h.1.map _).nodup_iff]
  refine List.pairwise_map.mpr (h.2.imp fun {a b} hab he => ?_)
  rw [he, lexLt_irrefl] at hab
  exact absurd hab (by decide)

theorem ByName.length {V : Type} {l s : List (String × V)} (h : ByName l s) :
    s.length = l.length := h.1.length_eq

/-- Names' keys in order without a repeat put the entries by name. -/
theorem Keyed.byName {V : Type} [Inhabited V] {l : List (String × V)} {ks : List recipe.TextKey}
    (h : Keyed (fun i => (l[i]!).1) l.length ks) (hno : ∀ j < ks.length, ¬ Repeats ks j) :
    ByName l (ks.map fun k => l[k.place.val]!) := by
  constructor
  · have h1 := h.places.map fun i => l[i]!
    have h2 : ((List.range l.length).map fun i => l[i]!) = l :=
      (map_range_get l fun x => x).trans (List.map_id' l)
    rw [List.map_map, h2] at h1
    exact h1
  · refine List.pairwise_map.mpr (List.pairwise_iff_getElem.mpr fun i j hi hj hij => ?_)
    have h1 := text_lt h.2 hij hj (hno j hj)
    rw [getElem!_pos ks i hi, getElem!_pos ks j hj] at h1
    rw [← (h.key (List.getElem_mem hi)).2, ← (h.key (List.getElem_mem hj)).2]
    exact h1

/-- A repeat among names' keys in order is of two entries of one name. -/
theorem Keyed.repeated {V : Type} [Inhabited V] {l : List (String × V)} {ks : List recipe.TextKey}
    (h : Keyed (fun i => (l[i]!).1) l.length ks) {j : ℕ} (hj : j < ks.length) (hr : Repeats ks j) :
    ¬ (l.map (·.1)).Nodup := by
  intro hn
  have hj1 : j - 1 < ks.length := by omega
  have ha := h.key (List.getElem_mem hj1)
  have hb := h.key (List.getElem_mem hj)
  have he := hr.2
  rw [getElem!_pos ks _ hj1, getElem!_pos ks _ hj, ha.2, hb.2] at he
  have hname := textBytes_injective he
  rw [getElem!_pos l _ ha.1, getElem!_pos l _ hb.1] at hname
  -- one name twice in a list without repeats is at one place, and no place is twice among the keys
  have hp : ks[j - 1].place.val = ks[j].place.val := by
    have h1 : (l.map (·.1))[ks[j - 1].place.val]'(by simpa using ha.1) =
        (l.map (·.1))[ks[j].place.val]'(by simpa using hb.1) := by
      rw [List.getElem_map, List.getElem_map]; exact hname
    exact hn.getElem_inj.mp h1
  have hnp : (ks.map fun k => k.place.val).Nodup := h.places.nodup_iff.mpr List.nodup_range
  have h2 : (ks.map fun k => k.place.val)[j - 1]'(by simpa using hj1) =
      (ks.map fun k => k.place.val)[j]'(by simpa using hj) := by
    rw [List.getElem_map, List.getElem_map]; exact hp
  have h3 := hnp.getElem_inj.mp h2
  have := hr.1
  omega

/-- A named text's encoding: its name, then it. -/
def entryEnc (e : String × String) : List ℕ := textEnc e.1 ++ textEnc e.2

theorem vec_len_u64 {α : Type} (v : alloc.vec.Vec α) :
    (UScalar.cast .U64 (alloc.vec.Vec.len v)).val = v.val.length := by
  rw [cast_usize_u64, alloc.vec.Vec.len_val]

theorem vec_len_lt {α : Type} {v : alloc.vec.Vec α} {i : Std.Usize} :
    i < alloc.vec.Vec.len v ↔ i.val < v.val.length := by
  rw [UScalar.lt_equiv, alloc.vec.Vec.len_val]

/-- `write_entries(w, entries)`: how many, then each name and value by name ascending; where two have
one name, nothing, and an entry's name. -/
theorem write_entries_spec (w : framing.DigestWriter) (entries : Slice (String × String))
    (hf : ∀ e ∈ entries.val, TextFits e.1 ∧ TextFits e.2)
    (hc : heapCost entries.val.length ≤ Usize.max)
    (h : w.bytes_written.val + (listed entryEnc entries.val).length ≤ U64.max) :
    recipe.write_entries w entries ⦃ r => match r.1 with
      | none => ∃ s, ByName entries.val s ∧ Wrote w (listed entryEnc s) r.2
      | some _ => ¬ (entries.val.map (·.1)).Nodup ⦄ := by
  unfold recipe.write_entries
  apply WP.spec_bind (sorted_names_spec entries (fun e he => (hf e he).1) hc)
  intro names hk
  dsimp only
  apply WP.spec_bind (repeated_spec _)
  intro o ho
  rw [deref_val] at ho
  cases o with
  | some place =>
    obtain ⟨j, hj, hr, hp⟩ := ho
    dsimp only
    have hkj := hk.key (List.getElem_mem hj)
    rw [getElem!_pos names.val j hj] at hp
    have hlt : place.val < entries.val.length := by rw [hp]; exact hkj.1
    apply WP.spec_bind (Slice.index_usize_spec entries place hlt)
    rintro ⟨s1, s2⟩ _
    simp only [Std.uncurry_apply_pair, WP.spec_ok]
    exact hk.repeated hj hr
  | none =>
    dsimp only
    -- the entries by name, a list of their own
    obtain ⟨s, hsd⟩ : ∃ s, s = names.val.map fun k => entries.val[k.place.val]! := ⟨_, rfl⟩
    have hby : ByName entries.val s := by rw [hsd]; exact hk.byName ho
    have hsl : s.length = names.val.length := by rw [hsd, List.length_map]
    have h' : w.bytes_written.val + (listed entryEnc s).length ≤ U64.max := by
      rw [listed_length_perm _ hby.1]; exact h
    simp only [lift, bind_ok]
    apply WP.spec_bind (wrote_u64 w _ (by rw [vec_len_u64, ← hsl]; exact count_room h'))
    intro w1 hw1
    rw [vec_len_u64, ← hsl] at hw1
    unfold recipe.write_entries_loop
    apply WP.spec_bind (write_loop (fun i => entryEnc s[i]!) s.length _ w1 (listed_room h' hw1)
      ?_ ?_)
    · intro w2 hw2
      simp only [WP.spec_ok]
      exact ⟨s, hby, wrote_listed hw1 hw2⟩
    · intro w2 i hi hr
      rw [hsl] at hi
      dsimp only
      unfold recipe.write_entries_loop.body
      dsimp only
      rw [if_pos' (vec_len_lt.mpr hi)]
      have hki := hk.key (List.getElem_mem hi)
      have hent : s[i.val]! = entries.val[(names.val[i.val]).place.val]! := by
        rw [getElem!_pos s i.val (by rw [hsl]; exact hi)]
        simp only [hsd, List.getElem_map]
      rw [hent, entryEnc, List.length_append] at hr
      rw [hent, entryEnc]
      simp only [alloc.vec.Vec.index_slice_index]
      apply WP.spec_bind (alloc.vec.Vec.index_usize_spec names i hi)
      intro tk htk
      have htk' : tk = names.val[i.val] := htk
      rw [← htk'] at hr hki ⊢
      have hname : lenPrefixed ((alloc.vec.Vec.deref tk.text).val.map (·.val)) =
          textEnc (entries.val[tk.place.val]!).1 := by
        rw [deref_val]; exact congrArg lenPrefixed hki.2
      apply WP.spec_bind (wrote_bytes w2 _ (by rw [hname]; omega))
      intro w3 hw3
      rw [hname] at hw3
      apply WP.spec_bind (Slice.index_usize_spec entries tk.place hki.1)
      rintro ⟨s0, s1⟩ hs
      simp only [Std.uncurry_apply_pair]
      have hs1 : s1 = (entries.val[tk.place.val]!).2 := by
        rw [getElem!_pos entries.val _ hki.1, ← hs]
      have hsf : TextFits s1 := by
        have := (hf _ (List.getElem_mem hki.1)).2; rw [← hs] at this; exact this
      apply WP.spec_bind (string_bytes_spec s1 hsf)
      intro b hb
      have hval : lenPrefixed (b.val.map (·.val)) = textEnc (entries.val[tk.place.val]!).2 := by
        rw [hb, ← hs1]; rfl
      apply WP.spec_bind (wrote_bytes w3 b (by rw [hval, hw3.2]; omega))
      intro w4 hw4
      rw [hval] at hw4
      step with Usize.add_spec as ⟨i2, hi2⟩
      exact ⟨w4, i2, rfl, hi2, hw3.trans hw4⟩
    · intro w2 i hi
      rw [hsl] at hi
      dsimp only
      unfold recipe.write_entries_loop.body
      dsimp only
      rw [if_neg' (fun hlt => by have := vec_len_lt.mp hlt; omega)]

/-! ## The mesh -/

/-- An axis's encoding: its name, then its size. -/
def axisEnc (a : String × Std.U64) : List ℕ := textEnc a.1 ++ le 8 a.2.val

/-- `zero_axis(mesh)`: whether an axis has no size. -/
theorem zero_axis_spec (mesh : Slice (String × Std.U64)) :
    recipe.zero_axis mesh ⦃ o => match o with
      | none => ∀ a ∈ mesh.val, a.2.val ≠ 0
      | some p => p.val < mesh.val.length ∧ ∃ a ∈ mesh.val, a.2.val = 0 ⦄ := by
  unfold recipe.zero_axis recipe.zero_axis_loop
  apply loop.spec_decr_nat (fun i : Std.Usize => mesh.val.length - i.val)
    (fun i => i.val ≤ mesh.val.length ∧ ∀ (j : ℕ) (hj : j < mesh.val.length), j < i.val →
      (mesh.val[j]).2.val ≠ 0)
  · rintro i ⟨hi, hno⟩
    unfold recipe.zero_axis_loop.body
    dsimp only
    by_cases hlt : i.val < mesh.val.length
    · rw [if_pos' (len_lt.mpr hlt)]
      apply WP.spec_bind (Slice.index_usize_spec mesh i hlt)
      rintro ⟨s, x⟩ hs
      simp only [Std.uncurry_apply_pair]
      by_cases hx : x = 0#u64
      · rw [if_pos' hx, WP.spec_ok]
        refine ⟨hlt, _, List.getElem_mem hlt, ?_⟩
        rw [← hs, hx]; simp
      · rw [if_neg' hx]
        step with Usize.add_spec as ⟨i2, hi2⟩
        refine ⟨by omega, fun j hj hji => ?_, by omega⟩
        by_cases hji' : j = i.val
        · subst hji'
          rw [← hs]
          exact fun h0 => hx (scalar_eq_of_val (by rw [h0]; simp))
        · exact hno j hj (by omega)
    · rw [if_neg' (fun h => hlt (len_lt.mp h)), WP.spec_ok]
      intro a ha
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem ha
      exact hno j hj (by omega)
  · exact ⟨by simp, fun j _ hj => absurd hj (by simp)⟩

/-- `write_mesh(w, mesh)`: how many axes, then each name and size in order; where two share a name or
one has no size, nothing. -/
theorem write_mesh_spec (w : framing.DigestWriter) (mesh : Slice (String × Std.U64))
    (hf : ∀ a ∈ mesh.val, TextFits a.1) (hc : heapCost mesh.val.length ≤ Usize.max)
    (h : w.bytes_written.val + (listed axisEnc mesh.val).length ≤ U64.max) :
    recipe.write_mesh w mesh ⦃ r => match r.1 with
      | .Ok _ => (mesh.val.map (·.1)).Nodup ∧ (∀ a ∈ mesh.val, a.2.val ≠ 0) ∧
        Wrote w (listed axisEnc mesh.val) r.2
      | .Err _ => ¬ ((mesh.val.map (·.1)).Nodup ∧ ∀ a ∈ mesh.val, a.2.val ≠ 0) ⦄ := by
  unfold recipe.write_mesh
  apply WP.spec_bind (sorted_names_spec mesh hf hc)
  intro names hk
  dsimp only
  apply WP.spec_bind (repeated_spec _)
  intro o ho
  rw [deref_val] at ho
  cases o with
  | some place =>
    obtain ⟨j, hj, hr, hp⟩ := ho
    dsimp only
    have hkj := hk.key (List.getElem_mem hj)
    rw [getElem!_pos names.val j hj] at hp
    have hlt : place.val < mesh.val.length := by rw [hp]; exact hkj.1
    apply WP.spec_bind (Slice.index_usize_spec mesh place hlt)
    rintro ⟨s1, s2⟩ _
    simp only [Std.uncurry_apply_pair, WP.spec_ok]
    exact fun hn => hk.repeated hj hr hn.1
  | none =>
    dsimp only
    have hnd := (hk.byName ho).nodup
    apply WP.spec_bind (zero_axis_spec mesh)
    intro z hz
    cases z with
    | some place =>
      dsimp only
      obtain ⟨hlt, a, ha, h0⟩ := hz
      apply WP.spec_bind (Slice.index_usize_spec mesh place hlt)
      rintro ⟨s1, s2⟩ _
      simp only [Std.uncurry_apply_pair, WP.spec_ok]
      exact fun hn => hn.2 a ha h0
    | none =>
      simp only [lift, bind_ok]
      apply WP.spec_bind (wrote_u64 w _ (by rw [len_u64]; exact count_room h))
      intro w1 hw1
      rw [len_u64] at hw1
      unfold recipe.write_mesh_loop
      apply WP.spec_bind (write_loop (fun i => axisEnc mesh.val[i]!) mesh.val.length _ w1
        (listed_room h hw1) ?_ ?_)
      · intro w2 hw2
        simp only [WP.spec_ok]
        exact ⟨hnd, hz, wrote_listed hw1 hw2⟩
      · intro w2 i hi hr
        dsimp only
        unfold recipe.write_mesh_loop.body
        dsimp only
        rw [if_pos' (len_lt.mpr hi)]
        apply WP.spec_bind (Slice.index_usize_spec mesh i hi)
        rintro ⟨s, x⟩ hs
        simp only [Std.uncurry_apply_pair]
        have hs' : mesh.val[i.val]! = (s, x) := by rw [getElem!_pos mesh.val i.val hi, hs]
        rw [hs', axisEnc, List.length_append] at hr
        rw [hs', axisEnc]
        dsimp only at hr ⊢
        have hsf : TextFits s := by
          have := hf _ (List.getElem_mem hi); rw [← hs] at this; exact this
        apply WP.spec_bind (string_bytes_spec s hsf)
        intro b hb
        have hbt : lenPrefixed (b.val.map (·.val)) = textEnc s := by rw [hb]; rfl
        apply WP.spec_bind (wrote_bytes w2 b (by rw [hbt]; omega))
        intro w3 hw3
        rw [hbt] at hw3
        apply WP.spec_bind (wrote_u64 w3 x (by rw [hw3.2]; omega))
        intro w4 hw4
        step with Usize.add_spec as ⟨i2, hi2⟩
        exact ⟨w4, i2, rfl, hi2, hw3.trans hw4⟩
      · intro w2 i hi
        dsimp only
        unfold recipe.write_mesh_loop.body
        dsimp only
        rw [if_neg' (fun hlt => by have := len_lt.mp hlt; omega)]

/-! ## A set of texts -/

/-- The places below `k` of the texts in order that do not repeat the one before them. -/
def firsts (ks : List recipe.TextKey) (k : ℕ) : List ℕ :=
  (List.range k).filter fun j => ¬ Repeats ks j

/-- `distinct(sorted)`: how many different texts there are. -/
theorem distinct_spec (ks : Slice recipe.TextKey) :
    recipe.distinct ks ⦃ c => c.val = (firsts ks.val ks.val.length).length ⦄ := by
  unfold recipe.distinct recipe.distinct_loop
  have hfl : ∀ k, (firsts ks.val k).length ≤ k := fun k => by
    have := List.length_filter_le (fun j => decide (¬ Repeats ks.val j)) (List.range k)
    simpa [firsts] using this
  have hsucc : ∀ k, (firsts ks.val (k + 1)).length =
      (firsts ks.val k).length + if Repeats ks.val k then 0 else 1 := by
    intro k
    unfold firsts
    rw [List.range_succ, List.filter_append, List.length_append]
    by_cases hr : Repeats ks.val k <;> simp [hr]
  apply loop.spec_decr_nat (fun s : Std.U64 × Std.Usize => ks.val.length - s.2.val)
    (fun s => s.2.val ≤ ks.val.length ∧ s.1.val = (firsts ks.val s.2.val).length)
  · rintro ⟨c, i⟩ ⟨hi, hcv⟩
    dsimp only at hi hcv ⊢
    unfold recipe.distinct_loop.body
    dsimp only
    by_cases hlt : i.val < ks.val.length
    · rw [if_pos' (len_lt.mpr hlt)]
      apply WP.spec_bind (repeats_spec ks i hlt)
      intro b hb
      have hcm : c.val + 1 ≤ U64.max := by
        have h1 := hfl i.val
        have h2 : ks.val.length ≤ Usize.max := ks.property
        have h3 := usize_le_u64
        omega
      apply WP.spec_bind (Pₘ := fun c1 : Std.U64 => c1.val = (firsts ks.val (i.val + 1)).length)
      · rw [hsucc]
        cases b with
        | true => rw [if_pos' rfl, WP.spec_ok, if_pos' (hb.mp rfl)]; exact hcv
        | false =>
          rw [if_neg' (by decide), if_neg' (fun h => absurd (hb.mpr h) (by decide))]
          step with U64.add_spec as ⟨c1, hc1⟩
          rw [hc1, hcv]
      intro c1 hc1
      step with Usize.add_spec as ⟨i2, hi2⟩
      exact ⟨by omega, by rw [hi2]; exact hc1, by omega⟩
    · rw [if_neg' (fun h => hlt (len_lt.mp h)), WP.spec_ok]
      dsimp only
      have hin : i.val = ks.val.length := by omega
      rw [← hin]; exact hcv
  · exact ⟨by simp, by simp [firsts]⟩

theorem flatten_filter {α : Type} (l : List α) (p : α → Prop) [DecidablePred p] (enc : α → List ℕ) :
    (l.map fun a => if p a then [] else enc a).flatten =
      ((l.filter fun a => ¬ p a).map enc).flatten := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons, List.flatten_cons, ih]
    by_cases hp : p a <;> simp [hp]

theorem flatten_filter_le {α : Type} (l : List α) (p : α → Bool) (enc : α → List ℕ) :
    ((l.filter p).map enc).flatten.length ≤ (l.map enc).flatten.length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.flatten_cons, List.length_append]
    by_cases hp : p a
    · rw [List.filter_cons_of_pos hp, List.map_cons, List.flatten_cons, List.length_append]; omega
    · rw [List.filter_cons_of_neg hp]; omega

/-- `D` is the set of `l`'s texts, ascending. -/
def SetOf (l : List String) (D : List (List ℕ)) : Prop :=
  D.Pairwise (fun a b => lexLt a b = true) ∧ ∀ t, t ∈ D ↔ ∃ s ∈ l, textBytes s = t

theorem SetOf.unique {l l' : List String} {D D' : List (List ℕ)} (h : SetOf l D) (h' : SetOf l' D')
    (hs : ∀ s, s ∈ l ↔ s ∈ l') : D = D' := by
  have hne : ∀ {E : List (List ℕ)}, E.Pairwise (fun a b => lexLt a b = true) → E.Nodup := by
    intro E hE
    refine hE.imp fun {a b} hab he => ?_
    rw [he, lexLt_irrefl] at hab
    exact absurd hab (by decide)
  refine List.Perm.eq_of_pairwise
    (fun a b _ _ h1 h2 => absurd (lexLt_asymm _ _ h1) (by rw [h2]; decide)) h.1 h'.1
    ((List.perm_ext_iff_of_nodup (hne h.1) (hne h'.1)).mpr fun t => ?_)
  rw [h.2, h'.2]
  exact ⟨fun ⟨s, h1, h2⟩ => ⟨s, (hs s).mp h1, h2⟩, fun ⟨s, h1, h2⟩ => ⟨s, (hs s).mpr h1, h2⟩⟩

theorem SetOf.same {l l' : List String} {D : List (List ℕ)} (h : SetOf l D) (h' : SetOf l' D) :
    ∀ s, s ∈ l ↔ s ∈ l' := by
  have key : ∀ {a b : List String}, SetOf a D → SetOf b D → ∀ s ∈ a, s ∈ b := by
    intro a b ha hb s hs
    obtain ⟨t, ht, he⟩ := (hb.2 _).mp ((ha.2 _).mpr ⟨s, hs, rfl⟩)
    rw [← textBytes_injective he]; exact ht
  exact fun s => ⟨key h h' s, key h' h s⟩

/-- The different texts of keys in order are their texts' set. -/
theorem Keyed.setOf {l : List String} {ks : List recipe.TextKey}
    (h : Keyed (fun i => l[i]!) l.length ks) :
    SetOf l ((firsts ks ks.length).map fun j => keyText ks[j]!) := by
  constructor
  · refine List.pairwise_map.mpr ?_
    have h1 : (firsts ks ks.length).Pairwise (· < ·) := List.pairwise_lt_range.filter _
    refine h1.imp_of_mem fun {i j} _ hj hij => ?_
    have hj' := List.mem_filter.mp hj
    exact text_lt h.2 hij (List.mem_range.mp hj'.1) (by simpa using hj'.2)
  · -- a text's first place in order does not repeat the one before it
    have hfirst : ∀ j < ks.length, ∃ i ∈ firsts ks ks.length, keyText ks[i]! = keyText ks[j]! := by
      intro j
      induction j using Nat.strong_induction_on with
      | _ j ih =>
        intro hj
        by_cases hr : Repeats ks j
        · obtain ⟨i, hi, he⟩ := ih (j - 1) (by have := hr.1; omega) (by omega)
          exact ⟨i, hi, he.trans hr.2⟩
        · exact ⟨j, List.mem_filter.mpr ⟨List.mem_range.mpr hj, by simpa using hr⟩, rfl⟩
    intro t
    rw [List.mem_map]
    constructor
    · rintro ⟨j, hj, rfl⟩
      have hjl := List.mem_range.mp (List.mem_filter.mp hj).1
      have hk := h.key (List.getElem_mem hjl)
      refine ⟨l[(ks[j]).place.val]!, ?_, ?_⟩
      · rw [getElem!_pos l _ hk.1]; exact List.getElem_mem _
      · rw [getElem!_pos ks j hjl]; exact hk.2.symm
    · rintro ⟨s, hs, rfl⟩
      obtain ⟨p, hp, rfl⟩ := List.getElem_of_mem hs
      have hmem : p ∈ ks.map fun k => k.place.val :=
        h.places.mem_iff.mpr (List.mem_range.mpr hp)
      obtain ⟨k, hk, hkp⟩ := List.mem_map.mp hmem
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hk
      obtain ⟨i, hi, he⟩ := hfirst j hj
      refine ⟨i, hi, ?_⟩
      rw [he, getElem!_pos ks j hj, (h.key (List.getElem_mem hj)).2, hkp, getElem!_pos l p hp]

/-- `write_text_set(w, texts)`: how many different texts, then each ascending. -/
theorem write_text_set_spec (w : framing.DigestWriter) (texts : Slice String)
    (hf : ∀ s ∈ texts.val, TextFits s) (hc : heapCost texts.val.length ≤ Usize.max)
    (h : w.bytes_written.val + (listed textEnc texts.val).length ≤ U64.max) :
    recipe.write_text_set w texts ⦃ w' => ∃ D, SetOf texts.val D ∧
      Wrote w (listed lenPrefixed D) w' ∧
      w'.bytes_written.val ≤ w.bytes_written.val + (listed textEnc texts.val).length ⦄ := by
  unfold recipe.write_text_set
  apply WP.spec_bind (sorted_texts_spec texts hf hc)
  intro ks hk
  dsimp only
  apply WP.spec_bind (distinct_spec _)
  intro c hcv
  rw [deref_val] at hcv
  have hset := hk.setOf
  -- the texts in order are as long as the texts
  have hall : ((List.range ks.val.length).map fun j => lenPrefixed (keyText ks.val[j]!)).flatten.length =
      (texts.val.map textEnc).flatten.length := by
    rw [map_range_get ks.val fun k => lenPrefixed (keyText k)]
    have h1 := (hk.1.map fun p => lenPrefixed p.1).flatten.length_eq
    rw [List.map_map, List.map_map] at h1
    rw [show (ks.val.map fun k => lenPrefixed (keyText k)) = ks.val.map
      ((fun p : List ℕ × ℕ => lenPrefixed p.1) ∘ fun k => (keyText k, k.place.val)) from rfl, h1,
      ← map_range_get texts.val textEnc]
    rfl
  have hloop : ((List.range ks.val.length).map fun j =>
      if Repeats ks.val j then [] else lenPrefixed (keyText ks.val[j]!)).flatten =
      (((firsts ks.val ks.val.length).map fun j => keyText ks.val[j]!).map lenPrefixed).flatten := by
    rw [flatten_filter, List.map_map]; rfl
  have hle : (listed lenPrefixed ((firsts ks.val ks.val.length).map fun j =>
      keyText ks.val[j]!)).length ≤ (listed textEnc texts.val).length := by
    have h1 := flatten_filter_le (List.range ks.val.length) (fun j => decide (¬ Repeats ks.val j))
      fun j => lenPrefixed (keyText ks.val[j]!)
    rw [hall] at h1
    rw [listed, listed, List.length_append, List.length_append, le_length, le_length]
    rw [List.map_map]
    exact Nat.add_le_add_left h1 _
  have hroom : w.bytes_written.val + (listed lenPrefixed
      ((firsts ks.val ks.val.length).map fun j => keyText ks.val[j]!)).length ≤ U64.max :=
    le_trans (Nat.add_le_add_left hle _) h
  apply WP.spec_bind (wrote_u64 w c (by
    rw [hcv, ← List.length_map (f := fun j => keyText ks.val[j]!)]; exact count_room hroom))
  intro w1 hw1
  rw [hcv, ← List.length_map (f := fun j => keyText ks.val[j]!)] at hw1
  unfold recipe.write_text_set_loop
  apply WP.spec_mono (write_loop (fun j => if Repeats ks.val j then [] else
    lenPrefixed (keyText ks.val[j]!)) ks.val.length _ w1 (by
      rw [hloop, hw1.2]
      rw [listed, List.length_append] at hroom
      omega) ?_ ?_)
  · intro w2 hw2
    rw [hloop] at hw2
    have hw := hw1.trans hw2
    exact ⟨_, hset, hw, by rw [hw.2]; exact Nat.add_le_add_left hle _⟩
  · intro w2 i hi hr
    dsimp only at hr ⊢
    unfold recipe.write_text_set_loop.body
    dsimp only
    rw [if_pos' (vec_len_lt.mpr hi)]
    have hds : (alloc.vec.Vec.deref ks).val = ks.val := deref_val ks
    apply WP.spec_bind (repeats_spec (alloc.vec.Vec.deref ks) i (by rw [hds]; exact hi))
    intro b hb
    rw [hds] at hb
    apply WP.spec_bind (Pₘ := fun w3 => Wrote w2 (if Repeats ks.val i.val then [] else
      lenPrefixed (keyText ks.val[i.val]!)) w3)
    · cases b with
      | true => rw [if_pos' rfl, WP.spec_ok, if_pos' (hb.mp rfl)]; exact Wrote.nil w2
      | false =>
        have hnr : ¬ Repeats ks.val i.val := fun h => absurd (hb.mpr h) (by decide)
        rw [if_neg' (by decide), if_neg' hnr]
        rw [if_neg' hnr] at hr
        simp only [alloc.vec.Vec.index_slice_index]
        apply WP.spec_bind (alloc.vec.Vec.index_usize_spec ks i hi)
        intro tk htk
        have htk' : ks.val[i.val]! = tk := by rw [getElem!_pos ks.val i.val hi]; exact htk.symm
        rw [htk'] at hr ⊢
        have ht : (alloc.vec.Vec.deref tk.text).val.map (·.val) = keyText tk := by rw [deref_val]; rfl
        have hw := wrote_bytes w2 (alloc.vec.Vec.deref tk.text) (by rw [ht]; exact hr)
        rw [ht] at hw
        exact hw
    intro w3 hw3
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨w3, i2, rfl, hi2, hw3⟩
  · intro w2 i hi
    dsimp only
    unfold recipe.write_text_set_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := vec_len_lt.mp hlt; omega)]

/-! ## Optional fields -/

theorem write_optional_hash_spec (w : framing.DigestWriter) (d : Option (Std.Array Std.U8 32#usize))
    (h : w.bytes_written.val + (optional digestBytes d).length ≤ U64.max) :
    recipe.write_optional_hash w d ⦃ w' => Wrote w (optional digestBytes d) w' ⦄ := by
  unfold recipe.write_optional_hash
  cases d with
  | none => exact wrote_u8 w 0#u8 (by simpa [optional] using h)
  | some a =>
    rw [optional, List.length_cons] at h
    dsimp only
    apply WP.spec_bind (wrote_u8 w 1#u8 (by omega))
    intro w1 hw1
    have h1 := hw1.2
    rw [List.length_singleton] at h1
    exact WP.spec_mono (wrote_hash w1 a (by omega)) fun w2 hw2 => hw1.trans hw2

theorem write_optional_text_spec (w : framing.DigestWriter) (t : Option Str)
    (h : w.bytes_written.val + (optional strEnc t).length ≤ U64.max) :
    recipe.write_optional_text w t ⦃ w' => Wrote w (optional strEnc t) w' ⦄ := by
  unfold recipe.write_optional_text
  cases t with
  | none => exact wrote_u8 w 0#u8 (by simpa [optional] using h)
  | some a =>
    rw [optional, List.length_cons] at h
    dsimp only
    apply WP.spec_bind (wrote_u8 w 1#u8 (by omega))
    intro w1 hw1
    have h1 := hw1.2
    rw [List.length_singleton] at h1
    exact WP.spec_mono (wrote_str w1 a (by omega)) fun w2 hw2 => hw1.trans hw2

end Rime.Canon
