import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Slices

/-!
# The heapsort (`rime_canon::cert::heapsort`)

`heapsort` sorts any slice of sort keys whose comparison returns and counts one, never reading past
the slice and making at most `heapCost d` comparisons on `d` keys: each sift-down walks from a node
to a child at least twice as deep, at most `log₂ end` steps of two comparisons.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- A sort key's comparison returns, counting one comparison. -/
def Counts {K : Type} (inst : cert.SortKey K) : Prop :=
  ∀ a b (c : Std.Usize), c.val + 1 ≤ Usize.max → inst.less a b c ⦃ r => r.2.val = c.val + 1 ⦄

/-- The comparisons a sift-down below `fin` makes, at most. -/
def siftCost (fin : ℕ) : ℕ := 2 * Nat.log 2 fin + 2

/-- The comparisons a heapsort of `d` keys makes, at most. -/
def heapCost (d : ℕ) : ℕ := (d / 2 + d) * siftCost d

theorem log_step {r l : ℕ} (h : 2 * r + 1 ≤ l) : Nat.log 2 (r + 1) + 1 ≤ Nat.log 2 (l + 1) := by
  have h1 : Nat.log 2 ((r + 1) * 2) = Nat.log 2 (r + 1) + 1 :=
    Nat.log_mul_base (by norm_num) (by omega)
  have h2 : Nat.log 2 ((r + 1) * 2) ≤ Nat.log 2 (l + 1) := Nat.log_mono_right (by omega)
  omega

/-- `sift_down`'s loop: while sifting, the comparisons so far at most two a level descended; once
done, two more. -/
def Sifting {K : Type} [Inhabited K] (a0 : Slice K) (fin start : Std.Usize) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize × Bool → Prop
  | (arr, c, root, more) => arr.length = a0.length ∧ start.val ≤ root.val ∧ root.val < fin.val ∧
    c.val + 2 * Nat.log 2 (start.val + 1) ≤
      c0.val + 2 * Nat.log 2 (root.val + 1) + (if more then 0 else 2) ∧ EntriesOf arr a0

set_option linter.unusedTactic false in
/-- `sift_down(arr, start, fin, c)`: at most `siftCost fin` comparisons, the slice's length and
entries kept. -/
@[step]
theorem sift_down_spec {K : Type} [Inhabited K] (inst : cert.SortKey K) (hk : Counts inst)
    (arr : Slice K) (start fin c : Std.Usize) (hs : start.val < fin.val)
    (hf : fin.val ≤ arr.length) (hc : c.val + siftCost fin.val ≤ Usize.max) :
    cert.sift_down inst arr start fin c ⦃ r =>
      r.1.length = arr.length ∧ r.2.val ≤ c.val + siftCost fin.val ∧ EntriesOf r.1 arr ⦄ := by
  unfold cert.sift_down cert.sift_down_loop
  have hlog : ∀ x, x < fin.val → Nat.log 2 (x + 1) ≤ Nat.log 2 fin.val :=
    fun x hx => Nat.log_mono_right (by omega)
  apply loop.spec_decr_nat
    (fun (s : Slice K × Std.Usize × Std.Usize × Bool) =>
      2 * (fin.val - s.2.2.1.val) + (if s.2.2.2 then 1 else 0))
    (Sifting arr fin start c)
  · rintro ⟨a, cc, root, more⟩ ⟨hal, hsr, hrf, hcc, hent⟩
    dsimp only at hal hsr hrf hcc hent ⊢
    unfold cert.sift_down_loop.body
    have hlr := hlog root.val hrf
    rcases more with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      refine ⟨by omega, ?_, hent⟩
      simp only [siftCost]
      have := hlog start.val hs
      simp only [Bool.false_eq_true, ↓reduceIte] at hcc
      omega
    simp only [↓reduceIte] at hcc ⊢
    step as ⟨half, hhalf⟩
    split
    · rename_i hlt
      have hlt' : root.val < fin.val / 2 := by scalar_tac
      step as ⟨i1, hi1⟩
      step as ⟨left, hleft⟩
      step as ⟨t, ht⟩
      step as ⟨t1, ht1⟩
      have hc1 : cc.val + 1 ≤ Usize.max := by
        have := hlog start.val hs
        simp only [siftCost] at hc
        omega
      apply WP.spec_bind (hk t t1 cc hc1)
      rintro ⟨b, cc1⟩ hcc1
      dsimp only at hcc1
      simp only [Std.uncurry_apply_pair]
      have hl1 : (if b = true then ok left else ok root : Result Std.Usize) =
          ok (if b = true then left else root) := by split <;> rfl
      rw [hl1, bind_ok]
      have hlg : (if b = true then left else root) = left ∨ (if b = true then left else root) = root :=
        by split <;> simp
      generalize hg : (if b = true then left else root) = lg at hlg ⊢
      have hlgf : lg.val < fin.val := by rcases hlg with rfl | rfl <;> scalar_tac
      step as ⟨right, hright⟩
      apply WP.spec_bind (Pₘ := fun (p : Std.Usize × Std.Usize) => p.1.val ≤ cc1.val + 1 ∧
        (p.2 = lg ∨ p.2 = right) ∧ (p.2 = right → right.val < fin.val))
      · split
        · rename_i hrf'
          step as ⟨t2, ht2⟩
          step as ⟨t3, ht3⟩
          have hc2 : cc1.val + 1 ≤ Usize.max := by
            have := hlog start.val hs
            simp only [siftCost] at hc
            omega
          apply WP.spec_bind (hk t2 t3 cc1 hc2)
          rintro ⟨b1, cc3⟩ hcc3
          dsimp only at hcc3
          simp only [Std.uncurry_apply_pair]
          have hl2 : (if b1 = true then ok right else ok lg : Result Std.Usize) =
              ok (if b1 = true then right else lg) := by split <;> rfl
          rw [hl2, bind_ok, WP.spec_ok]
          refine ⟨by first | omega | (dsimp only; omega), ?_, ?_⟩
          · split <;> simp
          · intro _; scalar_tac
        · simp only [WP.spec_ok]
          exact ⟨by omega, by simp, fun h => by rw [← h]; exact hlgf⟩
      rintro ⟨cc2, lg1⟩ ⟨hcc2, hlg1, hlgr⟩
      dsimp only at hcc2 hlg1 hlgr
      simp only [Std.uncurry_apply_pair]
      have hlg1f : lg1.val < fin.val := by
        rcases hlg1 with rfl | rfl
        · exact hlgf
        · exact hlgr rfl
      split
      · rename_i heq
        simp only [WP.spec_ok]
        refine ⟨⟨hal, hsr, hrf, ?_, hent⟩, by simp⟩
        simp only [Bool.false_eq_true, ↓reduceIte]
        omega
      · rename_i hne
        have hdeep : 2 * root.val + 1 ≤ lg1.val := by
          rcases hlg1 with rfl | rfl
          · rcases hlg with rfl | rfl
            · scalar_tac
            · exact absurd rfl hne
          · scalar_tac
        have hls := log_step hdeep
        step as ⟨a1, ha1, ha2, ha3, ha4⟩
        have hent1 : EntriesOf a1 arr :=
          (entriesOf_swap (by omega) (by omega) ha1 ha2 ha3 ha4).trans hent
        refine ⟨⟨by omega, by omega, hlg1f, ?_, hent1⟩, by simp; omega⟩
        simp only [↓reduceIte]
        omega
    · rename_i hge
      simp only [WP.spec_ok]
      refine ⟨by omega, ?_, hent⟩
      simp only [siftCost]
      have := hlog start.val hs
      omega
  · refine ⟨rfl, le_refl _, hs, ?_, EntriesOf.refl _⟩
    simp

theorem siftCost_mono {a b : ℕ} (h : a ≤ b) : siftCost a ≤ siftCost b := by
  have := Nat.log_mono_right (b := 2) h
  simp only [siftCost]
  omega

/-- The heap-building loop: the sift-downs from `len / 2` down to `s.2.2` done. -/
def Building {K : Type} [Inhabited K] (a0 : Slice K) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize → Prop
  | (arr, c, start) => arr.length = a0.length ∧ start.val ≤ a0.length / 2 ∧
    c.val ≤ c0.val + (a0.length / 2 - start.val) * siftCost a0.length ∧ EntriesOf arr a0

/-- The sorting loop: the sift-downs below `len` down to `s.2.2` done. -/
def Sorting {K : Type} [Inhabited K] (a0 : Slice K) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize → Prop
  | (arr, c, fin) => arr.length = a0.length ∧ 1 ≤ fin.val ∧ fin.val ≤ a0.length ∧
    c.val ≤ c0.val + (a0.length - fin.val) * siftCost a0.length ∧ EntriesOf arr a0

/-- `heapsort(arr, c)`: the slice's length and entries kept, at most `heapCost` comparisons. -/
@[step]
theorem heapsort_spec {K : Type} [Inhabited K] (inst : cert.SortKey K) (hk : Counts inst)
    (arr : Slice K) (c : Std.Usize) (hc : c.val + heapCost arr.length ≤ Usize.max) :
    cert.heapsort inst arr c ⦃ r =>
      r.1.length = arr.length ∧ r.2.val ≤ c.val + heapCost arr.length ∧ EntriesOf r.1 arr ⦄ := by
  unfold cert.heapsort
  dsimp only
  split
  · simp only [WP.spec_ok]
    exact ⟨by simp, by simp, EntriesOf.refl _⟩
  rename_i h2
  have hsl : (Slice.len arr).val = arr.length := by simp [Slice.len, Slice.length]
  have hlen : 2 ≤ arr.length := by rw [← hsl]; scalar_tac
  -- the comparisons the sift-downs make, `S` each at most
  have hsplit : ∀ a b : ℕ, a + b ≤ arr.length / 2 + arr.length →
      a * siftCost arr.length + b * siftCost arr.length ≤ heapCost arr.length := by
    intro a b hab
    rw [← Nat.add_mul]
    exact Nat.mul_le_mul_right _ hab
  step as ⟨start, hstart⟩
  have hstart' : start.val = arr.length / 2 := by rw [hstart, hsl]
  unfold cert.heapsort_loop0
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Slice K × Std.Usize × Std.Usize) => s.2.2.val)
    (Building arr c)
    (fun (r : Slice K × Std.Usize) => r.1.length = arr.length ∧
      r.2.val ≤ c.val + (arr.length / 2) * siftCost arr.length ∧ EntriesOf r.1 arr)
    _ _ ?_ ?_)
  · rintro ⟨a1, c1⟩ ⟨ha1, hc1, hent1⟩
    dsimp only at ha1 hc1 hent1 ⊢
    unfold cert.heapsort_loop1
    have hfin : (arr.length / 2) * siftCost arr.length + (arr.length - 1) * siftCost arr.length ≤
        heapCost arr.length := hsplit _ _ (by omega)
    apply WP.spec_mono (loop.spec_decr_nat
      (fun (s : Slice K × Std.Usize × Std.Usize) => s.2.2.val)
      (Sorting arr c1)
      (fun (r : Slice K × Std.Usize) => r.1.length = arr.length ∧
        r.2.val ≤ c1.val + (arr.length - 1) * siftCost arr.length ∧ EntriesOf r.1 arr)
      _ _ ?_ ?_)
    · rintro ⟨a2, c2⟩ ⟨ha2, hc2, hent2⟩
      dsimp only at ha2 hc2 hent2
      refine ⟨ha2, ?_, hent2⟩
      calc c2.val ≤ c1.val + (arr.length - 1) * siftCost arr.length := hc2
        _ ≤ c.val + arr.length / 2 * siftCost arr.length + (arr.length - 1) * siftCost arr.length :=
          Nat.add_le_add_right hc1 _
        _ ≤ c.val + heapCost arr.length := by rw [Nat.add_assoc]; exact Nat.add_le_add_left hfin _
    · rintro ⟨a, cc, fin⟩ ⟨hal, hf1, hfl, hcc, hent⟩
      dsimp only at hal hf1 hfl hcc hent ⊢
      unfold cert.heapsort_loop1.body
      split
      · rename_i hgt
        have hgt' : 1 < fin.val := by scalar_tac
        step as ⟨fin1, hfin1⟩
        have hal' : a.val.length = arr.length := hal
        step as ⟨a1, hs1, hs2, hs3, hs4⟩
        have hentS : EntriesOf a1 arr :=
          (entriesOf_swap (by omega) (by omega) hs1 hs2 hs3 hs4).trans hent
        have hS := siftCost_mono (show fin1.val ≤ arr.length by omega)
        have hstep : (arr.length - fin1.val) * siftCost arr.length =
            (arr.length - fin.val) * siftCost arr.length + siftCost arr.length := by
          rw [show arr.length - fin1.val = (arr.length - fin.val) + 1 by omega, Nat.succ_mul]
        have hbound := hsplit (arr.length / 2) (arr.length - fin1.val) (by omega)
        rw [hstep] at hbound
        have hpre : cc.val + siftCost fin1.val ≤ Usize.max := by
          generalize (arr.length / 2) * siftCost arr.length = A at hbound hc1
          generalize (arr.length - fin.val) * siftCost arr.length = B at hbound hcc
          omega
        apply WP.spec_bind (sift_down_spec inst hk a1 0#usize fin1 cc (by simp; omega)
          (by omega) hpre)
        rintro ⟨a2, cc2⟩ ⟨ha2l, hcc2, hent2⟩
        dsimp only at ha2l hcc2 hent2
        simp only [Std.uncurry_apply_pair, WP.spec_ok]
        refine ⟨⟨by omega, by omega, by omega, ?_, hent2.trans hentS⟩, by omega⟩
        rw [hstep]
        generalize (arr.length - fin.val) * siftCost arr.length = B at hcc ⊢
        omega
      · rename_i hle
        simp only [WP.spec_ok]
        refine ⟨hal, ?_, hent⟩
        have : fin.val = 1 := by scalar_tac
        rw [this] at hcc
        exact hcc
    · exact ⟨ha1, by rw [hsl]; omega, by rw [hsl], by rw [hsl]; simp, hent1⟩
  · rintro ⟨a, cc, st⟩ ⟨hal, hst, hcc, hent⟩
    dsimp only at hal hst hcc hent ⊢
    unfold cert.heapsort_loop0.body
    split
    · rename_i hgt
      have hgt' : 0 < st.val := by scalar_tac
      step as ⟨st1, hst1⟩
      have hstep : (arr.length / 2 - st1.val) * siftCost arr.length =
          (arr.length / 2 - st.val) * siftCost arr.length + siftCost arr.length := by
        rw [show arr.length / 2 - st1.val = (arr.length / 2 - st.val) + 1 by omega, Nat.succ_mul]
      have hbound := hsplit (arr.length / 2 - st1.val) 0 (by omega)
      rw [hstep] at hbound
      have hpre : cc.val + siftCost arr.length ≤ Usize.max := by
        simp only [Nat.zero_mul, Nat.add_zero] at hbound
        generalize (arr.length / 2 - st.val) * siftCost arr.length = X at hbound hcc
        omega
      apply WP.spec_bind (sift_down_spec inst hk a st1 (Slice.len arr) cc
        (by rw [hsl]; omega) (by rw [hsl, hal]) (by rw [hsl]; exact hpre))
      rintro ⟨a1, cc1⟩ ⟨ha1l, hcc1, hent1⟩
      dsimp only at ha1l hcc1 hent1
      rw [hsl] at hcc1
      simp only [Std.uncurry_apply_pair, WP.spec_ok]
      refine ⟨⟨by omega, by omega, ?_, hent1.trans hent⟩, by omega⟩
      rw [hstep]
      generalize (arr.length / 2 - st.val) * siftCost arr.length = X at hcc ⊢
      omega
    · rename_i hle
      simp only [WP.spec_ok]
      refine ⟨hal, ?_, hent⟩
      have : st.val = 0 := by scalar_tac
      rw [this] at hcc
      simpa using hcc
  · exact ⟨rfl, by omega, by rw [hstart']; simp, EntriesOf.refl _⟩

/-! ## The two sort keys -/

/-- The lexicographic order of two lists of numbers, a proper prefix first. -/
def lexLt : List ℕ → List ℕ → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | x :: xs, y :: ys => decide (x < y) || (decide (x = y) && lexLt xs ys)

/-- Two lists of numbers in three-way order: `-1` below, `0` equal, `1` above. -/
def ord3 (xs ys : List ℕ) : Std.I8 := if lexLt xs ys then (-1)#i8 else if xs = ys then 0#i8 else 1#i8

theorem u64_eq_val {a b : Std.U64} : a = b ↔ a.val = b.val :=
  ⟨fun h => by rw [h], fun h => Rime.Canon.scalar_eq_of_val h⟩

theorem u32_eq_val {a b : Std.U32} : a = b ↔ a.val = b.val :=
  ⟨fun h => by rw [h], fun h => Rime.Canon.scalar_eq_of_val h⟩

/-- One word of a four-word comparison decides, or passes the comparison on. -/
theorem ord3_cons (x y : ℕ) (xs ys : List ℕ) :
    ord3 (x :: xs) (y :: ys) = if x < y then (-1)#i8 else if x = y then ord3 xs ys else 1#i8 := by
  unfold ord3
  by_cases h1 : x < y
  · simp [lexLt, h1]
  by_cases h2 : x = y
  · subst h2
    simp [lexLt]
  · have h3 : ¬ (x :: xs = y :: ys) := fun e => h2 (List.cons.inj e).1
    simp [lexLt, h1, h2, h3]

@[step]
theorem words4_cmp_spec (a0 a1 a2 a3 b0 b1 b2 b3 : Std.U64) :
    cert.words4_cmp a0 a1 a2 a3 b0 b1 b2 b3 ⦃ r =>
      r = ord3 [a0.val, a1.val, a2.val, a3.val] [b0.val, b1.val, b2.val, b3.val] ⦄ := by
  unfold cert.words4_cmp
  rw [ord3_cons, ord3_cons, ord3_cons, ord3_cons]
  have hnil : ord3 [] [] = 0#i8 := by simp [ord3, lexLt]
  rw [hnil]
  simp only [bne_iff_ne, ne_eq, u64_eq_val, UScalar.lt_equiv]
  split_ifs <;> simp_all

@[step]
theorem bytes32_to_be_words_spec (a : Std.Array Std.U8 32#usize) :
    cert.bytes32_to_be_words a ⦃ _ => True ⦄ := by
  unfold cert.bytes32_to_be_words
  step*

@[step]
theorem bytes32_cmp_spec (a b : Std.Array Std.U8 32#usize) :
    cert.bytes32_cmp a b ⦃ _ => True ⦄ := by
  unfold cert.bytes32_cmp
  step*

/-- Digests compare by `bytes32_cmp`, one comparison counted. -/
theorem digest_counts : Counts ArrayU832.Insts.Rime_canonCertSortKey := by
  intro a b c hc
  simp only [ArrayU832.Insts.Rime_canonCertSortKey.less]
  step*

theorem lexLt_irrefl (xs : List ℕ) : lexLt xs xs = false := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [lexLt, ih]

/-- Lists compare by their first parts of one length, then by the rest. -/
theorem lexLt_append (xs ys us vs : List ℕ) (h : xs.length = us.length) :
    lexLt (xs ++ ys) (us ++ vs) = (lexLt xs us || (decide (xs = us) && lexLt ys vs)) := by
  induction xs generalizing us with
  | nil =>
    cases us with
    | nil => simp [lexLt]
    | cons u us => simp at h
  | cons x xs ih =>
    cases us with
    | nil => simp at h
    | cons u us =>
      simp only [List.cons_append, lexLt, ih us (by simpa using h), List.cons.injEq]
      by_cases hlt : x < u
      · simp [hlt]
      by_cases hxu : x = u
      · subst hxu
        simp
      · simp [hlt, hxu]

theorem ord3_zero_iff (xs ys : List ℕ) : ord3 xs ys = 0#i8 ↔ xs = ys := by
  unfold ord3
  by_cases h : xs = ys
  · subst h
    simp [lexLt_irrefl]
  · by_cases hl : lexLt xs ys <;> simp [hl, h]

/-- Of two different lists, the first is below exactly where the three-way order is negative. -/
theorem ord3_neg (xs ys : List ℕ) (h : xs ≠ ys) : decide (ord3 xs ys < 0#i8) = lexLt xs ys := by
  unfold ord3
  by_cases hl : lexLt xs ys <;> simp [hl, h]

/-- A sort key's fields in the order its comparison reads them: rank, primary digest, secondary
digest, extra degree, own digest, then original position. -/
def edgeKey (k : cert.EdgeSortKey) : List ℕ :=
  [k.sort_rank.val, k.p0.val, k.p1.val, k.p2.val, k.p3.val, k.s0.val, k.s1.val, k.s2.val, k.s3.val,
    k.extra_deg.val, k.o0.val, k.o1.val, k.o2.val, k.o3.val, k.orig_pos.val]

/-- `edge_key_less(a, b)`: whether `a`'s fields come lexicographically before `b`'s, one comparison
counted. -/
theorem edge_key_less_spec (a b : cert.EdgeSortKey) (c : Std.Usize) (hc : c.val + 1 ≤ Usize.max) :
    cert.edge_key_less a b c ⦃ r => r.1 = lexLt (edgeKey a) (edgeKey b) ∧ r.2.val = c.val + 1 ⦄ := by
  unfold cert.edge_key_less
  step as ⟨c1, hc1⟩
  have hk : ∀ k : cert.EdgeSortKey, edgeKey k = k.sort_rank.val ::
      ([k.p0.val, k.p1.val, k.p2.val, k.p3.val] ++ ([k.s0.val, k.s1.val, k.s2.val, k.s3.val] ++
        (k.extra_deg.val :: ([k.o0.val, k.o1.val, k.o2.val, k.o3.val] ++ [k.orig_pos.val])))) :=
    fun _ => rfl
  rw [hk a, hk b]
  simp only [lexLt]
  by_cases hr : a.sort_rank = b.sort_rank
  swap
  · rw [if_pos' (bne_iff_ne.mpr hr)]
    have hr' : ¬ a.sort_rank.val = b.sort_rank.val := fun e => hr (u32_eq_val.mpr e)
    simp only [WP.spec_ok, hc1, and_true, hr', decide_false, Bool.false_and, Bool.or_false,
      UScalar.lt_equiv]
  rw [if_neg' (by simp [hr])]
  have hr' : a.sort_rank.val = b.sort_rank.val := u32_eq_val.mp hr
  simp only [hr', lt_irrefl, decide_false, decide_true, Bool.false_or, Bool.true_and]
  rw [lexLt_append _ _ _ _ (by simp)]
  step with words4_cmp_spec as ⟨k1, hk1⟩
  by_cases hp : [a.p0.val, a.p1.val, a.p2.val, a.p3.val] = [b.p0.val, b.p1.val, b.p2.val, b.p3.val]
  swap
  · rw [if_pos' (by rw [hk1, bne_iff_ne, ne_eq, ord3_zero_iff]; exact hp)]
    simp only [WP.spec_ok, hc1, and_true, hk1, ord3_neg _ _ hp, hp, decide_false,
      Bool.false_and, Bool.or_false]
  rw [if_neg' (by rw [hk1, bne_iff_ne, ne_eq, not_not, ord3_zero_iff]; exact hp)]
  simp only [hp, lexLt_irrefl, decide_true, Bool.true_and, Bool.false_or]
  rw [lexLt_append _ _ _ _ (by simp)]
  step with words4_cmp_spec as ⟨k2, hk2⟩
  by_cases hs : [a.s0.val, a.s1.val, a.s2.val, a.s3.val] = [b.s0.val, b.s1.val, b.s2.val, b.s3.val]
  swap
  · rw [if_pos' (by rw [hk2, bne_iff_ne, ne_eq, ord3_zero_iff]; exact hs)]
    simp only [WP.spec_ok, hc1, and_true, hk2, ord3_neg _ _ hs, hs, decide_false,
      Bool.false_and, Bool.or_false]
  rw [if_neg' (by rw [hk2, bne_iff_ne, ne_eq, not_not, ord3_zero_iff]; exact hs)]
  simp only [hs, lexLt_irrefl, decide_true, Bool.true_and, Bool.false_or]
  by_cases hd : a.extra_deg = b.extra_deg
  swap
  · rw [if_pos' (bne_iff_ne.mpr hd)]
    have hd' : ¬ a.extra_deg.val = b.extra_deg.val := fun e => hd (u32_eq_val.mpr e)
    simp only [WP.spec_ok, hc1, and_true, lexLt, hd', decide_false, Bool.false_and,
      Bool.or_false, UScalar.lt_equiv]
  rw [if_neg' (by simp [hd])]
  have hd' : a.extra_deg.val = b.extra_deg.val := u32_eq_val.mp hd
  simp only [lexLt, hd', lt_irrefl, decide_false, decide_true, Bool.false_or, Bool.true_and]
  rw [lexLt_append _ _ _ _ (by simp)]
  step with words4_cmp_spec as ⟨k3, hk3⟩
  by_cases ho : [a.o0.val, a.o1.val, a.o2.val, a.o3.val] = [b.o0.val, b.o1.val, b.o2.val, b.o3.val]
  swap
  · rw [if_pos' (by rw [hk3, bne_iff_ne, ne_eq, ord3_zero_iff]; exact ho)]
    simp only [WP.spec_ok, hc1, and_true, hk3, ord3_neg _ _ ho, ho, decide_false,
      Bool.false_and, Bool.or_false]
  rw [if_neg' (by rw [hk3, bne_iff_ne, ne_eq, not_not, ord3_zero_iff]; exact ho)]
  rw [ho, lexLt_irrefl]
  simp only [decide_true, Bool.true_and, Bool.false_or, WP.spec_ok, hc1, and_true, lexLt,
    Bool.and_false, Bool.or_false, UScalar.lt_equiv]

/-- Sort keys compare by `edge_key_less`, one comparison counted. -/
theorem edge_key_counts : Counts cert.EdgeSortKey.Insts.Rime_canonCertSortKey := by
  intro a b c hc
  simp only [cert.EdgeSortKey.Insts.Rime_canonCertSortKey.less]
  exact WP.spec_mono (edge_key_less_spec a b c hc) (fun r h => h.2)

end Rime.Canon
