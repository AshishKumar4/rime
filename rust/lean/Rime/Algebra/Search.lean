import Rime.Algebra.OptimalCheck

/-!
# Soundness of exact search-cover certificates (`rime_algebra::validate::search::check_search_cover`)

`check_search_cover_sound`: where `check_search_cover` accepts a preorder split tree `tree` for a
`ChoiceProblem`, returning `Ok leaves`, every rooted feasible acyclic choice `x` of `p` matches some
leaf `leaf ∈ leaves`:
- `x` takes every node in `leaf.chosen_nodes`;
- whenever `leaf.complete = true`, `x` takes *exactly* the nodes in `leaf.chosen_nodes` (proved via
  `feasible_rooted` and `taken_unique` with zero monotonicity assumptions);
- whenever `allow_pruned = false`, every returned leaf has `leaf.complete = true`.

Reuses the preorder split/backup and structural-row machinery already proved in
`Rime.Algebra.OptimalCheck` (`Stacked`, `Pending`, `AgreesFix`, `backup_spec`, `stacked_split`,
`class_shut_spec`, `all_taken_spec`, `has_span_spec`).
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')

namespace Rime.Algebra

open validate.kernel validate.replay validate.choice validate.optimal validate.search

/-- Structural layout of a `ChoiceProblem` (independent of price arrays). -/
def ProblemLaid (p : ChoiceProblem) : Prop :=
  (∀ x ∈ p.node_owner.val, x.val < p.num_classes.val) ∧
  SpansOk (vdims p.child_indptr) p.child_classes.length ∧
  p.child_indptr.length = p.node_owner.length + 1 ∧
  (∀ x ∈ p.child_classes.val, x.val < p.num_classes.val) ∧
  (∀ x ∈ p.roots.val, x.val < p.num_classes.val) ∧
  SpansOk (vdims p.cut_indptr) p.cut_nodes.length ∧
  (∀ x ∈ p.cut_nodes.val, x.val < p.node_owner.length)

theorem problem_laid_spec (p : ChoiceProblem) :
    problem_laid p ⦃ b => b = true → ProblemLaid p ⦄ := by
  unfold problem_laid
  step with all_below_spec as ⟨b0, hb0⟩
  by_cases h0 : b0 = true
  swap
  · rw [if_neg' h0, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' h0]
  step with spans_ok_spec as ⟨b1, hb1⟩
  by_cases h1 : b1 = true
  swap
  · rw [if_neg' h1, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' h1]
  have hsp_ch : SpansOk (vdims p.child_indptr) p.child_classes.length := spans_of_ok hb1 h1
  have hch_pos : 0 < p.child_indptr.length := by
    have : 0 < (vdims p.child_indptr).length := List.length_pos_of_ne_nil hsp_ch.1
    simpa [vdims] using this
  step as ⟨i2, hi2⟩
  by_cases hlen : i2 = alloc.vec.Vec.len p.node_owner
  swap
  · rw [if_neg' hlen, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hlen]
  have hch_len : p.child_indptr.length = p.node_owner.length + 1 := by
    have := congrArg UScalar.val hlen
    rw [hi2, alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
    omega
  step with all_below_spec as ⟨b2, hb2⟩
  by_cases h2 : b2 = true
  swap
  · rw [if_neg' h2, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' h2]
  step with all_below_spec as ⟨b3, hb3⟩
  by_cases h3 : b3 = true
  swap
  · rw [if_neg' h3, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' h3]
  step with spans_ok_spec as ⟨b4, hb4⟩
  by_cases h4 : b4 = true
  swap
  · rw [if_neg' h4, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' h4]
  apply WP.spec_mono (all_below_spec _ _)
  intro b5 hb5 h5
  refine ⟨below_of hb0 h0, hsp_ch, hch_len, below_of hb2 h2, below_of hb3 h3,
    spans_of_ok hb4 h4, ?_⟩
  intro x hx
  have := hb5 h5 x (by rw [slice_val_deref]; exact hx)
  rwa [alloc.vec.Vec.len_val] at this

/-- `reads(p, n, d)` under structural `ProblemLaid p`. -/
theorem reads_spec_prob (p : ChoiceProblem) (hl : ProblemLaid p) (n d : Std.Usize)
    (hn : n.val < p.node_owner.length) :
    reads p n d ⦃ b => b = true ↔ d.val ∈ kidsOf p n.val ⦄ := by
  obtain ⟨-, hsp, hipl, -⟩ := hl
  have hcil : p.child_indptr.length = p.child_indptr.val.length := rfl
  have hccl : p.child_classes.length = p.child_classes.val.length := rfl
  have hvdl : (vdims p.child_indptr).length = p.child_indptr.length := by simp [vdims]
  have hlo : (p.child_indptr.val[n.val]!).val = (vdims p.child_indptr)[n.val]! :=
    vdims_get _ _ (by omega)
  have hhi : (p.child_indptr.val[n.val + 1]!).val = (vdims p.child_indptr)[n.val + 1]! :=
    vdims_get _ _ (by omega)
  have hle : (vdims p.child_indptr)[n.val]! ≤ (vdims p.child_indptr)[n.val + 1]! :=
    spans_mono hsp _ (by omega)
  have htop : (vdims p.child_indptr)[n.val + 1]! ≤ p.child_classes.length :=
    spans_le_last hsp _ (by omega)
  set lo := (vdims p.child_indptr)[n.val]!
  set hi := (vdims p.child_indptr)[n.val + 1]!
  unfold reads
  step with alloc.vec.Vec.index_usize_spec as ⟨j0, hj0⟩
  have hj0v : j0.val = lo := by rw [← hlo, getElem!_pos _ _ (by omega), hj0]
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => lo ≤ j.val ∧ j.val ≤ hi ∧
    (∀ i, lo ≤ i → i < j.val → (p.child_classes.val[i]!).val ≠ d.val) ∧
    (j.val < hi → (p.child_classes.val[j.val]!).val = d.val))
  · unfold reads_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => hi - j.val)
      (fun (j : Std.Usize) => lo ≤ j.val ∧ j.val ≤ hi ∧
        ∀ i, lo ≤ i → i < j.val → (p.child_classes.val[i]!).val ≠ d.val)
    · rintro j ⟨h1, h2, h3⟩
      unfold reads_loop.body
      step as ⟨n1, hn1⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
      have hev : e.val = hi := by
        have h1 : p.child_indptr.val[n1.val]! = e := by rw [getElem!_pos _ _ (by omega), he]
        rw [← h1, hn1, hhi]
      by_cases hjl : j.val < hi
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by omega))]
        step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
        have hxv : p.child_classes.val[j.val]! = x := by rw [getElem!_pos _ _ (by omega), hx]
        by_cases hxd : x.val = d.val
        · rw [if_neg' (by simp [bne_iff_ne, ne_eq, usize_eq_iff, hxd]), WP.spec_ok]
          exact ⟨h1, h2, h3, fun _ => by rw [hxv, hxd]⟩
        · rw [if_pos' (by simp [bne_iff_ne, ne_eq, hxd])]
          step as ⟨j1, hj1⟩
          refine ⟨by omega, by omega, fun i hi1 hi2 => ?_, by omega⟩
          rcases Nat.lt_or_ge i j.val with h | h
          · exact h3 i hi1 h
          · rw [show i = j.val by omega, hxv]; exact hxd
      · rw [if_neg' (fun h => hjl (by have := (UScalar.lt_equiv _ _).mp h; omega)), WP.spec_ok]
        exact ⟨h1, h2, h3, fun h => absurd h hjl⟩
    · exact ⟨by omega, by omega, fun i h1 h2 => absurd h2 (by omega)⟩
  · rintro j ⟨h1, h2, h3, h4⟩
    step as ⟨n1, hn1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
    have hev : e.val = hi := by
      have h1 : p.child_indptr.val[n1.val]! = e := by rw [getElem!_pos _ _ (by omega), he]
      rw [← h1, hn1, hhi]
    rw [decide_eq_true_iff, UScalar.lt_equiv, hev]
    unfold kidsOf
    constructor
    · intro hjl
      refine List.mem_map.mpr ⟨p.child_classes.val[j.val]!, ?_, h4 hjl⟩
      exact mem_spanOf _ _ _ _ (by rw [hlo]; exact h1) (by rw [hhi]; exact hjl) (by omega)
    · intro hmem
      obtain ⟨y, hy, hyd⟩ := List.mem_map.mp hmem
      obtain ⟨i, hi1, hi2, -, hiy⟩ := (mem_spanOf_iff _ _ _ _).mp hy
      rw [hlo] at hi1
      rw [hhi] at hi2
      by_contra hjl
      exact h3 i hi1 (by omega) (by rw [hiy, hyd])

/-- Cycle `i` listed in `tree`. -/
def searchCycleOf (tree : SearchTree) (i : ℕ) : List ℕ :=
  (spanOf tree.cycle_indptr tree.cycle_nodes.val i).map (·.val)

/-- Every cycle in `tree` is well laid out, non-empty, and each node reads the next's class. -/
def SearchCyclesOk (p : ChoiceProblem) (tree : SearchTree) : Prop :=
  SpansOk (vdims tree.cycle_indptr) tree.cycle_nodes.length ∧
  (∀ m ∈ tree.cycle_nodes.val, m.val < p.node_owner.length) ∧
  ∀ i, i + 1 < tree.cycle_indptr.length →
    searchCycleOf tree i ≠ [] ∧
    ∀ j < (searchCycleOf tree i).length,
      (p.node_owner.val[(searchCycleOf tree i)[(j + 1) % (searchCycleOf tree i).length]!]!).val ∈
        kidsOf p (searchCycleOf tree i)[j]!

private theorem search_cycles_inner_spec (p : ChoiceProblem) (hl : ProblemLaid p) (tree : SearchTree)
    (start stop : Std.Usize) (hss : start.val ≤ stop.val)
    (hstop : stop.val ≤ tree.cycle_nodes.length)
    (hnodes : ∀ m ∈ tree.cycle_nodes.val, m.val < p.node_owner.length) :
    search_cycles_ok_loop0_loop0 p.num_classes p.node_owner p.child_indptr p.child_classes p.roots
      p.cut_indptr p.cut_nodes p.sum_width p.sums p.max_width p.maxes tree.cycle_nodes true start
      stop start ⦃ ok => ok = true → CycleReads p tree.cycle_nodes.val start.val stop.val ⦄ := by
  have hcnl : tree.cycle_nodes.length = tree.cycle_nodes.val.length := rfl
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  unfold search_cycles_ok_loop0_loop0
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => stop.val - st.2.val + if st.1 then 1 else 0)
    (fun st => start.val ≤ st.2.val ∧ st.2.val ≤ stop.val ∧ (st.1 = true →
      ∀ j, start.val ≤ j → j < st.2.val →
        (p.node_owner.val[(tree.cycle_nodes.val[nextIn start.val stop.val j]!).val]!).val ∈
          kidsOf p (tree.cycle_nodes.val[j]!).val))
  · rintro ⟨okb, j⟩ ⟨hsj, hjs, hall⟩
    dsimp only at hsj hjs hall ⊢
    unfold search_cycles_ok_loop0_loop0.body
    cases okb
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro h; exact h.elim
    simp only [↓reduceIte]
    by_cases hj : j.val < stop.val
    swap
    · rw [if_neg' (fun h => hj ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      intro _ j0 h0 h1
      exact hall rfl j0 h0 (by omega)
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hj)]
    step as ⟨j1, hj1⟩
    apply WP.spec_bind (Pₘ := fun (nx : Std.Usize) => nx.val = nextIn start.val stop.val j.val)
    · unfold nextIn
      by_cases hn : j1.val < stop.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hn), WP.spec_ok, if_pos' (by omega)]; exact hj1
      · rw [if_neg' (fun h => hn ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok, if_neg' (by omega)]
    intro nx hnx
    have hnxl : nx.val < tree.cycle_nodes.length := by
      rw [hnx]; unfold nextIn; split_ifs <;> omega
    step with alloc.vec.Vec.index_usize_spec as ⟨n1, hn1⟩
    have hn1v : tree.cycle_nodes.val[j.val]! = n1 := by rw [getElem!_pos _ _ (by omega), hn1]
    step with alloc.vec.Vec.index_usize_spec as ⟨n2, hn2⟩
    have hn2v : tree.cycle_nodes.val[nx.val]! = n2 := by rw [getElem!_pos _ _ (by omega), hn2]
    have hn1N : n1.val < p.node_owner.length :=
      hnodes n1 (by rw [← hn1v]; exact get_mem _ _ (by omega))
    have hn2N : n2.val < p.node_owner.length :=
      hnodes n2 (by rw [← hn2v]; exact get_mem _ _ (by omega))
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hov : p.node_owner.val[n2.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
    step with reads_spec_prob p hl n1 o hn1N as ⟨rb, hrb⟩
    refine ⟨by omega, by omega, fun h j0 h0 h1 => ?_, by split <;> omega⟩
    rcases Nat.lt_or_ge j0 j.val with h' | h'
    · exact hall rfl j0 h0 h'
    · have hje : j0 = j.val := by omega
      rw [hje, ← hnx, hn2v, hov, hn1v]
      exact hrb.mp h
  · exact ⟨le_refl _, hss, fun _ j0 h0 h1 => absurd h1 (Nat.not_lt.mpr h0)⟩

private theorem searchCycleOf_get (tree : SearchTree) (i j : ℕ)
    (hle : (tree.cycle_indptr.val[i]!).val ≤ (tree.cycle_indptr.val[i + 1]!).val)
    (htop : (tree.cycle_indptr.val[i + 1]!).val ≤ tree.cycle_nodes.length)
    (hj : j < (tree.cycle_indptr.val[i + 1]!).val - (tree.cycle_indptr.val[i]!).val) :
    (searchCycleOf tree i)[j]! = (tree.cycle_nodes.val[(tree.cycle_indptr.val[i]!).val + j]!).val := by
  have hcnl : tree.cycle_nodes.length = tree.cycle_nodes.val.length := rfl
  unfold searchCycleOf spanOf
  rw [getElem!_pos _ _ (by simp only [List.length_map, List.length_take, List.length_drop]; omega),
    getElem!_pos tree.cycle_nodes.val _ (by omega)]
  simp only [List.getElem_map, List.getElem_take, List.getElem_drop]

private theorem searchCycleOf_length (tree : SearchTree) (i : ℕ)
    (htop : (tree.cycle_indptr.val[i + 1]!).val ≤ tree.cycle_nodes.length) :
    (searchCycleOf tree i).length =
      (tree.cycle_indptr.val[i + 1]!).val - (tree.cycle_indptr.val[i]!).val := by
  have hcnl : tree.cycle_nodes.length = tree.cycle_nodes.val.length := rfl
  unfold searchCycleOf spanOf
  simp only [List.length_map, List.length_take, List.length_drop]
  omega

theorem search_cycles_ok_spec (p : ChoiceProblem) (hl : ProblemLaid p) (tree : SearchTree) :
    search_cycles_ok p tree ⦃ b => b = true → SearchCyclesOk p tree ⦄ := by
  have hcil : tree.cycle_indptr.length = tree.cycle_indptr.val.length := rfl
  have hvdl : (vdims tree.cycle_indptr).length = tree.cycle_indptr.length := by simp [vdims]
  unfold search_cycles_ok
  step with spans_ok_spec as ⟨bs, hbs⟩
  by_cases hbst : bs = true
  swap
  · rw [if_neg' hbst, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hbst]
  have hsp : SpansOk (vdims tree.cycle_indptr) tree.cycle_nodes.length := spans_of_ok hbs hbst
  step with all_below_spec as ⟨ba, hba⟩
  by_cases hbat : ba = true
  swap
  · rw [if_neg' hbat, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hbat]
  have hnodes : ∀ m ∈ tree.cycle_nodes.val, m.val < p.node_owner.length := fun m hm => by
    have := hba hbat m (by rw [slice_val_deref]; exact hm)
    rwa [alloc.vec.Vec.len_val] at this
  have hip : ∀ i, i + 1 < tree.cycle_indptr.length →
      (tree.cycle_indptr.val[i]!).val ≤ (tree.cycle_indptr.val[i + 1]!).val ∧
        (tree.cycle_indptr.val[i + 1]!).val ≤ tree.cycle_nodes.length := by
    intro i hi
    rw [vdims_get _ i (by omega), vdims_get _ (i + 1) hi]
    exact ⟨spans_mono hsp i (by omega), spans_le_last hsp (i + 1) (by omega)⟩
  unfold search_cycles_ok_loop0
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => tree.cycle_indptr.length - st.2.val + if st.1 then 1 else 0)
    (fun st => (st.2.val < tree.cycle_indptr.length ∨ st.2.val = 0) ∧ (st.1 = true →
      ∀ i < st.2.val, i + 1 < tree.cycle_indptr.length → searchCycleOf tree i ≠ [] ∧
        ∀ j < (searchCycleOf tree i).length,
          (p.node_owner.val[(searchCycleOf tree i)[(j + 1) % (searchCycleOf tree i).length]!]!).val ∈
            kidsOf p (searchCycleOf tree i)[j]!))
  · rintro ⟨okb, k⟩ ⟨hk, hall⟩
    dsimp only at hk hall ⊢
    unfold search_cycles_ok_loop0.body
    cases okb
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact h.elim
    simp only [↓reduceIte]
    have hkm : k.val + 1 ≤ Usize.max := by rcases hk with h | h <;> scalar_tac
    step as ⟨k1, hk1⟩
    by_cases hkl : k1.val < tree.cycle_indptr.length
    swap
    · rw [if_neg' (fun h => hkl ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro _
      refine ⟨hsp, hnodes, fun i hi => hall rfl i (by omega) hi⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hkl)]
    obtain ⟨hmono, htop⟩ := hip k.val (by omega)
    step with alloc.vec.Vec.index_usize_spec as ⟨st, hst⟩
    have hstv : tree.cycle_indptr.val[k.val]! = st := by rw [getElem!_pos _ _ (by omega), hst]
    step with alloc.vec.Vec.index_usize_spec as ⟨en, hen⟩
    have henv : tree.cycle_indptr.val[k.val + 1]! = en := by
      rw [← hk1, getElem!_pos _ _ (by omega), hen]
    rw [hstv, henv] at hmono
    rw [henv] at htop
    step with search_cycles_inner_spec p hl tree st en hmono htop hnodes as ⟨ok2, hok2⟩
    apply WP.spec_bind (Pₘ := fun (ok3 : Bool) => ok3 = true → ok2 = true ∧ st.val < en.val)
    · by_cases ho2 : ok2 = true
      · rw [if_pos' ho2, WP.spec_ok]
        intro h; exact ⟨ho2, (UScalar.lt_equiv _ _).mp (of_decide_eq_true h)⟩
      · rw [if_neg' ho2, WP.spec_ok]
        intro h; exact absurd h Bool.false_ne_true
    intro ok3 hok3
    step as ⟨k2, hk2⟩
    refine ⟨Or.inl (by omega), fun h i hi hi1 => ?_, by split <;> omega⟩
    rcases Nat.lt_or_ge i k.val with h' | h'
    · exact hall rfl i h' hi1
    have hik : i = k.val := by omega
    obtain ⟨hr, hlt⟩ := hok3 h
    have hreads := hok2 hr
    have hlen : (searchCycleOf tree i).length = en.val - st.val := by
      rw [searchCycleOf_length tree i (by rw [hik, henv]; exact htop), hik, hstv, henv]
    have hget : ∀ j < en.val - st.val,
        (searchCycleOf tree i)[j]! = (tree.cycle_nodes.val[st.val + j]!).val := fun j hj => by
      have := searchCycleOf_get tree i j (by rw [hik, hstv, henv]; exact hmono)
        (by rw [hik, henv]; exact htop) (by rw [hik, hstv, henv]; exact hj)
      have hsti : tree.cycle_indptr.val[i]! = st := by rw [hik, hstv]
      rwa [hsti] at this
    refine ⟨fun he => by rw [he] at hlen; simp at hlen; omega, fun j hj => ?_⟩
    rw [hlen] at hj ⊢
    have hnext : st.val + (j + 1) % (en.val - st.val) = nextIn st.val en.val (st.val + j) := by
      unfold nextIn
      by_cases hj1 : j + 1 < en.val - st.val
      · rw [Nat.mod_eq_of_lt hj1, if_pos' (by omega)]; omega
      · rw [show j + 1 = en.val - st.val by omega, Nat.mod_self, if_neg' (by omega)]; omega
    rw [hget _ (Nat.mod_lt _ (by omega)), hget j hj, hnext]
    exact hreads (st.val + j) (by omega) (by omega)
  · exact ⟨Or.inr rfl, fun _ i hi => absurd hi (Nat.not_lt_zero _)⟩

/-- `breaks_struct`: if accepted, NO feasible rooted acyclic choice `x` agrees with `fix`. -/
theorem breaks_struct_spec (p : ChoiceProblem) (tree : SearchTree) (fix : Slice Std.U8)
    (r : SearchRow) (hl : ProblemLaid p) (hcy : SearchCyclesOk p tree) (hf : FixOk p fix.val) :
    breaks_struct p tree fix r ⦃ b => b = true → ∀ x, Feasible p x → ¬ AgreesFix p fix.val x ⦄ := by
  have hfl : fix.length = p.node_owner.length := hf
  have hfixl : fix.val.length = p.node_owner.length := hf
  unfold breaks_struct
  cases r with
  | AtMostOne k =>
    apply WP.spec_bind (Pₘ := fun (t : Std.Usize) =>
      1 < t.val → ∃ m1 m2, m1 < p.node_owner.length ∧ m2 < p.node_owner.length ∧ m1 ≠ m2 ∧
        (p.node_owner.val[m1]!).val = k.val ∧ fix.val[m1]! = TAKEN ∧
        (p.node_owner.val[m2]!).val = k.val ∧ fix.val[m2]! = TAKEN)
    · unfold breaks_struct_loop
      apply loop.spec_decr_nat (fun (st : Std.Usize × Std.Usize) => p.node_owner.length - st.2.val)
        (fun st => st.2.val ≤ p.node_owner.length ∧ st.1.val ≤ st.2.val ∧
          (0 < st.1.val → ∃ m1 < st.2.val, (p.node_owner.val[m1]!).val = k.val ∧ fix.val[m1]! = TAKEN) ∧
          (1 < st.1.val → ∃ m1 m2, m1 < st.2.val ∧ m2 < st.2.val ∧ m1 ≠ m2 ∧
            (p.node_owner.val[m1]!).val = k.val ∧ fix.val[m1]! = TAKEN ∧
            (p.node_owner.val[m2]!).val = k.val ∧ fix.val[m2]! = TAKEN))
      · rintro ⟨t, n⟩ ⟨hn, htn, h1, h2⟩
        dsimp only at hn htn h1 h2 ⊢
        unfold breaks_struct_loop.body
        by_cases hlt : n.val < p.node_owner.length
        swap
        · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          intro ht
          obtain ⟨m1, m2, hm1, hm2, hne, ho1, hf1, ho2, hf2⟩ := h2 ht
          exact ⟨m1, m2, by omega, by omega, hne, ho1, hf1, ho2, hf2⟩
        rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
        have hov : p.node_owner.val[n.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
        apply WP.spec_bind (Pₘ := fun (t1 : Std.Usize) =>
          t1.val ≤ n.val + 1 ∧
          (0 < t1.val → ∃ m1 < n.val + 1, (p.node_owner.val[m1]!).val = k.val ∧ fix.val[m1]! = TAKEN) ∧
          (1 < t1.val → ∃ m1 m2, m1 < n.val + 1 ∧ m2 < n.val + 1 ∧ m1 ≠ m2 ∧
            (p.node_owner.val[m1]!).val = k.val ∧ fix.val[m1]! = TAKEN ∧
            (p.node_owner.val[m2]!).val = k.val ∧ fix.val[m2]! = TAKEN))
        · by_cases hok : o = k
          · simp only [hok, ite_true]
            step with Slice.index_usize_spec as ⟨v, hv⟩
            have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
            by_cases hvt : v = TAKEN
            · simp only [hvt, ite_true]
              have hroom : t.val + 1 ≤ Usize.max := by scalar_tac
              step as ⟨t1, ht1⟩
              refine ⟨by omega, fun _ => ⟨n.val, by omega, by rw [hov, hok], by rw [hvv, hvt]⟩,
                fun ht1' => ?_⟩
              rcases Nat.eq_zero_or_pos t.val with htz | htpos
              · omega
              · obtain ⟨m1, hm1, ho1, hf1⟩ := h1 htpos
                exact ⟨m1, n.val, by omega, by omega, by omega, ho1, hf1,
                  by rw [hov, hok], by rw [hvv, hvt]⟩
            · simp only [hvt, ite_false, WP.spec_ok]
              refine ⟨by omega, fun ht => ?_, fun ht => ?_⟩
              · obtain ⟨m1, hm1, ho1, hf1⟩ := h1 ht
                exact ⟨m1, by omega, ho1, hf1⟩
              · obtain ⟨m1, m2, hm1, hm2, hne, ho1, hf1, ho2, hf2⟩ := h2 ht
                exact ⟨m1, m2, by omega, by omega, hne, ho1, hf1, ho2, hf2⟩
          · simp only [hok, ite_false, WP.spec_ok]
            refine ⟨by omega, fun ht => ?_, fun ht => ?_⟩
            · obtain ⟨m1, hm1, ho1, hf1⟩ := h1 ht
              exact ⟨m1, by omega, ho1, hf1⟩
            · obtain ⟨m1, m2, hm1, hm2, hne, ho1, hf1, ho2, hf2⟩ := h2 ht
              exact ⟨m1, m2, by omega, by omega, hne, ho1, hf1, ho2, hf2⟩
        · rintro t1 ⟨ht1le, h1', h2'⟩
          step as ⟨n1, hn1⟩
          refine ⟨by omega, by omega, by rw [hn1]; exact h1', by rw [hn1]; exact h2', by omega⟩
      · exact ⟨Nat.zero_le _, le_rfl, fun h => absurd h (Nat.not_lt_zero _),
          fun h => absurd h (by decide)⟩
    · intro t ht
      rw [WP.spec_ok]
      intro hb x hx hag
      have hgt : 1 < t.val := by
        have := of_decide_eq_true hb
        simpa [gt_iff_lt, UScalar.lt_equiv] using this
      obtain ⟨m1, m2, hm1, hm2, hne, ho1, hf1, ho2, hf2⟩ := ht hgt
      exact hne (taken_unique ((hag m1 hm1).1 hf1) ((hag m2 hm2).1 hf2) (by rw [ho1, ho2]))
  | Root r1 =>
    change (if r1 < alloc.vec.Vec.len p.roots then do
      let i1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) p.roots r1
      class_shut p fix i1
    else ok false) ⦃ b => b = true → ∀ x, Feasible p x → ¬ AgreesFix p fix.val x ⦄
    by_cases hr : r1.val < p.roots.length
    swap
    · rw [if_neg' (fun h => hr ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' ((vlt_len_iff _ _).mpr hr)]
    step with alloc.vec.Vec.index_usize_spec as ⟨rc, hrc⟩
    have hrmem : rc ∈ p.roots.val := by
      have : p.roots.val[r1.val]! = rc := by rw [getElem!_pos _ _ (by omega), hrc]
      rw [← this, getElem!_pos _ _ (by omega)]
      exact List.getElem_mem (by omega)
    apply WP.spec_mono (class_shut_spec p fix rc hf)
    intro b hb hbt x hx hag
    obtain ⟨m, hm, ho, htk⟩ := root_taken hx hrmem
    exact (hag m hm).2 (hb hbt m hm ho) htk
  | Closure n d =>
    change (if n < alloc.vec.Vec.len p.node_owner then
      if d < p.num_classes then do
        let i ← Slice.index_usize fix n
        if i = TAKEN then do
          let b ← reads p n d
          if b = true then class_shut p fix d else ok false
        else ok false
      else ok false
    else ok false) ⦃ b => b = true → ∀ x, Feasible p x → ¬ AgreesFix p fix.val x ⦄
    by_cases hn : n.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hn ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' ((vlt_len_iff _ _).mpr hn)]
    by_cases hd : d.val < p.num_classes.val
    swap
    · rw [if_neg' (fun h => hd ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hd)]
    step with Slice.index_usize_spec as ⟨fn, hfn⟩
    have hfnv : fix.val[n.val]! = fn := by rw [getElem!_pos _ _ (by omega), hfn]
    by_cases hnt : fn = TAKEN
    swap
    · rw [if_neg' hnt, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hnt]
    step with reads_spec_prob p hl n d hn as ⟨rb, hrb⟩
    by_cases hrbt : rb = true
    swap
    · rw [if_neg' hrbt, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hrbt]
    apply WP.spec_mono (class_shut_spec p fix d hf)
    intro b hb hbt x hx hag
    have htn : Taken p x n.val := (hag n.val hn).1 (by rw [hfnv, hnt])
    obtain ⟨m, hm, ho, htk⟩ := closure_taken hx htn (hrb.mp hrbt)
    exact (hag m hm).2 (hb hbt m hm ho) htk
  | Cut q =>
    step with has_span_spec (alloc.vec.Vec.deref p.cut_indptr) q as ⟨bs, hbs⟩
    by_cases hbst : bs = true
    swap
    · rw [if_neg' hbst, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hbst]
    have hq : q.val + 1 < p.cut_indptr.length := by
      have := hbs.mp hbst
      change q.val + 1 < (alloc.vec.Vec.deref p.cut_indptr).val.length at this
      rwa [slice_val_deref] at this
    have hci_len : p.cut_indptr.length = p.cut_indptr.val.length := rfl
    have hcvl : (vdims p.cut_indptr).length = p.cut_indptr.length := by simp [vdims]
    obtain ⟨-, -, -, -, -, hsp_cut, hcut_b⟩ := hl
    have hlo : (p.cut_indptr.val[q.val]!).val = (vdims p.cut_indptr)[q.val]! :=
      vdims_get _ _ (by omega)
    have hhi : (p.cut_indptr.val[q.val + 1]!).val = (vdims p.cut_indptr)[q.val + 1]! :=
      vdims_get _ _ (by omega)
    have hmono := spans_mono hsp_cut q.val (by omega)
    have htop := spans_le_last hsp_cut (q.val + 1) (by omega)
    step with alloc.vec.Vec.index_usize_spec as ⟨st, hst⟩
    have hstv : st.val = (vdims p.cut_indptr)[q.val]! := by
      rw [← hlo, getElem!_pos _ _ (by omega), hst]
    step as ⟨q1, hq1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨en, hen⟩
    have henv : en.val = (vdims p.cut_indptr)[q.val + 1]! := by
      rw [← hhi, ← hq1, getElem!_pos _ _ (by omega), hen]
    have hsten : st.val ≤ en.val := by omega
    have henle : en.val ≤ p.cut_nodes.length := by omega
    step with alloc.vec.Vec.index_Range_spec as ⟨sl, hsl, _⟩
    have hsl_eq : sl.val = spanOf p.cut_indptr p.cut_nodes.val q.val := by
      rw [hsl, spanOf_eq _ _ _ (by omega), hstv, henv]
    have hsb : ∀ m ∈ sl.val, m.val < fix.length := fun m hm => by
      rw [hsl_eq] at hm
      obtain ⟨j, _, _, hj, rfl⟩ := (mem_spanOf_iff _ _ _ _).mp hm
      have hmem : p.cut_nodes.val[j]! ∈ p.cut_nodes.val := by
        rw [getElem!_pos p.cut_nodes.val j hj]; exact List.getElem_mem hj
      have := hcut_b _ hmem
      omega
    apply WP.spec_mono (all_taken_spec fix sl hsb)
    intro b hb hbt x hx hag
    obtain ⟨m, hm, hnt⟩ := cut_untaken hx hq
    have hm' : m ∈ sl.val := by rwa [hsl_eq]
    have hmb : m.val < p.node_owner.length := by have := hsb m hm'; omega
    exact hnt ((hag m.val hmb).1 (hb hbt m hm'))
  | Cycle i =>
    step with has_span_spec (alloc.vec.Vec.deref tree.cycle_indptr) i as ⟨bs, hbs⟩
    by_cases hbst : bs = true
    swap
    · rw [if_neg' hbst, WP.spec_ok]; intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hbst]
    have hi : i.val + 1 < tree.cycle_indptr.length := by
      have := hbs.mp hbst
      change i.val + 1 < (alloc.vec.Vec.deref tree.cycle_indptr).val.length at this
      rwa [slice_val_deref] at this
    have hcyi_len : tree.cycle_indptr.length = tree.cycle_indptr.val.length := rfl
    have hcyvl : (vdims tree.cycle_indptr).length = tree.cycle_indptr.length := by simp [vdims]
    obtain ⟨hsp_cy, hcy_b, hcy_r⟩ := hcy
    have hlo : (tree.cycle_indptr.val[i.val]!).val = (vdims tree.cycle_indptr)[i.val]! :=
      vdims_get _ _ (by omega)
    have hhi : (tree.cycle_indptr.val[i.val + 1]!).val = (vdims tree.cycle_indptr)[i.val + 1]! :=
      vdims_get _ _ (by omega)
    have hmono := spans_mono hsp_cy i.val (by omega)
    have htop := spans_le_last hsp_cy (i.val + 1) (by omega)
    step with alloc.vec.Vec.index_usize_spec as ⟨st, hst⟩
    have hstv : st.val = (vdims tree.cycle_indptr)[i.val]! := by
      rw [← hlo, getElem!_pos _ _ (by omega), hst]
    step as ⟨i1, hi1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨en, hen⟩
    have henv : en.val = (vdims tree.cycle_indptr)[i.val + 1]! := by
      rw [← hhi, ← hi1, getElem!_pos _ _ (by omega), hen]
    have hsten : st.val ≤ en.val := by omega
    have henle : en.val ≤ tree.cycle_nodes.length := by omega
    step with alloc.vec.Vec.index_Range_spec as ⟨sl, hsl, _⟩
    have hsl_eq : sl.val = spanOf tree.cycle_indptr tree.cycle_nodes.val i.val := by
      rw [hsl, spanOf_eq _ _ _ (by omega), hstv, henv]
    have hsb : ∀ m ∈ sl.val, m.val < fix.length := fun m hm => by
      rw [hsl_eq] at hm
      obtain ⟨j, _, _, hj, rfl⟩ := (mem_spanOf_iff _ _ _ _).mp hm
      have hmem : tree.cycle_nodes.val[j]! ∈ tree.cycle_nodes.val := by
        rw [getElem!_pos tree.cycle_nodes.val j hj]; exact List.getElem_mem hj
      have := hcy_b _ hmem
      omega
    apply WP.spec_mono (all_taken_spec fix sl hsb)
    intro b hb hbt x hx hag
    obtain ⟨hne, hreads⟩ := hcy_r i.val hi
    obtain ⟨m, hm, hnt⟩ := cycle_untaken hx (searchCycleOf tree i.val) hne hreads
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hm
    have hu' : u ∈ sl.val := by rwa [hsl_eq]
    have hub : u.val < p.node_owner.length := by have := hsb u hu'; omega
    exact hnt ((hag u.val hub).1 (hb hbt u hu'))

/-- `taken_classes`: marks exactly the classes that have a node fixed `TAKEN`. -/
theorem taken_classes_spec (p : ChoiceProblem) (fix : Slice Std.U8) (hl : ProblemLaid p)
    (hf : FixOk p fix.val) :
    taken_classes p fix ⦃ has =>
      has.length = p.num_classes.val ∧
      ∀ k < p.num_classes.val,
        has.val[k]! = true ↔ ∃ n < p.node_owner.length, (p.node_owner.val[n]!).val = k ∧ fix.val[n]! = TAKEN ⦄ := by
  have hfl : fix.length = p.node_owner.length := hf
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hown := hl.1
  unfold taken_classes
  apply WP.spec_bind (Pₘ := fun (pr : alloc.vec.Vec Std.Usize × alloc.vec.Vec Bool) =>
    pr.1 = p.node_owner ∧ pr.2.val = List.replicate p.num_classes.val false)
  · unfold taken_classes_loop0
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec Bool × Std.Usize) => p.num_classes.val - st.2.val)
      (fun st => st.2.val ≤ p.num_classes.val ∧ st.1.val = List.replicate st.2.val false)
    · rintro ⟨has, k⟩ ⟨hk, hhas⟩
      dsimp only at hk hhas ⊢
      unfold taken_classes_loop0.body
      by_cases hlt : k.val < p.num_classes.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
        have hpush : has.val.length < Usize.max := by rw [hhas, List.length_replicate]; scalar_tac
        step with alloc.vec.Vec.push_spec as ⟨has1, hhas1⟩
        step as ⟨k1, hk1⟩
        refine ⟨by omega, ?_, by omega⟩
        rw [hhas1, hhas, hk1, List.replicate_succ']
      · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, by rw [hhas, show k.val = p.num_classes.val by omega]⟩
    · exact ⟨Nat.zero_le _, by simp⟩
  · rintro ⟨v, has0⟩ ⟨hv, hhas0⟩
    dsimp only at hv hhas0
    subst hv
    unfold taken_classes_loop1
    apply loop.spec_decr_nat (fun (st : alloc.vec.Vec Bool × Std.Usize) => fix.length - st.2.val)
      (fun st => st.1.length = p.num_classes.val ∧ st.2.val ≤ fix.length ∧
        ∀ k < p.num_classes.val,
          st.1.val[k]! = true ↔
            ∃ n < st.2.val, (p.node_owner.val[n]!).val = k ∧ fix.val[n]! = TAKEN)
    · rintro ⟨has, n⟩ ⟨hhl, hn, hall⟩
      dsimp only at hhl hn hall ⊢
      unfold taken_classes_loop1.body
      by_cases hlt : n.val < fix.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨hhl, fun k hk => by rw [hall k hk, show n.val = p.node_owner.length by omega]⟩
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨v, hv⟩
      have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
      apply WP.spec_bind (Pₘ := fun (has1 : alloc.vec.Vec Bool) =>
        has1.length = p.num_classes.val ∧
        ∀ k < p.num_classes.val,
          has1.val[k]! = true ↔
            ∃ m < n.val + 1, (p.node_owner.val[m]!).val = k ∧ fix.val[m]! = TAKEN)
      · by_cases hvt : v = TAKEN
        · simp only [hvt, ite_true]
          step with alloc.vec.Vec.index_usize_spec as ⟨own, hown_n⟩
          have hownv : p.node_owner.val[n.val]! = own := by rw [getElem!_pos _ _ (by omega), hown_n]
          have hown_lt : own.val < p.num_classes.val :=
            hown own (by rw [← hownv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega))
          step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
          have hhasl : has.length = has.val.length := rfl
          have hlen1 : (back true).length = p.num_classes.val := by rw [hback]; simp [hhl]
          refine ⟨hlen1, fun k hk => ?_⟩
          rw [hback, alloc.vec.Vec.set_val_eq]
          rw [list_get!_set _ _ _ _ (by omega)]
          by_cases hkeq : k = own.val
          · rw [if_pos' hkeq]
            simp only [true_iff]
            exact ⟨n.val, by omega, by rw [hownv, hkeq], by rw [hvv, hvt]⟩
          · rw [if_neg' hkeq, hall k hk]
            constructor
            · rintro ⟨m, hm, ho, hfm⟩; exact ⟨m, by omega, ho, hfm⟩
            · rintro ⟨m, hm, ho, hfm⟩
              rcases Nat.lt_or_ge m n.val with h | h
              · exact ⟨m, h, ho, hfm⟩
              · have hmn : m = n.val := by omega
                rw [hmn, hownv] at ho
                exact absurd ho.symm hkeq
        · simp only [hvt, ite_false, WP.spec_ok]
          refine ⟨hhl, fun k hk => ?_⟩
          rw [hall k hk]
          constructor
          · rintro ⟨m, hm, ho, hfm⟩; exact ⟨m, by omega, ho, hfm⟩
          · rintro ⟨m, hm, ho, hfm⟩
            rcases Nat.lt_or_ge m n.val with h | h
            · exact ⟨m, h, ho, hfm⟩
            · have hmn : m = n.val := by omega
              rw [hmn, hvv] at hfm
              exact absurd hfm hvt
      · rintro has1 ⟨hhl1, hall1⟩
        step as ⟨n1, hn1⟩
        refine ⟨hhl1, by omega, fun k hk => by rw [hn1]; exact hall1 k hk, by omega⟩
    · refine ⟨by change has0.val.length = _; rw [hhas0, List.length_replicate], Nat.zero_le _, fun k hk => ?_⟩
      rw [hhas0, getElem!_pos _ _ (by rw [List.length_replicate]; exact hk), List.getElem_replicate]
      constructor
      · intro h; exact absurd h Bool.false_ne_true
      · rintro ⟨n, hn, -⟩; exact absurd hn (Nat.not_lt_zero _)

/-- `complete_fix_ok`: every root has a `TAKEN` node, and every child class of every `TAKEN` node
has a `TAKEN` node — so any rooted feasible choice `x` agreeing with `fix` takes *exactly* the
nodes fixed `TAKEN`. -/
theorem complete_fix_ok_spec (p : ChoiceProblem) (fix : Slice Std.U8) (hl : ProblemLaid p)
    (hf : FixOk p fix.val) :
    complete_fix_ok p fix ⦃ b => b = true →
      ∀ x, Feasible p x → AgreesFix p fix.val x →
        ∀ m < p.node_owner.length, Taken p x m ↔ fix.val[m]! = TAKEN ⦄ := by
  have hfl : fix.length = p.node_owner.length := hf
  have hl0 := hl
  obtain ⟨hown_b, hsp_ch, hch_len, hch_b, hroots_b, -⟩ := hl0
  unfold complete_fix_ok
  step with taken_classes_spec p fix hl hf as ⟨has, hhas_len, hhas⟩
  have hrl : p.roots.length = p.roots.val.length := rfl
  have hhasl : has.length = has.val.length := rfl
  have hccl : p.child_classes.length = p.child_classes.val.length := rfl
  have hcil : p.child_indptr.length = p.child_indptr.val.length := rfl
  have hvl : (vdims p.child_indptr).length = p.child_indptr.length := by simp [vdims]
  have hfixl : fix.length = fix.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (pr : ChoiceProblem × Bool) =>
    pr.1 = p ∧ (pr.2 = true → ∀ r ∈ p.roots.val, has.val[r.val]! = true))
  · unfold complete_fix_ok_loop0
    apply loop.spec_decr_nat
      (fun (st : Bool × Std.Usize) => p.roots.length - st.2.val + if st.1 then 1 else 0)
      (fun st => st.2.val ≤ p.roots.length ∧
        (st.1 = true → ∀ j < st.2.val, has.val[(p.roots.val[j]!).val]! = true))
    · rintro ⟨okb, r⟩ ⟨hr, hall⟩
      dsimp only at hr hall ⊢
      unfold complete_fix_ok_loop0.body
      cases okb
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [WP.spec_ok]
        exact ⟨rfl, fun h => nomatch h⟩
      simp only [↓reduceIte]
      by_cases hlt : r.val < p.roots.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        refine ⟨rfl, fun _ u hu => ?_⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hu
        have := hall rfl j (by omega)
        rwa [getElem!_pos p.roots.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨rc, hrc⟩
      have hrcv : p.roots.val[r.val]! = rc := by rw [getElem!_pos _ _ (by omega), hrc]
      have hrc_lt : rc.val < p.num_classes.val :=
        hroots_b rc (by rw [← hrcv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega))
      step with alloc.vec.Vec.index_usize_spec as ⟨ok2, hok2⟩
      have hok2v : has.val[rc.val]! = ok2 := by rw [getElem!_pos _ _ (by omega), hok2]
      step as ⟨r1, hr1⟩
      refine ⟨by omega, fun h j hj => ?_, by split <;> omega⟩
      rcases Nat.lt_or_ge j r.val with h' | h'
      · exact hall rfl j h'
      · rw [show j = r.val by omega, hrcv, hok2v, h]
    · exact ⟨Nat.zero_le _, fun _ j hj => absurd hj (Nat.not_lt_zero _)⟩
  · rintro ⟨p1, ok1⟩ ⟨hp1, hroots_has⟩
    dsimp only at hp1 hroots_has
    rcases hp1.symm with rfl
    apply WP.spec_mono (P₀ := fun (b : Bool) => b = true →
      (∀ r ∈ p.roots.val, has.val[r.val]! = true) ∧
      ∀ n < p.node_owner.length, fix.val[n]! = TAKEN → ∀ d ∈ kidsOf p n, has.val[d]! = true)
    · unfold complete_fix_ok_loop1
      apply loop.spec_decr_nat
        (fun (st : Bool × Std.Usize) => fix.length - st.2.val + if st.1 then 1 else 0)
        (fun st => st.2.val ≤ fix.length ∧ (st.1 = true →
          (∀ r ∈ p.roots.val, has.val[r.val]! = true) ∧
          ∀ n < st.2.val, fix.val[n]! = TAKEN → ∀ d ∈ kidsOf p n, has.val[d]! = true))
      · rintro ⟨okb, n⟩ ⟨hn, hall⟩
        dsimp only at hn hall ⊢
        unfold complete_fix_ok_loop1.body
        cases okb
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact nomatch h
        simp only [↓reduceIte]
        by_cases hlt : n.val < fix.length
        swap
        · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
          intro _
          obtain ⟨hrr, hkk⟩ := hall rfl
          exact ⟨hrr, fun m hm => hkk m (by omega)⟩
        rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
        by_cases hvt : v = TAKEN
        swap
        · simp only [hvt, ite_false]
          step as ⟨n1, hn1⟩
          obtain ⟨hrr, hkk⟩ := hall rfl
          refine ⟨by omega, fun _ => ⟨hrr, fun m hm hfm => ?_⟩, by simp; omega⟩
          rcases Nat.lt_or_ge m n.val with h | h
          · exact hkk m h hfm
          · rw [show m = n.val by omega, hvv] at hfm
            exact absurd hfm hvt
        simp only [hvt, ite_true]
        have hlo : (p.child_indptr.val[n.val]!).val = (vdims p.child_indptr)[n.val]! :=
          vdims_get _ _ (by omega)
        have hhi : (p.child_indptr.val[n.val + 1]!).val = (vdims p.child_indptr)[n.val + 1]! :=
          vdims_get _ _ (by omega)
        have hmono := spans_mono hsp_ch n.val (by omega)
        have htop := spans_le_last hsp_ch (n.val + 1) (by omega)
        step with alloc.vec.Vec.index_usize_spec as ⟨j0, hj0⟩
        have hj0v : j0.val = (vdims p.child_indptr)[n.val]! := by
          rw [← hlo, getElem!_pos _ _ (by omega), hj0]
        apply WP.spec_bind (Pₘ := fun (ok2 : Bool) =>
          ok2 = true → ∀ d ∈ kidsOf p n.val, has.val[d]! = true)
        · unfold complete_fix_ok_loop1_loop0
          apply loop.spec_decr_nat
            (fun (st : Bool × Std.Usize) =>
              (vdims p.child_indptr)[n.val + 1]! - st.2.val + if st.1 then 1 else 0)
            (fun st => (vdims p.child_indptr)[n.val]! ≤ st.2.val ∧
              st.2.val ≤ (vdims p.child_indptr)[n.val + 1]! ∧
              (st.1 = true → ∀ j, (vdims p.child_indptr)[n.val]! ≤ j → j < st.2.val →
                has.val[(p.child_classes.val[j]!).val]! = true))
          · rintro ⟨okc, j⟩ ⟨hjlo, hjhi, hjall⟩
            dsimp only at hjlo hjhi hjall ⊢
            unfold complete_fix_ok_loop1_loop0.body
            cases okc
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; exact nomatch h
            simp only [↓reduceIte]
            step as ⟨n1, hn1⟩
            step with alloc.vec.Vec.index_usize_spec as ⟨en, hen⟩
            have henv : en.val = (vdims p.child_indptr)[n.val + 1]! := by
              have : p.child_indptr.val[n1.val]! = en := by rw [getElem!_pos _ _ (by omega), hen]
              rw [← this, hn1, hhi]
            by_cases hjlt : j.val < (vdims p.child_indptr)[n.val + 1]!
            swap
            · rw [if_neg' (fun h => hjlt (by have := (UScalar.lt_equiv _ _).mp h; omega)), WP.spec_ok]
              intro _ d hd
              obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hd
              obtain ⟨k, hklo, hkhi, _, hky⟩ := (mem_spanOf_iff _ _ _ _).mp hy
              rw [hlo] at hklo
              rw [hhi] at hkhi
              have := hjall rfl k hklo (by omega)
              rwa [hky] at this
            rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by omega))]
            step with alloc.vec.Vec.index_usize_spec as ⟨dc, hdc⟩
            have hdcv : p.child_classes.val[j.val]! = dc := by rw [getElem!_pos _ _ (by omega), hdc]
            have hdc_lt : dc.val < p.num_classes.val :=
              hch_b dc (by rw [← hdcv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega))
            step with alloc.vec.Vec.index_usize_spec as ⟨ok3, hok3⟩
            have hok3v : has.val[dc.val]! = ok3 := by rw [getElem!_pos _ _ (by omega), hok3]
            step as ⟨j1, hj1⟩
            refine ⟨by omega, by omega, fun h k hklo hkhi => ?_, by split <;> omega⟩
            rcases Nat.lt_or_ge k j.val with h' | h'
            · exact hjall rfl k hklo h'
            · rw [show k = j.val by omega, hdcv, hok3v, h]
          · exact ⟨by dsimp; omega, by dsimp; omega, fun _ j hj1 hj2 => by dsimp at hj2; omega⟩
        · intro ok2 hok2
          step as ⟨n1, hn1⟩
          obtain ⟨hrr, hkk⟩ := hall rfl
          refine ⟨by omega, fun h => ⟨hrr, fun m hm hfm => ?_⟩, by split <;> omega⟩
          rcases Nat.lt_or_ge m n.val with h' | h'
          · exact hkk m h' hfm
          · rw [show m = n.val by omega]; exact hok2 h
      · exact ⟨Nat.zero_le _, fun h => ⟨hroots_has h, fun n hn => absurd hn (Nat.not_lt_zero _)⟩⟩
    · intro b hb hbt x hx hag m hm
      obtain ⟨hrr, hkk⟩ := hb hbt
      constructor
      · intro htk
        -- Every class chosen by `x` is reached from a root (`feasible_rooted`); induction along the
        -- reachability path proves `has[k] = true`, hence `x` takes the unique `TAKEN` node of `k`.
        have hstep : ∀ a b, Relation.ReflTransGen (Reads p x) a b →
            a < p.num_classes.val → has.val[a]! = true →
            b < p.num_classes.val ∧ has.val[b]! = true := by
          intro a b hab
          induction hab with
          | refl => intro ha hha; exact ⟨ha, hha⟩
          | @tail q d _ hread ih =>
            intro ha hha
            obtain ⟨_, hhq⟩ := ih ha hha
            obtain ⟨mq, hmq, hd⟩ := hread
            have hmq_tk : Taken p x mq := (taken_of_chosen hx hmq).2.2
            have hmq_own : (p.node_owner.val[mq]!).val = q := (taken_of_chosen hx hmq).2.1
            have hq_lt : q < p.num_classes.val := by
              have hmq_lt := (taken_of_chosen hx hmq).1
              rw [← hmq_own]
              exact hown_b (p.node_owner.val[mq]!)
                (by rw [getElem!_pos p.node_owner.val mq hmq_lt]; exact List.getElem_mem hmq_lt)
            obtain ⟨n', hn', hown', hfn'⟩ := (hhas q hq_lt).mp hhq
            have hmq_eq : mq = n' := taken_unique hmq_tk ((hag n' hn').1 hfn') (by rw [hmq_own, hown'])
            have hd_lt : d < p.num_classes.val := by
              obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hd
              obtain ⟨j, _, _, hj, hky⟩ := (mem_spanOf_iff _ _ _ _).mp hy
              rw [← hky]
              exact hch_b (p.child_classes.val[j]!)
                (by rw [getElem!_pos p.child_classes.val j hj]; exact List.getElem_mem hj)
            exact ⟨hd_lt, hkk n' hn' hfn' d (hmq_eq ▸ hd)⟩
        have hsome : (chosenAt x (p.node_owner.val[m]!).val).isSome := by
          unfold Taken at htk; rw [htk]; rfl
        obtain ⟨r, hr, hpath⟩ := (feasible_rooted hx _).mp hsome
        have hr_lt : r.val < p.num_classes.val := hroots_b r hr
        obtain ⟨hk_lt, hhk⟩ := hstep r.val _ hpath hr_lt (hrr r hr)
        obtain ⟨n', hn', hown', hfn'⟩ := (hhas _ hk_lt).mp hhk
        have hmeq : m = n' := taken_unique htk ((hag n' hn').1 hfn') hown'.symm
        rwa [hmeq]
      · exact (hag m hm).1

/-- `collect_taken(fix)`: collects exactly the indices `n < fix.length` with `fix[n] = TAKEN`. -/
theorem collect_taken_spec (fix : Slice Std.U8) :
    collect_taken fix ⦃ out =>
      ∀ m, (∃ u ∈ out.val, u.val = m) ↔ m < fix.length ∧ fix.val[m]! = TAKEN ⦄ := by
  unfold collect_taken collect_taken_loop
  apply loop.spec_decr_nat (fun (st : alloc.vec.Vec Std.Usize × Std.Usize) => fix.length - st.2.val)
    (fun st => st.2.val ≤ fix.length ∧ st.1.val.length ≤ st.2.val ∧
      ∀ m, (∃ u ∈ st.1.val, u.val = m) ↔ m < st.2.val ∧ fix.val[m]! = TAKEN)
  · rintro ⟨out, n⟩ ⟨hn, hout_len, hall⟩
    dsimp only at hn hout_len hall ⊢
    unfold collect_taken_loop.body
    by_cases hlt : n.val < fix.length
    swap
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
      intro m
      rw [hall m, show n.val = fix.length by omega]
    rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
    step with Slice.index_usize_spec as ⟨v, hv⟩
    have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
    apply WP.spec_bind (Pₘ := fun (out1 : alloc.vec.Vec Std.Usize) =>
      out1.val.length ≤ n.val + 1 ∧
      ∀ m, (∃ u ∈ out1.val, u.val = m) ↔ m < n.val + 1 ∧ fix.val[m]! = TAKEN)
    · by_cases hvt : v = TAKEN
      · simp only [hvt, ite_true]
        have hroom : out.val.length < Usize.max := by scalar_tac
        step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
        refine ⟨by rw [hout1, List.length_append]; simp; omega, fun m => ?_⟩
        rw [hout1]
        constructor
        · rintro ⟨u, hu, rfl⟩
          rcases List.mem_append.mp hu with h1 | h2
          · obtain ⟨hm, hf⟩ := (hall u.val).mp ⟨u, h1, rfl⟩
            exact ⟨by omega, hf⟩
          · rw [List.mem_singleton] at h2
            subst h2
            exact ⟨by omega, by rw [hvv, hvt]⟩
        · rintro ⟨hm, hf⟩
          rcases Nat.lt_or_ge m n.val with h | h
          · obtain ⟨u, hu, rfl⟩ := (hall m).mpr ⟨h, hf⟩
            exact ⟨u, List.mem_append_left _ hu, rfl⟩
          · have hmn : m = n.val := by omega
            exact ⟨n, List.mem_append_right _ (List.mem_singleton.mpr rfl), hmn.symm⟩
      · simp only [hvt, ite_false, WP.spec_ok]
        refine ⟨by omega, fun m => ?_⟩
        rw [hall m]
        constructor
        · rintro ⟨hm, hf⟩; exact ⟨by omega, hf⟩
        · rintro ⟨hm, hf⟩
          rcases Nat.lt_or_ge m n.val with h | h
          · exact ⟨h, hf⟩
          · rw [show m = n.val by omega, hvv] at hf
            exact absurd hf hvt
    · rintro out1 ⟨hlen1, hall1⟩
      step as ⟨n1, hn1⟩
      refine ⟨by omega, by omega, fun m => by rw [hn1]; exact hall1 m, by omega⟩
  · refine ⟨Nat.zero_le _, le_rfl, fun m => ?_⟩
    constructor
    · rintro ⟨u, hu, _⟩; exact nomatch hu
    · rintro ⟨hm, _⟩; exact absurd hm (Nat.not_lt_zero _)

/-- A returned leaf covers choice `x` (subset always; exact equality when `leaf.complete`). -/
def LeafCovers (p : ChoiceProblem) (leaf : SearchLeaf) (x : Choice) : Prop :=
  (∀ u ∈ leaf.chosen_nodes.val, Taken p x u.val) ∧
    (leaf.complete = true →
      ∀ m < p.node_owner.length, Taken p x m ↔ ∃ u ∈ leaf.chosen_nodes.val, u.val = m)

private theorem search_fix_spec (nodes : Std.Usize) :
    check_search_cover_loop0 nodes (alloc.vec.Vec.new Std.U8) 0#usize ⦃ fix =>
      fix.val = List.replicate nodes.val FREE ⦄ := by
  unfold check_search_cover_loop0
  apply loop.spec_decr_nat (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => nodes.val - st.2.val)
    (fun st => st.2.val ≤ nodes.val ∧ st.1.val = List.replicate st.2.val FREE)
  · rintro ⟨f, m⟩ ⟨hm, hf⟩
    dsimp only at hm hf ⊢
    unfold check_search_cover_loop0.body
    by_cases hmn : m.val < nodes.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hmn)]
      have hpush : f.val.length < Usize.max := by rw [hf, List.length_replicate]; scalar_tac
      step with alloc.vec.Vec.push_spec as ⟨f1, hf1⟩
      step as ⟨m1, hm1⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hf1, hf, hm1, List.replicate_succ']
    · rw [if_neg' (fun h => hmn ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      show f.val = List.replicate nodes.val FREE
      rw [hf, show m.val = nodes.val by omega]
  · exact ⟨Nat.zero_le _, by simp⟩

private def searchWalkLeft (fault : Option (Std.Usize × SearchFault)) (done : Bool) : ℕ :=
  if fault.isNone && !done then 1 else 0

private theorem searchWalkLeft_le (fault : Option (Std.Usize × SearchFault)) (done : Bool) :
    searchWalkLeft fault done ≤ 1 := by
  unfold searchWalkLeft; split <;> omega

/-- `check_search_cover(p, tree, allow_pruned)`: where it accepts a search tree and returns
`Ok leaves`, every rooted feasible acyclic choice `x` of `p` matches some leaf in `leaves`
(taking every node in `leaf.chosen_nodes`, and taking *exact* equality whenever `leaf.complete`);
when `allow_pruned = false`, every returned leaf is complete. -/
theorem check_search_cover_sound (p : ChoiceProblem) (tree : SearchTree) (allow_pruned : Bool) :
    check_search_cover p tree allow_pruned ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok leaves =>
          (allow_pruned = false → ∀ leaf ∈ leaves.val, leaf.complete = true) ∧
          ∀ x, Feasible p x → ∃ leaf ∈ leaves.val, LeafCovers p leaf x ⦄ := by
  unfold check_search_cover
  step with problem_laid_spec p as ⟨bl, hbl⟩
  by_cases hblt : bl = true
  swap
  · rw [if_neg' hblt, WP.spec_ok]; trivial
  rw [if_pos' hblt]
  have hl := hbl hblt
  step with search_cycles_ok_spec p hl tree as ⟨bc, hbc⟩
  by_cases hbct : bc = true
  swap
  · rw [if_neg' hbct, WP.spec_ok]; trivial
  rw [if_pos' hbct]
  have hcy := hbc hbct
  apply WP.spec_bind (search_fix_spec _)
  intro fix hfix
  rw [alloc.vec.Vec.len_val] at hfix
  apply WP.spec_bind (Pₘ := fun (res : SearchTree × alloc.vec.Vec SearchLeaf ×
      Option (Std.Usize × SearchFault) × Bool × Std.Usize) =>
    res.2.2.1 = none → res.2.2.2.1 = true →
      (allow_pruned = false → ∀ leaf ∈ res.2.1.val, leaf.complete = true) ∧
      ∀ x, Feasible p x → ∃ leaf ∈ res.2.1.val, LeafCovers p leaf x)
  · unfold check_search_cover_loop1
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec Std.U8 × alloc.vec.Vec Std.Usize × alloc.vec.Vec Bool × Std.Usize ×
          alloc.vec.Vec SearchLeaf × Option (Std.Usize × SearchFault) × Bool × Std.Usize) =>
        2 * (tree.nodes.length - st.2.2.2.2.2.2.2.val) +
          searchWalkLeft st.2.2.2.2.2.1 st.2.2.2.2.2.2.1)
      (fun st => Stacked p st.1.val st.2.1.val st.2.2.1.val st.2.2.2.1.val ∧
        st.2.2.2.2.2.2.2.val ≤ tree.nodes.length ∧
        st.2.2.2.2.1.val.length ≤ st.2.2.2.2.2.2.2.val ∧
        (allow_pruned = false → ∀ lf ∈ st.2.2.2.2.1.val, lf.complete = true) ∧
        (st.2.2.2.2.2.1 = none →
          (st.2.2.2.2.2.2.1 = true → ∀ x, Feasible p x → ∃ lf ∈ st.2.2.2.2.1.val, LeafCovers p lf x) ∧
          (st.2.2.2.2.2.2.1 = false → ∀ x, Feasible p x →
            (∃ lf ∈ st.2.2.2.2.1.val, LeafCovers p lf x) ∨
              AgreesFix p st.1.val x ∨ Pending p st.2.1.val st.2.2.1.val st.2.2.2.1.val x)))
    · rintro ⟨fx, sk, sc, d, lvs, flt, dn, k⟩ ⟨hS, hk, hlvs, hallp, hcov⟩
      dsimp only at hS hk hlvs hallp hcov ⊢
      unfold check_search_cover_loop1.body
      rcases flt with _ | f
      swap
      · simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        intro h; exact nomatch h
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      rcases dn with _ | _
      swap
      · simp only [↓reduceIte, WP.spec_ok]
        intro _ _; exact ⟨hallp, (hcov rfl).1 rfl⟩
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hcov0 := (hcov rfl).2 rfl
      by_cases hkt : k.val < tree.nodes.length
      swap
      · rw [if_neg' (fun h => hkt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro _ h; exact nomatch h
      rw [if_pos' ((vlt_len_iff _ _).mpr hkt)]
      have hS0 := hS
      obtain ⟨hfl, hdl, hssl, -, -, -, -⟩ := hS0
      have hskl : sk.length = sk.val.length := rfl
      have hscl : sc.length = sc.val.length := rfl
      have hfxl : fx.length = fx.val.length := rfl
      step with alloc.vec.Vec.index_usize_spec as ⟨sn, _⟩
      have hfault : ∀ f : Std.Usize × SearchFault,
          2 * (tree.nodes.length - k.val) + searchWalkLeft (some f) false <
            2 * (tree.nodes.length - k.val) + searchWalkLeft none false := fun f => by
        simp [searchWalkLeft]
      have hnext : ∀ (k1 : Std.Usize) (dn1 : Bool), k1.val = k.val + 1 →
          2 * (tree.nodes.length - k1.val) + searchWalkLeft none dn1 <
            2 * (tree.nodes.length - k.val) + searchWalkLeft none false := fun k1 dn1 hk1 => by
        have := searchWalkLeft_le none dn1
        have hopen : searchWalkLeft none false = 1 := rfl
        omega
      split
      next m _ =>
        by_cases hmN : m.val < p.node_owner.length
        swap
        · rw [if_pos' (by rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val]; omega),
            WP.spec_ok]
          exact ⟨hS, hk, hlvs, hallp, fun h => (nomatch h), hfault _⟩
        rw [if_neg' (fun h => by
          rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at h; omega)]
        step with alloc.vec.Vec.index_usize_spec as ⟨fm, hfm⟩
        have hfmv : fx.val[m.val]! = fm := by rw [getElem!_pos _ _ (by omega), hfm]
        by_cases hfree : fm = FREE
        swap
        · rw [if_pos' (by simpa using hfree), WP.spec_ok]
          exact ⟨hS, hk, hlvs, hallp, fun h => (nomatch h), hfault _⟩
        rw [if_neg' (by simp [hfree])]
        rw [← hfmv] at hfree
        have hroom := stacked_room hS hmN hfree
        step with alloc.vec.Vec.index_mut_usize_spec as ⟨_y, back, _hy, hback⟩
        apply WP.spec_bind (Pₘ := fun (t : alloc.vec.Vec Std.U8 × alloc.vec.Vec Std.Usize ×
            alloc.vec.Vec Bool) =>
          t.1.val = fx.val.set m.val UNTAKEN ∧
            (∀ e < d.val, t.2.1.val[e]! = sk.val[e]! ∧ t.2.2.val[e]! = sc.val[e]!) ∧
            t.2.1.val[d.val]! = m ∧ t.2.2.val[d.val]! = false ∧ d.val < t.2.1.val.length ∧
            t.2.1.val.length = t.2.2.val.length)
        · by_cases hdl' : d.val < sk.length
          · rw [if_pos' ((vlt_len_iff _ _).mpr hdl')]
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨_z, back1, _hz, hback1⟩
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨_w, back2, _hw, hback2⟩
            rw [hback, hback1, hback2]
            simp only [alloc.vec.Vec.set_val_eq]
            refine ⟨trivial, fun e he => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_⟩
            · rw [list_get!_set _ _ _ _ hdl', if_neg' (by omega)]
            · rw [list_get!_set _ _ _ _ (by omega), if_neg' (by omega)]
            · rw [list_get!_set _ _ _ _ hdl', if_pos' rfl]
            · rw [list_get!_set _ _ _ _ (by omega), if_pos' rfl]
            · rw [List.length_set]; exact hdl'
            · rw [List.length_set, List.length_set]; exact hssl
          · rw [if_neg' (fun h => hdl' ((vlt_len_iff _ _).mp h))]
            have hdeq : d.val = sk.val.length := by omega
            have hpush : sk.val.length < Usize.max := by scalar_tac
            step with alloc.vec.Vec.push_spec as ⟨stk1, hstk1⟩
            have hpush2 : sc.val.length < Usize.max := by rw [← hssl]; exact hpush
            step with alloc.vec.Vec.push_spec as ⟨sec1, hsec1⟩
            rw [hback, hstk1, hsec1, alloc.vec.Vec.set_val_eq]
            refine ⟨rfl, fun e he => ⟨get!_append_left _ _ _ (by omega),
              get!_append_left _ _ _ (by omega)⟩, by rw [hdeq, get!_append_last],
              by rw [hdeq, hssl, get!_append_last], by simp; omega, by simp [hssl]⟩
        · rintro ⟨fix1, stack1, second1⟩ ⟨hf1, hkeep, htop, hsec, hlen, hlen2⟩
          step as ⟨d1, hd1⟩
          step as ⟨k1, hk1⟩
          obtain ⟨hS1, hcov1⟩ := stacked_split hS hmN hfree hkeep htop hsec hlen hlen2
          refine ⟨by rw [hf1, hd1]; exact hS1, by omega, by omega, hallp,
            fun _ => ⟨fun h => (nomatch h), fun _ x hx => ?_⟩, hnext k1 false hk1⟩
          rcases hcov0 x hx with hlf | hx'
          · exact Or.inl hlf
          · rw [hf1, hd1]; exact Or.inr (hcov1 x hx')
      next r _ =>
        step with breaks_struct_spec p tree (alloc.vec.Vec.deref fx) r hl hcy
          (by unfold FixOk; rw [slice_val_deref]; exact hfl) as ⟨b1, hb1⟩
        by_cases hb1t : b1 = true
        swap
        · rw [if_neg' hb1t, WP.spec_ok]
          exact ⟨hS, hk, hlvs, hallp, fun h => (nomatch h), hfault _⟩
        rw [if_pos' hb1t]
        have hleaf : ∀ x, Feasible p x →
            (∃ lf ∈ lvs.val, LeafCovers p lf x) ∨ Pending p sk.val sc.val d.val x := fun x hx => by
          rcases hcov0 x hx with hlf | ha | hp
          · exact Or.inl hlf
          · exact (hb1 hb1t x hx (by rw [slice_val_deref]; exact ha)).elim
          · exact Or.inr hp
        simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
        apply WP.spec_bind (backup_spec p fx.slice (alloc.vec.Vec.deref sk) sc.slice d
          (by rw [slice_val_deref]; exact hS))
        rintro ⟨b2, s4, s5, d1⟩ ⟨hS2, -, hpend⟩
        dsimp only at hS2 hpend ⊢
        rw [slice_val_deref] at hS2 hpend
        step as ⟨k1, hk1⟩
        cases b2
        · refine ⟨hS2, by omega, by omega, hallp,
            fun _ => ⟨fun _ x hx => ?_, fun h => absurd h (by decide)⟩, hnext k1 _ hk1⟩
          rcases hleaf x hx with hlf | hp
          · exact hlf
          · exact absurd (hpend x hp).1 (by decide)
        · refine ⟨hS2, by omega, by omega, hallp,
            fun _ => ⟨fun h => absurd h (by decide), fun _ x hx => ?_⟩, hnext k1 _ hk1⟩
          rcases hleaf x hx with hlf | hp
          · exact Or.inl hlf
          · exact Or.inr (hpend x hp).2
      next _ =>
        step with complete_fix_ok_spec p (alloc.vec.Vec.deref fx) hl
          (by unfold FixOk; rw [slice_val_deref]; exact hfl) as ⟨b1, hb1⟩
        by_cases hb1t : b1 = true
        swap
        · rw [if_neg' hb1t, WP.spec_ok]
          exact ⟨hS, hk, hlvs, hallp, fun h => (nomatch h), hfault _⟩
        rw [if_pos' hb1t]
        step with collect_taken_spec (alloc.vec.Vec.deref fx) as ⟨v8, hv8⟩
        have hpush : lvs.val.length < Usize.max := by scalar_tac
        step with alloc.vec.Vec.push_spec as ⟨lvs1, hlvs1⟩
        have hnew_cov : ∀ x, Feasible p x → AgreesFix p fx.val x →
            LeafCovers p ⟨v8, true⟩ x := fun x hx hag => by
          refine ⟨fun u hu => ?_, fun _ m hm => ?_⟩
          · obtain ⟨hm, hfm⟩ := (hv8 u.val).mp ⟨u, hu, rfl⟩
            change u.val < (alloc.vec.Vec.deref fx).val.length at hm
            rw [slice_val_deref] at hm hfm
            exact (hag u.val (by omega)).1 hfm
          · have heq := hb1 hb1t x hx (by rw [slice_val_deref]; exact hag) m hm
            rw [heq, hv8 m]
            change (alloc.vec.Vec.deref fx).val[m]! = TAKEN ↔
              m < (alloc.vec.Vec.deref fx).val.length ∧ (alloc.vec.Vec.deref fx).val[m]! = TAKEN
            rw [slice_val_deref]
            exact ⟨fun hf => ⟨by omega, hf⟩, fun h => h.2⟩
        have hallp1 : allow_pruned = false → ∀ lf ∈ lvs1.val, lf.complete = true := fun hap lf hlf => by
          rw [hlvs1] at hlf
          rcases List.mem_append.mp hlf with h1 | h2
          · exact hallp hap lf h1
          · rw [List.mem_singleton] at h2; subst h2; rfl
        have hleaf : ∀ x, Feasible p x →
            (∃ lf ∈ lvs1.val, LeafCovers p lf x) ∨ Pending p sk.val sc.val d.val x := fun x hx => by
          rcases hcov0 x hx with ⟨lf, hlf, hcov_lf⟩ | ha | hp
          · exact Or.inl ⟨lf, by rw [hlvs1]; exact List.mem_append_left _ hlf, hcov_lf⟩
          · exact Or.inl ⟨⟨v8, true⟩, by rw [hlvs1]; exact List.mem_append_right _ (List.mem_singleton.mpr rfl),
              hnew_cov x hx ha⟩
          · exact Or.inr hp
        simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
        apply WP.spec_bind (backup_spec p fx.slice (alloc.vec.Vec.deref sk) sc.slice d
          (by rw [slice_val_deref]; exact hS))
        rintro ⟨b2, s4, s5, d1⟩ ⟨hS2, -, hpend⟩
        dsimp only at hS2 hpend ⊢
        rw [slice_val_deref] at hS2 hpend
        step as ⟨k1, hk1⟩
        have hlvs1_len : lvs1.val.length ≤ k1.val := by rw [hlvs1, List.length_append]; simp; omega
        cases b2
        · refine ⟨hS2, by omega, hlvs1_len, hallp1,
            fun _ => ⟨fun _ x hx => ?_, fun h => absurd h (by decide)⟩, hnext k1 _ hk1⟩
          rcases hleaf x hx with hlf | hp
          · exact hlf
          · exact absurd (hpend x hp).1 (by decide)
        · refine ⟨hS2, by omega, hlvs1_len, hallp1,
            fun _ => ⟨fun h => absurd h (by decide), fun _ x hx => ?_⟩, hnext k1 _ hk1⟩
          rcases hleaf x hx with hlf | hp
          · exact Or.inl hlf
          · exact Or.inr (hpend x hp).2
      next _ =>
        by_cases hap : allow_pruned = true
        swap
        · rw [if_neg' hap, WP.spec_ok]
          exact ⟨hS, hk, hlvs, hallp, fun h => (nomatch h), hfault _⟩
        rw [if_pos' hap]
        step with collect_taken_spec (alloc.vec.Vec.deref fx) as ⟨v8, hv8⟩
        have hpush : lvs.val.length < Usize.max := by scalar_tac
        step with alloc.vec.Vec.push_spec as ⟨lvs1, hlvs1⟩
        have hnew_cov : ∀ x, Feasible p x → AgreesFix p fx.val x →
            LeafCovers p ⟨v8, false⟩ x := fun x _ hag => by
          refine ⟨fun u hu => ?_, fun h => absurd h Bool.false_ne_true⟩
          obtain ⟨hm, hfm⟩ := (hv8 u.val).mp ⟨u, hu, rfl⟩
          change u.val < (alloc.vec.Vec.deref fx).val.length at hm
          rw [slice_val_deref] at hm hfm
          exact (hag u.val (by omega)).1 hfm
        have hallp1 : allow_pruned = false → ∀ lf ∈ lvs1.val, lf.complete = true := fun h => by
          rw [hap] at h; exact absurd h (by decide)
        have hleaf : ∀ x, Feasible p x →
            (∃ lf ∈ lvs1.val, LeafCovers p lf x) ∨ Pending p sk.val sc.val d.val x := fun x hx => by
          rcases hcov0 x hx with ⟨lf, hlf, hcov_lf⟩ | ha | hp
          · exact Or.inl ⟨lf, by rw [hlvs1]; exact List.mem_append_left _ hlf, hcov_lf⟩
          · exact Or.inl ⟨⟨v8, false⟩, by rw [hlvs1]; exact List.mem_append_right _ (List.mem_singleton.mpr rfl),
              hnew_cov x hx ha⟩
          · exact Or.inr hp
        simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
        apply WP.spec_bind (backup_spec p fx.slice (alloc.vec.Vec.deref sk) sc.slice d
          (by rw [slice_val_deref]; exact hS))
        rintro ⟨b2, s4, s5, d1⟩ ⟨hS2, -, hpend⟩
        dsimp only at hS2 hpend ⊢
        rw [slice_val_deref] at hS2 hpend
        step as ⟨k1, hk1⟩
        have hlvs1_len : lvs1.val.length ≤ k1.val := by rw [hlvs1, List.length_append]; simp; omega
        cases b2
        · refine ⟨hS2, by omega, hlvs1_len, hallp1,
            fun _ => ⟨fun _ x hx => ?_, fun h => absurd h (by decide)⟩, hnext k1 _ hk1⟩
          rcases hleaf x hx with hlf | hp
          · exact hlf
          · exact absurd (hpend x hp).1 (by decide)
        · refine ⟨hS2, by omega, hlvs1_len, hallp1,
            fun _ => ⟨fun h => absurd h (by decide), fun _ x hx => ?_⟩, hnext k1 _ hk1⟩
          rcases hleaf x hx with hlf | hp
          · exact Or.inl hlf
          · exact Or.inr (hpend x hp).2
    · have hS0 : Stacked p fix.val (alloc.vec.Vec.new Std.Usize).val
          (alloc.vec.Vec.new Bool).val (0#usize).val := by
        refine ⟨by rw [hfix, List.length_replicate], Nat.zero_le _, by simp,
          fun e he => absurd he (Nat.not_lt_zero _), fun e he => absurd he (Nat.not_lt_zero _),
          fun e he => absurd he (Nat.not_lt_zero _), fun n hn _ => ?_⟩
        rw [hfix, getElem!_pos _ _ (by rw [List.length_replicate]; exact hn), List.getElem_replicate]
      refine ⟨hS0, Nat.zero_le _, (by simp), (fun _ lf hlf => by simp at hlf),
        fun _ => ⟨fun h => (nomatch h), fun _ x _ => ?_⟩⟩
      exact Or.inr (Or.inl ((agreesFix_iff hS0 x).mpr fun e he => absurd he (Nat.not_lt_zero _)))
  · rintro ⟨tree1, leaves, flt, dn, k⟩ h
    rcases flt with _ | ⟨at_, f⟩
    · rcases dn with _ | _
      · simp
      · by_cases hkt : k = alloc.vec.Vec.len tree1.nodes
        · simpa [hkt] using h rfl rfl
        · simp [hkt]
    · simp

end Rime.Algebra
