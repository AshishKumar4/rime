import Rime.Canon.Main

/-!
# Which nodes reach a cycle (`rime_canon::cert::reaches_cycle_of`)

`reaches_cycle_of` marks each of Tarjan's components by a rule over the components before it: one of
more than one node, one node with an edge to itself, or one with an edge into a marked component.
Over the reached nodes this marks exactly the components whose nodes reach a node on a cycle
(`OnCycle`), a property of the graph alone.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- `w` lies on a cycle: it reaches itself along at least one edge. -/
def OnCycle (g : cert.GraphView) (w : ℕ) : Prop := ∃ x, Edge g w x ∧ Reach g x w

/-- Offsets from `0` put every place below the last in the range of one of them. -/
theorem range_of {offsets : ℕ → ℕ} {count : ℕ} (h0 : offsets 0 = 0) {j : ℕ}
    (hj : j < offsets count) :
    ∃ i < count, offsets i ≤ j ∧ j < offsets (i + 1) := by
  have key : ∀ k ≤ count, j < offsets k → ∃ i < k, offsets i ≤ j ∧ j < offsets (i + 1) := by
    intro k
    induction k with
    | zero => intro _ h; omega
    | succ k ih =>
      intro hk h
      by_cases hjk : j < offsets k
      · obtain ⟨i, hi, h1, h2⟩ := ih (by omega) hjk
        exact ⟨i, by omega, h1, h2⟩
      · exact ⟨k, by omega, by omega, h⟩
  obtain ⟨i, hi, h1, h2⟩ := key count (le_refl _) hj
  exact ⟨i, hi, h1, h2⟩

/-- A node a root reaches is a node. -/
theorem reachable_lt {g : cert.GraphView} (hg : ValidCsr g) {roots : Slice Std.Usize}
    (hroots : ∀ i < roots.length, at! roots i < g.kinds.length) {v : ℕ}
    (hv : Reachable (Edge g) (rootList roots) v) : v < g.kinds.length := by
  obtain ⟨r, hr, hrv⟩ := hv
  obtain ⟨i, hi, rfl⟩ := mem_rootList.mp hr
  cases hrv with
  | refl => exact hroots i hi
  | tail _ hab =>
    obtain ⟨ha, e, he1, he2, rfl⟩ := hab
    exact (hg.node _ ha).2.2.2.2 e he1 he2

/-- Over the nodes the roots reach, a marking of Tarjan's components by `reaches_cycle_of`'s rule
marks exactly those whose nodes reach a node on a cycle. -/
theorem marked_iff {g : cert.GraphView} (hg : ValidCsr g) {roots : Slice Std.Usize}
    (hroots : ∀ i < roots.length, at! roots i < g.kinds.length) {t : cert.TarjanResult}
    (ht : TarjanOk g roots t) (mk : ℕ → Prop)
    (hmk : ∀ i < t.scc_offsets.length - 1, (mk i ↔ CompCyclic g (alloc.vec.Vec.deref t.scc_offsets)
      (alloc.vec.Vec.deref t.scc_members) (alloc.vec.Vec.deref t.node_scc)
      (fun c => c < i ∧ mk c) i)) :
    ∀ v, Reachable (Edge g) (rootList roots) v →
      (mk (atv! t.node_scc v) ↔ ∃ w, Reach g v w ∧ OnCycle g w) := by
  have hnum := ht.numbering
  have hlen := ht.offsets_length
  -- the reached nodes: in a component, and so is every node they reach
  have hreach : ∀ v w, Reachable (Edge g) (rootList roots) v → Reach g v w →
      Reachable (Edge g) (rootList roots) w := by
    rintro v w ⟨r, hr, hrv⟩ hvw
    exact ⟨r, hr, hrv.trans hvw⟩
  have hlt : ∀ v, Reachable (Edge g) (rootList roots) v →
      atv! t.node_scc v < t.scc_offsets.length - 1 := fun v hv => hnum.bounded v hv
  have hle : ∀ v w, Reachable (Edge g) (rootList roots) v → Reach g v w →
      atv! t.node_scc w ≤ atv! t.node_scc v := by
    intro v w hv hvw
    induction hvw with
    | refl => exact le_refl _
    | tail hab hbc ih =>
      exact le_trans (hnum.reverse_topological _ _ (hreach _ _ hv hab) hbc) ih
  -- each component's members lie in its range of the members, every one reached
  have hrange : ∀ i < t.scc_offsets.length - 1, ∀ j, atv! t.scc_offsets i ≤ j →
      j < atv! t.scc_offsets (i + 1) →
      j < t.scc_members.length ∧ atv! t.node_scc (atv! t.scc_members j) = i ∧
      Reachable (Edge g) (rootList roots) (atv! t.scc_members j) := by
    intro i hi j hj1 hj2
    have hmono := offsets_mono (offsets := alloc.vec.Vec.deref t.scc_offsets) (count :=
      t.scc_offsets.length - 1) (fun k hk => by rw [at!_deref, at!_deref]; exact ht.offsets_lt k hk)
      (show i + 1 ≤ t.scc_offsets.length - 1 by omega) (le_refl _)
    rw [at!_deref, at!_deref] at hmono
    have hjl : j < t.scc_members.length := by have := ht.offsets_count; omega
    have hs := ht.members_scc i hi j hj1 hj2
    have hm := ht.members j hjl
    exact ⟨hjl, hs, (ht.reached _ hm.1).mp (by rw [hs]; exact hi)⟩
  have hplace : ∀ v, Reachable (Edge g) (rootList roots) v →
      ∃ j, atv! t.scc_offsets (atv! t.node_scc v) ≤ j ∧
        j < atv! t.scc_offsets (atv! t.node_scc v + 1) ∧ atv! t.scc_members j = v := by
    intro v hv
    have hvn := reachable_lt hg hroots hv
    obtain ⟨j, hj, hjv⟩ := ht.scc_members v hvn (hlt v hv)
    have hjc : j < atv! t.scc_offsets (t.scc_offsets.length - 1) := by
      rw [ht.offsets_count]; exact hj
    obtain ⟨i, hi, h1, h2⟩ := range_of (offsets := atv! t.scc_offsets) ht.offsets_zero hjc
    have hs := ht.members_scc i hi j h1 h2
    rw [hjv] at hs
    exact ⟨j, by rw [hs]; exact h1, by rw [hs]; exact h2, hjv⟩
  -- two reached nodes of one component reach each other
  have hsame : ∀ v w, Reachable (Edge g) (rootList roots) v → Reachable (Edge g) (rootList roots) w →
      atv! t.node_scc v = atv! t.node_scc w → MutReach (Edge g) v w :=
    fun v w hv hw h => (hnum.same v w hv hw).mp h
  have hdist : ∀ a b, a ≠ b → MutReach (Edge g) a b → OnCycle g a := by
    rintro a b hab ⟨h1, h2⟩
    rcases Relation.ReflTransGen.cases_head h1 with h | ⟨x, hax, hxb⟩
    · exact absurd h hab
    · exact ⟨x, hax, hxb.trans h2⟩
  have hCC : ∀ i < t.scc_offsets.length - 1, ∀ M : ℕ → Prop,
      CompCyclic g (alloc.vec.Vec.deref t.scc_offsets) (alloc.vec.Vec.deref t.scc_members)
        (alloc.vec.Vec.deref t.node_scc) M i ↔
      (1 < atv! t.scc_offsets (i + 1) - atv! t.scc_offsets i ∨
        (atv! t.scc_offsets (i + 1) - atv! t.scc_offsets i = 1 ∧
          SelfLoop g (atv! t.scc_members (atv! t.scc_offsets i))) ∨
        ∃ j, atv! t.scc_offsets i ≤ j ∧ j < atv! t.scc_offsets (i + 1) ∧ ∃ e,
          at! g.edge_starts (atv! t.scc_members j) ≤ e ∧ e < at! g.edge_ends (atv! t.scc_members j) ∧
          M (atv! t.node_scc (at! g.edges e))) := by
    intro i _ M
    simp only [CompCyclic, at!_deref]
  intro v hv
  -- by strong induction on the component
  generalize hi : atv! t.node_scc v = i
  induction i using Nat.strong_induction_on generalizing v with
  | _ i ih =>
    have hiC : i < t.scc_offsets.length - 1 := by rw [← hi]; exact hlt v hv
    rw [hmk i hiC, hCC i hiC]
    constructor
    · rintro (hbig | ⟨hone, e, he1, he2, hloop⟩ | ⟨j, hj1, hj2, e, he1, he2, hc, hmc⟩)
      · -- two members, distinct, reach each other: the first lies on a cycle
        obtain ⟨-, ha, hra⟩ := hrange i hiC _ (le_refl _) (by omega)
        obtain ⟨-, hb, hrb⟩ := hrange i hiC (atv! t.scc_offsets i + 1) (by omega) (by omega)
        have hne : atv! t.scc_members (atv! t.scc_offsets i) ≠
            atv! t.scc_members (atv! t.scc_offsets i + 1) := fun h => by
          have := ht.members_nodup _ (hrange i hiC _ (le_refl _) (by omega)).1 _
            (hrange i hiC (atv! t.scc_offsets i + 1) (by omega) (by omega)).1 h
          omega
        refine ⟨_, ((hsame v _ hv hra (by rw [hi, ha])).1),
          hdist _ _ hne (hsame _ _ hra hrb (by rw [ha, hb]))⟩
      · -- one member, with an edge to itself
        obtain ⟨-, ha, hra⟩ := hrange i hiC _ (le_refl _) (by omega)
        have han := reachable_lt hg hroots hra
        exact ⟨_, (hsame v _ hv hra (by rw [hi, ha])).1,
          ⟨_, ⟨han, e, he1, he2, hloop⟩, Relation.ReflTransGen.refl⟩⟩
      · -- an edge into an earlier marked component
        obtain ⟨-, ha, hra⟩ := hrange i hiC j hj1 hj2
        have han := reachable_lt hg hroots hra
        have hedge : Edge g (atv! t.scc_members j) (at! g.edges e) := ⟨han, e, he1, he2, rfl⟩
        have hrb := hreach _ _ hra (Relation.ReflTransGen.single hedge)
        obtain ⟨w, hbw, hw⟩ := (ih _ hc _ hrb rfl).mp hmc
        exact ⟨w, ((hsame v _ hv hra (by rw [hi, ha])).1.tail hedge).trans hbw, hw⟩
    · rintro ⟨w, hvw, x, hwx, hxw⟩
      -- walk the path from `v`: a step into an earlier component marks this one; else `w` is
      -- in it, and so is `x`
      have hw := hreach _ _ hv hvw
      induction hvw using Relation.ReflTransGen.head_induction_on with
      | refl =>
        have hx := hreach _ _ hw (Relation.ReflTransGen.single hwx)
        have hxi : atv! t.node_scc x = i := by
          have h1 := hle _ _ hw (Relation.ReflTransGen.single hwx)
          have h2 := hle _ _ hx hxw
          omega
        by_cases hxe : x = w
        · -- `w`'s edge to itself: its component one node, or more
          subst hxe
          by_cases hone : atv! t.scc_offsets (i + 1) - atv! t.scc_offsets i = 1
          · right; left
            obtain ⟨j, hj1, hj2, hjv⟩ := hplace x hx
            rw [hxi] at hj1 hj2
            have hj : j = atv! t.scc_offsets i := by omega
            obtain ⟨-, e, he1, he2, he⟩ := hwx
            refine ⟨hone, e, ?_⟩
            rw [← hj, hjv]
            exact ⟨he1, he2, he⟩
          · left
            have := ht.offsets_lt i hiC
            omega
        · -- two distinct nodes of one component
          left
          obtain ⟨j, hj1, hj2, hjv⟩ := hplace x hx
          obtain ⟨j', hj1', hj2', hjv'⟩ := hplace _ hw
          rw [hxi] at hj1 hj2
          rw [hi] at hj1' hj2'
          have hjj : j ≠ j' := fun h => hxe (by rw [← hjv, ← hjv', h])
          omega
      | head hvy hyw ihy =>
        rename_i v' y
        have hy := hreach _ _ hv (Relation.ReflTransGen.single hvy)
        have hyi : atv! t.node_scc y ≤ i := by
          rw [← hi]; exact hle _ _ hv (Relation.ReflTransGen.single hvy)
        rcases Nat.lt_or_eq_of_le hyi with hlt' | heq
        · -- into an earlier component, which reaches the cycle: marked
          right; right
          obtain ⟨j, hj1, hj2, hjv⟩ := hplace v' hv
          rw [hi] at hj1 hj2
          obtain ⟨-, e, he1, he2, he⟩ := hvy
          refine ⟨j, hj1, hj2, e, by rw [hjv]; exact he1, by rw [hjv]; exact he2, ?_⟩
          rw [he]
          exact ⟨hlt', (ih _ hlt' y hy rfl).mpr ⟨w, hyw, x, hwx, hxw⟩⟩
        · exact ihy hy heq

/-- `reaches_cycle_of(g, tarjan)` marks, of the components of the nodes the roots reach, exactly
those whose nodes reach a node on a cycle. -/
theorem reaches_cycle_of_marks (g : cert.GraphView) (hg : ValidCsr g) (roots : Slice Std.Usize)
    (hroots : ∀ i < roots.length, at! roots i < g.kinds.length) (t : cert.TarjanResult)
    (ht : TarjanOk g roots t) :
    cert.reaches_cycle_of g t ⦃ r => r.length = t.scc_offsets.length - 1 ∧
      ∀ v, Reachable (Edge g) (rootList roots) v →
        (r.val[atv! t.node_scc v]! = true ↔ ∃ w, Reach g v w ∧ OnCycle g w) ⦄ := by
  apply WP.spec_mono (reaches_cycle_of_spec g hg roots t ht)
  rintro r ⟨hl, hr⟩
  exact ⟨hl, marked_iff hg hroots ht (fun c => r.val[c]! = true) hr⟩

end Rime.Canon
