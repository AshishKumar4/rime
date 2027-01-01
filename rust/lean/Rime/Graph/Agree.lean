import Rime.Graph.Meet

/-!
# What `rime_graph::ranks::agree` accepts never gets stuck

`agree_spec`: it runs to its end without a panic, and where it says `Ok` it has numbered every event of every rank.
`accepted_never_stuck`: so no order the ranks go in, and no words the collectives leave, bring them to a state where
some rank is not done and none can go on.

How it finds the ranks that belong to a loop (`in_loop`, `elsewhere`) matters only for what it refuses: of those,
all that is proved is that they stay in bounds and name ranks there are.
-/

namespace Rime.Graph.Ranks

open Aeneas Aeneas.Std Result rime_graph
open Rime.Canon Rime.Algebra
open Rime.Facts (branch_ok branch_err from_residual_err)

/-! ## Lists of ranks -/

abbrev vals (v : alloc.vec.Vec Std.Usize) : List ℕ := v.val.map (·.val)

theorem nodup_len {l : List ℕ} {n : ℕ} (h : l.Nodup) (hn : ∀ x ∈ l, x < n) : l.length ≤ n := by
  have h1 := (List.subperm_of_subset h (fun x hx => List.mem_range.mpr (hn x hx))).length_le
  rwa [List.length_range] at h1

/-- The ranks found so far, and which are marked as such. -/
structure Found (n : ℕ) (known : List Bool) (found : List ℕ) : Prop where
  len : known.length = n
  below : ∀ q ∈ found, q < n
  once : found.Nodup
  marks : ∀ q < n, known[q]! = true ↔ q ∈ found

theorem clone_spec (v : alloc.vec.Vec Std.Usize) :
    alloc.vec.CloneVec.clone core.clone.CloneUsize v ⦃ w => w.val = v.val ⦄ := by
  unfold alloc.vec.CloneVec.clone
  refine WP.spec_bind (Slice.clone_spec (fun x _ => rfl)) fun s hs => ?_
  rw [WP.spec_ok, ← hs]

theorem mark_spec (rs : Slice Std.Usize) (m : Slice Bool) (h : ∀ q ∈ dims rs, q < m.val.length) :
    rime_graph.ranks.mark rs m ⦃ m' => m'.val.length = m.val.length ⦄ := by
  unfold rime_graph.ranks.mark rime_graph.ranks.mark_loop
  apply loop.spec_decr_nat (fun (x : Slice Bool × Std.Usize) => rs.val.length - x.2.val)
    (fun (x : Slice Bool × Std.Usize) => x.1.val.length = m.val.length)
  · rintro ⟨k, i⟩ h1
    simp only at h1
    unfold rime_graph.ranks.mark_loop.body
    simp only
    by_cases hi : i.val < rs.val.length
    · rw [if_pos' (len_lt.mpr hi)]
      refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun q hq => ?_
      have hql : q.val < k.val.length := by
        rw [h1]
        exact h _ (List.mem_map.mpr ⟨q, by rw [hq]; exact List.getElem_mem _, rfl⟩)
      refine WP.spec_bind (Slice.update_spec k q true hql) fun k' hk' => ?_
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : rs.val.length - j.val < rs.val.length - i.val := by omega
      refine ⟨?_, hdecr⟩
      show k'.val.length = _
      rw [hk', Slice.set_val_eq, List.length_set]
      exact h1
    · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
      exact h1
  · exact rfl

theorem add_spec (n : ℕ) (marked known : Slice Bool) (found : alloc.vec.Vec Std.Usize)
    (hm : marked.val.length = n) (h : Found n known.val (vals found)) :
    rime_graph.ranks.add marked known found ⦃ k f =>
      Found n k.val (vals f) ∧ ∃ l, vals f = vals found ++ l ⦄ := by
  unfold rime_graph.ranks.add rime_graph.ranks.add_loop
  apply loop.spec_decr_nat (fun (x : Slice Bool × alloc.vec.Vec Std.Usize × Std.Usize) => n - x.2.2.val)
    (fun (x : Slice Bool × alloc.vec.Vec Std.Usize × Std.Usize) =>
      Found n x.1.val (vals x.2.1) ∧ ∃ l, vals x.2.1 = vals found ++ l)
  · rintro ⟨k, f, q⟩ ⟨h1, l, h2⟩
    simp only at h1 h2
    unfold rime_graph.ranks.add_loop.body
    simp only
    by_cases hq : q.val < n
    swap
    · rw [if_neg' (fun h => hq (by have := len_lt.mp h; omega)), WP.spec_ok]
      exact ⟨h1, l, h2⟩
    have hqm : q.val < marked.val.length := by omega
    have hqk : q.val < k.val.length := by rw [h1.len]; exact hq
    have hmax : q.val < Usize.max := by scalar_tac
    rw [if_pos' (len_lt.mpr hqm)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hqm) fun b _ => ?_
    cases b with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine WP.spec_bind (succ_spec _ hmax) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : n - j.val < n - q.val := by omega
      exact ⟨⟨h1, l, h2⟩, hdecr⟩
    | true =>
    simp only [↓reduceIte]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hqk) fun c hc => ?_
    cases c with
    | true =>
      simp only [↓reduceIte]
      refine WP.spec_bind (succ_spec _ hmax) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : n - j.val < n - q.val := by omega
      exact ⟨⟨h1, l, h2⟩, hdecr⟩
    | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hnew : q.val ∉ vals f := fun h => by
      have h3 := (h1.marks _ hq).mpr h
      rw [getElem!_pos k.val q.val hqk, ← hc] at h3
      exact Bool.false_ne_true h3
    have hroom : f.val.length < Usize.max := by
      have h3 : (q.val :: vals f).length ≤ n :=
        nodup_len (List.nodup_cons.mpr ⟨hnew, h1.once⟩) (by
          intro x hx
          rcases List.mem_cons.mp hx with rfl | h4
          · exact hq
          · exact h1.below x h4)
      rw [List.length_cons, List.length_map] at h3
      scalar_tac
    refine WP.spec_bind (Slice.update_spec k q true hqk) fun k' hk' => ?_
    refine WP.spec_bind (alloc.vec.Vec.push_spec f q hroom) fun f' hf' => ?_
    refine WP.spec_bind (succ_spec _ hmax) fun j hj => ?_
    rw [WP.spec_ok]
    have hdecr : n - j.val < n - q.val := by omega
    have hvals : vals f' = vals f ++ [q.val] := by rw [vals, hf', List.map_append]; rfl
    refine ⟨⟨⟨?_, ?_, ?_, ?_⟩, l ++ [q.val], ?_⟩, hdecr⟩
    · show k'.val.length = n
      rw [hk', Slice.set_val_eq, List.length_set]
      exact h1.len
    · show ∀ x ∈ vals f', x < n
      intro x hx
      rw [hvals] at hx
      rcases List.mem_append.mp hx with h3 | h3
      · exact h1.below x h3
      · rw [List.mem_singleton.mp h3]
        exact hq
    · show (vals f').Nodup
      rw [hvals]
      refine List.nodup_append.mpr ⟨h1.once, by simp, ?_⟩
      intro a ha b hb hab
      rw [List.mem_singleton.mp hb] at hab
      exact hnew (hab ▸ ha)
    · intro x hx
      show k'.val[x]! = true ↔ x ∈ vals f'
      rw [hk', Slice.set_val_eq, set_get _ _ _ _ hqk, hvals, List.mem_append, List.mem_singleton]
      by_cases h3 : x = q.val
      · rw [if_pos' h3]
        exact ⟨fun _ => .inr h3, fun _ => rfl⟩
      · rw [if_neg' h3, h1.marks x hx]
        exact ⟨.inl, fun h4 => h4.resolve_right h3⟩
    · show vals f' = _
      rw [hvals, h2, List.append_assoc]
  · exact ⟨h, [], (List.append_nil _).symm⟩

theorem open_after_spec (e : rime_graph.ranks.Event) (o : Std.Usize) (h : o.val < Usize.max) :
    rime_graph.ranks.open_after e o ⦃ o' => o'.val ≤ o.val + 1 ⦄ := by
  unfold rime_graph.ranks.open_after
  cases e with
  | Collective c =>
    simp only [WP.spec_ok]
    omega
  | Begin t => exact WP.spec_mono (succ_spec o h) fun o' h1 => h1.le
  | End =>
    simp only
    by_cases h1 : 0 < o.val
    · rw [if_pos' (usize_pos.mpr h1)]
      step with Usize.sub_spec as ⟨i, hi⟩
      omega
    · rw [if_neg' (fun h2 => h1 (usize_pos.mp h2)), WP.spec_ok]
      omega

/-! ## The ranks an event needs -/

section Needs

variable {S : Slice rime_graph.ranks.Schedule} {rk : rime_graph.ranks.Ranks} {st : rime_graph.ranks.State}

theorem partners_spec (hR : Ready S.val rk) (hM : Met S.val rk st) (r : Std.Usize)
    (hr : r.val < S.val.length) :
    rime_graph.ranks.partners S st r ⦃ p => p.val.length = S.val.length ⦄ := by
  unfold rime_graph.ranks.partners
  refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
  have hsv : S.val[r.val]! = s := by rw [getElem!_pos S.val r.val hr, hs]
  refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl) ?_
  rintro p0 ⟨hp0, -⟩
  rw [Slice.len_val] at hp0
  have hat : r.val < st.at.val.length := by rw [hM.ats]; exact hr
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hat) fun e0 he0 => ?_
  have hthrough := hR.through _ hr
  have hhere := hM.here _ hr
  have hgroup := hR.group _ hr
  rw [← entry_read hat he0] at hhere
  rw [events, hsv] at hhere
  rw [hsv] at hthrough hgroup
  have hlen : events S.val r.val = s.events.val.length := by rw [events, hsv]
  unfold rime_graph.ranks.partners_loop
  apply loop.spec_decr_nat (fun (x : alloc.vec.Vec Bool × Std.Usize × Std.Usize) =>
      s.events.val.length - x.2.2.val)
    (fun (x : alloc.vec.Vec Bool × Std.Usize × Std.Usize) =>
      x.1.val.length = S.val.length ∧ x.2.1.val ≤ x.2.2.val ∧ x.2.2.val ≤ s.events.val.length)
  · rintro ⟨p, o, e⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold rime_graph.ranks.partners_loop.body
    simp only
    by_cases he : e.val < s.events.val.length
    swap
    · rw [if_neg' (fun h => he (vec_len_lt.mp h)), WP.spec_ok]
      exact h1
    rw [if_pos' (vec_len_lt.mpr he)]
    have hmax : e.val < Usize.max := by scalar_tac
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ he) fun v hv => ?_
    refine WP.spec_bind (open_after_spec v o (by omega)) fun o' ho' => ?_
    by_cases ho : o'.val = 0
    · rw [if_pos' (usize_eq_iff.mpr ho), WP.spec_ok]
      exact h1
    rw [if_neg' (fun h => ho (usize_eq_iff.mp h))]
    simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
    have hsense := hthrough.sense e.val (by rw [hlen]; exact he)
    have hat' : s.events.val[e.val]? = some v := by rw [List.getElem?_eq_getElem he, hv]
    unfold Sense at hsense
    rw [hat'] at hsense
    -- marking a group leaves the list's length
    refine WP.spec_bind (Pₘ := fun m : Slice Bool => m.val.length = S.val.length) ?_ ?_
    · unfold rime_graph.ranks.mark_group
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ he) fun v' hv' => ?_
      rw [← hv] at hv'
      subst hv'
      cases v' with
      | Collective c =>
        simp only at hsense ⊢
        refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hsense.1) fun g hg => ?_
        have h4 := hgroup g (by rw [hg]; exact List.getElem_mem _)
        have h5 : p.slice.val.length = S.val.length := h1
        apply WP.spec_mono (mark_spec _ p.slice (by
          intro q hq
          rw [dims, deref_val] at hq
          rw [h5]
          exact h4.1 q hq))
        exact fun m hm => hm.trans h5
      | Begin t =>
        simp only [WP.spec_ok]
        exact h1
      | End =>
        simp only [WP.spec_ok]
        exact h1
    · intro m hm
      refine WP.spec_bind (succ_spec _ hmax) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : s.events.val.length - j.val < s.events.val.length - e.val := by omega
      exact ⟨⟨hm, by show o'.val ≤ j.val; omega, by show j.val ≤ _; omega⟩, hdecr⟩
  · exact ⟨by rw [hp0, List.length_replicate], Nat.zero_le _, hhere⟩

theorem in_loop_spec (hR : Ready S.val rk) (hM : Met S.val rk st) (r : Std.Usize)
    (hr : r.val < S.val.length) :
    rime_graph.ranks.in_loop S st r ⦃ v =>
      (vals v).Nodup ∧ (∀ q ∈ vals v, q < S.val.length) ∧ r.val ∈ vals v ⦄ := by
  unfold rime_graph.ranks.in_loop
  refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl) ?_
  rintro k0 ⟨hk0, -⟩
  rw [Slice.len_val] at hk0
  have hrk : r.val < k0.val.length := by rw [hk0, List.length_replicate]; exact hr
  step with alloc.vec.Vec.index_mut_usize_spec k0 r hrk as ⟨old, back, hold, hback⟩
  refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneUsize r _ rfl) ?_
  rintro f0 ⟨hf0, -⟩
  have hf0v : vals f0 = [r.val] := by rw [vals, hf0]; rfl
  unfold rime_graph.ranks.in_loop_loop
  apply loop.spec_decr_nat (fun (x : alloc.vec.Vec Bool × alloc.vec.Vec Std.Usize × Std.Usize) =>
      S.val.length - x.2.2.val)
    (fun (x : alloc.vec.Vec Bool × alloc.vec.Vec Std.Usize × Std.Usize) =>
      Found S.val.length x.1.val (vals x.2.1) ∧ r.val ∈ vals x.2.1)
  · rintro ⟨k, f, i⟩ ⟨h1, h2⟩
    simp only at h1 h2
    unfold rime_graph.ranks.in_loop_loop.body
    simp only
    by_cases hi : i.val < f.val.length
    swap
    · rw [if_neg' (fun h => hi (vec_len_lt.mp h)), WP.spec_ok]
      exact ⟨h1.once, h1.below, h2⟩
    rw [if_pos' (vec_len_lt.mpr hi)]
    have hfn := nodup_len h1.once h1.below
    rw [List.length_map] at hfn
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hi) fun q hq => ?_
    have hqn : q.val < S.val.length :=
      h1.below _ (List.mem_map.mpr ⟨q, by rw [hq]; exact List.getElem_mem _, rfl⟩)
    refine WP.spec_bind (partners_spec hR hM q hqn) fun p hp => ?_
    simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
    refine WP.spec_bind (add_spec S.val.length (alloc.vec.Vec.deref p) k.slice f
      (by rw [deref_val]; exact hp) h1) ?_
    rintro ⟨k', f'⟩ ⟨h3, l, h4⟩
    refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
    rw [WP.spec_ok]
    have hdecr : S.val.length - j.val < S.val.length - i.val := by omega
    refine ⟨⟨h3, ?_⟩, hdecr⟩
    show r.val ∈ vals f'
    rw [h4]
    exact List.mem_append_left _ h2
  · refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_⟩
    · show (back true).val.length = _
      rw [hback, alloc.vec.Vec.set_val_eq, List.length_set, hk0, List.length_replicate]
    · intro q hq
      rw [hf0v] at hq
      rw [List.mem_singleton.mp hq]
      exact hr
    · show (vals f0).Nodup
      rw [hf0v]
      exact List.nodup_singleton _
    · intro q hq
      show (back true).val[q]! = true ↔ q ∈ vals f0
      rw [hback, alloc.vec.Vec.set_val_eq, set_get _ _ _ _ hrk, hf0v, List.mem_singleton]
      by_cases h : q = r.val
      · rw [if_pos' h]
        exact ⟨fun _ => h, fun _ => rfl⟩
      · rw [if_neg' h, hk0, getElem!_pos (List.replicate S.val.length false) q
          (by rw [List.length_replicate]; exact hq), List.getElem_replicate]
        exact ⟨fun h1 => absurd h1 Bool.false_ne_true, fun h1 => absurd h1 h⟩
    · show r.val ∈ vals f0
      rw [hf0v]
      exact List.mem_singleton.mpr rfl

/-- The ranks that rank `r` waits for: each once, all of a collective's group, and at the end of a loop all that
started it with `r`. -/
structure NeededBy (S : List rime_graph.ranks.Schedule) (rk : rime_graph.ranks.Ranks)
    (st : rime_graph.ranks.State) (r : ℕ) (l : List ℕ) : Prop where
  once : l.Nodup
  below : ∀ q ∈ l, q < S.length
  self : r ∈ l
  group : ∀ c, S[r]!.events.val[entry st.at r]? = some (.Collective c) → ∀ q ∈ (whatOf S[r]! c).ranks, q ∈ l
  began : S[r]!.events.val[entry st.at r]? = some .End → ∀ q < S.length, ∀ b < entry st.at q,
    cell st.met q b = levelOf (cell rk.loops) (cell st.met) r (entry st.at r) → q ∈ l

theorem needed_spec (hR : Ready S.val rk) (hM : Met S.val rk st) (r : Std.Usize)
    (hr : r.val < S.val.length) (hat : entry st.at r.val < events S.val r.val) :
    rime_graph.ranks.needed S rk st r ⦃ v => NeededBy S.val rk st r.val (vals v) ⦄ := by
  unfold rime_graph.ranks.needed
  refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
  have hsv : S.val[r.val]! = s := by rw [getElem!_pos S.val r.val hr, hs]
  have hra : r.val < st.at.val.length := by rw [hM.ats]; exact hr
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hra) fun e he => ?_
  have hev := entry_read hra he
  have hes : e.val < s.events.val.length := by rw [hev, ← hsv]; exact hat
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hes) fun v hv => ?_
  have hat' : S.val[r.val]!.events.val[entry st.at r.val]? = some v := by
    rw [hsv, ← hev, List.getElem?_eq_getElem hes, hv]
  have hsense := (hR.through _ hr).sense _ hat
  have hle := hR.level_le hr hat.le
  unfold Sense at hsense
  rw [hat'] at hsense
  cases v with
  | Collective c =>
    simp only at hsense ⊢
    rw [hsv] at hsense
    replace hsense := hsense.1
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hsense) fun g hg => ?_
    have hgroup := hR.group _ hr g (by rw [hsv, hg]; exact List.getElem_mem _)
    apply WP.spec_mono (clone_spec _)
    intro w hw
    have hwv : vals w = g.ranks.val.map (·.val) := by rw [vals, hw]
    refine ⟨by rw [hwv]; exact hgroup.2.1, by rw [hwv]; exact hgroup.1, by rw [hwv]; exact hgroup.2.2, ?_, ?_⟩
    · intro c' hc' q hq
      rw [hat'] at hc'
      cases hc'
      have h1 : (whatOf S.val[r.val]! c).ranks = g.ranks.val.map (·.val) := by
        show (groupOf S.val[r.val]! c.group.val).2 = _
        rw [hsv, groupOf_eq hsense, ← hg]
        rfl
      rw [hwv, ← h1]
      exact hq
    · intro h
      rw [hat'] at h
      cases h
  | Begin t =>
    simp only
    apply WP.spec_mono (in_loop_spec hR hM r hr)
    rintro w ⟨h1, h2, h3⟩
    refine ⟨h1, h2, h3, ?_, ?_⟩
    · intro c' hc'
      rw [hat'] at hc'
      cases hc'
    · intro h
      rw [hat'] at h
      cases h
  | End =>
    simp only at hsense ⊢
    have hN := hsense.1
    have hrl : r.val < rk.loops.val.length := by rw [hR.loops]; exact hr
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hrl) fun row hrow => ?_
    have hrow1 : e.val < row.val.length := by rw [row_len hrl hrow, hR.rows _ hr, hev]; exact hat
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hrow1) fun l hl => ?_
    have hlv := cell_read hrl hrow hrow1 hl
    rw [hev] at hlv
    rw [← hlv] at hN hle
    step with Usize.sub_spec as ⟨b, hb⟩
    have hbv : b.val = l.val - 1 := by omega
    have hrm : r.val < st.met.val.length := by rw [hM.mets]; exact hr
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hrm) fun mrow hmrow => ?_
    have hmrow1 : b.val < mrow.val.length := by rw [row_len hrm hmrow, hM.rows _ hr]; omega
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hmrow1) fun m hm => ?_
    have hmv := cell_read hrm hmrow hmrow1 hm
    obtain ⟨h1, h2⟩ := hM.number _ hr b.val (by omega)
    rw [← hmv] at h1 h2
    step with Usize.sub_spec as ⟨k, hk⟩
    have hkv : k.val + 1 = m.val := by omega
    have hkl : k.val < st.meetings.val.length := by omega
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hkl) fun g hg => ?_
    apply WP.spec_mono (clone_spec _)
    intro w hw
    have hwv : vals w = st.meetings.val[k.val]!.val.map (·.val) := by
      rw [vals, hw, getElem!_pos st.meetings.val k.val hkl, hg]
    have hwho := hM.who k.val hkl
    have hlevel : levelOf (cell rk.loops) (cell st.met) r.val (entry st.at r.val) = m.val := by
      unfold levelOf
      rw [← hlv, if_neg' hN, ← hbv, ← hmv]
    refine ⟨by rw [hwv]; exact hM.once k.val hkl, ?_, ?_, ?_, ?_⟩
    · intro q hq
      rw [hwv] at hq
      exact ((hwho q).mp hq).1
    · rw [hwv]
      exact (hwho _).mpr ⟨hr, b.val, by omega, by rw [← hmv, hkv]⟩
    · intro c' hc'
      rw [hat'] at hc'
      cases hc'
    · intro _ q hq b' hb' h3
      rw [hwv]
      exact (hwho q).mpr ⟨hq, b', hb', by rw [h3, hlevel, hkv]⟩

theorem one_sided_spec (n : ℕ) (found : Slice Std.Usize) (ps : Slice (alloc.vec.Vec Bool)) (i : Std.Usize)
    (hf : ∀ q ∈ dims found, q < n) (hp : ps.val.length = found.val.length)
    (hrow : ∀ p ∈ ps.val, p.val.length = n) (hi : i.val < found.val.length) :
    rime_graph.ranks.one_sided found ps i ⦃ o => ∀ x, o = some x → x.val < n ⦄ := by
  have hmem : ∀ {k : Std.Usize} {x : Std.Usize} (h : k.val < found.val.length), x = found.val[k.val] →
      x.val < n := fun h hx => hf _ (List.mem_map.mpr ⟨_, by rw [hx]; exact List.getElem_mem h, rfl⟩)
  unfold rime_graph.ranks.one_sided rime_graph.ranks.one_sided_loop
  apply loop.spec_decr_nat (fun (j : Std.Usize) => found.val.length - j.val)
    (fun (_ : Std.Usize) => True)
  · intro j _
    unfold rime_graph.ranks.one_sided_loop.body
    by_cases hj : j.val < found.val.length
    swap
    · rw [if_neg' (fun h => hj (len_lt.mp h)), WP.spec_ok]
      exact fun x h => by cases h
    rw [if_pos' (len_lt.mpr hj)]
    have hnext : (do
        let j1 ← j + 1#usize
        ok (ControlFlow.cont j1) : Result (ControlFlow Std.Usize (Option Std.Usize))) ⦃ r =>
          match r with
          | ControlFlow.cont j1 => True ∧ found.val.length - j1.val < found.val.length - j.val
          | ControlFlow.done o => ∀ x, o = some x → x.val < n ⦄ := by
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j1 hj1 => ?_
      rw [WP.spec_ok]
      exact ⟨trivial, by omega⟩
    have hip : i.val < ps.val.length := by omega
    have hjp : j.val < ps.val.length := by omega
    refine WP.spec_bind (Slice.index_usize_spec _ _ hip) fun v hv => ?_
    refine WP.spec_bind (Slice.index_usize_spec _ _ hj) fun q hq => ?_
    have hqn := hmem hj hq
    have hqv : q.val < v.val.length := by
      rw [hrow v (by rw [hv]; exact List.getElem_mem _)]
      exact hqn
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hqv) fun b _ => ?_
    cases b with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact WP.spec_mono hnext fun r hr => by cases r <;> exact hr
    | true =>
    simp only [↓reduceIte]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hjp) fun v1 hv1 => ?_
    refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun q1 hq1 => ?_
    have hqv1 : q1.val < v1.val.length := by
      rw [hrow v1 (by rw [hv1]; exact List.getElem_mem _)]
      exact hmem hi hq1
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hqv1) fun b1 _ => ?_
    cases b1 with
    | true =>
      simp only [↓reduceIte]
      exact WP.spec_mono hnext fun r hr => by cases r <;> exact hr
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro x hx
      cases hx
      exact hqn
  · trivial

theorem elsewhere_spec (hR : Ready S.val rk) (hM : Met S.val rk st) (found : Slice Std.Usize)
    (hf : ∀ q ∈ dims found, q < S.val.length) :
    rime_graph.ranks.elsewhere S st found ⦃ o => ∀ x, o = some x → x.val < S.val.length ⦄ := by
  unfold rime_graph.ranks.elsewhere
  refine WP.spec_bind (Pₘ := fun ps : alloc.vec.Vec (alloc.vec.Vec Bool) =>
    ps.val.length = found.val.length ∧ ∀ p ∈ ps.val, p.val.length = S.val.length) ?_ ?_
  · unfold rime_graph.ranks.elsewhere_loop0
    apply loop.spec_decr_nat (fun (x : alloc.vec.Vec (alloc.vec.Vec Bool) × Std.Usize) =>
        found.val.length - x.2.val)
      (fun (x : alloc.vec.Vec (alloc.vec.Vec Bool) × Std.Usize) => x.2.val ≤ found.val.length ∧
        x.1.val.length = x.2.val ∧ ∀ p ∈ x.1.val, p.val.length = S.val.length)
    · rintro ⟨ps, i⟩ ⟨h1, h2, h3⟩
      simp only at h1 h2 h3
      unfold rime_graph.ranks.elsewhere_loop0.body
      simp only
      by_cases hi : i.val < found.val.length
      swap
      · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
        exact ⟨by omega, h3⟩
      rw [if_pos' (len_lt.mpr hi)]
      refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun q hq => ?_
      have hqn : q.val < S.val.length :=
        hf _ (List.mem_map.mpr ⟨q, by rw [hq]; exact List.getElem_mem _, rfl⟩)
      refine WP.spec_bind (partners_spec hR hM q hqn) fun p hp => ?_
      have hroom : ps.val.length < Usize.max := by scalar_tac
      refine WP.spec_bind (alloc.vec.Vec.push_spec ps p hroom) fun ps' hps' => ?_
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : found.val.length - j.val < found.val.length - i.val := by omega
      refine ⟨⟨by show j.val ≤ _; omega, ?_, ?_⟩, hdecr⟩
      · show ps'.val.length = j.val
        rw [hps', List.length_append, h2, hj]
        rfl
      · show ∀ x ∈ ps'.val, _
        intro x hx
        rw [hps'] at hx
        rcases List.mem_append.mp hx with h4 | h4
        · exact h3 x h4
        · rw [List.mem_singleton.mp h4]
          exact hp
    · exact ⟨Nat.zero_le _, rfl, fun p hp => absurd hp List.not_mem_nil⟩
  · rintro ps ⟨h1, h2⟩
    unfold rime_graph.ranks.elsewhere_loop1
    apply loop.spec_decr_nat (fun (i : Std.Usize) => found.val.length - i.val)
      (fun (_ : Std.Usize) => True)
    · intro i _
      unfold rime_graph.ranks.elsewhere_loop1.body
      by_cases hi : i.val < found.val.length
      swap
      · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
        exact fun x h => by cases h
      rw [if_pos' (len_lt.mpr hi)]
      refine WP.spec_bind (one_sided_spec S.val.length found (alloc.vec.Vec.deref ps) i hf
        (by rw [deref_val]; exact h1) (by rw [deref_val]; exact h2) hi) fun o ho => ?_
      cases o with
      | some x =>
        simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte, WP.spec_ok]
        exact ho
      | none =>
        simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
        rw [WP.spec_ok]
        exact ⟨trivial, by show _ - j.val < _; omega⟩
    · trivial

/-- `missing`: where it names no rank, all those needed are at events of one signature. -/
theorem missing_spec (hR : Ready S.val rk) (hM : Met S.val rk st) (r : Std.Usize) (l : Slice Std.Usize)
    (hr : r.val < S.val.length) (hat : entry st.at r.val < events S.val r.val)
    (hl : ∀ q ∈ dims l, q < S.val.length) :
    rime_graph.ranks.missing S rk st r l ⦃ o => (∀ x, o = some x → x.val < S.val.length) ∧
      (o = none → ∀ q ∈ dims l, entry st.at q < events S.val q ∧
        sigOf S.val (cell rk.loops) (cell st.met) r.val (entry st.at r.val) =
          sigOf S.val (cell rk.loops) (cell st.met) q (entry st.at q)) ⦄ := by
  unfold rime_graph.ranks.missing rime_graph.ranks.missing_loop
  apply loop.spec_decr_nat (fun (i : Std.Usize) => l.val.length - i.val)
    (fun (i : Std.Usize) => ∀ k < i.val, ∀ q, l.val[k]? = some q → entry st.at q.val < events S.val q.val ∧
      sigOf S.val (cell rk.loops) (cell st.met) r.val (entry st.at r.val) =
        sigOf S.val (cell rk.loops) (cell st.met) q.val (entry st.at q.val))
  · intro i h1
    unfold rime_graph.ranks.missing_loop.body
    by_cases hi : i.val < l.val.length
    · rw [if_pos' (len_lt.mpr hi)]
      refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun q hq => ?_
      have hqn : q.val < S.val.length :=
        hl _ (List.mem_map.mpr ⟨q, by rw [hq]; exact List.getElem_mem _, rfl⟩)
      refine WP.spec_bind (same_event_spec hR hM r q hr hqn hat) fun b hb => ?_
      cases b with
      | true =>
        simp only [↓reduceIte]
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
        rw [WP.spec_ok]
        have hdecr : l.val.length - j.val < l.val.length - i.val := by omega
        refine ⟨?_, hdecr⟩
        intro k hk q' hq'
        have hk' : k < i.val + 1 := by rw [← hj]; exact hk
        rcases Nat.lt_or_ge k i.val with h2 | h2
        · exact h1 k h2 q' hq'
        · have h3 : k = i.val := by omega
          subst h3
          rw [at_eq hi hq hq']
          exact hb rfl
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine ⟨fun x hx => ?_, fun h => by cases h⟩
        cases hx
        exact hqn
    · rw [if_neg' (fun h => hi (len_lt.mp h))]
      have hall : ∀ q ∈ dims l, entry st.at q < events S.val q ∧
          sigOf S.val (cell rk.loops) (cell st.met) r.val (entry st.at r.val) =
            sigOf S.val (cell rk.loops) (cell st.met) q (entry st.at q) := by
        intro q hq
        obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hq
        obtain ⟨k, hk, hkx⟩ := List.mem_iff_getElem.mp hx
        exact h1 k (by omega) x (by rw [List.getElem?_eq_getElem hk, hkx])
      refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
      have hsv : S.val[r.val]! = s := by rw [getElem!_pos S.val r.val hr, hs]
      have hra : r.val < st.at.val.length := by rw [hM.ats]; exact hr
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hra) fun e he => ?_
      have hes : e.val < s.events.val.length := by rw [entry_read hra he, ← hsv]; exact hat
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hes) fun v _ => ?_
      cases v with
      | Collective c =>
        simp only [WP.spec_ok]
        exact ⟨fun x h => (by cases h), fun _ => hall⟩
      | End =>
        simp only [WP.spec_ok]
        exact ⟨fun x h => (by cases h), fun _ => hall⟩
      | Begin t =>
        simp only
        refine WP.spec_bind (elsewhere_spec hR hM l hl) fun o ho => ?_
        rw [WP.spec_ok]
        exact ⟨ho, fun _ => hall⟩
  · exact fun k hk => absurd hk (Nat.not_lt_zero _)

end Needs
/-! ## One meeting -/

theorem entry_set (v : alloc.vec.Vec Std.Usize) (i x : Std.Usize) (h : i.val < v.val.length) (q : ℕ) :
    entry (v.set i x) q = if q = i.val then x.val else entry v q := by
  unfold entry
  rw [alloc.vec.Vec.set_val_eq, List.getElem?_set]
  by_cases h1 : q = i.val
  · rw [if_pos' h1, if_pos' h1.symm, if_pos' h]
    rfl
  · rw [if_neg' h1, if_neg' (fun h2 => h1 h2.symm)]

theorem cell_set (v : alloc.vec.Vec (alloc.vec.Vec Std.Usize)) (i : Std.Usize) (row : alloc.vec.Vec Std.Usize)
    (h : i.val < v.val.length) (q e : ℕ) :
    cell (v.set i row) q e = if q = i.val then entry row e else cell v q e := by
  unfold cell
  rw [alloc.vec.Vec.set_val_eq, List.getElem?_set]
  by_cases h1 : q = i.val
  · rw [if_pos' h1, if_pos' h1.symm, if_pos' h]
    rfl
  · rw [if_neg' h1, if_neg' (fun h2 => h1 h2.symm)]

/-- The ranks in `l` have gone on, by an event of meeting `m`: where each is, and what its events' meetings are. -/
structure Moved (n : ℕ) (E : ℕ → ℕ) (m : ℕ) (l : List ℕ) (a : alloc.vec.Vec Std.Usize)
    (c : alloc.vec.Vec (alloc.vec.Vec Std.Usize)) (a' : alloc.vec.Vec Std.Usize)
    (c' : alloc.vec.Vec (alloc.vec.Vec Std.Usize)) : Prop where
  ats : a'.val.length = n
  mets : c'.val.length = n
  rows : ∀ q < n, c'.val[q]!.val.length = E q
  on : ∀ q ∈ l, entry a' q = entry a q + 1
  off : ∀ q, q ∉ l → entry a' q = entry a q
  new : ∀ q ∈ l, cell c' q (entry a q) = m
  old : ∀ q e, (q ∈ l → e ≠ entry a q) → cell c' q e = cell c q e

theorem go_on_loop_spec (n : ℕ) (E : ℕ → ℕ) (m : Std.Usize) (rs a : alloc.vec.Vec Std.Usize)
    (c : alloc.vec.Vec (alloc.vec.Vec Std.Usize)) (ha : a.val.length = n) (hc : c.val.length = n)
    (hrow : ∀ q < n, c.val[q]!.val.length = E q) (hrs : ∀ q ∈ vals rs, q < n ∧ entry a q < E q)
    (honce : (vals rs).Nodup) :
    rime_graph.ranks.go_on_loop a c rs m 0#usize ⦃ a' c' => Moved n E m.val (vals rs) a c a' c' ⦄ := by
  have hlen : (vals rs).length = rs.val.length := List.length_map _
  unfold rime_graph.ranks.go_on_loop
  apply loop.spec_decr_nat (fun (x : alloc.vec.Vec Std.Usize × alloc.vec.Vec (alloc.vec.Vec Std.Usize) ×
      Std.Usize) => rs.val.length - x.2.2.val)
    (fun (x : alloc.vec.Vec Std.Usize × alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
      x.2.2.val ≤ rs.val.length ∧ Moved n E m.val ((vals rs).take x.2.2.val) a c x.1 x.2.1)
  · rintro ⟨a1, c1, i⟩ ⟨h1, h2⟩
    simp only at h1 h2
    unfold rime_graph.ranks.go_on_loop.body
    simp only
    by_cases hi : i.val < rs.val.length
    swap
    · rw [if_neg' (fun h => hi (vec_len_lt.mp h)), WP.spec_ok]
      have h3 : (vals rs).take i.val = vals rs := List.take_of_length_le (by omega)
      rw [h3] at h2
      exact h2
    rw [if_pos' (vec_len_lt.mpr hi)]
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hi) fun q hq => ?_
    have hqi : (vals rs)[i.val]'(by omega) = q.val := by rw [List.getElem_map, hq]
    obtain ⟨hqn, hqE⟩ := hrs q.val (by rw [← hqi]; exact List.getElem_mem _)
    have hstep : (vals rs).take (i.val + 1) = (vals rs).take i.val ++ [q.val] := by
      rw [take_succ_of_lt _ _ (by omega), hqi]
    have hfresh : q.val ∉ (vals rs).take i.val := by
      have h3 := honce.sublist (List.take_sublist (i.val + 1) _)
      rw [hstep] at h3
      exact fun h => (List.nodup_append.mp h3).2.2 _ h _ (List.mem_singleton.mpr rfl) rfl
    have hqa : q.val < a1.val.length := by rw [h2.ats]; exact hqn
    have hqc : q.val < c1.val.length := by rw [h2.mets]; exact hqn
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hqa) fun e he => ?_
    have hev : e.val = entry a q.val := by rw [entry_read hqa he, h2.off _ hfresh]
    step with alloc.vec.Vec.index_mut_usize_spec c1 q hqc as ⟨row, back, hrow1, hback⟩
    have hrowE : row.val.length = E q.val := by rw [row_len hqc hrow1]; exact h2.rows _ hqn
    have her : e.val < row.val.length := by omega
    step with alloc.vec.Vec.index_mut_usize_spec row e her as ⟨old1, back1, hold1, hback1⟩
    have hmax : e.val < Usize.max := lt_of_lt_of_le her row.slice.property
    refine WP.spec_bind (succ_spec _ hmax) fun e' he' => ?_
    step with alloc.vec.Vec.index_mut_usize_spec a1 q hqa as ⟨old2, back2, hold2, hback2⟩
    refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
    rw [WP.spec_ok]
    have hdecr : rs.val.length - j.val < rs.val.length - i.val := by omega
    refine ⟨by show j.val ≤ _; omega, ?_, hdecr⟩
    show Moved n E m.val ((vals rs).take j.val) a c (back2 e') (back (back1 m))
    rw [hback, hback1, hback2, hj, hstep]
    have hcell : ∀ p x, cell (c1.set q (row.set e m)) p x =
        if p = q.val then (if x = e.val then m.val else cell c1 q.val x) else cell c1 p x := by
      intro p x
      rw [cell_set _ _ _ hqc, entry_set _ _ _ her, cell_eq hqc, ← hrow1]
    have hsplit : ∀ {p : ℕ}, p ∈ (vals rs).take i.val ++ [q.val] → p ≠ q.val → p ∈ (vals rs).take i.val :=
      fun h h3 => (List.mem_append.mp h).resolve_right (fun h4 => h3 (List.mem_singleton.mp h4))
    constructor
    · rw [alloc.vec.Vec.set_val_eq, List.length_set]
      exact h2.ats
    · rw [alloc.vec.Vec.set_val_eq, List.length_set]
      exact h2.mets
    · intro p hp
      rw [alloc.vec.Vec.set_val_eq, set_get _ _ _ _ hqc]
      by_cases h3 : p = q.val
      · rw [if_pos' h3, alloc.vec.Vec.set_val_eq, List.length_set, h3]
        exact hrowE
      · rw [if_neg' h3]
        exact h2.rows p hp
    · intro p hp
      rw [entry_set _ _ _ hqa]
      by_cases h3 : p = q.val
      · rw [if_pos' h3, h3]
        omega
      · rw [if_neg' h3]
        exact h2.on p (hsplit hp h3)
    · intro p hp
      have h3 : p ≠ q.val := fun h => hp (List.mem_append_right _ (List.mem_singleton.mpr h))
      rw [entry_set _ _ _ hqa, if_neg' h3]
      exact h2.off p fun h => hp (List.mem_append_left _ h)
    · intro p hp
      rw [hcell]
      by_cases h3 : p = q.val
      · rw [if_pos' h3, if_pos' (by rw [h3, hev])]
      · rw [if_neg' h3]
        exact h2.new p (hsplit hp h3)
    · intro p x hx
      rw [hcell]
      by_cases h3 : p = q.val
      · have h4 : x ≠ e.val := by
          rw [hev, ← h3]
          exact hx (List.mem_append_right _ (List.mem_singleton.mpr h3))
        rw [if_pos' h3, if_neg' h4, ← h3]
        exact h2.old p x fun h => hx (List.mem_append_left _ h)
      · rw [if_neg' h3]
        exact h2.old p x fun h => hx (List.mem_append_left _ h)
  · refine ⟨Nat.zero_le _, ha, hc, hrow, ?_, fun _ _ => rfl, ?_, fun _ _ _ => rfl⟩
    · exact fun q hq => absurd hq List.not_mem_nil
    · exact fun q hq => absurd hq List.not_mem_nil

theorem go_on_spec {n : ℕ} {E : ℕ → ℕ} (st : rime_graph.ranks.State) (rs : alloc.vec.Vec Std.Usize)
    (ha : st.at.val.length = n) (hc : st.met.val.length = n) (hrow : ∀ q < n, st.met.val[q]!.val.length = E q)
    (hrs : ∀ q ∈ vals rs, q < n ∧ entry st.at q < E q) (honce : (vals rs).Nodup)
    (hroom : st.meetings.val.length < Usize.max) :
    rime_graph.ranks.go_on st rs ⦃ st' =>
      Moved n E (st.meetings.val.length + 1) (vals rs) st.at st.met st'.at st'.met ∧
        st'.meetings.val = st.meetings.val ++ [rs] ⦄ := by
  unfold rime_graph.ranks.go_on
  refine WP.spec_bind (succ_spec _ (by rw [alloc.vec.Vec.len_val]; exact hroom)) fun m hm => ?_
  rw [alloc.vec.Vec.len_val] at hm
  refine WP.spec_bind (go_on_loop_spec n E m rs st.at st.met ha hc hrow hrs honce) ?_
  rintro ⟨a, c⟩ h1
  refine WP.spec_bind (alloc.vec.Vec.push_spec st.meetings rs hroom) fun ms hms => ?_
  rw [WP.spec_ok]
  have h2 : Moved n E m.val (vals rs) st.at st.met a c := h1
  rw [hm] at h2
  exact ⟨h2, hms⟩

section Meeting

variable {S : List rime_graph.ranks.Schedule} {rk : rime_graph.ranks.Ranks} {st st' : rime_graph.ranks.State}

/-- An event's signature depends on the meetings of the rank's earlier events only. -/
theorem sig_congr (hR : Ready S rk) {m m' : ℕ → ℕ → ℕ} {r e : ℕ} (hr : r < S.length) (he : e < events S r)
    (h : ∀ k < e, m' r k = m r k) :
    levelOf (cell rk.loops) m' r e = levelOf (cell rk.loops) m r e ∧
      sigOf S (cell rk.loops) m' r e = sigOf S (cell rk.loops) m r e := by
  have hle : cell rk.loops r e ≤ e := (hR.through r hr).le e he.le
  have hsense := (hR.through r hr).sense e he
  have hlevel : levelOf (cell rk.loops) m' r e = levelOf (cell rk.loops) m r e := by
    unfold levelOf
    by_cases h1 : cell rk.loops r e = 0
    · rw [if_pos' h1, if_pos' h1]
    · rw [if_neg' h1, if_neg' h1, h _ (by omega)]
  refine ⟨hlevel, ?_⟩
  unfold Sense at hsense
  unfold sigOf
  cases hv : S[r]!.events.val[e]? with
  | none => rfl
  | some v =>
    rw [hv] at hsense
    rcases v with c | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _
    · simp only [hlevel]
    · simp only [hlevel]
    · simp only at hsense ⊢
      rw [h _ hsense.1, hlevel]
    · simp only at hsense ⊢
      rw [h _ hsense.1, hlevel]
    · simp only at hsense ⊢
      rw [h _ hsense.1, hlevel]
    · simp only at hsense ⊢
      rw [h _ hsense.1.1, h _ hsense.2.1, hlevel]
    · simp only at hsense ⊢
      rw [h _ hsense.1, hlevel]
    · simp only at hsense ⊢
      have hagain : againOf S (cell rk.loops) m' r e = againOf S (cell rk.loops) m r e := by
        unfold againOf
        cases hw : S[r]!.events.val[cell rk.loops r e - 1]? with
        | none => rfl
        | some w =>
          rcases w with c | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _
          · rfl
          · rfl
          · rfl
          · rfl
          · rfl
          · exact h _ (hsense.2 (.DynamicWhile l f g) g hw rfl).1
          · exact h _ (hsense.2 (.While f g) g hw rfl).1
          · rfl
      rw [hagain, hlevel]

/-- **One more meeting keeps `Met`**, where the ranks that go on are all that one of them needs, at events of one
signature. -/
theorem Met.go_on (hR : Ready S rk) (hM : Met S rk st) {r : ℕ} {rs : alloc.vec.Vec Std.Usize} (hr : r < S.length)
    (hneed : NeededBy S rk st r (vals rs))
    (hsig : ∀ q ∈ vals rs, entry st.at q < events S q ∧
      sigOf S (cell rk.loops) (cell st.met) r (entry st.at r) =
        sigOf S (cell rk.loops) (cell st.met) q (entry st.at q))
    (hmove : Moved S.length (events S) (st.meetings.val.length + 1) (vals rs) st.at st.met st'.at st'.met)
    (hmeet : st'.meetings.val = st.meetings.val ++ [rs]) :
    Met S rk st' ∧ total (entry st.at) S.length < total (entry st'.at) S.length := by
  -- an event that has happened either had before, or is one of those of this meeting
  have split : ∀ q, ∀ e < entry st'.at q, (e < entry st.at q ∧ cell st'.met q e = cell st.met q e) ∨
      (q ∈ vals rs ∧ e = entry st.at q ∧ cell st'.met q e = st.meetings.val.length + 1) := by
    intro q e he
    by_cases h1 : q ∈ vals rs
    · rw [hmove.on q h1] at he
      rcases Nat.lt_or_ge e (entry st.at q) with h2 | h2
      · exact .inl ⟨h2, hmove.old q e fun _ => h2.ne⟩
      · have h3 : e = entry st.at q := by omega
        exact .inr ⟨h1, h3, by rw [h3]; exact hmove.new q h1⟩
    · rw [hmove.off q h1] at he
      exact .inl ⟨he, hmove.old q e fun h2 => absurd h2 h1⟩
  have keep : ∀ q, ∀ e < entry st.at q, e < entry st'.at q ∧ cell st'.met q e = cell st.met q e := by
    intro q e he
    refine ⟨?_, hmove.old q e fun _ => he.ne⟩
    by_cases h1 : q ∈ vals rs
    · rw [hmove.on q h1]
      omega
    · rw [hmove.off q h1]
      exact he
  have new : ∀ q ∈ vals rs, entry st.at q < entry st'.at q ∧
      cell st'.met q (entry st.at q) = st.meetings.val.length + 1 := fun q hq =>
    ⟨by rw [hmove.on q hq]; exact Nat.lt_succ_self _, hmove.new q hq⟩
  have hlen : st'.meetings.val.length = st.meetings.val.length + 1 := by
    rw [hmeet, List.length_append]
    rfl
  -- signatures stay as they were
  have sigs : ∀ q < S.length, ∀ e ≤ entry st.at q, e < events S q →
      levelOf (cell rk.loops) (cell st'.met) q e = levelOf (cell rk.loops) (cell st.met) q e ∧
        sigOf S (cell rk.loops) (cell st'.met) q e = sigOf S (cell rk.loops) (cell st.met) q e :=
    fun q hq e he he' => sig_congr hR hq he' fun k hk => (keep q k (by omega)).2
  have hself := (hsig r hneed.self).1
  have hmore : total (entry st.at) S.length < total (entry st'.at) S.length :=
    total_lt _ (fun q _ => by
      by_cases h1 : q ∈ vals rs
      · exact (new q h1).1.le
      · exact (hmove.off q h1).ge) ⟨r, hr, (new r hneed.self).1⟩
  have hlevel : ∀ q < S.length, ∀ e ≤ entry st.at q, e < events S q →
      S[q]!.events.val[e]? = some .End →
        levelOf (cell rk.loops) (cell st.met) q e ≤ st.meetings.val.length := by
    intro q hq e he he' hend
    have hsense := (hR.through q hq).sense e he'
    have hle : cell rk.loops q e ≤ e := (hR.through q hq).le e he'.le
    unfold Sense at hsense
    rw [hend] at hsense
    have h1 : cell rk.loops q e ≠ 0 := hsense.1
    unfold levelOf
    rw [if_neg' h1]
    exact (hM.number q hq _ (by omega)).2
  have hget1 : ∀ k < st.meetings.val.length, st'.meetings.val[k]! = st.meetings.val[k]! := by
    intro k hk
    rw [getElem!_pos st'.meetings.val k (by omega), getElem!_pos st.meetings.val k hk]
    simp only [hmeet]
    exact List.getElem_append_left hk
  have hget2 : st'.meetings.val[st.meetings.val.length]! = rs := by
    rw [getElem!_pos st'.meetings.val _ (by omega)]
    simp only [hmeet]
    exact List.getElem_concat_length rfl _
  refine ⟨⟨hmove.ats, hmove.mets, hmove.rows, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, hmore⟩
  · -- here
    intro q hq
    by_cases h1 : q ∈ vals rs
    · rw [hmove.on q h1]
      exact (hsig q h1).1
    · rw [hmove.off q h1]
      exact hM.here q hq
  · -- number
    intro q hq e he
    rw [hlen]
    rcases split q e he with ⟨h1, h2⟩ | ⟨-, -, h2⟩
    · rw [h2]
      have h3 := hM.number q hq e h1
      omega
    · rw [h2]
      omega
  · -- rises
    intro q hq e e' h1 h2
    rcases split q e' h2 with ⟨h3, h4⟩ | ⟨-, h3, h4⟩
    · rw [h4, (keep q e (by omega)).2]
      exact hM.rises q hq e e' h1 h3
    · rw [h4, (keep q e (by omega)).2]
      have h5 := hM.number q hq e (by omega)
      omega
  · -- who
    intro k hk q
    rcases Nat.lt_or_ge k st.meetings.val.length with h1 | h1
    · rw [hget1 k h1, hM.who k h1]
      constructor
      · rintro ⟨h2, e, h3, h4⟩
        exact ⟨h2, e, (keep q e h3).1, by rw [(keep q e h3).2]; exact h4⟩
      · rintro ⟨h2, e, h3, h4⟩
        rcases split q e h3 with ⟨h5, h6⟩ | ⟨-, -, h6⟩
        · exact ⟨h2, e, h5, by rw [← h6]; exact h4⟩
        · omega
    · have h2 : k = st.meetings.val.length := by omega
      rw [h2, hget2]
      constructor
      · exact fun h3 => ⟨hneed.below q h3, _, (new q h3).1, (new q h3).2⟩
      · rintro ⟨h3, e, h4, h5⟩
        rcases split q e h4 with ⟨h6, h7⟩ | ⟨h6, -, -⟩
        · have h8 := hM.number q h3 e h6
          omega
        · exact h6
  · -- once
    intro k hk
    rcases Nat.lt_or_ge k st.meetings.val.length with h1 | h1
    · rw [hget1 k h1]
      exact hM.once k h1
    · rw [show k = st.meetings.val.length by omega, hget2]
      exact hneed.once
  · -- same
    intro p hp q hq e he e' he' h1
    rcases split p e he with ⟨h2, h3⟩ | ⟨h2, h4, h3⟩ <;> rcases split q e' he' with ⟨h5, h6⟩ | ⟨h5, h7, h6⟩
    · have h8 := hM.here p hp
      have h9 := hM.here q hq
      rw [(sigs p hp e h2.le (by omega)).2, (sigs q hq e' h5.le (by omega)).2]
      exact hM.same p hp q hq e h2 e' h5 (by rw [← h3, ← h6]; exact h1)
    · have h8 := hM.number p hp e h2
      omega
    · have h8 := hM.number q hq e' h5
      omega
    · subst h4 h7
      obtain ⟨h8, h9⟩ := hsig p h2
      obtain ⟨h10, h11⟩ := hsig q h5
      rw [(sigs p hp _ (le_refl _) h8).2, (sigs q hq _ (le_refl _) h10).2, ← h9, h11]
  · -- all
    intro p hp e he c hc q hq
    rcases split p e he with ⟨h2, h3⟩ | ⟨h2, h4, h3⟩
    · obtain ⟨h5, e', h6, h7⟩ := hM.all p hp e h2 c hc q hq
      exact ⟨h5, e', (keep q e' h6).1, by rw [(keep q e' h6).2, h3]; exact h7⟩
    · subst h4
      have h5 := (hsig p h2).2
      have h6 : q ∈ vals rs := by
        unfold sigOf at h5
        rw [hc] at h5
        cases hv : S[r]!.events.val[entry st.at r]? with
        | none =>
          rw [hv] at h5
          cases h5
        | some v =>
          rw [hv] at h5
          rcases v with c' | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _ <;>
            try cases Option.some.inj h5
          have h7 := Option.some.inj h5
          injection h7 with h8 h9
          exact hneed.group c' hv q (by rw [h8]; exact hq)
      exact ⟨hneed.below q h6, _, (new q h6).1, by rw [(new q h6).2, h3]⟩
  · -- ended
    intro p hp e he hend q hq b hb h1
    rcases split p e he with ⟨h2, h3⟩ | ⟨h2, h4, h3⟩
    · have h4 := hM.here p hp
      rw [(sigs p hp e h2.le (by omega)).1] at h1
      have h5 := hlevel p hp e h2.le (by omega) hend
      rcases split q b hb with ⟨h6, h7⟩ | ⟨-, -, h7⟩
      · obtain ⟨e', h8, h9⟩ := hM.ended p hp e h2 hend q hq b h6 (by rw [← h7]; exact h1)
        exact ⟨e', (keep q e' h8).1, by rw [(keep q e' h8).2, h3]; exact h9⟩
      · omega
    · subst h4
      obtain ⟨h4, h5⟩ := hsig p h2
      rw [(sigs p hp _ (le_refl _) h4).1] at h1
      have h6 := hlevel p hp _ (le_refl _) h4 hend
      rcases split q b hb with ⟨h7, h8⟩ | ⟨-, -, h8⟩
      swap
      · omega
      have h9 : q ∈ vals rs := by
        unfold sigOf at h5
        rw [hend] at h5
        cases hv : S[r]!.events.val[entry st.at r]? with
        | none =>
          rw [hv] at h5
          cases h5
        | some v =>
          rw [hv] at h5
          rcases v with c' | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _ <;>
            try cases Option.some.inj h5
          have h10 := Option.some.inj h5
          injection h10 with h11 h12
          exact hneed.began hv q hq b h7 (by rw [← h8, h12]; exact h1)
      exact ⟨_, (new q h9).1, by rw [(new q h9).2, h3]⟩
  · -- few
    rw [hlen]
    have h1 := hM.few
    omega

end Meeting

/-! ## The whole check -/

section Whole

variable {S : Slice rime_graph.ranks.Schedule} {rk : rime_graph.ranks.Ranks} {st : rime_graph.ranks.State}

theorem Met.total_le (hM : Met S.val rk st) :
    total (entry st.at) S.val.length ≤ total (events S.val) S.val.length :=
  Rime.Graph.Ranks.total_le _ hM.here

theorem goes_on_spec (hfit : total (events S.val) S.val.length < Usize.max) (hR : Ready S.val rk)
    (hM : Met S.val rk st) (r : Std.Usize) (hr : r.val < S.val.length) :
    rime_graph.ranks.goes_on S rk st r ⦃ b st' => Met S.val rk st' ∧
      total (entry st.at) S.val.length ≤ total (entry st'.at) S.val.length ∧
        (b = true → total (entry st.at) S.val.length < total (entry st'.at) S.val.length) ⦄ := by
  unfold rime_graph.ranks.goes_on
  have hra : r.val < st.at.val.length := by rw [hM.ats]; exact hr
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hra) fun e he => ?_
  have hev := entry_read hra he
  refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
  have hsv : events S.val r.val = s.events.val.length := by
    rw [events, getElem!_pos S.val r.val hr, hs]
  by_cases h : e.val < s.events.val.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact Nat.not_lt.mp h)),
      WP.spec_ok]
    exact ⟨hM, le_refl _, fun h1 => absurd h1 Bool.false_ne_true⟩
  rw [if_neg' (fun h1 => by
    have h2 := (UScalar.le_equiv _ _).mp h1
    rw [alloc.vec.Vec.len_val] at h2
    exact absurd h (Nat.not_lt.mpr h2))]
  have hat : entry st.at r.val < events S.val r.val := by omega
  refine WP.spec_bind (needed_spec hR hM r hr hat) fun l hl => ?_
  have hdl : dims (alloc.vec.Vec.deref l) = vals l := by rw [dims, deref_val]
  refine WP.spec_bind (missing_spec hR hM r (alloc.vec.Vec.deref l) hr hat
    (by rw [hdl]; exact hl.below)) fun o ho => ?_
  rw [hdl] at ho
  cases o with
  | some x =>
    simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte, WP.spec_ok]
    exact ⟨hM, le_refl _, fun h1 => absurd h1 Bool.false_ne_true⟩
  | none =>
    simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
    have hsig := ho.2 rfl
    have hroom : st.meetings.val.length < Usize.max := by
      have h1 := hM.few
      have h2 := hM.total_le
      omega
    refine WP.spec_bind (go_on_spec (E := events S.val) st l hM.ats hM.mets hM.rows
      (fun q hq => ⟨hl.below q hq, (hsig q hq).1⟩) hl.once hroom) ?_
    rintro st' ⟨h1, h2⟩
    rw [WP.spec_ok]
    obtain ⟨h3, h4⟩ := hM.go_on hR hr hl hsig h1 h2
    exact ⟨h3, h4.le, fun _ => h4⟩

theorem pass_spec (hfit : total (events S.val) S.val.length < Usize.max) (hR : Ready S.val rk)
    (hM : Met S.val rk st) :
    rime_graph.ranks.pass S rk st ⦃ b st' => Met S.val rk st' ∧
      (b = true → total (entry st.at) S.val.length < total (entry st'.at) S.val.length) ⦄ := by
  unfold rime_graph.ranks.pass rime_graph.ranks.pass_loop
  apply loop.spec_decr_nat (fun (x : rime_graph.ranks.State × Bool × Std.Usize) => S.val.length - x.2.2.val)
    (fun (x : rime_graph.ranks.State × Bool × Std.Usize) => Met S.val rk x.1 ∧
      total (entry st.at) S.val.length ≤ total (entry x.1.at) S.val.length ∧
        (x.2.1 = true → total (entry st.at) S.val.length < total (entry x.1.at) S.val.length))
  · rintro ⟨s, moved, r⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold rime_graph.ranks.pass_loop.body
    simp only
    by_cases hr : r.val < S.val.length
    swap
    · rw [if_neg' (fun h => hr (len_lt.mp h)), WP.spec_ok]
      exact ⟨h1, h3⟩
    rw [if_pos' (len_lt.mpr hr)]
    refine WP.spec_bind (goes_on_spec hfit hR h1 r hr) ?_
    rintro ⟨b, s'⟩ ⟨h4, h5, h6⟩
    refine WP.spec_bind (Pₘ := fun m : Bool => m = (b || moved)) ?_ fun m hm => ?_
    · cases b <;> simp [WP.spec_ok]
    refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
    rw [WP.spec_ok]
    have hdecr : S.val.length - j.val < S.val.length - r.val := by omega
    refine ⟨⟨h4, le_trans h2 h5, fun h7 => ?_⟩, hdecr⟩
    have h8 : (b || moved) = true := by rw [← hm]; exact h7
    rcases Bool.or_eq_true_iff.mp h8 with h9 | h9
    · exact lt_of_le_of_lt h2 (h6 h9)
    · exact lt_of_lt_of_le (h3 h9) h5
  · exact ⟨hM, le_refl _, fun h => absurd h Bool.false_ne_true⟩

theorem finished_spec (hR : Ready S.val rk) (hM : Met S.val rk st) :
    rime_graph.ranks.finished S rk st ⦃ o => o = .Ok () →
      ∀ r < S.val.length, entry st.at r = events S.val r ⦄ := by
  unfold rime_graph.ranks.finished rime_graph.ranks.finished_loop
  refine WP.spec_mono (scan_if S.val.length (fun r => entry st.at r = events S.val r) (· = .Ok ()) ?_ ?_)
    fun o ho => ho
  · intro r hr
    unfold rime_graph.ranks.finished_loop.body
    rw [if_pos' (len_lt.mpr hr)]
    have hra : r.val < st.at.val.length := by rw [hM.ats]; exact hr
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hra) fun e he => ?_
    have hev := entry_read hra he
    refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
    have hsv : events S.val r.val = s.events.val.length := by
      rw [events, getElem!_pos S.val r.val hr, hs]
    have hhere := hM.here _ hr
    by_cases h : e.val < s.events.val.length
    swap
    · rw [if_neg' (fun h1 => h (vec_len_lt.mp h1))]
      exact next_if _ (by scalar_tac) (by omega)
    rw [if_pos' (vec_len_lt.mpr h)]
    have hat : entry st.at r.val < events S.val r.val := by omega
    refine WP.spec_bind (needed_spec hR hM r hr hat) fun l hl => ?_
    have hdl : dims (alloc.vec.Vec.deref l) = vals l := by rw [dims, deref_val]
    refine WP.spec_bind (missing_spec hR hM r (alloc.vec.Vec.deref l) hr hat
      (by rw [hdl]; exact hl.below)) fun o ho => ?_
    simp only [lift, bind_ok]
    have hother : (core.option.Option.unwrap_or o r).val < st.at.val.length := by
      rw [hM.ats]
      cases o with
      | none => exact hr
      | some x => exact ho.1 x rfl
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hother) fun e' _ => ?_
    rw [WP.spec_ok]
    exact fun h1 => by cases h1
  · intro r hr
    unfold rime_graph.ranks.finished_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]
    trivial

/-- What `agree` keeps count of fits a `usize`, and each list it fills is one allocation Rust allows: at most
`isize::MAX` bytes at the target's sizes (`ArrayFits`), past which `Vec` panics. Aeneas's `Vec` has no such limit,
so Lean would not notice a list left out. -/
structure RanksFit (S : List rime_graph.ranks.Schedule) : Prop where
  events : total (events S) S.length < Usize.max
  groups : total (groups S) S.length < Usize.max
  /-- The numbers of a rank's events, of its groups, and the ranks of a meeting, with the room a list may have
  doubled to, from 4. -/
  numbers : ArrayFits Std.Usize (2 * (total (Rime.Graph.Ranks.events S) S.length +
    total (Rime.Graph.Ranks.groups S) S.length + S.length) + 4)
  /-- The lists of those, one for a rank or a meeting, or for the marks of a rank. -/
  lists : ArrayFits (alloc.vec.Vec Std.Usize) (2 * (total (Rime.Graph.Ranks.events S) S.length + S.length) + 4) ∧
    ArrayFits (alloc.vec.Vec Bool) (2 * S.length + 4)
  /-- Whether each rank is marked. -/
  marks : ArrayFits Bool S.length
  /-- Where each group was first seen. -/
  places : ArrayFits rime_graph.ranks.Place (2 * total (Rime.Graph.Ranks.groups S) S.length + 4)

/-- **`agree` numbers all events of all ranks where it says `Ok`**, and it panics on no schedules. -/
theorem agree_spec (S : Slice rime_graph.ranks.Schedule) (hfit : RanksFit S.val) :
    rime_graph.ranks.agree S ⦃ o => o = .Ok () → ∃ rk st, Ready S.val rk ∧ Met S.val rk st ∧
      ∀ r < S.val.length, entry st.at r = events S.val r ⦄ := by
  unfold rime_graph.ranks.agree rime_graph.ranks.agree_loop0
  apply loop.spec_decr_nat (fun (x : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
      S.val.length - x.2.val)
    (fun (x : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) => x.2.val ≤ S.val.length ∧
      x.1.val.length = x.2.val ∧ ∀ r < x.2.val,
        (∀ g ∈ S.val[r]!.groups.val, GroupOk S.val.length r (g.ranks.val.map (·.val))) ∧
          x.1.val[r]!.val.length = events S.val r ∧ Through S.val[r]! (cell x.1 r) (events S.val r) ∧
            cell x.1 r (events S.val r) = 0)
  · rintro ⟨ls, r⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold rime_graph.ranks.agree_loop0.body
    simp only
    by_cases hr : r.val < S.val.length
    · rw [if_pos' (len_lt.mpr hr)]
      refine WP.spec_bind (loops_of_spec S r hr) fun o ho => ?_
      cases o with
      | Err x =>
        rw [branch_err]
        simp only [bind_ok]
        rw [from_residual_err]
        simp only [bind_ok, WP.spec_ok]
        exact fun h => by cases h
      | Ok v =>
        rw [branch_ok]
        simp only [bind_ok]
        obtain ⟨h4, h5, h6⟩ := ho v rfl
        have hsv : S.val[r.val]! = S.val[r.val] := getElem!_pos S.val r.val hr
        have hroom : ls.val.length < Usize.max := by scalar_tac
        refine WP.spec_bind (alloc.vec.Vec.push_spec ls v hroom) fun ls' hls => ?_
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
        rw [WP.spec_ok]
        have hdecr : S.val.length - j.val < S.val.length - r.val := by omega
        have hlen : ls'.val.length = r.val + 1 := by
          rw [hls, List.length_append, h2]
          rfl
        refine ⟨⟨by show j.val ≤ _; omega, by show ls'.val.length = j.val; omega, ?_⟩, hdecr⟩
        intro q hq
        have hq' : q < r.val + 1 := by rw [← hj]; exact hq
        show _ ∧ ls'.val[q]!.val.length = _ ∧ Through _ (cell ls' q) _ ∧ cell ls' q _ = 0
        rcases Nat.lt_or_ge q r.val with h7 | h7
        · have h8 : ls'.val[q]? = ls.val[q]? := by
            rw [hls, List.getElem?_append_left (by omega)]
          have h9 : cell ls' q = cell ls q := by
            funext e
            unfold cell
            rw [h8]
          rw [h9, rows_get, h8, ← rows_get]
          exact h3 q h7
        · have h8 : q = r.val := by omega
          subst h8
          have h9 : ls'.val[r.val]? = some v := by
            rw [hls, ← h2]
            simp
          have h10 : cell ls' r.val = loopAt v 0 := by
            funext e
            unfold cell
            rw [h9]
            rfl
          rw [h10, rows_get, h9, events, hsv]
          exact ⟨h4, h5, h6, loopAt_len v 0 h5.le⟩
    · rw [if_neg' (fun h => hr (len_lt.mp h))]
      have hrn : r.val = S.val.length := by omega
      rw [hrn] at h2 h3
      refine WP.spec_bind (numbered_spec S hfit.groups) ?_
      rintro gs ⟨h4, h5, h6⟩
      have hR : Ready S.val ⟨ls, gs⟩ :=
        ⟨h2, fun q hq => (h3 q hq).2.1, fun q hq => (h3 q hq).2.2.1, fun q hq => (h3 q hq).2.2.2,
          fun q hq => (h3 q hq).1, h4, h5, h6⟩
      refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneUsize 0#usize _ rfl) ?_
      rintro a0 ⟨ha0, -⟩
      rw [Slice.len_val] at ha0
      -- no event has happened yet
      refine WP.spec_bind (Pₘ := fun ms : alloc.vec.Vec (alloc.vec.Vec Std.Usize) =>
        ms.val.length = S.val.length ∧ ∀ q < S.val.length, ms.val[q]!.val.length = events S.val q) ?_ ?_
      · unfold rime_graph.ranks.agree_loop0_loop0
        apply loop.spec_decr_nat (fun (x : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
            S.val.length - x.2.val)
          (fun (x : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) => x.2.val ≤ S.val.length ∧
            x.1.val.length = x.2.val ∧ ∀ q < x.2.val, x.1.val[q]!.val.length = events S.val q)
        · rintro ⟨ms, i⟩ ⟨h7, h8, h9⟩
          simp only at h7 h8 h9
          unfold rime_graph.ranks.agree_loop0_loop0.body
          simp only
          by_cases hi : i.val < S.val.length
          swap
          · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
            exact ⟨by omega, fun q hq => h9 q (by omega)⟩
          rw [if_pos' (len_lt.mpr hi)]
          refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun s hs => ?_
          refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneUsize 0#usize _ rfl) ?_
          rintro row ⟨hrow, -⟩
          rw [alloc.vec.Vec.len_val] at hrow
          have hroom : ms.val.length < Usize.max := by scalar_tac
          refine WP.spec_bind (alloc.vec.Vec.push_spec ms row hroom) fun ms' hms => ?_
          refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
          rw [WP.spec_ok]
          have hdecr : S.val.length - j.val < S.val.length - i.val := by omega
          refine ⟨⟨by show j.val ≤ _; omega, ?_, ?_⟩, hdecr⟩
          · show ms'.val.length = j.val
            rw [hms, List.length_append, h8, hj]
            rfl
          · intro q hq
            have hq' : q < i.val + 1 := by rw [← hj]; exact hq
            show ms'.val[q]!.val.length = _
            rw [rows_get, hms]
            rcases Nat.lt_or_ge q i.val with h10 | h10
            · rw [List.getElem?_append_left (by omega), ← rows_get]
              exact h9 q h10
            · have h11 : q = i.val := by omega
              rw [h11, events, getElem!_pos S.val i.val hi, ← hs, ← h8]
              simp [hrow]
        · exact ⟨Nat.zero_le _, rfl, fun q hq => absurd hq (Nat.not_lt_zero _)⟩
      rintro ms ⟨h7, h8⟩
      have hzero : ∀ q, entry a0 q = 0 := by
        intro q
        rcases Nat.lt_or_ge q a0.val.length with h9 | h9
        · rw [entry_eq h9]
          simp only [ha0, List.getElem_replicate]
          rfl
        · exact entry_out h9
      have hM : Met S.val ⟨ls, gs⟩ ⟨a0, ms, alloc.vec.Vec.new _⟩ := by
        have hnone : ∀ {q e : ℕ}, ¬ e < entry a0 q := fun {q e} h => by
          rw [hzero] at h
          exact absurd h (Nat.not_lt_zero _)
        exact ⟨by show a0.val.length = _; rw [ha0, List.length_replicate], h7, h8,
          fun q _ => by show entry a0 q ≤ _; rw [hzero]; exact Nat.zero_le _,
          fun q _ e h => absurd h hnone, fun q _ e e' _ h => absurd h hnone,
          fun k hk => absurd hk (Nat.not_lt_zero _), fun k hk => absurd hk (Nat.not_lt_zero _),
          fun p _ q _ e h => absurd h hnone, fun p _ e h => absurd h hnone,
          fun p _ e h => absurd h hnone, Nat.zero_le _⟩
      -- the ranks go on until none can
      refine WP.spec_bind (Pₘ := fun st => Met S.val ⟨ls, gs⟩ st) ?_ fun st hst => ?_
      · unfold rime_graph.ranks.agree_loop0_loop1
        apply loop.spec_decr_nat (fun (x : rime_graph.ranks.State) =>
            total (events S.val) S.val.length - total (entry x.at) S.val.length)
          (fun (x : rime_graph.ranks.State) => Met S.val ⟨ls, gs⟩ x)
        · intro st hst
          unfold rime_graph.ranks.agree_loop0_loop1.body
          refine WP.spec_bind (pass_spec hfit.events hR hst) ?_
          rintro ⟨b, st'⟩ ⟨h9, h10⟩
          show WP.spec (if b = true then ok (ControlFlow.cont st') else ok (ControlFlow.done st')) _
          cases b with
          | true =>
            rw [if_pos' rfl, WP.spec_ok]
            have h11 := h10 rfl
            have h12 := h9.total_le
            exact ⟨h9, by omega⟩
          | false =>
            rw [if_neg' Bool.false_ne_true, WP.spec_ok]
            exact h9
        · exact hM
      refine WP.spec_bind (finished_spec hR hst) fun o ho => ?_
      rw [WP.spec_ok]
      exact fun h => ⟨_, st, hR, hst, ho h⟩
  · exact ⟨Nat.zero_le _, rfl, fun q hq => absurd hq (Nat.not_lt_zero _)⟩

end Whole

/-! ## What it means -/

section Meaning

variable {S : List rime_graph.ranks.Schedule} {rk : rime_graph.ranks.Ranks} {st : rime_graph.ranks.State}

def Sig.level : Sig → ℕ
  | .collective _ l | .count _ l | .if_ _ l | .case_ _ _ l
  | .dynamicCount _ l | .dynamicWhile _ _ l | .while_ _ l | .stop _ l => l

theorem sig_level (N m : ℕ → ℕ → ℕ) {r e : ℕ} {s : Sig} (h : sigOf S N m r e = some s) :
    s.level = levelOf N m r e := by
  unfold sigOf at h
  cases hv : S[r]!.events.val[e]? with
  | none =>
    rw [hv] at h
    cases h
  | some v =>
    rw [hv] at h
    rcases v with c | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _ <;> (cases h; rfl)

/-- The loop an event is in. -/
def insideOf (rk : rime_graph.ranks.Ranks) (r e : ℕ) : Option ℕ := placeOf (cell rk.loops r e)

/-- The meeting an event is of; after a rank's last, one past them all. -/
def meetingOf (S : List rime_graph.ranks.Schedule) (st : rime_graph.ranks.State) (r e : ℕ) : ℕ :=
  if e < events S r then cell st.met r e else st.meetings.val.length + 1

theorem event_get {r e : ℕ} (hr : r < S.length) {v : Event What} (h : (scheduleOf S r)[e]? = some v) :
    e < events S r ∧ ∃ w, S[r]!.events.val[e]? = some w ∧ eventOf S[r]! w = v := by
  rw [scheduleOf_get hr, eventsOf_get] at h
  obtain ⟨w, h1, h2⟩ := Option.map_eq_some_iff.mp h
  have h3 : e < S[r]!.events.val.length :=
    (List.getElem?_eq_some_iff.mp h1).1
  exact ⟨h3, w, h1, h2⟩

theorem get_event {r e : ℕ} (hr : r < S.length) {w : rime_graph.ranks.Event}
    (h : S[r]!.events.val[e]? = some w) : (scheduleOf S r)[e]? = some (eventOf S[r]! w) := by
  rw [scheduleOf_get hr, eventsOf_get, h]
  rfl

theorem scheduleOf_length {r : ℕ} (hr : r < S.length) : (scheduleOf S r).length = events S r := by
  rw [scheduleOf_get hr, eventsOf_length]

theorem placeOf_some {x b : ℕ} (h : placeOf x = some b) : x = b + 1 := by
  cases x with
  | zero => cases h
  | succ x =>
    cases h
    rfl

theorem Ready.nested (hR : Ready S rk) {r : ℕ} (hr : r < S.length) :
    WellNested AllReduces (scheduleOf S r) (insideOf rk r) := by
  rw [scheduleOf_get hr]
  exact (hR.through r hr).nested (hR.ends r hr)

/-- Where all events have happened, `Met` is a numbering of the kind that `never_stuck` asks for. -/
theorem Met.meetings_of (hR : Ready S rk) (hM : Met S rk st) (hall : ∀ r < S.length, entry st.at r = events S r) :
    Meetings What.ranks S.length (scheduleOf S) (insideOf rk) (meetingOf S st) := by
  have hnum : ∀ {r e : ℕ}, e < events S r → meetingOf S st r e = cell st.met r e := fun h => if_pos' h
  -- events of one meeting are of one signature
  have hsame : ∀ r < S.length, ∀ q < S.length, ∀ e < (scheduleOf S r).length, ∀ e' < (scheduleOf S q).length,
      meetingOf S st r e = meetingOf S st q e' → e < events S r ∧ e' < events S q ∧
        cell st.met r e = cell st.met q e' ∧
          sigOf S (cell rk.loops) (cell st.met) r e = sigOf S (cell rk.loops) (cell st.met) q e' := by
    intro r hr q hq e he e' he' h
    rw [scheduleOf_length hr] at he
    rw [scheduleOf_length hq] at he'
    rw [hnum he, hnum he'] at h
    exact ⟨he, he', h, hM.same r hr q hq e (by rw [hall r hr]; exact he) e' (by rw [hall q hq]; exact he') h⟩
  have hlevels : ∀ {r q e e' : ℕ}, e < events S r →
      sigOf S (cell rk.loops) (cell st.met) r e = sigOf S (cell rk.loops) (cell st.met) q e' →
        levelOf (cell rk.loops) (cell st.met) r e = levelOf (cell rk.loops) (cell st.met) q e' := by
    intro r q e e' he h
    cases hs : sigOf S (cell rk.loops) (cell st.met) r e with
    | none =>
      unfold sigOf at hs
      rw [List.getElem?_eq_getElem he] at hs
      generalize S[r]!.events.val[e] = w at hs
      rcases w with c | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _ <;> cases hs
    | some s => rw [← sig_level _ _ hs, ← sig_level _ _ (h.symm.trans hs)]
  have hloop : ∀ {r e : ℕ}, r < S.length → e < events S r → cell rk.loops r e ≤ e := fun hr he =>
    (hR.through _ hr).le _ he.le
  have hpos : ∀ {r e : ℕ}, r < S.length → e < events S r → cell rk.loops r e ≠ 0 →
      1 ≤ levelOf (cell rk.loops) (cell st.met) r e := by
    intro r e hr he h
    have h1 := hloop hr he
    unfold levelOf
    rw [if_neg' h]
    exact (hM.number r hr _ (by rw [hall r hr]; omega)).1
  constructor
  · -- rises
    intro r hr e e' h1 h2
    rw [scheduleOf_length hr] at h2
    have h3 : e < events S r := by omega
    rw [hnum h3]
    rcases Nat.lt_or_ge e' (events S r) with h4 | h4
    · rw [hnum h4]
      exact hM.rises r hr e e' h1 (by rw [hall r hr]; exact h4)
    · unfold meetingOf
      rw [if_neg' (by omega)]
      have h5 := hM.number r hr e (by rw [hall r hr]; exact h3)
      omega
  · -- mine
    intro r hr e d h
    obtain ⟨h1, w, h2, h3⟩ := event_get hr h
    cases w with
    | Begin t => cases h3
    | End => cases h3
    | Collective c =>
      cases h3
      have hsense := (hR.through r hr).sense e h1
      unfold Sense at hsense
      rw [h2] at hsense
      show r ∈ (groupOf S[r]! c.group.val).2
      rw [groupOf_eq hsense.1]
      exact (hR.group r hr _ (List.getElem_mem _)).2.2
  · -- all
    intro r hr e d h q hq
    obtain ⟨h1, w, h2, h3⟩ := event_get hr h
    cases w with
    | Begin t => cases h3
    | End => cases h3
    | Collective c =>
      cases h3
      obtain ⟨h4, e', h5, h6⟩ := hM.all r hr e (by rw [hall r hr]; exact h1) c h2 q hq
      rw [hall q h4] at h5
      exact ⟨h4, e', by rw [scheduleOf_length h4]; exact h5, by rw [hnum h5, hnum h1]; exact h6⟩
  · -- collective
    intro r hr q hq e he e' he' h d hd
    obtain ⟨h1, h2, -, h3⟩ := hsame r hr q hq e he e' he' h
    obtain ⟨-, w, h4, h5⟩ := event_get hr hd
    cases w with
    | Begin t => cases h5
    | End => cases h5
    | Collective c =>
      cases h5
      have h6 : S[q]!.events.val[e']? = some S[q]!.events.val[e'] := List.getElem?_eq_getElem h2
      rw [get_event hq h6]
      unfold sigOf at h3
      rw [h4, h6] at h3
      generalize S[q]!.events.val[e'] = w' at h3 ⊢
      rcases w' with c' | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _ <;>
        try cases Option.some.inj h3
      have h7 := Option.some.inj h3
      injection h7 with h8 h9
      show some (Event.collective (whatOf S[q]! c')) = _
      rw [← h8]
  · -- start
    intro r hr q hq e he e' he' h t ht
    obtain ⟨h1, h2, h0, h3⟩ := hsame r hr q hq e he e' he' h
    obtain ⟨-, w, h4, h5⟩ := event_get hr ht
    have h6 : S[q]!.events.val[e']? = some S[q]!.events.val[e'] := List.getElem?_eq_getElem h2
    cases w with
    | Collective c => cases h5
    | End => cases h5
    | Begin u =>
      cases h5
      have h7 := h3
      unfold sigOf at h7
      rw [h4, h6] at h7
      rw [get_event hq h6]
      cases u with
      | Count n =>
        generalize S[q]!.events.val[e'] = w' at h7 ⊢
        rcases w' with c' | (k | f | ⟨f, a⟩ | l | ⟨l, f, g⟩ | ⟨f, g⟩) | _ <;>
          try cases Option.some.inj h7
        injection Option.some.inj h7 with h8 h9
        exact ⟨_, rfl, h8⟩
      | If f =>
        generalize hw : S[q]!.events.val[e'] = w' at h6 h7 ⊢
        rcases w' with c' | (k | f' | ⟨f', a'⟩ | l' | ⟨l', f', g'⟩ | ⟨f', g'⟩) | _ <;>
          try cases Option.some.inj h7
        injection Option.some.inj h7 with h8 h9
        have hbr := (hR.through r hr).sense e h1
        have hbq := (hR.through q hq).sense e' h2
        unfold Sense at hbr hbq
        rw [h4] at hbr
        rw [h6] at hbq
        have h28 := hbr.1
        have h29 := hbq.1
        refine ⟨_, rfl, ?_⟩
        show meetingOf S st r f.val = meetingOf S st q f'.val
        rw [hnum (by omega), hnum (by omega)]
        exact h8
      | Case f a =>
        generalize hw : S[q]!.events.val[e'] = w' at h6 h7 ⊢
        rcases w' with c' | (k | f' | ⟨f', a'⟩ | l' | ⟨l', f', g'⟩ | ⟨f', g'⟩) | _ <;>
          try cases Option.some.inj h7
        injection Option.some.inj h7 with h8 h9 h10
        have hbr := (hR.through r hr).sense e h1
        have hbq := (hR.through q hq).sense e' h2
        unfold Sense at hbr hbq
        rw [h4] at hbr
        rw [h6] at hbq
        have h28 := hbr.1
        have h29 := hbq.1
        refine ⟨_, rfl, h9, ?_⟩
        show meetingOf S st r f.val = meetingOf S st q f'.val
        rw [hnum (by omega), hnum (by omega)]
        exact h8
      | DynamicCount l =>
        generalize hw : S[q]!.events.val[e'] = w' at h6 h7 ⊢
        rcases w' with c' | (k | f' | ⟨f', a'⟩ | l' | ⟨l', f', g'⟩ | ⟨f', g'⟩) | _ <;>
          try cases Option.some.inj h7
        injection Option.some.inj h7 with h8 h9
        have hbr := (hR.through r hr).sense e h1
        have hbq := (hR.through q hq).sense e' h2
        unfold Sense at hbr hbq
        rw [h4] at hbr
        rw [h6] at hbq
        have h28 := hbr.1
        have h29 := hbq.1
        refine ⟨_, rfl, ?_⟩
        show meetingOf S st r l.val = meetingOf S st q l'.val
        rw [hnum (by omega), hnum (by omega)]
        exact h8
      | DynamicWhile l f g =>
        generalize hw : S[q]!.events.val[e'] = w' at h6 h7 ⊢
        rcases w' with c' | (k | f' | ⟨f', a'⟩ | l' | ⟨l', f', g'⟩ | ⟨f', g'⟩) | _ <;>
          try cases Option.some.inj h7
        injection Option.some.inj h7 with h8l h8 h9
        refine ⟨_, rfl, ?_⟩
        have hbr := (hR.through r hr).sense e h1
        have hbq := (hR.through q hq).sense e' h2
        unfold Sense at hbr hbq
        rw [h4] at hbr
        rw [h6] at hbq
        obtain ⟨x, -, h10, h11⟩ := (hR.nested hr).past (get_event hr h4)
        obtain ⟨h12, w, h13, h14⟩ := event_get hr h10
        cases w with
        | Collective c => cases h14
        | Begin u => cases h14
        | End =>
        have h15 : cell rk.loops r x = e + 1 := placeOf_some h11
        have hlx : levelOf (cell rk.loops) (cell st.met) r x = cell st.met r e := by
          unfold levelOf
          rw [h15, if_neg' (Nat.succ_ne_zero e), Nat.add_sub_cancel]
        obtain ⟨y, h16, h17⟩ := hM.ended r hr x (by rw [hall r hr]; exact h12) h13 q hq e'
          (by rw [hall q hq]; exact h2) (by rw [hlx]; exact h0.symm)
        have h18 : y < events S q := by rw [← hall q hq]; exact h16
        have h19 := hM.same r hr q hq x (by rw [hall r hr]; exact h12) y h16 h17.symm
        have h20 := hlevels h12 h19
        rw [hlx] at h20
        have h21 : S[q]!.events.val[y]? = some S[q]!.events.val[y] := List.getElem?_eq_getElem h18
        unfold sigOf at h19
        rw [h13, h21] at h19
        generalize S[q]!.events.val[y] = w2 at h19 h21
        rcases w2 with c' | (k | f2 | ⟨f2, a2⟩ | l2 | ⟨l2, f2, g2⟩ | ⟨f2, g2⟩) | _ <;>
          try cases Option.some.inj h19
        injection Option.some.inj h19 with h22 h23
        have hsx := (hR.through r hr).sense x h12
        have hsy := (hR.through q hq).sense y h18
        unfold Sense at hsx hsy
        rw [h13] at hsx
        rw [h21] at hsy
        have hly := hloop hq h18
        have h24 : cell rk.loops q y - 1 = e' := by
          unfold levelOf at h20
          rw [if_neg' hsy.1, h0] at h20
          rcases Nat.lt_trichotomy (cell rk.loops q y - 1) e' with h25 | h25 | h25
          · have h26 := hM.rises q hq _ _ h25 (by rw [hall q hq]; exact h2)
            omega
          · exact h25
          · have h26 := hM.rises q hq _ _ h25 (by rw [hall q hq]; have h27 := hsy.1; omega)
            omega
        have h25 : cell rk.loops r x - 1 = e := by omega
        have h26 := (hsx.2 (.DynamicWhile l f g) g (by rw [h25]; exact h4) rfl).1
        have h27 := (hsy.2 (.DynamicWhile l' f' g') g' (by rw [h24]; exact h6) rfl).1
        unfold againOf at h22
        rw [h25, h24, h4, h6] at h22
        have h28l := hbr.1.1
        have h28 := hbr.2.1
        have h29l := hbq.1.1
        have h29 := hbq.2.1
        refine ⟨?_, ?_, ?_⟩
        · show meetingOf S st r l.val = meetingOf S st q l'.val
          rw [hnum (by omega), hnum (by omega)]
          exact h8l
        · show meetingOf S st r f.val = meetingOf S st q f'.val
          rw [hnum (by omega), hnum (by omega)]
          exact h8
        · show meetingOf S st r g.val = meetingOf S st q g'.val
          rw [hnum (by omega), hnum (by omega)]
          exact h22
      | While f g =>
        generalize hw : S[q]!.events.val[e'] = w' at h6 h7 ⊢
        rcases w' with c' | (k | f' | ⟨f', a'⟩ | l' | ⟨l', f', g'⟩ | ⟨f', g'⟩) | _ <;>
          try cases Option.some.inj h7
        injection Option.some.inj h7 with h8 h9
        refine ⟨_, rfl, ?_⟩
        have hbr := (hR.through r hr).sense e h1
        have hbq := (hR.through q hq).sense e' h2
        unfold Sense at hbr hbq
        rw [h4] at hbr
        rw [h6] at hbq
        -- the ends of the two loops met too, so they look at words of one meeting again
        obtain ⟨x, -, h10, h11⟩ := (hR.nested hr).past (get_event hr h4)
        obtain ⟨h12, w, h13, h14⟩ := event_get hr h10
        cases w with
        | Collective c => cases h14
        | Begin u => cases h14
        | End =>
        have h15 : cell rk.loops r x = e + 1 := placeOf_some h11
        have hlx : levelOf (cell rk.loops) (cell st.met) r x = cell st.met r e := by
          unfold levelOf
          rw [h15, if_neg' (Nat.succ_ne_zero e), Nat.add_sub_cancel]
        obtain ⟨y, h16, h17⟩ := hM.ended r hr x (by rw [hall r hr]; exact h12) h13 q hq e'
          (by rw [hall q hq]; exact h2) (by rw [hlx]; exact h0.symm)
        have h18 : y < events S q := by rw [← hall q hq]; exact h16
        have h19 := hM.same r hr q hq x (by rw [hall r hr]; exact h12) y h16 h17.symm
        have h20 := hlevels h12 h19
        rw [hlx] at h20
        have h21 : S[q]!.events.val[y]? = some S[q]!.events.val[y] := List.getElem?_eq_getElem h18
        unfold sigOf at h19
        rw [h13, h21] at h19
        generalize S[q]!.events.val[y] = w2 at h19 h21
        rcases w2 with c' | (k | f2 | ⟨f2, a2⟩ | l2 | ⟨l2, f2, g2⟩ | ⟨f2, g2⟩) | _ <;>
          try cases Option.some.inj h19
        injection Option.some.inj h19 with h22 h23
        have hsx := (hR.through r hr).sense x h12
        have hsy := (hR.through q hq).sense y h18
        unfold Sense at hsx hsy
        rw [h13] at hsx
        rw [h21] at hsy
        have hly := hloop hq h18
        have h24 : cell rk.loops q y - 1 = e' := by
          unfold levelOf at h20
          rw [if_neg' hsy.1, h0] at h20
          rcases Nat.lt_trichotomy (cell rk.loops q y - 1) e' with h25 | h25 | h25
          · have h26 := hM.rises q hq _ _ h25 (by rw [hall q hq]; exact h2)
            omega
          · exact h25
          · have h26 := hM.rises q hq _ _ h25 (by rw [hall q hq]; have h27 := hsy.1; omega)
            omega
        have h25 : cell rk.loops r x - 1 = e := by omega
        have h26 := (hsx.2 (.While f g) g (by rw [h25]; exact h4) rfl).1
        have h27 := (hsy.2 (.While f' g') g' (by rw [h24]; exact h6) rfl).1
        unfold againOf at h22
        rw [h25, h24, h4, h6] at h22
        have h28 := hbr.1
        have h29 := hbq.1
        refine ⟨?_, ?_⟩
        · show meetingOf S st r f.val = meetingOf S st q f'.val
          rw [hnum (by omega), hnum (by omega)]
          exact h8
        · show meetingOf S st r g.val = meetingOf S st q g'.val
          rw [hnum (by omega), hnum (by omega)]
          exact h22
  · -- outside
    intro r hr q hq e he e' he' h h1
    obtain ⟨h2, h3, -, h4⟩ := hsame r hr q hq e he e' he' h
    have h5 := hlevels h2 h4
    have h6 : cell rk.loops r e = 0 := by
      cases h7 : cell rk.loops r e with
      | zero => rfl
      | succ x =>
        unfold insideOf at h1
        rw [h7] at h1
        cases h1
    have h7 : levelOf (cell rk.loops) (cell st.met) r e = 0 := by
      unfold levelOf
      exact if_pos' h6
    unfold insideOf
    cases h8 : cell rk.loops q e' with
    | zero => rfl
    | succ x =>
      have h9 := hpos hq h3 (by omega)
      omega
  · -- inside
    intro r hr q hq e he e' he' h b hb
    obtain ⟨h2, h3, -, h4⟩ := hsame r hr q hq e he e' he' h
    have h5 := hlevels h2 h4
    have h6 : cell rk.loops r e = b + 1 := placeOf_some hb
    have h7 := hpos hr h2 (by omega)
    have h8 := hloop hr h2
    have h9 := hloop hq h3
    unfold insideOf
    cases h10 : cell rk.loops q e' with
    | zero =>
      have h11 : levelOf (cell rk.loops) (cell st.met) q e' = 0 := by
        unfold levelOf
        exact if_pos' h10
      omega
    | succ x =>
      refine ⟨x, rfl, ?_⟩
      unfold levelOf at h5
      rw [h6, h10, if_neg' (Nat.succ_ne_zero b), if_neg' (Nat.succ_ne_zero x), Nat.add_sub_cancel,
        Nat.add_sub_cancel] at h5
      rw [hnum (by omega), hnum (by omega)]
      exact h5

end Meaning

/-- **Schedules that `agree` accepts never get stuck.** Whatever order the ranks go through them in, and whatever
words the collectives leave for the loops to look at, a state they can come to has all ranks done, or lets some
rank go on. -/
theorem accepted_never_stuck (S : Slice rime_graph.ranks.Schedule) (hfit : RanksFit S.val) :
    rime_graph.ranks.agree S ⦃ o => o = .Ok () →
      ∀ s, Reachable What.ranks AllReduces S.val.length (scheduleOf S.val) s →
        (∀ r < S.val.length, (s r).at_ = (scheduleOf S.val r).length) ∨
          ∃ s', Step What.ranks AllReduces S.val.length (scheduleOf S.val) s s' ⦄ := by
  refine WP.spec_mono (agree_spec S hfit) fun o ho h s hs => ?_
  obtain ⟨rk, st, hR, hM, hall⟩ := ho h
  exact never_stuck (hM.meetings_of hR hall) (fun r hr => hR.nested hr) hs

/-- **Independent rank launchers preserve progress through host waits.**
This holds for any subset of ranks blocked on already submitted events. -/
theorem accepted_hosted (S : Slice rime_graph.ranks.Schedule) (hfit : RanksFit S.val) :
    rime_graph.ranks.agree S ⦃ o => o = .Ok () →
      ∀ s, Reachable What.ranks AllReduces S.val.length (scheduleOf S.val) s →
        ∀ posted, (∀ r < S.val.length, (s r).at_ = (scheduleOf S.val r).length) ∨
          ∃ s' posted', Hosted What.ranks AllReduces S.val.length (scheduleOf S.val) s posted s' posted' ⦄ := by
  refine WP.spec_mono (accepted_never_stuck S hfit) fun _ progress ok s hs posted => ?_
  rcases progress ok s hs with done | ⟨_, step⟩
  · exact .inl done
  · exact .inr (hosted_progress _ _ _ _ posted step)

/-- A communicator is registered at its first selected collective in
the static capture sequence. The predicate can exclude peer stores or
groups whose offsets were not symmetric. It is common to the ranks. -/
def FirstWindow (select : What → Prop) (schedule : List (Event What)) (e : ℕ) (d : What) : Prop :=
  schedule[e]? = some (.collective d) ∧ select d ∧
    ∀ j < e, ∀ c, schedule[j]? = some (.collective c) → select c →
      c.group = d.group → c.ranks ≠ d.ranks

/-- Window registration meetings have a common strict order on each
rank. Every participant's first selected event for the group has
the same meeting number, even with interleaved groups and loops. -/
theorem accepted_window_order (S : Slice rime_graph.ranks.Schedule) (hfit : RanksFit S.val) :
    rime_graph.ranks.agree S ⦃ o => o = .Ok () →
      ∃ met : ℕ → ℕ → ℕ,
        (∀ r < S.val.length, ∀ i j, i < j → j < (scheduleOf S.val r).length → met r i < met r j) ∧
        ∀ select r, r < S.val.length → ∀ e d, FirstWindow select (scheduleOf S.val r) e d →
          ∀ q ∈ d.ranks, ∃ f, FirstWindow select (scheduleOf S.val q) f d ∧ met q f = met r e ⦄ := by
  refine WP.spec_mono (agree_spec S hfit) fun _ ho ok => ?_
  obtain ⟨rk, st, hR, hM, hall⟩ := ho ok
  have m := hM.meetings_of hR hall
  refine ⟨meetingOf S.val st, fun r hr i j ij hj => m.rises r hr i j ij (Nat.le_of_lt hj), ?_⟩
  intro select r hr e d first q member
  have he := (List.getElem?_eq_some_iff.mp first.1).1
  obtain ⟨hq, f, hf, same⟩ := m.all r hr e d first.1 q member
  refine ⟨f, ⟨m.collective r hr q hq e he f hf same.symm d first.1, first.2.1, ?_⟩, same⟩
  intro j earlier c atj selected group ranks
  have mine : r ∈ c.ranks := by rw [ranks]; exact m.mine r hr e d first.1
  obtain ⟨_, i, hi, eq⟩ := m.all q hq j c atj r mine
  have at_i := m.collective q hq r hr j (lt_trans earlier hf) i hi eq.symm c atj
  have before := m.rises q hq j f earlier (Nat.le_of_lt hf)
  rw [← eq, same] at before
  have lt : i < e := by
    rcases Nat.lt_trichotomy i e with lt | equal | later
    · exact lt
    · subst i; exact False.elim (Nat.lt_irrefl _ before)
    · exact False.elim (Nat.lt_asymm before (m.rises r hr e i later (Nat.le_of_lt hi)))
  exact first.2.2 i lt c at_i selected group ranks

end Rime.Graph.Ranks
