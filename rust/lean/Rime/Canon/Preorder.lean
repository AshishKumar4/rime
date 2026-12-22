import RimeCanon.Funs
import Rime.Canon.Budget

/-!
# The cyclic preorder (`cyclic_preorder`, `visit_cyclic`)

From each root in turn, a depth-first walk over the nodes that reach a cycle numbers each one at its
first visit (`local_ord`), lists it (`order`) and caches an unordered container's children in
canonical order (`cached`). A frame is a node and its cursor: the place of its next child, in its
cached children or among its edges. Each node is numbered once, so at most `C` (the nodes Tarjan
reached in components reaching a cycle) are: `order` and the frames, `C` entries long, never
overflow. Each node's edges are walked once, its children sorted once.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- What the preorder caches for node `u`: an unordered container's children (as many as it has,
in some order), nothing for an ordered node. -/
def CachedOk (g : cert.GraphView) (u : ℕ) (c : alloc.vec.Vec Std.U32) : Prop :=
  (Unordered g u → c.length = degree g u ∧ (c.val.map (·.val)).Perm (kidsOf g u)) ∧
  (¬ Unordered g u → c.length = 0)

/-- Where a frame of node `u` starts and ends its cursor: in its cached children, or its edges. -/
def cursorStart (g : cert.GraphView) (u : ℕ) : ℕ := if Unordered g u then 0 else at! g.edge_starts u

def cursorEnd (g : cert.GraphView) (u : ℕ) : ℕ :=
  if Unordered g u then degree g u else at! g.edge_ends u

theorem cursor_span (g : cert.GraphView) (hg : ValidCsr g) {u : ℕ} (hu : u < g.kinds.length) :
    cursorEnd g u - cursorStart g u = degree g u ∧ cursorStart g u ≤ cursorEnd g u := by
  have hok := (hg.node _ hu).2.2.1
  unfold cursorEnd cursorStart degree
  split <;> omega

/-- Numbered in the preorder. -/
abbrev Numbered (local_ord : Slice Std.U32) (v : ℕ) : Prop := at! local_ord v ≠ U32.max

/-- The preorder's state: `L` nodes numbered and listed, `T` frames. -/
structure Pre (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool) (C : ℕ)
    (local_ord : Slice Std.U32) (order : Slice Std.Usize)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (call_node call_edge : Slice Std.Usize)
    (L T : ℕ) : Prop where
  lo_length : local_ord.length = g.kinds.length
  order_length : order.length = C
  cn_length : call_node.length = C
  ce_length : call_edge.length = C
  cached_length : cached.length = L
  numbered : L = countUpTo (Numbered local_ord) g.kinds.length
  lo_lt : ∀ v < g.kinds.length, Numbered local_ord v →
    at! local_ord v < L ∧ at! order (at! local_ord v) = v
  order_ok : ∀ k < L, at! order k < g.kinds.length ∧ at! local_ord (at! order k) = k ∧
    CachedOk g (at! order k) (cached.val[k]!)
  cyc : ∀ v < g.kinds.length, Numbered local_ord v → Cyc node_scc marked v
  frames : T ≤ L
  frame : ∀ k < T, at! call_node k < g.kinds.length ∧ Numbered local_ord (at! call_node k) ∧
    cursorStart g (at! call_node k) ≤ at! call_edge k ∧
    at! call_edge k ≤ cursorEnd g (at! call_node k)

/-- A frame's remaining children. -/
def rem (g : cert.GraphView) (call_node call_edge : Slice Std.Usize) (k : ℕ) : ℕ :=
  cursorEnd g (at! call_node k) - at! call_edge k

/-- What the preorder may still walk: each unnumbered cyclic node's edges, and each frame's rest. -/
def preEdges (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (local_ord : Slice Std.U32) (call_node call_edge : Slice Std.Usize) (T : ℕ) : ℕ :=
  sumUpTo (fun v => if Cyc node_scc marked v ∧ ¬ Numbered local_ord v then degree g v else 0)
    g.kinds.length + sumUpTo (rem g call_node call_edge) T

/-- What the preorder may still compare: one sort of each unnumbered cyclic node's children. -/
def preCmps (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (local_ord : Slice Std.U32) : ℕ :=
  sumUpTo (fun v => if Cyc node_scc marked v ∧ ¬ Numbered local_ord v then
    heapCost (degree g v) else 0) g.kinds.length

/-- The preorder numbers at most the cyclic nodes; strictly fewer while one is unnumbered. -/
theorem pre_count_le {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool}
    {C : ℕ} {local_ord : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {call_node call_edge : Slice Std.Usize}
    {L T : ℕ} (p : Pre g node_scc marked C local_ord order cached call_node call_edge L T)
    (hC : C = countUpTo (Cyc node_scc marked) g.kinds.length) : L ≤ C := by
  rw [p.numbered, hC]
  exact countUpTo_mono fun v hv h => p.cyc v hv h

theorem pre_count_lt {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool}
    {C : ℕ} {local_ord : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {call_node call_edge : Slice Std.Usize}
    {L T : ℕ} (p : Pre g node_scc marked C local_ord order cached call_node call_edge L T)
    (hC : C = countUpTo (Cyc node_scc marked) g.kinds.length) {u : ℕ} (hu : u < g.kinds.length)
    (hcyc : Cyc node_scc marked u) (hnew : ¬ Numbered local_ord u) : L < C := by
  rw [p.numbered, hC]
  exact countUpTo_lt_of (fun v hv h => p.cyc v hv h) hu hcyc hnew

/-- The preorder's termination measure: each unnumbered cyclic node's edges and two, each frame's
remaining children, and the frames. -/
def preMeasure (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (local_ord : Slice Std.U32) (call_node call_edge : Slice Std.Usize) (T : ℕ) : ℕ :=
  sumUpTo (fun v => if Cyc node_scc marked v ∧ ¬ Numbered local_ord v then degree g v + 2 else 0)
    g.kinds.length + sumUpTo (rem g call_node call_edge) T + T

theorem getElem!_push {α : Type} [Inhabited α] (l : List α) (x : α) (k : ℕ) :
    (l ++ [x])[k]! = if k < l.length then l[k]! else if k = l.length then x else default := by
  split
  · exact List.getElem!_append_left _ _ _ (by assumption)
  · rename_i hk
    rw [List.getElem!_append_right _ _ _ (by omega)]
    split
    · rename_i h; subst h; simp
    · rw [getElem!_neg]; simp; omega

/-- Popping a finished frame. -/
theorem pre_pop {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool} {C : ℕ}
    {local_ord : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {call_node call_edge : Slice Std.Usize}
    {L T : ℕ} (p : Pre g node_scc marked C local_ord order cached call_node call_edge L T)
    (hT : 0 < T) (hend : cursorEnd g (at! call_node (T - 1)) ≤ at! call_edge (T - 1)) :
    Pre g node_scc marked C local_ord order cached call_node call_edge L (T - 1) ∧
    sumUpTo (rem g call_node call_edge) (T - 1) = sumUpTo (rem g call_node call_edge) T := by
  refine ⟨⟨p.lo_length, p.order_length, p.cn_length, p.ce_length, p.cached_length, p.numbered,
    p.lo_lt, p.order_ok, p.cyc, by have := p.frames; omega, fun k hk => p.frame k (by omega)⟩, ?_⟩
  conv_rhs => rw [show T = T - 1 + 1 by omega, sumUpTo_succ]
  simp only [rem]
  omega

/-- Advancing the top frame's cursor past a child. -/
theorem pre_step {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool} {C : ℕ}
    {local_ord : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {call_node call_edge : Slice Std.Usize}
    {L T : ℕ} (p : Pre g node_scc marked C local_ord order cached call_node call_edge L T)
    (hTC : T ≤ C) (hT : 0 < T) (top : Std.Usize) (htop : top.val = T - 1) (e₁ : Std.Usize)
    (he1 : e₁.val = at! call_edge (T - 1) + 1)
    (hlt : at! call_edge (T - 1) < cursorEnd g (at! call_node (T - 1))) :
    Pre g node_scc marked C local_ord order cached call_node (call_edge.set top e₁) L T ∧
    sumUpTo (rem g call_node (call_edge.set top e₁)) T + 1 =
      sumUpTo (rem g call_node call_edge) T := by
  have hcl := p.ce_length
  have hE : ∀ k, at! (call_edge.set top e₁) k = if k = T - 1 then at! call_edge (T - 1) + 1
      else at! call_edge k := by
    intro k
    rw [at!_set _ _ _ _ (by omega), htop, he1]
  refine ⟨{ p with ce_length := by simp [hcl], frame := fun k hk => ?_ }, ?_⟩
  · obtain ⟨h1, h2, h3, h4⟩ := p.frame k hk
    rw [hE]
    split
    · rename_i h; subst h; exact ⟨h1, h2, by omega, by omega⟩
    · exact ⟨h1, h2, h3, h4⟩
  · symm
    apply sumUpTo_update (v := T - 1) (by omega)
    · simp only [rem, hE, ↓reduceIte]; omega
    · intro k _ hk
      simp only [rem, hE, hk, ↓reduceIte]

/-- Numbering a new cyclic node `u` (`L`th), caching its children and pushing its frame. -/
theorem pre_visit {g : cert.GraphView} (hg : ValidCsr g) {node_scc : Slice Std.U32}
    {marked : Slice Bool} {C : ℕ} {local_ord : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {call_node call_edge : Slice Std.Usize}
    {L T : ℕ} (p : Pre g node_scc marked C local_ord order cached call_node call_edge L T)
    (hLC : L < C) (hCn : C ≤ g.kinds.length) (u : Std.Usize) (hu : u.val < g.kinds.length)
    (hcyc : Cyc node_scc marked u.val) (hnew : ¬ Numbered local_ord u.val)
    (o : Std.U32) (ho : o.val = L) (Lu : Std.Usize) (hLu : Lu.val = L)
    (c : alloc.vec.Vec Std.U32) (hc : CachedOk g u.val c)
    (cached' : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (hcached' : cached'.val = cached.val ++ [c])
    (Tu : Std.Usize) (hTu : Tu.val = T) (st : Std.Usize) (hst : st.val = cursorStart g u.val) :
    Pre g node_scc marked C (local_ord.set u o) (order.set Lu u) cached'
      (call_node.set Tu u) (call_edge.set Tu st) (L + 1) (T + 1) := by
  have hn := hg.nodes
  have hlo := p.lo_length
  have hol := p.order_length
  have hcnl := p.cn_length
  have hcel := p.ce_length
  have hcal := p.cached_length
  have hTL := p.frames
  have hoM : o.val ≠ U32.max := by omega
  have hLo : ∀ v, at! (local_ord.set u o) v = if v = u.val then L else at! local_ord v := by
    intro v; rw [at!_set _ _ _ _ (by omega), ho]
  have hO : ∀ k, at! (order.set Lu u) k = if k = L then u.val else at! order k := by
    intro k; rw [at!_set _ _ _ _ (by omega), hLu]
  have hCN : ∀ k, at! (call_node.set Tu u) k = if k = T then u.val else at! call_node k := by
    intro k; rw [at!_set _ _ _ _ (by omega), hTu]
  have hCE : ∀ k, at! (call_edge.set Tu st) k = if k = T then cursorStart g u.val
      else at! call_edge k := by
    intro k; rw [at!_set _ _ _ _ (by omega), hTu, hst]
  have hN : ∀ v, Numbered (local_ord.set u o) v ↔ v = u.val ∨ Numbered local_ord v := by
    intro v
    simp only [Numbered, hLo]
    by_cases hv : v = u.val
    · simp [hv]; omega
    · simp [hv]
  have hCa : ∀ k, cached'.val[k]! = if k < L then cached.val[k]! else if k = L then c
      else default := by
    intro k
    rw [hcached', getElem!_push]
    simp only [alloc.vec.Vec.length] at hcal
    rw [hcal]
  have hspan := cursor_span g hg hu
  exact {
    lo_length := by simp [hlo]
    order_length := by simp [hol]
    cn_length := by simp [hcnl]
    ce_length := by simp [hcel]
    cached_length := by
      simp only [alloc.vec.Vec.length, hcached', List.length_append, List.length_singleton]
      simp only [alloc.vec.Vec.length] at hcal
      omega
    numbered := by
      rw [p.numbered]
      symm
      apply countUpTo_update hu hnew ((hN _).mpr (Or.inl rfl))
      intro w _ hw
      rw [hN]
      simp [hw]
    lo_lt := by
      intro v hv hnum
      rw [hN] at hnum
      by_cases hvu : v = u.val
      · subst hvu
        rw [hLo, if_pos' rfl, hO, if_pos' rfl]
        exact ⟨by omega, rfl⟩
      · have h := p.lo_lt v hv (hnum.resolve_left hvu)
        rw [hLo, if_neg' hvu, hO, if_neg' (by omega)]
        exact ⟨by omega, h.2⟩
    order_ok := by
      intro k hk
      by_cases hkL : k = L
      · rw [hO, if_pos' hkL, hLo, if_pos' rfl, hCa, if_neg' (by omega), if_pos' hkL]
        exact ⟨hu, hkL.symm, hc⟩
      · have h := p.order_ok k (by omega)
        have hne : at! order k ≠ u.val := fun he => hnew (by
          rw [← he]; simp only [Numbered]; rw [h.2.1]; omega)
        rw [hO, if_neg' hkL, hLo, if_neg' hne, hCa, if_pos' (show k < L by omega)]
        exact h
    cyc := by
      intro v hv hnum
      rcases (hN v).mp hnum with rfl | h
      · exact hcyc
      · exact p.cyc v hv h
    frames := by omega
    frame := by
      intro k hk
      rw [hCN, hCE]
      by_cases hkT : k = T
      · simp only [hkT, ↓reduceIte]
        exact ⟨hu, (hN _).mpr (Or.inl rfl), le_refl _, hspan.2⟩
      · simp only [hkT, ↓reduceIte]
        obtain ⟨h1, h2, h3, h4⟩ := p.frame k (by omega)
        exact ⟨h1, (hN _).mpr (Or.inr h2), h3, h4⟩ }

/-- The child node `v`'s cursor is at when it stands at `e`: in its cached children, or its edges. -/
def childAt (g : cert.GraphView) (local_ord : Slice Std.U32)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (v e : ℕ) : ℕ :=
  if Unordered g v then ((cached.val[at! local_ord v]!).val[e]!).val else at! g.edges e

/-- The walk so far: each node of `W` numbered, and each child of a numbered node that reaches a
cycle `seen`, or still ahead of one of the node's `T` frames. -/
def Walked (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool) (W : ℕ → Prop)
    (seen : ℕ → Prop) (local_ord : Slice Std.U32)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (call_node call_edge : Slice Std.Usize)
    (T : ℕ) : Prop :=
  (∀ v, W v → Numbered local_ord v) ∧
  ∀ v < g.kinds.length, Numbered local_ord v → ∀ e, cursorStart g v ≤ e → e < cursorEnd g v →
    Cyc node_scc marked (childAt g local_ord cached v e) →
    seen (childAt g local_ord cached v e) ∨ ∃ k < T, at! call_node k = v ∧ at! call_edge k ≤ e

theorem Walked.seen_mono {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool}
    {W seen seen' : ℕ → Prop} {lo : Slice Std.U32} {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)}
    {cn ce : Slice Std.Usize} {T : ℕ} (w : Walked g node_scc marked W seen lo cached cn ce T)
    (h : ∀ c, Cyc node_scc marked c → seen c → seen' c) :
    Walked g node_scc marked W seen' lo cached cn ce T :=
  ⟨w.1, fun v hv hn e h1 h2 hc => (w.2 v hv hn e h1 h2 hc).imp_left (h _ hc)⟩

/-- A finished frame has nothing ahead of it. -/
theorem walked_pop {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool}
    {W seen : ℕ → Prop} {lo : Slice Std.U32} {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)}
    {cn ce : Slice Std.Usize} {T : ℕ} (w : Walked g node_scc marked W seen lo cached cn ce T)
    (hend : cursorEnd g (at! cn (T - 1)) ≤ at! ce (T - 1)) :
    Walked g node_scc marked W seen lo cached cn ce (T - 1) := by
  refine ⟨w.1, fun v hv hn e h1 h2 hc => (w.2 v hv hn e h1 h2 hc).imp_right ?_⟩
  rintro ⟨k, hk, hkv, hke⟩
  have hkT : k ≠ T - 1 := by
    intro h; subst h; rw [hkv] at hend; omega
  exact ⟨k, by omega, hkv, hke⟩

/-- The top frame's cursor past a child: the child seen. -/
theorem walked_step {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool}
    {W seen : ℕ → Prop} {lo : Slice Std.U32} {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)}
    {cn ce : Slice Std.Usize} {T : ℕ} (w : Walked g node_scc marked W seen lo cached cn ce T)
    (hT : T ≤ ce.length) (top : Std.Usize) (htop : top.val = T - 1) (e₁ : Std.Usize)
    (he1 : e₁.val = at! ce (T - 1) + 1) :
    Walked g node_scc marked W
      (fun c => seen c ∨ c = childAt g lo cached (at! cn (T - 1)) (at! ce (T - 1)))
      lo cached cn (ce.set top e₁) T := by
  refine ⟨w.1, fun v hv hn e h1 h2 hc => ?_⟩
  rcases w.2 v hv hn e h1 h2 hc with h | ⟨k, hk, hkv, hke⟩
  · exact Or.inl (Or.inl h)
  by_cases hkT : k = T - 1
  · subst hkT
    by_cases hee : e = at! ce (T - 1)
    · exact Or.inl (Or.inr (by rw [hkv, hee]))
    · exact Or.inr ⟨T - 1, hk, hkv, by
        rw [at!_set _ _ _ _ (by omega), if_pos' htop.symm, he1]; omega⟩
  · exact Or.inr ⟨k, hk, hkv, by rw [at!_set _ _ _ _ (by omega), if_neg' (by omega)]; exact hke⟩

/-- Numbering `u` and pushing its frame: `u` seen, and all its children ahead of the frame. -/
theorem walked_visit {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool} {C : ℕ}
    {W : ℕ → Prop} {lo : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {cn ce : Slice Std.Usize} {L T : ℕ}
    (p : Pre g node_scc marked C lo order cached cn ce L T) (hTC : T < C) (u : Std.Usize)
    (hu : u.val < g.kinds.length)
    (w : Walked g node_scc marked W (fun c => Numbered lo c ∨ c = u.val) lo cached cn ce T)
    (o : Std.U32) (hN : ∀ v, Numbered (lo.set u o) v ↔ v = u.val ∨ Numbered lo v)
    (c : alloc.vec.Vec Std.U32) (cached' : alloc.vec.Vec (alloc.vec.Vec Std.U32))
    (hcached' : cached'.val = cached.val ++ [c]) (Tu : Std.Usize) (hTu : Tu.val = T)
    (st : Std.Usize) (hst : st.val = cursorStart g u.val) :
    Walked g node_scc marked W (Numbered (lo.set u o)) (lo.set u o) cached' (cn.set Tu u)
      (ce.set Tu st) (T + 1) := by
  have hlo := p.lo_length
  have hcnl := p.cn_length
  have hcel := p.ce_length
  have hcal : cached.val.length = L := p.cached_length
  refine ⟨fun v hv => (hN v).mpr (Or.inr (w.1 v hv)), fun v hv hnum e h1 h2 hc => ?_⟩
  by_cases hvu : v = u.val
  · refine Or.inr ⟨T, by omega, ?_, ?_⟩
    · rw [at!_set _ _ _ _ (by omega), if_pos' hTu.symm, hvu]
    · rw [at!_set _ _ _ _ (by omega), if_pos' hTu.symm, hst, ← hvu]; exact h1
  · have hold := ((hN v).mp hnum).resolve_left hvu
    have hch : childAt g (lo.set u o) cached' v e = childAt g lo cached v e := by
      unfold childAt
      rw [at!_set _ _ _ _ (by omega), if_neg' hvu, hcached', getElem!_push,
        if_pos' (show at! lo v < cached.val.length by rw [hcal]; exact (p.lo_lt v hv hold).1)]
    rw [hch] at hc ⊢
    rcases w.2 v hv hold e h1 h2 hc with h | ⟨k, hk, hkv, hke⟩
    · exact Or.inl ((hN _).mpr h.symm)
    · exact Or.inr ⟨k, by omega,
        by rw [at!_set _ _ _ _ (by omega), if_neg' (by omega)]; exact hkv,
        by rw [at!_set _ _ _ _ (by omega), if_neg' (by omega)]; exact hke⟩

/-- Numbering `u` spends its terms of an unnumbered cyclic node's sum. -/
theorem unnumbered_mark {node_scc : Slice Std.U32} {marked : Slice Bool} {lo lo' : Slice Std.U32}
    {n : ℕ} (f : ℕ → ℕ) {u : ℕ} (hu : u < n) (hcyc : Cyc node_scc marked u)
    (hnew : ¬ Numbered lo u) (hN : ∀ v, Numbered lo' v ↔ v = u ∨ Numbered lo v) :
    sumUpTo (fun v => if Cyc node_scc marked v ∧ ¬ Numbered lo' v then f v else 0) n + f u =
      sumUpTo (fun v => if Cyc node_scc marked v ∧ ¬ Numbered lo v then f v else 0) n := by
  symm
  apply sumUpTo_update hu
  · simp [hcyc, hnew, hN]
  · intro w _ hw
    simp [hN, hw]

/-- A pushed frame's remaining children: its node's degree. -/
theorem frames_push (g : cert.GraphView) (hg : ValidCsr g) {call_node call_edge : Slice Std.Usize}
    {T : ℕ} (Tu : Std.Usize) (hTu : Tu.val = T) (hT : T < call_node.length)
    (hTe : T < call_edge.length) (u : Std.Usize) (hu : u.val < g.kinds.length) (st : Std.Usize)
    (hst : st.val = cursorStart g u.val) :
    sumUpTo (rem g (call_node.set Tu u) (call_edge.set Tu st)) (T + 1) =
      sumUpTo (rem g call_node call_edge) T + degree g u.val := by
  have hspan := cursor_span g hg hu
  rw [sumUpTo_succ]
  have h1 : sumUpTo (rem g (call_node.set Tu u) (call_edge.set Tu st)) T =
      sumUpTo (rem g call_node call_edge) T :=
    sumUpTo_congr T fun k hk => by
      simp only [rem, at!_set _ _ _ _ (show Tu.val < call_node.length by omega),
        at!_set _ _ _ _ (show Tu.val < call_edge.length by omega), hTu,
        show k ≠ T by omega, ↓reduceIte]
  rw [h1]
  simp only [rem, at!_set _ _ _ _ (show Tu.val < call_node.length by omega),
    at!_set _ _ _ _ (show Tu.val < call_edge.length by omega), hTu, ↓reduceIte, hst]
  omega

/-- What `visit_cyclic` returns: the frame's cursor start, the node numbered and listed, its children
cached, and the memo grown from `m` by at most one sort of the node's children. -/
def VisitOut (g : cert.GraphView) (u : Std.Usize) (m : Memo) (local_ord : Slice Std.U32)
    (order : Slice Std.Usize) (ordinal : Std.Usize)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) :
    Std.Usize × Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
      Slice (Std.Array Std.U8 32#usize) × Slice Std.U32 × Slice Std.Usize ×
      alloc.vec.Vec (alloc.vec.Vec Std.U32) × Std.Usize × Std.U64 × Std.Usize × Bool → Prop
  | (st, sc, cache, dc, dcache, lo, ord, ca, we, enc, cmp, _) =>
    st.val = cursorStart g u.val ∧ lo = local_ord.set u (UScalar.cast .U32 ordinal) ∧
    ord = order.set ordinal u ∧ (∃ c, ca.val = cached.val ++ [c] ∧ CachedOk g u.val c) ∧
    Spends g m ⟨sc, cache, dc, dcache, we, enc, cmp⟩ 0 0 (heapCost (degree g u.val))

theorem unord_iff (g : cert.GraphView) (u : Std.Usize) (hu : u.val < g.kinds.length)
    (k : Std.U8) (hk : k = g.kinds.val[u.val]) (b : Bool)
    (hb : b = true ↔ (k = cert.KIND_UNORDERED_SET ∨ k = cert.KIND_UNORDERED_MAP)) :
    Unordered g u.val ↔ b = true := by
  have : g.kinds.val[u.val]! = k := by rw [hk]; exact getElem!_pos g.kinds.val u.val hu
  rw [hb, Unordered, this]

/-- `visit_cyclic(g, u, …, ordinal, …)`: numbers `u` `ordinal`, lists it, caches its children in
canonical order where it is an unordered container. -/
@[step]
theorem visit_cyclic_spec (g : cert.GraphView) (hg : ValidCsr g) (u : Std.Usize)
    (hu : u.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (m : Memo) (local_ord : Slice Std.U32)
    (order : Slice Std.Usize) (ordinal : Std.Usize)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (tie : Bool)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc u.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hmo : MemoOk g m) (hroom : Room g m 0 0 (heapCost (degree g u.val)))
    (hlo : local_ord.length = g.kinds.length) (hord : ordinal.val < order.length)
    (hca : cached.val.length < Usize.max) :
    cert.visit_cyclic g u node_scc marked dag_hashes m.sc m.cache m.dc m.dcache local_ord order
      ordinal cached m.we m.enc m.cmp tie ⦃ r => VisitOut g u m local_ord order ordinal cached r ⦄ := by
  have hES := hg.edge_starts
  unfold cert.visit_cyclic
  step with Slice.index_mut_usize_spec as ⟨x, back, hx, hback⟩
  simp only [lift, bind_ok]
  step with Slice.index_mut_usize_spec as ⟨y, back1, hy, hback1⟩
  step with Slice.index_usize_spec as ⟨k, hk⟩
  step with is_unordered_kind_spec as ⟨b, hb⟩
  have hU := unord_iff g u hu k hk b hb
  split
  · rename_i hbt
    have hUt : Unordered g u.val := hU.mpr hbt
    step with sorted_unordered_children_spec g hg u hu node_scc marked dag_hashes m tie hscc hcl
      hm hdag hmo hroom
      as ⟨sorted, sc1, cache1, dc1, dcache1, we1, enc1, cmp1, tie1, hsl, hsk, _, hsp⟩
    step with alloc.vec.Vec.push_spec as ⟨ca1, hca1⟩
    refine ⟨by simp [cursorStart, hUt], by rw [hback], by rw [hback1], ⟨sorted, hca1, ?_, ?_⟩,
      hsp⟩
    · intro _
      exact ⟨hsl, hsk⟩
    · intro h; exact absurd hUt h
  · rename_i hbf
    have hUf : ¬ Unordered g u.val := fun h => hbf (hU.mp h)
    step with alloc.vec.Vec.push_spec as ⟨ca1, hca1⟩
    step with Slice.index_usize_spec as ⟨st, hst⟩
    refine ⟨?_, by rw [hback], by rw [hback1], ⟨alloc.vec.Vec.new Std.U32, hca1, ?_, ?_⟩,
      (Spends.refl g m).mono (le_refl _) (le_refl _) (Nat.zero_le _)⟩
    · simp only [cursorStart, hUf, ↓reduceIte]
      rw [hst, at!_eq _ _ (by omega)]
    · intro h; exact absurd h hUf
    · intro _; rfl

/-- The preorder loops' state, as the extraction threads it. -/
abbrev PState := Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
  Slice (Std.Array Std.U8 32#usize) × Slice Std.U32 × Slice Std.Usize ×
  alloc.vec.Vec (alloc.vec.Vec Std.U32) × Slice Std.Usize × Slice Std.Usize × Std.Usize ×
  Std.Usize × Std.U64 × Std.Usize × Bool × Std.Usize × Std.Usize

/-- The preorder's invariant over a loop state: `Pre`, the memo's buffers, room for what is left
(`A` bytes, `B` edges beside the preorder's own, its sorts), the nodes it may still count, and the walk
so far from the nodes `W`. -/
def PreS (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool) (C A B N : ℕ)
    (W : ℕ → Prop) :
    PState → Prop
  | (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, _, L, T) =>
    Pre g node_scc marked C lo order cached cn ce L.val T.val ∧
    MemoOk g ⟨sc, cache, dc, dcache, we, enc, cmp⟩ ∧
    Room g ⟨sc, cache, dc, dcache, we, enc, cmp⟩ A
      (preEdges g node_scc marked lo cn ce T.val + B) (preCmps g node_scc marked lo) ∧
    wn.val + (C - L.val) + N ≤ Usize.max ∧
    Walked g node_scc marked W (Numbered lo) lo cached cn ce T.val

def preMeasureS (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool) :
    PState → ℕ
  | (_, _, _, _, lo, _, _, cn, ce, _, _, _, _, _, _, T) => preMeasure g node_scc marked lo cn ce T.val

/-- A frame's next child: one of its node's children, so a node Tarjan reached. -/
theorem frame_child {g : cert.GraphView} {node_scc : Slice Std.U32}
    {marked : Slice Bool} {C : ℕ}
    {lo : Slice Std.U32} {order : Slice Std.Usize} {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)}
    {cn ce : Slice Std.Usize} {L T : ℕ} (p : Pre g node_scc marked C lo order cached cn ce L T)
    {k : ℕ} (hk : k < T) (hlt : at! ce k < cursorEnd g (at! cn k)) :
    (Unordered g (at! cn k) → ∃ e, at! g.edge_starts (at! cn k) ≤ e ∧ e < at! g.edge_ends (at! cn k) ∧
      ((cached.val[at! lo (at! cn k)]!).val[at! ce k]!).val = at! g.edges e) ∧
    (¬ Unordered g (at! cn k) → at! g.edge_starts (at! cn k) ≤ at! ce k ∧
      at! ce k < at! g.edge_ends (at! cn k)) := by
  obtain ⟨hun, hnum, hcs, hce⟩ := p.frame k hk
  have hl := p.lo_lt _ hun hnum
  have ho := p.order_ok _ hl.1
  rw [hl.2] at ho
  obtain ⟨-, -, hc1, hc2⟩ := ho
  constructor
  · intro hU
    obtain ⟨hlen, hkids⟩ := hc1 hU
    simp only [cursorEnd, hU, ↓reduceIte] at hlt
    have hlen' : (cached.val[at! lo (at! cn k)]!).val.length = degree g (at! cn k) := hlen
    exact kids_of_perm hkids _ (by omega)
  · intro hU
    simp only [cursorStart, cursorEnd, hU, ↓reduceIte] at hcs hlt
    exact ⟨hcs, hlt⟩

set_option maxHeartbeats 4000000 in
/-- The preorder's walk from the frames on the stack to none: each node it reaches numbered once,
within the room it was given. -/
theorem preorder_inner_spec (g : cert.GraphView) (hg : ValidCsr g) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (C A B N : ℕ) (W : ℕ → Prop)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hdag : dag_hashes.length = g.kinds.length)
    (hC : C = countUpTo (Cyc node_scc marked) g.kinds.length) (hCn : C ≤ g.kinds.length)
    (sc : Slice Bool) (cache : Slice (Std.Array Std.U8 32#usize)) (dc : Slice Bool)
    (dcache : Slice (Std.Array Std.U8 32#usize)) (lo : Slice Std.U32) (order : Slice Std.Usize)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (cn ce : Slice Std.Usize)
    (wn we : Std.Usize) (enc : Std.U64) (cmp : Std.Usize) (tie : Bool) (L T : Std.Usize)
    (hs : PreS g node_scc marked C A B N W
      (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, T)) :
    cert.cyclic_preorder_loop0_loop0 g.kinds g.payload_starts g.payload_ends g.payloads
      g.edge_starts g.edge_ends g.edges node_scc marked dag_hashes sc cache dc dcache lo order
      cached cn ce wn we enc cmp tie L T ⦃ r =>
      PreS g node_scc marked C A B N W r ∧ r.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.val = 0 ⦄ := by
  have hn := hg.nodes
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  unfold cert.cyclic_preorder_loop0_loop0
  apply loop.spec_decr_nat (fun s : PState => preMeasureS g node_scc marked s)
    (PreS g node_scc marked C A B N W)
  · rintro ⟨sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, T⟩
      ⟨p, hmo, hroom, hwn, hwk⟩
    dsimp only at p hmo hroom hwn hwk ⊢
    unfold cert.cyclic_preorder_loop0_loop0.body
    have hlol := p.lo_length
    have hcnl := p.cn_length
    have hcel := p.ce_length
    have hol := p.order_length
    have hcal := p.cached_length
    have hTL := p.frames
    have hLC := pre_count_le p hC
    split
    · rename_i hT
      have hT' : 0 < T.val := by scalar_tac
      step with Usize.sub_spec as ⟨top, htop⟩
      obtain ⟨hun, hnum, hcs, hce⟩ := p.frame (T.val - 1) (by omega)
      step with Slice.index_usize_spec as ⟨u, hu_⟩
      have hu : u.val = at! cn (T.val - 1) := by rw [hu_, at!_eq _ _ (by omega), htop]
      step with Slice.index_usize_spec as ⟨edge, hedge_⟩
      have hedge : edge.val = at! ce (T.val - 1) := by rw [hedge_, at!_eq _ _ (by omega), htop]
      have hun' : u.val < g.kinds.length := by rw [hu]; exact hun
      step with Slice.index_usize_spec as ⟨kind, hkind⟩
      step with is_unordered_kind_spec as ⟨unord, hunord⟩
      have hU := unord_iff g u hun' kind hkind unord hunord
      have hl := p.lo_lt _ hun hnum
      have hco := p.order_ok _ hl.1
      rw [hl.2] at hco
      obtain ⟨-, -, hc1, hc2⟩ := hco
      rw [← hu] at hl hnum hcs hce hc1 hc2
      have hcall : at! lo u.val < cached.val.length := by
        simp only [alloc.vec.Vec.length] at hcal; omega
      -- the frame's end
      apply WP.spec_bind (Pₘ := fun (e : Std.Usize) => e.val = cursorEnd g u.val)
      · split
        · rename_i hut
          have hUt : Unordered g u.val := hU.mpr hut
          step with Slice.index_usize_spec as ⟨i1, hi1⟩
          simp only [lift, bind_ok]
          have hi1v : (UScalar.cast .Usize i1).val = at! lo u.val := by
            rw [cast_u32_usize, hi1, at!_eq _ _ (by omega)]
          have hb1 : (UScalar.cast .Usize i1).val < cached.length := by
            rw [hi1v]; exact hcall
          step as ⟨v, hv⟩
          have hv' : v = cached.val[at! lo u.val]! := by
            rw [hv, ← getElem!_pos cached.val (UScalar.cast .Usize i1).val hb1, hi1v]
          simp only [alloc.vec.Vec.len_val, cursorEnd, hUt, ↓reduceIte]
          rw [hv']
          exact (hc1 hUt).1
        · rename_i huf
          have hUf : ¬ Unordered g u.val := fun h => huf (hU.mp h)
          step with Slice.index_usize_spec as ⟨e, he⟩
          simp only [cursorEnd, hUf, ↓reduceIte]
          rw [he, at!_eq _ _ (by omega)]
      intro en hen
      split
      · -- the frame's next child
        rename_i hlt
        have hlt' : at! ce (T.val - 1) < cursorEnd g (at! cn (T.val - 1)) := by
          rw [← hu, ← hedge, ← hen]; scalar_tac
        have hfc := frame_child p (k := T.val - 1) (by omega) hlt'
        rw [← hu, ← hedge] at hfc
        step with Usize.add_spec as ⟨e₁, he1⟩
        step with Slice.index_mut_usize_spec as ⟨xx, back, hxx, hback⟩
        have hrem1 : 1 ≤ sumUpTo (rem g cn ce) T.val := by
          have := sumUpTo_ge (rem g cn ce) (show T.val - 1 < T.val by omega)
          simp only [rem] at this ⊢
          omega
        have hwe : we.val + 1 ≤ Usize.max := by
          have := hroom.2.1; simp only [preEdges] at this; omega
        step with Usize.add_spec as ⟨we1, hwe1⟩
        obtain ⟨p1, hsum1⟩ := pre_step p (by omega) hT' top htop e₁ (by rw [he1, hedge]) hlt'
        rw [← hback] at p1 hsum1
        have hTc : T.val ≤ ce.length := by omega
        have hwk1 := walked_step hwk hTc top htop e₁ (by rw [he1, hedge])
        rw [← hback, ← hu, ← hedge] at hwk1
        have hroomk : Room g ⟨sc, cache, dc, dcache, we1, enc, cmp⟩ A
            (preEdges g node_scc marked lo cn (back e₁) T.val + B)
            (preCmps g node_scc marked lo) := by
          have := hroom.1; have := hroom.2.1; have := hroom.2.2
          refine ⟨by assumption, ?_, by assumption⟩
          simp only [preEdges] at *
          omega
        have hmeas : preMeasureS g node_scc marked (sc, cache, dc, dcache, lo, order, cached, cn,
              back e₁, wn, we1, enc, cmp, tie, L, T) <
            preMeasureS g node_scc marked (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn,
              we, enc, cmp, tie, L, T) := by
          simp only [preMeasureS, preMeasure]
          omega
        -- the next state, the cursor past the child, where the child is not visited
        have hkeep : Walked g node_scc marked W (Numbered lo) lo cached cn (back e₁) T.val →
            PreS g node_scc marked C A B N W (sc, cache, dc, dcache, lo, order, cached, cn,
              back e₁, wn, we1, enc, cmp, tie, L, T) ∧
            preMeasureS g node_scc marked (sc, cache, dc, dcache, lo, order, cached, cn,
              back e₁, wn, we1, enc, cmp, tie, L, T) <
            preMeasureS g node_scc marked (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn,
              we, enc, cmp, tie, L, T) :=
          fun hw => ⟨⟨p1, hmo, hroomk, hwn, hw⟩, hmeas⟩
        apply WP.spec_bind (Pₘ := fun (ci : Std.Usize) =>
          ci.val < g.kinds.length ∧ at! node_scc ci.val < marked.length ∧
            ci.val = childAt g lo cached u.val edge.val)
        · split
          · rename_i hut
            have hUt : Unordered g u.val := hU.mpr hut
            obtain ⟨e, h1, h2, h3⟩ := hfc.1 hUt
            have hok := hg.node _ hun'
            step with Slice.index_usize_spec as ⟨i2, hi2⟩
            simp only [lift, bind_ok]
            have hi2v : (UScalar.cast .Usize i2).val = at! lo u.val := by
              rw [cast_u32_usize, hi2, at!_eq _ _ (by omega)]
            have hb2 : (UScalar.cast .Usize i2).val < cached.length := by
              rw [hi2v]; exact hcall
            step as ⟨v, hv⟩
            have hvv : v = cached.val[at! lo u.val]! := by
              rw [hv, ← getElem!_pos cached.val (UScalar.cast .Usize i2).val hb2, hi2v]
            have hel : edge.val < v.val.length := by
              rw [hvv]
              have := (hc1 hUt).1
              simp only [alloc.vec.Vec.length] at this
              have h' : edge.val < degree g u.val := by
                have := hlt'; rw [← hu, ← hedge] at this
                simp only [cursorEnd, hUt, ↓reduceIte] at this; exact this
              omega
            have hel' : edge.val < v.length := hel
            step as ⟨c, hc⟩
            have hc' : c = (cached.val[at! lo u.val]!).val[edge.val]! := by
              rw [hc, ← getElem!_pos v.val edge.val hel, hvv]
            have hcv : (UScalar.cast .Usize c).val = at! g.edges e := by
              rw [cast_u32_usize, hc', h3]
            have hci : (UScalar.cast .Usize c).val = childAt g lo cached u.val edge.val := by
              rw [childAt, if_pos' hUt, cast_u32_usize, hc']
            refine ⟨by rw [hcv]; exact hok.2.2.2.2 e h1 h2,
              by rw [hcv]; exact hcl _ hun' (p.cyc _ hun' hnum).1 e h1 h2, hci⟩
          · rename_i huf
            have hUf : ¬ Unordered g u.val := fun h => huf (hU.mp h)
            obtain ⟨h1, h2⟩ := hfc.2 hUf
            have hok := hg.node _ hun'
            have hel := hok.2.2.2.1
            step with Slice.index_usize_spec as ⟨c, hc⟩
            have hcv : (UScalar.cast .Usize c).val = at! g.edges edge.val := by
              rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
            exact ⟨by rw [hcv]; exact hok.2.2.2.2 _ h1 h2,
              by rw [hcv]; exact hcl _ hun' (p.cyc _ hun' hnum).1 _ h1 h2,
              by rw [childAt, if_neg' hUf, hcv]⟩
        rintro ci ⟨hcn', hcm', hcia⟩
        rw [← hcia] at hwk1
        have hciS : ci.val < node_scc.length := by omega
        step with Slice.index_usize_spec as ⟨k, hk⟩
        simp only [lift, bind_ok]
        have hkv : (UScalar.cast .Usize k).val = at! node_scc ci.val := by
          rw [cast_u32_usize, hk, at!_eq _ _ hciS]
        have hkm : (UScalar.cast .Usize k).val < marked.length := by rw [hkv]; exact hcm'
        step with Slice.index_usize_spec as ⟨b, hb⟩
        split
        · rename_i hbt
          have hcyc : Cyc node_scc marked ci.val :=
            ⟨hcm', by rw [← hkv, ← get!_eq _ _ hkm, ← hb]; exact hbt⟩
          step with Slice.index_usize_spec as ⟨o, ho⟩
          split
          · -- a cyclic node not yet numbered: visit it, push its frame
            rename_i hoM
            have hnew : ¬ Numbered lo ci.val := by
              simp only [Numbered, not_not]
              rw [← at!_eq _ _ (by omega), ← ho, hoM, u32_max_val]
            have hLC' := pre_count_lt p hC hcn' hcyc hnew
            have hcostC : heapCost (degree g ci.val) ≤ preCmps g node_scc marked lo := by
              have := sumUpTo_ge (fun v => if Cyc node_scc marked v ∧ ¬ Numbered lo v then
                heapCost (degree g v) else 0) hcn'
              simp only [hcyc, hnew, not_false_eq_true, and_self, ↓reduceIte] at this
              exact this
            have hroomV : Room g ⟨sc, cache, dc, dcache, we1, enc, cmp⟩ 0 0
                (heapCost (degree g ci.val)) := hroomk.mono (Nat.zero_le _) (Nat.zero_le _) hcostC
            have hcaM : cached.val.length < Usize.max := by
              simp only [alloc.vec.Vec.length] at hcal; have := u32_le_usize; omega
            step with visit_cyclic_spec g hg ci hcn' node_scc marked dag_hashes
              ⟨sc, cache, dc, dcache, we1, enc, cmp⟩ lo order L cached tie hscc hcl hcm' hdag hmo
              hroomV hlol (by omega) hcaM
              as ⟨st, sc1, cache1, dc1, dcache1, lo1, ord1, ca1, we2, enc1, cmp1, tie1, hvis⟩
            obtain ⟨hst, hlo1, hord1, ⟨c, hca1, hc⟩, hsp⟩ := hvis
            have hbl : (back e₁).length = C := by rw [hback]; simp [hcel]
            step with Slice.update_spec as ⟨ce2, hce2⟩
            step with Slice.update_spec as ⟨cn2, hcn2⟩
            step with Usize.add_spec as ⟨T1, hT1⟩
            step with Usize.add_spec as ⟨L1, hL1⟩
            step with Usize.add_spec as ⟨wn1, hwn1⟩
            have hLv : (UScalar.cast .U32 L).val = L.val :=
              cast_u32_val L (by have := hg.nodes; omega)
            have pV := pre_visit hg p1 hLC' hCn ci hcn' hcyc hnew (UScalar.cast .U32 L) hLv L rfl
              c hc ca1 hca1 T rfl st hst
            have hN : ∀ v, Numbered (lo.set ci (UScalar.cast .U32 L)) v ↔
                v = ci.val ∨ Numbered lo v := by
              intro v
              simp only [Numbered, at!_set _ _ _ _ (show ci.val < lo.length by omega)]
              by_cases hv : v = ci.val
              · simp [hv, hLv]; have := hg.nodes; omega
              · simp [hv]
            have hTC : T.val < C := by omega
            have hwV := walked_visit p1 hTC ci hcn' hwk1 (UScalar.cast .U32 L) hN c ca1 hca1 T rfl st
              hst
            have hE := unnumbered_mark (degree g) hcn' hcyc hnew hN
            have hCm := unnumbered_mark (fun v => heapCost (degree g v)) hcn' hcyc hnew hN
            have hM := unnumbered_mark (fun v => degree g v + 2) hcn' hcyc hnew hN
            have hF := frames_push g hg (call_node := cn) (call_edge := back e₁) T rfl
              (by omega) (by omega) ci hcn' st hst
            have hr2 := hroomk.spend hsp hcostC
            rw [hlo1, hord1, hcn2, hce2]
            refine ⟨⟨by rw [hT1, hL1]; exact pV, hsp.ok hmo, ?_, ?_, by rw [hT1]; exact hwV⟩, ?_⟩
            · rw [hT1]
              refine ⟨hr2.1, ?_, ?_⟩
              · have := hr2.2.1
                simp only [preEdges] at this ⊢
                omega
              · have := hr2.2.2
                simp only [preCmps] at this ⊢
                omega
            · rw [hwn1, hL1]; omega
            · have := hmeas
              simp only [preMeasureS, preMeasure] at this ⊢
              rw [hT1]
              omega
          · -- already numbered
            rename_i hoM
            simp only [WP.spec_ok]
            have hnumd : Numbered lo ci.val := fun he => hoM (scalar_eq_of_val (by
              rw [ho, at!_eq _ _ (by omega), he, u32_max_val]))
            exact hkeep (hwk1.seen_mono fun c _ h => h.elim id fun h => by rw [h]; exact hnumd)
        · -- not cyclic
          rename_i hbf
          simp only [WP.spec_ok]
          refine hkeep (hwk1.seen_mono fun c hc h => h.elim id fun h => absurd ?_ hbf)
          rw [h] at hc
          rw [hb, get!_eq _ _ hkm, hkv]; exact hc.2
      · -- the frame finished: pop it
        rename_i hge
        have hend : cursorEnd g (at! cn (T.val - 1)) ≤ at! ce (T.val - 1) := by
          rw [← hu, ← hedge, ← hen]; scalar_tac
        obtain ⟨p2, hsum2⟩ := pre_pop p hT' hend
        have hwk2 := walked_pop hwk hend
        simp only [WP.spec_ok]
        rw [← htop] at p2 hsum2 hwk2
        refine ⟨⟨p2, hmo, ?_, hwn, hwk2⟩, ?_⟩
        · have := hroom.2.1
          refine ⟨hroom.1, ?_, hroom.2.2⟩
          simp only [preEdges] at this ⊢
          omega
        · simp only [preMeasureS, preMeasure]
          omega
    · rename_i hT0
      simp only [WP.spec_ok]
      exact ⟨⟨p, hmo, hroom, hwn, hwk⟩, by scalar_tac⟩
  · exact hs

/-- The roots loop's state. -/
abbrev RootState := Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
  Slice (Std.Array Std.U8 32#usize) × Slice Std.U32 × Slice Std.Usize ×
  alloc.vec.Vec (alloc.vec.Vec Std.U32) × Slice Std.Usize × Slice Std.Usize × Std.Usize ×
  Std.Usize × Std.U64 × Std.Usize × Bool × Std.Usize × Std.Usize × Std.Usize

/-- The roots before `ri` that reach a cycle. -/
def RootsBefore (node_scc : Slice Std.U32) (marked : Slice Bool) (roots : Slice Std.Usize) (ri : ℕ)
    (v : ℕ) : Prop :=
  Cyc node_scc marked v ∧ ∃ i < ri, at! roots i = v

def RootsDone (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (C A B N : ℕ) (roots : Slice Std.Usize) : RootState → Prop
  | (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, T, ri) =>
    PreS g node_scc marked C A B N (RootsBefore node_scc marked roots ri.val)
      (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, T) ∧
    T.val = 0 ∧ ri.val ≤ roots.length

/-- The preorder's result: its state with no frame. -/
abbrev PreResult := Std.Usize × Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
  Slice (Std.Array Std.U8 32#usize) × Slice Std.U32 × Slice Std.Usize ×
  alloc.vec.Vec (alloc.vec.Vec Std.U32) × Slice Std.Usize × Slice Std.Usize × Std.Usize ×
  Std.Usize × Std.U64 × Std.Usize × Bool

def PreDone (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (C A B N : ℕ) (W : ℕ → Prop) : PreResult → Prop
  | (L, sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie) =>
    PreS g node_scc marked C A B N W
      (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, 0#usize)

set_option maxHeartbeats 4000000 in
/-- `cyclic_preorder`'s loop over the roots: from each one that reaches a cycle and is not yet
numbered, the walk; the room it was given kept. -/
theorem preorder_roots_spec (g : cert.GraphView) (hg : ValidCsr g) (roots : Slice Std.Usize)
    (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (C A B N : ℕ)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hdag : dag_hashes.length = g.kinds.length)
    (hC : C = countUpTo (Cyc node_scc marked) g.kinds.length) (hCn : C ≤ g.kinds.length)
    (hroots : ∀ i < roots.length, at! roots i < g.kinds.length ∧
      at! node_scc (at! roots i) < marked.length)
    (sc : Slice Bool) (cache : Slice (Std.Array Std.U8 32#usize)) (dc : Slice Bool)
    (dcache : Slice (Std.Array Std.U8 32#usize)) (lo : Slice Std.U32) (order : Slice Std.Usize)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (cn ce : Slice Std.Usize)
    (wn we : Std.Usize) (enc : Std.U64) (cmp : Std.Usize) (tie : Bool) (L T ri : Std.Usize)
    (hs : RootsDone g node_scc marked C A B N roots
      (sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, T, ri)) :
    cert.cyclic_preorder_loop0 g.kinds g.payload_starts g.payload_ends g.payloads g.edge_starts
      g.edge_ends g.edges roots node_scc marked dag_hashes sc cache dc dcache lo order cached cn ce
      wn we enc cmp tie L T ri ⦃ r =>
      PreDone g node_scc marked C A B N (RootsBefore node_scc marked roots roots.length) r ⦄ := by
  have hn := hg.nodes
  have hES := hg.edge_starts
  unfold cert.cyclic_preorder_loop0
  apply loop.spec_decr_nat
    (fun s : RootState => roots.length - s.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.val)
    (RootsDone g node_scc marked C A B N roots)
  · rintro ⟨sc, cache, dc, dcache, lo, order, cached, cn, ce, wn, we, enc, cmp, tie, L, T, ri⟩
      ⟨⟨p, hmo, hroom, hwn, hwk⟩, hT0, hri⟩
    dsimp only at p hmo hroom hwn hwk hT0 hri ⊢
    unfold cert.cyclic_preorder_loop0.body
    dsimp only
    have hlol := p.lo_length
    have hcnl := p.cn_length
    have hcel := p.ce_length
    have hcal := p.cached_length
    have hol := p.order_length
    have hLC := pre_count_le p hC
    split
    · rename_i hlt
      have hlt' : ri.val < roots.length := by simpa [Slice.len] using hlt
      obtain ⟨hrn, hrm⟩ := hroots ri.val hlt'
      step with Slice.index_usize_spec as ⟨root, hroot_⟩
      have hroot : root.val = at! roots ri.val := by rw [hroot_, at!_eq _ _ hlt']
      rw [← hroot] at hrn hrm
      step with Usize.add_spec as ⟨ri1, hri1⟩
      step with Slice.index_usize_spec as ⟨k, hk⟩
      simp only [lift, bind_ok]
      have hkv : (UScalar.cast .Usize k).val = at! node_scc root.val := by
        rw [cast_u32_usize, hk, at!_eq _ _ (by omega)]
      have hkm : (UScalar.cast .Usize k).val < marked.length := by rw [hkv]; exact hrm
      step with Slice.index_usize_spec as ⟨b, hb⟩
      -- the roots before the next one numbered where this one is
      have hbefore : ∀ lo' : Slice Std.U32, (∀ v, Numbered lo v → Numbered lo' v) →
          (Cyc node_scc marked root.val → Numbered lo' root.val) →
          ∀ v, RootsBefore node_scc marked roots ri1.val v → Numbered lo' v := by
        rintro lo' hmono hthis v ⟨hc, i, hi, hiv⟩
        by_cases hir : i = ri.val
        · subst hir; rw [← hiv, ← hroot]; exact hthis (by rw [hroot, hiv]; exact hc)
        · exact hmono v (hwk.1 v ⟨hc, i, by omega, hiv⟩)
      have hkeep : (Cyc node_scc marked root.val → Numbered lo root.val) →
          RootsDone g node_scc marked C A B N roots (sc, cache, dc, dcache, lo, order,
          cached, cn, ce, wn, we, enc, cmp, tie, L, T, ri1) ∧
          roots.length - ri1.val < roots.length - ri.val :=
        fun h => ⟨⟨⟨p, hmo, hroom, hwn, hbefore lo (fun _ h => h) h, hwk.2⟩, hT0, by omega⟩,
          by omega⟩
      split
      · rename_i hbt
        have hcyc : Cyc node_scc marked root.val :=
          ⟨hrm, by rw [← hkv, ← get!_eq _ _ hkm, ← hb]; exact hbt⟩
        step with Slice.index_usize_spec as ⟨o, ho⟩
        split
        · rename_i hoM
          have hnew : ¬ Numbered lo root.val := by
            simp only [Numbered, not_not]
            rw [← at!_eq _ _ (by omega), ← ho, hoM, u32_max_val]
          have hLC' := pre_count_lt p hC hrn hcyc hnew
          have hcostC : heapCost (degree g root.val) ≤ preCmps g node_scc marked lo := by
            have := sumUpTo_ge (fun v => if Cyc node_scc marked v ∧ ¬ Numbered lo v then
              heapCost (degree g v) else 0) hrn
            simp only [hcyc, hnew, not_false_eq_true, and_self, ↓reduceIte] at this
            exact this
          have hroomV : Room g ⟨sc, cache, dc, dcache, we, enc, cmp⟩ 0 0
              (heapCost (degree g root.val)) :=
            hroom.mono (Nat.zero_le _) (Nat.zero_le _) hcostC
          have hcaM : cached.val.length < Usize.max := by
            simp only [alloc.vec.Vec.length] at hcal; have := u32_le_usize; omega
          step with visit_cyclic_spec g hg root hrn node_scc marked dag_hashes
            ⟨sc, cache, dc, dcache, we, enc, cmp⟩ lo order L cached tie hscc hcl hrm hdag hmo
            hroomV hlol (by omega) hcaM
            as ⟨st, sc1, cache1, dc1, dcache1, lo1, ord1, ca1, we2, enc1, cmp1, tie1, hvis⟩
          obtain ⟨hst, hlo1, hord1, ⟨c, hca1, hc⟩, hsp⟩ := hvis
          step with Slice.update_spec as ⟨ce2, hce2⟩
          step with Slice.update_spec as ⟨cn2, hcn2⟩
          step with Usize.add_spec as ⟨T1, hT1⟩
          step with Usize.add_spec as ⟨L1, hL1⟩
          step with Usize.add_spec as ⟨wn1, hwn1⟩
          have hLv : (UScalar.cast .U32 L).val = L.val := cast_u32_val L (by omega)
          have pV := pre_visit hg p hLC' hCn root hrn hcyc hnew (UScalar.cast .U32 L) hLv L rfl
            c hc ca1 hca1 T rfl st hst
          have hN : ∀ v, Numbered (lo.set root (UScalar.cast .U32 L)) v ↔
              v = root.val ∨ Numbered lo v := by
            intro v
            simp only [Numbered, at!_set _ _ _ _ (show root.val < lo.length by omega)]
            by_cases hv : v = root.val
            · simp [hv, hLv]; omega
            · simp [hv]
          have hTC : T.val < C := by omega
          have hwV := walked_visit p hTC root hrn (hwk.seen_mono fun _ _ h => Or.inl h)
            (UScalar.cast .U32 L) hN c ca1 hca1 T rfl st hst
          have hE := unnumbered_mark (degree g) hrn hcyc hnew hN
          have hCm := unnumbered_mark (fun v => heapCost (degree g v)) hrn hcyc hnew hN
          have hF := frames_push g hg (call_node := cn) (call_edge := ce) T rfl (by omega)
            (by omega) root hrn st hst
          have hr2 := hroom.spend hsp hcostC
          have hS1 : PreS g node_scc marked C A B N (Numbered lo1) (sc1, cache1, dc1, dcache1, lo1, ord1, ca1,
              cn2, ce2, wn1, we2, enc1, cmp1, tie1, L1, T1) := by
            rw [hlo1, hord1, hcn2, hce2]
            refine ⟨by rw [hT1, hL1]; exact pV, hsp.ok hmo, ?_, ?_, fun _ h => h,
              by rw [hT1]; exact hwV.2⟩
            · rw [hT1]
              refine ⟨hr2.1, ?_, ?_⟩
              · have := hr2.2.1
                simp only [preEdges] at this ⊢
                omega
              · have := hr2.2.2
                simp only [preCmps] at this ⊢
                omega
            · rw [hwn1, hL1]; omega
          apply WP.spec_bind (preorder_inner_spec g hg node_scc marked dag_hashes C A B N _ hscc hcl
            hdag hC hCn _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hS1)
          rintro ⟨sc3, cache3, dc3, dcache3, lo3, ord3, ca3, cn3, ce3, wn3, we3, enc3, cmp3,
            tie3, L3, T3⟩ ⟨hS3, hT3⟩
          dsimp only at hS3 hT3 ⊢
          simp only [Std.uncurry_apply_pair, WP.spec_ok]
          obtain ⟨p3, hmo3, hroom3, hwn3, hwk3⟩ := hS3
          have hlo1n : ∀ v, Numbered lo1 v ↔ v = root.val ∨ Numbered lo v := by rw [hlo1]; exact hN
          exact ⟨⟨⟨p3, hmo3, hroom3, hwn3, hbefore lo3
            (fun v h => hwk3.1 v ((hlo1n v).mpr (Or.inr h)))
            (fun _ => hwk3.1 _ ((hlo1n _).mpr (Or.inl rfl))), hwk3.2⟩, hT3, by omega⟩, by omega⟩
        · rename_i hoM
          simp only [WP.spec_ok]
          exact hkeep fun _ he => hoM (scalar_eq_of_val (by
            rw [ho, at!_eq _ _ (by omega), he, u32_max_val]))
      · rename_i hbf
        simp only [WP.spec_ok]
        exact hkeep fun hc => absurd (by rw [hb, get!_eq _ _ hkm, hkv]; exact hc.2) hbf
    · rename_i hge
      have hri' : ri.val = roots.length := by simp only [Slice.len] at hge; scalar_tac
      simp only [WP.spec_ok]
      have hT0' : T = 0#usize := by scalar_tac
      rw [hT0'] at p hroom hwk
      rw [hri'] at hwk
      exact ⟨p, hmo, hroom, hwn, hwk⟩
  · exact hs

/-- `cyclic_preorder(g, roots, …)` from nothing numbered: the nodes reaching a cycle numbered,
listed and their children cached, within the room it was given. -/
@[step]
theorem cyclic_preorder_spec (g : cert.GraphView) (hg : ValidCsr g) (roots : Slice Std.Usize)
    (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (C A B N : ℕ)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hdag : dag_hashes.length = g.kinds.length)
    (hC : C = countUpTo (Cyc node_scc marked) g.kinds.length) (hCn : C ≤ g.kinds.length)
    (hroots : ∀ i < roots.length, at! roots i < g.kinds.length ∧
      at! node_scc (at! roots i) < marked.length)
    (m : Memo) (lo : Slice Std.U32) (order : Slice Std.Usize)
    (cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)) (cn ce : Slice Std.Usize) (wn : Std.Usize)
    (tie : Bool) (hmo : MemoOk g m) (hlol : lo.length = g.kinds.length)
    (hnone : ∀ v < g.kinds.length, at! lo v = U32.max) (hol : order.length = C)
    (hcal : cached.val = []) (hcnl : cn.length = C) (hcel : ce.length = C)
    (hroom : Room g m A
      (sumUpTo (fun v => if Cyc node_scc marked v then degree g v else 0) g.kinds.length + B)
      (sumUpTo (fun v => if Cyc node_scc marked v then heapCost (degree g v) else 0)
        g.kinds.length))
    (hwn : wn.val + C + N ≤ Usize.max) :
    cert.cyclic_preorder g roots node_scc marked dag_hashes m.sc m.cache m.dc m.dcache lo order
      cached cn ce wn m.we m.enc m.cmp tie ⦃ r =>
      PreDone g node_scc marked C A B N (RootsBefore node_scc marked roots roots.length) r ⦄ := by
  have hV : ∀ v < g.kinds.length, ¬ Numbered lo v := fun v hv h => h (hnone v hv)
  have hun : ∀ (f : ℕ → ℕ), sumUpTo (fun v => if Cyc node_scc marked v ∧ ¬ Numbered lo v then
      f v else 0) g.kinds.length =
      sumUpTo (fun v => if Cyc node_scc marked v then f v else 0) g.kinds.length :=
    fun f => sumUpTo_congr _ fun v hv => by simp [hV v hv]
  have h0 : (0#usize : Std.Usize).val = 0 := by simp
  unfold cert.cyclic_preorder
  apply preorder_roots_spec g hg roots node_scc marked dag_hashes C A B N hscc hcl hdag hC hCn
    hroots
  refine ⟨⟨?_, hmo, ?_, ?_, ?_, fun v hv h => absurd h (hV v hv)⟩, h0, by rw [h0]; omega⟩
  · exact {
      lo_length := hlol, order_length := hol, cn_length := hcnl, ce_length := hcel,
      cached_length := by simp [alloc.vec.Vec.length, hcal]
      numbered := by rw [h0]; exact (countUpTo_none hV).symm
      lo_lt := fun v hv h => absurd h (hV v hv)
      order_ok := fun k hk => absurd hk (by rw [h0]; omega)
      cyc := fun v hv h => absurd h (hV v hv)
      frames := by rw [h0]
      frame := fun k hk => absurd hk (by rw [h0]; omega) }
  · refine ⟨hroom.1, ?_, ?_⟩
    · have := hroom.2.1
      simp only [preEdges, hun, h0, sumUpTo_zero, Nat.add_zero]
      exact this
    · have := hroom.2.2
      simp only [preCmps, hun (fun v => heapCost (degree g v))]
      exact this
  · rw [h0]; omega
  · rintro v ⟨-, i, hi, -⟩; rw [h0] at hi; omega

end Rime.Canon
