import Aeneas

/-!
# Reachability and strongly connected components, apart from any algorithm

The specification Tarjan's pass (`rime_canon::cert::tarjan_multi_root`) is proved against: the
vertices reachable from the roots along the edge relation, partitioned into their strongly
connected components (classes of mutual reachability), numbered in reverse topological order (an
edge never leads to a component numbered higher).
-/

namespace Rime.Canon

open Relation

variable {α : Type*}

/-- `u` and `v` reach each other. -/
def MutReach (R : α → α → Prop) (u v : α) : Prop :=
  ReflTransGen R u v ∧ ReflTransGen R v u

theorem MutReach.refl (R : α → α → Prop) (u : α) : MutReach R u u :=
  ⟨ReflTransGen.refl, ReflTransGen.refl⟩

theorem MutReach.symm {R : α → α → Prop} {u v : α} (h : MutReach R u v) : MutReach R v u :=
  ⟨h.2, h.1⟩

theorem MutReach.trans {R : α → α → Prop} {u v w : α} (h₁ : MutReach R u v)
    (h₂ : MutReach R v w) : MutReach R u w :=
  ⟨h₁.1.trans h₂.1, h₂.2.trans h₁.2⟩

theorem mutReach_equivalence (R : α → α → Prop) : Equivalence (MutReach R) :=
  ⟨MutReach.refl R, MutReach.symm, MutReach.trans⟩

/-- Reachable from one of `roots`. -/
def Reachable (R : α → α → Prop) (roots : List α) (v : α) : Prop :=
  ∃ r ∈ roots, ReflTransGen R r v

theorem Reachable.step {R : α → α → Prop} {roots : List α} {u v : α} (hu : Reachable R roots u)
    (h : R u v) : Reachable R roots v := by
  obtain ⟨r, hr, hru⟩ := hu
  exact ⟨r, hr, hru.tail h⟩

/-- `scc` numbers the vertices reachable from `roots` by strongly connected component: two share a
number exactly when they reach each other, and an edge never leads to a higher number (reverse
topological order); `count` numbers are used, each by some reachable vertex. -/
structure SccNumbering (R : α → α → Prop) (roots : List α) (scc : α → ℕ) (count : ℕ) : Prop where
  same : ∀ u v, Reachable R roots u → Reachable R roots v → (scc u = scc v ↔ MutReach R u v)
  reverse_topological : ∀ u v, Reachable R roots u → R u v → scc v ≤ scc u
  bounded : ∀ v, Reachable R roots v → scc v < count
  onto : ∀ k < count, ∃ v, Reachable R roots v ∧ scc v = k

/-- Within one numbering, a vertex's component is strictly above those of the components its edges
leave it for. -/
theorem SccNumbering.lt_of_edge {R : α → α → Prop} {roots : List α} {scc : α → ℕ} {count : ℕ}
    (h : SccNumbering R roots scc count) {u v : α} (hu : Reachable R roots u) (huv : R u v)
    (hvu : ¬ ReflTransGen R v u) : scc v < scc u := by
  have hle := h.reverse_topological u v hu huv
  have hne : scc v ≠ scc u := by
    intro heq
    have := (h.same v u (hu.step huv) hu).mp heq
    exact hvu this.1
  omega

end Rime.Canon
