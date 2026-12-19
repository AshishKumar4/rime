import Rime.Algebra.Pass

/-!
# Each root reads only the sides of state its phase does

`node_sides_spec`: the kernel computes every node's sides once, each `readsOf`. `root_nodes_spec`:
it lists `rootNodes`. `phases_ok_spec`: it accepts exactly when each root reads within its phase's
sides. `type_term_dag_spec`: the typing pass returns every node's type when the DAG is `TermTyped`
(JAX's typing, the frozen roots, the phases), and accepts every DAG that is.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel

/-! ## The specification's reads -/

theorem foldl_congr_mem {α β : Type} (f g : β → α → β) (l : List α)
    (h : ∀ a ∈ l, ∀ b, f b a = g b a) (b : β) : l.foldl f b = l.foldl g b := by
  induction l generalizing b with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [h x (by simp), ih (fun a ha => h a (by simp [ha]))]

/-- On a well laid out DAG, node `i` reads its own sides and its children's. -/
theorem readsOf_eq (dag : CheckedDag) (i : ℕ) (hc : ∀ k ∈ childrenOf dag i, k < i) :
    readsOf dag i = (childrenOf dag i).foldl (fun acc k => sdOr acc (readsOf dag k))
      (match dag.ops.val[i]? with
       | some op => ownSides dag op (childrenOf dag i)
       | none => (false, false)) := by
  rw [readsOf]
  exact foldl_congr_mem _ _ _ (fun k hk b => by simp [hc k hk]) _

/-! ## One node's sides -/

theorem joined_eq (a b : Sides) :
    joined a b = ok { first := a.first || b.first, second := a.second || b.second } := by
  unfold joined
  obtain ⟨a1, a2⟩ := a
  obtain ⟨b1, b2⟩ := b
  cases a1 <;> cases a2 <;> simp

theorem within_eq (g a : Sides) : within g a = ok (withinS (sd g) (sd a)) := by
  obtain ⟨g1, g2⟩ := g
  obtain ⟨a1, a2⟩ := a
  cases g1 <;> cases g2 <;> cases a1 <;> cases a2 <;> rfl

/-- The sides a side atom `v` names. -/
theorem side_sides (v : Std.I64) :
    sd { first := decide (v = 0#i64), second := decide (v = 1#i64) } =
      (decide (v.val = 0), decide (v.val = 1)) := by
  have e0 : v = 0#i64 ↔ v.val = 0 :=
    ⟨fun e => by subst e; simp, fun e => IScalar.eq_of_val_eq (by simp [e])⟩
  have h₁ : v = 1#i64 ↔ v.val = 1 :=
    ⟨fun e => by subst e; simp, fun e => IScalar.eq_of_val_eq (by simp [e])⟩
  simp only [sd, Prod.mk.injEq, decide_eq_decide]
  exact ⟨e0, h₁⟩

theorem no_sides : sd { first := decide ((-1)#i64 = 0#i64), second := decide ((-1)#i64 = 1#i64) } =
    (false, false) := by
  rw [side_sides]
  simp

set_option hygiene false in
/-- A state or held node's side, read from its side atom. -/
macro "atom_sides_arm" : tactic => `(tactic| (
  dsimp only
  by_cases h2 : ch.length = 2
  · obtain ⟨a, b, hl⟩ := List.length_eq_two.mp h2
    rw [if_pos' ((len_eq_iff' ch 2#usize).mpr (by simpa using h2))]
    step with Slice.index_usize_spec as ⟨i1, hi1⟩
    obtain rfl : i1 = b := by simp [hi1, hl]
    have hb : i1.val < dag.ops.length := hch i1 (by simp [hl])
    step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
    have hdims : dims ch = [a.val, i1.val] := by simp [dims, hl]
    rw [hdims]
    dsimp only
    rw [List.getElem?_eq_getElem (show i1.val < dag.ops.val.length from hb), ← hco]
    cases co <;> simp only [bind_ok, WP.spec_ok, side_sides] <;> rfl
  · rw [if_neg' (fun e => h2 (by simpa using (len_eq_iff' ch 2#usize).mp e))]
    simp only [bind_ok, WP.spec_ok, no_sides]
    split
    · rename_i x k hk
      exact absurd (by rw [← dims_length, hk]; rfl) h2
    · rfl))

theorem own_sides_spec (dag : CheckedDag) (op : CheckedOp) (ch : Slice Std.Usize)
    (hch : ∀ x ∈ ch.val, x.val < dag.ops.length) :
    own_sides dag op ch ⦃ s => sd s = ownSides dag op (dims ch) ⦄ := by
  unfold own_sides ownSides
  cases op
  case TermState => atom_sides_arm
  case TermHeld => atom_sides_arm
  all_goals simp only [bind_ok, WP.spec_ok, no_sides]

/-! ## Every node's sides -/

/-- `node_sides`'s inner loop: the sides read so far, from `r` and the children before `k`. -/
def SidesFolded (reads : alloc.vec.Vec Sides) (ch : Slice Std.Usize) (r : Sides) :
    Sides × Std.Usize → Prop
  | (r1, k) => k.val ≤ ch.length ∧
    sd r1 = ((dims ch).take k.val).foldl (fun acc x => sdOr acc (sd reads.val[x]!)) (sd r)

theorem node_sides_inner_spec (reads : alloc.vec.Vec Sides) (ch : Slice Std.Usize) (r : Sides)
    (hch : ∀ x ∈ ch.val, x.val < reads.length) :
    node_sides_loop0_loop0 reads ch r 0#usize ⦃ s =>
      sd s = (dims ch).foldl (fun acc x => sdOr acc (sd reads.val[x]!)) (sd r) ⦄ := by
  unfold node_sides_loop0_loop0
  apply loop.spec_decr_nat (fun (st : Sides × Std.Usize) => ch.length - st.2.val)
    (SidesFolded reads ch r)
  · rintro ⟨r1, k⟩ ⟨hk, hr1⟩
    dsimp only at hk hr1 ⊢
    unfold node_sides_loop0_loop0.body
    have hdl : (dims ch).length = ch.length := dims_length ch
    by_cases hlt : k.val < ch.length
    · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨x, hx⟩
      have hxr : x.val < reads.length := hch x (by rw [hx]; exact List.getElem_mem _)
      step with alloc.vec.Vec.index_usize_spec as ⟨s, hs⟩
      rw [joined_eq]
      simp only [bind_ok]
      step as ⟨k1, hk1⟩
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      have hkd : k.val < (dims ch).length := by omega
      rw [hk1, take_succ_of_lt _ _ hkd, List.foldl_append, ← hr1]
      have hdx : (dims ch)[k.val] = x.val := by simp [dims, hx]
      rw [hdx, List.foldl_cons, List.foldl_nil,
        getElem!_pos reads.val x.val (show x.val < reads.val.length from hxr), ← hs]
      rfl
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      rw [hr1, List.take_of_length_le (by omega)]
  · exact ⟨by simp, by simp⟩

/-- `node_sides`'s outer loop: the sides of every node before `i`. -/
def SidesRead (dag : CheckedDag) : alloc.vec.Vec Sides × Std.Usize → Prop
  | (reads, i) => i.val ≤ dag.ops.length ∧
    reads.val.map sd = (List.range i.val).map (readsOf dag)

theorem node_sides_spec (dag : CheckedDag) (hlay : Layout dag) :
    node_sides dag ⦃ reads => reads.val.map sd = (List.range dag.ops.length).map (readsOf dag) ⦄ := by
  unfold node_sides node_sides_loop0
  obtain ⟨hrt, hsp, hlen, hsp1, hkids⟩ := hlay
  have hipl' : dag.child_indptr.length = dag.child_indptr.val.length := rfl
  have hipv : (vdims dag.child_indptr).length = dag.ops.length + 1 := by simp [vdims]; exact hlen
  have hip_get : ∀ j, j < dag.child_indptr.length →
      (dag.child_indptr.val[j]!).val = (vdims dag.child_indptr)[j]! := by
    intro j hj
    rw [getElem!_pos dag.child_indptr.val j hj,
      getElem!_pos (vdims dag.child_indptr) j (by rw [hipv]; omega)]
    simp [vdims]
  apply loop.spec_decr_nat (fun (st : alloc.vec.Vec Sides × Std.Usize) =>
    dag.ops.length - st.2.val) (SidesRead dag)
  · rintro ⟨reads, i⟩ ⟨hi, hr⟩
    dsimp only at hi hr ⊢
    unfold node_sides_loop0.body
    have hrl : reads.val.length = i.val := by
      have := congrArg List.length hr; simpa using this
    by_cases hlt : i.val < dag.ops.length
    swap
    · rw [if_neg' (fun h => hlt (by
        have := (UScalar.lt_equiv _ _).mp h; rwa [alloc.vec.Vec.len_val] at this))]
      simp only [WP.spec_ok]
      rw [hr, show i.val = dag.ops.length by omega]
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hlt))]
    step with alloc.vec.Vec.index_usize_spec as ⟨s0, hs0⟩
    step as ⟨i1, hi1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨s1, hs1⟩
    have hs0v : s0.val = (vdims dag.child_indptr)[i.val]! := by
      rw [← hip_get i.val (by omega), getElem!_pos dag.child_indptr.val i.val (by omega), hs0]
    have hs1v : s1.val = (vdims dag.child_indptr)[i.val + 1]! := by
      rw [← hi1, ← hip_get i1.val (by omega),
        getElem!_pos dag.child_indptr.val i1.val (by omega), hs1]
    have hle : s0.val ≤ s1.val := by
      rw [hs0v, hs1v]; exact spans_mono hsp _ (by rw [hipv]; omega)
    have hend : s1.val ≤ dag.child_indices.length := by
      rw [hs1v]; exact spans_le_last hsp _ (by omega)
    step with alloc.vec.Vec.index_Range_spec as ⟨ch, hch, hchl⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨op, hop⟩
    have hdims : dims ch = childrenOf dag i.val :=
      slice_children dag i.val s0 s1 hs0v hs1v ch hch
    have hbelow : ∀ x ∈ ch.val, x.val < i.val := by
      intro x hx
      have hx' : x.val ∈ dims ch := List.mem_map_of_mem hx
      rw [hdims] at hx'
      exact hkids i.val hlt x.val hx'
    step with own_sides_spec dag op ch (fun x hx => by have := hbelow x hx; omega) as ⟨r, hr0⟩
    step with node_sides_inner_spec reads ch r
      (fun x hx => by have := hbelow x hx; show x.val < reads.val.length; omega) as ⟨r1, hr1⟩
    have hpush : reads.val.length < Usize.max := by
      have := dag.ops.property
      have : dag.ops.length = dag.ops.val.length := rfl
      omega
    step with alloc.vec.Vec.push_spec as ⟨reads1, hreads1⟩
    step as ⟨i5, hi5⟩
    refine ⟨⟨by omega, ?_⟩, by omega⟩
    rw [hreads1, List.map_append, hr, hi5, List.range_succ, List.map_append]
    congr 1
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true]
    rw [hr1, hr0, hdims, readsOf_eq dag i.val (hkids i.val hlt),
      List.getElem?_eq_getElem (show i.val < dag.ops.val.length from hlt), ← hop]
    dsimp only
    refine foldl_congr_mem _ _ _ (fun x hx b => ?_) _
    have hxi : x < i.val := hkids i.val hlt x hx
    have hget := congrArg (fun L => L[x]?) hr
    simp only [List.getElem?_map, List.getElem?_range hxi] at hget
    rw [List.getElem?_eq_getElem (show x < reads.val.length by omega)] at hget
    simp only [Option.map_some, Option.some.injEq] at hget
    rw [getElem!_pos reads.val x (by omega), hget]
  · exact ⟨by simp, by simp⟩

/-! ## The roots -/

/-- `within_each`'s loop: the roots before `j` read within their phases' sides. -/
def WithinUpTo (reads : Slice Sides) (roots : Slice Std.Usize) (allowed : Slice Sides)
    (j : Std.Usize) : Prop :=
  j.val ≤ roots.length ∧
    ∀ k < j.val, withinS (sd reads.val[roots.val[k]!.val]!) (sd allowed.val[k]!) = true

theorem within_each_spec (reads : Slice Sides) (roots : Slice Std.Usize) (allowed : Slice Sides)
    (hr : ∀ x ∈ roots.val, x.val < reads.length) :
    within_each reads roots allowed ⦃ b => (b = true ↔ roots.length = allowed.length ∧
      ∀ j < allowed.length,
        withinS (sd reads.val[roots.val[j]!.val]!) (sd allowed.val[j]!) = true) ⦄ := by
  unfold within_each
  have hrl : roots.length = roots.val.length := rfl
  have hal : allowed.length = allowed.val.length := rfl
  by_cases hn : roots.length = allowed.length
  swap
  · rw [if_pos' ((len_bne_iff' roots allowed).mpr hn)]
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff, not_and]
    exact fun h => absurd h hn
  rw [if_neg' (fun h => (len_bne_iff' roots allowed).mp h hn)]
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => WithinUpTo reads roots allowed j ∧
    (j.val < roots.length →
      withinS (sd reads.val[roots.val[j.val]!.val]!) (sd allowed.val[j.val]!) = false))
  · unfold within_each_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => roots.length - j.val)
      (WithinUpTo reads roots allowed)
    · rintro j ⟨hj, hall⟩
      unfold within_each_loop.body
      by_cases hlt : j.val < roots.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxr : x.val < reads.length := hr x (by rw [hx]; exact List.getElem_mem _)
        step with Slice.index_usize_spec as ⟨s, hs⟩
        step with Slice.index_usize_spec as ⟨a, ha⟩
        rw [within_eq]
        simp only [bind_ok]
        have hget : withinS (sd reads.val[roots.val[j.val]!.val]!) (sd allowed.val[j.val]!) =
            withinS (sd s) (sd a) := by
          rw [getElem!_pos roots.val j.val (by omega), ← hx,
            getElem!_pos reads.val x.val (by omega), ← hs,
            getElem!_pos allowed.val j.val (by omega), ← ha]
        by_cases hw : withinS (sd s) (sd a) = true
        · rw [if_pos' hw]
          step as ⟨j1, hj1⟩
          refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
          by_cases hkj : k = j.val
          · rw [hkj, hget]; exact hw
          · exact hall k (by omega)
        · rw [if_neg' hw]
          simp only [WP.spec_ok]
          exact ⟨⟨hj, hall⟩, fun _ => by rw [hget]; simpa using hw⟩
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨⟨hj, hall⟩, fun h => absurd h hlt⟩
    · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩
  · rintro j ⟨⟨hj, hall⟩, hstop⟩
    simp only [WP.spec_ok, decide_eq_true_iff]
    rw [usize_eq_iff, Slice.len_val]
    constructor
    · intro hjr
      exact ⟨hn, fun k hk => hall k (by omega)⟩
    · rintro ⟨-, hall'⟩
      by_contra hne
      have := hstop (by omega)
      rw [hall' j.val (by omega)] at this
      cases this

/-- The sides node `x` reads, by the kernel's list of every node's sides. -/
theorem reads_get (dag : CheckedDag) (reads : alloc.vec.Vec Sides)
    (hr : reads.val.map sd = (List.range dag.ops.length).map (readsOf dag)) (x : ℕ)
    (hx : x < dag.ops.length) : sd reads.val[x]! = readsOf dag x := by
  have hl : reads.val.length = dag.ops.length := by
    have := congrArg List.length hr; simpa using this
  have hget := congrArg (fun L => L[x]?) hr
  simp only [List.getElem?_map, List.getElem?_range hx] at hget
  rw [List.getElem?_eq_getElem (show x < reads.val.length by omega)] at hget
  simp only [Option.map_some, Option.some.injEq] at hget
  rw [getElem!_pos reads.val x (by omega), hget]

theorem phases_ok_spec (dag : CheckedDag) (hlay : Layout dag) (allowed : Slice Sides) :
    phases_ok dag allowed ⦃ b => (b = true ↔ (rootNodes dag).length = allowed.length ∧
      ∀ j < allowed.length,
        withinS (readsOf dag (rootNodes dag)[j]!) (sd allowed.val[j]!) = true) ⦄ := by
  have hlay' := hlay
  obtain ⟨hrt, hsp, hlen, hsp1, hkids⟩ := hlay'
  have hipl' : dag.child_indptr.length = dag.child_indptr.val.length := rfl
  have hipv : (vdims dag.child_indptr).length = dag.ops.length + 1 := by simp [vdims]; exact hlen
  have hip_get : ∀ j, j < dag.child_indptr.length →
      (dag.child_indptr.val[j]!).val = (vdims dag.child_indptr)[j]! := by
    intro j hj
    rw [getElem!_pos dag.child_indptr.val j hj,
      getElem!_pos (vdims dag.child_indptr) j (by rw [hipv]; omega)]
    simp [vdims]
  have hal : allowed.length = allowed.val.length := rfl
  unfold phases_ok rootNodes
  step with node_sides_spec dag hlay as ⟨reads, hreads⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
  rw [List.getElem?_eq_getElem (show dag.root.val < dag.ops.val.length from hrt), ← hco]
  cases co
  case TermBundle =>
    dsimp only
    step with alloc.vec.Vec.index_usize_spec as ⟨s0, hs0⟩
    step as ⟨r1, hr1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨s1, hs1⟩
    have hs0v : s0.val = (vdims dag.child_indptr)[dag.root.val]! := by
      rw [← hip_get dag.root.val (by omega),
        getElem!_pos dag.child_indptr.val dag.root.val (by omega), hs0]
    have hs1v : s1.val = (vdims dag.child_indptr)[dag.root.val + 1]! := by
      rw [← hr1, ← hip_get r1.val (by omega),
        getElem!_pos dag.child_indptr.val r1.val (by omega), hs1]
    have hle : s0.val ≤ s1.val := by
      rw [hs0v, hs1v]; exact spans_mono hsp _ (by rw [hipv]; omega)
    have hend : s1.val ≤ dag.child_indices.length := by
      rw [hs1v]; exact spans_le_last hsp _ (by omega)
    step with alloc.vec.Vec.index_Range_spec as ⟨kids, hkch, hkl⟩
    have hkd : dims kids = childrenOf dag dag.root.val :=
      slice_children dag dag.root.val s0 s1 hs0v hs1v kids hkch
    rw [← hkd]
    rcases hk : kids.val with _ | ⟨v, rest⟩
    · have he : dims kids = [] := by simp [dims, hk]
      have hk0 : kids.length = 0 := by show kids.val.length = 0; rw [hk]; rfl
      rw [he]
      simp only [core.slice.Slice.is_empty, hk0, decide_true, bind_ok, ↓reduceIte, WP.spec_ok,
        List.length_nil, decide_eq_true_iff]
      constructor
      · intro h
        exact ⟨h.symm, fun j hj => absurd hj (by omega)⟩
      · rintro ⟨h, -⟩
        exact h.symm
    · have hd : dims kids = v.val :: rest.map (·.val) := by simp [dims, hk]
      have hk0 : ¬ kids.length = 0 := by show ¬ kids.val.length = 0; rw [hk]; simp
      rw [hd]
      dsimp only
      simp only [core.slice.Slice.is_empty, hk0, decide_false, bind_ok, Bool.false_eq_true,
        ↓reduceIte]
      step with Slice.index_usize_spec as ⟨v1, hv1⟩
      obtain rfl : v1 = v := by simp [hv1, hk]
      have hvr : v1.val < dag.root.val :=
        hkids dag.root.val hrt v1.val (by rw [← hkd, hd]; exact List.mem_cons_self)
      step with alloc.vec.Vec.index_usize_spec as ⟨t0, ht0⟩
      step as ⟨v2, hv2⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨t1, ht1⟩
      have ht0v : t0.val = (vdims dag.child_indptr)[v1.val]! := by
        rw [← hip_get v1.val (by omega), getElem!_pos dag.child_indptr.val v1.val (by omega), ht0]
      have ht1v : t1.val = (vdims dag.child_indptr)[v1.val + 1]! := by
        rw [← hv2, ← hip_get v2.val (by omega),
          getElem!_pos dag.child_indptr.val v2.val (by omega), ht1]
      have hle' : t0.val ≤ t1.val := by
        rw [ht0v, ht1v]; exact spans_mono hsp _ (by rw [hipv]; omega)
      have hend' : t1.val ≤ dag.child_indices.length := by
        rw [ht1v]; exact spans_le_last hsp _ (by omega)
      step with alloc.vec.Vec.index_Range_spec as ⟨elems, hech, hel⟩
      have hed : dims elems = childrenOf dag v1.val :=
        slice_children dag v1.val t0 t1 ht0v ht1v elems hech
      have helt : ∀ x ∈ elems.val, x.val < v1.val := by
        intro x hx
        have hx' : x.val ∈ dims elems := List.mem_map_of_mem hx
        rw [hed] at hx'
        exact hkids v1.val (by omega) x.val hx'
      have hrl : reads.val.length = dag.ops.length := by
        have := congrArg List.length hreads; simpa using this
      apply WP.spec_mono (within_each_spec (alloc.vec.Vec.deref reads) elems allowed
        (fun x hx => by
          have := helt x hx
          show x.val < (alloc.vec.Vec.deref reads).val.length
          rw [slice_val_deref]; omega))
      intro b hb
      rw [hb, ← hed, dims_length]
      refine and_congr_right (fun hlen' => forall_congr' (fun j => imp_congr_right (fun hj => ?_)))
      have hje : j < elems.val.length := by have : elems.length = elems.val.length := rfl; omega
      have hx : elems.val[j]!.val < dag.ops.length := by
        have := helt elems.val[j]! (by rw [getElem!_pos elems.val j hje]; exact List.getElem_mem _)
        omega
      rw [slice_val_deref, reads_get dag reads hreads _ hx]
      simp [dims, getElem!_pos elems.val j hje,
        getElem!_pos (elems.val.map (·.val)) j (by simpa using hje)]
  all_goals
    dsimp only
    have hrl : reads.val.length = dag.ops.length := by
      have := congrArg List.length hreads; simpa using this
    by_cases h1 : allowed.length = 1
    · rw [if_pos' ((len_eq_iff' allowed 1#usize).mpr (by simpa using h1))]
      have hrr : dag.root.val < reads.length := by
        show dag.root.val < reads.val.length; omega
      step with alloc.vec.Vec.index_usize_spec as ⟨s, hs⟩
      step with Slice.index_usize_spec as ⟨a, ha⟩
      rw [within_eq]
      simp only [WP.spec_ok]
      have hsr : sd s = readsOf dag dag.root.val := by
        rw [← reads_get dag reads hreads _ hrt, getElem!_pos reads.val _ (by omega), hs]
      have ha0 : allowed.val[0]! = a := by rw [getElem!_pos allowed.val 0 (by omega), ha]
      constructor
      · intro hw
        refine ⟨by simp; omega, fun j hj => ?_⟩
        obtain rfl : j = 0 := by omega
        simpa [ha0, hsr] using hw
      · rintro ⟨-, hall⟩
        have := hall 0 (by omega)
        simpa [ha0, hsr] using this
    · rw [if_neg' (fun e => h1 (by simpa using (len_eq_iff' allowed 1#usize).mp e))]
      simp only [WP.spec_ok, List.length_singleton, Bool.false_eq_true, false_iff, not_and]
      exact fun h => absurd h.symm h1

/-! ## The typing pass -/

/-- The typing pass returns every node's type when the DAG is typed by JAX's rules (layout, every
node, roots) and each root reads only the sides of state its phase does, and accepts every DAG
that is. -/
theorem type_term_dag_spec (dag : CheckedDag) (c : TermContract) :
    type_term_dag dag c ⦃ r =>
      (∀ ts, r = .Ok ts → TermTyped dag c (ts.val.map ty)) ∧
      ((∃ tys, TermTyped dag c tys) → ∃ ts, r = .Ok ts) ⦄ := by
  unfold type_term_dag
  step with type_nodes_spec as ⟨r, hsound, hcomplete⟩
  rcases r with ts | e
  swap
  · simp only [branch_err, bind_ok, from_residual_err]
    rw [WP.spec_ok]
    refine ⟨(fun ts h => by cases h), fun tys ht => ?_⟩
    unfold TermTyped at ht
    obtain ⟨hp, hrt, -⟩ := ht
    obtain ⟨t, ht1, ht2⟩ := hrt
    obtain ⟨ts, h⟩ := hcomplete tys hp t ht1 ht2
    cases h
  simp only [branch_ok, bind_ok]
  obtain ⟨hp, hrt⟩ := hsound ts rfl
  have hlay : Layout dag := hp.1
  cases hrs : c.root_sides with
  | none =>
    simp only [WP.spec_ok]
    refine ⟨fun ts' h => ?_, fun _ _ => ⟨ts, rfl⟩⟩
    cases h
    exact ⟨hp, hrt, fun ss h => by rw [hrs] at h; cases h⟩
  | some ss =>
    dsimp only
    step with phases_ok_spec dag hlay (alloc.vec.Vec.deref ss) as ⟨b, hb⟩
    have hsl : (alloc.vec.Vec.deref ss).length = ss.length := by
      show (alloc.vec.Vec.deref ss).val.length = ss.val.length
      rw [slice_val_deref]
    rw [slice_val_deref, hsl] at hb
    by_cases hbt : b = true
    · rw [if_pos' hbt]
      simp only [WP.spec_ok]
      refine ⟨fun ts' h => ?_, fun _ _ => ⟨ts, rfl⟩⟩
      cases h
      exact ⟨hp, hrt, fun ss' h => by rw [hrs] at h; cases h; exact hb.mp hbt⟩
    · rw [if_neg' hbt, WP.spec_ok]
      refine ⟨(fun ts' h => by cases h), fun tys ht => ?_⟩
      unfold TermTyped at ht
      obtain ⟨-, -, hph⟩ := ht
      exact absurd (hb.mpr (hph ss hrs)) hbt

end Rime.Algebra
