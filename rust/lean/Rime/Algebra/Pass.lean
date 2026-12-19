import Rime.Algebra.Node
import Rime.Algebra.Sort

/-!
# The typing pass accepts exactly the DAGs JAX types

`check_layout_spec`: the layout check accepts exactly the well laid out DAGs. `type_nodes_spec`:
the typing pass returns every node's type when JAX's rules type the DAG and its root (and then
those types are the typing), and rejects it otherwise; `Rime.Algebra.Phase` adds the phases.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel

/-! ## Spans -/

/-- `spans_ok`'s loop: the entries up to `k` never decrease. -/
def Rising (ip : Slice Std.Usize) (k : Std.Usize) : Prop :=
  1 ≤ k.val ∧ k.val ≤ ip.length ∧ ∀ j, j + 1 < k.val → ip.val[j]!.val ≤ ip.val[j + 1]!.val

theorem spans_ok_spec (ip : Slice Std.Usize) (len : Std.Usize) :
    spans_ok ip len ⦃ b => (b = true ↔ SpansOk (dims ip) len.val) ⦄ := by
  unfold spans_ok SpansOk
  have hl : (dims ip).length = ip.length := dims_length ip
  have hipl : ip.length = ip.val.length := rfl
  step with core.slice.Slice.is_empty_spec as ⟨e, he⟩
  by_cases h0 : ip.length = 0
  · rw [if_pos' (by rw [he]; simpa using h0)]
    simp only [WP.spec_ok]
    have : dims ip = [] := List.eq_nil_of_length_eq_zero (by rw [hl]; exact h0)
    simp [this]
  rw [if_neg' (by rw [he]; simpa using h0)]
  step with Slice.index_usize_spec as ⟨f, hf⟩
  have hd0 : (dims ip)[0]? = some f.val := by
    rw [List.getElem?_map, List.getElem?_eq_getElem (by
      have : ip.length = ip.val.length := rfl; omega), hf]
    rfl
  by_cases hf0 : f.val = 0
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff]; exact hf0)]
    simp only [WP.spec_ok]
    simp [hd0, hf0]
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, not_not]; exact hf0)]
  step as ⟨m, hm⟩
  step with Slice.index_usize_spec as ⟨g, hg⟩
  have hlast : (dims ip).getLast? = some g.val := by
    rw [List.getLast?_eq_getElem?, hl, List.getElem?_map,
      List.getElem?_eq_getElem (by have : ip.length = ip.val.length := rfl; omega)]
    have hm' : m.val = ip.length - 1 := by rw [hm, Slice.len_val]
    rw [hg]
    simp [hm']
  by_cases hgl : g.val = len.val
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff]; exact hgl)]
    simp only [WP.spec_ok]
    simp [hlast, hgl]
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, not_not]; exact hgl)]
  apply WP.spec_bind (Pₘ := fun (k : Std.Usize) => Rising ip k ∧
    (k.val < ip.length → ¬ ip.val[k.val - 1]!.val ≤ ip.val[k.val]!.val))
  · unfold spans_ok_loop
    apply loop.spec_decr_nat (fun (k : Std.Usize) => ip.length - k.val) (Rising ip)
    · rintro k ⟨hk1, hk2, hmono⟩
      unfold spans_ok_loop.body
      by_cases hlt : k.val < ip.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step as ⟨k1, hk1v⟩
        step with Slice.index_usize_spec as ⟨a, ha⟩
        step with Slice.index_usize_spec as ⟨b, hb⟩
        by_cases hab : a.val ≤ b.val
        · rw [if_pos' ((UScalar.le_equiv _ _).mpr hab)]
          step as ⟨k2, hk2v⟩
          refine ⟨⟨by omega, by omega, fun j hj => ?_⟩, by omega⟩
          by_cases hjk : j + 1 = k.val
          · have hj : j = k1.val := by omega
            subst hj
            rw [hjk, getElem!_pos ip.val k1.val (by omega), getElem!_pos ip.val k.val (by omega),
              ← ha, ← hb]
            exact hab
          · exact hmono j (by omega)
        · rw [if_neg' (fun h => hab ((UScalar.le_equiv _ _).mp h))]
          simp only [WP.spec_ok]
          refine ⟨⟨hk1, hk2, hmono⟩, fun _ => ?_⟩
          rw [show k.val - 1 = k1.val by omega, getElem!_pos ip.val k1.val (by omega),
            getElem!_pos ip.val k.val (by omega), ← ha, ← hb]
          exact hab
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨⟨hk1, hk2, hmono⟩, fun h => absurd h hlt⟩
    · refine ⟨by simp, by simp; omega, fun j hj => ?_⟩
      simp at hj
  · rintro k ⟨⟨hk1, hk2, hmono⟩, hstop⟩
    simp only [WP.spec_ok]
    have hiff : k = Slice.len ip ↔
        ∀ j, j + 1 < (dims ip).length → (dims ip)[j]! ≤ (dims ip)[j + 1]! := by
      rw [eq_len_iff, hl]
      constructor
      · intro hk j hj
        have := hmono j (by omega)
        rw [getElem!_pos (dims ip) j (by omega), getElem!_pos (dims ip) (j + 1) (by omega)]
        rw [getElem!_pos ip.val j (by omega), getElem!_pos ip.val (j + 1) (by omega)] at this
        simpa [dims] using this
      · intro hall
        by_contra hne
        apply hstop (by omega)
        have := hall (k.val - 1) (by omega)
        rw [show k.val - 1 + 1 = k.val by omega] at this
        rw [getElem!_pos (dims ip) (k.val - 1) (by omega), getElem!_pos (dims ip) k.val (by omega)]
          at this
        rw [getElem!_pos ip.val (k.val - 1) (by omega), getElem!_pos ip.val k.val (by omega)]
        simpa [dims] using this
    have hne : dims ip ≠ [] := fun h => h0 (by rw [← hl, h]; rfl)
    rw [decide_eq_true_iff, hiff]
    exact ⟨fun h => ⟨hne, by rw [hd0, hf0], by rw [hlast, hgl], h⟩, fun h => h.2.2.2⟩

/-- `children_before`'s loop: the entries from `start` up to `k` are below `node`. -/
def Below (indices : Slice Std.Usize) (start e node : Std.Usize) (k : Std.Usize) : Prop :=
  start.val ≤ k.val ∧ (start.val ≤ e.val → k.val ≤ e.val) ∧
    ∀ j, start.val ≤ j → j < k.val → indices.val[j]!.val < node.val

theorem children_before_spec (indices : Slice Std.Usize) (start e node : Std.Usize)
    (he : e.val ≤ indices.length) :
    children_before indices start e node ⦃ b =>
      (b = true ↔ ∀ j, start.val ≤ j → j < e.val → indices.val[j]!.val < node.val) ⦄ := by
  unfold children_before
  apply WP.spec_bind (Pₘ := fun (k : Std.Usize) => Below indices start e node k ∧
    (k.val < e.val → ¬ indices.val[k.val]!.val < node.val))
  · unfold children_before_loop
    apply loop.spec_decr_nat (fun (k : Std.Usize) => e.val - k.val) (Below indices start e node)
    · rintro k ⟨hk0, hk1, hb⟩
      unfold children_before_loop.body
      by_cases hlt : k.val < e.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
        have hki : k.val < indices.length := by omega
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxv : indices.val[k.val]!.val = x.val := by rw [getElem!_pos indices.val k.val hki, hx]
        by_cases hxn : x.val < node.val
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hxn)]
          step as ⟨k1, hk1v⟩
          refine ⟨⟨by omega, fun _ => by omega, fun j hj1 hj2 => ?_⟩, by omega⟩
          by_cases hjk : j = k.val
          · rw [hjk, hxv]; exact hxn
          · exact hb j hj1 (by omega)
        · rw [if_neg' (fun h => hxn ((UScalar.lt_equiv _ _).mp h))]
          simp only [WP.spec_ok]
          exact ⟨⟨hk0, hk1, hb⟩, fun _ => by rw [hxv]; exact hxn⟩
      · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨⟨hk0, hk1, hb⟩, fun h => absurd h hlt⟩
    · exact ⟨le_refl _, id, fun j hj1 hj2 => absurd hj2 (by omega)⟩
  · rintro k ⟨⟨hk0, hk1, hb⟩, hstop⟩
    simp only [WP.spec_ok, decide_eq_true_iff, UScalar.le_equiv, ge_iff_le]
    constructor
    · intro hek j hj1 hj2
      exact hb j hj1 (by omega)
    · intro hall
      by_contra hne
      exact hstop (by omega) (hall k.val hk0 (by omega))

/-! ## The layout -/

theorem spans_le_last {ip : List ℕ} {len : ℕ} (h : SpansOk ip len) (i : ℕ) (hi : i < ip.length) :
    ip[i]! ≤ len := by
  obtain ⟨hne, -, hlast, hmono⟩ := h
  have hlen : ip.getLast? = some ip[ip.length - 1]! := by
    rw [List.getLast?_eq_getElem?, List.getElem?_eq_getElem (by omega), getElem!_pos _ _ (by omega)]
  rw [hlast] at hlen
  simp only [Option.some.injEq] at hlen
  rw [hlen]
  have key : ∀ d, i + d < ip.length → ip[i]! ≤ ip[i + d]! := by
    intro d
    induction d with
    | zero => intro _; exact le_refl _
    | succ d ih =>
      intro hd
      exact le_trans (ih (by omega)) (by rw [← Nat.add_assoc]; exact hmono _ (by omega))
  have := key (ip.length - 1 - i) (by omega)
  rwa [show i + (ip.length - 1 - i) = ip.length - 1 by omega] at this

theorem spans_mono {ip : List ℕ} {len : ℕ} (h : SpansOk ip len) (i : ℕ) (hi : i + 1 < ip.length) :
    ip[i]! ≤ ip[i + 1]! := h.2.2.2 i hi

/-- `check_layout`'s loop: the nodes before `i` have their children before them. -/
def ChildrenBefore (dag : CheckedDag) (i : Std.Usize) : Prop :=
  i.val ≤ dag.ops.length ∧ ∀ j < i.val, ∀ x ∈ childrenOf dag j, x < j

theorem mem_childrenOf (dag : CheckedDag) (j x : ℕ) :
    x ∈ childrenOf dag j ↔ ∃ k, (vdims dag.child_indptr)[j]! ≤ k ∧
      k < (vdims dag.child_indptr)[j + 1]! ∧ k < dag.child_indices.length ∧
      (vdims dag.child_indices)[k]! = x := by
  unfold childrenOf
  rw [List.mem_iff_getElem]
  constructor
  · rintro ⟨k, hk, hx⟩
    simp only [List.length_take, List.length_drop] at hk
    refine ⟨(vdims dag.child_indptr)[j]! + k, by omega, by omega, ?_, ?_⟩
    · have : dag.child_indices.length = (vdims dag.child_indices).length := by simp [vdims]
      omega
    · rw [← hx, List.getElem_take, List.getElem_drop, getElem!_pos]
  · rintro ⟨k, hk1, hk2, hk3, hx⟩
    refine ⟨k - (vdims dag.child_indptr)[j]!, by
      simp only [List.length_take, List.length_drop]
      have : dag.child_indices.length = (vdims dag.child_indices).length := by simp [vdims]
      omega, ?_⟩
    rw [List.getElem_take, List.getElem_drop, ← hx,
      getElem!_pos (vdims dag.child_indices) k (by simp [vdims]; exact hk3)]
    congr 1
    omega

theorem check_layout_spec (dag : CheckedDag) :
    check_layout dag ⦃ r => ((∃ u, r = .Ok u) ↔ Layout dag) ⦄ := by
  unfold check_layout Layout
  dsimp only
  have hipl' : dag.child_indptr.length = dag.child_indptr.val.length := rfl
  have hcil : dag.child_indices.length = dag.child_indices.val.length := rfl
  have hopl : dag.ops.length = dag.ops.val.length := rfl
  have hn : (alloc.vec.Vec.len dag.ops).val = dag.ops.length := alloc.vec.Vec.len_val _
  by_cases hroot : dag.root.val < dag.ops.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [hn]; omega))]
    simp [hroot]
  rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
  step with spans_ok_spec as ⟨b, hb⟩
  rw [deref_dims, alloc.vec.Vec.len_val] at hb
  by_cases hsp : SpansOk (vdims dag.child_indptr) dag.child_indices.length
  swap
  · rw [if_neg' (fun e => hsp (hb.mp e))]
    simp [hsp]
  rw [if_pos' (hb.mpr hsp)]
  have hipl : 1 ≤ dag.child_indptr.length := by
    have := hsp.1
    have : (vdims dag.child_indptr).length = dag.child_indptr.length := by simp [vdims]
    by_contra h
    apply hsp.1
    exact List.eq_nil_of_length_eq_zero (by omega)
  step as ⟨m, hm⟩
  rw [alloc.vec.Vec.len_val] at hm
  by_cases hlen : dag.child_indptr.length = dag.ops.length + 1
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, hm, hn]; omega)]
    simp [hroot, hsp, hlen]
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, hm, hn, not_not]; omega)]
  step with spans_ok_spec as ⟨b1, hb1⟩
  rw [deref_dims, alloc.vec.Vec.len_val] at hb1
  by_cases hsp1 : SpansOk (vdims dag.str_indptr) dag.str_bytes.length
  swap
  · rw [if_neg' (fun e => hsp1 (hb1.mp e))]
    simp [hroot, hsp, hlen, hsp1]
  rw [if_pos' (hb1.mpr hsp1)]
  have hipv : (vdims dag.child_indptr).length = dag.ops.length + 1 := by
    simp [vdims]; exact hlen
  have hip_get : ∀ j, j < dag.child_indptr.length →
      (dag.child_indptr.val[j]!).val = (vdims dag.child_indptr)[j]! := by
    intro j hj
    rw [getElem!_pos dag.child_indptr.val j hj,
      getElem!_pos (vdims dag.child_indptr) j (by rw [hipv]; omega)]
    simp [vdims]
  apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => ChildrenBefore dag i ∧
    (i.val < dag.ops.length → ¬ ∀ x ∈ childrenOf dag i.val, x < i.val))
  · unfold check_layout_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => dag.ops.length - i.val) (ChildrenBefore dag)
    · rintro i ⟨hi, hbefore⟩
      unfold check_layout_loop.body
      by_cases hlt : i.val < dag.ops.length
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [hn]; exact hlt))]
        step with alloc.vec.Vec.index_usize_spec as ⟨s0, hs0⟩
        step as ⟨i1, hi1⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨s1, hs1⟩
        have hs0v : s0.val = (vdims dag.child_indptr)[i.val]! := by
          rw [← hip_get i.val (by omega), getElem!_pos dag.child_indptr.val i.val (by omega), hs0]
        have hs1v : s1.val = (vdims dag.child_indptr)[i.val + 1]! := by
          rw [← hi1, ← hip_get i1.val (by omega),
            getElem!_pos dag.child_indptr.val i1.val (by omega), hs1]
        have hend : s1.val ≤ dag.child_indices.length := by
          rw [hs1v]; exact spans_le_last hsp _ (by omega)
        step with children_before_spec _ _ _ _ (by
          rw [Slice.length, slice_val_deref]; exact hend) as ⟨cb, hcb⟩
        have hiff : (∀ j, s0.val ≤ j → j < s1.val →
            (alloc.vec.Vec.deref dag.child_indices).val[j]!.val < i.val) ↔
            ∀ x ∈ childrenOf dag i.val, x < i.val := by
          constructor
          · intro h x hx
            obtain ⟨k, hk1, hk2, hk3, hkx⟩ := (mem_childrenOf dag i.val x).mp hx
            have := h k (by omega) (by omega)
            rw [slice_val_deref, getElem!_pos dag.child_indices.val k hk3] at this
            rw [← hkx, getElem!_pos (vdims dag.child_indices) k (by simp [vdims]; exact hk3)]
            simpa [vdims] using this
          · intro h j hj1 hj2
            rw [slice_val_deref, getElem!_pos dag.child_indices.val j (by omega)]
            have := h ((vdims dag.child_indices)[j]!) ((mem_childrenOf dag i.val _).mpr
              ⟨j, by omega, by omega, by omega, rfl⟩)
            rwa [getElem!_pos (vdims dag.child_indices) j (by simp [vdims]; omega),
              List.getElem_map] at this
        by_cases hc : ∀ x ∈ childrenOf dag i.val, x < i.val
        · rw [if_pos' (hcb.mpr (hiff.mpr hc))]
          simp only [WP.spec_ok]
          refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
          by_cases hji : j = i.val
          · rw [hji]; exact hc
          · exact hbefore j (by omega)
        · rw [if_neg' (fun e => hc (hiff.mp (hcb.mp e)))]
          simp only [WP.spec_ok]
          exact ⟨⟨hi, hbefore⟩, fun _ => hc⟩
      · rw [if_neg' (fun h => hlt (by have := (UScalar.lt_equiv _ _).mp h; rwa [hn] at this))]
        simp only [WP.spec_ok]
        exact ⟨⟨hi, hbefore⟩, fun h => absurd h hlt⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro i ⟨⟨hi, hbefore⟩, hstop⟩
    by_cases hlt : i.val < dag.ops.length
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [hn]; exact hlt))]
      rw [WP.spec_ok]
      constructor
      · rintro ⟨u, hu⟩; cases hu
      · rintro ⟨-, -, -, -, hall⟩; exact (hstop hlt (hall i.val hlt)).elim
    · rw [if_neg' (fun h => hlt (by have := (UScalar.lt_equiv _ _).mp h; rwa [hn] at this))]
      rw [WP.spec_ok]
      have hall : ∀ j < dag.ops.length, ∀ x ∈ childrenOf dag j, x < j :=
        fun j hj => hbefore j (by omega)
      exact ⟨fun _ => ⟨hroot, hsp, hlen, hsp1, hall⟩, fun _ => ⟨(), rfl⟩⟩

/-! ## The roots -/

instance : Inhabited Aval := ⟨{ dims := alloc.vec.Vec.new Std.Usize, dtype := 0#u32 }⟩

theorem roots_loops_eq : @roots_match_loop1 = @roots_match_loop0 := by
  funext v got n i
  unfold roots_match_loop1 roots_match_loop0 roots_match_loop1.body roots_match_loop0.body
  rfl

/-- `roots_match`'s loop: the abstract values before `i` are the frozen roots'. -/
def RootsAgree (rs : alloc.vec.Vec Aval) (got : Slice Aval) (n : Std.Usize) (i : Std.Usize) :
    Prop :=
  i.val ≤ n.val ∧ ∀ j < i.val, av got.val[j]! = av rs.val[j]!

theorem roots_loop_spec (rs : alloc.vec.Vec Aval) (got : Slice Aval) (n : Std.Usize)
    (hn : n.val = rs.length) (hg : n.val ≤ got.length) :
    roots_match_loop0 rs got n 0#usize ⦃ i => RootsAgree rs got n i ∧
      (i.val < n.val → av got.val[i.val]! ≠ av rs.val[i.val]!) ⦄ := by
  unfold roots_match_loop0
  apply loop.spec_decr_nat (fun (i : Std.Usize) => n.val - i.val) (RootsAgree rs got n)
  · rintro i ⟨hi, hag⟩
    unfold roots_match_loop0.body
    by_cases hlt : i.val < n.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hir : i.val < rs.length := by omega
      step with alloc.vec.Vec.index_usize_spec as ⟨a1, ha1⟩
      step with same_aval_spec as ⟨b, hb⟩
      have hgi : i.val < got.val.length := by have : got.length = got.val.length := rfl; omega
      have hri : i.val < rs.val.length := hir
      by_cases heq : av a = av a1
      · rw [if_pos' (by rw [hb]; exact decide_eq_true heq)]
        step as ⟨i1, hi1⟩
        refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
        by_cases hji : j = i.val
        · rw [hji, getElem!_pos got.val i.val hgi, getElem!_pos rs.val i.val hri, ← ha, ← ha1]
          exact heq
        · exact hag j (by omega)
      · rw [if_neg' (by rw [hb]; simpa using heq)]
        simp only [WP.spec_ok]
        refine ⟨⟨hi, hag⟩, fun _ => ?_⟩
        rw [getElem!_pos got.val i.val hgi, getElem!_pos rs.val i.val hri, ← ha, ← ha1]
        exact heq
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨⟨hi, hag⟩, fun h => absurd h hlt⟩
  · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩

theorem take_av_eq (got : Slice Aval) (rs : alloc.vec.Vec Aval) (n : ℕ) (hn : n = rs.length)
    (hg : n ≤ got.length) :
    (got.val.map av).take n = rs.val.map av ↔ ∀ j < n, av got.val[j]! = av rs.val[j]! := by
  have hgl : got.length = got.val.length := rfl
  have hrl : rs.length = rs.val.length := rfl
  constructor
  · intro h j hj
    have := congrArg (fun L => L[j]?) h
    simp only [List.getElem?_take, List.getElem?_map] at this
    rw [if_pos' hj, List.getElem?_eq_getElem (by omega), List.getElem?_eq_getElem (by omega)]
      at this
    rw [getElem!_pos _ _ (by omega), getElem!_pos _ _ (by omega)]
    simpa using this
  · intro h
    apply List.ext_getElem (by simp; omega)
    intro j h1 h2
    simp only [List.getElem_take, List.getElem_map]
    have := h j (by simp at h1; omega)
    rwa [getElem!_pos _ _ (by simp at h1; omega), getElem!_pos _ _ (by simp at h2; omega)]
      at this

theorem roots_match_spec (c : TermContract) (got : Slice Aval) :
    roots_match c got ⦃ b => (b = true ↔ RootOk c (.bundle (got.val.map av))) ⦄ := by
  unfold roots_match RootOk
  dsimp only
  have hgl : (got.val.map av).length = got.length := by simp
  have hrl : (c.roots.val.map av).length = c.roots.length := by simp
  by_cases hlt : got.length < c.roots.length
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by
      rw [Slice.len_val, alloc.vec.Vec.len_val]; exact hlt))]
    simp only [WP.spec_ok]
    simp only [Bool.false_eq_true, false_iff, not_and]
    intro _ h; omega
  rw [if_neg' (fun h => hlt (by
    have := (UScalar.lt_equiv _ _).mp h; rwa [Slice.len_val, alloc.vec.Vec.len_val] at this))]
  have hn : (alloc.vec.Vec.len c.roots).val = c.roots.length := alloc.vec.Vec.len_val _
  cases ht : c.trailing_roots
  · simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases hne : got.length = c.roots.length
    swap
    · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, hn]; exact hne)]
      simp only [WP.spec_ok]
      simp [hgl, hrl, hne]
    rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, hn, not_not]; exact hne)]
    rw [roots_loops_eq]
    step with roots_loop_spec c.roots got _ hn (by rw [hn]; omega) as ⟨i, hra, hstop⟩
    obtain ⟨hi, hag⟩ := hra
    simp only [decide_eq_true_iff, usize_eq_iff, hn]
    rw [hrl, hgl, take_av_eq got c.roots _ rfl (by omega)]
    constructor
    · intro hie; exact ⟨fun j hj => hag j (by omega), by omega, Or.inr (by omega)⟩
    · rintro ⟨hall, -, -⟩
      by_contra hne'
      exact hstop (by omega) (hall i.val (by omega))
  · rw [if_pos' rfl]
    step with roots_loop_spec c.roots got _ hn (by rw [hn]; omega) as ⟨i, hra, hstop⟩
    obtain ⟨hi, hag⟩ := hra
    simp only [decide_eq_true_iff, usize_eq_iff, hn]
    rw [hrl, hgl, take_av_eq got c.roots _ rfl (by omega)]
    constructor
    · intro hie; exact ⟨fun j hj => hag j (by omega), by omega, Or.inl trivial⟩
    · rintro ⟨hall, -, -⟩
      by_contra hne'
      exact hstop (by omega) (hall i.val (by omega))

theorem root_ok_spec (c : TermContract) (t : NodeType) :
    root_ok c t ⦃ b => (b = true ↔ RootOk c (ty t)) ⦄ := by
  unfold root_ok
  cases t
  case Bundle avs =>
    step with roots_match_spec as ⟨b, hb⟩
    rw [hb, slice_val_deref]
    rfl
  case Term a =>
    simp only [ty, RootOk]
    have hn : (alloc.vec.Vec.len c.roots).val = c.roots.length := alloc.vec.Vec.len_val _
    step with alloc.vec.Vec.is_empty.spec as ⟨e, he⟩
    have hrl : c.roots.length = c.roots.val.length := rfl
    have single : ∀ (a1 : Aval), c.roots.length = 1 → a1 = c.roots.val[0]! →
        (av a = av a1 ↔ c.roots.val.map av = [av a]) := by
      intro a1 h1 ha1
      obtain ⟨r, hr⟩ := List.length_eq_one_iff.mp (show c.roots.val.length = 1 by omega)
      rw [ha1, hr]
      simp [eq_comm]
    by_cases hem : c.roots.length = 0
    · have hnil : c.roots.val = [] := List.eq_nil_of_length_eq_zero (by omega)
      rw [if_pos' (by rw [he]; simpa using hem)]
      cases ht : c.trailing_roots
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [if_neg' (by rw [usize_eq_iff, hn]; simp; omega)]
        simp [hnil]
      · simp [hnil]
    rw [if_neg' (by rw [he]; simpa using hem)]
    by_cases h1 : c.roots.length = 1
    · rw [if_pos' (by rw [usize_eq_iff, hn]; simpa using h1)]
      step with alloc.vec.Vec.index_usize_spec as ⟨a1, ha1⟩
      step with same_aval_spec as ⟨b, hb⟩
      rw [hb, decide_eq_true_iff, single a1 h1 (by rw [ha1, getElem!_pos _ _ (by omega)])]
      have : ¬ c.roots.val = [] := fun h => hem (by rw [hrl, h]; rfl)
      simp [this]
    · rw [if_neg' (by rw [usize_eq_iff, hn]; simpa using h1)]
      have : ¬ c.roots.val.map av = [av a] := fun h => h1 (by
        have := congrArg List.length h; simpa [hrl] using this)
      have h0 : ¬ c.roots.val = [] := fun h => hem (by rw [hrl, h]; rfl)
      simp [this, h0]
  all_goals simp [ty, RootOk]

/-! ## The passes -/

/-- The nodes before `k` are typed by `rule`: `tys` is their types in order. -/
def Typed (dag : CheckedDag) (rule : List Ty → CheckedOp → List ℕ → Option Ty) (tys : List Ty)
    (k : ℕ) : Prop :=
  tys.length = k ∧ ∀ j < k, nodeRule dag rule j (tys.take j) = tys[j]?

/-- Two typings agree on the nodes both have: a node's type is a function of those before it. -/
theorem typed_unique (dag : CheckedDag) (rule : List Ty → CheckedOp → List ℕ → Option Ty)
    (L T : List Ty) (k : ℕ) (hL : Typed dag rule L k) (hk : k ≤ T.length)
    (hT : ∀ j < k, nodeRule dag rule j (T.take j) = T[j]?) : T.take k = L := by
  obtain ⟨hLl, hLr⟩ := hL
  have key : ∀ j ≤ k, T.take j = L.take j := by
    intro j
    induction j with
    | zero => intro _; simp
    | succ j ih =>
      intro hj
      have e := ih (by omega)
      rw [take_succ_of_lt _ _ (by omega), take_succ_of_lt _ _ (by omega), e]
      have h1 := hT j (by omega)
      have h2 := hLr j (by omega)
      rw [e, h2, List.getElem?_eq_getElem (by omega), List.getElem?_eq_getElem (by omega)] at h1
      simp only [Option.some.injEq] at h1
      rw [h1]
  rw [key k le_rfl, List.take_of_length_le (by omega)]

/-- A pass's loop: the nodes before `i` typed, and a fault only at a node `rule` does not type. -/
def LoopInv (dag : CheckedDag) (rule : List Ty → CheckedOp → List ℕ → Option Ty) :
    alloc.vec.Vec NodeType × Option Fault × Std.Usize → Prop
  | (types, fault, i) => i.val ≤ dag.ops.length ∧ Typed dag rule (types.val.map ty) i.val ∧
    ∀ f, fault = some f → i.val < dag.ops.length ∧
      nodeRule dag rule i.val (types.val.map ty) = none

theorem slice_children (dag : CheckedDag) (i : ℕ) (s0 s1 : Std.Usize)
    (h0 : s0.val = (vdims dag.child_indptr)[i]!) (h1 : s1.val = (vdims dag.child_indptr)[i + 1]!)
    (ch : Slice Std.Usize) (hch : ch.val = dag.child_indices.val.slice s0.val s1.val) :
    dims ch = childrenOf dag i := by
  simp only [dims, hch, childrenOf, List.slice, ← h0, ← h1, vdims, List.map_take, List.map_drop]

/-- Span `j` of the entries `xs` under well formed spans `ip`, sliced, then handed to `k`. -/
theorem spanned_bind_spec {α β : Type} [Inhabited α] (ip : alloc.vec.Vec Std.Usize)
    (xs : alloc.vec.Vec α) (hsp : SpansOk (vdims ip) xs.length) (j : Std.Usize)
    (hj : j.val + 1 < ip.length) (k : Slice α → Result β) (Q : β → Prop)
    (hk : ∀ s : Slice α, s.val = xs.val.slice (vdims ip)[j.val]! (vdims ip)[j.val + 1]! →
      k s ⦃ Q ⦄) :
    (do
      let s0 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) ip j
      let j1 ← j + 1#usize
      let s1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) ip j1
      let s ← alloc.vec.Vec.index (core.slice.index.SliceIndexRangeUsizeSlice α) xs
        { start := s0, «end» := s1 }
      k s) ⦃ Q ⦄ := by
  have hipl : ip.length = ip.val.length := rfl
  have hipv : (vdims ip).length = ip.length := by simp [vdims]
  have hget : ∀ k, k < ip.length → (ip.val[k]!).val = (vdims ip)[k]! := by
    intro k hk
    rw [getElem!_pos ip.val k hk, getElem!_pos (vdims ip) k (by rw [hipv]; omega)]
    simp [vdims]
  step with alloc.vec.Vec.index_usize_spec as ⟨s0, hs0⟩
  step as ⟨j1, hj1⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨s1, hs1⟩
  have hs0v : s0.val = (vdims ip)[j.val]! := by
    rw [← hget j.val (by omega), getElem!_pos ip.val j.val (by omega), hs0]
  have hs1v : s1.val = (vdims ip)[j.val + 1]! := by
    rw [← hj1, ← hget j1.val (by omega), getElem!_pos ip.val j1.val (by omega), hs1]
  have hle : s0.val ≤ s1.val := by
    rw [hs0v, hs1v]; exact spans_mono hsp _ (by rw [hipv]; omega)
  have hend : s1.val ≤ xs.length := by
    rw [hs1v]; exact spans_le_last hsp _ (by rw [hipv]; omega)
  step with alloc.vec.Vec.index_Range_spec as ⟨s, hs, _⟩
  exact hk s (by rw [hs, hs0v, hs1v])

/-- Span `j` of the entries `xs` under well formed spans `ip`, sliced. -/
theorem spanned_spec {α : Type} [Inhabited α] (ip : alloc.vec.Vec Std.Usize) (xs : alloc.vec.Vec α)
    (hsp : SpansOk (vdims ip) xs.length) (j : Std.Usize) (hj : j.val + 1 < ip.length) :
    (do
      let s0 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) ip j
      let j1 ← j + 1#usize
      let s1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize) ip j1
      alloc.vec.Vec.index (core.slice.index.SliceIndexRangeUsizeSlice α) xs
        { start := s0, «end» := s1 }) ⦃ s =>
      s.val = xs.val.slice (vdims ip)[j.val]! (vdims ip)[j.val + 1]! ⦄ := by
  have h := spanned_bind_spec ip xs hsp j hj ok
    (fun s => s.val = xs.val.slice (vdims ip)[j.val]! (vdims ip)[j.val + 1]!)
    (fun s hs => by rw [WP.spec_ok]; exact hs)
  simpa only [Std.bind_pure] using h

/-- Node `j`'s children span of a well laid out DAG, sliced: its children. -/
theorem span_spec (dag : CheckedDag) (hlay : Layout dag) (j : Std.Usize)
    (hj : j.val < dag.ops.length) :
    (do
      let s0 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
        dag.child_indptr j
      let j1 ← j + 1#usize
      let s1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
        dag.child_indptr j1
      alloc.vec.Vec.index (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)
        dag.child_indices { start := s0, «end» := s1 }) ⦃ ch =>
      dims ch = childrenOf dag j.val ⦄ := by
  obtain ⟨-, hsp, hlen, -, -⟩ := hlay
  apply WP.spec_mono (spanned_spec dag.child_indptr dag.child_indices hsp j (by omega))
  intro ch hch
  simp only [dims, hch, childrenOf, List.slice, vdims, List.map_take, List.map_drop]

/-- One step of a pass's loop, as both passes' extracted loops take it, `node` the pass's check of
one node against its children. -/
def passBody (dag : CheckedDag)
    (node : Slice NodeType → CheckedOp → Slice Std.Usize →
      Result (core.result.Result NodeType Fault))
    (n : Std.Usize) (st : alloc.vec.Vec NodeType × Option Fault × Std.Usize) :
    Result (ControlFlow (alloc.vec.Vec NodeType × Option Fault × Std.Usize)
      (alloc.vec.Vec NodeType × Option Fault × Std.Usize)) :=
  match st with
  | (types, fault, i1) => do
    let b := core.option.Option.is_none fault
    if b
    then
      if i1 < n
      then
        let i2 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
          dag.child_indptr i1
        let i3 ← i1 + 1#usize
        let i4 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.Usize)
          dag.child_indptr i3
        let ch ← alloc.vec.Vec.index (core.slice.index.SliceIndexRangeUsizeSlice Std.Usize)
          dag.child_indices { start := i2, «end» := i4 }
        let s := alloc.vec.Vec.deref types
        let co ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice CheckedOp) dag.ops i1
        let r ← node s co ch
        match r with
        | core.result.Result.Ok t =>
          let types1 ← alloc.vec.Vec.push types t
          ok (ControlFlow.cont (types1, fault, i3))
        | core.result.Result.Err f => ok (ControlFlow.cont (types, some f, i1))
      else ok (ControlFlow.done (types, fault, i1))
    else ok (ControlFlow.done (types, fault, i1))

/-- A pass, as both passes' extractions run it: the layout, every node in order, then the root by
`rootf`. -/
def passRun (dag : CheckedDag)
    (node : Slice NodeType → CheckedOp → Slice Std.Usize →
      Result (core.result.Result NodeType Fault))
    (rootf : NodeType → Result Bool) :
    Result (core.result.Result (alloc.vec.Vec NodeType) Rejected) := do
  let r ← check_layout dag
  let cf ← core.result.Result.Insts.CoreOpsTry.branch r
  match cf with
  | core.ops.control_flow.ControlFlow.Continue _ =>
    let (types, fault, i) ← loop (passBody dag node (alloc.vec.Vec.len dag.ops))
      (alloc.vec.Vec.new NodeType, none, 0#usize)
    match fault with
    | none =>
      let nt ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice NodeType) types dag.root
      let b ← rootf nt
      if b then ok (core.result.Result.Ok types)
      else ok (core.result.Result.Err { node := dag.root, fault := Fault.Roots })
    | some f => ok (core.result.Result.Err { node := i, fault := f })
  | core.ops.control_flow.ControlFlow.Break residual =>
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
      (alloc.vec.Vec NodeType) (core.convert.FromSame Rejected) residual

theorem type_nodes_eq (dag : CheckedDag) (c : TermContract) :
    type_nodes dag c = passRun dag (term_node dag c) (root_ok c) := by
  unfold type_nodes passRun
  rfl

theorem sort_dag_eq (dag : CheckedDag) (lang : Language) :
    sort_dag dag lang = passRun dag (sort_node dag lang) (root_sorted lang) := by
  unfold sort_dag passRun
  rfl

/-- A pass returns every node's type when the DAG is laid out, every node typed by `rule` and its
root typed as `root` wants, and accepts every DAG that is. -/
theorem pass_run_spec (dag : CheckedDag) (rule : List Ty → CheckedOp → List ℕ → Option Ty)
    (root : Ty → Prop)
    (node : Slice NodeType → CheckedOp → Slice Std.Usize →
      Result (core.result.Result NodeType Fault))
    (rootf : NodeType → Result Bool)
    (hnode : 0 < dag.str_indptr.length → ∀ (s : Slice NodeType) (op : CheckedOp)
      (ch : Slice Std.Usize), (∀ x ∈ ch.val, x.val < s.length) →
        node s op ch ⦃ r => (okv r).map ty = rule (s.val.map ty) op (dims ch) ⦄)
    (hroot : ∀ t, rootf t ⦃ b => (b = true ↔ root (ty t)) ⦄) :
    passRun dag node rootf ⦃ r =>
      (∀ ts, r = .Ok ts →
        Passes dag rule (ts.val.map ty) ∧ ∃ t, (ts.val.map ty)[dag.root.val]? = some t ∧ root t) ∧
      ∀ tys, Passes dag rule tys → ∀ t, tys[dag.root.val]? = some t → root t →
        ∃ ts, r = .Ok ts ⦄ := by
  unfold passRun
  have hipl' : dag.child_indptr.length = dag.child_indptr.val.length := rfl
  have hcil : dag.child_indices.length = dag.child_indices.val.length := rfl
  have hopl : dag.ops.length = dag.ops.val.length := rfl
  have hspl : dag.str_indptr.length = dag.str_indptr.val.length := rfl
  step with check_layout_spec as ⟨r, hr⟩
  rcases r with u | e
  swap
  · simp only [branch_err, bind_ok, from_residual_err]
    rw [WP.spec_ok]
    refine ⟨(fun ts h => by cases h), fun tys ht _ _ _ => ?_⟩
    obtain ⟨u, hu⟩ := hr.mpr ht.1
    cases hu
  have hlay : Layout dag := hr.mp ⟨u, rfl⟩
  simp only [branch_ok, bind_ok]
  obtain ⟨hrt, hsp, hlen, hsp1, hkids⟩ := hlay
  have hstr : 0 < dag.str_indptr.length := by
    have hne := hsp1.1
    by_contra h
    exact hne (List.eq_nil_of_length_eq_zero
      (show (vdims dag.str_indptr).length = 0 by simp only [vdims, List.length_map]; omega))
  have hipv : (vdims dag.child_indptr).length = dag.ops.length + 1 := by simp [vdims]; exact hlen
  have hip_get : ∀ j, j < dag.child_indptr.length →
      (dag.child_indptr.val[j]!).val = (vdims dag.child_indptr)[j]! := by
    intro j hj
    rw [getElem!_pos dag.child_indptr.val j hj,
      getElem!_pos (vdims dag.child_indptr) j (by rw [hipv]; omega)]
    simp [vdims]
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec NodeType × Option Fault × Std.Usize) =>
    LoopInv dag rule p ∧ (p.2.1 = none → p.2.2.val = dag.ops.length))
  · apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec NodeType × Option Fault × Std.Usize) =>
        (if st.2.1.isNone then 1 else 0) + (dag.ops.length - st.2.2.val))
      (LoopInv dag rule)
    · intro st hinv
      obtain ⟨types, fault, i⟩ := st
      obtain ⟨hi, ⟨htl, htyp⟩, hf⟩ := hinv
      unfold passBody
      cases fault with
      | some f =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
          ↓reduceIte, WP.spec_ok]
        exact ⟨⟨hi, ⟨htl, htyp⟩, hf⟩, fun h => by cases h⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        by_cases hlt : i.val < dag.ops.length
        swap
        · rw [if_neg' (fun h => hlt (by
            have := (UScalar.lt_equiv _ _).mp h; rwa [alloc.vec.Vec.len_val] at this))]
          simp only [WP.spec_ok]
          exact ⟨⟨hi, ⟨htl, htyp⟩, hf⟩, fun _ => by omega⟩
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
        have htl' : types.val.length = i.val := by simpa using htl
        have hbelow : ∀ x ∈ ch.val, x.val < (alloc.vec.Vec.deref types).length := by
          intro x hx
          have hx' : x.val ∈ dims ch := List.mem_map_of_mem hx
          rw [hdims] at hx'
          have := hkids i.val hlt x.val hx'
          rw [Slice.length, slice_val_deref]
          omega
        step with hnode hstr _ op ch hbelow as ⟨r, hr⟩
        rw [slice_val_deref, hdims] at hr
        have hrule : nodeRule dag rule i.val (types.val.map ty) =
            rule (types.val.map ty) op (childrenOf dag i.val) := by
          unfold nodeRule
          rw [List.getElem?_eq_getElem hlt, ← hop]
          rfl
        rcases r with t | f
        · have hpush : types.val.length < Usize.max := by
            have := dag.ops.property
            have : dag.ops.length = dag.ops.val.length := rfl
            omega
          step with alloc.vec.Vec.push_spec as ⟨types1, ht1⟩
          simp only [okv_ok, Option.map_some] at hr
          have hl : (types.val.map ty).length = i.val := htl
          refine ⟨⟨by omega, ⟨?_, fun j hj => ?_⟩, fun f h => by cases h⟩, by simp; omega⟩
          · rw [ht1, List.map_append, List.length_append, hl, hi1]; rfl
          · rw [ht1, List.map_append, hi1] at *
            by_cases hji : j = i.val
            · subst hji
              rw [List.take_left' hl, hrule, ← hr, List.getElem?_append_right (by omega)]
              simp [hl]
            · rw [List.take_append_of_le_length (by omega),
                List.getElem?_append_left (by omega)]
              exact htyp j (by omega)
        · simp only [okv_err, Option.map_none] at hr
          simp only [WP.spec_ok]
          refine ⟨⟨hi, ⟨htl, htyp⟩, fun f' h => ⟨hlt, by rw [hrule, ← hr]⟩⟩, by simp⟩
    · exact ⟨by simp, ⟨by simp, fun j hj => absurd hj (by simp)⟩, fun f h => by cases h⟩
  · intro st hst
    obtain ⟨types, fault, i⟩ := st
    obtain ⟨⟨hi, ⟨htl, htyp⟩, hf⟩, hdone⟩ := hst
    dsimp only at hi htl htyp hf hdone ⊢
    cases fault with
    | some f =>
      show ok (core.result.Result.Err ({ node := i, fault := f } : Rejected)) ⦃ _ ⦄
      rw [WP.spec_ok]
      obtain ⟨hlt, hnone⟩ := hf f rfl
      refine ⟨(fun ts h => by cases h), fun tys ⟨_, htl', hall⟩ _ _ _ => ?_⟩
      exfalso
      have hpre := typed_unique dag rule _ tys i.val ⟨htl, htyp⟩ (by omega)
        (fun j hj => hall j (by omega))
      have := hall i.val hlt
      rw [hpre, hnone, List.getElem?_eq_getElem (by omega)] at this
      cases this
    | none =>
      show (do
        let nt ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice NodeType) types dag.root
        let b ← rootf nt
        if b then ok (core.result.Result.Ok types)
        else ok (core.result.Result.Err ({ node := dag.root, fault := Fault.Roots } : Rejected)))
        ⦃ _ ⦄
      have hiv := hdone rfl
      have hroot' : dag.root.val < types.val.length := by
        have : (types.val.map ty).length = types.val.length := by simp
        omega
      step with alloc.vec.Vec.index_usize_spec as ⟨nt, hnt⟩
      step with hroot as ⟨b, hb⟩
      have hty : (types.val.map ty)[dag.root.val]? = some (ty nt) := by
        rw [List.getElem?_map, List.getElem?_eq_getElem hroot', ← hnt]; rfl
      have hpasses : Passes dag rule (types.val.map ty) :=
        ⟨⟨hrt, hsp, hlen, hsp1, hkids⟩, by simpa using htl.trans hiv,
          fun j hj => htyp j (by omega)⟩
      by_cases hok : root (ty nt)
      · rw [if_pos' (hb.mpr hok)]
        rw [WP.spec_ok]
        exact ⟨fun ts h => by cases h; exact ⟨hpasses, _, hty, hok⟩, fun _ _ _ _ _ => ⟨_, rfl⟩⟩
      · rw [if_neg' (fun e => hok (hb.mp e))]
        rw [WP.spec_ok]
        refine ⟨(fun ts h => by cases h), fun tys ⟨_, htl', hall⟩ t ht0 hokt => ?_⟩
        exfalso
        have hpre := typed_unique dag rule _ tys i.val ⟨htl, htyp⟩ (by omega)
          (fun j hj => hall j (by omega))
        rw [List.take_of_length_le (by omega)] at hpre
        rw [hpre, hty] at ht0
        cases ht0
        exact hok hokt

/-- The typing pass returns every node's type when the DAG is typed by JAX's rules (layout, every
node, roots), and accepts every DAG that is. -/
theorem type_nodes_spec (dag : CheckedDag) (c : TermContract) :
    type_nodes dag c ⦃ r =>
      (∀ ts, r = .Ok ts → Passes dag (termRule c (dag.str_indptr.length - 1)) (ts.val.map ty) ∧
        ∃ t, (ts.val.map ty)[dag.root.val]? = some t ∧ RootOk c t) ∧
      ((∃ tys, Passes dag (termRule c (dag.str_indptr.length - 1)) tys ∧
        ∃ t, tys[dag.root.val]? = some t ∧ RootOk c t) → ∃ ts, r = .Ok ts) ⦄ := by
  rw [type_nodes_eq]
  apply WP.spec_mono (pass_run_spec dag _ (RootOk c) _ _
    (fun hs s op ch h => term_node_spec dag c s op ch h hs) (root_ok_spec c))
  exact fun r ⟨h1, h2⟩ => ⟨h1, fun ⟨tys, hp, t, ht, hrt⟩ => h2 tys hp t ht hrt⟩

/-- The sort pass returns every node's sort when the DAG is sorted by its language's signatures
(layout, every node, a root of the language's sort), and accepts every DAG that is. -/
theorem sort_dag_spec (dag : CheckedDag) (lang : Language) :
    sort_dag dag lang ⦃ r =>
      (∀ ts, r = .Ok ts → Sorted dag lang (ts.val.map ty)) ∧
      ((∃ tys, Sorted dag lang tys) → ∃ ts, r = .Ok ts) ⦄ := by
  rw [sort_dag_eq]
  apply WP.spec_mono (pass_run_spec dag _ (RootSorted lang) _ _
    (fun hs s op ch h => sort_node_spec dag lang s op ch h hs) (root_sorted_spec lang))
  exact fun r ⟨h1, h2⟩ => ⟨h1, fun ⟨tys, hp, t, ht, hrt⟩ => h2 tys hp t ht hrt⟩

end Rime.Algebra
