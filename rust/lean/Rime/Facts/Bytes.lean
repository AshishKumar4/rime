import RimeFacts.Funs
import Rime.Canon.Codec
import Rime.Canon.Digest
import Rime.Canon.Heap

/-!
# A calibrator's bytes

`calibrator_bytes::encode` writes a calibrator's fitted state (`Fitted`) and its ensemble, every field
in order: a number as its eight little-endian bytes, a list after its length. `decode` reads them
back: what it returns on an encoding is what was encoded, bit for bit. A NaN is the one datum whose
bits Rust does not fix, and a calibrator that passed its validation holds none. What a
`ResidualCalibrator` derives from the two (its backoff variances, the cells its ensemble prices) is
not written: its one validated constructor derives it again.
-/

open Aeneas Aeneas.Std Result ControlFlow rime_facts
open Rime.Canon (le unle unle_le_of_lt lenPrefixed listed le_length if_pos' if_neg'
  scalar_eq_of_val cast_usize_u64 cast_usize_val usize_le_u64 len_u64 len_lt vec_len_u64 vec_len_lt
  deref_val deref_length)

namespace Rime.Facts.Bytes

/-- Bytes as numbers. -/
def vals (l : List Std.U8) : List ℕ := l.map (·.val)

theorem vals_length (l : List Std.U8) : (vals l).length = l.length := List.length_map _

theorem vals_injective : Function.Injective vals :=
  List.map_injective_iff.mpr fun _ _ h => scalar_eq_of_val h

theorem vec_ext {α : Type} {v w : alloc.vec.Vec α} (h : v.val = w.val) : v = w := by
  cases v; cases w
  congr 1
  exact Slice.ext _ _ h

theorem vec_fits {α : Type} (v : alloc.vec.Vec α) : v.val.length ≤ Usize.max := v.property

theorem usize_max_lt : Usize.max < 256 ^ 8 := by
  have h := usize_le_u64
  have : U64.max < 256 ^ 8 := by simp [U64.max_eq]
  omega

/-! ## The encoding -/

def f64Enc (x : F64) : List ℕ := le 8 x.repr.toNat

def textEnc (t : alloc.vec.Vec Std.U8) : List ℕ := lenPrefixed (vals t.val)

def rowEnc (r : calibrator_bytes.Row) : List ℕ :=
  textEnc r.sku ++ (textEnc r.family ++ (f64Enc r.bias ++ (f64Enc r.variance ++ le 8 r.count.val)))

def nodeEnc (n : gbdt.TreeNode) : List ℕ :=
  le 2 n.feature.val ++ (le 2 n.left.val ++ (le 2 n.right.val ++ f64Enc n.value))

def treeEnc (t : gbdt.RegressionTree) : List ℕ := listed nodeEnc t.nodes.val

def memberEnc (m : gbdt.GbdtMember) : List ℕ := f64Enc m.base_score ++ listed treeEnc m.trees.val

def ensembleEnc (e : gbdt.GbdtEnsemble) : List ℕ :=
  le 8 e.feature_dim.val ++ (f64Enc e.oob_var ++ (f64Enc e.min_target ++ (f64Enc e.max_target ++
    listed memberEnc e.members.val)))

def optionalEnc : Option gbdt.GbdtEnsemble → List ℕ
  | none => le 8 0
  | some e => le 8 1 ++ ensembleEnc e

def fittedEnc (f : calibrator_bytes.Fitted) : List ℕ :=
  f64Enc f.global_bias ++ (f64Enc f.global_var ++ (le 8 f.global_count.val ++
    (f64Enc f.min_log_residual ++ (f64Enc f.max_log_residual ++ (le 8 f.min_gbdt_cell_rows.val ++
    (listed rowEnc f.skus.val ++ (listed rowEnc f.families.val ++ (listed rowEnc f.pairs.val ++
    listed rowEnc f.feature_counts.val))))))))

/-- A calibrator's bytes: the format, what was fitted, and the ensemble where there is one. -/
def calibratorEnc (f : calibrator_bytes.Fitted) (e : Option gbdt.GbdtEnsemble) : List ℕ :=
  le 8 calibrator_bytes.FORMAT.val ++ (fittedEnc f ++ optionalEnc e)

/-! ## Writing -/

/-- `out'` is `out` with `bs` after it. -/
def Put (out : alloc.vec.Vec Std.U8) (bs : List ℕ) (out' : alloc.vec.Vec Std.U8) : Prop :=
  vals out'.val = vals out.val ++ bs

theorem Put.len {a b : alloc.vec.Vec Std.U8} {bs : List ℕ} (h : Put a bs b) :
    b.val.length = a.val.length + bs.length := by
  have h1 := congrArg List.length h
  rw [List.length_append, vals_length, vals_length] at h1
  exact h1

theorem Put.trans {a b c : alloc.vec.Vec Std.U8} {x y : List ℕ} (h1 : Put a x b) (h2 : Put b y c) :
    Put a (x ++ y) c := by
  unfold Put at *
  rw [h2, h1, List.append_assoc]

/-- Call `h`, which puts bytes after `out`, naming what it returns. -/
local macro "put_next " h:term " as " o:ident p:ident l:ident : tactic =>
  `(tactic| (apply WP.spec_bind $h; intro $o $p; have $l := Put.len $p))

theorem extend_spec (out : alloc.vec.Vec Std.U8) (s : Slice Std.U8)
    (h : out.val.length + s.val.length ≤ Usize.max) :
    alloc.vec.Vec.extend_from_slice core.clone.CloneU8 out s ⦃ o =>
      o.val = out.val ++ s.val ⦄ := by
  have h' : out.length + s.length ≤ Usize.max := h
  unfold alloc.vec.Vec.extend_from_slice
  simp only [h', ↓reduceDIte]
  step with List.clone_spec (fun _ _ => rfl) as ⟨s', hs', _⟩
  simp [hs']

theorem put_u64_spec (out : alloc.vec.Vec Std.U8) (v : Std.U64)
    (h : out.val.length + 8 ≤ Usize.max) :
    calibrator_bytes.put_u64 out v ⦃ o => Put out (le 8 v.val) o ⦄ := by
  unfold calibrator_bytes.put_u64
  simp only [lift, bind_ok]
  have hv : vals (Array.to_slice (core.num.U64.to_le_bytes v)).val = le 8 v.val := by
    have hb := core.num.U64.to_le_bytes.step_spec v
    simp only [lift, WP.spec_ok] at hb
    rw [Array.val_to_slice, hb]; exact Rime.Canon.u64_le_bytes v
  have hl := congrArg List.length hv
  rw [vals_length, le_length] at hl
  apply WP.spec_mono (extend_spec out _ (by omega))
  intro o ho
  unfold Put
  rw [ho, ← hv]; exact List.map_append

theorem put_u16_spec (out : alloc.vec.Vec Std.U8) (v : Std.U16)
    (h : out.val.length + 2 ≤ Usize.max) :
    calibrator_bytes.put_u16 out v ⦃ o => Put out (le 2 v.val) o ⦄ := by
  unfold calibrator_bytes.put_u16
  simp only [lift, bind_ok]
  have hv : vals (Array.to_slice (core.num.U16.to_le_bytes v)).val = le 2 v.val := by
    have hb := core.num.U16.to_le_bytes.step_spec v
    simp only [lift, WP.spec_ok] at hb
    rw [Array.val_to_slice, hb]
    rw [vals, List.map_map]
    exact Rime.Canon.toLEBytes_le 2 16 v.bv rfl
  have hl := congrArg List.length hv
  rw [vals_length, le_length] at hl
  apply WP.spec_mono (extend_spec out _ (by omega))
  intro o ho
  unfold Put
  rw [ho, ← hv]; exact List.map_append

theorem f64Enc_length (x : F64) : (f64Enc x).length = 8 := le_length _ _

theorem put_f64_spec (out : alloc.vec.Vec Std.U8) (x : F64)
    (h : out.val.length + (f64Enc x).length ≤ Usize.max) :
    calibrator_bytes.put_f64 out x ⦃ o => Put out (f64Enc x) o ⦄ := by
  rw [f64Enc_length] at h
  unfold calibrator_bytes.put_f64 core.f64.F64.to_bits
  simp only [bind_ok]
  exact put_u64_spec out _ h

theorem put_text_spec (out t : alloc.vec.Vec Std.U8)
    (h : out.val.length + (textEnc t).length ≤ Usize.max) :
    calibrator_bytes.put_text out (alloc.vec.Vec.deref t) ⦃ o => Put out (textEnc t) o ⦄ := by
  have hl : (textEnc t).length = 8 + t.val.length := by
    rw [textEnc, lenPrefixed, List.length_append, le_length, vals_length]
  unfold calibrator_bytes.put_text
  simp only [lift, bind_ok]
  put_next (put_u64_spec out _ (by omega)) as o1 p1 lo1
  rw [le_length] at lo1
  apply WP.spec_mono (extend_spec o1 _ (by rw [deref_val]; omega))
  intro o ho
  have p2 : Put o1 (vals t.val) o := by
    unfold Put; rw [ho, deref_val]; exact List.map_append
  rw [len_u64, deref_val] at p1
  rw [textEnc, lenPrefixed, vals_length]
  exact p1.trans p2

theorem put_row_spec (out : alloc.vec.Vec Std.U8) (r : calibrator_bytes.Row)
    (h : out.val.length + (rowEnc r).length ≤ Usize.max) :
    calibrator_bytes.put_row out r ⦃ o => Put out (rowEnc r) o ⦄ := by
  simp only [rowEnc, List.length_append, le_length] at h
  unfold calibrator_bytes.put_row
  dsimp only
  put_next (put_text_spec out r.sku (by omega)) as o1 p1 lo1
  put_next (put_text_spec o1 r.family (by omega)) as o2 p2 lo2
  put_next (put_f64_spec o2 r.bias (by omega)) as o3 p3 lo3
  put_next (put_f64_spec o3 r.variance (by omega)) as o4 p4 lo4
  apply WP.spec_mono (put_u64_spec o4 r.count (by omega))
  intro o p
  exact p1.trans (p2.trans (p3.trans (p4.trans p)))

theorem put_node_spec (out : alloc.vec.Vec Std.U8) (n : gbdt.TreeNode)
    (h : out.val.length + (nodeEnc n).length ≤ Usize.max) :
    calibrator_bytes.put_node out n ⦃ o => Put out (nodeEnc n) o ⦄ := by
  simp only [nodeEnc, List.length_append, le_length] at h
  unfold calibrator_bytes.put_node
  put_next (put_u16_spec out n.feature (by omega)) as o1 p1 lo1
  rw [le_length] at lo1
  put_next (put_u16_spec o1 n.left (by omega)) as o2 p2 lo2
  rw [le_length] at lo2
  put_next (put_u16_spec o2 n.right (by omega)) as o3 p3 lo3
  rw [le_length] at lo3
  apply WP.spec_mono (put_f64_spec o3 n.value (by omega))
  intro o p
  exact p1.trans (p2.trans (p3.trans p))

/-- A loop whose `i`th step puts `xs[i]` puts them all in order. -/
theorem put_loop {α : Type} (enc : α → List ℕ) (xs : List α)
    (body : alloc.vec.Vec Std.U8 × Std.Usize →
      Result (ControlFlow (alloc.vec.Vec Std.U8 × Std.Usize) (alloc.vec.Vec Std.U8)))
    (hstep : ∀ (out : alloc.vec.Vec Std.U8) (i : Std.Usize) (h : i.val < xs.length),
      out.val.length + (enc xs[i.val]).length ≤ Usize.max →
      body (out, i) ⦃ r => ∃ (out' : alloc.vec.Vec Std.U8) (i' : Std.Usize), r = cont (out', i') ∧
        i'.val = i.val + 1 ∧ Put out (enc xs[i.val]) out' ⦄)
    (hdone : ∀ (out : alloc.vec.Vec Std.U8) (i : Std.Usize), i.val = xs.length →
      body (out, i) = ok (done out))
    (out0 : alloc.vec.Vec Std.U8)
    (hroom : out0.val.length + (xs.map enc).flatten.length ≤ Usize.max) :
    loop body (out0, 0#usize) ⦃ o => Put out0 (xs.map enc).flatten o ⦄ := by
  have hsplit : ∀ k (h : k < xs.length), (xs.map enc).flatten =
      ((xs.take k).map enc).flatten ++ (enc xs[k] ++ ((xs.drop (k + 1)).map enc).flatten) := by
    intro k h
    have h1 : xs = xs.take k ++ (xs[k] :: xs.drop (k + 1)) := by
      rw [← List.drop_eq_getElem_cons h, List.take_append_drop]
    conv_lhs => rw [h1]
    rw [List.map_append, List.flatten_append, List.map_cons, List.flatten_cons]
  apply loop.spec_decr_nat (fun s : alloc.vec.Vec Std.U8 × Std.Usize => xs.length - s.2.val)
    (fun s => s.2.val ≤ xs.length ∧ Put out0 ((xs.take s.2.val).map enc).flatten s.1)
  · rintro ⟨out, i⟩ ⟨hi, hp⟩
    dsimp only at hi hp
    by_cases hin : i.val < xs.length
    · have hl := hp.len
      have hs := congrArg List.length (hsplit i.val hin)
      rw [List.length_append, List.length_append] at hs
      apply WP.spec_mono (hstep out i hin (by omega))
      rintro _ ⟨out', i', rfl, hi', hp'⟩
      dsimp only
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      have he : ([xs[i.val]].map enc).flatten = enc xs[i.val] := by simp
      rw [hi', ← List.take_append_getElem hin, List.map_append, List.flatten_append, he]
      exact hp.trans hp'
    · have hin' : i.val = xs.length := by omega
      rw [hdone out i hin', WP.spec_ok]
      dsimp only
      rw [hin', List.take_length] at hp
      exact hp
  · refine ⟨by simp, ?_⟩
    simp [Put]

/-- Room for a list's count, then for its elements. -/
theorem listed_length {α : Type} (enc : α → List ℕ) (xs : List α) :
    (listed enc xs).length = 8 + (xs.map enc).flatten.length := by
  rw [listed, List.length_append, le_length]

theorem put_rows_spec (out : alloc.vec.Vec Std.U8) (rows : alloc.vec.Vec calibrator_bytes.Row)
    (h : out.val.length + (listed rowEnc rows.val).length ≤ Usize.max) :
    calibrator_bytes.put_rows out (alloc.vec.Vec.deref rows) ⦃ o =>
      Put out (listed rowEnc rows.val) o ⦄ := by
  rw [listed_length] at h
  unfold calibrator_bytes.put_rows calibrator_bytes.put_rows_loop
  simp only [lift, bind_ok]
  put_next (put_u64_spec out _ (by omega)) as o1 p1 lo1
  rw [le_length] at lo1
  rw [len_u64, deref_val] at p1
  apply WP.spec_mono (put_loop rowEnc rows.val _ ?_ ?_ o1 (by omega)) fun o p => p1.trans p
  · intro o i hi hr
    dsimp only
    unfold calibrator_bytes.put_rows_loop.body
    dsimp only
    rw [if_pos' (len_lt.mpr (by rw [deref_val]; exact hi))]
    have hb : i.val < (alloc.vec.Vec.deref rows).length := by rw [deref_length]; exact hi
    step with Slice.index_usize_spec as ⟨r, hrr⟩
    have hr' : r = rows.val[i.val] := by rw [hrr]; simp only [deref_val]
    rw [← hr'] at hr ⊢
    put_next (put_row_spec o r hr) as o2 p2 lo2
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨o2, i2, rfl, hi2, p2⟩
  · intro o i hi
    dsimp only
    unfold calibrator_bytes.put_rows_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := len_lt.mp hlt; rw [deref_val] at this; omega)]

theorem put_tree_spec (out : alloc.vec.Vec Std.U8) (t : gbdt.RegressionTree)
    (h : out.val.length + (treeEnc t).length ≤ Usize.max) :
    calibrator_bytes.put_tree out t ⦃ o => Put out (treeEnc t) o ⦄ := by
  rw [treeEnc, listed_length] at h
  unfold calibrator_bytes.put_tree calibrator_bytes.put_tree_loop
  simp only [lift, bind_ok]
  put_next (put_u64_spec out _ (by omega)) as o1 p1 lo1
  rw [le_length] at lo1
  rw [vec_len_u64] at p1
  apply WP.spec_mono (put_loop nodeEnc t.nodes.val _ ?_ ?_ o1 (by omega)) fun o p => p1.trans p
  · intro o i hi hr
    dsimp only
    unfold calibrator_bytes.put_tree_loop.body
    dsimp only
    rw [if_pos' (vec_len_lt.mpr hi)]
    step with alloc.vec.Vec.index_usize_spec as ⟨r, hrr⟩
    rw [← hrr] at hr ⊢
    put_next (put_node_spec o r hr) as o2 p2 lo2
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨o2, i2, rfl, hi2, p2⟩
  · intro o i hi
    dsimp only
    unfold calibrator_bytes.put_tree_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := vec_len_lt.mp hlt; omega)]

theorem put_member_spec (out : alloc.vec.Vec Std.U8) (m : gbdt.GbdtMember)
    (h : out.val.length + (memberEnc m).length ≤ Usize.max) :
    calibrator_bytes.put_member out m ⦃ o => Put out (memberEnc m) o ⦄ := by
  rw [memberEnc, List.length_append, listed_length] at h
  unfold calibrator_bytes.put_member calibrator_bytes.put_member_loop
  simp only [lift, bind_ok]
  put_next (put_f64_spec out m.base_score (by omega)) as o0 p0 lo0
  put_next (put_u64_spec o0 _ (by omega)) as o1 p1 lo1
  rw [le_length] at lo1
  rw [vec_len_u64] at p1
  apply WP.spec_mono (put_loop treeEnc m.trees.val _ ?_ ?_ o1 (by omega))
    fun o p => p0.trans (p1.trans p)
  · intro o i hi hr
    dsimp only
    unfold calibrator_bytes.put_member_loop.body
    dsimp only
    rw [if_pos' (vec_len_lt.mpr hi)]
    step with alloc.vec.Vec.index_usize_spec as ⟨r, hrr⟩
    rw [← hrr] at hr ⊢
    put_next (put_tree_spec o r hr) as o2 p2 lo2
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨o2, i2, rfl, hi2, p2⟩
  · intro o i hi
    dsimp only
    unfold calibrator_bytes.put_member_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := vec_len_lt.mp hlt; omega)]

theorem put_ensemble_spec (out : alloc.vec.Vec Std.U8) (e : gbdt.GbdtEnsemble)
    (h : out.val.length + (ensembleEnc e).length ≤ Usize.max) :
    calibrator_bytes.put_ensemble out e ⦃ o => Put out (ensembleEnc e) o ⦄ := by
  simp only [ensembleEnc, List.length_append, listed_length, le_length] at h
  unfold calibrator_bytes.put_ensemble calibrator_bytes.put_ensemble_loop
  simp only [lift, bind_ok]
  put_next (put_u64_spec out _ (by omega)) as o0 p0 lo0
  rw [le_length] at lo0
  rw [cast_usize_u64] at p0
  put_next (put_f64_spec o0 e.oob_var (by omega)) as o1 p1 lo1
  put_next (put_f64_spec o1 e.min_target (by omega)) as o2 p2 lo2
  put_next (put_f64_spec o2 e.max_target (by omega)) as o3 p3 lo3
  put_next (put_u64_spec o3 _ (by omega)) as o4 p4 lo4
  rw [le_length] at lo4
  rw [vec_len_u64] at p4
  apply WP.spec_mono (put_loop memberEnc e.members.val _ ?_ ?_ o4 (by omega))
    fun o p => p0.trans (p1.trans (p2.trans (p3.trans (p4.trans p))))
  · intro o i hi hr
    dsimp only
    unfold calibrator_bytes.put_ensemble_loop.body
    dsimp only
    rw [if_pos' (vec_len_lt.mpr hi)]
    step with alloc.vec.Vec.index_usize_spec as ⟨r, hrr⟩
    rw [← hrr] at hr ⊢
    put_next (put_member_spec o r hr) as o5 p5 lo5
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨o5, i2, rfl, hi2, p5⟩
  · intro o i hi
    dsimp only
    unfold calibrator_bytes.put_ensemble_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := vec_len_lt.mp hlt; omega)]

/-- `encode(fitted, ensemble)`: the calibrator's bytes. -/
theorem encode_spec (f : calibrator_bytes.Fitted) (e : Option gbdt.GbdtEnsemble)
    (h : (calibratorEnc f e).length ≤ Usize.max) :
    calibrator_bytes.encode f e ⦃ out => vals out.val = calibratorEnc f e ⦄ := by
  simp only [calibratorEnc, fittedEnc, List.length_append, le_length] at h
  have h0 : (alloc.vec.Vec.new Std.U8).val.length = 0 := by simp
  unfold calibrator_bytes.encode
  dsimp only
  put_next (put_u64_spec _ calibrator_bytes.FORMAT (by omega)) as o0 p0 lo0
  rw [le_length] at lo0
  put_next (put_f64_spec o0 f.global_bias (by omega)) as o1 p1 lo1
  put_next (put_f64_spec o1 f.global_var (by omega)) as o2 p2 lo2
  put_next (put_u64_spec o2 f.global_count (by omega)) as o3 p3 lo3
  rw [le_length] at lo3
  put_next (put_f64_spec o3 f.min_log_residual (by omega)) as o4 p4 lo4
  put_next (put_f64_spec o4 f.max_log_residual (by omega)) as o5 p5 lo5
  put_next (put_u64_spec o5 f.min_gbdt_cell_rows (by omega)) as o6 p6 lo6
  rw [le_length] at lo6
  put_next (put_rows_spec o6 f.skus (by omega)) as o7 p7 lo7
  put_next (put_rows_spec o7 f.families (by omega)) as o8 p8 lo8
  put_next (put_rows_spec o8 f.pairs (by omega)) as o9 p9 lo9
  put_next (put_rows_spec o9 f.feature_counts (by omega)) as o10 p10 lo10
  have hall : ∀ o, Put o10 (optionalEnc e) o → vals o.val = calibratorEnc f e := by
    intro o p
    have hf := p1.trans (p2.trans (p3.trans (p4.trans (p5.trans (p6.trans (p7.trans (p8.trans
      (p9.trans p10))))))))
    have ht := p0.trans (hf.trans p)
    unfold Put at ht
    have hn : vals (alloc.vec.Vec.new Std.U8).val = [] := by simp [vals]
    rw [hn, List.nil_append] at ht
    exact ht
  cases e with
  | none =>
    dsimp only
    rw [optionalEnc, le_length] at h
    exact WP.spec_mono (put_u64_spec o10 0#u64 (by omega)) fun o p => hall o p
  | some e =>
    dsimp only
    rw [optionalEnc, List.length_append, le_length] at h
    put_next (put_u64_spec o10 1#u64 (by omega)) as o11 p11 lo11
    rw [le_length] at lo11
    exact WP.spec_mono (put_ensemble_spec o11 e (by omega)) fun o p => hall o (p11.trans p)

/-! ## Reading -/

/-- What is left of the bytes from place `a` on. -/
def Tail (bytes : Slice Std.U8) (a : ℕ) (l : List ℕ) : Prop :=
  a ≤ bytes.val.length ∧ (vals bytes.val).drop a = l

theorem Tail.advance {bytes : Slice Std.U8} {a : ℕ} {p l : List ℕ} (h : Tail bytes a (p ++ l)) :
    a + p.length ≤ bytes.val.length ∧ Tail bytes (a + p.length) l := by
  obtain ⟨hle, hd⟩ := h
  have hlen := congrArg List.length hd
  rw [List.length_drop, vals_length, List.length_append] at hlen
  have h1 : a + p.length ≤ bytes.val.length := by omega
  refine ⟨h1, h1, ?_⟩
  rw [← List.drop_drop, hd, List.drop_left]

theorem Tail.byte {bytes : Slice Std.U8} {a : ℕ} {p l : List ℕ} (h : Tail bytes a (p ++ l)) {i : ℕ}
    (hi : i < bytes.val.length) (k : ℕ) (hk : k < p.length) (hik : i = a + k) :
    (bytes.val[i]).val = p[k] := by
  have h1 := congrArg (fun l : List ℕ => l[k]?) h.2
  rw [List.getElem?_drop, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, vals,
    List.getElem?_map, ← hik, List.getElem?_eq_getElem hi, Option.map_some, Option.some.injEq] at h1
  exact h1

@[simp] theorem branch_some {α : Type} (x : α) :
    core.option.Option.Insts.CoreOpsTry_traitTry.branch (some x) =
      ok (core.ops.control_flow.ControlFlow.Continue x) := rfl

theorem read_bind {α β : Type} {m : Result (Option (α × Std.Usize))}
    {k : Option (α × Std.Usize) → Result β} {x : α} {bytes : Slice Std.U8} {rest : List ℕ}
    {P : β → Prop}
    (h : m ⦃ r => ∃ a : Std.Usize, r = some (x, a) ∧ Tail bytes a.val rest ⦄)
    (hk : ∀ a : Std.Usize, Tail bytes a.val rest → k (some (x, a)) ⦃ P ⦄) :
    Bind.bind m k ⦃ P ⦄ := by
  apply WP.spec_bind h
  rintro _ ⟨a, rfl, ht⟩
  exact hk a ht

/-- Call the reader `h` states what returns, naming the place after what it read. -/
local macro "read_next " h:term " as " a:ident t:ident : tactic =>
  `(tactic| (refine read_bind $h ?_; intro $a $t; simp only [branch_some, bind_ok, Std.uncurry_apply_pair]))

theorem u64_from_le (a : Std.Array Std.U8 8#usize) :
    (core.num.U64.from_le_bytes a).val = unle (vals a.val) := by
  have h : (core.num.U64.from_le_bytes a).val =
      (BitVec.fromLEBytes (a.val.map U8.bv)).toNat := rfl
  rw [h, Rime.Canon.fromLEBytes_toNat, List.map_map]
  rfl

theorem u16_from_le (a : Std.Array Std.U8 2#usize) :
    (core.num.U16.from_le_bytes a).val = unle (vals a.val) := by
  have h : (core.num.U16.from_le_bytes a).val =
      (BitVec.fromLEBytes (a.val.map U8.bv)).toNat := rfl
  rw [h, Rime.Canon.fromLEBytes_toNat, List.map_map]
  rfl

theorem read_number_spec (bytes : Slice Std.U8) (a : Std.Usize) (n : ℕ) (hn : n < 256 ^ 8)
    (rest : List ℕ) (h : Tail bytes a.val (le 8 n ++ rest)) :
    calibrator_bytes.read_u64 bytes a ⦃ r => ∃ (v : Std.U64) (a' : Std.Usize),
      r = some (v, a') ∧ v.val = n ∧ Tail bytes a'.val rest ⦄ := by
  obtain ⟨hle, hadv⟩ := h.advance
  rw [le_length] at hle hadv
  have hle' : a.val + 8 ≤ bytes.length := hle
  have hk : ∀ k, k < 8 → k < (le 8 n).length := fun k hk => by rw [le_length]; exact hk
  unfold calibrator_bytes.read_u64
  dsimp only
  step with Usize.sub_spec as ⟨room, hroom⟩
  rw [if_neg' (by scalar_tac)]
  step with Slice.index_usize_spec as ⟨b0, h0⟩
  step with Usize.add_spec as ⟨a1, ha1⟩
  step with Slice.index_usize_spec as ⟨b1, h1⟩
  step with Usize.add_spec as ⟨a2, ha2⟩
  step with Slice.index_usize_spec as ⟨b2, h2⟩
  step with Usize.add_spec as ⟨a3, ha3⟩
  step with Slice.index_usize_spec as ⟨b3, h3⟩
  step with Usize.add_spec as ⟨a4, ha4⟩
  step with Slice.index_usize_spec as ⟨b4, h4⟩
  step with Usize.add_spec as ⟨a5, ha5⟩
  step with Slice.index_usize_spec as ⟨b5, h5⟩
  step with Usize.add_spec as ⟨a6, ha6⟩
  step with Slice.index_usize_spec as ⟨b6, h6⟩
  step with Usize.add_spec as ⟨a7, ha7⟩
  step with Slice.index_usize_spec as ⟨b7, h7⟩
  simp only [lift, bind_ok]
  step with Usize.add_spec as ⟨a8, ha8⟩
  refine ⟨_, a8, rfl, ?_, by rw [ha8]; exact hadv⟩
  have e0 : b0.val = (le 8 n)[0]'(hk 0 (by omega)) := by rw [h0]; exact h.byte _ 0 _ (by omega)
  have e1 : b1.val = (le 8 n)[1]'(hk 1 (by omega)) := by rw [h1]; exact h.byte _ 1 _ (by omega)
  have e2 : b2.val = (le 8 n)[2]'(hk 2 (by omega)) := by rw [h2]; exact h.byte _ 2 _ (by omega)
  have e3 : b3.val = (le 8 n)[3]'(hk 3 (by omega)) := by rw [h3]; exact h.byte _ 3 _ (by omega)
  have e4 : b4.val = (le 8 n)[4]'(hk 4 (by omega)) := by rw [h4]; exact h.byte _ 4 _ (by omega)
  have e5 : b5.val = (le 8 n)[5]'(hk 5 (by omega)) := by rw [h5]; exact h.byte _ 5 _ (by omega)
  have e6 : b6.val = (le 8 n)[6]'(hk 6 (by omega)) := by rw [h6]; exact h.byte _ 6 _ (by omega)
  have e7 : b7.val = (le 8 n)[7]'(hk 7 (by omega)) := by rw [h7]; exact h.byte _ 7 _ (by omega)
  have hl : [b0.val, b1.val, b2.val, b3.val, b4.val, b5.val, b6.val, b7.val] = le 8 n := by
    rw [e0, e1, e2, e3, e4, e5, e6, e7]; rfl
  rw [u64_from_le]
  show unle [b0.val, b1.val, b2.val, b3.val, b4.val, b5.val, b6.val, b7.val] = n
  rw [hl, unle_le_of_lt hn]

theorem read_u64_spec (bytes : Slice Std.U8) (a : Std.Usize) (v : Std.U64) (rest : List ℕ)
    (h : Tail bytes a.val (le 8 v.val ++ rest)) :
    calibrator_bytes.read_u64 bytes a ⦃ r => ∃ a' : Std.Usize, r = some (v, a') ∧
      Tail bytes a'.val rest ⦄ := by
  have hv : v.val < 256 ^ 8 := lt_of_lt_of_eq v.bv.isLt (by simp)
  apply WP.spec_mono (read_number_spec bytes a v.val hv rest h)
  rintro _ ⟨w, a', rfl, hw, ht⟩
  rw [scalar_eq_of_val hw]
  exact ⟨a', rfl, ht⟩

theorem read_u16_spec (bytes : Slice Std.U8) (a : Std.Usize) (v : Std.U16) (rest : List ℕ)
    (h : Tail bytes a.val (le 2 v.val ++ rest)) :
    calibrator_bytes.read_u16 bytes a ⦃ r => ∃ a' : Std.Usize, r = some (v, a') ∧
      Tail bytes a'.val rest ⦄ := by
  have hv : v.val < 256 ^ 2 := lt_of_lt_of_eq v.bv.isLt (by simp)
  obtain ⟨hle, hadv⟩ := h.advance
  rw [le_length] at hle hadv
  have hle' : a.val + 2 ≤ bytes.length := hle
  have hk : ∀ k, k < 2 → k < (le 2 v.val).length := fun k hk => by rw [le_length]; exact hk
  unfold calibrator_bytes.read_u16
  dsimp only
  step with Usize.sub_spec as ⟨room, hroom⟩
  rw [if_neg' (by scalar_tac)]
  step with Slice.index_usize_spec as ⟨b0, h0⟩
  step with Usize.add_spec as ⟨a1, ha1⟩
  step with Slice.index_usize_spec as ⟨b1, h1⟩
  simp only [lift, bind_ok]
  step with Usize.add_spec as ⟨a2, ha2⟩
  have e0 : b0.val = (le 2 v.val)[0]'(hk 0 (by omega)) := by
    rw [h0]; exact h.byte _ 0 _ (by omega)
  have e1 : b1.val = (le 2 v.val)[1]'(hk 1 (by omega)) := by
    rw [h1]; exact h.byte _ 1 _ (by omega)
  have hl : [b0.val, b1.val] = le 2 v.val := by rw [e0, e1]; rfl
  have hw : core.num.U16.from_le_bytes (Array.make 2#usize [b0, b1]) = v := by
    apply scalar_eq_of_val
    rw [u16_from_le]
    show unle [b0.val, b1.val] = v.val
    rw [hl, unle_le_of_lt hv]
  exact ⟨a2, by rw [hw], by rw [ha2]; exact hadv⟩

/-- A datum that is no NaN, read back from its bits. -/
theorem from_bits_repr {x : F64} (hx : x.isNaN = false) {v : Std.U64}
    (hv : v.val = x.repr.toNat) : core.f64.from_bits v = x := by
  have hb : v.bv = x.repr := BitVec.eq_of_toNat_eq hv
  have hn : ¬ (x.isNaN = true) := by rw [hx]; exact Bool.false_ne_true
  show (IEEEFloat.ofRepr v.bv : F64) = x
  rw [hb]
  exact if_neg' hn

theorem read_f64_spec (bytes : Slice Std.U8) (a : Std.Usize) (x : F64) (hx : x.isNaN = false)
    (rest : List ℕ) (h : Tail bytes a.val (f64Enc x ++ rest)) :
    calibrator_bytes.read_f64 bytes a ⦃ r => ∃ a' : Std.Usize, r = some (x, a') ∧
      Tail bytes a'.val rest ⦄ := by
  have hn : x.repr.toNat < 256 ^ 8 := lt_of_lt_of_eq x.repr.isLt (by simp [FloatFormat.width])
  unfold calibrator_bytes.read_f64
  apply WP.spec_bind (read_number_spec bytes a x.repr.toNat hn rest h)
  rintro _ ⟨v, a', rfl, hv, ht⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair, lift, from_bits_repr hx hv, WP.spec_ok]
  exact ⟨a', rfl, ht⟩

theorem read_text_spec (bytes : Slice Std.U8) (a : Std.Usize) (t : alloc.vec.Vec Std.U8)
    (rest : List ℕ) (h : Tail bytes a.val (textEnc t ++ rest)) :
    calibrator_bytes.read_text bytes a ⦃ r => ∃ a' : Std.Usize, r = some (t, a') ∧
      Tail bytes a'.val rest ⦄ := by
  rw [textEnc, lenPrefixed, List.append_assoc] at h
  have ht := vec_fits t
  have hcap := usize_max_lt
  unfold calibrator_bytes.read_text
  apply WP.spec_bind (read_number_spec bytes a _ (by rw [vals_length]; omega) _ h)
  rintro _ ⟨len, a1, rfl, hlen, h1⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair]
  obtain ⟨hle, hadv⟩ := h1.advance
  rw [vals_length] at hlen hle hadv
  have hle' : a1.val + t.val.length ≤ bytes.length := hle
  have hc : (UScalar.cast .Usize len).val = t.val.length := by
    rw [cast_usize_val len (by omega), hlen]
  step with Usize.sub_spec as ⟨room, hroom⟩
  have hroom' : room.val = bytes.length - a1.val := by scalar_tac
  simp only [lift, bind_ok]
  rw [if_neg' (by rw [gt_iff_lt, UScalar.lt_equiv, cast_usize_u64]; omega)]
  step with Usize.add_spec as ⟨e, he⟩
  apply WP.spec_bind (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec
    { start := a1, «end» := e } bytes (by scalar_tac) (by scalar_tac))
  rintro s ⟨hs, _⟩
  apply WP.spec_bind (alloc.slice.Slice.to_vec_spec core.clone.CloneU8 s fun _ _ => rfl)
  intro w hw
  have hwt : w = t := by
    apply vec_ext
    apply vals_injective
    have hsw : w.val = s.val := by rw [hw]; rfl
    have hn : e.val - a1.val = (vals t.val).length := by rw [vals_length]; omega
    rw [hsw, hs]
    show vals ((bytes.val.drop a1.val).take (e.val - a1.val)) = vals t.val
    rw [vals, List.map_take, List.map_drop, hn]
    have hd := h1.2
    rw [vals] at hd
    rw [hd, List.take_left]
  simp only [WP.spec_ok]
  exact ⟨e, by rw [hwt], by rw [he, hc]; exact hadv⟩

/-- A row of numbers. -/
def RowOk (r : calibrator_bytes.Row) : Prop := r.bias.isNaN = false ∧ r.variance.isNaN = false

theorem read_row_spec (bytes : Slice Std.U8) (a : Std.Usize) (r : calibrator_bytes.Row)
    (hr : RowOk r) (rest : List ℕ) (h : Tail bytes a.val (rowEnc r ++ rest)) :
    calibrator_bytes.read_row bytes a ⦃ o => ∃ a' : Std.Usize, o = some (r, a') ∧
      Tail bytes a'.val rest ⦄ := by
  simp only [rowEnc, List.append_assoc] at h
  unfold calibrator_bytes.read_row
  read_next (read_text_spec bytes a r.sku _ h) as a1 h1
  read_next (read_text_spec bytes a1 r.family _ h1) as a2 h2
  read_next (read_f64_spec bytes a2 r.bias hr.1 _ h2) as a3 h3
  read_next (read_f64_spec bytes a3 r.variance hr.2 _ h3) as a4 h4
  read_next (read_u64_spec bytes a4 r.count _ h4) as a5 h5
  simp only [WP.spec_ok]
  exact ⟨a5, rfl, h5⟩

theorem read_node_spec (bytes : Slice Std.U8) (a : Std.Usize) (n : gbdt.TreeNode)
    (hn : n.value.isNaN = false) (rest : List ℕ) (h : Tail bytes a.val (nodeEnc n ++ rest)) :
    calibrator_bytes.read_node bytes a ⦃ o => ∃ a' : Std.Usize, o = some (n, a') ∧
      Tail bytes a'.val rest ⦄ := by
  simp only [nodeEnc, List.append_assoc] at h
  unfold calibrator_bytes.read_node
  read_next (read_u16_spec bytes a n.feature _ h) as a1 h1
  read_next (read_u16_spec bytes a1 n.left _ h1) as a2 h2
  read_next (read_u16_spec bytes a2 n.right _ h2) as a3 h3
  read_next (read_f64_spec bytes a3 n.value hn _ h3) as a4 h4
  simp only [WP.spec_ok]
  exact ⟨a4, rfl, h4⟩

/-- A loop whose `i`th step reads `xs[i]` reads them all, and returns what `mk` makes of them. -/
theorem read_loop {α β : Type} (bytes : Slice Std.U8) (enc : α → List ℕ) (xs : List α)
    (mk : alloc.vec.Vec α → β) (rest : List ℕ)
    (body : Std.Usize × alloc.vec.Vec α × Std.U64 →
      Result (ControlFlow (Std.Usize × alloc.vec.Vec α × Std.U64) (Option (β × Std.Usize))))
    (hstep : ∀ (a : Std.Usize) (out : alloc.vec.Vec α) (i : Std.U64) (x : α) (tl : List ℕ),
      x ∈ xs → i.val < xs.length → out.val.length = i.val → Tail bytes a.val (enc x ++ tl) →
      body (a, out, i) ⦃ r => ∃ (a' : Std.Usize) (out' : alloc.vec.Vec α) (i' : Std.U64),
        r = cont (a', out', i') ∧ i'.val = i.val + 1 ∧ out'.val = out.val ++ [x] ∧
        Tail bytes a'.val tl ⦄)
    (hdone : ∀ (a : Std.Usize) (out : alloc.vec.Vec α) (i : Std.U64), i.val = xs.length →
      body (a, out, i) = ok (done (some (mk out, a))))
    (a0 : Std.Usize) (h0 : Tail bytes a0.val ((xs.map enc).flatten ++ rest)) :
    loop body (a0, alloc.vec.Vec.new α, 0#u64) ⦃ r => ∃ (out : alloc.vec.Vec α) (a' : Std.Usize),
      r = some (mk out, a') ∧ out.val = xs ∧ Tail bytes a'.val rest ⦄ := by
  apply loop.spec_decr_nat
    (fun s : Std.Usize × alloc.vec.Vec α × Std.U64 => xs.length - s.2.2.val)
    (fun s => s.2.2.val ≤ xs.length ∧ s.2.1.val = xs.take s.2.2.val ∧
      Tail bytes s.1.val (((xs.drop s.2.2.val).map enc).flatten ++ rest))
  · rintro ⟨a, out, i⟩ ⟨hi, ho, ht⟩
    dsimp only at hi ho ht
    by_cases hin : i.val < xs.length
    · rw [List.drop_eq_getElem_cons hin, List.map_cons, List.flatten_cons, List.append_assoc] at ht
      have hol : out.val.length = i.val := by rw [ho, List.length_take]; omega
      apply WP.spec_mono (hstep a out i xs[i.val] _ (List.getElem_mem hin) hin hol ht)
      rintro _ ⟨a', out', i', rfl, hi', ho', ht'⟩
      dsimp only
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · rw [ho', ho, hi', List.take_append_getElem hin]
      · rw [hi']; exact ht'
    · have hin' : i.val = xs.length := by omega
      rw [hdone a out i hin', WP.spec_ok]
      dsimp only
      rw [hin', List.take_length] at ho
      rw [hin', List.drop_length] at ht
      exact ⟨out, a, rfl, ho, ht⟩
  · exact ⟨by simp, by simp, by simpa using h0⟩

theorem read_rows_spec (bytes : Slice Std.U8) (a : Std.Usize)
    (rows : alloc.vec.Vec calibrator_bytes.Row) (hr : ∀ r ∈ rows.val, RowOk r) (rest : List ℕ)
    (h : Tail bytes a.val (listed rowEnc rows.val ++ rest)) :
    calibrator_bytes.read_rows bytes a ⦃ o => ∃ a' : Std.Usize, o = some (rows, a') ∧
      Tail bytes a'.val rest ⦄ := by
  rw [listed, List.append_assoc] at h
  have hc := vec_fits rows
  have hcap := usize_max_lt
  unfold calibrator_bytes.read_rows calibrator_bytes.read_rows_loop
  apply WP.spec_bind (read_number_spec bytes a _ (by omega) _ h)
  rintro _ ⟨len, a1, rfl, hlen, h1⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair]
  apply WP.spec_mono (read_loop bytes rowEnc rows.val (fun v => v) rest _ ?_ ?_ a1 h1)
  · rintro _ ⟨out, a2, rfl, ho, h2⟩
    exact ⟨a2, by rw [vec_ext ho], h2⟩
  · intro a2 out i x tl hx hi ho ht
    dsimp only
    unfold calibrator_bytes.read_rows_loop.body
    rw [if_pos' (by scalar_tac)]
    apply WP.spec_bind (read_row_spec bytes a2 x (hr x hx) tl ht)
    rintro _ ⟨a3, rfl, h3⟩
    dsimp only
    step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
    step with U64.add_spec as ⟨i1, hi1⟩
    exact ⟨a3, o1, i1, rfl, hi1, ho1, h3⟩
  · intro a2 out i hi
    dsimp only
    unfold calibrator_bytes.read_rows_loop.body
    rw [if_neg' (by scalar_tac)]

/-- A tree whose values are numbers. -/
def NumberTree (t : gbdt.RegressionTree) : Prop := ∀ n ∈ t.nodes.val, n.value.isNaN = false

theorem read_tree_spec (bytes : Slice Std.U8) (a : Std.Usize) (t : gbdt.RegressionTree)
    (hr : NumberTree t) (rest : List ℕ) (h : Tail bytes a.val (treeEnc t ++ rest)) :
    calibrator_bytes.read_tree bytes a ⦃ o => ∃ a' : Std.Usize, o = some (t, a') ∧
      Tail bytes a'.val rest ⦄ := by
  rw [treeEnc, listed, List.append_assoc] at h
  have hc := vec_fits t.nodes
  have hcap := usize_max_lt
  unfold calibrator_bytes.read_tree calibrator_bytes.read_tree_loop
  apply WP.spec_bind (read_number_spec bytes a _ (by omega) _ h)
  rintro _ ⟨len, a1, rfl, hlen, h1⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair]
  apply WP.spec_mono (read_loop bytes nodeEnc t.nodes.val (fun nodes => { nodes }) rest _ ?_ ?_ a1 h1)
  · rintro _ ⟨out, a2, rfl, ho, h2⟩
    exact ⟨a2, by rw [vec_ext ho], h2⟩
  · intro a2 out i x tl hx hi ho ht
    dsimp only
    unfold calibrator_bytes.read_tree_loop.body
    rw [if_pos' (by scalar_tac)]
    apply WP.spec_bind (read_node_spec bytes a2 x (hr x hx) tl ht)
    rintro _ ⟨a3, rfl, h3⟩
    dsimp only
    step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
    step with U64.add_spec as ⟨i1, hi1⟩
    exact ⟨a3, o1, i1, rfl, hi1, ho1, h3⟩
  · intro a2 out i hi
    dsimp only
    unfold calibrator_bytes.read_tree_loop.body
    rw [if_neg' (by scalar_tac)]

/-- A member whose numbers are numbers. -/
def NumberMember (m : gbdt.GbdtMember) : Prop :=
  m.base_score.isNaN = false ∧ ∀ t ∈ m.trees.val, NumberTree t

theorem read_member_spec (bytes : Slice Std.U8) (a : Std.Usize) (m : gbdt.GbdtMember)
    (hr : NumberMember m) (rest : List ℕ) (h : Tail bytes a.val (memberEnc m ++ rest)) :
    calibrator_bytes.read_member bytes a ⦃ o => ∃ a' : Std.Usize, o = some (m, a') ∧
      Tail bytes a'.val rest ⦄ := by
  simp only [memberEnc, listed, List.append_assoc] at h
  have hc := vec_fits m.trees
  have hcap := usize_max_lt
  unfold calibrator_bytes.read_member calibrator_bytes.read_member_loop
  read_next (read_f64_spec bytes a m.base_score hr.1 _ h) as a0 h0
  apply WP.spec_bind (read_number_spec bytes a0 _ (by omega) _ h0)
  rintro _ ⟨len, a1, rfl, hlen, h1⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair]
  apply WP.spec_mono (read_loop bytes treeEnc m.trees.val
    (fun trees => { base_score := m.base_score, trees }) rest _ ?_ ?_ a1 h1)
  · rintro _ ⟨out, a2, rfl, ho, h2⟩
    exact ⟨a2, by rw [vec_ext ho], h2⟩
  · intro a2 out i x tl hx hi ho ht
    dsimp only
    unfold calibrator_bytes.read_member_loop.body
    rw [if_pos' (by scalar_tac)]
    apply WP.spec_bind (read_tree_spec bytes a2 x (hr.2 x hx) tl ht)
    rintro _ ⟨a3, rfl, h3⟩
    dsimp only
    step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
    step with U64.add_spec as ⟨i1, hi1⟩
    exact ⟨a3, o1, i1, rfl, hi1, ho1, h3⟩
  · intro a2 out i hi
    dsimp only
    unfold calibrator_bytes.read_member_loop.body
    rw [if_neg' (by scalar_tac)]

/-- An ensemble whose numbers are numbers and whose features a node can name. -/
structure NumberEnsemble (e : gbdt.GbdtEnsemble) : Prop where
  width : e.feature_dim.val ≤ U16.max
  oob : e.oob_var.isNaN = false
  min : e.min_target.isNaN = false
  max : e.max_target.isNaN = false
  members : ∀ m ∈ e.members.val, NumberMember m

theorem read_ensemble_spec (bytes : Slice Std.U8) (a : Std.Usize) (e : gbdt.GbdtEnsemble)
    (hr : NumberEnsemble e) (rest : List ℕ) (h : Tail bytes a.val (ensembleEnc e ++ rest)) :
    calibrator_bytes.read_ensemble bytes a ⦃ o => ∃ a' : Std.Usize, o = some (e, a') ∧
      Tail bytes a'.val rest ⦄ := by
  simp only [ensembleEnc, listed, List.append_assoc] at h
  have hc := vec_fits e.members
  have hcap := usize_max_lt
  have hw := hr.width
  have h16 : U16.max < 256 ^ 8 := by simp [U16.max_eq]
  have hmax : (core.convert.num.FromU64U16.from core.num.U16.MAX).val = U16.max := by
    rw [core.convert.num.FromU64U16.from_val_eq, U16.max_eq]; decide
  unfold calibrator_bytes.read_ensemble calibrator_bytes.read_ensemble_loop
  apply WP.spec_bind (read_number_spec bytes a _ (by omega) _ h)
  rintro _ ⟨dim, a0, rfl, hdim, h0⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair, lift]
  rw [if_neg' (by rw [gt_iff_lt, UScalar.lt_equiv, hmax]; omega)]
  have hdim' : UScalar.cast .Usize dim = e.feature_dim := by
    apply scalar_eq_of_val
    rw [cast_usize_val dim (by rw [hdim]; scalar_tac), hdim]
  read_next (read_f64_spec bytes a0 e.oob_var hr.oob _ h0) as a1 h1
  read_next (read_f64_spec bytes a1 e.min_target hr.min _ h1) as a2 h2
  read_next (read_f64_spec bytes a2 e.max_target hr.max _ h2) as a3 h3
  apply WP.spec_bind (read_number_spec bytes a3 _ (by omega) _ h3)
  rintro _ ⟨len, a4, rfl, hlen, h4⟩
  simp only [branch_some, bind_ok, Std.uncurry_apply_pair]
  apply WP.spec_mono (read_loop bytes memberEnc e.members.val
    (fun members => { e with members }) rest _ ?_ ?_ a4 h4)
  · rintro _ ⟨out, a5, rfl, ho, h5⟩
    exact ⟨a5, by rw [vec_ext ho], h5⟩
  · intro a5 out i x tl hx hi ho ht
    dsimp only
    unfold calibrator_bytes.read_ensemble_loop.body
    rw [if_pos' (by scalar_tac)]
    apply WP.spec_bind (read_member_spec bytes a5 x (hr.members x hx) tl ht)
    rintro _ ⟨a6, rfl, h6⟩
    dsimp only
    step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
    step with U64.add_spec as ⟨i1, hi1⟩
    exact ⟨a6, o1, i1, rfl, hi1, ho1, h6⟩
  · intro a5 out i hi
    dsimp only
    unfold calibrator_bytes.read_ensemble_loop.body
    rw [if_neg' (by scalar_tac)]
    simp only [lift, bind_ok, hdim']

/-- What was fitted, its numbers numbers. -/
structure NumberFitted (f : calibrator_bytes.Fitted) : Prop where
  global_bias : f.global_bias.isNaN = false
  global_var : f.global_var.isNaN = false
  min : f.min_log_residual.isNaN = false
  max : f.max_log_residual.isNaN = false
  skus : ∀ r ∈ f.skus.val, RowOk r
  families : ∀ r ∈ f.families.val, RowOk r
  pairs : ∀ r ∈ f.pairs.val, RowOk r
  feature_counts : ∀ r ∈ f.feature_counts.val, RowOk r

theorem read_fitted_spec (bytes : Slice Std.U8) (a : Std.Usize) (f : calibrator_bytes.Fitted)
    (hr : NumberFitted f) (rest : List ℕ) (h : Tail bytes a.val (fittedEnc f ++ rest)) :
    calibrator_bytes.read_fitted bytes a ⦃ o => ∃ a' : Std.Usize, o = some (f, a') ∧
      Tail bytes a'.val rest ⦄ := by
  simp only [fittedEnc, List.append_assoc] at h
  unfold calibrator_bytes.read_fitted
  read_next (read_f64_spec bytes a f.global_bias hr.global_bias _ h) as a1 h1
  read_next (read_f64_spec bytes a1 f.global_var hr.global_var _ h1) as a2 h2
  read_next (read_u64_spec bytes a2 f.global_count _ h2) as a3 h3
  read_next (read_f64_spec bytes a3 f.min_log_residual hr.min _ h3) as a4 h4
  read_next (read_f64_spec bytes a4 f.max_log_residual hr.max _ h4) as a5 h5
  read_next (read_u64_spec bytes a5 f.min_gbdt_cell_rows _ h5) as a6 h6
  read_next (read_rows_spec bytes a6 f.skus hr.skus _ h6) as a7 h7
  read_next (read_rows_spec bytes a7 f.families hr.families _ h7) as a8 h8
  read_next (read_rows_spec bytes a8 f.pairs hr.pairs _ h8) as a9 h9
  read_next (read_rows_spec bytes a9 f.feature_counts hr.feature_counts _ h9) as a10 h10
  simp only [WP.spec_ok]
  exact ⟨a10, rfl, h10⟩

theorem read_optional_ensemble_spec (bytes : Slice Std.U8) (a : Std.Usize)
    (e : Option gbdt.GbdtEnsemble) (hr : ∀ x, e = some x → NumberEnsemble x) (rest : List ℕ)
    (h : Tail bytes a.val (optionalEnc e ++ rest)) :
    calibrator_bytes.read_optional_ensemble bytes a ⦃ o => ∃ a' : Std.Usize, o = some (e, a') ∧
      Tail bytes a'.val rest ⦄ := by
  unfold calibrator_bytes.read_optional_ensemble
  cases e with
  | none =>
    read_next (read_u64_spec bytes a 0#u64 _ h) as a1 h1
    simp only [↓reduceIte, WP.spec_ok]
    exact ⟨a1, rfl, h1⟩
  | some e =>
    rw [optionalEnc, List.append_assoc] at h
    read_next (read_u64_spec bytes a 1#u64 _ h) as a1 h1
    rw [if_neg' (by decide)]
    read_next (read_ensemble_spec bytes a1 e (hr e rfl) _ h1) as a2 h2
    simp only [WP.spec_ok]
    exact ⟨a2, rfl, h2⟩

/-- `decode` on a calibrator's bytes: that calibrator. -/
theorem decode_spec (bytes : Slice Std.U8) (f : calibrator_bytes.Fitted)
    (e : Option gbdt.GbdtEnsemble) (hf : NumberFitted f)
    (he : ∀ x, e = some x → NumberEnsemble x) (h : vals bytes.val = calibratorEnc f e) :
    calibrator_bytes.decode bytes ⦃ r => r = some (f, e) ⦄ := by
  have h0 : Tail bytes (0#usize).val
      (le 8 calibrator_bytes.FORMAT.val ++ (fittedEnc f ++ (optionalEnc e ++ []))) := by
    refine ⟨by simp, ?_⟩
    rw [List.append_nil]
    exact h
  unfold calibrator_bytes.decode
  read_next (read_u64_spec bytes 0#usize calibrator_bytes.FORMAT _ h0) as a1 h1
  rw [if_neg' (by simp)]
  read_next (read_fitted_spec bytes a1 f hf _ h1) as a2 h2
  read_next (read_optional_ensemble_spec bytes a2 e he _ h2) as a3 h3
  have hend : a3 = Slice.len bytes := by
    apply scalar_eq_of_val
    have h4 := congrArg List.length h3.2
    rw [List.length_drop, vals_length, List.length_nil] at h4
    have h5 := h3.1
    have h6 : (Slice.len bytes).val = bytes.val.length := by simp [Slice.len]
    omega
  rw [if_pos' hend, WP.spec_ok]

/-- **A fitted state and ensemble read back from their bytes**: `encode` returns, never panicking, bytes
`decode` returns the same two from. -/
theorem calibrator_bytes_round_trip (f : calibrator_bytes.Fitted) (e : Option gbdt.GbdtEnsemble)
    (hf : NumberFitted f) (he : ∀ x, e = some x → NumberEnsemble x)
    (h : (calibratorEnc f e).length ≤ Usize.max) :
    calibrator_bytes.encode f e ⦃ out =>
      calibrator_bytes.decode (alloc.vec.Vec.deref out) ⦃ r => r = some (f, e) ⦄ ⦄ := by
  apply WP.spec_mono (encode_spec f e h)
  intro out ho
  exact decode_spec _ f e hf he (by rw [deref_val]; exact ho)

/-- Two fitted states and ensembles with one encoding are one, so the bytes are an identity. -/
theorem calibratorEnc_injective {f f' : calibrator_bytes.Fitted} {e e' : Option gbdt.GbdtEnsemble}
    (hf : NumberFitted f) (he : ∀ x, e = some x → NumberEnsemble x)
    (hf' : NumberFitted f') (he' : ∀ x, e' = some x → NumberEnsemble x)
    (h : (calibratorEnc f e).length ≤ Usize.max) (heq : calibratorEnc f e = calibratorEnc f' e') :
    f = f' ∧ e = e' := by
  obtain ⟨out, ho⟩ := WP.spec_exists (encode_spec f e h)
  have hv : vals (alloc.vec.Vec.deref out).val = calibratorEnc f e := by rw [deref_val]; exact ho
  obtain ⟨r, h1, h2⟩ := WP.spec_exists (WP.spec_and (decode_spec _ f e hf he hv)
    (decode_spec _ f' e' hf' he' (by rw [hv]; exact heq)))
  simpa using h1.symm.trans h2

/-! ## The graph residual

The header gives the dimensions of the matrices. Each matrix, vector or
bias is a consecutive stream of IEEE values. The stream lemma keeps an
arbitrary suffix, so a block reads back without consuming the next one.
-/

def rankerHeader (r : calibrator_bytes.RankerHeader) : List ℕ :=
  le 8 calibrator_bytes.RANKER_FORMAT.val ++ (le 8 r.nodes.val ++ (le 8 r.globals.val ++
    (le 8 r.hidden.val ++ (le 8 r.layers.val ++ f64Enc r.bound))))

theorem put_header_spec (out : alloc.vec.Vec Std.U8) (r : calibrator_bytes.RankerHeader)
    (h : out.val.length + (rankerHeader r).length ≤ Usize.max) :
    calibrator_bytes.put_header out r ⦃ o => Put out (rankerHeader r) o ⦄ := by
  simp only [rankerHeader, List.length_append, le_length] at h
  unfold calibrator_bytes.put_header
  put_next (put_u64_spec out calibrator_bytes.RANKER_FORMAT (by omega)) as o0 p0 lo0
  rw [le_length] at lo0
  put_next (put_u64_spec o0 r.nodes (by omega)) as o1 p1 lo1
  rw [le_length] at lo1
  put_next (put_u64_spec o1 r.globals (by omega)) as o2 p2 lo2
  rw [le_length] at lo2
  put_next (put_u64_spec o2 r.hidden (by omega)) as o3 p3 lo3
  rw [le_length] at lo3
  put_next (put_u64_spec o3 r.layers (by omega)) as o4 p4 lo4
  rw [le_length] at lo4
  apply WP.spec_mono (put_f64_spec o4 r.bound (by omega))
  intro o p
  exact p0.trans (p1.trans (p2.trans (p3.trans (p4.trans p))))

theorem read_header_spec (bytes : Slice Std.U8) (r : calibrator_bytes.RankerHeader)
    (hr : r.bound.isNaN = false) (rest : List ℕ) (h : Tail bytes (0#usize).val (rankerHeader r ++ rest)) :
    calibrator_bytes.read_header bytes ⦃ o => ∃ a : Std.Usize, o = some (r, a) ∧
      Tail bytes a.val rest ⦄ := by
  simp only [rankerHeader, List.append_assoc] at h
  unfold calibrator_bytes.read_header
  read_next (read_u64_spec bytes 0#usize calibrator_bytes.RANKER_FORMAT _ h) as a0 h0
  rw [if_neg' (by simp)]
  read_next (read_u64_spec bytes a0 r.nodes _ h0) as a1 h1
  read_next (read_u64_spec bytes a1 r.globals _ h1) as a2 h2
  read_next (read_u64_spec bytes a2 r.hidden _ h2) as a3 h3
  read_next (read_u64_spec bytes a3 r.layers _ h3) as a4 h4
  read_next (read_f64_spec bytes a4 r.bound hr _ h4) as a5 h5
  simp only [WP.spec_ok]
  exact ⟨a5, rfl, h5⟩

def parameters (ws : alloc.vec.Vec F64) := (ws.val.map f64Enc).flatten

theorem put_weights_spec (out : alloc.vec.Vec Std.U8) (ws : alloc.vec.Vec F64)
    (h : out.val.length + (parameters ws).length ≤ Usize.max) :
    calibrator_bytes.put_weights out (alloc.vec.Vec.deref ws) ⦃ o => Put out (parameters ws) o ⦄ := by
  unfold calibrator_bytes.put_weights calibrator_bytes.put_weights_loop
  apply put_loop f64Enc ws.val _ ?_ ?_ out h
  · intro o i hi hr
    dsimp only
    unfold calibrator_bytes.put_weights_loop.body
    dsimp only
    rw [if_pos' (len_lt.mpr (by rw [deref_val]; exact hi))]
    have hb : i.val < (alloc.vec.Vec.deref ws).length := by rw [deref_length]; exact hi
    step with Slice.index_usize_spec as ⟨r, hrr⟩
    have hr' : r = ws.val[i.val] := by rw [hrr]; simp only [deref_val]
    rw [← hr'] at hr ⊢
    put_next (put_f64_spec o r hr) as o2 p2 lo2
    step with Usize.add_spec as ⟨i2, hi2⟩
    exact ⟨o2, i2, rfl, hi2, p2⟩
  · intro o i hi
    dsimp only
    unfold calibrator_bytes.put_weights_loop.body
    dsimp only
    rw [if_neg' (fun hlt => by have := len_lt.mp hlt; rw [deref_val] at this; omega)]

theorem read_weights_spec (bytes : Slice Std.U8) (a : Std.Usize) (ws : alloc.vec.Vec F64)
    (count : Std.U64) (hlen : count.val = ws.val.length) (hw : ∀ x ∈ ws.val, x.isNaN = false)
    (rest : List ℕ) (h : Tail bytes a.val (parameters ws ++ rest)) :
    calibrator_bytes.read_weights bytes a count ⦃ o => ∃ a' : Std.Usize, o = some (ws, a') ∧
      Tail bytes a'.val rest ⦄ := by
  have hc := vec_fits ws
  have hcap := usize_max_lt
  unfold calibrator_bytes.read_weights calibrator_bytes.read_weights_loop
  apply WP.spec_mono (read_loop bytes f64Enc ws.val (fun v => v) rest _ ?_ ?_ a h)
  · rintro _ ⟨out, a2, rfl, ho, h2⟩
    exact ⟨a2, by rw [vec_ext ho], h2⟩
  · intro a2 out i x tl hx hi ho ht
    dsimp only
    unfold calibrator_bytes.read_weights_loop.body
    rw [if_pos' (by scalar_tac)]
    apply WP.spec_bind (read_f64_spec bytes a2 x (hw x hx) tl ht)
    rintro _ ⟨a3, rfl, h3⟩
    dsimp only
    step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
    step with U64.add_spec as ⟨i1, hi1⟩
    exact ⟨a3, o1, i1, rfl, hi1, ho1, h3⟩
  · intro a2 out i hi
    dsimp only
    unfold calibrator_bytes.read_weights_loop.body
    rw [if_neg' (by scalar_tac)]

/-- The header and all the parameters it describes read back exactly, including signed zeros. -/
theorem ranker_bytes_round_trip (r : calibrator_bytes.RankerHeader) (ws : alloc.vec.Vec F64)
    (count : Std.U64) (hlen : count.val = ws.val.length)
    (hr : r.bound.isNaN = false) (hw : ∀ x ∈ ws.val, x.isNaN = false)
    (h : (rankerHeader r).length + (parameters ws).length ≤ Usize.max) :
    calibrator_bytes.put_header (alloc.vec.Vec.new Std.U8) r ⦃ out =>
      calibrator_bytes.put_weights out (alloc.vec.Vec.deref ws) ⦃ data =>
        calibrator_bytes.read_header (alloc.vec.Vec.deref data) ⦃ first =>
          ∃ start : Std.Usize, first = some (r, start) ∧
          (calibrator_bytes.read_weights (alloc.vec.Vec.deref data) start count ⦃ last =>
            ∃ stop : Std.Usize, last = some (ws, stop) ∧ Tail (alloc.vec.Vec.deref data) stop.val [] ⦄) ⦄ ⦄ ⦄ := by
  have h0 : (alloc.vec.Vec.new Std.U8).val.length = 0 := by simp
  apply WP.spec_mono (put_header_spec _ r (by omega))
  intro out p
  have hl := p.len
  apply WP.spec_mono (put_weights_spec out ws (by omega))
  intro data q
  have both := p.trans q
  unfold Put at both
  have init : vals (alloc.vec.Vec.new Std.U8).val = [] := by simp [vals]
  rw [init, List.nil_append] at both
  have tail : Tail (alloc.vec.Vec.deref data) (0#usize).val (rankerHeader r ++ parameters ws) := by
    exact ⟨by simp, by simpa [deref_val] using both⟩
  apply WP.spec_mono (read_header_spec _ r hr _ tail)
  rintro _ ⟨at', rfl, rest⟩
  refine ⟨at', rfl, read_weights_spec _ _ ws count hlen hw [] ?_⟩
  simpa using rest

end Rime.Facts.Bytes
