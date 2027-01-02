import RimeSchedule.Funs
import Rime.Canon.Slices

/-!
# Static schedule verifier soundness (`rime_schedule::verify`)

Unbounded Lean 4 proofs over the Aeneas-extracted certifying static schedule verifier
`rime_schedule::verify::verify_schedule`:
- Total panic-freedom on every schedule whose nested loop ring snapshots fit in `Usize.max`.
- `verify_geometry_spec`: every accepted `(threads, cluster_ctas, smem_bytes)` certifies non-zero
  grid/block/cluster geometry, `threads ≤ caps.max_threads_per_block`, `cluster_ctas ≤ caps.max_cluster_ctas`,
  exact grid-divisible-by-cluster alignment, `cta_group ∈ {1, 2}`, 2-CTA hardware support & even
  cluster count, and `smem_bytes ≤ caps.max_smem_bytes`.
- `verify_schedule_sound`: every schedule accepted by `verify_schedule schedule caps` (`Ok rep`)
  satisfies all geometry & SMEM invariants, `rep.peak_tmem_columns ≤ caps.max_tmem_columns`,
  `rep.num_outputs > 0`, and gradient-remat-barrier soundness (`requires_gradient_barrier → remat_barriers_seen > 0`).
-/

open Aeneas Aeneas.Std Result rime_schedule Rime.Canon

namespace Rime.Schedule

instance : Inhabited verify.ActiveTmem :=
  ⟨{ alloc_id := 0#u32, columns := 0#u32, cta_group := 1#u8, loop_depth := 0#u32,
     peer_released := false, active := false }⟩

instance : Inhabited verify.RingState :=
  ⟨{ stages := 0#u32,
     slot_owner := alloc.vec.Vec.new Std.U8,
     slot_acquire_depth := alloc.vec.Vec.new Std.U32,
     slot_filled := alloc.vec.Vec.new Bool,
     slot_full_waited := alloc.vec.Vec.new Bool,
     slot_full_arrivals := alloc.vec.Vec.new Std.U32,
     slot_full_expected_tx := alloc.vec.Vec.new Std.U64,
     slot_tx_bytes := alloc.vec.Vec.new Std.U64,
     slot_full_phase := alloc.vec.Vec.new Std.U8,
     slot_empty_arrivals := alloc.vec.Vec.new Std.U32,
     slot_empty_phase := alloc.vec.Vec.new Std.U8,
     slot_empty_waited := alloc.vec.Vec.new Bool,
     prod_phase := alloc.vec.Vec.new Std.U8,
     cons_phase := alloc.vec.Vec.new Std.U8 }⟩

instance : Inhabited ir.RingSpec :=
  ⟨{ id := 0#u32, space := .Smem, stages := 0#u32, bytes_per_stage := 0#u64,
     full_barrier := 0#u32, empty_barrier := 0#u32, producer_role := 0#u32, consumer_role := 0#u32 }⟩

instance : Inhabited ir.BarrierSpec :=
  ⟨{ id := 0#u32, scope := .Cta, expected_arrivals := 0#u32, track_tx_bytes := false }⟩

instance : Inhabited ir.ScheduleOp :=
  ⟨ir.ScheduleOp.LoopEnd 0#u32⟩

private theorem ite_pos_v {P : Prop} [inst : Decidable P] {α : Sort _} {a b : α} (h : P) :
    (if P then a else b) = a := by
  cases inst with
  | isTrue _ => rfl
  | isFalse hn => exact absurd h hn

private theorem ite_neg_v {P : Prop} [inst : Decidable P] {α : Sort _} {a b : α} (h : ¬ P) :
    (if P then a else b) = b := by
  cases inst with
  | isTrue hp => exact absurd hp h
  | isFalse _ => rfl

private theorem vec_index_v {α : Type} (v : alloc.vec.Vec α) (i : Std.Usize) (h : i.val < v.length) :
    alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice α) v i ⦃ x => x = v.val[i.val]'h ⦄ := by
  step as ⟨x, hx⟩; exact hx

private theorem usize_lt_val {a b : Std.Usize} (h : a < b) : a.val < b.val := by scalar_tac
private theorem usize_le_of_not_lt {a b : Std.Usize} (h : ¬ a < b) : b.val ≤ a.val := by scalar_tac
private theorem u32_lt_of_not_ge {a b : Std.U32} (h : ¬ a ≥ b) : a.val < b.val := by scalar_tac
private theorem u32_le_of_not_gt {a b : Std.U32} (h : ¬ a > b) : a.val ≤ b.val := by scalar_tac

@[step]
private theorem vec_index_mut_v_spec {α : Type} (v : alloc.vec.Vec α) (i : Std.Usize) (h : i.val < v.length) :
    alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice α) v i ⦃ x back =>
      x = v.val[i.val]'h ∧ ∀ y, (back y).val = v.val.set i.val y ⦄ := by
  step with alloc.vec.Vec.index_mut_usize_spec as ⟨x, back, hx, hback⟩
  exact ⟨hx, fun y => by rw [hback, alloc.vec.Vec.set_val_eq]⟩

private theorem list_get!_set_v {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (x : α) :
    (l.set i x)[j]! = if j < l.length then if j = i then x else l[j]! else default := by
  by_cases hj : j < l.length
  · simp only [hj, ↓reduceIte]
    by_cases hji : j = i
    · subst hji; rw [if_pos' rfl, getElem!_pos (l.set j x) j (by simpa using hj), List.getElem_set_self (by simpa using hj)]
    · rw [if_neg' hji, getElem!_pos (l.set i x) j (by simpa using hj),
          List.getElem_set_ne (Ne.symm hji) (by simpa using hj), getElem!_pos l j hj]
  · simp only [hj, ↓reduceIte]
    rw [getElem!_neg (l.set i x) j (by simpa using hj)]

private theorem vec_back_getElem_self_v {α : Type} [Inhabited α] (v : alloc.vec.Vec α)
    (back : α → alloc.vec.Vec α) (i : Std.Usize) (x : α)
    (hback : back = v.set i) (h : i.val < v.length) (h' : i.val < (back x).val.length) :
    (back x).val[i.val]'h' = x := by
  subst hback
  have hv : i.val < v.val.length := h
  rw [← getElem!_pos (v.set i x).val i.val h', alloc.vec.Vec.set_val_eq, list_get!_set_v,
    ite_pos_v hv, ite_pos_v rfl]

private theorem list_get!_append_left_v {α : Type} [Inhabited α] (l1 l2 : List α) {i : ℕ} (h : i < l1.length) :
    (l1 ++ l2)[i]! = l1[i]! := by
  rw [getElem!_pos (l1 ++ l2) i (by simp; omega), List.getElem_append_left h, getElem!_pos l1 i h]

private theorem list_get!_append_singleton_last_v {α : Type} [Inhabited α] (l : List α) (x : α) :
    (l ++ [x])[l.length]! = x := by
  rw [getElem!_pos (l ++ [x]) l.length (by simp), List.getElem_append_right (le_refl _)]
  simp

private theorem usize_saturating_add_val_v (x y : Usize) :
    (core.num.Usize.saturating_add x y).val = min Usize.max (x.val + y.val) := by
  simp only [core.num.Usize.saturating_add, UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat]
  have hlt : min (UScalar.max .Usize) (x.bv.toNat + y.bv.toNat) < 2 ^ UScalarTy.Usize.numBits := by
    have : UScalar.max .Usize < 2 ^ UScalarTy.Usize.numBits := by
      simp only [UScalar.max]
      exact Nat.sub_lt (Nat.two_pow_pos _) (by decide)
    exact lt_of_le_of_lt (Nat.min_le_left _ _) this
  rw [Nat.mod_eq_of_lt hlt, UScalar.max_USize_eq]

private theorem usize_saturating_sub_val_v (x y : Usize) :
    (core.num.Usize.saturating_sub x y).val = x.val - y.val := by
  simp only [core.num.Usize.saturating_sub, UScalar.saturating_sub, UScalar.val, BitVec.toNat_ofNat]
  have hx : x.bv.toNat < 2 ^ UScalarTy.Usize.numBits := x.bv.isLt
  exact Nat.mod_eq_of_lt (by omega)

@[step]
private theorem u64_saturating_mul_v_spec (x y : Std.U64) :
    core.num.U64.saturating_mul x y ⦃ _ => True ⦄ := by
  simp only [core.num.U64.saturating_mul, WP.spec_ok]

/-- Total ring slots declared by `schedule.rings`. -/
def totalRingSlots (schedule : ir.KernelSchedule) : ℕ :=
  (schedule.rings.val.map (fun r => r.stages.val)).sum

/-- Structural hardware-geometry and SMEM soundness predicate certified by `verify_geometry`. -/
def ValidGeometry (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (threads cluster_ctas : Std.U32) (smem_bytes : Std.U64) : Prop :=
  (schedule.grid.val[0]!).val > 0 ∧ (schedule.grid.val[1]!).val > 0 ∧ (schedule.grid.val[2]!).val > 0 ∧
  (schedule.block.val[0]!).val > 0 ∧ (schedule.block.val[1]!).val > 0 ∧ (schedule.block.val[2]!).val > 0 ∧
  (schedule.cluster.val[0]!).val > 0 ∧ (schedule.cluster.val[1]!).val > 0 ∧ (schedule.cluster.val[2]!).val > 0 ∧
  threads.val = (schedule.block.val[0]!).val * (schedule.block.val[1]!).val * (schedule.block.val[2]!).val ∧
  threads.val ≤ caps.max_threads_per_block.val ∧
  cluster_ctas.val = (schedule.cluster.val[0]!).val * (schedule.cluster.val[1]!).val * (schedule.cluster.val[2]!).val ∧
  cluster_ctas.val ≤ caps.max_cluster_ctas.val ∧
  (schedule.grid.val[0]!).val % (schedule.cluster.val[0]!).val = 0 ∧
  (schedule.grid.val[1]!).val % (schedule.cluster.val[1]!).val = 0 ∧
  (schedule.grid.val[2]!).val % (schedule.cluster.val[2]!).val = 0 ∧
  (schedule.cta_group.val = 1 ∨ schedule.cta_group.val = 2) ∧
  (schedule.cta_group.val = 2 →
    caps.supports_cta_group_2 = true ∧ cluster_ctas.val ≥ 2 ∧ cluster_ctas.val % 2 = 0) ∧
  smem_bytes.val ≤ caps.max_smem_bytes.val

/-- Per-ring-state vector length invariant maintained throughout `verify_schedule`. -/
structure RingStateOk (rs : verify.RingState) : Prop where
  owner_len : rs.slot_owner.length = rs.stages.val
  depth_len : rs.slot_acquire_depth.length = rs.stages.val
  filled_len : rs.slot_filled.length = rs.stages.val
  full_waited_len : rs.slot_full_waited.length = rs.stages.val
  full_arrivals_len : rs.slot_full_arrivals.length = rs.stages.val
  full_expected_tx_len : rs.slot_full_expected_tx.length = rs.stages.val
  tx_bytes_len : rs.slot_tx_bytes.length = rs.stages.val
  full_phase_len : rs.slot_full_phase.length = rs.stages.val
  empty_arrivals_len : rs.slot_empty_arrivals.length = rs.stages.val
  empty_phase_len : rs.slot_empty_phase.length = rs.stages.val
  empty_waited_len : rs.slot_empty_waited.length = rs.stages.val
  prod_phase_len : rs.prod_phase.length = rs.stages.val
  cons_phase_len : rs.cons_phase.length = rs.stages.val

/-- Structural barrier-table legality certified by `verify_barriers`. -/
def ValidBarriers (schedule : ir.KernelSchedule) : Prop :=
  ∀ bi < schedule.barriers.length,
    (schedule.barriers.val[bi]!).expected_arrivals.val > 0 ∧
    ∀ j < bi, (schedule.barriers.val[j]!).id ≠ (schedule.barriers.val[bi]!).id

/-- Structural ring-table legality certified by `init_rings`: positive stages/bytes, distinct
    full/empty barriers both declared in `schedule.barriers`, distinct ring IDs, and no barrier
    shared across distinct rings. -/
def ValidRings (schedule : ir.KernelSchedule) : Prop :=
  ∀ ri < schedule.rings.length,
    let r := schedule.rings.val[ri]!
    r.stages.val > 0 ∧
    r.bytes_per_stage.val > 0 ∧
    r.full_barrier ≠ r.empty_barrier ∧
    (∃ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = r.full_barrier) ∧
    (∃ ebi < schedule.barriers.length, (schedule.barriers.val[ebi]!).id = r.empty_barrier) ∧
    ∀ j < ri,
      let rj := schedule.rings.val[j]!
      rj.id ≠ r.id ∧
      rj.full_barrier ≠ r.full_barrier ∧
      rj.empty_barrier ≠ r.full_barrier ∧
      rj.full_barrier ≠ r.empty_barrier ∧
      rj.empty_barrier ≠ r.empty_barrier

/-- Per-ring-slot zero initialization predicate right after `init_rings`. -/
def InitRingStateZero (rs : verify.RingState) : Prop :=
  ∀ si < rs.stages.val,
    (rs.slot_owner.val[si]!).val = 0 ∧
    rs.slot_filled.val[si]! = false ∧
    rs.slot_full_waited.val[si]! = false ∧
    (rs.slot_full_arrivals.val[si]!).val = 0 ∧
    (rs.slot_full_expected_tx.val[si]!).val = 0 ∧
    (rs.slot_tx_bytes.val[si]!).val = 0 ∧
    (rs.slot_full_phase.val[si]!).val = 0 ∧
    (rs.slot_empty_arrivals.val[si]!).val = 0 ∧
    (rs.slot_empty_phase.val[si]!).val = 0 ∧
    rs.slot_empty_waited.val[si]! = true ∧
    (rs.prod_phase.val[si]!).val = 0 ∧
    (rs.cons_phase.val[si]!).val = 0

/-- Initial zero-counter state before `verify_schedule` walks `schedule.ops`. -/
def InitWalkBarriersZero (schedule : ir.KernelSchedule) (st : verify.VerifyWalkState) : Prop :=
  (∀ bi < schedule.barriers.length,
    st.barrier_inited.val[bi]! = false ∧
    (st.barrier_arrivals.val[bi]!).val = 0 ∧
    (st.barrier_expected_tx.val[bi]!).val = 0 ∧
    (st.barrier_credited_tx.val[bi]!).val = 0 ∧
    (st.barrier_phase.val[bi]!).val = 0) ∧
  (∀ ri < schedule.rings.length, InitRingStateZero (st.ring_states.val[ri]!))

/-- Per-barrier and per-ring-slot phase, arrival, and tx-byte accounting invariant maintained
    across every step of `verify_schedule` (no over-arrivals, exact 1-bit parity, no copy
    overflow over stage capacity or arrived `tx_bytes`). -/
def BarrierSlotBounds (schedule : ir.KernelSchedule) (st : verify.VerifyWalkState) : Prop :=
  (∀ bi < schedule.barriers.length,
    (st.barrier_arrivals.val[bi]!).val ≤ (schedule.barriers.val[bi]!).expected_arrivals.val ∧
    (st.barrier_phase.val[bi]!).val ≤ 1) ∧
  (∀ ri < schedule.rings.length, ∀ si < (schedule.rings.val[ri]!).stages.val,
    let rs := st.ring_states.val[ri]!
    let r := schedule.rings.val[ri]!
    (rs.slot_full_phase.val[si]!).val ≤ 1 ∧
    (rs.slot_empty_phase.val[si]!).val ≤ 1 ∧
    (rs.prod_phase.val[si]!).val ≤ 1 ∧
    (rs.cons_phase.val[si]!).val ≤ 1 ∧
    (rs.slot_full_expected_tx.val[si]!).val ≤ r.bytes_per_stage.val ∧
    (rs.slot_tx_bytes.val[si]!).val ≤ r.bytes_per_stage.val ∧
    (∀ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = r.full_barrier →
      (rs.slot_full_arrivals.val[si]!).val ≤ (schedule.barriers.val[fbi]!).expected_arrivals.val ∧
      ((schedule.barriers.val[fbi]!).track_tx_bytes = true →
        (rs.slot_tx_bytes.val[si]!).val ≤ (rs.slot_full_expected_tx.val[si]!).val)) ∧
    (∀ ebi < schedule.barriers.length, (schedule.barriers.val[ebi]!).id = r.empty_barrier →
      (rs.slot_empty_arrivals.val[si]!).val ≤ (schedule.barriers.val[ebi]!).expected_arrivals.val))

/-- Exact per-op barrier and ring-slot transition judgment certified on every accepted operation:
    declared scope, exact arrival bounds, exact tx-byte credit equality on wait/release,
    mandatory full-barrier wait before consumer acquire, and mandatory empty-barrier wait before
    producer re-acquire. -/
def OpBarrierStep (schedule : ir.KernelSchedule)
    (st st' : verify.VerifyWalkState) : ir.ScheduleOp → Prop
  | .BarrierArrive barrier role scope slot tx_bytes _ =>
    ∃ bi < schedule.barriers.length,
      let bs := schedule.barriers.val[bi]!
      bs.id = barrier ∧
      st.barrier_inited.val[bi]! = true ∧
      scope = bs.scope ∧
      (tx_bytes.val > 0 → bs.track_tx_bytes = true) ∧
      (∀ ri < schedule.rings.length, (schedule.rings.val[ri]!).full_barrier = barrier →
        let r := schedule.rings.val[ri]!
        let rs := st.ring_states.val[ri]!
        let rs' := st'.ring_states.val[ri]!
        role = r.producer_role ∧
        slot.val < r.stages.val ∧
        (rs.slot_owner.val[slot.val]!).val = 1 ∧
        (rs.slot_full_arrivals.val[slot.val]!).val < bs.expected_arrivals.val ∧
        (rs'.slot_full_arrivals.val[slot.val]!).val = (rs.slot_full_arrivals.val[slot.val]!).val + 1 ∧
        (rs'.slot_full_expected_tx.val[slot.val]!).val = (rs.slot_full_expected_tx.val[slot.val]!).val + tx_bytes.val ∧
        (rs'.slot_full_expected_tx.val[slot.val]!).val ≤ r.bytes_per_stage.val) ∧
      (∀ ri < schedule.rings.length, (schedule.rings.val[ri]!).empty_barrier = barrier →
        let r := schedule.rings.val[ri]!
        let rs := st.ring_states.val[ri]!
        let rs' := st'.ring_states.val[ri]!
        role = r.consumer_role ∧
        tx_bytes.val = 0 ∧
        slot.val < r.stages.val ∧
        (rs.slot_owner.val[slot.val]!).val = 0 ∧
        rs.slot_filled.val[slot.val]! = false ∧
        rs.slot_empty_waited.val[slot.val]! = false ∧
        (rs.slot_empty_arrivals.val[slot.val]!).val < bs.expected_arrivals.val ∧
        (rs'.slot_empty_arrivals.val[slot.val]!).val = (rs.slot_empty_arrivals.val[slot.val]!).val + 1)
  | .BarrierWait barrier role scope slot phase =>
    ∃ bi < schedule.barriers.length,
      let bs := schedule.barriers.val[bi]!
      bs.id = barrier ∧
      st.barrier_inited.val[bi]! = true ∧
      scope = bs.scope ∧
      phase.val ≤ 1 ∧
      (∀ ri < schedule.rings.length, (schedule.rings.val[ri]!).full_barrier = barrier →
        let r := schedule.rings.val[ri]!
        let rs := st.ring_states.val[ri]!
        let rs' := st'.ring_states.val[ri]!
        role = r.consumer_role ∧
        slot.val < r.stages.val ∧
        phase = rs.slot_full_phase.val[slot.val]! ∧
        rs.slot_full_arrivals.val[slot.val]! = bs.expected_arrivals ∧
        (bs.track_tx_bytes = true → rs.slot_tx_bytes.val[slot.val]! = rs.slot_full_expected_tx.val[slot.val]!) ∧
        rs'.slot_full_waited.val[slot.val]! = true ∧
        (rs'.slot_full_arrivals.val[slot.val]!).val = 0 ∧
        (rs'.slot_full_expected_tx.val[slot.val]!).val = 0 ∧
        (rs'.slot_tx_bytes.val[slot.val]!).val = 0) ∧
      (∀ ri < schedule.rings.length, (schedule.rings.val[ri]!).empty_barrier = barrier →
        let r := schedule.rings.val[ri]!
        let rs := st.ring_states.val[ri]!
        let rs' := st'.ring_states.val[ri]!
        role = r.producer_role ∧
        slot.val < r.stages.val ∧
        (rs.slot_owner.val[slot.val]!).val = 0 ∧
        rs.slot_filled.val[slot.val]! = false ∧
        rs.slot_empty_waited.val[slot.val]! = false ∧
        phase = rs.slot_empty_phase.val[slot.val]! ∧
        rs.slot_empty_arrivals.val[slot.val]! = bs.expected_arrivals ∧
        (rs'.slot_empty_arrivals.val[slot.val]!).val = 0 ∧
        rs'.slot_empty_waited.val[slot.val]! = true)
  | .AsyncCopy _ _ ring slot bytes role _ =>
    bytes.val > 0 ∧
    match ring with
    | none => True
    | some rid =>
      ∃ ri < schedule.rings.length,
        let r := schedule.rings.val[ri]!
        let rs := st.ring_states.val[ri]!
        let rs' := st'.ring_states.val[ri]!
        r.id = rid ∧
        role = r.producer_role ∧
        slot.val < r.stages.val ∧
        (rs.slot_owner.val[slot.val]!).val = 1 ∧
        (rs'.slot_tx_bytes.val[slot.val]!).val = (rs.slot_tx_bytes.val[slot.val]!).val + bytes.val ∧
        (rs'.slot_tx_bytes.val[slot.val]!).val ≤ r.bytes_per_stage.val ∧
        ∀ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = r.full_barrier →
          (schedule.barriers.val[fbi]!).track_tx_bytes = true →
            (rs.slot_full_arrivals.val[slot.val]!).val > 0 ∧
            (rs'.slot_tx_bytes.val[slot.val]!).val ≤ (rs.slot_full_expected_tx.val[slot.val]!).val
  | .RingAcquire rid slot phase for_producer role =>
    ∃ ri < schedule.rings.length,
      let r := schedule.rings.val[ri]!
      let rs := st.ring_states.val[ri]!
      let rs' := st'.ring_states.val[ri]!
      r.id = rid ∧
      slot.val < r.stages.val ∧
      phase.val ≤ 1 ∧
      (rs.slot_owner.val[slot.val]!).val = 0 ∧
      (for_producer = true →
        role = r.producer_role ∧
        rs.slot_filled.val[slot.val]! = false ∧
        rs.slot_empty_waited.val[slot.val]! = true ∧
        (rs.slot_empty_arrivals.val[slot.val]!).val = 0 ∧
        rs.prod_phase.val[slot.val]! = phase ∧
        (rs'.slot_owner.val[slot.val]!).val = 1 ∧
        rs'.slot_empty_waited.val[slot.val]! = false) ∧
      (for_producer = false →
        role = r.consumer_role ∧
        rs.slot_filled.val[slot.val]! = true ∧
        rs.slot_full_waited.val[slot.val]! = true ∧
        rs.cons_phase.val[slot.val]! = phase ∧
        (rs'.slot_owner.val[slot.val]!).val = 2)
  | .RingRelease rid slot for_producer role =>
    ∃ ri < schedule.rings.length,
      let r := schedule.rings.val[ri]!
      let rs := st.ring_states.val[ri]!
      let rs' := st'.ring_states.val[ri]!
      r.id = rid ∧
      slot.val < r.stages.val ∧
      (for_producer = true →
        role = r.producer_role ∧
        (rs.slot_owner.val[slot.val]!).val = 1 ∧
        (rs.slot_full_waited.val[slot.val]! = true ∨
          ∀ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = r.full_barrier →
            rs.slot_full_arrivals.val[slot.val]! = (schedule.barriers.val[fbi]!).expected_arrivals ∧
            ((schedule.barriers.val[fbi]!).track_tx_bytes = true →
              rs.slot_tx_bytes.val[slot.val]! = rs.slot_full_expected_tx.val[slot.val]!))) ∧
      (for_producer = false →
        role = r.consumer_role ∧
        (rs.slot_owner.val[slot.val]!).val = 2 ∧
        (r.producer_role = r.consumer_role → rs'.slot_empty_waited.val[slot.val]! = true) ∧
        (r.producer_role ≠ r.consumer_role →
          rs'.slot_empty_waited.val[slot.val]! = rs.slot_empty_waited.val[slot.val]!)) ∧
      (rs'.slot_owner.val[slot.val]!).val = 0 ∧
      rs'.slot_filled.val[slot.val]! = for_producer
  | _ => True

/-- Multi-step certified barrier/ring trace from `st0` across `ops` to `st_end`. -/
inductive BarrierTraceOk (schedule : ir.KernelSchedule) :
    verify.VerifyWalkState → List ir.ScheduleOp → verify.VerifyWalkState → Prop where
  | nil (st : verify.VerifyWalkState) : BarrierTraceOk schedule st [] st
  | snoc {st0 st1 st2 : verify.VerifyWalkState} {ops : List ir.ScheduleOp} {op : ir.ScheduleOp} :
      BarrierTraceOk schedule st0 ops st1 →
      OpBarrierStep schedule st1 st2 op →
      BarrierTraceOk schedule st0 (ops ++ [op]) st2

/-- Clean exit predicate certified by `verify_exit_state`: balanced scopes, zero pending
    standalone barrier arrivals/tx, zero unreleased ring slots, zero pending full arrivals/tx or
    unconsumed waits, no partial empty arrivals, and zero leaked TMEM allocations. -/
def ExitBarrierClean (schedule : ir.KernelSchedule) (st : verify.VerifyWalkState) : Prop :=
  st.masked_depth.val = 0 ∧
  st.loop_depth.val = 0 ∧
  (∀ bi < schedule.barriers.length,
    (st.barrier_arrivals.val[bi]!).val = 0 ∧
    (st.barrier_expected_tx.val[bi]!).val = 0 ∧
    (st.barrier_credited_tx.val[bi]!).val = 0) ∧
  (∀ ri < schedule.rings.length, ∀ si < (schedule.rings.val[ri]!).stages.val,
    let rs := st.ring_states.val[ri]!
    (rs.slot_owner.val[si]!).val = 0 ∧
    (rs.slot_full_arrivals.val[si]!).val = 0 ∧
    (rs.slot_full_expected_tx.val[si]!).val = 0 ∧
    (rs.slot_tx_bytes.val[si]!).val = 0 ∧
    rs.slot_full_waited.val[si]! = false ∧
    ((rs.slot_empty_arrivals.val[si]!).val = 0 ∨
      ∃ ebi < schedule.barriers.length,
        (schedule.barriers.val[ebi]!).id = (schedule.rings.val[ri]!).empty_barrier ∧
        rs.slot_empty_arrivals.val[si]! = (schedule.barriers.val[ebi]!).expected_arrivals)) ∧
  (∀ ti < st.tmem_allocs.length, (st.tmem_allocs.val[ti]!).active = false)

private theorem valid_barriers_unique {schedule : ir.KernelSchedule} (hvb : ValidBarriers schedule)
    {b1 b2 : ℕ} (h1 : b1 < schedule.barriers.length) (h2 : b2 < schedule.barriers.length)
    (heq : (schedule.barriers.val[b1]!).id = (schedule.barriers.val[b2]!).id) : b1 = b2 := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact (hvb b2 h2).2 b1 hlt heq
  · exact (hvb b1 h1).2 b2 hgt heq.symm

private theorem valid_rings_full_unique {schedule : ir.KernelSchedule} (hvr : ValidRings schedule)
    {r1 r2 : ℕ} (h1 : r1 < schedule.rings.length) (h2 : r2 < schedule.rings.length)
    (heq : (schedule.rings.val[r1]!).full_barrier = (schedule.rings.val[r2]!).full_barrier) : r1 = r2 := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact ((hvr r2 h2).2.2.2.2.2 r1 hlt).2.1 heq
  · exact ((hvr r1 h1).2.2.2.2.2 r2 hgt).2.1 heq.symm

private theorem valid_rings_empty_unique {schedule : ir.KernelSchedule} (hvr : ValidRings schedule)
    {r1 r2 : ℕ} (h1 : r1 < schedule.rings.length) (h2 : r2 < schedule.rings.length)
    (heq : (schedule.rings.val[r1]!).empty_barrier = (schedule.rings.val[r2]!).empty_barrier) : r1 = r2 := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact ((hvr r2 h2).2.2.2.2.2 r1 hlt).2.2.2.2 heq
  · exact ((hvr r1 h1).2.2.2.2.2 r2 hgt).2.2.2.2 heq.symm

private theorem valid_rings_full_ne_empty {schedule : ir.KernelSchedule} (hvr : ValidRings schedule)
    {r1 r2 : ℕ} (h1 : r1 < schedule.rings.length) (h2 : r2 < schedule.rings.length) :
    (schedule.rings.val[r1]!).full_barrier ≠ (schedule.rings.val[r2]!).empty_barrier := by
  by_cases heq : r1 = r2
  · subst heq; exact (hvr r1 h1).2.2.1
  · rcases Nat.lt_or_gt_of_ne heq with hlt | hgt
    · exact ((hvr r2 h2).2.2.2.2.2 r1 hlt).2.2.2.1
    · intro h; exact ((hvr r1 h1).2.2.2.2.2 r2 hgt).2.2.1 h.symm

private theorem u32_checked_add_some_v {a b r : U32} (h : U32.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U32.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u64_checked_add_some_v {a b r : U64} (h : U64.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u8_xor_one_le_one {x : U8} (hx : x.val ≤ 1) : (x ^^^ 1#u8).val ≤ 1 := by
  have hcases : x = 0#u8 ∨ x = 1#u8 := by
    by_cases h0 : x.val = 0
    · left; exact UScalar.eq_of_val_eq h0
    · right; exact UScalar.eq_of_val_eq (by scalar_tac)
  rcases hcases with rfl | rfl <;> decide

private theorem list_get!_replicate_v {α : Type} [Inhabited α] (n : ℕ) (a : α) {i : ℕ} (hi : i < n) :
    (List.replicate n a)[i]! = a := by
  rw [getElem!_pos (List.replicate n a) i (by simpa using hi), List.getElem_replicate]

/-- Per-barrier vector length invariant maintained throughout `verify_schedule`. -/
def BarrierVecsOk (schedule : ir.KernelSchedule) (st : verify.VerifyWalkState) : Prop :=
  st.barrier_inited.length = schedule.barriers.length ∧
  st.barrier_arrivals.length = schedule.barriers.length ∧
  st.barrier_expected_tx.length = schedule.barriers.length ∧
  st.barrier_credited_tx.length = schedule.barriers.length ∧
  st.barrier_phase.length = schedule.barriers.length

/-- Walk-state invariant maintained across every op in `verify_schedule_loop1`. -/
def WalkInv (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (oi : ℕ) (st : verify.VerifyWalkState) : Prop :=
  BarrierVecsOk schedule st ∧
  st.ring_states.length = schedule.rings.length ∧
  (∀ ri < st.ring_states.length,
    RingStateOk (st.ring_states.val[ri]!) ∧
    (st.ring_states.val[ri]!).stages = (schedule.rings.val[ri]!).stages) ∧
  st.peak_tmem_cols.val ≤ caps.max_tmem_columns.val ∧
  st.tmem_allocs.length ≤ oi ∧
  st.scope_stack.length ≤ oi ∧
  st.loop_trip_stack.length ≤ oi ∧
  st.remat_barriers_seen.val ≤ oi ∧
  st.loop_filled_stack.length ≤ oi * totalRingSlots schedule ∧
  st.total_ring_slots.val = min Usize.max (totalRingSlots schedule)

private theorem u32_checked_mul_some_v {a b r : U32} (h : U32.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U32.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step] private theorem mem_space_eq_spec (a b : ir.MemorySpace) :
    ir.MemorySpace.Insts.CoreCmpPartialEqMemorySpace.eq a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [ir.MemorySpace.Insts.CoreCmpPartialEqMemorySpace.eq, WP.spec_ok]

@[step] private theorem mem_space_ne_spec (a b : ir.MemorySpace) :
    core.cmp.PartialEq.ne.trait_default ir.MemorySpace.Insts.CoreCmpPartialEqMemorySpace a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    ir.MemorySpace.Insts.CoreCmpPartialEqMemorySpace.eq, WP.spec_ok]

@[step] private theorem scope_ne_spec (a b : ir.Scope) :
    core.cmp.PartialEq.ne.trait_default ir.Scope.Insts.CoreCmpPartialEqScope a b ⦃ res => res = false ↔ a = b ⦄ := by
  cases a <;> cases b <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    ir.Scope.Insts.CoreCmpPartialEqScope.eq, ir.Scope.read_discriminant, WP.spec_ok]

@[step] private theorem prec_eq_spec (a b : ir.PrecisionMode) :
    ir.PrecisionMode.Insts.CoreCmpPartialEqPrecisionMode.eq a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [ir.PrecisionMode.Insts.CoreCmpPartialEqPrecisionMode.eq, WP.spec_ok]

@[step] private theorem opt_u8_ne_spec (a b : Option U8) :
    core.cmp.PartialEq.ne.trait_default
      (core.option.Option.Insts.CoreCmpPartialEqOption core.cmp.PartialEqU8) a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    core.option.Option.Insts.CoreCmpPartialEqOption.eq, WP.spec_ok]

@[step] private theorem opt_u32_eq_spec (a b : Option U32) :
    core.option.Option.Insts.CoreCmpPartialEqOption.eq core.cmp.PartialEqU32 a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [core.option.Option.Insts.CoreCmpPartialEqOption.eq, WP.spec_ok]

@[step] private theorem opt_u64_ne_spec (a b : Option U64) :
    core.cmp.PartialEq.ne.trait_default
      (core.option.Option.Insts.CoreCmpPartialEqOption core.cmp.PartialEqU64) a b ⦃ _ => True ⦄ := by
  cases a <;> cases b <;> simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
    core.option.Option.Insts.CoreCmpPartialEqOption.eq, WP.spec_ok]

@[step] private theorem is_spec_role_spec (k : ir.RoleKind) :
    verify.is_specialized_role k ⦃ _ => True ⦄ := by
  cases k <;> simp [verify.is_specialized_role, WP.spec_ok]

@[step] private theorem is_coll_scope_spec (s : ir.Scope) :
    verify.is_collective_scope s ⦃ _ => True ⦄ := by
  cases s <;> simp [verify.is_collective_scope, WP.spec_ok]

@[step] private theorem op_role_spec (op : ir.ScheduleOp) :
    ir.ScheduleOp.role op ⦃ _ => True ⦄ := by
  cases op <;> simp [ir.ScheduleOp.role, WP.spec_ok]

@[step] private theorem tensor_view_rank_spec (tv : ir.TensorView) :
    ir.TensorView.rank tv ⦃ _ => True ⦄ := by
  simp [ir.TensorView.rank, WP.spec_ok]

@[step] private theorem str_is_empty_spec (s : String) :
    alloc.string.String.is_empty s ⦃ _ => True ⦄ := by
  simp [alloc.string.String.is_empty, WP.spec_ok]

@[step] private theorem is_invalid_mcast_v_spec (mask : U16) (ctas : U32) :
    protocol.is_invalid_multicast_mask mask ctas ⦃ _ => True ⦄ := by
  unfold protocol.is_invalid_multicast_mask
  split
  · split
    · simp only [WP.spec_ok]
    · split
      · simp only [lift, bind_ok]; step as ⟨_, _⟩
      · simp only [WP.spec_ok]
  · simp only [WP.spec_ok]

@[step] private theorem is_invalid_cta2_v_spec (ctas : U32) :
    protocol.is_invalid_cta_group_2_cluster ctas ⦃ b =>
      b = false → ctas.val ≥ 2 ∧ ctas.val % 2 = 0 ⦄ := by
  unfold protocol.is_invalid_cta_group_2_cluster
  split
  · simp [WP.spec_ok]
  · rename_i hlt
    step as ⟨bm, hbm⟩
    intro hbf
    have hbt : bm = true := by cases bm <;> simp_all
    exact ⟨by scalar_tac, hbm.mp hbt⟩

@[step] private theorem is_invalid_tmem_v_spec (cols : U32) :
    protocol.is_invalid_tmem_columns cols ⦃ _ => True ⦄ := by
  unfold protocol.is_invalid_tmem_columns
  split
  · simp [WP.spec_ok]
  · step as ⟨_, _⟩; step as ⟨_, _⟩

@[step] private theorem is_grid_misaligned_spec (grid cluster : Array U32 3#usize) :
    verify.is_grid_misaligned grid cluster ⦃ b =>
      b = false →
        (grid.val[0]!).val % (cluster.val[0]!).val = 0 ∧
        (grid.val[1]!).val % (cluster.val[1]!).val = 0 ∧
        (grid.val[2]!).val % (cluster.val[2]!).val = 0 ⦄ := by
  unfold verify.is_grid_misaligned
  step as ⟨g0, hg0⟩; step as ⟨c0, hc0⟩; step as ⟨b0, hb0⟩
  cases b0
  · simp [WP.spec_ok]
  · simp only [↓reduceIte]
    step as ⟨g1, hg1⟩; step as ⟨c1, hc1⟩; step as ⟨b1, hb1⟩
    cases b1
    · simp [WP.spec_ok]
    · simp only [↓reduceIte]
      step as ⟨g2, hg2⟩; step as ⟨c2, hc2⟩; step as ⟨b2, hb2⟩
      intro hbf
      have hb2t : b2 = true := by cases b2 <;> simp_all
      have eg0 : g0 = grid.val[0]! := by rw [hg0, getElem!_pos grid.val 0 (by rw [Std.Array.length_eq]; decide)]
      have ec0 : c0 = cluster.val[0]! := by rw [hc0, getElem!_pos cluster.val 0 (by rw [Std.Array.length_eq]; decide)]
      have eg1 : g1 = grid.val[1]! := by rw [hg1, getElem!_pos grid.val 1 (by rw [Std.Array.length_eq]; decide)]
      have ec1 : c1 = cluster.val[1]! := by rw [hc1, getElem!_pos cluster.val 1 (by rw [Std.Array.length_eq]; decide)]
      have eg2 : g2 = grid.val[2]! := by rw [hg2, getElem!_pos grid.val 2 (by rw [Std.Array.length_eq]; decide)]
      have ec2 : c2 = cluster.val[2]! := by rw [hc2, getElem!_pos cluster.val 2 (by rw [Std.Array.length_eq]; decide)]
      rw [← eg0, ← ec0, ← eg1, ← ec1, ← eg2, ← ec2]
      exact ⟨hb0.mp rfl, hb1.mp rfl, hb2.mp hb2t⟩

@[step] private theorem tensor_view_checked_bytes_spec (tv : ir.TensorView) :
    ir.TensorView.checked_bytes tv ⦃ _ => True ⦄ := by
  unfold ir.TensorView.checked_bytes ir.TensorView.checked_elements ir.TensorView.checked_elements_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Option Std.U64 × Std.Usize) => tv.shape.length - st.2.val)
      (fun st => st.2.val ≤ tv.shape.length) (fun _ => True) _ _
      (by
        rintro ⟨p, i⟩ hile
        dsimp only at hile ⊢
        unfold ir.TensorView.checked_elements_loop.body
        cases p with
        | none => simp [core.option.Option.is_some, Option.isSome_none, WP.spec_ok]
        | some pv =>
          simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte]
          split
          · rename_i hlt
            have hilt : i.val < tv.shape.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
            step as ⟨_, _⟩
            step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
          · simp [WP.spec_ok])
      (Nat.zero_le _))
  intro o _
  cases o with
  | none =>
    simp [core.option.Option.Insts.CoreOpsTry_traitTry.branch,
      core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual, WP.spec_ok]
  | some elems =>
    simp only [core.option.Option.Insts.CoreOpsTry_traitTry.branch, bind_ok]
    unfold ir.ScalarDType.checked_byte_size_of
    cases tv.dtype <;> simp only [ir.ScalarDType.bits, lift, bind_ok] <;>
      (cases U64.checked_mul elems _ <;> dsimp only <;> first | simp only [WP.spec_ok] | step as ⟨_, _⟩)

/-- `op` writes `view_id` via a ring-backed `AsyncCopy`. -/
def OpWritesViewViaRing (op : ir.ScheduleOp) (view_id : Std.U32) : Prop :=
  match op with
  | .AsyncCopy _ dst (some _) _ _ _ _ => dst = view_id
  | _ => False

/-- `op` writes `view_id` directly (not via a ring-backed `AsyncCopy`). -/
def OpWritesViewDirect (op : ir.ScheduleOp) (view_id : Std.U32) : Prop :=
  match op with
  | .AsyncCopy _ dst none _ _ _ _ => dst = view_id
  | .GenericStore dst _ _ => dst = view_id
  | .Product _ _ acc _ _ _ _ _ => acc = view_id
  | .Reduce _ dst _ _ => dst = view_id
  | .ScanStep state _ output _ => state = view_id ∨ output = view_id
  | .Elementwise _ output _ _ _ => output = view_id
  | _ => False

/-- Exact semantic characterization of a ring-only SMEM view: written by at least one
ring-backed `AsyncCopy`, and never written directly by any op in `schedule.ops`. -/
def IsRingOnlySmemView (schedule : ir.KernelSchedule) (view_id : Std.U32) : Prop :=
  (∃ i, i < schedule.ops.length ∧ OpWritesViewViaRing (schedule.ops.val[i]!) view_id) ∧
  (∀ i, i < schedule.ops.length → ¬ OpWritesViewDirect (schedule.ops.val[i]!) view_id)

private def RingOnlyInv (schedule : ir.KernelSchedule) (view_id : Std.U32)
    (st : Bool × Std.Usize) : Prop :=
  st.2.val ≤ schedule.ops.length ∧
  (st.1 = true ↔ ∃ j, j < st.2.val ∧ OpWritesViewViaRing (schedule.ops.val[j]!) view_id) ∧
  (∀ j, j < st.2.val → ¬ OpWritesViewDirect (schedule.ops.val[j]!) view_id)

private theorem ring_only_direct_false {schedule : ir.KernelSchedule} {view_id : Std.U32} {k : ℕ}
    (hk : k < schedule.ops.length) (hd : OpWritesViewDirect (schedule.ops.val[k]!) view_id) :
    (false = true) ↔ IsRingOnlySmemView schedule view_id :=
  ⟨fun h => Bool.noConfusion h, fun ⟨_, hno⟩ => absurd hd (hno k hk)⟩

private theorem ring_only_step_keep {schedule : ir.KernelSchedule} {view_id : Std.U32}
    {rw : Bool} {oi oi1 : Std.Usize} (holt : oi.val < schedule.ops.length)
    (hoi1 : oi1.val = oi.val + 1)
    (hrw : rw = true ↔ ∃ j, j < oi.val ∧ OpWritesViewViaRing (schedule.ops.val[j]!) view_id)
    (hnd : ∀ j, j < oi.val → ¬ OpWritesViewDirect (schedule.ops.val[j]!) view_id)
    (hnr : ¬ OpWritesViewViaRing (schedule.ops.val[oi.val]!) view_id)
    (hnd_cur : ¬ OpWritesViewDirect (schedule.ops.val[oi.val]!) view_id) :
    RingOnlyInv schedule view_id (rw, oi1) ∧
    schedule.ops.length - oi1.val < schedule.ops.length - oi.val := by
  unfold RingOnlyInv
  dsimp only
  refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
  · constructor
    · intro h
      obtain ⟨j, hj, hring⟩ := hrw.mp h
      exact ⟨j, by omega, hring⟩
    · rintro ⟨j, hj, hring⟩
      by_cases hjeq : j = oi.val
      · subst hjeq; exact absurd hring hnr
      · exact hrw.mpr ⟨j, by omega, hring⟩
  · intro j hj
    by_cases hjeq : j = oi.val
    · subst hjeq; exact hnd_cur
    · exact hnd j (by omega)

private theorem ring_only_step_set {schedule : ir.KernelSchedule} {view_id : Std.U32}
    {oi oi1 : Std.Usize} (holt : oi.val < schedule.ops.length)
    (hoi1 : oi1.val = oi.val + 1)
    (hnd : ∀ j, j < oi.val → ¬ OpWritesViewDirect (schedule.ops.val[j]!) view_id)
    (hr_cur : OpWritesViewViaRing (schedule.ops.val[oi.val]!) view_id)
    (hnd_cur : ¬ OpWritesViewDirect (schedule.ops.val[oi.val]!) view_id) :
    RingOnlyInv schedule view_id (true, oi1) ∧
    schedule.ops.length - oi1.val < schedule.ops.length - oi.val := by
  unfold RingOnlyInv
  dsimp only
  refine ⟨⟨by omega, ⟨fun _ => ⟨oi.val, by omega, hr_cur⟩, fun _ => rfl⟩, ?_⟩, by omega⟩
  intro j hj
  by_cases hjeq : j = oi.val
  · subst hjeq; exact hnd_cur
  · exact hnd j (by omega)

/-- Exact soundness and completeness of `KernelSchedule::is_ring_only_smem_view`:
panic-free, returning `true` iff `view_id` is written by at least one ring-backed `AsyncCopy`
and never written directly by any op in `schedule.ops`. -/
@[step] theorem is_ring_only_smem_view_spec (schedule : ir.KernelSchedule) (view_id : Std.U32) :
    ir.KernelSchedule.is_ring_only_smem_view schedule view_id ⦃ b =>
      b = true ↔ IsRingOnlySmemView schedule view_id ⦄ := by
  unfold ir.KernelSchedule.is_ring_only_smem_view ir.KernelSchedule.is_ring_only_smem_view_loop
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => schedule.ops.length - st.2.val)
    (RingOnlyInv schedule view_id)
  · rintro ⟨rw, oi⟩ ⟨hole, hrw, hnd⟩
    unfold ir.KernelSchedule.is_ring_only_smem_view_loop.body
    dsimp only at hole hrw hnd ⊢
    split
    · rename_i hlt
      have holt : oi.val < schedule.ops.length := by
        simp only [alloc.vec.Vec.len, alloc.vec.Vec.length] at hlt ⊢; scalar_tac
      apply WP.spec_bind (vec_index_v schedule.ops oi holt)
      intro so hso
      have hbang : schedule.ops.val[oi.val]! = so := by
        rw [getElem!_pos schedule.ops.val oi.val holt, ← hso]
      cases so with
      | AsyncCopy _ dst ring _ _ _ _ =>
        by_cases hd : dst = view_id
        · simp only [hd, ↓reduceIte]
          cases ring with
          | none =>
            simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨False.elim, fun h => Bool.noConfusion ((ring_only_direct_false holt (by rw [hbang]; exact hd)).mpr h)⟩
          | some _ =>
            simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte]
            step as ⟨oi1, hoi1⟩
            exact ring_only_step_set holt hoi1 hnd (by rw [hbang]; exact hd) (by rw [hbang]; exact id)
        · simp only [hd, ↓reduceIte]
          step as ⟨oi1, hoi1⟩
          have hnr : ¬ OpWritesViewViaRing (schedule.ops.val[oi.val]!) view_id := by
            rw [hbang]; cases ring <;> simp [OpWritesViewViaRing, hd]
          have hnd_cur : ¬ OpWritesViewDirect (schedule.ops.val[oi.val]!) view_id := by
            rw [hbang]; cases ring <;> simp [OpWritesViewDirect, hd]
          exact ring_only_step_keep holt hoi1 hrw hnd hnr hnd_cur
      | ScanStep state _ output _ =>
        by_cases h1 : state = view_id
        · simp only [h1, ↓reduceIte, WP.spec_ok]
          exact ring_only_direct_false holt (by rw [hbang]; exact Or.inl h1)
        · simp only [h1, ↓reduceIte]
          by_cases h2 : output = view_id
          · simp only [h2, ↓reduceIte, WP.spec_ok]
            exact ring_only_direct_false holt (by rw [hbang]; exact Or.inr h2)
          · simp only [h2, ↓reduceIte]
            step as ⟨oi1, hoi1⟩
            exact ring_only_step_keep holt hoi1 hrw hnd (by rw [hbang]; exact id) (by rw [hbang]; simp [OpWritesViewDirect, h1, h2])
      | GenericStore dst _ _ =>
        by_cases h : dst = view_id
        · simp only [h, ↓reduceIte, WP.spec_ok]
          exact ring_only_direct_false holt (by rw [hbang]; exact h)
        · simp only [h, ↓reduceIte]
          step as ⟨oi1, hoi1⟩
          exact ring_only_step_keep holt hoi1 hrw hnd (by rw [hbang]; exact id) (by rw [hbang]; exact h)
      | Product _ _ acc _ _ _ _ _ =>
        by_cases h : acc = view_id
        · simp only [h, ↓reduceIte, WP.spec_ok]
          exact ring_only_direct_false holt (by rw [hbang]; exact h)
        · simp only [h, ↓reduceIte]
          step as ⟨oi1, hoi1⟩
          exact ring_only_step_keep holt hoi1 hrw hnd (by rw [hbang]; exact id) (by rw [hbang]; exact h)
      | Reduce _ dst _ _ =>
        by_cases h : dst = view_id
        · simp only [h, ↓reduceIte, WP.spec_ok]
          exact ring_only_direct_false holt (by rw [hbang]; exact h)
        · simp only [h, ↓reduceIte]
          step as ⟨oi1, hoi1⟩
          exact ring_only_step_keep holt hoi1 hrw hnd (by rw [hbang]; exact id) (by rw [hbang]; exact h)
      | Elementwise _ output _ _ _ =>
        by_cases h : output = view_id
        · simp only [h, ↓reduceIte, WP.spec_ok]
          exact ring_only_direct_false holt (by rw [hbang]; exact h)
        · simp only [h, ↓reduceIte]
          step as ⟨oi1, hoi1⟩
          exact ring_only_step_keep holt hoi1 hrw hnd (by rw [hbang]; exact id) (by rw [hbang]; exact h)
      | _ =>
        step as ⟨oi1, hoi1⟩
        exact ring_only_step_keep holt hoi1 hrw hnd (by rw [hbang]; exact id) (by rw [hbang]; exact id)
    · rename_i hge
      have hlen : oi.val = schedule.ops.length := by
        have h1 : schedule.ops.length ≤ oi.val := by
          simp only [alloc.vec.Vec.len, alloc.vec.Vec.length] at hge ⊢; scalar_tac
        omega
      simp only [WP.spec_ok]
      rw [hlen] at hrw hnd
      exact ⟨fun h => ⟨hrw.mp h, hnd⟩, fun ⟨hr, _⟩ => hrw.mpr hr⟩
  · unfold RingOnlyInv
    dsimp only
    have h0 : (0#usize : Std.Usize).val = 0 := rfl
    rw [h0]
    exact ⟨Nat.zero_le _, ⟨fun h => Bool.noConfusion h, fun ⟨_, hj, _⟩ => by omega⟩, fun _ hj => by omega⟩

@[step] private theorem checked_total_smem_bytes_spec (schedule : ir.KernelSchedule) :
    ir.KernelSchedule.checked_total_smem_bytes schedule ⦃ _ => True ⦄ := by
  unfold ir.KernelSchedule.checked_total_smem_bytes ir.KernelSchedule.checked_total_smem_bytes_loop0
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (st : Option Std.U64 × Std.Usize) => schedule.rings.length - st.2.val)
      (fun st => st.2.val ≤ schedule.rings.length) (fun _ => True) _ _
      (by
        rintro ⟨tot, ri⟩ hrle
        dsimp only at hrle ⊢
        unfold ir.KernelSchedule.checked_total_smem_bytes_loop0.body
        cases tot with
        | none => simp [core.option.Option.is_some, Option.isSome_none, WP.spec_ok]
        | some t =>
          simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte]
          split
          · rename_i hlt
            have hrlt : ri.val < schedule.rings.length := by simp only [alloc.vec.Vec.len, alloc.vec.Vec.length] at hlt ⊢; scalar_tac
            step as ⟨ring, _⟩
            step as ⟨is_smem⟩
            cases is_smem with
            | false => simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]; step as ⟨ri1, hri1⟩; exact ⟨by omega, by omega⟩
            | true =>
              simp only [↓reduceIte, lift, bind_ok]
              cases U64.checked_mul ring.bytes_per_stage (UScalar.cast .U64 ring.stages) <;>
                (dsimp only; simp only [bind_ok]; step as ⟨ri1, hri1⟩; exact ⟨by omega, by omega⟩)
          · simp [WP.spec_ok])
      (Nat.zero_le _))
  rintro ⟨sched1, tot⟩ _
  unfold ir.KernelSchedule.checked_total_smem_bytes_loop1
  apply loop.spec_decr_nat
    (fun (st : Option Std.U64 × Std.Usize) => sched1.views.length - st.2.val)
    (fun st => st.2.val ≤ sched1.views.length)
  · rintro ⟨t, vi⟩ hvle
    dsimp only at hvle ⊢
    unfold ir.KernelSchedule.checked_total_smem_bytes_loop1.body
    cases t with
    | none => simp [core.option.Option.is_some, Option.isSome_none, WP.spec_ok]
    | some tv =>
      simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte]
      split
      · rename_i hlt
        have hvlt : vi.val < sched1.views.length := by simp only [alloc.vec.Vec.len, alloc.vec.Vec.length] at hlt ⊢; scalar_tac
        step as ⟨view, _⟩
        step as ⟨is_smem⟩
        cases is_smem with
        | false => simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]; step as ⟨vi1, hvi1⟩; exact ⟨by omega, by omega⟩
        | true =>
          simp only [↓reduceIte]
          step as ⟨is_ring_only⟩
          cases is_ring_only with
          | true => simp only [↓reduceIte, bind_ok]; step as ⟨vi1, hvi1⟩; exact ⟨by omega, by omega⟩
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨ob⟩
            cases ob <;> (dsimp only; simp only [bind_ok]; step as ⟨vi1, hvi1⟩; exact ⟨by omega, by omega⟩)
      · simp [WP.spec_ok]
  · exact Nat.zero_le _

/-- Soundness & panic-freedom of `verify_geometry`. -/
@[step]
theorem verify_geometry_spec (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) :
    verify.verify_geometry schedule caps ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok (threads, cluster_ctas, smem_bytes) =>
        ValidGeometry schedule caps threads cluster_ctas smem_bytes ⦄ := by
  unfold verify.verify_geometry
  step as ⟨g0, hg0⟩
  by_cases h0 : g0 = 0#u32
  · simp only [h0, ↓reduceIte, WP.spec_ok]
  simp only [h0, ↓reduceIte]
  step as ⟨g1, hg1⟩
  by_cases h1 : g1 = 0#u32
  · simp only [h1, ↓reduceIte, WP.spec_ok]
  simp only [h1, ↓reduceIte]
  step as ⟨g2, hg2⟩
  by_cases h2 : g2 = 0#u32
  · simp only [h2, ↓reduceIte, WP.spec_ok]
  simp only [h2, ↓reduceIte]
  step as ⟨b0, hb0⟩
  by_cases h3 : b0 = 0#u32
  · simp only [h3, ↓reduceIte, WP.spec_ok]
  simp only [h3, ↓reduceIte]
  step as ⟨b1, hb1⟩
  by_cases h4 : b1 = 0#u32
  · simp only [h4, ↓reduceIte, WP.spec_ok]
  simp only [h4, ↓reduceIte]
  step as ⟨b2, hb2⟩
  by_cases h5 : b2 = 0#u32
  · simp only [h5, ↓reduceIte, WP.spec_ok]
  simp only [h5, ↓reduceIte, lift, bind_ok]
  cases hm0 : U32.checked_mul b0 b1 with
  | none => dsimp only; simp only [WP.spec_ok]
  | some txy =>
    dsimp only
    have htxy : txy.val = b0.val * b1.val := u32_checked_mul_some_v hm0
    cases hm1 : U32.checked_mul txy b2 with
    | none => dsimp only; simp only [WP.spec_ok]
    | some threads =>
      dsimp only
      have hth : threads.val = b0.val * b1.val * b2.val := by rw [u32_checked_mul_some_v hm1, htxy]
      by_cases hth_over : threads > caps.max_threads_per_block
      · simp only [hth_over, ↓reduceIte, WP.spec_ok]
      simp only [hth_over, ↓reduceIte]
      step as ⟨c0, hc0⟩
      by_cases h6 : c0 = 0#u32
      · simp only [h6, ↓reduceIte, WP.spec_ok]
      simp only [h6, ↓reduceIte]
      step as ⟨c1, hc1⟩
      by_cases h7 : c1 = 0#u32
      · simp only [h7, ↓reduceIte, WP.spec_ok]
      simp only [h7, ↓reduceIte]
      step as ⟨c2, hc2⟩
      by_cases h8 : c2 = 0#u32
      · simp only [h8, ↓reduceIte, WP.spec_ok]
      simp only [h8, ↓reduceIte]
      cases hm2 : U32.checked_mul c0 c1 with
      | none => dsimp only; simp only [WP.spec_ok]
      | some cxy =>
        dsimp only
        have hcxy : cxy.val = c0.val * c1.val := u32_checked_mul_some_v hm2
        cases hm3 : U32.checked_mul cxy c2 with
        | none => dsimp only; simp only [WP.spec_ok]
        | some cluster_ctas =>
          dsimp only
          have hcl : cluster_ctas.val = c0.val * c1.val * c2.val := by rw [u32_checked_mul_some_v hm3, hcxy]
          by_cases hcl_over : cluster_ctas > caps.max_cluster_ctas
          · simp only [hcl_over, ↓reduceIte, WP.spec_ok]
          simp only [hcl_over, ↓reduceIte]
          step as ⟨gmis, hgmis⟩
          cases gmis
          · simp only [Bool.false_eq_true, ↓reduceIte]
            obtain ⟨hgm0, hgm1, hgm2⟩ := hgmis rfl
            have htail_smem :
                (schedule.cta_group.val = 1 ∨ schedule.cta_group.val = 2) →
                (schedule.cta_group.val = 2 →
                  caps.supports_cta_group_2 = true ∧ cluster_ctas.val ≥ 2 ∧ cluster_ctas.val % 2 = 0) →
                (do
                  let o4 ← ir.KernelSchedule.checked_total_smem_bytes schedule
                  match o4 with
                  | none => ok (core.result.Result.Err verify.VerifyFailure.SmemExceedsTarget)
                  | some smem_bytes =>
                    if smem_bytes <= caps.max_smem_bytes then
                      ok (core.result.Result.Ok (threads, cluster_ctas, smem_bytes))
                    else ok (core.result.Result.Err verify.VerifyFailure.SmemExceedsTarget)) ⦃ r =>
                  match r with
                  | .Err _ => True
                  | .Ok (t, c, s) => ValidGeometry schedule caps t c s ⦄ := by
              intro hcg12 hcg2
              step as ⟨os⟩
              cases os with
              | none => simp only [WP.spec_ok]
              | some smem_bytes =>
                by_cases hsmem_le : smem_bytes ≤ caps.max_smem_bytes
                · simp only [hsmem_le, ↓reduceIte, WP.spec_ok, ValidGeometry]
                  have eg0 : g0 = schedule.grid.val[0]! := by rw [hg0, getElem!_pos schedule.grid.val 0 (by rw [Std.Array.length_eq]; decide)]
                  have eg1 : g1 = schedule.grid.val[1]! := by rw [hg1, getElem!_pos schedule.grid.val 1 (by rw [Std.Array.length_eq]; decide)]
                  have eg2 : g2 = schedule.grid.val[2]! := by rw [hg2, getElem!_pos schedule.grid.val 2 (by rw [Std.Array.length_eq]; decide)]
                  have eb0 : b0 = schedule.block.val[0]! := by rw [hb0, getElem!_pos schedule.block.val 0 (by rw [Std.Array.length_eq]; decide)]
                  have eb1 : b1 = schedule.block.val[1]! := by rw [hb1, getElem!_pos schedule.block.val 1 (by rw [Std.Array.length_eq]; decide)]
                  have eb2 : b2 = schedule.block.val[2]! := by rw [hb2, getElem!_pos schedule.block.val 2 (by rw [Std.Array.length_eq]; decide)]
                  have ec0 : c0 = schedule.cluster.val[0]! := by rw [hc0, getElem!_pos schedule.cluster.val 0 (by rw [Std.Array.length_eq]; decide)]
                  have ec1 : c1 = schedule.cluster.val[1]! := by rw [hc1, getElem!_pos schedule.cluster.val 1 (by rw [Std.Array.length_eq]; decide)]
                  have ec2 : c2 = schedule.cluster.val[2]! := by rw [hc2, getElem!_pos schedule.cluster.val 2 (by rw [Std.Array.length_eq]; decide)]
                  rw [← eg0, ← eg1, ← eg2, ← eb0, ← eb1, ← eb2, ← ec0, ← ec1, ← ec2]
                  exact ⟨by scalar_tac, by scalar_tac, by scalar_tac,
                    by scalar_tac, by scalar_tac, by scalar_tac,
                    by scalar_tac, by scalar_tac, by scalar_tac,
                    hth, by scalar_tac, hcl, by scalar_tac,
                    by simpa [eg0, ec0] using hgm0,
                    by simpa [eg1, ec1] using hgm1,
                    by simpa [eg2, ec2] using hgm2,
                    hcg12, hcg2, by scalar_tac⟩
                · simp only [hsmem_le, ↓reduceIte, WP.spec_ok]
            have hcg_check :
                (schedule.cta_group.val = 1 ∨ schedule.cta_group.val = 2) →
                (if schedule.cta_group = 2#u8 then
                  if caps.supports_cta_group_2 = true then do
                    let bad2 ← protocol.is_invalid_cta_group_2_cluster cluster_ctas
                    if bad2 = true then ok (core.result.Result.Err verify.VerifyFailure.CtaGroup2Unsupported)
                    else do
                      let o4 ← ir.KernelSchedule.checked_total_smem_bytes schedule
                      match o4 with
                      | none => ok (core.result.Result.Err verify.VerifyFailure.SmemExceedsTarget)
                      | some smem_bytes =>
                        if smem_bytes <= caps.max_smem_bytes then
                          ok (core.result.Result.Ok (threads, cluster_ctas, smem_bytes))
                        else ok (core.result.Result.Err verify.VerifyFailure.SmemExceedsTarget)
                  else ok (core.result.Result.Err verify.VerifyFailure.CtaGroup2Unsupported)
                else do
                  let o4 ← ir.KernelSchedule.checked_total_smem_bytes schedule
                  match o4 with
                  | none => ok (core.result.Result.Err verify.VerifyFailure.SmemExceedsTarget)
                  | some smem_bytes =>
                    if smem_bytes <= caps.max_smem_bytes then
                      ok (core.result.Result.Ok (threads, cluster_ctas, smem_bytes))
                    else ok (core.result.Result.Err verify.VerifyFailure.SmemExceedsTarget)) ⦃ r =>
                  match r with
                  | .Err _ => True
                  | .Ok (t, c, s) => ValidGeometry schedule caps t c s ⦄ := by
              intro hcg12
              by_cases hcg_eq2 : schedule.cta_group = 2#u8
              · simp only [hcg_eq2, ↓reduceIte]
                cases hsup2 : caps.supports_cta_group_2
                · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                · simp only [↓reduceIte]
                  step as ⟨bad2, hbad2⟩
                  cases bad2
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    exact htail_smem hcg12 (fun _ => ⟨hsup2, hbad2 rfl⟩)
                  · simp only [↓reduceIte, WP.spec_ok]
              · simp only [hcg_eq2, ↓reduceIte]
                exact htail_smem hcg12 (fun h => absurd (scalar_eq_of_val h) hcg_eq2)
            split
            · split
              · simp only [WP.spec_ok]
              · rename_i hne2
                exact hcg_check (by scalar_tac)
            · rename_i hne1
              exact hcg_check (by scalar_tac)
          · simp only [↓reduceIte, WP.spec_ok]

@[step] private theorem find_role_index_spec (schedule : ir.KernelSchedule) (rid : U32) :
    verify.find_role_index schedule rid ⦃ o =>
      match o with | none => True | some idx => idx.val < schedule.roles.length ⦄ := by
  unfold verify.find_role_index verify.find_role_index_loop
  apply loop.spec_decr_nat
    (fun (s : Option Std.Usize × Std.Usize) => schedule.roles.length - s.2.val)
    (fun s => s.2.val ≤ schedule.roles.length ∧
      match s.1 with | none => True | some idx => idx.val < schedule.roles.length)
  · rintro ⟨found, i⟩ ⟨hle, hfound⟩
    dsimp only at hle hfound ⊢
    unfold verify.find_role_index_loop.body
    cases found with
    | some idx =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact hfound
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hilt : i.val < schedule.roles.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
        step as ⟨_, _⟩
        split
        · step as ⟨i1, hi1⟩; exact ⟨by omega, hilt, by omega⟩
        · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
      · simp [WP.spec_ok]
  · exact ⟨Nat.zero_le _, trivial⟩

@[step] private theorem find_barrier_index_spec (schedule : ir.KernelSchedule) (bid : U32) :
    verify.find_barrier_index schedule bid ⦃ o =>
      match o with
      | none => ∀ j < schedule.barriers.length, (schedule.barriers.val[j]!).id ≠ bid
      | some idx => idx.val < schedule.barriers.length ∧ (schedule.barriers.val[idx.val]!).id = bid ⦄ := by
  unfold verify.find_barrier_index verify.find_barrier_index_loop
  apply loop.spec_decr_nat
    (fun (s : Option Std.Usize × Std.Usize) => schedule.barriers.length - s.2.val)
    (fun s => s.2.val ≤ schedule.barriers.length ∧
      match s.1 with
      | none => ∀ j < s.2.val, (schedule.barriers.val[j]!).id ≠ bid
      | some idx => idx.val < schedule.barriers.length ∧ (schedule.barriers.val[idx.val]!).id = bid)
  · rintro ⟨found, i⟩ ⟨hle, hfound⟩
    dsimp only at hle hfound ⊢
    unfold verify.find_barrier_index_loop.body
    cases found with
    | some idx =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact hfound
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hilt : i.val < schedule.barriers.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
        step as ⟨bs, hbs⟩
        have hbs_eq : bs = schedule.barriers.val[i.val]! := by rw [hbs, getElem!_pos schedule.barriers.val i.val hilt]
        split
        · rename_i heq
          step as ⟨i1, hi1⟩
          exact ⟨by omega, hilt, by rw [← hbs_eq]; exact heq, by omega⟩
        · rename_i hne
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          by_cases hji : j = i.val
          · subst hji; rw [← hbs_eq]; exact hne
          · exact hfound j (by omega)
      · rename_i hge
        have hieq : i.val = schedule.barriers.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
        simp only [WP.spec_ok]; rw [← hieq]; exact hfound
  · exact ⟨Nat.zero_le _, fun _ h => by scalar_tac⟩

@[step] private theorem find_ring_index_spec (schedule : ir.KernelSchedule) (rid : U32) :
    verify.find_ring_index schedule rid ⦃ o =>
      match o with
      | none => True
      | some idx => idx.val < schedule.rings.length ∧ (schedule.rings.val[idx.val]!).id = rid ⦄ := by
  unfold verify.find_ring_index verify.find_ring_index_loop
  apply loop.spec_decr_nat
    (fun (s : Option Std.Usize × Std.Usize) => schedule.rings.length - s.2.val)
    (fun s => s.2.val ≤ schedule.rings.length ∧
      match s.1 with
      | none => True
      | some idx => idx.val < schedule.rings.length ∧ (schedule.rings.val[idx.val]!).id = rid)
  · rintro ⟨found, i⟩ ⟨hle, hfound⟩
    dsimp only at hle hfound ⊢
    unfold verify.find_ring_index_loop.body
    cases found with
    | some idx =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact hfound
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hilt : i.val < schedule.rings.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
        step as ⟨rs, hrs⟩
        have hrs_eq : rs = schedule.rings.val[i.val]! := by rw [hrs, getElem!_pos schedule.rings.val i.val hilt]
        split
        · rename_i heq
          step as ⟨i1, hi1⟩
          exact ⟨by omega, hilt, by rw [← hrs_eq]; exact heq, by omega⟩
        · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
      · simp [WP.spec_ok]
  · exact ⟨Nat.zero_le _, trivial⟩

@[step] private theorem find_ring_for_barrier_spec (schedule : ir.KernelSchedule) (bid : U32) :
    verify.find_ring_for_barrier schedule bid ⦃ o =>
      match o with
      | none => ∀ j < schedule.rings.length,
          (schedule.rings.val[j]!).full_barrier ≠ bid ∧ (schedule.rings.val[j]!).empty_barrier ≠ bid
      | some (ri, is_full) => ri.val < schedule.rings.length ∧
          (is_full = true → (schedule.rings.val[ri.val]!).full_barrier = bid) ∧
          (is_full = false → (schedule.rings.val[ri.val]!).empty_barrier = bid) ⦄ := by
  unfold verify.find_ring_for_barrier verify.find_ring_for_barrier_loop
  apply loop.spec_decr_nat
    (fun (s : Option (Std.Usize × Bool) × Std.Usize) => schedule.rings.length - s.2.val)
    (fun s => s.2.val ≤ schedule.rings.length ∧
      match s.1 with
      | none => ∀ j < s.2.val,
          (schedule.rings.val[j]!).full_barrier ≠ bid ∧ (schedule.rings.val[j]!).empty_barrier ≠ bid
      | some (ri, is_full) => ri.val < schedule.rings.length ∧
          (is_full = true → (schedule.rings.val[ri.val]!).full_barrier = bid) ∧
          (is_full = false → (schedule.rings.val[ri.val]!).empty_barrier = bid))
  · rintro ⟨found, i⟩ ⟨hle, hfound⟩
    dsimp only at hle hfound ⊢
    unfold verify.find_ring_for_barrier_loop.body
    cases found with
    | some p =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact hfound
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hilt : i.val < schedule.rings.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
        step as ⟨rs, hrs⟩
        have hrs_eq : rs = schedule.rings.val[i.val]! := by rw [hrs, getElem!_pos schedule.rings.val i.val hilt]
        by_cases hf : rs.full_barrier = bid
        · simp only [hf, ↓reduceIte, bind_ok]
          step as ⟨i1, hi1⟩
          exact ⟨by omega, hilt, fun _ => by rw [← hrs_eq]; exact hf, (fun h => by cases h), by omega⟩
        · simp only [hf, ↓reduceIte]
          by_cases he : rs.empty_barrier = bid
          · simp only [he, ↓reduceIte, bind_ok]
            step as ⟨i1, hi1⟩
            exact ⟨by omega, hilt, (fun h => by cases h), fun _ => by rw [← hrs_eq]; exact he, by omega⟩
          · simp only [he, ↓reduceIte, bind_ok]
            step as ⟨i1, hi1⟩
            refine ⟨by omega, fun j hj => ?_, by omega⟩
            by_cases hji : j = i.val
            · subst hji; rw [← hrs_eq]; exact ⟨hf, he⟩
            · exact hfound j (by omega)
      · rename_i hge
        have hieq : i.val = schedule.rings.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
        simp only [WP.spec_ok]; rw [← hieq]; exact hfound
  · exact ⟨Nat.zero_le _, fun _ h => by scalar_tac⟩

@[step] private theorem find_view_index_spec (schedule : ir.KernelSchedule) (vid : U32) :
    verify.find_view_index schedule vid ⦃ o =>
      match o with | none => True | some idx => idx.val < schedule.views.length ⦄ := by
  unfold verify.find_view_index verify.find_view_index_loop
  apply loop.spec_decr_nat
    (fun (s : Option Std.Usize × Std.Usize) => schedule.views.length - s.2.val)
    (fun s => s.2.val ≤ schedule.views.length ∧
      match s.1 with | none => True | some idx => idx.val < schedule.views.length)
  · rintro ⟨found, i⟩ ⟨hle, hfound⟩
    dsimp only at hle hfound ⊢
    unfold verify.find_view_index_loop.body
    cases found with
    | some idx =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact hfound
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hilt : i.val < schedule.views.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
        step as ⟨_, _⟩
        split
        · step as ⟨i1, hi1⟩; exact ⟨by omega, hilt, by omega⟩
        · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
      · simp [WP.spec_ok]
  · exact ⟨Nat.zero_le _, trivial⟩

@[step] private theorem check_view_live_spec (schedule : ir.KernelSchedule) (vid : U32) (live_tmem : U32) :
    verify.check_view_live schedule vid live_tmem ⦃ r =>
      match r with | .Err _ => True | .Ok idx => idx.val < schedule.views.length ⦄ := by
  unfold verify.check_view_live
  step as ⟨o, ho⟩
  cases o with
  | none => simp [WP.spec_ok]
  | some idx =>
    step as ⟨tv, _⟩; step as ⟨eq_tm⟩
    cases eq_tm
    · simp [WP.spec_ok, ho]
    · simp only [↓reduceIte]; split <;> simp [WP.spec_ok, ho]

@[step] private theorem check_all_views_live_spec (schedule : ir.KernelSchedule) (ids : Slice U32) (live_tmem : U32) :
    verify.check_all_views_live schedule ids live_tmem ⦃ _ => True ⦄ := by
  unfold verify.check_all_views_live verify.check_all_views_live_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (s : Option verify.VerifyFailure × Std.Usize) => ids.length - s.2.val)
      (fun s => s.2.val ≤ ids.length) (fun _ => True) _ _
      (by
        rintro ⟨err, i⟩ hle; dsimp only at hle ⊢
        unfold verify.check_all_views_live_loop.body
        cases err with
        | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          split
          · rename_i hlt
            have hilt : i.val < ids.length := by simpa [Slice.len] using hlt
            step as ⟨_, _⟩; step as ⟨r, _⟩
            cases r <;> (step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩)
          · simp [WP.spec_ok])
      (Nat.zero_le _))
  intro o _; cases o <;> simp [WP.spec_ok]

@[step] private theorem verify_roles_spec (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) (threads : U32) :
    verify.verify_roles schedule caps threads ⦃ _ => True ⦄ := by
  have hdup0 : ∀ (ri : Usize), ri.val < schedule.roles.length → ∀ (rid : U32),
      verify.verify_one_role_loop0 schedule.roles ri rid false 0#usize ⦃ _ => True ⦄ := by
    intro ri hri rid; unfold verify.verify_one_role_loop0
    apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => ri.val - s.2.val) (fun s => s.2.val ≤ ri.val)
    · rintro ⟨d, j⟩ hle; dsimp only at hle ⊢; unfold verify.verify_one_role_loop0.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hjlt_ri : j.val < ri.val := by scalar_tac
          have hjlt : j.val < schedule.roles.length := by omega
          step as ⟨_, _⟩; split <;> (step as ⟨j1, hj1⟩; exact ⟨by omega, by omega⟩)
        · simp [WP.spec_ok]
      · simp [WP.spec_ok]
    · exact Nat.zero_le _
  have hdup1 : ∀ (ri : Usize), ri.val < schedule.roles.length → ∀ (rid : U32),
      verify.verify_one_role_loop1 schedule.roles ri rid false 0#usize ⦃ _ => True ⦄ := by
    intro ri hri rid; unfold verify.verify_one_role_loop1
    apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => ri.val - s.2.val) (fun s => s.2.val ≤ ri.val)
    · rintro ⟨d, j⟩ hle; dsimp only at hle ⊢; unfold verify.verify_one_role_loop1.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hjlt_ri : j.val < ri.val := by scalar_tac
          have hjlt : j.val < schedule.roles.length := by omega
          step as ⟨_, _⟩; split <;> (step as ⟨j1, hj1⟩; exact ⟨by omega, by omega⟩)
        · simp [WP.spec_ok]
      · simp [WP.spec_ok]
    · exact Nat.zero_le _
  have hdup2 : ∀ (ri : Usize), ri.val < schedule.roles.length → ∀ (rid : U32),
      verify.verify_one_role_loop2 schedule.roles ri rid false 0#usize ⦃ _ => True ⦄ := by
    intro ri hri rid; unfold verify.verify_one_role_loop2
    apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => ri.val - s.2.val) (fun s => s.2.val ≤ ri.val)
    · rintro ⟨d, j⟩ hle; dsimp only at hle ⊢; unfold verify.verify_one_role_loop2.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hjlt_ri : j.val < ri.val := by scalar_tac
          have hjlt : j.val < schedule.roles.length := by omega
          step as ⟨_, _⟩; split <;> (step as ⟨j1, hj1⟩; exact ⟨by omega, by omega⟩)
        · simp [WP.spec_ok]
      · simp [WP.spec_ok]
    · exact Nat.zero_le _
  have hdup5 : ∀ (ri : Usize), ri.val < schedule.roles.length → ∀ (rid : U32),
      verify.verify_one_role_loop5 schedule.roles ri rid false 0#usize ⦃ _ => True ⦄ := by
    intro ri hri rid; unfold verify.verify_one_role_loop5
    apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => ri.val - s.2.val) (fun s => s.2.val ≤ ri.val)
    · rintro ⟨d, j⟩ hle; dsimp only at hle ⊢; unfold verify.verify_one_role_loop5.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hjlt_ri : j.val < ri.val := by scalar_tac
          have hjlt : j.val < schedule.roles.length := by omega
          step as ⟨_, _⟩; split <;> (step as ⟨j1, hj1⟩; exact ⟨by omega, by omega⟩)
        · simp [WP.spec_ok]
      · simp [WP.spec_ok]
    · exact Nat.zero_le _
  have hone : ∀ (ri : Usize) (st : U32) (sr : U64), ri.val < schedule.roles.length →
      verify.verify_one_role schedule caps threads ri st sr ⦃ _ => True ⦄ := by
    intro ri st sr hri
    unfold verify.verify_one_role
    step as ⟨role, _⟩
    by_cases ht0 : role.threads = 0#u32
    · simp only [ht0, ↓reduceIte, WP.spec_ok]
    simp only [ht0, ↓reduceIte]
    by_cases htgt : role.threads > threads
    · simp only [htgt, ↓reduceIte, WP.spec_ok]
    simp only [htgt, ↓reduceIte]
    cases role.reg_target with
    | none =>
      dsimp only
      step as ⟨is_sp⟩
      cases is_sp
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (hdup1 ri hri role.id)
        intro dup _; cases dup <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte, lift, bind_ok]
        cases ho : U32.checked_add st role.threads with
        | none => dsimp only; simp only [WP.spec_ok]
        | some nst =>
          dsimp only
          apply WP.spec_bind (hdup0 ri hri role.id)
          intro dup _; cases dup <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    | some rt =>
      dsimp only
      by_cases hrt0 : rt = 0#u32
      · simp only [hrt0, ↓reduceIte, WP.spec_ok]
      simp only [hrt0, ↓reduceIte]
      by_cases hrtgt : rt > caps.max_regs_per_thread
      · simp only [hrtgt, ↓reduceIte, WP.spec_ok]
      simp only [hrtgt, ↓reduceIte, lift, bind_ok]
      have hstep_pos : (core.cmp.impls.OrdU32.max caps.register_step 1#u32).val > 0 := by
        simp only [core.cmp.impls.OrdU32.max]; split_ifs <;> scalar_tac
      step as ⟨bm, _⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        cases hm : U64.checked_mul (UScalar.cast .U64 role.threads) (UScalar.cast .U64 rt) with
        | none => dsimp only; simp only [WP.spec_ok]
        | some rregs =>
          dsimp only
          by_cases hrg : rregs > caps.max_sm_registers
          · simp only [hrg, ↓reduceIte, WP.spec_ok]
          simp only [hrg, ↓reduceIte]
          step as ⟨is_sp⟩
          cases is_sp
          · simp only [Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_bind (hdup5 ri hri role.id)
            intro dup _; cases dup <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            cases ha1 : U64.checked_add sr rregs with
            | none => dsimp only; simp only [WP.spec_ok]
            | some nsr =>
              dsimp only
              cases ha2 : U32.checked_add st role.threads with
              | none => dsimp only; simp only [WP.spec_ok]
              | some nst =>
                dsimp only
                apply WP.spec_bind (hdup2 ri hri role.id)
                intro dup _; cases dup <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  unfold verify.verify_roles verify.verify_roles_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (s : U32 × U64 × Option verify.VerifyFailure × Usize) => schedule.roles.length - s.2.2.2.val)
      (fun s => s.2.2.2.val ≤ schedule.roles.length) (fun _ => True) _ _
      (by
        rintro ⟨st, sr, err, ri⟩ hle; dsimp only at hle ⊢
        unfold verify.verify_roles_loop.body
        cases err with
        | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          split
          · rename_i hlt
            have hrilt : ri.val < schedule.roles.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
            apply WP.spec_bind (hone ri st sr hrilt)
            rintro ⟨r, st1, sr1⟩ _
            cases r <;> (step as ⟨ri1, hri1⟩; exact ⟨by omega, by omega⟩)
          · simp [WP.spec_ok])
      (Nat.zero_le _))
  rintro ⟨st_th, st_rg, err⟩ _
  cases err with
  | some e => show (ok (core.result.Result.Err e)) ⦃ _ ⦄; simp only [WP.spec_ok]
  | none =>
    show (if st_th > threads then ok _ else if st_rg > caps.max_sm_registers then ok _ else ok _) ⦃ _ ⦄
    split
    · simp only [WP.spec_ok]
    · split <;> simp only [WP.spec_ok]

@[step] private theorem verify_views_spec (schedule : ir.KernelSchedule) :
    verify.verify_views schedule ⦃ r =>
      match r with | .Err _ => True | .Ok (no, _) => no.val > 0 ⦄ := by
  have hlayout : ∀ tv : ir.TensorView, verify.verify_view_layout tv ⦃ _ => True ⦄ := by
    intro tv; unfold verify.verify_view_layout
    dsimp only
    split
    · simp [WP.spec_ok]
    · rename_i h1
      split
      · simp [WP.spec_ok]
      · rename_i h2
        have hl1 : tv.dim_names.length = tv.shape.length := by simp [alloc.vec.Vec.len] at h1; scalar_tac
        have hl2 : tv.major_to_minor.length = tv.shape.length := by simp [alloc.vec.Vec.len] at h2; scalar_tac
        step as ⟨seen, hseen_eq⟩
        have hseen_len : seen.length = tv.shape.length := by
          simp [alloc.vec.Vec.length, hseen_eq, alloc.vec.Vec.len]
        unfold verify.verify_view_layout_loop
        apply WP.spec_bind
          (loop.spec_decr_nat
            (fun (s : alloc.vec.Vec Bool × Bool × Usize) => tv.shape.length - s.2.2.val)
            (fun s => s.1.length = tv.shape.length ∧ s.2.2.val ≤ tv.shape.length) (fun _ => True) _ _
            (by
              rintro ⟨sn, ok1, i⟩ ⟨hsnl, hile⟩; dsimp only at hsnl hile ⊢
              unfold verify.verify_view_layout_loop.body
              cases ok1
              · simp [WP.spec_ok]
              · simp only [↓reduceIte]
                split
                · rename_i hlt
                  have hilt : i.val < tv.shape.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
                  have hi_fit : i.val + 1 ≤ Usize.max := by
                    have hprop : tv.shape.val.length ≤ Usize.max := tv.shape.property
                    simp only [alloc.vec.Vec.length] at hilt; omega
                  step as ⟨dim, _⟩
                  split
                  · simp only [bind_ok]
                    show (do let i2 ← i + 1#usize; ok (ControlFlow.cont _)) ⦃ _ ⦄
                    step as ⟨i1, hi1⟩; exact ⟨hsnl, by omega, by omega⟩
                  · step as ⟨_, _⟩; step as ⟨b⟩; cases b
                    · simp only [Bool.false_eq_true, ↓reduceIte]
                      step as ⟨i2, _⟩; simp only [lift, bind_ok]
                      split
                      · simp only [bind_ok]
                        show (do let i2 ← i + 1#usize; ok (ControlFlow.cont _)) ⦃ _ ⦄
                        step as ⟨i1, hi1⟩; exact ⟨hsnl, by omega, by omega⟩
                      · rename_i hge
                        have hax : (UScalar.cast .Usize i2).val < sn.length := by
                          simp [alloc.vec.Vec.len] at hge; scalar_tac
                        step as ⟨b1, _⟩; cases b1
                        · simp only [Bool.false_eq_true, ↓reduceIte]
                          step as ⟨x, _, hback⟩
                          rcases x with ⟨_, xf⟩
                          dsimp only at hback
                          have hsn1 : (xf true).length = tv.shape.length := by
                            simp only [alloc.vec.Vec.length, hback]
                            simpa [alloc.vec.Vec.length] using hsnl
                          apply WP.spec_bind
                            (show ok (xf true, true) ⦃ fun p => p = (xf true, true) ⦄ by simp [WP.spec_ok])
                          rintro _ rfl
                          show (do let i2 ← i + 1#usize; ok (ControlFlow.cont (xf true, true, i2))) ⦃ _ ⦄
                          step as ⟨i1, hi1⟩
                          exact ⟨hsn1, by omega, by omega⟩
                        · simp only [↓reduceIte, bind_ok]
                          show (do let i2 ← i + 1#usize; ok (ControlFlow.cont _)) ⦃ _ ⦄
                          step as ⟨i1, hi1⟩; exact ⟨hsnl, by omega, by omega⟩
                    · simp only [↓reduceIte, bind_ok]
                      show (do let i2 ← i + 1#usize; ok (ControlFlow.cont _)) ⦃ _ ⦄
                      step as ⟨i1, hi1⟩; exact ⟨hsnl, by omega, by omega⟩
                · simp [WP.spec_ok])
            ⟨hseen_len, Nat.zero_le _⟩)
        intro ok1 _
        cases ok1
        · simp [WP.spec_ok]
        · simp only [↓reduceIte]
          apply WP.spec_bind (tensor_view_checked_bytes_spec tv)
          intro o_cb _
          cases o_cb <;> simp only [Option.isNone_none, Option.isNone_some,
            Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  have hone_v : ∀ (vi no nop : Usize), vi.val < schedule.views.length → no.val ≤ vi.val → nop.val ≤ vi.val →
      verify.verify_one_view schedule vi no nop ⦃ p => p.2.1.val ≤ vi.val + 1 ∧ p.2.2.val ≤ vi.val + 1 ⦄ := by
    intro vi no nop hvlt hno hnop
    unfold verify.verify_one_view
    step as ⟨v, _⟩
    apply WP.spec_bind (hlayout v)
    intro r _
    cases r with
    | Err _ =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      omega
    | Ok _ =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      unfold verify.verify_one_view_loop
      apply WP.spec_bind
        (loop.spec_decr_nat
          (fun (s : Bool × Usize) => vi.val - s.2.val)
          (fun s => s.2.val ≤ vi.val) (fun _ => True) _ _
          (by
            rintro ⟨d, j⟩ hle; dsimp only at hle ⊢
            unfold verify.verify_one_view_loop.body
            cases d
            · simp only [Bool.false_eq_true, ↓reduceIte]
              split
              · rename_i hlt
                have hjlt_vi : j.val < vi.val := by scalar_tac
                have hjlt : j.val < schedule.views.length := by omega
                step as ⟨_, _⟩; split <;> (step as ⟨j1, hj1⟩; exact ⟨by omega, by omega⟩)
              · simp [WP.spec_ok]
            · simp [WP.spec_ok])
          (Nat.zero_le _))
      rintro ⟨v1, dup⟩ _
      cases dup with
      | false =>
        show (do let b ← ir.MemorySpace.Insts.CoreCmpPartialEqMemorySpace.eq v1.space ir.MemorySpace.Gmem; _) ⦃ _ ⦄
        step as ⟨eq_g⟩
        cases eq_g
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; omega
        · simp only [↓reduceIte]
          cases v1.is_output
          · simp only [Bool.false_eq_true, ↓reduceIte]
            have hfit : nop.val + 1 ≤ Usize.max := by have : schedule.views.length ≤ Usize.max := schedule.views.property; omega
            step as ⟨nop1, hnop1⟩; omega
          · simp only [↓reduceIte]
            have hfit : no.val + 1 ≤ Usize.max := by have : schedule.views.length ≤ Usize.max := schedule.views.property; omega
            step as ⟨no1, hno1⟩; omega
      | true =>
        show (ok (core.result.Result.Err _, no, nop)) ⦃ _ ⦄
        simp only [WP.spec_ok]; omega
  have hone_a : ∀ (ai : Usize), ai.val < schedule.views.length →
      verify.verify_one_alias schedule ai ⦃ _ => True ⦄ := by
    intro ai hailt
    unfold verify.verify_one_alias
    step as ⟨v, _⟩
    cases v.aliased_input with
    | none => simp [WP.spec_ok]
    | some in_id =>
      cases v.is_output
      · simp [WP.spec_ok]
      · simp only [↓reduceIte]
        step as ⟨ne_g⟩; cases ne_g
        · simp only [Bool.false_eq_true, ↓reduceIte]
          split
          · simp [WP.spec_ok]
          · step as ⟨o_in, ho_in⟩
            cases o_in with
            | none => simp [WP.spec_ok]
            | some in_idx =>
              step as ⟨iv, _⟩
              cases iv.is_output
              · simp only [Bool.false_eq_true, ↓reduceIte]
                step as ⟨ne_g2⟩; cases ne_g2
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  step as ⟨o1⟩; step as ⟨o2⟩; step as ⟨ne_b⟩
                  cases ne_b
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    unfold verify.verify_one_alias_loop
                    apply WP.spec_bind
                      (loop.spec_decr_nat
                        (fun (s : Bool × Usize) => ai.val - s.2.val)
                        (fun s => s.2.val ≤ ai.val) (fun _ => True) _ _
                        (by
                          rintro ⟨d, j⟩ hle; dsimp only at hle ⊢
                          unfold verify.verify_one_alias_loop.body
                          cases d
                          · simp only [Bool.false_eq_true, ↓reduceIte]
                            split
                            · rename_i hlt
                              have hjlt_ai : j.val < ai.val := by scalar_tac
                              have hjlt : j.val < schedule.views.length := by omega
                              step as ⟨_, _⟩; step as ⟨eq_al⟩
                              cases eq_al <;> (simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨j1, hj1⟩; exact ⟨by omega, by omega⟩)
                            · simp [WP.spec_ok]
                          · simp [WP.spec_ok])
                        (Nat.zero_le _))
                    intro dup _; cases dup <;> simp [WP.spec_ok]
                  · simp [WP.spec_ok]
                · simp [WP.spec_ok]
              · simp [WP.spec_ok]
        · simp [WP.spec_ok]
  unfold verify.verify_views verify.verify_views_loop0
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (s : Usize × Usize × Option verify.VerifyFailure × Usize) => schedule.views.length - s.2.2.2.val)
      (fun s => s.2.2.2.val ≤ schedule.views.length ∧ s.1.val ≤ s.2.2.2.val ∧ s.2.1.val ≤ s.2.2.2.val)
      (fun p => p.1 = schedule) _ _
      (by
        rintro ⟨no, nop, err, vi⟩ ⟨hvle, hno, hnop⟩; dsimp only at hvle hno hnop ⊢
        unfold verify.verify_views_loop0.body
        cases err with
        | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          split
          · rename_i hlt
            have hvlt : vi.val < schedule.views.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
            apply WP.spec_bind (hone_v vi no nop hvlt hno hnop)
            rintro ⟨r, no1, nop1⟩ ⟨hno1, hnop1⟩
            dsimp only at hno1 hnop1 ⊢
            cases r <;> (step as ⟨vi1, hvi1⟩; exact ⟨by omega, by omega, by omega, by omega⟩)
          · simp [WP.spec_ok])
      ⟨Nat.zero_le _, by simp, by simp⟩)
  rintro ⟨s1, no1, nop1, err0⟩ hs1
  dsimp only at hs1
  subst hs1
  cases err0 with
  | some e => show (ok (core.result.Result.Err e)) ⦃ _ ⦄; simp only [WP.spec_ok]
  | none =>
    show (if no1 = 0#usize then ok _ else _) ⦃ _ ⦄
    split
    · simp [WP.spec_ok]
    · rename_i hno0
      unfold verify.verify_views_loop1
      apply WP.spec_bind
        (loop.spec_decr_nat
          (fun (s : Option verify.VerifyFailure × Usize) => s1.views.length - s.2.val)
          (fun s => s.2.val ≤ s1.views.length) (fun _ => True) _ _
          (by
            rintro ⟨err1, ai⟩ hle; dsimp only at hle ⊢
            unfold verify.verify_views_loop1.body
            cases err1 with
            | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
            | none =>
              simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
              split
              · rename_i hlt
                have hailt : ai.val < s1.views.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
                apply WP.spec_bind (hone_a ai hailt)
                intro r _
                cases r <;> (step as ⟨ai1, hai1⟩; exact ⟨by omega, by omega⟩)
              · simp [WP.spec_ok])
          (Nat.zero_le _))
      intro err1 _
      cases err1 with
      | some _ => simp [WP.spec_ok]
      | none => simp [WP.spec_ok]; scalar_tac

@[step] private theorem verify_barriers_spec (schedule : ir.KernelSchedule) :
    verify.verify_barriers schedule ⦃ r =>
      match r with | .Err _ => True | .Ok () => ValidBarriers schedule ⦄ := by
  have hone_b : ∀ (bi : Usize), bi.val < schedule.barriers.length →
      verify.verify_one_barrier schedule bi ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          (schedule.barriers.val[bi.val]!).expected_arrivals.val > 0 ∧
          ∀ j < bi.val, (schedule.barriers.val[j]!).id ≠ (schedule.barriers.val[bi.val]!).id ⦄ := by
    intro bi hbilt
    unfold verify.verify_one_barrier
    step as ⟨bar, hbar⟩
    have hbar_eq : bar = schedule.barriers.val[bi.val]! := by
      rw [hbar, getElem!_pos schedule.barriers.val bi.val hbilt]
    split
    · simp [WP.spec_ok]
    · rename_i hne0
      step as ⟨lim, _⟩
      split
      · simp [WP.spec_ok]
      · unfold verify.verify_one_barrier_loop
        apply WP.spec_bind
          (loop.spec_decr_nat
            (fun (s : Bool × Usize) => bi.val - s.2.val)
            (fun s => s.2.val ≤ bi.val ∧
              (s.1 = false → ∀ j < s.2.val, (schedule.barriers.val[j]!).id ≠ bar.id))
            (fun dup => dup = false → ∀ j < bi.val, (schedule.barriers.val[j]!).id ≠ bar.id) _ _
            (by
              rintro ⟨d, j⟩ ⟨hle, hinv⟩; dsimp only at hle hinv ⊢
              unfold verify.verify_one_barrier_loop.body
              cases d
              · simp only [Bool.false_eq_true, ↓reduceIte]
                split
                · rename_i hlt
                  have hjlt_bi : j.val < bi.val := by scalar_tac
                  have hjlt : j.val < schedule.barriers.length := by omega
                  step as ⟨bj, hbj⟩
                  have hbj_eq : bj = schedule.barriers.val[j.val]! := by
                    rw [hbj, getElem!_pos schedule.barriers.val j.val hjlt]
                  split
                  · step as ⟨j1, hj1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
                  · rename_i hne_id
                    step as ⟨j1, hj1⟩
                    refine ⟨by omega, fun _ k hk => ?_, by omega⟩
                    by_cases hkj : k = j.val
                    · subst hkj; rw [← hbj_eq]; exact hne_id
                    · exact hinv rfl k (by omega)
                · rename_i hge
                  have hjeq : j.val = bi.val := by scalar_tac
                  simp only [WP.spec_ok]; intro _; rw [← hjeq]; exact hinv rfl
              · simp only [↓reduceIte, WP.spec_ok]; intro h; cases h)
            ⟨Nat.zero_le _, fun _ _ h => by scalar_tac⟩)
        intro dup hdup
        cases dup
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          refine ⟨by rw [← hbar_eq]; scalar_tac, fun j hj => by rw [← hbar_eq]; exact hdup rfl j hj⟩
        · simp [WP.spec_ok]
  unfold verify.verify_barriers verify.verify_barriers_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (s : Option verify.VerifyFailure × Usize) => schedule.barriers.length - s.2.val)
      (fun s => s.2.val ≤ schedule.barriers.length ∧
        (s.1 = none → ∀ k < s.2.val,
          (schedule.barriers.val[k]!).expected_arrivals.val > 0 ∧
          ∀ j < k, (schedule.barriers.val[j]!).id ≠ (schedule.barriers.val[k]!).id))
      (fun err => err = none → ValidBarriers schedule) _ _
      (by
        rintro ⟨err, bi⟩ ⟨hle, hinv⟩; dsimp only at hle hinv ⊢
        unfold verify.verify_barriers_loop.body
        cases err with
        | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          split
          · rename_i hlt
            have hbilt : bi.val < schedule.barriers.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
            apply WP.spec_bind (hone_b bi hbilt)
            intro r hr
            cases r with
            | Err e => step as ⟨bi1, hbi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
            | Ok _ =>
              step as ⟨bi1, hbi1⟩
              refine ⟨by omega, fun _ k hk => ?_, by omega⟩
              by_cases hkb : k = bi.val
              · subst hkb; exact hr
              · exact hinv rfl k (by omega)
          · rename_i hge
            have hbieq : bi.val = schedule.barriers.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
            simp only [WP.spec_ok]; intro _; rw [ValidBarriers]; intro k hk; exact hinv rfl k (by omega))
      ⟨Nat.zero_le _, fun _ _ h => by scalar_tac⟩)
  intro err herr
  cases err with
  | some _ => simp [WP.spec_ok]
  | none => simp only [WP.spec_ok]; exact herr rfl

@[step] private theorem init_rings_spec (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) :
    verify.init_rings schedule caps ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok rs =>
        ValidRings schedule ∧
        rs.length = schedule.rings.length ∧
        ∀ ri < rs.length, RingStateOk (rs.val[ri]!) ∧
          (rs.val[ri]!).stages = (schedule.rings.val[ri]!).stages ∧
          InitRingStateZero (rs.val[ri]!) ⦄ := by
  have hone_r : ∀ (ri : Usize), ri.val < schedule.rings.length →
      verify.verify_and_make_ring schedule caps ri ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok rs =>
          let rspec := schedule.rings.val[ri.val]!
          RingStateOk rs ∧
          rs.stages = rspec.stages ∧
          InitRingStateZero rs ∧
          rspec.stages.val > 0 ∧
          rspec.bytes_per_stage.val > 0 ∧
          rspec.full_barrier ≠ rspec.empty_barrier ∧
          (∃ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = rspec.full_barrier) ∧
          (∃ ebi < schedule.barriers.length, (schedule.barriers.val[ebi]!).id = rspec.empty_barrier) ∧
          ∀ j < ri.val,
            let rj := schedule.rings.val[j]!
            rj.id ≠ rspec.id ∧
            rj.full_barrier ≠ rspec.full_barrier ∧
            rj.empty_barrier ≠ rspec.full_barrier ∧
            rj.full_barrier ≠ rspec.empty_barrier ∧
            rj.empty_barrier ≠ rspec.empty_barrier ⦄ := by
    intro ri hrilt
    unfold verify.verify_and_make_ring
    apply WP.spec_bind (vec_index_v schedule.rings ri hrilt)
    intro ring hring
    have hring_eq : ring = schedule.rings.val[ri.val]! := by rw [hring, getElem!_pos schedule.rings.val ri.val hrilt]
    unfold verify.verify_and_make_ring_loop
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (s : Bool × Option U32 × Usize) => ri.val - s.2.2.val)
        (fun s => s.2.2.val ≤ ri.val ∧
          (s.1 = false → s.2.1 = none → ∀ j < s.2.2.val,
            let rj := schedule.rings.val[j]!
            rj.id ≠ ring.id ∧
            rj.full_barrier ≠ ring.full_barrier ∧
            rj.empty_barrier ≠ ring.full_barrier ∧
            rj.full_barrier ≠ ring.empty_barrier ∧
            rj.empty_barrier ≠ ring.empty_barrier))
        (fun p => p.1 = ring ∧
          (p.2.1 = false → p.2.2 = none → ∀ j < ri.val,
            let rj := schedule.rings.val[j]!
            rj.id ≠ ring.id ∧
            rj.full_barrier ≠ ring.full_barrier ∧
            rj.empty_barrier ≠ ring.full_barrier ∧
            rj.full_barrier ≠ ring.empty_barrier ∧
            rj.empty_barrier ≠ ring.empty_barrier)) _ _
        (by
          rintro ⟨d, db, j⟩ ⟨hle, hinv⟩; dsimp only at hle hinv ⊢
          unfold verify.verify_and_make_ring_loop.body
          cases d
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases db with
            | some _ =>
              simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨trivial, fun _ h => by cases h⟩
            | none =>
              simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
              split
              · rename_i hlt
                have hjlt_ri : j.val < ri.val := by scalar_tac
                have hjlt : j.val < schedule.rings.length := by omega
                step as ⟨rj, hrj⟩
                have hrj_eq : rj = schedule.rings.val[j.val]! := by
                  rw [hrj, getElem!_pos schedule.rings.val j.val hjlt]
                by_cases hid : rj.id = ring.id
                · simp only [hid, ↓reduceIte, bind_ok]
                  step as ⟨j1, hj1⟩; exact ⟨by omega, (fun h _ => by cases h), by omega⟩
                · simp only [hid, ↓reduceIte]
                  by_cases hff : rj.full_barrier = ring.full_barrier
                  · simp only [hff, ↓reduceIte, bind_ok]
                    step as ⟨j1, hj1⟩; exact ⟨by omega, (fun _ h => by cases h), by omega⟩
                  · simp only [hff, ↓reduceIte]
                    by_cases hef : rj.empty_barrier = ring.full_barrier
                    · simp only [hef, ↓reduceIte, bind_ok]
                      step as ⟨j1, hj1⟩; exact ⟨by omega, (fun _ h => by cases h), by omega⟩
                    · simp only [hef, ↓reduceIte]
                      by_cases hfe : rj.full_barrier = ring.empty_barrier
                      · simp only [hfe, ↓reduceIte, bind_ok]
                        step as ⟨j1, hj1⟩; exact ⟨by omega, (fun _ h => by cases h), by omega⟩
                      · simp only [hfe, ↓reduceIte]
                        by_cases hee : rj.empty_barrier = ring.empty_barrier
                        · simp only [hee, ↓reduceIte, bind_ok]
                          step as ⟨j1, hj1⟩; exact ⟨by omega, (fun _ h => by cases h), by omega⟩
                        · simp only [hee, ↓reduceIte, bind_ok]
                          step as ⟨j1, hj1⟩
                          refine ⟨by omega, fun _ _ k hk => ?_, by omega⟩
                          by_cases hkj : k = j.val
                          · subst hkj; rw [← hrj_eq]; exact ⟨hid, hff, hef, hfe, hee⟩
                          · exact hinv rfl rfl k (by omega)
              · rename_i hge
                have hjeq : j.val = ri.val := by scalar_tac
                simp only [WP.spec_ok]; exact ⟨trivial, fun _ _ => by rw [← hjeq]; exact hinv rfl rfl⟩
          · simp only [↓reduceIte, WP.spec_ok]; exact ⟨trivial, fun h _ => by cases h⟩)
        ⟨Nat.zero_le _, fun _ _ _ h => by scalar_tac⟩)
    rintro ⟨r1, dup, dup_bar⟩ ⟨hr1, hno_dup⟩
    dsimp only at hr1 hno_dup
    subst r1
    cases dup with
    | false =>
      cases dup_bar with
      | some _ => simp [WP.spec_ok]
      | none =>
        show (if ring.stages = 0#u32 then ok _ else _) ⦃ _ ⦄
        by_cases hst0 : ring.stages = 0#u32
        · simp only [hst0, ↓reduceIte, WP.spec_ok]
        simp only [hst0, ↓reduceIte]
        by_cases hbps0 : ring.bytes_per_stage = 0#u64
        · simp only [hbps0, ↓reduceIte, WP.spec_ok]
        simp only [hbps0, ↓reduceIte, lift, bind_ok]
        cases hm : U64.checked_mul ring.bytes_per_stage (UScalar.cast .U64 ring.stages) with
        | none => dsimp only; simp only [WP.spec_ok]
        | some rtb =>
          dsimp only
          have hcap : (match ring.space with
              | .Gmem =>
                  core.num.U64.saturating_mul
                    (core.cmp.impls.OrdU64.max (UScalar.cast .U64 (alloc.vec.Vec.len schedule.ops)) 1#u64)
                    ring.bytes_per_stage
              | .Smem => ok caps.max_smem_bytes
              | .Tmem => do
                  let i2 ← 128#u64 * 4#u64
                  core.num.U64.saturating_mul (UScalar.cast .U64 caps.max_tmem_columns) i2
              | .Vmem =>
                  core.num.U64.saturating_mul
                    (core.cmp.impls.OrdU64.max (UScalar.cast .U64 (alloc.vec.Vec.len schedule.ops)) 1#u64)
                    ring.bytes_per_stage
              | .Reg => do
                  let i3 ← core.num.U64.saturating_mul
                    (UScalar.cast .U64 caps.max_threads_per_block)
                    (UScalar.cast .U64 caps.max_regs_per_thread)
                  core.num.U64.saturating_mul i3 4#u64) ⦃ _ => True ⦄ := by
            cases ring.space <;> repeat (first | step | simp [WP.spec_ok])
          apply WP.spec_bind hcap
          intro cap _
          split
          · simp only [WP.spec_ok]
          apply WP.spec_bind (find_role_index_spec schedule ring.producer_role)
          intro op1 _
          cases op1
          · simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte, WP.spec_ok]
          · simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
            apply WP.spec_bind (find_role_index_spec schedule ring.consumer_role)
            intro oc1 _
            cases oc1
            · simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]
            · simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
              by_cases hfe : ring.full_barrier = ring.empty_barrier
              · simp only [hfe, ↓reduceIte, WP.spec_ok]
              simp only [hfe, ↓reduceIte]
              apply WP.spec_bind (find_barrier_index_spec schedule ring.full_barrier)
              intro of1 hof1
              cases of1 with
              | none => simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]
              | some fbi =>
                simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
                apply WP.spec_bind (find_barrier_index_spec schedule ring.empty_barrier)
                intro oe1 hoe1
                cases oe1 with
                | none => simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]
                | some ebi =>
                  simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
                  have hst_u : (UScalar.cast .Usize ring.stages).val = ring.stages.val := cast_u32_usize ring.stages
                  step as ⟨v0, hv0⟩; step as ⟨v1, hv1⟩; step as ⟨v2, hv2⟩; step as ⟨v3, hv3⟩
                  step as ⟨v4, hv4⟩; step as ⟨v5, hv5⟩; step as ⟨v6, hv6⟩; step as ⟨v7, hv7⟩
                  step as ⟨v8, hv8⟩; step as ⟨v9, hv9⟩; step as ⟨v10, hv10⟩; step as ⟨v11, hv11⟩
                  step as ⟨v12, hv12⟩
                  refine ⟨⟨by simp only [alloc.vec.Vec.length, hv0, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv1, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv2, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv3, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv4, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv5, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv6, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv7, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv8, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv9, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv10, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv11, List.length_replicate, hst_u],
                    by simp only [alloc.vec.Vec.length, hv12, List.length_replicate, hst_u]⟩,
                    congrArg ir.RingSpec.stages hring_eq,
                    ?_, by rw [← hring_eq]; scalar_tac, by rw [← hring_eq]; scalar_tac,
                    by rw [← hring_eq]; exact hfe,
                    ⟨fbi.val, hof1.1, by rw [← hring_eq]; exact hof1.2⟩,
                    ⟨ebi.val, hoe1.1, by rw [← hring_eq]; exact hoe1.2⟩,
                    by rw [← hring_eq]; exact hno_dup rfl rfl⟩
                  intro si hsi
                  dsimp only at hsi
                  have hsi' : si < (UScalar.cast .Usize ring.stages).val := by rw [hst_u]; exact hsi
                  simp only [hv0, hv2, hv3, hv4, hv5, hv6, hv7, hv8, hv9, hv10, hv11, hv12,
                    list_get!_replicate_v _ _ hsi']
                  exact ⟨rfl, trivial, trivial, rfl, rfl, rfl, rfl, rfl, rfl, trivial, rfl, rfl⟩
    | true =>
      show (ok (core.result.Result.Err _)) ⦃ _ ⦄
      simp only [WP.spec_ok]
  unfold verify.init_rings verify.init_rings_loop
  apply WP.spec_bind
    (loop.spec_decr_nat
      (fun (s : alloc.vec.Vec verify.RingState × Option verify.VerifyFailure × Usize) =>
        schedule.rings.length - s.2.2.val)
      (fun s => s.2.2.val ≤ schedule.rings.length ∧
        (s.2.1 = none → s.1.length = s.2.2.val ∧
          (∀ k < s.2.2.val,
            let r := schedule.rings.val[k]!
            RingStateOk (s.1.val[k]!) ∧
            (s.1.val[k]!).stages = r.stages ∧
            InitRingStateZero (s.1.val[k]!) ∧
            r.stages.val > 0 ∧ r.bytes_per_stage.val > 0 ∧ r.full_barrier ≠ r.empty_barrier ∧
            (∃ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = r.full_barrier) ∧
            (∃ ebi < schedule.barriers.length, (schedule.barriers.val[ebi]!).id = r.empty_barrier) ∧
            ∀ j < k,
              let rj := schedule.rings.val[j]!
              rj.id ≠ r.id ∧ rj.full_barrier ≠ r.full_barrier ∧ rj.empty_barrier ≠ r.full_barrier ∧
              rj.full_barrier ≠ r.empty_barrier ∧ rj.empty_barrier ≠ r.empty_barrier)))
      (fun p => p.2 = none →
        ValidRings schedule ∧
        p.1.length = schedule.rings.length ∧
        ∀ k < schedule.rings.length, RingStateOk (p.1.val[k]!) ∧
          (p.1.val[k]!).stages = (schedule.rings.val[k]!).stages ∧
          InitRingStateZero (p.1.val[k]!)) _ _
      (by
        rintro ⟨rs, err, ri⟩ ⟨hrile, hinv⟩; dsimp only at hrile hinv ⊢
        unfold verify.init_rings_loop.body
        cases err with
        | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          split
          · rename_i hlt
            have hrilt : ri.val < schedule.rings.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
            obtain ⟨hrslen, hrs_ok⟩ := hinv rfl
            apply WP.spec_bind (hone_r ri hrilt)
            intro r hr
            cases r with
            | Err e =>
              step as ⟨ri1, hri1⟩
              exact ⟨by omega, (fun h => by cases h), by omega⟩
            | Ok rstate =>
              have hfit : rs.length + 1 ≤ Usize.max := by
                have : schedule.rings.length ≤ Usize.max := schedule.rings.property; omega
              step as ⟨rs1, hrs1⟩
              step as ⟨ri1, hri1⟩
              have hrslen' : rs.val.length = ri.val := by simpa [alloc.vec.Vec.length] using hrslen
              refine ⟨by omega, fun _ => ⟨by simp [alloc.vec.Vec.length, hrs1, hrslen]; omega, fun k hk => ?_⟩, by omega⟩
              rw [hrs1]
              by_cases hkr : k = ri.val
              · subst hkr; rw [← hrslen', list_get!_append_singleton_last_v]; simpa [hrslen'] using hr
              · rw [list_get!_append_left_v _ _ (by omega)]; exact hrs_ok k (by omega)
          · rename_i hge
            have hrieq : ri.val = schedule.rings.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
            simp only [WP.spec_ok]; intro _
            obtain ⟨hlen, hall⟩ := hinv rfl
            refine ⟨fun k hk => (hall k (by omega)).2.2.2, by omega, fun k hk => ?_⟩
            obtain ⟨a, b, c, _⟩ := hall k (by omega)
            exact ⟨a, b, c⟩)
      ⟨Nat.zero_le _, fun _ => ⟨by dsimp only; rfl, fun k hk => by dsimp only at hk; scalar_tac⟩⟩)
  rintro ⟨rs, err⟩ herr
  dsimp only at herr
  cases err with
  | some e => show (ok (core.result.Result.Err e)) ⦃ _ ⦄; simp only [WP.spec_ok]
  | none =>
    show (ok (core.result.Result.Ok rs)) ⦃ _ ⦄
    simp only [WP.spec_ok]
    obtain ⟨hvr, hlen, hok⟩ := herr rfl
    exact ⟨hvr, hlen, fun ri hri => hok ri (by omega)⟩

private theorem verify_op_tmem_alloc_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) (cluster_ctas : U32)
    (oi : Usize) (st : verify.VerifyWalkState) (aid cols : U32) (cg : U8)
    (hoilt : oi.val < schedule.ops.length)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_op_tmem_alloc schedule caps cluster_ctas st aid cols cg ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () → BarrierSlotBounds schedule p.2) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hops_max : schedule.ops.length ≤ Usize.max := schedule.ops.property
  have hweaken : WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err (verify.VerifyFailure.CollectiveOpInsideMaskedRegion) : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () → BarrierSlotBounds schedule st) :=
    ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
  have hweaken_any : ∀ e : verify.VerifyFailure, WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () → BarrierSlotBounds schedule st) :=
    fun _ => ⟨hweaken.1, fun h => by cases h⟩
  have hdup0 : verify.verify_op_tmem_alloc_loop0 st.tmem_allocs aid false 0#usize ⦃ _ => True ⦄ := by
    unfold verify.verify_op_tmem_alloc_loop0
    apply loop.spec_decr_nat (fun (s : Bool × Usize) => st.tmem_allocs.length - s.2.val) (fun s => s.2.val ≤ st.tmem_allocs.length)
    · rintro ⟨d, i⟩ hle; dsimp only at hle ⊢; unfold verify.verify_op_tmem_alloc_loop0.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hilt : i.val < st.tmem_allocs.length := usize_lt_val hlt
          step as ⟨a, _⟩; split
          · cases a.active <;> (simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩)
          · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
        · simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · exact Nat.zero_le _
  have hdup1 : verify.verify_op_tmem_alloc_loop1 st.tmem_allocs aid false 0#usize ⦃ _ => True ⦄ := by
    unfold verify.verify_op_tmem_alloc_loop1
    apply loop.spec_decr_nat (fun (s : Bool × Usize) => st.tmem_allocs.length - s.2.val) (fun s => s.2.val ≤ st.tmem_allocs.length)
    · rintro ⟨d, i⟩ hle; dsimp only at hle ⊢; unfold verify.verify_op_tmem_alloc_loop1.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hilt : i.val < st.tmem_allocs.length := usize_lt_val hlt
          step as ⟨a, _⟩; split
          · cases a.active <;> (simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩)
          · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
        · simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · exact Nat.zero_le _
  have hdup2 : verify.verify_op_tmem_alloc_loop2 st.tmem_allocs aid false 0#usize ⦃ _ => True ⦄ := by
    unfold verify.verify_op_tmem_alloc_loop2
    apply loop.spec_decr_nat (fun (s : Bool × Usize) => st.tmem_allocs.length - s.2.val) (fun s => s.2.val ≤ st.tmem_allocs.length)
    · rintro ⟨d, i⟩ hle; dsimp only at hle ⊢; unfold verify.verify_op_tmem_alloc_loop2.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hilt : i.val < st.tmem_allocs.length := usize_lt_val hlt
          step as ⟨a, _⟩; split
          · cases a.active <;> (simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩)
          · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
        · simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · exact Nat.zero_le _
  have hdup3 : verify.verify_op_tmem_alloc_loop3 st.tmem_allocs aid false 0#usize ⦃ _ => True ⦄ := by
    unfold verify.verify_op_tmem_alloc_loop3
    apply loop.spec_decr_nat (fun (s : Bool × Usize) => st.tmem_allocs.length - s.2.val) (fun s => s.2.val ≤ st.tmem_allocs.length)
    · rintro ⟨d, i⟩ hle; dsimp only at hle ⊢; unfold verify.verify_op_tmem_alloc_loop3.body
      cases d
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · rename_i hlt; have hilt : i.val < st.tmem_allocs.length := usize_lt_val hlt
          step as ⟨a, _⟩; split
          · cases a.active <;> (simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩)
          · step as ⟨i1, hi1⟩; exact ⟨by omega, by omega⟩
        · simp only [WP.spec_ok]
      · simp only [↓reduceIte, WP.spec_ok]
    · exact Nat.zero_le _
  have hta_tail : ∀ (cg_arg : U8) (dup_fn : Result Bool), dup_fn ⦃ _ => True ⦄ →
      (do
        let b1 ← protocol.is_invalid_tmem_columns cols
        if b1 = true then ok (core.result.Result.Err (verify.VerifyFailure.TmemInvalidColumns aid), st)
        else do
          let dup ← dup_fn
          if dup = true then ok (core.result.Result.Err (verify.VerifyFailure.TmemDuplicateAlloc aid), st)
          else do
            let o ← lift (U32.checked_add st.live_tmem_cols cols)
            match o with
            | none => ok (core.result.Result.Err (verify.VerifyFailure.TmemExceedsTarget aid), st)
            | some next_live =>
              if next_live > caps.max_tmem_columns then
                ok (core.result.Result.Err (verify.VerifyFailure.TmemExceedsTarget aid), { st with live_tmem_cols := next_live })
              else do
                let i ← if next_live > st.peak_tmem_cols then ok next_live else ok st.peak_tmem_cols
                let v ← alloc.vec.Vec.push st.tmem_allocs
                  ({ alloc_id := aid, columns := cols, cta_group := cg_arg, loop_depth := st.loop_depth,
                     peer_released := decide (cg_arg < 2#u8), active := true } : verify.ActiveTmem)
                ok (core.result.Result.Ok (),
                  { st with tmem_allocs := v, live_tmem_cols := next_live, peak_tmem_cols := i })) ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () → BarrierSlotBounds schedule p.2) ⦄ := by
    intro cg_arg dup_fn hdup
    step as ⟨b1⟩
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_bind hdup; intro dup _
      cases dup
      · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
        cases ho : U32.checked_add st.live_tmem_cols cols with
        | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_any _
        | some nl =>
          dsimp only
          by_cases hover : nl > caps.max_tmem_columns
          · simp only [hover, ↓reduceIte, WP.spec_ok, WalkInv]
            exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
          · simp only [hover, ↓reduceIte]
            have hpeak_spec : (if nl > st.peak_tmem_cols then ok nl else ok st.peak_tmem_cols) ⦃ pk =>
                pk.val ≤ caps.max_tmem_columns.val ⦄ := by
              split
              · simp only [WP.spec_ok]; exact u32_le_of_not_gt hover
              · simp only [WP.spec_ok]; exact hpeak
            apply WP.spec_bind hpeak_spec; intro pk hpk
            have hfit : st.tmem_allocs.length + 1 ≤ Usize.max := by omega
            step as ⟨v, hv⟩
            simp only [WalkInv]
            have hta_len' : st.tmem_allocs.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hta_len
            exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpk, by simp [alloc.vec.Vec.length, hv]; omega, by omega, by omega,
              by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_any _
    · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_any _
  unfold verify.verify_op_tmem_alloc
  by_cases hmd : st.masked_depth > 0#u32
  · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_any _
  simp only [hmd, ↓reduceIte]
  by_cases hcg1 : (cg != 1#u8) = true
  · simp only [hcg1, ↓reduceIte]
    by_cases hcg2 : (cg != 2#u8) = true
    · simp only [hcg2, ↓reduceIte, WP.spec_ok]; exact hweaken_any _
    simp only [hcg2, Bool.false_eq_true, ↓reduceIte]
    by_cases hcg_eq2 : cg = 2#u8
    · simp only [hcg_eq2, ↓reduceIte]
      by_cases hscg : (schedule.cta_group != 2#u8) = true
      · simp only [hscg, ↓reduceIte, WP.spec_ok]; exact hweaken_any _
      simp only [hscg, Bool.false_eq_true, ↓reduceIte]
      cases caps.supports_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_any _
      simp only [↓reduceIte]
      step as ⟨b, _⟩; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hta_tail 2#u8 _ hdup0
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_any _
    · simp only [hcg_eq2, ↓reduceIte]; exact hta_tail cg _ hdup1
  · simp only [hcg1, Bool.false_eq_true, ↓reduceIte]
    by_cases hcg_eq2 : cg = 2#u8
    · simp only [hcg_eq2, ↓reduceIte]
      by_cases hscg : (schedule.cta_group != 2#u8) = true
      · simp only [hscg, ↓reduceIte, WP.spec_ok]; exact hweaken_any _
      simp only [hscg, Bool.false_eq_true, ↓reduceIte]
      cases caps.supports_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_any _
      simp only [↓reduceIte]
      step as ⟨b, _⟩; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hta_tail 2#u8 _ hdup2
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_any _
    · simp only [hcg_eq2, ↓reduceIte]; exact hta_tail cg _ hdup3

private theorem verify_op_product_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) (cluster_ctas : U32)
    (st : verify.VerifyWalkState) (lhs rhs acc m n k : U32) (cg : U8) :
    verify.verify_op_product schedule caps cluster_ctas st (lhs, rhs, acc) (m, n, k) cg ⦃ _ => True ⦄ := by
  have hprod_tail :
      (do
        let r ← verify.check_view_live schedule lhs st.live_tmem_cols
        let cf ← core.result.Result.Insts.CoreOpsTry.branch r
        match cf with
        | core.ops.control_flow.ControlFlow.Continue _ =>
          let r1 ← verify.check_view_live schedule rhs st.live_tmem_cols
          let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
          match cf1 with
          | core.ops.control_flow.ControlFlow.Continue _ =>
            let r2 ← verify.check_view_live schedule acc st.live_tmem_cols
            let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
            match cf2 with
            | core.ops.control_flow.ControlFlow.Continue _ =>
              if st.smem_generic_dirty = true then
                ok (core.result.Result.Err verify.VerifyFailure.MissingAsyncProxyFence)
              else ok (core.result.Result.Ok ())
            | core.ops.control_flow.ControlFlow.Break residual =>
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                Unit (core.convert.FromSame verify.VerifyFailure) residual
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              Unit (core.convert.FromSame verify.VerifyFailure) residual
        | core.ops.control_flow.ControlFlow.Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            Unit (core.convert.FromSame verify.VerifyFailure) residual) ⦃ _ => True ⦄ := by
    step as ⟨r1, _⟩; cases r1 with
    | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok _ =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      step as ⟨r2, _⟩; cases r2 with
      | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | Ok _ =>
        simp only [bind_ok]
        step as ⟨r3, _⟩; cases r3 with
        | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok _ =>
          simp only [bind_ok]
          cases st.smem_generic_dirty <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  have hprod_cg2 : ∀ (cg_arg : U8),
      (if cg_arg = 2#u8 then
         if st.masked_depth > 0#u32 then
           ok (core.result.Result.Err verify.VerifyFailure.CollectiveOpInsideMaskedRegion)
         else do
           let r ← verify.check_view_live schedule lhs st.live_tmem_cols
           let cf ← core.result.Result.Insts.CoreOpsTry.branch r
           match cf with
           | core.ops.control_flow.ControlFlow.Continue _ =>
             let r1 ← verify.check_view_live schedule rhs st.live_tmem_cols
             let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
             match cf1 with
             | core.ops.control_flow.ControlFlow.Continue _ =>
               let r2 ← verify.check_view_live schedule acc st.live_tmem_cols
               let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
               match cf2 with
               | core.ops.control_flow.ControlFlow.Continue _ =>
                 if st.smem_generic_dirty = true then
                   ok (core.result.Result.Err verify.VerifyFailure.MissingAsyncProxyFence)
                 else ok (core.result.Result.Ok ())
               | core.ops.control_flow.ControlFlow.Break residual =>
                 core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                   Unit (core.convert.FromSame verify.VerifyFailure) residual
             | core.ops.control_flow.ControlFlow.Break residual =>
               core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                 Unit (core.convert.FromSame verify.VerifyFailure) residual
           | core.ops.control_flow.ControlFlow.Break residual =>
             core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
               Unit (core.convert.FromSame verify.VerifyFailure) residual
       else do
         let r ← verify.check_view_live schedule lhs st.live_tmem_cols
         let cf ← core.result.Result.Insts.CoreOpsTry.branch r
         match cf with
         | core.ops.control_flow.ControlFlow.Continue _ =>
           let r1 ← verify.check_view_live schedule rhs st.live_tmem_cols
           let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
           match cf1 with
           | core.ops.control_flow.ControlFlow.Continue _ =>
             let r2 ← verify.check_view_live schedule acc st.live_tmem_cols
             let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
             match cf2 with
             | core.ops.control_flow.ControlFlow.Continue _ =>
               if st.smem_generic_dirty = true then
                 ok (core.result.Result.Err verify.VerifyFailure.MissingAsyncProxyFence)
               else ok (core.result.Result.Ok ())
             | core.ops.control_flow.ControlFlow.Break residual =>
               core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                 Unit (core.convert.FromSame verify.VerifyFailure) residual
           | core.ops.control_flow.ControlFlow.Break residual =>
             core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
               Unit (core.convert.FromSame verify.VerifyFailure) residual
         | core.ops.control_flow.ControlFlow.Break residual =>
           core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
             Unit (core.convert.FromSame verify.VerifyFailure) residual) ⦃ _ => True ⦄ := by
    intro cg_arg
    by_cases h2 : cg_arg = 2#u8
    · simp only [h2, ↓reduceIte]
      by_cases hmd : st.masked_depth > 0#u32
      · simp only [hmd, ↓reduceIte, WP.spec_ok]
      · simp only [hmd, ↓reduceIte]; exact hprod_tail
    · simp only [h2, ↓reduceIte]; exact hprod_tail
  unfold verify.verify_op_product
  show (if m = 0#u32 then ok _ else _) ⦃ _ ⦄
  by_cases hm0 : m = 0#u32
  · simp only [hm0, ↓reduceIte, WP.spec_ok]
  simp only [hm0, ↓reduceIte]
  by_cases hn0 : n = 0#u32
  · simp only [hn0, ↓reduceIte, WP.spec_ok]
  simp only [hn0, ↓reduceIte]
  by_cases hk0 : k = 0#u32
  · simp only [hk0, ↓reduceIte, WP.spec_ok]
  simp only [hk0, ↓reduceIte]
  by_cases hcg1 : (cg != 1#u8) = true
  · simp only [hcg1, ↓reduceIte]
    by_cases hcg2 : (cg != 2#u8) = true
    · simp only [hcg2, ↓reduceIte, WP.spec_ok]
    simp only [hcg2, Bool.false_eq_true, ↓reduceIte]
    by_cases hcg_eq2 : cg = 2#u8
    · simp only [hcg_eq2, ↓reduceIte]
      by_cases hscg : (schedule.cta_group != 2#u8) = true
      · simp only [hscg, ↓reduceIte, WP.spec_ok]
      simp only [hscg, Bool.false_eq_true, ↓reduceIte]
      cases caps.supports_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp only [↓reduceIte]
      step as ⟨b, _⟩; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hprod_cg2 2#u8
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hcg_eq2, ↓reduceIte]; exact hprod_tail
  · simp only [hcg1, Bool.false_eq_true, ↓reduceIte]
    by_cases hcg_eq2 : cg = 2#u8
    · simp only [hcg_eq2, ↓reduceIte]
      by_cases hscg : (schedule.cta_group != 2#u8) = true
      · simp only [hscg, ↓reduceIte, WP.spec_ok]
      simp only [hscg, Bool.false_eq_true, ↓reduceIte]
      cases caps.supports_cta_group_2
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp only [↓reduceIte]
      step as ⟨b, _⟩; cases b
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact hprod_cg2 2#u8
      · simp only [↓reduceIte, WP.spec_ok]
    · simp only [hcg_eq2, ↓reduceIte]; exact hprod_tail

private theorem list_set_set_v {α : Type} (l : List α) (i : ℕ) (x y : α) :
    (l.set i x).set i y = l.set i y := by
  apply List.ext_getElem
  · simp
  · intro j hj1 hj2
    by_cases hji : j = i
    · subst hji; simp
    · simp [Ne.symm hji]

set_option maxHeartbeats 800000 in
private theorem verify_op_barrier_arrive_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (oi : Usize) (st : verify.VerifyWalkState)
    (barrier role slot : U32) (scope : ir.Scope) (tx_bytes : U64) (masked_drain : Bool)
    (hvb : ValidBarriers schedule) (hvr : ValidRings schedule)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_op_barrier_arrive schedule st (barrier, role, slot) scope tx_bytes masked_drain ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () →
        BarrierSlotBounds schedule p.2 ∧
        OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierArrive barrier role scope slot tx_bytes masked_drain)) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hbi_len0 : st.barrier_inited.length = schedule.barriers.length := hbi_len.1
  have hba_len : st.barrier_arrivals.length = schedule.barriers.length := hbi_len.2.1
  have hbe_len : st.barrier_expected_tx.length = schedule.barriers.length := hbi_len.2.2.1
  have hbc_len : st.barrier_credited_tx.length = schedule.barriers.length := hbi_len.2.2.2.1
  have hbe_len' : st.barrier_expected_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbe_len
  have hbc_len' : st.barrier_credited_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbc_len
  have hrings_len' : schedule.rings.val.length = schedule.rings.length := rfl
  have hbp_len : st.barrier_phase.length = schedule.barriers.length := hbi_len.2.2.2.2
  have hbi_len' : st.barrier_inited.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbi_len0
  have hba_len' : st.barrier_arrivals.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hba_len
  have hbe_len' : st.barrier_expected_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbe_len
  have hrs_len' : st.ring_states.val.length = schedule.rings.length := by simpa [alloc.vec.Vec.length] using hrs_len
  have hweaken : WalkInv schedule caps (oi.val + 1) st :=
    ⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩
  have hweaken_err : ∀ e : verify.VerifyFailure,
      WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
        BarrierSlotBounds schedule st ∧
        OpBarrierStep schedule st st (ir.ScheduleOp.BarrierArrive barrier role scope slot tx_bytes masked_drain)) :=
    fun _ => ⟨hweaken, fun h => by cases h⟩
  unfold verify.verify_op_barrier_arrive
  dsimp only
  step as ⟨o1, ho1⟩; cases o1 with
  | none => simp only [WP.spec_ok]; exact hweaken_err _
  | some bi =>
    obtain ⟨hbilt, hbi_id⟩ := ho1
    have hbi_ba : bi.val < st.barrier_arrivals.length := by omega
    have hbi_be : bi.val < st.barrier_expected_tx.length := by omega
    step as ⟨b1, hb1⟩
    have hb1_eq : b1 = st.barrier_inited.val[bi.val]! := by rw [hb1, getElem!_pos st.barrier_inited.val bi.val (by omega)]
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
    · simp only [↓reduceIte]
      step as ⟨bs, hbs⟩
      have hbs_eq : bs = schedule.barriers.val[bi.val]! := by rw [hbs, getElem!_pos schedule.barriers.val bi.val hbilt]
      step as ⟨ne_sc, hne_sc⟩; cases ne_sc
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hscope_eq : scope = bs.scope := hne_sc.mp rfl
        have h_dispatch : (tx_bytes.val > 0 → bs.track_tx_bytes = true) →
            (do
              let o1 ← verify.find_ring_for_barrier schedule barrier
              match o1 with
              | none =>
                if slot != 0#u32 then ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                else
                  let i ← st.barrier_arrivals.index_usize bi
                  if i >= bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                  else
                    let o2 ← lift (U32.checked_add i 1#u32)
                    match o2 with
                    | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                    | some next_arr =>
                      let i1 ← st.barrier_expected_tx.index_usize bi
                      let o3 ← lift (U64.checked_add i1 tx_bytes)
                      match o3 with
                      | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                      | some next_tx =>
                        let (_, index_mut_back) ← st.barrier_arrivals.index_mut_usize bi
                        let (_, index_mut_back1) ← st.barrier_expected_tx.index_mut_usize bi
                        ok (core.result.Result.Ok (),
                          { st with barrier_arrivals := index_mut_back next_arr, barrier_expected_tx := index_mut_back1 next_tx })
              | some p =>
                let (ri, b2) := p
                if b2 then
                  let rs ← schedule.rings.index_usize ri
                  if role != rs.producer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                  else
                    let rs1 ← st.ring_states.index_usize ri
                    if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                    else
                      let si ← lift (UScalar.cast .Usize slot)
                      let i ← rs1.slot_owner.index_usize si
                      if i != 1#u8 then ok (core.result.Result.Err (verify.VerifyFailure.RingCopyWithoutProducerAcquire rs.id), st)
                      else
                        let i1 ← rs1.slot_full_arrivals.index_usize si
                        if i1 >= bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          let i2 ← rs1.slot_full_arrivals.index_usize si
                          let o2 ← lift (U32.checked_add i2 1#u32)
                          match o2 with
                          | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                          | some next_arr =>
                            let i3 ← rs1.slot_full_expected_tx.index_usize si
                            let o3 ← lift (U64.checked_add i3 tx_bytes)
                            match o3 with
                            | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                            | some next_tx =>
                              if next_tx > rs.bytes_per_stage then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                              else
                                let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                                let (_, index_mut_back1) ← rs2.slot_full_arrivals.index_mut_usize si
                                let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_full_arrivals := index_mut_back1 next_arr }).index_mut_usize ri
                                let (_, index_mut_back3) ← rs3.slot_full_expected_tx.index_mut_usize si
                                ok (core.result.Result.Ok (),
                                  { st with ring_states := index_mut_back2 { rs3 with slot_full_expected_tx := index_mut_back3 next_tx } })
                else
                  let rs ← schedule.rings.index_usize ri
                  if role != rs.consumer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                  else
                    if tx_bytes > 0#u64 then ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                    else
                      let rs1 ← st.ring_states.index_usize ri
                      if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                      else
                        let si ← lift (UScalar.cast .Usize slot)
                        let i ← rs1.slot_owner.index_usize si
                        if i != 0#u8 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          let b3 ← rs1.slot_filled.index_usize si
                          if b3 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                          else
                            let b4 ← rs1.slot_empty_waited.index_usize si
                            if b4 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                            else
                              let i1 ← rs1.slot_empty_arrivals.index_usize si
                              if i1 >= bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                              else
                                let i2 ← rs1.slot_empty_arrivals.index_usize si
                                let o2 ← lift (U32.checked_add i2 1#u32)
                                match o2 with
                                | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                                | some next_arr =>
                                  let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                                  let (_, index_mut_back1) ← rs2.slot_empty_arrivals.index_mut_usize si
                                  ok (core.result.Result.Ok (),
                                    { st with ring_states := index_mut_back { rs2 with slot_empty_arrivals := index_mut_back1 next_arr } })) ⦃ p =>
              WalkInv schedule caps (oi.val + 1) p.2 ∧
              (p.1 = core.result.Result.Ok () →
                BarrierSlotBounds schedule p.2 ∧
                OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierArrive barrier role scope slot tx_bytes masked_drain)) ⦄ := by
          intro htx_ok
          apply WP.spec_bind (find_ring_for_barrier_spec schedule barrier)
          intro or_bar hor_bar
          cases or_bar with
          | none =>
            by_cases hslot : slot != 0#u32
            · simp only [hslot, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
            · simp only [hslot, Bool.false_eq_true, ↓reduceIte]
              step as ⟨cur_a, _⟩
              by_cases hge : cur_a ≥ bs.expected_arrivals
              · simp only [hge, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [hge, ↓reduceIte, lift, bind_ok]
                have hlt_a : cur_a.val < bs.expected_arrivals.val := u32_lt_of_not_ge hge
                cases hadd_a : U32.checked_add cur_a 1#u32 with
                | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_err _
                | some next_arr =>
                  dsimp only
                  have hna_val : next_arr.val = cur_a.val + 1 := u32_checked_add_some_v hadd_a
                  step as ⟨cur_tx, _⟩
                  cases hadd_tx : U64.checked_add cur_tx tx_bytes with
                  | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_err _
                  | some next_tx =>
                    dsimp only
                    step as ⟨_, back_a, _, hback_a⟩
                    step as ⟨_, back_e, _, hback_e⟩
                    dsimp only [WalkInv, BarrierVecsOk]
                    refine ⟨⟨⟨hbi_len0,
                      by simp [alloc.vec.Vec.length, hback_a, alloc.vec.Vec.set_val_eq, hba_len'],
                      by simp [alloc.vec.Vec.length, hback_e, alloc.vec.Vec.set_val_eq, hbe_len'],
                      hbc_len, hbp_len⟩,
                      hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
                      le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                    dsimp only [BarrierSlotBounds, OpBarrierStep]
                    refine ⟨⟨fun k hk => ?_, hbounds.2⟩,
                      ⟨bi.val, hbilt, hbi_id, hb1_eq.symm, by rw [← hbs_eq]; exact hscope_eq,
                       by rw [← hbs_eq]; exact htx_ok,
                       fun ri hri hf => absurd hf (hor_bar ri hri).1,
                       fun ri hri he => absurd he (hor_bar ri hri).2⟩⟩
                    rw [hback_a, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                    simp only [hba_len', hk, ↓reduceIte]
                    by_cases hkb : k = bi.val
                    · subst hkb; simp only [↓reduceIte]; exact ⟨by rw [← hbs_eq]; omega, (hbounds.1 bi.val hbilt).2⟩
                    · simp only [hkb, ↓reduceIte]; exact hbounds.1 k hk
          | some p =>
            rcases p with ⟨ri, is_full⟩
            obtain ⟨hrilt, hrf, hre⟩ := hor_bar
            have hri_st : ri.val < st.ring_states.length := by omega
            cases is_full with
            | true =>
              show (do
                let rs ← schedule.rings.index_usize ri
                if role != rs.producer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                else
                  let rs1 ← st.ring_states.index_usize ri
                  if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                  else
                    let si ← lift (UScalar.cast .Usize slot)
                    let i ← rs1.slot_owner.index_usize si
                    if i != 1#u8 then ok (core.result.Result.Err (verify.VerifyFailure.RingCopyWithoutProducerAcquire rs.id), st)
                    else
                      let i1 ← rs1.slot_full_arrivals.index_usize si
                      if i1 >= bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                      else
                        let i2 ← rs1.slot_full_arrivals.index_usize si
                        let o2 ← lift (U32.checked_add i2 1#u32)
                        match o2 with
                        | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                        | some next_arr =>
                          let i3 ← rs1.slot_full_expected_tx.index_usize si
                          let o3 ← lift (U64.checked_add i3 tx_bytes)
                          match o3 with
                          | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                          | some next_tx =>
                            if next_tx > rs.bytes_per_stage then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                            else
                              let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                              let (_, index_mut_back1) ← rs2.slot_full_arrivals.index_mut_usize si
                              let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_full_arrivals := index_mut_back1 next_arr }).index_mut_usize ri
                              let (_, index_mut_back3) ← rs3.slot_full_expected_tx.index_mut_usize si
                              ok (core.result.Result.Ok (),
                                { st with ring_states := index_mut_back2 { rs3 with slot_full_expected_tx := index_mut_back3 next_tx } })) ⦃ _ ⦄
              have hfull_eq : (schedule.rings.val[ri.val]!).full_barrier = barrier := hrf rfl
              step as ⟨rs, hrs_spec⟩
              have hrs_spec_eq : rs = schedule.rings.val[ri.val]! := by rw [hrs_spec, getElem!_pos schedule.rings.val ri.val hrilt]
              by_cases hrole : role != rs.producer_role
              · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                have hrole_eq : role = rs.producer_role := by scalar_tac
                step as ⟨rs1, hrs1⟩
                have hrs1_eq : rs1 = st.ring_states.val[ri.val]! := by rw [hrs1, getElem!_pos st.ring_states.val ri.val (by omega)]
                obtain ⟨hrok, hrst⟩ := hrs_ok ri.val hri_st
                rw [← hrs1_eq] at hrok hrst
                by_cases hsg : slot ≥ rs1.stages
                · simp only [hsg, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                · simp only [hsg, ↓reduceIte, lift, bind_ok]
                  have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                  have hsi : (UScalar.cast .Usize slot).val < rs1.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hsg
                  have hsi_ow : (UScalar.cast .Usize slot).val < rs1.slot_owner.length := by rw [hrok.owner_len]; exact hsi
                  have hsi_fa : (UScalar.cast .Usize slot).val < rs1.slot_full_arrivals.length := by rw [hrok.full_arrivals_len]; exact hsi
                  have hsi_fe : (UScalar.cast .Usize slot).val < rs1.slot_full_expected_tx.length := by rw [hrok.full_expected_tx_len]; exact hsi
                  step as ⟨ow, how⟩
                  have how_eq : ow = rs1.slot_owner.val[slot.val]! := by rw [how, ← hsi_val, getElem!_pos rs1.slot_owner.val _ hsi_ow]
                  by_cases how1 : ow != 1#u8
                  · simp only [how1, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  · simp only [how1, Bool.false_eq_true, ↓reduceIte]
                    have how_val : ow.val = 1 := by scalar_tac
                    step as ⟨fa, hfa⟩
                    have hfa_eq : fa = rs1.slot_full_arrivals.val[slot.val]! := by rw [hfa, ← hsi_val, getElem!_pos rs1.slot_full_arrivals.val _ hsi_fa]
                    by_cases hge_a : fa ≥ bs.expected_arrivals
                    · simp only [hge_a, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    · simp only [hge_a, ↓reduceIte]
                      have hlt_a : fa.val < bs.expected_arrivals.val := u32_lt_of_not_ge hge_a
                      step as ⟨fa2, hfa2⟩
                      have hfa2_eq : fa2 = fa := by rw [hfa2, hfa]
                      cases hadd_a : U32.checked_add fa2 1#u32 with
                      | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_err _
                      | some next_arr =>
                        dsimp only
                        have hna_val : next_arr.val = fa.val + 1 := by rw [u32_checked_add_some_v hadd_a, hfa2_eq]; rfl
                        step as ⟨fe, hfe⟩
                        have hfe_eq : fe = rs1.slot_full_expected_tx.val[slot.val]! := by rw [hfe, ← hsi_val, getElem!_pos rs1.slot_full_expected_tx.val _ hsi_fe]
                        cases hadd_tx : U64.checked_add fe tx_bytes with
                        | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_err _
                        | some next_tx =>
                          dsimp only
                          have hnt_val : next_tx.val = fe.val + tx_bytes.val := u64_checked_add_some_v hadd_tx
                          by_cases hgt_tx : next_tx > rs.bytes_per_stage
                          · simp only [hgt_tx, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                          · simp only [hgt_tx, ↓reduceIte]
                            have hle_tx : next_tx.val ≤ rs.bytes_per_stage.val := by scalar_tac
                            step as ⟨rs2, back_r1, hrs2, hback_r1⟩
                            have hrs2_eq : rs2 = rs1 := by rw [hrs2, hrs1]
                            have hsi_fa2 : (UScalar.cast .Usize slot).val < rs2.slot_full_arrivals.length := by rw [hrs2_eq]; exact hsi_fa
                            step as ⟨_, back_fa, _, hback_fa⟩
                            have hv1_len : (back_r1 { rs2 with slot_full_arrivals := back_fa next_arr }).length = schedule.rings.length := by
                              simp [alloc.vec.Vec.length, hback_r1, alloc.vec.Vec.set_val_eq, hrs_len']
                            step as ⟨rs3, back_r2, hrs3, hback_r2⟩
                            have hrs3_eq : rs3 = { rs2 with slot_full_arrivals := back_fa next_arr } := by
                              rw [hrs3]; exact vec_back_getElem_self_v st.ring_states back_r1 ri _ hback_r1 hri_st _
                            have hsi_fe3 : (UScalar.cast .Usize slot).val < rs3.slot_full_expected_tx.length := by
                              simp only [hrs3_eq, hrs2_eq]; exact hsi_fe
                            step as ⟨_, back_fe, _, hback_fe⟩
                            let rs_fin : verify.RingState :=
                              { rs2 with slot_full_arrivals := back_fa next_arr, slot_full_expected_tx := back_fe next_tx }
                            have hv3_eq : (back_r2 { rs3 with slot_full_expected_tx := back_fe next_tx }).val =
                                st.ring_states.val.set ri.val rs_fin := by
                              rw [hback_r2, alloc.vec.Vec.set_val_eq, hback_r1, alloc.vec.Vec.set_val_eq, list_set_set_v, hrs3_eq]
                            have hrok_fin : RingStateOk rs_fin := by
                              dsimp only [rs_fin]; rw [hrs2_eq]
                              exact { hrok with
                                full_arrivals_len := by simp [alloc.vec.Vec.length, hback_fa, alloc.vec.Vec.set_val_eq, show rs2.slot_full_arrivals.val.length = rs1.stages.val by rw [hrs2_eq]; simpa [alloc.vec.Vec.length] using hrok.full_arrivals_len],
                                full_expected_tx_len := by simp [alloc.vec.Vec.length, hback_fe, alloc.vec.Vec.set_val_eq, show rs3.slot_full_expected_tx.val.length = rs1.stages.val by simp only [hrs3_eq, hrs2_eq]; simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len] }
                            have hslot_lt_r : slot.val < (schedule.rings.val[ri.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hsg
                            dsimp only [WalkInv]
                            refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hv3_eq, hrs_len'], ?_, hpeak,
                              by omega, by omega, by omega, by omega,
                              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                            · intro k hk; rw [hv3_eq, list_get!_set_v]
                              split_ifs with h1 h2
                              · subst h2; exact ⟨hrok_fin, by dsimp [rs_fin]; rw [hrs2_eq]; exact hrst⟩
                              · exact hrs_ok k (by simp [alloc.vec.Vec.length, hv3_eq, hrs_len'] at hk; omega)
                              · simp [alloc.vec.Vec.length, hv3_eq] at hk; omega
                            · dsimp only [BarrierSlotBounds, OpBarrierStep]
                              refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                                ⟨bi.val, hbilt, hbi_id, hb1_eq.symm, by rw [← hbs_eq]; exact hscope_eq,
                                 by rw [← hbs_eq]; exact htx_ok, fun rk hrk hfk => ?_, fun rk hrk hek => ?_⟩⟩
                              · rw [hv3_eq, list_get!_set_v]
                                split_ifs with h1 h2
                                · subst h2
                                  have hprev := hbounds.2 ri.val hk s hs
                                  rw [← hrs1_eq] at hprev
                                  dsimp [rs_fin]; rw [hrs2_eq]
                                  refine ⟨hprev.1, hprev.2.1, hprev.2.2.1, hprev.2.2.2.1, ?_, hprev.2.2.2.2.2.1, ?_, hprev.2.2.2.2.2.2.2⟩
                                  · rw [hback_fe, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                                    simp only [hrs3_eq, hrs2_eq]
                                    split_ifs with hs1 hs2
                                    · subst hs2; rw [← hrs_spec_eq]; exact hle_tx
                                    · exact hprev.2.2.2.2.1
                                    · have : rs1.slot_full_expected_tx.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                        rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len
                                      omega
                                  · intro fbi hfbi hfid
                                    have hfbi_eq : fbi = bi.val := valid_barriers_unique hvb hfbi hbilt (by rw [hfid, hfull_eq, hbi_id])
                                    subst hfbi_eq
                                    rw [hback_fa, hback_fe, alloc.vec.Vec.set_val_eq, alloc.vec.Vec.set_val_eq, list_get!_set_v, list_get!_set_v, hsi_val]
                                    simp only [hrs3_eq, hrs2_eq]
                                    have hlen_fa : rs1.slot_full_arrivals.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                      rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.full_arrivals_len
                                    have hlen_fe : rs1.slot_full_expected_tx.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                      rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len
                                    simp only [hlen_fa, hlen_fe, hs, ↓reduceIte]
                                    by_cases hss : s = slot.val
                                    · subst hss; simp only [↓reduceIte]
                                      exact ⟨by rw [← hbs_eq]; omega, fun htr => by
                                        have := (hprev.2.2.2.2.2.2.1 bi.val hfbi hfid).2 htr
                                        rw [← hfe_eq] at this; omega⟩
                                    · simp only [hss, ↓reduceIte]
                                      exact hprev.2.2.2.2.2.2.1 bi.val hfbi hfid
                                · exact hbounds.2 k hk s hs
                                · omega
                              · have hrk_eq : rk = ri.val := valid_rings_full_unique hvr hrk hrilt (by rw [hfk, hfull_eq])
                                subst hrk_eq
                                have hrs_fin_at : (back_r2 { rs3 with slot_full_expected_tx := back_fe next_tx }).val[ri.val]! = rs_fin := by
                                  rw [hv3_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                                rw [hrs_fin_at, ← hrs1_eq]
                                refine ⟨by rw [← hrs_spec_eq]; exact hrole_eq, hslot_lt_r, by rw [← how_eq]; exact how_val,
                                  by rw [← hfa_eq, ← hbs_eq]; exact hlt_a, ?_, ?_, ?_⟩
                                · dsimp [rs_fin]; rw [hback_fa, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]
                                  have hlen_fa : rs1.slot_full_arrivals.val.length = rs1.stages.val := by simpa [alloc.vec.Vec.length] using hrok.full_arrivals_len
                                  simp only [hlen_fa, u32_lt_of_not_ge hsg, ↓reduceIte, hna_val, hfa_eq]
                                · dsimp [rs_fin]; rw [hback_fe, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                                  simp only [hrs3_eq, hrs2_eq]
                                  have hlen_fe : rs1.slot_full_expected_tx.val.length = rs1.stages.val := by simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len
                                  simp only [hlen_fe, u32_lt_of_not_ge hsg, ↓reduceIte, hnt_val, hfe_eq]
                                · dsimp [rs_fin]; rw [hback_fe, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                                  simp only [hrs3_eq, hrs2_eq]
                                  have hlen_fe : rs1.slot_full_expected_tx.val.length = rs1.stages.val := by simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len
                                  simp only [hlen_fe, u32_lt_of_not_ge hsg, ↓reduceIte]; rw [← hrs_spec_eq]; exact hle_tx
                              · exfalso; exact valid_rings_full_ne_empty hvr hrilt hrk (by rw [hfull_eq, hek])
            | false =>
              show (do
                let rs ← schedule.rings.index_usize ri
                if role != rs.consumer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                else
                  if tx_bytes > 0#u64 then ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                  else
                    let rs1 ← st.ring_states.index_usize ri
                    if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                    else
                      let si ← lift (UScalar.cast .Usize slot)
                      let i ← rs1.slot_owner.index_usize si
                      if i != 0#u8 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                      else
                        let b3 ← rs1.slot_filled.index_usize si
                        if b3 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          let b4 ← rs1.slot_empty_waited.index_usize si
                          if b4 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                          else
                            let i1 ← rs1.slot_empty_arrivals.index_usize si
                            if i1 >= bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                            else
                              let i2 ← rs1.slot_empty_arrivals.index_usize si
                              let o2 ← lift (U32.checked_add i2 1#u32)
                              match o2 with
                              | none => ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                              | some next_arr =>
                                let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                                let (_, index_mut_back1) ← rs2.slot_empty_arrivals.index_mut_usize si
                                ok (core.result.Result.Ok (),
                                  { st with ring_states := index_mut_back { rs2 with slot_empty_arrivals := index_mut_back1 next_arr } })) ⦃ _ ⦄
              have hempty_eq : (schedule.rings.val[ri.val]!).empty_barrier = barrier := hre rfl
              step as ⟨rs, hrs_spec⟩
              have hrs_spec_eq : rs = schedule.rings.val[ri.val]! := by rw [hrs_spec, getElem!_pos schedule.rings.val ri.val hrilt]
              by_cases hrole : role != rs.consumer_role
              · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                have hrole_eq : role = rs.consumer_role := by scalar_tac
                by_cases htx0 : tx_bytes > 0#u64
                · simp only [htx0, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                · simp only [htx0, ↓reduceIte]
                  have htx_zero : tx_bytes.val = 0 := by scalar_tac
                  step as ⟨rs1, hrs1⟩
                  have hrs1_eq : rs1 = st.ring_states.val[ri.val]! := by rw [hrs1, getElem!_pos st.ring_states.val ri.val (by omega)]
                  obtain ⟨hrok, hrst⟩ := hrs_ok ri.val hri_st
                  rw [← hrs1_eq] at hrok hrst
                  by_cases hsg : slot ≥ rs1.stages
                  · simp only [hsg, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  · simp only [hsg, ↓reduceIte, lift, bind_ok]
                    have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                    have hsi : (UScalar.cast .Usize slot).val < rs1.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hsg
                    have hsi_ow : (UScalar.cast .Usize slot).val < rs1.slot_owner.length := by rw [hrok.owner_len]; exact hsi
                    have hsi_fl : (UScalar.cast .Usize slot).val < rs1.slot_filled.length := by rw [hrok.filled_len]; exact hsi
                    have hsi_ew : (UScalar.cast .Usize slot).val < rs1.slot_empty_waited.length := by rw [hrok.empty_waited_len]; exact hsi
                    have hsi_ea : (UScalar.cast .Usize slot).val < rs1.slot_empty_arrivals.length := by rw [hrok.empty_arrivals_len]; exact hsi
                    step as ⟨ow, how⟩
                    have how_eq : ow = rs1.slot_owner.val[slot.val]! := by rw [how, ← hsi_val, getElem!_pos rs1.slot_owner.val _ hsi_ow]
                    by_cases how0 : ow != 0#u8
                    · simp only [how0, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    simp only [how0, Bool.false_eq_true, ↓reduceIte]
                    have how_zero : ow.val = 0 := by scalar_tac
                    step as ⟨fl, hfl⟩
                    have hfl_eq : fl = rs1.slot_filled.val[slot.val]! := by rw [hfl, ← hsi_val, getElem!_pos rs1.slot_filled.val _ hsi_fl]
                    by_cases hfl_t : fl = true
                    · simp only [hfl_t, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    have hfl_f : fl = false := by cases fl with | false => rfl | true => exact False.elim (hfl_t rfl)
                    simp only [hfl_f, Bool.false_eq_true, ↓reduceIte]
                    step as ⟨ew, hew⟩
                    have hew_eq : ew = rs1.slot_empty_waited.val[slot.val]! := by rw [hew, ← hsi_val, getElem!_pos rs1.slot_empty_waited.val _ hsi_ew]
                    cases ew
                    · simp only [Bool.false_eq_true, ↓reduceIte]
                      step as ⟨ea, hea⟩
                      have hea_eq : ea = rs1.slot_empty_arrivals.val[slot.val]! := by rw [hea, ← hsi_val, getElem!_pos rs1.slot_empty_arrivals.val _ hsi_ea]
                      by_cases hge_a : ea ≥ bs.expected_arrivals
                      · simp only [hge_a, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                      · simp only [hge_a, ↓reduceIte]
                        have hlt_a : ea.val < bs.expected_arrivals.val := u32_lt_of_not_ge hge_a
                        step as ⟨ea2, hea2⟩
                        have hea2_eq : ea2 = ea := by rw [hea2, hea]
                        cases hadd_a : U32.checked_add ea2 1#u32 with
                        | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_err _
                        | some next_arr =>
                          dsimp only
                          have hna_val : next_arr.val = ea.val + 1 := by rw [u32_checked_add_some_v hadd_a, hea2_eq]; rfl
                          step as ⟨rs2, back_r1, hrs2, hback_r1⟩
                          have hrs2_eq : rs2 = rs1 := by rw [hrs2, hrs1]
                          have hsi_ea2 : (UScalar.cast .Usize slot).val < rs2.slot_empty_arrivals.length := by rw [hrs2_eq]; exact hsi_ea
                          step as ⟨_, back_ea, _, hback_ea⟩
                          let rs_fin : verify.RingState := { rs2 with slot_empty_arrivals := back_ea next_arr }
                          have hrok_fin : RingStateOk rs_fin := by
                            dsimp only [rs_fin]; rw [hrs2_eq]
                            exact { hrok with
                              empty_arrivals_len := by simp [alloc.vec.Vec.length, hback_ea, alloc.vec.Vec.set_val_eq, show rs2.slot_empty_arrivals.val.length = rs1.stages.val by rw [hrs2_eq]; simpa [alloc.vec.Vec.length] using hrok.empty_arrivals_len] }
                          have hslot_lt_r : slot.val < (schedule.rings.val[ri.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hsg
                          dsimp only [WalkInv]
                          refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r1, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                            by omega, by omega, by omega, by omega,
                            le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                          · intro k hk; rw [hback_r1, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                            split_ifs with h1 h2
                            · subst h2; exact ⟨hrok_fin, by dsimp [rs_fin]; rw [hrs2_eq]; exact hrst⟩
                            · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r1, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                            · simp [alloc.vec.Vec.length, hback_r1, alloc.vec.Vec.set_val_eq] at hk; omega
                          · dsimp only [BarrierSlotBounds, OpBarrierStep]
                            refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                              ⟨bi.val, hbilt, hbi_id, hb1_eq.symm, by rw [← hbs_eq]; exact hscope_eq,
                               by rw [← hbs_eq]; exact htx_ok, fun rk hrk hfk => ?_, fun rk hrk hek => ?_⟩⟩
                            · rw [hback_r1, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                              split_ifs with h1 h2
                              · subst h2
                                have hprev := hbounds.2 ri.val hk s hs
                                rw [← hrs1_eq] at hprev
                                dsimp [rs_fin]; rw [hrs2_eq]
                                refine ⟨hprev.1, hprev.2.1, hprev.2.2.1, hprev.2.2.2.1, hprev.2.2.2.2.1,
                                  hprev.2.2.2.2.2.1, hprev.2.2.2.2.2.2.1, fun ebi hebi heid => ?_⟩
                                have hebi_eq : ebi = bi.val := valid_barriers_unique hvb hebi hbilt (by rw [heid, hempty_eq, hbi_id])
                                subst hebi_eq
                                rw [hback_ea, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]
                                split_ifs with hs1 hs2
                                · subst hs2; rw [← hbs_eq]; omega
                                · exact hprev.2.2.2.2.2.2.2 bi.val hebi heid
                                · have : rs1.slot_empty_arrivals.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                    rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.empty_arrivals_len
                                  omega
                              · exact hbounds.2 k hk s hs
                              · omega
                            · exfalso; exact valid_rings_full_ne_empty hvr hrk hrilt (by rw [hfk, hempty_eq])
                            · have hrk_eq : rk = ri.val := valid_rings_empty_unique hvr hrk hrilt (by rw [hek, hempty_eq])
                              subst hrk_eq
                              have hrs_fin_at : (back_r1 rs_fin).val[ri.val]! = rs_fin := by
                                rw [hback_r1, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                              rw [hrs_fin_at, ← hrs1_eq]
                              refine ⟨by rw [← hrs_spec_eq]; exact hrole_eq, htx_zero, hslot_lt_r,
                                by rw [← how_eq]; exact how_zero, by rw [← hfl_eq]; exact hfl_f, hew_eq.symm,
                                by rw [← hea_eq, ← hbs_eq]; exact hlt_a, ?_⟩
                              dsimp [rs_fin]; rw [hback_ea, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]
                              have hlen_ea : rs1.slot_empty_arrivals.val.length = rs1.stages.val := by simpa [alloc.vec.Vec.length] using hrok.empty_arrivals_len
                              simp only [hlen_ea, u32_lt_of_not_ge hsg, ↓reduceIte, hna_val, hea_eq]
                    · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _
        by_cases htx : tx_bytes > 0#u64
        · rw [ite_pos_v htx]
          cases htr : bs.track_tx_bytes
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
          · simp only [↓reduceIte]
            by_cases hmd : st.masked_depth > 0#u32
            · simp only [hmd, ↓reduceIte]
              cases masked_drain
              · simp only [Bool.false_eq_true, ↓reduceIte]
                step as ⟨ic⟩; cases ic
                · simp only [Bool.false_eq_true, ↓reduceIte]; exact h_dispatch (fun _ => htr)
                · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [↓reduceIte]; exact h_dispatch (fun _ => htr)
            · simp only [hmd, ↓reduceIte]; exact h_dispatch (fun _ => htr)
        · rw [ite_neg_v htx]
          have htx0 : tx_bytes.val > 0 → bs.track_tx_bytes = true := fun h => absurd (by scalar_tac) htx
          by_cases hmd : st.masked_depth > 0#u32
          · simp only [hmd, ↓reduceIte]
            cases masked_drain
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨ic⟩; cases ic
              · simp only [Bool.false_eq_true, ↓reduceIte]; exact h_dispatch htx0
              · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _
            · simp only [↓reduceIte]; exact h_dispatch htx0
          · simp only [hmd, ↓reduceIte]; exact h_dispatch htx0
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _

set_option maxHeartbeats 800000 in
private theorem verify_op_barrier_wait_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (oi : Usize) (st : verify.VerifyWalkState)
    (barrier role : U32) (scope : ir.Scope) (slot : U32) (phase : U8)
    (_hvb : ValidBarriers schedule) (hvr : ValidRings schedule)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_op_barrier_wait schedule st barrier role scope slot phase ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () →
        BarrierSlotBounds schedule p.2 ∧
        OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hbi_len0 : st.barrier_inited.length = schedule.barriers.length := hbi_len.1
  have hba_len : st.barrier_arrivals.length = schedule.barriers.length := hbi_len.2.1
  have hbe_len : st.barrier_expected_tx.length = schedule.barriers.length := hbi_len.2.2.1
  have hbc_len : st.barrier_credited_tx.length = schedule.barriers.length := hbi_len.2.2.2.1
  have hbe_len' : st.barrier_expected_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbe_len
  have hbc_len' : st.barrier_credited_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbc_len
  have hrings_len' : schedule.rings.val.length = schedule.rings.length := rfl
  have hbp_len : st.barrier_phase.length = schedule.barriers.length := hbi_len.2.2.2.2
  have hbi_len' : st.barrier_inited.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbi_len0
  have hba_len' : st.barrier_arrivals.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hba_len
  have hbe_len' : st.barrier_expected_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbe_len
  have hbc_len' : st.barrier_credited_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbc_len
  have hbp_len' : st.barrier_phase.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbp_len
  have hrs_len' : st.ring_states.val.length = schedule.rings.length := by simpa [alloc.vec.Vec.length] using hrs_len
  have hweaken : WalkInv schedule caps (oi.val + 1) st :=
    ⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩
  have hweaken_err : ∀ e : verify.VerifyFailure,
      WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
        BarrierSlotBounds schedule st ∧
        OpBarrierStep schedule st st (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) :=
    fun _ => ⟨hweaken, fun h => by cases h⟩
  have h_role_gate : ∀ (rest : Result ((core.result.Result Unit verify.VerifyFailure) × verify.VerifyWalkState)),
      (rest ⦃ p =>
        WalkInv schedule caps (oi.val + 1) p.2 ∧
        (p.1 = core.result.Result.Ok () →
          BarrierSlotBounds schedule p.2 ∧
          OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) ⦄) →
      ((do
        let b ← alloc.vec.Vec.is_empty schedule.roles
        if b then rest
        else
          let o ← verify.find_role_index schedule role
          let b1 := core.option.Option.is_none o
          if b1 then ok (core.result.Result.Err (verify.VerifyFailure.UnknownRole role), st)
          else rest) ⦃ p =>
        WalkInv schedule caps (oi.val + 1) p.2 ∧
        (p.1 = core.result.Result.Ok () →
          BarrierSlotBounds schedule p.2 ∧
          OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) ⦄) := by
    intro rest hrest
    step with alloc.vec.Vec.is_empty.spec as ⟨b_emp, _⟩
    cases b_emp
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_bind (find_role_index_spec schedule role)
      intro o_role _
      cases o_role with
      | none => simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
      | some _ => simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]; exact hrest
    · simp only [↓reduceIte]; exact hrest
  unfold verify.verify_op_barrier_wait
  apply h_role_gate
  step as ⟨o1, ho1⟩; cases o1 with
  | none => simp only [WP.spec_ok]; exact hweaken_err _
  | some bi =>
    obtain ⟨hbilt, hbi_id⟩ := ho1
    have hbi_ba : bi.val < st.barrier_arrivals.length := by omega
    have hbi_be : bi.val < st.barrier_expected_tx.length := by omega
    have hbi_bc : bi.val < st.barrier_credited_tx.length := by omega
    have hbi_bp : bi.val < st.barrier_phase.length := by omega
    step as ⟨b1, hb1⟩
    have hb1_eq : b1 = st.barrier_inited.val[bi.val]! := by rw [hb1, getElem!_pos st.barrier_inited.val bi.val (by omega)]
    cases b1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
    · simp only [↓reduceIte]
      step as ⟨bs, hbs⟩
      have hbs_eq : bs = schedule.barriers.val[bi.val]! := by rw [hbs, getElem!_pos schedule.barriers.val bi.val hbilt]
      step as ⟨ne_sc, hne_sc⟩; cases ne_sc
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hscope_eq : scope = bs.scope := hne_sc.mp rfl
        by_cases hp : phase > 1#u8
        · simp only [hp, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
        · simp only [hp, ↓reduceIte]
          have hph_le : phase.val ≤ 1 := by scalar_tac
          have h_standalone_commit :
              (∀ j < schedule.rings.length,
                (schedule.rings.val[j]!).full_barrier ≠ barrier ∧ (schedule.rings.val[j]!).empty_barrier ≠ barrier) →
              (do
                let (i4, index_mut_back) ← st.barrier_phase.index_mut_usize bi
                let i5 ← lift (i4 ^^^ 1#u8)
                let (_, index_mut_back1) ← st.barrier_arrivals.index_mut_usize bi
                let (_, index_mut_back2) ← st.barrier_expected_tx.index_mut_usize bi
                let (_, index_mut_back3) ← st.barrier_credited_tx.index_mut_usize bi
                ok ((core.result.Result.Ok () : core.result.Result Unit verify.VerifyFailure),
                  { st with
                    barrier_arrivals := index_mut_back1 0#u32,
                    barrier_expected_tx := index_mut_back2 0#u64,
                    barrier_credited_tx := index_mut_back3 0#u64,
                    barrier_phase := index_mut_back i5 })) ⦃ p =>
                WalkInv schedule caps (oi.val + 1) p.2 ∧
                (p.1 = core.result.Result.Ok () →
                  BarrierSlotBounds schedule p.2 ∧
                  OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) ⦄ := by
            intro hno_ring
            step as ⟨ph0, back_p, hph0, hback_p⟩
            have hph0_le : ph0.val ≤ 1 := by
              rw [hph0, ← getElem!_pos st.barrier_phase.val bi.val (by omega)]
              exact (hbounds.1 bi.val hbilt).2
            simp only [lift, bind_ok]
            step as ⟨_, back_a, _, hback_a⟩
            step as ⟨_, back_e, _, hback_e⟩
            step as ⟨_, back_c, _, hback_c⟩
            dsimp only [WalkInv, BarrierVecsOk]
            refine ⟨⟨⟨hbi_len0,
              by simp [alloc.vec.Vec.length, hback_a, alloc.vec.Vec.set_val_eq, hba_len'],
              by simp [alloc.vec.Vec.length, hback_e, alloc.vec.Vec.set_val_eq, hbe_len'],
              by simp [alloc.vec.Vec.length, hback_c, alloc.vec.Vec.set_val_eq, hbc_len'],
              by simp [alloc.vec.Vec.length, hback_p, alloc.vec.Vec.set_val_eq, hbp_len']⟩,
              hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
            dsimp only [BarrierSlotBounds, OpBarrierStep]
            refine ⟨⟨fun k hk => ?_, hbounds.2⟩,
              ⟨bi.val, hbilt, hbi_id, hb1_eq.symm, by rw [← hbs_eq]; exact hscope_eq, hph_le,
               fun rk hrk hfk => absurd hfk (hno_ring rk hrk).1,
               fun rk hrk hek => absurd hek (hno_ring rk hrk).2⟩⟩
            rw [hback_a, hback_p, alloc.vec.Vec.set_val_eq, alloc.vec.Vec.set_val_eq, list_get!_set_v, list_get!_set_v]
            simp only [hba_len', hbp_len', hk, ↓reduceIte]
            by_cases hkb : k = bi.val
            · subst hkb; simp only [↓reduceIte]; exact ⟨Nat.zero_le _, u8_xor_one_le_one hph0_le⟩
            · simp only [hkb, ↓reduceIte]; exact hbounds.1 k hk
          have h_dispatch :
              (do
                let o1 ← verify.find_ring_for_barrier schedule barrier
                match o1 with
                | none =>
                  if slot != 0#u32 then ok (core.result.Result.Err (verify.VerifyFailure.InvalidBarrierConfig barrier), st)
                  else
                    let i ← st.barrier_phase.index_usize bi
                    if phase != i then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                    else
                      let i1 ← st.barrier_arrivals.index_usize bi
                      if i1 != bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                      else
                        if bs.track_tx_bytes then
                          let i2 ← st.barrier_credited_tx.index_usize bi
                          let i3 ← st.barrier_expected_tx.index_usize bi
                          if i2 != i3 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                          else
                            let (i4, index_mut_back) ← st.barrier_phase.index_mut_usize bi
                            let i5 ← lift (i4 ^^^ 1#u8)
                            let (_, index_mut_back1) ← st.barrier_arrivals.index_mut_usize bi
                            let (_, index_mut_back2) ← st.barrier_expected_tx.index_mut_usize bi
                            let (_, index_mut_back3) ← st.barrier_credited_tx.index_mut_usize bi
                            ok (core.result.Result.Ok (),
                              { st with
                                barrier_arrivals := index_mut_back1 0#u32,
                                barrier_expected_tx := index_mut_back2 0#u64,
                                barrier_credited_tx := index_mut_back3 0#u64,
                                barrier_phase := index_mut_back i5 })
                        else
                          let (i2, index_mut_back) ← st.barrier_phase.index_mut_usize bi
                          let i3 ← lift (i2 ^^^ 1#u8)
                          let (_, index_mut_back1) ← st.barrier_arrivals.index_mut_usize bi
                          let (_, index_mut_back2) ← st.barrier_expected_tx.index_mut_usize bi
                          let (_, index_mut_back3) ← st.barrier_credited_tx.index_mut_usize bi
                          ok (core.result.Result.Ok (),
                            { st with
                              barrier_arrivals := index_mut_back1 0#u32,
                              barrier_expected_tx := index_mut_back2 0#u64,
                              barrier_credited_tx := index_mut_back3 0#u64,
                              barrier_phase := index_mut_back i3 })
                | some p =>
                  let (ri, b3) := p
                  if b3 then
                    let rs ← schedule.rings.index_usize ri
                    if role != rs.consumer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                    else
                      let rs1 ← st.ring_states.index_usize ri
                      if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                      else
                        let si ← lift (UScalar.cast .Usize slot)
                        let i ← rs1.slot_full_phase.index_usize si
                        if phase != i then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          let i1 ← rs1.slot_full_arrivals.index_usize si
                          if i1 != bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                          else
                            if bs.track_tx_bytes then
                              let i2 ← rs1.slot_tx_bytes.index_usize si
                              let i3 ← rs1.slot_full_expected_tx.index_usize si
                              if i2 != i3 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                              else
                                let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                                let (i4, index_mut_back1) ← rs2.slot_full_phase.index_mut_usize si
                                let i5 ← lift (i4 ^^^ 1#u8)
                                let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_full_phase := index_mut_back1 i5 }).index_mut_usize ri
                                let (_, index_mut_back3) ← rs3.slot_full_arrivals.index_mut_usize si
                                let (rs4, index_mut_back4) ← (index_mut_back2 { rs3 with slot_full_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                                let (_, index_mut_back5) ← rs4.slot_full_expected_tx.index_mut_usize si
                                let (rs5, index_mut_back6) ← (index_mut_back4 { rs4 with slot_full_expected_tx := index_mut_back5 0#u64 }).index_mut_usize ri
                                let (_, index_mut_back7) ← rs5.slot_tx_bytes.index_mut_usize si
                                let (rs6, index_mut_back8) ← (index_mut_back6 { rs5 with slot_tx_bytes := index_mut_back7 0#u64 }).index_mut_usize ri
                                let (_, index_mut_back9) ← rs6.slot_full_waited.index_mut_usize si
                                ok (core.result.Result.Ok (),
                                  { st with ring_states := index_mut_back8 { rs6 with slot_full_waited := index_mut_back9 true } })
                            else
                              let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                              let (i2, index_mut_back1) ← rs2.slot_full_phase.index_mut_usize si
                              let i3 ← lift (i2 ^^^ 1#u8)
                              let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_full_phase := index_mut_back1 i3 }).index_mut_usize ri
                              let (_, index_mut_back3) ← rs3.slot_full_arrivals.index_mut_usize si
                              let (rs4, index_mut_back4) ← (index_mut_back2 { rs3 with slot_full_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                              let (_, index_mut_back5) ← rs4.slot_full_expected_tx.index_mut_usize si
                              let (rs5, index_mut_back6) ← (index_mut_back4 { rs4 with slot_full_expected_tx := index_mut_back5 0#u64 }).index_mut_usize ri
                              let (_, index_mut_back7) ← rs5.slot_tx_bytes.index_mut_usize si
                              let (rs6, index_mut_back8) ← (index_mut_back6 { rs5 with slot_tx_bytes := index_mut_back7 0#u64 }).index_mut_usize ri
                              let (_, index_mut_back9) ← rs6.slot_full_waited.index_mut_usize si
                              ok (core.result.Result.Ok (),
                                { st with ring_states := index_mut_back8 { rs6 with slot_full_waited := index_mut_back9 true } })
                  else
                    let rs ← schedule.rings.index_usize ri
                    if role != rs.producer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                    else
                      let rs1 ← st.ring_states.index_usize ri
                      if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                      else
                        let si ← lift (UScalar.cast .Usize slot)
                        let i ← rs1.slot_owner.index_usize si
                        if i != 0#u8 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          let b5 ← rs1.slot_filled.index_usize si
                          if b5 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                          else
                            let b6 ← rs1.slot_empty_waited.index_usize si
                            if b6 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                            else
                              let i1 ← rs1.slot_empty_phase.index_usize si
                              if phase != i1 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                              else
                                let i2 ← rs1.slot_empty_arrivals.index_usize si
                                if i2 != bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                                else
                                  let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                                  let (i3, index_mut_back1) ← rs2.slot_empty_phase.index_mut_usize si
                                  let i4 ← lift (i3 ^^^ 1#u8)
                                  let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_empty_phase := index_mut_back1 i4 }).index_mut_usize ri
                                  let (_, index_mut_back3) ← rs3.slot_empty_arrivals.index_mut_usize si
                                  let (rs4, index_mut_back4) ← (index_mut_back2 { rs3 with slot_empty_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                                  let (_, index_mut_back5) ← rs4.slot_empty_waited.index_mut_usize si
                                  ok (core.result.Result.Ok (),
                                    { st with ring_states := index_mut_back4 { rs4 with slot_empty_waited := index_mut_back5 true } })) ⦃ p =>
                WalkInv schedule caps (oi.val + 1) p.2 ∧
                (p.1 = core.result.Result.Ok () →
                  BarrierSlotBounds schedule p.2 ∧
                  OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) ⦄ := by
            apply WP.spec_bind (find_ring_for_barrier_spec schedule barrier)
            intro or_bar hor_bar
            cases or_bar with
            | none =>
              by_cases hslot : slot != 0#u32
              · simp only [hslot, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [hslot, Bool.false_eq_true, ↓reduceIte]
                step as ⟨cur_p, _⟩
                by_cases hnep : phase != cur_p
                · simp only [hnep, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                · simp only [hnep, Bool.false_eq_true, ↓reduceIte]
                  step as ⟨cur_a, _⟩
                  by_cases hnea : cur_a != bs.expected_arrivals
                  · simp only [hnea, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  · simp only [hnea, Bool.false_eq_true, ↓reduceIte]
                    cases bs.track_tx_bytes
                    · simp only [Bool.false_eq_true, ↓reduceIte]; exact h_standalone_commit hor_bar
                    · simp only [↓reduceIte]; step as ⟨cur_c, _⟩; step as ⟨cur_e, _⟩
                      by_cases hnet : cur_c != cur_e
                      · simp only [hnet, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                      · simp only [hnet, Bool.false_eq_true, ↓reduceIte]; exact h_standalone_commit hor_bar
            | some p =>
              rcases p with ⟨ri, is_full⟩
              obtain ⟨hrilt, hrf, hre⟩ := hor_bar
              have hri_st : ri.val < st.ring_states.length := by omega
              cases is_full with
              | true =>
                show (do
                  let rs ← schedule.rings.index_usize ri
                  if role != rs.consumer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                  else
                    let rs1 ← st.ring_states.index_usize ri
                    if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                    else
                      let si ← lift (UScalar.cast .Usize slot)
                      let i ← rs1.slot_full_phase.index_usize si
                      if phase != i then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                      else
                        let i1 ← rs1.slot_full_arrivals.index_usize si
                        if i1 != bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          if bs.track_tx_bytes then
                            let i2 ← rs1.slot_tx_bytes.index_usize si
                            let i3 ← rs1.slot_full_expected_tx.index_usize si
                            if i2 != i3 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                            else
                              let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                              let (i4, index_mut_back1) ← rs2.slot_full_phase.index_mut_usize si
                              let i5 ← lift (i4 ^^^ 1#u8)
                              let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_full_phase := index_mut_back1 i5 }).index_mut_usize ri
                              let (_, index_mut_back3) ← rs3.slot_full_arrivals.index_mut_usize si
                              let (rs4, index_mut_back4) ← (index_mut_back2 { rs3 with slot_full_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                              let (_, index_mut_back5) ← rs4.slot_full_expected_tx.index_mut_usize si
                              let (rs5, index_mut_back6) ← (index_mut_back4 { rs4 with slot_full_expected_tx := index_mut_back5 0#u64 }).index_mut_usize ri
                              let (_, index_mut_back7) ← rs5.slot_tx_bytes.index_mut_usize si
                              let (rs6, index_mut_back8) ← (index_mut_back6 { rs5 with slot_tx_bytes := index_mut_back7 0#u64 }).index_mut_usize ri
                              let (_, index_mut_back9) ← rs6.slot_full_waited.index_mut_usize si
                              ok (core.result.Result.Ok (),
                                { st with ring_states := index_mut_back8 { rs6 with slot_full_waited := index_mut_back9 true } })
                          else
                            let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                            let (i2, index_mut_back1) ← rs2.slot_full_phase.index_mut_usize si
                            let i3 ← lift (i2 ^^^ 1#u8)
                            let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_full_phase := index_mut_back1 i3 }).index_mut_usize ri
                            let (_, index_mut_back3) ← rs3.slot_full_arrivals.index_mut_usize si
                            let (rs4, index_mut_back4) ← (index_mut_back2 { rs3 with slot_full_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                            let (_, index_mut_back5) ← rs4.slot_full_expected_tx.index_mut_usize si
                            let (rs5, index_mut_back6) ← (index_mut_back4 { rs4 with slot_full_expected_tx := index_mut_back5 0#u64 }).index_mut_usize ri
                            let (_, index_mut_back7) ← rs5.slot_tx_bytes.index_mut_usize si
                            let (rs6, index_mut_back8) ← (index_mut_back6 { rs5 with slot_tx_bytes := index_mut_back7 0#u64 }).index_mut_usize ri
                            let (_, index_mut_back9) ← rs6.slot_full_waited.index_mut_usize si
                            ok (core.result.Result.Ok (),
                              { st with ring_states := index_mut_back8 { rs6 with slot_full_waited := index_mut_back9 true } })) ⦃ _ ⦄
                have hfull_eq : (schedule.rings.val[ri.val]!).full_barrier = barrier := hrf rfl
                step as ⟨rspec, hrspec⟩
                have hrspec_eq : rspec = schedule.rings.val[ri.val]! := by rw [hrspec, getElem!_pos schedule.rings.val ri.val hrilt]
                by_cases hrole : role != rspec.consumer_role
                · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                  have hrole_eq : role = rspec.consumer_role := by scalar_tac
                  step as ⟨rs, hrs⟩
                  have hrs_eq : rs = st.ring_states.val[ri.val]! := by rw [hrs, getElem!_pos st.ring_states.val ri.val (by omega)]
                  obtain ⟨hrok, hrst⟩ := hrs_ok ri.val hri_st
                  rw [← hrs_eq] at hrok hrst
                  by_cases hsg : slot ≥ rs.stages
                  · simp only [hsg, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  simp only [hsg, ↓reduceIte, lift, bind_ok]
                  have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                  have hsi : (UScalar.cast .Usize slot).val < rs.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hsg
                  have hslot_lt_r : slot.val < (schedule.rings.val[ri.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hsg
                  have hsi_fp : (UScalar.cast .Usize slot).val < rs.slot_full_phase.length := by rw [hrok.full_phase_len]; exact hsi
                  have hsi_fa : (UScalar.cast .Usize slot).val < rs.slot_full_arrivals.length := by rw [hrok.full_arrivals_len]; exact hsi
                  have hsi_fe : (UScalar.cast .Usize slot).val < rs.slot_full_expected_tx.length := by rw [hrok.full_expected_tx_len]; exact hsi
                  have hsi_tx : (UScalar.cast .Usize slot).val < rs.slot_tx_bytes.length := by rw [hrok.tx_bytes_len]; exact hsi
                  have hsi_fw : (UScalar.cast .Usize slot).val < rs.slot_full_waited.length := by rw [hrok.full_waited_len]; exact hsi
                  step as ⟨fp, hfp⟩
                  have hfp_eq : fp = rs.slot_full_phase.val[slot.val]! := by rw [hfp, ← hsi_val, getElem!_pos rs.slot_full_phase.val _ hsi_fp]
                  by_cases hne_p : phase != fp
                  · simp only [hne_p, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  · simp only [hne_p, Bool.false_eq_true, ↓reduceIte]
                    have hph_eq : phase = fp := by scalar_tac
                    step as ⟨fa, hfa⟩
                    have hfa_eq : fa = rs.slot_full_arrivals.val[slot.val]! := by rw [hfa, ← hsi_val, getElem!_pos rs.slot_full_arrivals.val _ hsi_fa]
                    by_cases hne_a : fa != bs.expected_arrivals
                    · simp only [hne_a, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    · simp only [hne_a, Bool.false_eq_true, ↓reduceIte]
                      have hfa_eq_exp : fa = bs.expected_arrivals := by scalar_tac
                      have h_full_commit :
                          (bs.track_tx_bytes = true → rs.slot_tx_bytes.val[slot.val]! = rs.slot_full_expected_tx.val[slot.val]!) →
                          (do
                            let (rs1, index_mut_back) ← st.ring_states.index_mut_usize ri
                            let (i4, index_mut_back1) ← rs1.slot_full_phase.index_mut_usize (UScalar.cast .Usize slot)
                            let (rs2, index_mut_back2) ← (index_mut_back { rs1 with slot_full_phase := index_mut_back1 (i4 ^^^ 1#u8) }).index_mut_usize ri
                            let (_, index_mut_back3) ← rs2.slot_full_arrivals.index_mut_usize (UScalar.cast .Usize slot)
                            let (rs3, index_mut_back4) ← (index_mut_back2 { rs2 with slot_full_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                            let (_, index_mut_back5) ← rs3.slot_full_expected_tx.index_mut_usize (UScalar.cast .Usize slot)
                            let (rs4, index_mut_back6) ← (index_mut_back4 { rs3 with slot_full_expected_tx := index_mut_back5 0#u64 }).index_mut_usize ri
                            let (_, index_mut_back7) ← rs4.slot_tx_bytes.index_mut_usize (UScalar.cast .Usize slot)
                            let (rs5, index_mut_back8) ← (index_mut_back6 { rs4 with slot_tx_bytes := index_mut_back7 0#u64 }).index_mut_usize ri
                            let (_, index_mut_back9) ← rs5.slot_full_waited.index_mut_usize (UScalar.cast .Usize slot)
                            ok ((core.result.Result.Ok () : core.result.Result Unit verify.VerifyFailure),
                              { st with ring_states := index_mut_back8 { rs5 with slot_full_waited := index_mut_back9 true } })) ⦃ p =>
                            WalkInv schedule caps (oi.val + 1) p.2 ∧
                            (p.1 = core.result.Result.Ok () →
                              BarrierSlotBounds schedule p.2 ∧
                              OpBarrierStep schedule st p.2 (ir.ScheduleOp.BarrierWait barrier role scope slot phase)) ⦄ := by
                        intro htx_eq
                        step as ⟨rs1, back1, hrs1, hback1⟩
                        have hrs1_eq : rs1 = rs := by rw [hrs1, hrs]
                        have hsi_fp1 : (UScalar.cast .Usize slot).val < rs1.slot_full_phase.length := by rw [hrs1_eq]; exact hsi_fp
                        step as ⟨fp1, bfp, hfp1, hbfp⟩
                        have hfp1_eq : fp1 = fp := by rw [hfp1, ← getElem!_pos rs1.slot_full_phase.val _ hsi_fp1, hrs1_eq, hsi_val, hfp_eq]
                        have hlen1 : (back1 { rs1 with slot_full_phase := bfp (fp1 ^^^ 1#u8) }).length = schedule.rings.length := by
                          simp [alloc.vec.Vec.length, hback1, alloc.vec.Vec.set_val_eq, hrs_len']
                        step as ⟨rs2, back2, hrs2, hback2⟩
                        have hrs2_eq : rs2 = { rs1 with slot_full_phase := bfp (fp1 ^^^ 1#u8) } := by
                          rw [hrs2]; exact vec_back_getElem_self_v st.ring_states back1 ri _ hback1 hri_st _
                        have hsi_fa2 : (UScalar.cast .Usize slot).val < rs2.slot_full_arrivals.length := by simp only [hrs2_eq, hrs1_eq]; exact hsi_fa
                        step as ⟨_, bfa, _, hbfa⟩
                        have hlen3 : (back2 { rs2 with slot_full_arrivals := bfa 0#u32 }).length = schedule.rings.length := by
                          simp [alloc.vec.Vec.length, hback2, hback1, alloc.vec.Vec.set_val_eq, hrs_len']
                        step as ⟨rs3, back3, hrs3, hback3⟩
                        have hrs3_eq : rs3 = { rs2 with slot_full_arrivals := bfa 0#u32 } := by
                          rw [hrs3]; exact vec_back_getElem_self_v _ back2 ri _ hback2 (by rw [hlen1]; exact hrilt) _
                        have hsi_fe3 : (UScalar.cast .Usize slot).val < rs3.slot_full_expected_tx.length := by simp only [hrs3_eq, hrs2_eq, hrs1_eq]; exact hsi_fe
                        step as ⟨_, bfe, _, hbfe⟩
                        have hlen5 : (back3 { rs3 with slot_full_expected_tx := bfe 0#u64 }).length = schedule.rings.length := by
                          simp [alloc.vec.Vec.length, hback3, hback2, hback1, alloc.vec.Vec.set_val_eq, hrs_len']
                        step as ⟨rs4, back4, hrs4, hback4⟩
                        have hrs4_eq : rs4 = { rs3 with slot_full_expected_tx := bfe 0#u64 } := by
                          rw [hrs4]; exact vec_back_getElem_self_v _ back3 ri _ hback3 (by rw [hlen3]; exact hrilt) _
                        have hsi_tx4 : (UScalar.cast .Usize slot).val < rs4.slot_tx_bytes.length := by simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq]; exact hsi_tx
                        step as ⟨_, btx, _, hbtx⟩
                        have hlen7 : (back4 { rs4 with slot_tx_bytes := btx 0#u64 }).length = schedule.rings.length := by
                          simp [alloc.vec.Vec.length, hback4, hback3, hback2, hback1, alloc.vec.Vec.set_val_eq, hrs_len']
                        step as ⟨rs5, back5, hrs5, hback5⟩
                        have hrs5_eq : rs5 = { rs4 with slot_tx_bytes := btx 0#u64 } := by
                          rw [hrs5]; exact vec_back_getElem_self_v _ back4 ri _ hback4 (by rw [hlen5]; exact hrilt) _
                        have hsi_fw5 : (UScalar.cast .Usize slot).val < rs5.slot_full_waited.length := by simp only [hrs5_eq, hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq]; exact hsi_fw
                        step as ⟨_, bfw, _, hbfw⟩
                        let rs_fin : verify.RingState :=
                          { rs1 with
                            slot_full_phase := bfp (fp1 ^^^ 1#u8),
                            slot_full_arrivals := bfa 0#u32,
                            slot_full_expected_tx := bfe 0#u64,
                            slot_tx_bytes := btx 0#u64,
                            slot_full_waited := bfw true }
                        have hv9_eq : (back5 { rs5 with slot_full_waited := bfw true }).val = st.ring_states.val.set ri.val rs_fin := by
                          rw [hback5, alloc.vec.Vec.set_val_eq, hback4, alloc.vec.Vec.set_val_eq,
                            hback3, alloc.vec.Vec.set_val_eq, hback2, alloc.vec.Vec.set_val_eq,
                            hback1, alloc.vec.Vec.set_val_eq,
                            list_set_set_v, list_set_set_v, list_set_set_v, list_set_set_v,
                            hrs5_eq, hrs4_eq, hrs3_eq, hrs2_eq]
                        have hrok_fin : RingStateOk rs_fin := by
                          dsimp only [rs_fin]; rw [hrs1_eq]
                          exact { hrok with
                            full_phase_len := by simp [alloc.vec.Vec.length, hbfp, alloc.vec.Vec.set_val_eq, show rs1.slot_full_phase.val.length = rs.stages.val by rw [hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.full_phase_len],
                            full_arrivals_len := by simp [alloc.vec.Vec.length, hbfa, alloc.vec.Vec.set_val_eq, show rs2.slot_full_arrivals.val.length = rs.stages.val by simp only [hrs2_eq, hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.full_arrivals_len],
                            full_expected_tx_len := by simp [alloc.vec.Vec.length, hbfe, alloc.vec.Vec.set_val_eq, show rs3.slot_full_expected_tx.val.length = rs.stages.val by simp only [hrs3_eq, hrs2_eq, hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len],
                            tx_bytes_len := by simp [alloc.vec.Vec.length, hbtx, alloc.vec.Vec.set_val_eq, show rs4.slot_tx_bytes.val.length = rs.stages.val by simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len],
                            full_waited_len := by simp [alloc.vec.Vec.length, hbfw, alloc.vec.Vec.set_val_eq, show rs5.slot_full_waited.val.length = rs.stages.val by simp only [hrs5_eq, hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.full_waited_len] }
                        dsimp only [WalkInv]
                        refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hv9_eq, hrs_len'], ?_, hpeak,
                          by omega, by omega, by omega, by omega,
                          le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                        · intro k hk; rw [hv9_eq, list_get!_set_v]
                          split_ifs with h1 h2
                          · subst h2; exact ⟨hrok_fin, by dsimp [rs_fin]; rw [hrs1_eq]; exact hrst⟩
                          · exact hrs_ok k (by simp [alloc.vec.Vec.length, hv9_eq, hrs_len'] at hk; omega)
                          · simp [alloc.vec.Vec.length, hv9_eq] at hk; omega
                        · dsimp only [BarrierSlotBounds, OpBarrierStep]
                          refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                            ⟨bi.val, hbilt, hbi_id, hb1_eq.symm, by rw [← hbs_eq]; exact hscope_eq, hph_le,
                             fun rk hrk hfk => ?_, fun rk hrk hek => ?_⟩⟩
                          · rw [hv9_eq, list_get!_set_v]
                            split_ifs with h1 h2
                            · subst h2
                              have hprev := hbounds.2 ri.val hk s hs
                              rw [← hrs_eq] at hprev
                              dsimp [rs_fin]; rw [hrs1_eq]
                              have hlen_fp : rs.slot_full_phase.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.full_phase_len
                              have hlen_fa : rs.slot_full_arrivals.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.full_arrivals_len
                              have hlen_fe : rs.slot_full_expected_tx.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len
                              have hlen_tx : rs.slot_tx_bytes.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len
                              by_cases hss : s = slot.val
                              · subst hss
                                refine ⟨?_, hprev.2.1, hprev.2.2.1, hprev.2.2.2.1, ?_, ?_, fun fbi hfbi hfid => ⟨?_, fun _ => ?_⟩, hprev.2.2.2.2.2.2.2⟩
                                · rw [hbfp, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs1_eq, hsi_val]; simp only [hlen_fp, hs, ↓reduceIte]
                                  exact u8_xor_one_le_one (by rw [hfp1_eq, hfp_eq]; exact hprev.1)
                                · rw [hbfe, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs3_eq, hrs2_eq, hrs1_eq, hlen_fe, hs, ↓reduceIte]; exact Nat.zero_le _
                                · rw [hbtx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq, hlen_tx, hs, ↓reduceIte]; exact Nat.zero_le _
                                · rw [hbfa, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs2_eq, hrs1_eq, hlen_fa, hs, ↓reduceIte]; exact Nat.zero_le _
                                · rw [hbtx, hbfe, alloc.vec.Vec.set_val_eq, alloc.vec.Vec.set_val_eq, list_get!_set_v, list_get!_set_v, hsi_val]; simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq, hlen_tx, hlen_fe, hs, ↓reduceIte]; exact le_refl _
                              · refine ⟨?_, hprev.2.1, hprev.2.2.1, hprev.2.2.2.1, ?_, ?_, fun fbi hfbi hfid => ⟨?_, fun htr => ?_⟩, hprev.2.2.2.2.2.2.2⟩
                                · rw [hbfp, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs1_eq, hsi_val]; simp only [hlen_fp, hs, hss, ↓reduceIte]; exact hprev.1
                                · rw [hbfe, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs3_eq, hrs2_eq, hrs1_eq, hlen_fe, hs, hss, ↓reduceIte]; exact hprev.2.2.2.2.1
                                · rw [hbtx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq, hlen_tx, hs, hss, ↓reduceIte]; exact hprev.2.2.2.2.2.1
                                · rw [hbfa, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs2_eq, hrs1_eq, hlen_fa, hs, hss, ↓reduceIte]; exact (hprev.2.2.2.2.2.2.1 fbi hfbi hfid).1
                                · rw [hbtx, hbfe, alloc.vec.Vec.set_val_eq, alloc.vec.Vec.set_val_eq, list_get!_set_v, list_get!_set_v, hsi_val]; simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq, hlen_tx, hlen_fe, hs, hss, ↓reduceIte]; exact (hprev.2.2.2.2.2.2.1 fbi hfbi hfid).2 htr
                            · exact hbounds.2 k hk s hs
                            · omega
                          · have hrk_eq : rk = ri.val := valid_rings_full_unique hvr hrk hrilt (by rw [hfk, hfull_eq])
                            subst hrk_eq
                            have hrs_fin_at : (back5 { rs5 with slot_full_waited := bfw true }).val[ri.val]! = rs_fin := by
                              rw [hv9_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                            rw [hrs_fin_at, ← hrs_eq]
                            have hlen_fa : rs.slot_full_arrivals.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.full_arrivals_len
                            have hlen_fe : rs.slot_full_expected_tx.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.full_expected_tx_len
                            have hlen_tx : rs.slot_tx_bytes.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len
                            have hlen_fw : rs.slot_full_waited.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.full_waited_len
                            refine ⟨by rw [← hrspec_eq]; exact hrole_eq, hslot_lt_r, by rw [← hfp_eq]; exact hph_eq, by rw [← hfa_eq, ← hbs_eq]; exact hfa_eq_exp,
                              by rw [← hbs_eq]; exact htx_eq, ?_, ?_, ?_, ?_⟩
                            · dsimp [rs_fin]; rw [hbfw, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs5_eq, hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq, hlen_fw, u32_lt_of_not_ge hsg, ↓reduceIte]
                            · dsimp [rs_fin]; rw [hbfa, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs2_eq, hrs1_eq, hlen_fa, u32_lt_of_not_ge hsg, ↓reduceIte]; rfl
                            · dsimp [rs_fin]; rw [hbfe, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs3_eq, hrs2_eq, hrs1_eq, hlen_fe, u32_lt_of_not_ge hsg, ↓reduceIte]; rfl
                            · dsimp [rs_fin]; rw [hbtx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs4_eq, hrs3_eq, hrs2_eq, hrs1_eq, hlen_tx, u32_lt_of_not_ge hsg, ↓reduceIte]; rfl
                          · exfalso; exact valid_rings_full_ne_empty hvr hrilt hrk (by rw [hfull_eq, hek])
                      cases htr : bs.track_tx_bytes
                      · simp only [Bool.false_eq_true, ↓reduceIte]; exact h_full_commit (fun h => by rw [htr] at h; cases h)
                      · simp only [↓reduceIte]
                        step as ⟨tx_c, htx_c⟩
                        step as ⟨tx_e, htx_e⟩
                        have htx_c_eq : tx_c = rs.slot_tx_bytes.val[slot.val]! := by rw [htx_c, ← hsi_val, getElem!_pos rs.slot_tx_bytes.val _ hsi_tx]
                        have htx_e_eq : tx_e = rs.slot_full_expected_tx.val[slot.val]! := by rw [htx_e, ← hsi_val, getElem!_pos rs.slot_full_expected_tx.val _ hsi_fe]
                        by_cases hne_tx : tx_c != tx_e
                        · simp only [hne_tx, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                        · simp only [hne_tx, Bool.false_eq_true, ↓reduceIte]
                          exact h_full_commit (fun _ => by rw [← htx_c_eq, ← htx_e_eq]; scalar_tac)
              | false =>
                show (do
                  let rs ← schedule.rings.index_usize ri
                  if role != rs.producer_role then ok (core.result.Result.Err (verify.VerifyFailure.RoleMismatch role), st)
                  else
                    let rs1 ← st.ring_states.index_usize ri
                    if slot >= rs1.stages then ok (core.result.Result.Err (verify.VerifyFailure.RingSlotOutOfRange rs.id), st)
                    else
                      let si ← lift (UScalar.cast .Usize slot)
                      let i ← rs1.slot_owner.index_usize si
                      if i != 0#u8 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                      else
                        let b5 ← rs1.slot_filled.index_usize si
                        if b5 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                        else
                          let b6 ← rs1.slot_empty_waited.index_usize si
                          if b6 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                          else
                            let i1 ← rs1.slot_empty_phase.index_usize si
                            if phase != i1 then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                            else
                              let i2 ← rs1.slot_empty_arrivals.index_usize si
                              if i2 != bs.expected_arrivals then ok (core.result.Result.Err (verify.VerifyFailure.RingPhaseInvalid barrier), st)
                              else
                                let (rs2, index_mut_back) ← st.ring_states.index_mut_usize ri
                                let (i3, index_mut_back1) ← rs2.slot_empty_phase.index_mut_usize si
                                let i4 ← lift (i3 ^^^ 1#u8)
                                let (rs3, index_mut_back2) ← (index_mut_back { rs2 with slot_empty_phase := index_mut_back1 i4 }).index_mut_usize ri
                                let (_, index_mut_back3) ← rs3.slot_empty_arrivals.index_mut_usize si
                                let (rs4, index_mut_back4) ← (index_mut_back2 { rs3 with slot_empty_arrivals := index_mut_back3 0#u32 }).index_mut_usize ri
                                let (_, index_mut_back5) ← rs4.slot_empty_waited.index_mut_usize si
                                ok (core.result.Result.Ok (),
                                  { st with ring_states := index_mut_back4 { rs4 with slot_empty_waited := index_mut_back5 true } })) ⦃ _ ⦄
                have hempty_eq : (schedule.rings.val[ri.val]!).empty_barrier = barrier := hre rfl
                step as ⟨rspec, hrspec⟩
                have hrspec_eq : rspec = schedule.rings.val[ri.val]! := by rw [hrspec, getElem!_pos schedule.rings.val ri.val hrilt]
                by_cases hrole : role != rspec.producer_role
                · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                  have hrole_eq : role = rspec.producer_role := by scalar_tac
                  step as ⟨rs, hrs⟩
                  have hrs_eq : rs = st.ring_states.val[ri.val]! := by rw [hrs, getElem!_pos st.ring_states.val ri.val (by omega)]
                  obtain ⟨hrok, hrst⟩ := hrs_ok ri.val hri_st
                  rw [← hrs_eq] at hrok hrst
                  by_cases hsg : slot ≥ rs.stages
                  · simp only [hsg, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  · simp only [hsg, ↓reduceIte, lift, bind_ok]
                    have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                    have hsi : (UScalar.cast .Usize slot).val < rs.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hsg
                    have hslot_lt_r : slot.val < (schedule.rings.val[ri.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hsg
                    have hsi_ow : (UScalar.cast .Usize slot).val < rs.slot_owner.length := by rw [hrok.owner_len]; exact hsi
                    have hsi_fl : (UScalar.cast .Usize slot).val < rs.slot_filled.length := by rw [hrok.filled_len]; exact hsi
                    have hsi_ep : (UScalar.cast .Usize slot).val < rs.slot_empty_phase.length := by rw [hrok.empty_phase_len]; exact hsi
                    have hsi_ea : (UScalar.cast .Usize slot).val < rs.slot_empty_arrivals.length := by rw [hrok.empty_arrivals_len]; exact hsi
                    have hsi_ew : (UScalar.cast .Usize slot).val < rs.slot_empty_waited.length := by rw [hrok.empty_waited_len]; exact hsi
                    step as ⟨ow, how⟩
                    have how_eq : ow = rs.slot_owner.val[slot.val]! := by rw [how, ← hsi_val, getElem!_pos rs.slot_owner.val _ hsi_ow]
                    by_cases how0 : ow != 0#u8
                    · simp only [how0, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    simp only [how0, Bool.false_eq_true, ↓reduceIte]
                    have how_zero : ow.val = 0 := by scalar_tac
                    step as ⟨fl, hfl⟩
                    have hfl_eq : fl = rs.slot_filled.val[slot.val]! := by rw [hfl, ← hsi_val, getElem!_pos rs.slot_filled.val _ hsi_fl]
                    by_cases hfl_t : fl = true
                    · simp only [hfl_t, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    have hfl_f : fl = false := by cases fl with | false => rfl | true => exact False.elim (hfl_t rfl)
                    simp only [hfl_f, Bool.false_eq_true, ↓reduceIte]
                    step as ⟨ew, hew⟩
                    have hew_eq : ew = rs.slot_empty_waited.val[slot.val]! := by rw [hew, ← hsi_val, getElem!_pos rs.slot_empty_waited.val _ hsi_ew]
                    by_cases hew_t : ew = true
                    · simp only [hew_t, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    have hew_f : ew = false := by cases ew with | false => rfl | true => exact False.elim (hew_t rfl)
                    simp only [hew_f, Bool.false_eq_true, ↓reduceIte]
                    step as ⟨ep, hep⟩
                    have hep_eq : ep = rs.slot_empty_phase.val[slot.val]! := by rw [hep, ← hsi_val, getElem!_pos rs.slot_empty_phase.val _ hsi_ep]
                    by_cases hne_p : phase != ep
                    · simp only [hne_p, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    · simp only [hne_p, Bool.false_eq_true, ↓reduceIte]
                      have hph_eq : phase = ep := by scalar_tac
                      step as ⟨ea, hea⟩
                      have hea_eq : ea = rs.slot_empty_arrivals.val[slot.val]! := by rw [hea, ← hsi_val, getElem!_pos rs.slot_empty_arrivals.val _ hsi_ea]
                      by_cases hne_a : ea != bs.expected_arrivals
                      · simp only [hne_a, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                      · simp only [hne_a, Bool.false_eq_true, ↓reduceIte]
                        have hea_eq_exp : ea = bs.expected_arrivals := by scalar_tac
                        step as ⟨rs1, back1, hrs1, hback1⟩
                        have hrs1_eq : rs1 = rs := by rw [hrs1, hrs]
                        have hsi_ep1 : (UScalar.cast .Usize slot).val < rs1.slot_empty_phase.length := by rw [hrs1_eq]; exact hsi_ep
                        step as ⟨ep1, bep, hep1, hbep⟩
                        have hep1_eq : ep1 = ep := by rw [hep1, ← getElem!_pos rs1.slot_empty_phase.val _ hsi_ep1, hrs1_eq, hsi_val, hep_eq]
                        have hlen1 : (back1 { rs1 with slot_empty_phase := bep (ep1 ^^^ 1#u8) }).length = schedule.rings.length := by
                          simp [alloc.vec.Vec.length, hback1, alloc.vec.Vec.set_val_eq, hrs_len']
                        step as ⟨rs2, back2, hrs2, hback2⟩
                        have hrs2_eq : rs2 = { rs1 with slot_empty_phase := bep (ep1 ^^^ 1#u8) } := by
                          rw [hrs2]; exact vec_back_getElem_self_v st.ring_states back1 ri _ hback1 hri_st _
                        have hsi_ea2 : (UScalar.cast .Usize slot).val < rs2.slot_empty_arrivals.length := by simp only [hrs2_eq, hrs1_eq]; exact hsi_ea
                        step as ⟨_, bea, _, hbea⟩
                        have hlen3 : (back2 { rs2 with slot_empty_arrivals := bea 0#u32 }).length = schedule.rings.length := by
                          simp [alloc.vec.Vec.length, hback2, hback1, alloc.vec.Vec.set_val_eq, hrs_len']
                        step as ⟨rs3, back3, hrs3, hback3⟩
                        have hrs3_eq : rs3 = { rs2 with slot_empty_arrivals := bea 0#u32 } := by
                          rw [hrs3]; exact vec_back_getElem_self_v _ back2 ri _ hback2 (by rw [hlen1]; exact hrilt) _
                        have hsi_ew3 : (UScalar.cast .Usize slot).val < rs3.slot_empty_waited.length := by simp only [hrs3_eq, hrs2_eq, hrs1_eq]; exact hsi_ew
                        step as ⟨_, bew, _, hbew⟩
                        let rs_fin : verify.RingState :=
                          { rs1 with slot_empty_phase := bep (ep1 ^^^ 1#u8), slot_empty_arrivals := bea 0#u32, slot_empty_waited := bew true }
                        have hv5_eq : (back3 { rs3 with slot_empty_waited := bew true }).val = st.ring_states.val.set ri.val rs_fin := by
                          rw [hback3, alloc.vec.Vec.set_val_eq, hback2, alloc.vec.Vec.set_val_eq, hback1, alloc.vec.Vec.set_val_eq,
                            list_set_set_v, list_set_set_v, hrs3_eq, hrs2_eq]
                        have hrok_fin : RingStateOk rs_fin := by
                          dsimp only [rs_fin]; rw [hrs1_eq]
                          exact { hrok with
                            empty_phase_len := by simp [alloc.vec.Vec.length, hbep, alloc.vec.Vec.set_val_eq, show rs1.slot_empty_phase.val.length = rs.stages.val by rw [hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.empty_phase_len],
                            empty_arrivals_len := by simp [alloc.vec.Vec.length, hbea, alloc.vec.Vec.set_val_eq, show rs2.slot_empty_arrivals.val.length = rs.stages.val by simp only [hrs2_eq, hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.empty_arrivals_len],
                            empty_waited_len := by simp [alloc.vec.Vec.length, hbew, alloc.vec.Vec.set_val_eq, show rs3.slot_empty_waited.val.length = rs.stages.val by simp only [hrs3_eq, hrs2_eq, hrs1_eq]; simpa [alloc.vec.Vec.length] using hrok.empty_waited_len] }
                        dsimp only [WalkInv]
                        refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hv5_eq, hrs_len'], ?_, hpeak,
                          by omega, by omega, by omega, by omega,
                          le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                        · intro k hk; rw [hv5_eq, list_get!_set_v]
                          split_ifs with h1 h2
                          · subst h2; exact ⟨hrok_fin, by dsimp [rs_fin]; rw [hrs1_eq]; exact hrst⟩
                          · exact hrs_ok k (by simp [alloc.vec.Vec.length, hv5_eq, hrs_len'] at hk; omega)
                          · simp [alloc.vec.Vec.length, hv5_eq] at hk; omega
                        · dsimp only [BarrierSlotBounds, OpBarrierStep]
                          refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                            ⟨bi.val, hbilt, hbi_id, hb1_eq.symm, by rw [← hbs_eq]; exact hscope_eq, hph_le,
                             fun rk hrk hfk => ?_, fun rk hrk hek => ?_⟩⟩
                          · rw [hv5_eq, list_get!_set_v]
                            split_ifs with h1 h2
                            · subst h2
                              have hprev := hbounds.2 ri.val hk s hs
                              rw [← hrs_eq] at hprev
                              dsimp [rs_fin]; rw [hrs1_eq]
                              have hlen_ep : rs.slot_empty_phase.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.empty_phase_len
                              have hlen_ea : rs.slot_empty_arrivals.val.length = (schedule.rings.val[ri.val]!).stages.val := by
                                rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.empty_arrivals_len
                              by_cases hss : s = slot.val
                              · subst hss
                                refine ⟨hprev.1, ?_, hprev.2.2.1, hprev.2.2.2.1, hprev.2.2.2.2.1, hprev.2.2.2.2.2.1, hprev.2.2.2.2.2.2.1, fun ebi hebi heid => ?_⟩
                                · rw [hbep, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs1_eq, hsi_val]; simp only [hlen_ep, hs, ↓reduceIte]
                                  exact u8_xor_one_le_one (by rw [hep1_eq, hep_eq]; exact hprev.2.1)
                                · rw [hbea, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs2_eq, hrs1_eq, hlen_ea, hs, ↓reduceIte]; exact Nat.zero_le _
                              · refine ⟨hprev.1, ?_, hprev.2.2.1, hprev.2.2.2.1, hprev.2.2.2.2.1, hprev.2.2.2.2.2.1, hprev.2.2.2.2.2.2.1, fun ebi hebi heid => ?_⟩
                                · rw [hbep, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs1_eq, hsi_val]; simp only [hlen_ep, hs, hss, ↓reduceIte]; exact hprev.2.1
                                · rw [hbea, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs2_eq, hrs1_eq, hlen_ea, hs, hss, ↓reduceIte]; exact hprev.2.2.2.2.2.2.2 ebi hebi heid
                            · exact hbounds.2 k hk s hs
                            · omega
                          · exfalso; exact valid_rings_full_ne_empty hvr hrk hrilt (by rw [hfk, hempty_eq])
                          · have hrk_eq : rk = ri.val := valid_rings_empty_unique hvr hrk hrilt (by rw [hek, hempty_eq])
                            subst hrk_eq
                            have hrs_fin_at : (back3 { rs3 with slot_empty_waited := bew true }).val[ri.val]! = rs_fin := by
                              rw [hv5_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                            rw [hrs_fin_at, ← hrs_eq]
                            have hlen_ea : rs.slot_empty_arrivals.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.empty_arrivals_len
                            have hlen_ew : rs.slot_empty_waited.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.empty_waited_len
                            refine ⟨by rw [← hrspec_eq]; exact hrole_eq, hslot_lt_r,
                              by rw [← how_eq]; exact how_zero, by rw [← hfl_eq]; exact hfl_f,
                              by rw [← hew_eq]; exact hew_f,
                              by rw [← hep_eq]; exact hph_eq, by rw [← hea_eq, ← hbs_eq]; exact hea_eq_exp, ?_, ?_⟩
                            · dsimp [rs_fin]; rw [hbea, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs2_eq, hrs1_eq, hlen_ea, u32_lt_of_not_ge hsg, ↓reduceIte]; rfl
                            · dsimp [rs_fin]; rw [hbew, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hrs3_eq, hrs2_eq, hrs1_eq, hlen_ew, u32_lt_of_not_ge hsg, ↓reduceIte]
          by_cases hmd : st.masked_depth > 0#u32
          · simp only [hmd, ↓reduceIte]
            step as ⟨ic⟩; cases ic
            · simp only [Bool.false_eq_true, ↓reduceIte]; exact h_dispatch
            · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _
          · simp only [hmd, ↓reduceIte]; exact h_dispatch
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _

set_option maxHeartbeats 600000 in
private theorem verify_op_async_copy_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) (cluster_ctas : U32)
    (oi : Usize) (st : verify.VerifyWalkState)
    (src dst : U32) (ring : Option U32) (slot : U32) (bytes : U64) (role : U32) (mcast : U16)
    (hvb : ValidBarriers schedule) (hvr : ValidRings schedule)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_op_async_copy schedule st cluster_ctas (src, dst) (ring, slot, role) bytes mcast ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () →
        BarrierSlotBounds schedule p.2 ∧
        OpBarrierStep schedule st p.2 (ir.ScheduleOp.AsyncCopy src dst ring slot bytes role mcast)) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hrs_len' : st.ring_states.val.length = schedule.rings.length := by simpa [alloc.vec.Vec.length] using hrs_len
  have hweaken : WalkInv schedule caps (oi.val + 1) st :=
    ⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩
  have hweaken_err : ∀ e : verify.VerifyFailure,
      WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
        BarrierSlotBounds schedule st ∧
        OpBarrierStep schedule st st (ir.ScheduleOp.AsyncCopy src dst ring slot bytes role mcast)) :=
    fun _ => ⟨hweaken, fun h => by cases h⟩
  unfold verify.verify_op_async_copy
  dsimp only
  step as ⟨r1, _⟩; cases r1 with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact hweaken
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step as ⟨r2, hr2⟩; cases r2 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact hweaken
    | Ok dst_idx =>
      simp only [bind_ok]
      cases st.smem_generic_dirty
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hb0 : bytes = 0#u64
        · simp only [hb0, ↓reduceIte, WP.spec_ok]; exact ⟨hweaken, fun h => by cases h⟩
        · simp only [hb0, ↓reduceIte]
          have hb_pos : bytes.val > 0 := by scalar_tac
          step as ⟨bm⟩; cases bm
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases ring with
            | none =>
              step as ⟨tv, _⟩
              step as ⟨ocb⟩
              cases ocb with
              | none => simp only [WP.spec_ok]; exact hweaken_err _
              | some cap =>
                by_cases hle : bytes ≤ cap
                · simp only [hle, ↓reduceIte, WP.spec_ok]
                  exact ⟨hweaken, fun _ => ⟨hbounds, hb_pos, trivial⟩⟩
                · simp only [hle, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
            | some rid =>
              step as ⟨or1, hor1⟩; cases or1 with
              | none => simp only [WP.spec_ok]; exact hweaken_err _
              | some r_idx =>
                obtain ⟨hrilt, hrid_eq⟩ := hor1
                have hri_st : r_idx.val < st.ring_states.length := by omega
                step as ⟨rspec, hrspec⟩
                have hrspec_eq : rspec = schedule.rings.val[r_idx.val]! := by rw [hrspec, getElem!_pos schedule.rings.val r_idx.val hrilt]
                by_cases hrole : role != rspec.producer_role
                · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                  have hrole_eq : role = rspec.producer_role := by scalar_tac
                  step as ⟨rs1, hrs1⟩
                  have hrs1_eq : rs1 = st.ring_states.val[r_idx.val]! := by rw [hrs1, getElem!_pos st.ring_states.val r_idx.val (by omega)]
                  obtain ⟨hrok, hrst⟩ := hrs_ok r_idx.val hri_st
                  rw [← hrs1_eq] at hrok hrst
                  by_cases hslot_ge : slot ≥ rs1.stages
                  · simp only [hslot_ge, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                  · simp only [hslot_ge, ↓reduceIte, lift, bind_ok]
                    have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                    have hsi : (UScalar.cast .Usize slot).val < rs1.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hslot_ge
                    have hslot_lt_r : slot.val < (schedule.rings.val[r_idx.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hslot_ge
                    have hsi_ow : (UScalar.cast .Usize slot).val < rs1.slot_owner.length := by rw [hrok.owner_len]; exact hsi
                    have hsi_tx : (UScalar.cast .Usize slot).val < rs1.slot_tx_bytes.length := by rw [hrok.tx_bytes_len]; exact hsi
                    have hsi_fa : (UScalar.cast .Usize slot).val < rs1.slot_full_arrivals.length := by rw [hrok.full_arrivals_len]; exact hsi
                    have hsi_fe : (UScalar.cast .Usize slot).val < rs1.slot_full_expected_tx.length := by rw [hrok.full_expected_tx_len]; exact hsi
                    step as ⟨ow, how⟩
                    have how_eq : ow = rs1.slot_owner.val[slot.val]! := by rw [how, ← hsi_val, getElem!_pos rs1.slot_owner.val _ hsi_ow]
                    by_cases how1 : ow != 1#u8
                    · simp only [how1, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                    · simp only [how1, Bool.false_eq_true, ↓reduceIte]
                      have how_val : ow.val = 1 := by scalar_tac
                      step as ⟨cur_tx, hcur_tx⟩
                      have hcur_tx_eq : cur_tx = rs1.slot_tx_bytes.val[slot.val]! := by rw [hcur_tx, ← hsi_val, getElem!_pos rs1.slot_tx_bytes.val _ hsi_tx]
                      cases hadd : U64.checked_add cur_tx bytes with
                      | none => dsimp only; simp only [WP.spec_ok]; exact hweaken_err _
                      | some next_slot_bytes =>
                        dsimp only
                        have hnb_val : next_slot_bytes.val = cur_tx.val + bytes.val := u64_checked_add_some_v hadd
                        by_cases hover : next_slot_bytes > rspec.bytes_per_stage
                        · simp only [hover, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                        · simp only [hover, ↓reduceIte]
                          have hnb_le : next_slot_bytes.val ≤ rspec.bytes_per_stage.val := by scalar_tac
                          have h_commit :
                              (∀ fbi < schedule.barriers.length, (schedule.barriers.val[fbi]!).id = rspec.full_barrier →
                                (schedule.barriers.val[fbi]!).track_tx_bytes = true →
                                (rs1.slot_full_arrivals.val[slot.val]!).val > 0 ∧
                                next_slot_bytes.val ≤ (rs1.slot_full_expected_tx.val[slot.val]!).val) →
                              (do
                                let (rs2, index_mut_back) ← st.ring_states.index_mut_usize r_idx
                                let (_, index_mut_back1) ← rs2.slot_tx_bytes.index_mut_usize (UScalar.cast .Usize slot)
                                ok ((core.result.Result.Ok () : core.result.Result Unit verify.VerifyFailure),
                                  { st with ring_states := index_mut_back { rs2 with slot_tx_bytes := index_mut_back1 next_slot_bytes }, smem_generic_dirty := false })) ⦃ p =>
                                WalkInv schedule caps (oi.val + 1) p.2 ∧
                                (p.1 = core.result.Result.Ok () →
                                  BarrierSlotBounds schedule p.2 ∧
                                  OpBarrierStep schedule st p.2 (ir.ScheduleOp.AsyncCopy src dst (some rid) slot bytes role mcast)) ⦄ := by
                            intro htx_guard
                            step as ⟨rs2, back_r, hrs2, hback_r⟩
                            have hrs2_eq : rs2 = rs1 := by rw [hrs2, hrs1]
                            have hsi_tx2 : (UScalar.cast .Usize slot).val < rs2.slot_tx_bytes.length := by rw [hrs2_eq]; exact hsi_tx
                            step as ⟨_, back_tx, _, hback_tx⟩
                            let rs_fin : verify.RingState := { rs2 with slot_tx_bytes := back_tx next_slot_bytes }
                            have hrok_fin : RingStateOk rs_fin := by
                              dsimp only [rs_fin]; rw [hrs2_eq]
                              exact { hrok with
                                tx_bytes_len := by simp [alloc.vec.Vec.length, hback_tx, alloc.vec.Vec.set_val_eq, show rs2.slot_tx_bytes.val.length = rs1.stages.val by rw [hrs2_eq]; simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len] }
                            have hlen_tx : rs1.slot_tx_bytes.val.length = (schedule.rings.val[r_idx.val]!).stages.val := by
                              rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len
                            dsimp only [WalkInv]
                            refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                              by omega, by omega, by omega, by omega,
                              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                            · intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                              split_ifs with h1 h2
                              · subst h2; exact ⟨hrok_fin, by dsimp [rs_fin]; rw [hrs2_eq]; exact hrst⟩
                              · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                              · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                            · dsimp only [BarrierSlotBounds, OpBarrierStep]
                              refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩, hb_pos,
                                ⟨r_idx.val, hrilt, hrid_eq, by rw [← hrspec_eq]; exact hrole_eq, hslot_lt_r,
                                 by rw [← hrs1_eq, ← how_eq]; exact how_val, ?_, ?_, ?_⟩⟩
                              · rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                                split_ifs with h1 h2
                                · subst h2
                                  have hprev := hbounds.2 r_idx.val hk s hs
                                  rw [← hrs1_eq] at hprev
                                  dsimp [rs_fin]; rw [hrs2_eq]
                                  by_cases hss : s = slot.val
                                  · subst hss
                                    refine ⟨hprev.1, hprev.2.1, hprev.2.2.1, hprev.2.2.2.1, hprev.2.2.2.2.1, ?_,
                                      fun fbi hfbi hfid => ⟨(hprev.2.2.2.2.2.2.1 fbi hfbi hfid).1, fun htr => ?_⟩, hprev.2.2.2.2.2.2.2⟩
                                    · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]; simp only [hlen_tx, hs, ↓reduceIte]; rw [← hrspec_eq]; exact hnb_le
                                    · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]; simp only [hlen_tx, hs, ↓reduceIte]
                                      exact (htx_guard fbi hfbi (by rw [hrspec_eq]; exact hfid) htr).2
                                  · refine ⟨hprev.1, hprev.2.1, hprev.2.2.1, hprev.2.2.2.1, hprev.2.2.2.2.1, ?_,
                                      fun fbi hfbi hfid => ⟨(hprev.2.2.2.2.2.2.1 fbi hfbi hfid).1, fun htr => ?_⟩, hprev.2.2.2.2.2.2.2⟩
                                    · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]; simp only [hlen_tx, hs, hss, ↓reduceIte]; exact hprev.2.2.2.2.2.1
                                    · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]; simp only [hlen_tx, hs, hss, ↓reduceIte]; exact (hprev.2.2.2.2.2.2.1 fbi hfbi hfid).2 htr
                                · exact hbounds.2 k hk s hs
                                · omega
                              · have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                  rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                                rw [hrs_fin_at, ← hrs1_eq]
                                dsimp [rs_fin]; rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]
                                simp only [hlen_tx, hslot_lt_r, ↓reduceIte, hnb_val, hcur_tx_eq]
                              · have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                  rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                                rw [hrs_fin_at]
                                dsimp [rs_fin]; rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]
                                simp only [hlen_tx, hslot_lt_r, ↓reduceIte]; rw [← hrspec_eq]; exact hnb_le
                              · intro fbi hfbi hfid htr
                                have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                  rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                                rw [hrs_fin_at, ← hrs1_eq]
                                dsimp [rs_fin]; rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hrs2_eq, hsi_val]
                                simp only [hlen_tx, hslot_lt_r, ↓reduceIte]
                                exact htx_guard fbi hfbi (by rw [hrspec_eq]; exact hfid) htr
                          step as ⟨o2, ho2⟩
                          cases o2 with
                          | none =>
                            exfalso
                            obtain ⟨fbi, hfbi, hfid⟩ := (hvr r_idx.val hrilt).2.2.2.1
                            exact ho2 fbi hfbi (by rw [hrspec_eq]; exact hfid)
                          | some fbi =>
                            obtain ⟨hfbilt, hfbid⟩ := ho2
                            step as ⟨bs, hbs⟩
                            have hbs_eq : bs = schedule.barriers.val[fbi.val]! := by rw [hbs, getElem!_pos schedule.barriers.val fbi.val hfbilt]
                            cases htr : bs.track_tx_bytes
                            · simp only [Bool.false_eq_true, ↓reduceIte]
                              exact h_commit (fun fbi' hfbi' hfid' htr' => by
                                have heq : fbi' = fbi.val := valid_barriers_unique hvb hfbi' hfbilt (by rw [hfid', hfbid])
                                subst heq; rw [← hbs_eq] at htr'; rw [htr] at htr'; cases htr')
                            · simp only [↓reduceIte]
                              step as ⟨fa, hfa⟩
                              have hfa_eq : fa = rs1.slot_full_arrivals.val[slot.val]! := by rw [hfa, ← hsi_val, getElem!_pos rs1.slot_full_arrivals.val _ hsi_fa]
                              by_cases hfa0 : fa = 0#u32
                              · simp only [hfa0, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                              · simp only [hfa0, ↓reduceIte]
                                step as ⟨fe, hfe⟩
                                have hfe_eq : fe = rs1.slot_full_expected_tx.val[slot.val]! := by rw [hfe, ← hsi_val, getElem!_pos rs1.slot_full_expected_tx.val _ hsi_fe]
                                by_cases hgt : next_slot_bytes > fe
                                · simp only [hgt, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
                                · simp only [hgt, ↓reduceIte]
                                  exact h_commit (fun fbi' _ _ _ => ⟨by rw [← hfa_eq]; scalar_tac, by rw [← hfe_eq]; scalar_tac⟩)
          · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_err _

set_option maxHeartbeats 600000 in
private theorem verify_op_ring_acquire_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (oi : Usize) (st : verify.VerifyWalkState)
    (ring slot : U32) (phase : U8) (for_producer : Bool) (role : U32)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_op_ring_acquire schedule st ring slot phase for_producer role ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () →
        BarrierSlotBounds schedule p.2 ∧
        OpBarrierStep schedule st p.2 (ir.ScheduleOp.RingAcquire ring slot phase for_producer role)) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hrs_len' : st.ring_states.val.length = schedule.rings.length := by simpa [alloc.vec.Vec.length] using hrs_len
  have hweaken : WalkInv schedule caps (oi.val + 1) st :=
    ⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩
  have hweaken_err : ∀ e : verify.VerifyFailure,
      WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
        BarrierSlotBounds schedule st ∧
        OpBarrierStep schedule st st (ir.ScheduleOp.RingAcquire ring slot phase for_producer role)) :=
    fun _ => ⟨hweaken, fun h => by cases h⟩
  unfold verify.verify_op_ring_acquire
  by_cases hmd : st.masked_depth > 0#u32
  · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
  · simp only [hmd, ↓reduceIte]
    step as ⟨or1, hor1⟩; cases or1 with
    | none => simp only [WP.spec_ok]; exact hweaken_err _
    | some r_idx =>
      obtain ⟨hrilt, hrid_eq⟩ := hor1
      have hri_st : r_idx.val < st.ring_states.length := by omega
      step as ⟨rspec, hrspec⟩
      have hrspec_eq : rspec = schedule.rings.val[r_idx.val]! := by rw [hrspec, getElem!_pos schedule.rings.val r_idx.val hrilt]
      step as ⟨ofb, hofb⟩; cases ofb with
      | none => simp only [WP.spec_ok]; exact hweaken_err _
      | some fbi =>
        step as ⟨fb_in, _⟩; cases fb_in
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
        · simp only [↓reduceIte]
          step as ⟨oeb, hoeb⟩; cases oeb with
          | none => simp only [WP.spec_ok]; exact hweaken_err _
          | some ebi =>
            step as ⟨eb_in, _⟩; cases eb_in
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
            · simp only [↓reduceIte]
              have hexp : (if for_producer = true then ok rspec.producer_role else ok rspec.consumer_role) ⦃ er =>
                  (for_producer = true → er = rspec.producer_role) ∧ (for_producer = false → er = rspec.consumer_role) ⦄ := by
                cases for_producer <;> simp [WP.spec_ok]
              apply WP.spec_bind hexp; intro er her
              by_cases hrole : role != er
              · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                have hrole_eq : role = er := by scalar_tac
                step as ⟨rs, back_r, hrs, hback_r⟩
                have hrs_eq : rs = st.ring_states.val[r_idx.val]! := by rw [hrs, getElem!_pos st.ring_states.val r_idx.val (by omega)]
                obtain ⟨hrok, hrst⟩ := hrs_ok r_idx.val hri_st
                rw [← hrs_eq] at hrok hrst
                have hrest_rs : ∀ e : verify.VerifyFailure,
                    WalkInv schedule caps (oi.val + 1) { st with ring_states := back_r rs } ∧
                    ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
                      BarrierSlotBounds schedule { st with ring_states := back_r rs } ∧
                      OpBarrierStep schedule st { st with ring_states := back_r rs } (ir.ScheduleOp.RingAcquire ring slot phase for_producer role)) := by
                  intro _
                  dsimp only [WalkInv]
                  refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                    by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
                  intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                  split_ifs with h1 h2
                  · subst h2; exact ⟨hrok, hrst⟩
                  · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                  · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                by_cases hsg : slot ≥ rs.stages
                · simp only [hsg, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                · simp only [hsg, ↓reduceIte]
                  by_cases hpg : phase > 1#u8
                  · simp only [hpg, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                  · simp only [hpg, ↓reduceIte, lift, bind_ok]
                    have hph_le : phase.val ≤ 1 := by scalar_tac
                    have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                    have hsi : (UScalar.cast .Usize slot).val < rs.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hsg
                    have hslot_lt_r : slot.val < (schedule.rings.val[r_idx.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hsg
                    have hsi_ow : (UScalar.cast .Usize slot).val < rs.slot_owner.length := by rw [hrok.owner_len]; exact hsi
                    have hsi_ad : (UScalar.cast .Usize slot).val < rs.slot_acquire_depth.length := by rw [hrok.depth_len]; exact hsi
                    have hsi_fl : (UScalar.cast .Usize slot).val < rs.slot_filled.length := by rw [hrok.filled_len]; exact hsi
                    have hsi_fw : (UScalar.cast .Usize slot).val < rs.slot_full_waited.length := by rw [hrok.full_waited_len]; exact hsi
                    have hsi_ea : (UScalar.cast .Usize slot).val < rs.slot_empty_arrivals.length := by rw [hrok.empty_arrivals_len]; exact hsi
                    have hsi_ew : (UScalar.cast .Usize slot).val < rs.slot_empty_waited.length := by rw [hrok.empty_waited_len]; exact hsi
                    have hsi_tx : (UScalar.cast .Usize slot).val < rs.slot_tx_bytes.length := by rw [hrok.tx_bytes_len]; exact hsi
                    have hsi_pp : (UScalar.cast .Usize slot).val < rs.prod_phase.length := by rw [hrok.prod_phase_len]; exact hsi
                    have hsi_cp : (UScalar.cast .Usize slot).val < rs.cons_phase.length := by rw [hrok.cons_phase_len]; exact hsi
                    have hwo : (if for_producer = true then ok 1#u8 else ok 2#u8) ⦃ wo =>
                        (for_producer = true → wo.val = 1) ∧ (for_producer = false → wo.val = 2) ⦄ := by
                      cases for_producer <;> simp [WP.spec_ok]
                    apply WP.spec_bind hwo; intro wo hwo_eq
                    step as ⟨ow, how⟩
                    have how_eq : ow = rs.slot_owner.val[slot.val]! := by rw [how, ← hsi_val, getElem!_pos rs.slot_owner.val _ hsi_ow]
                    by_cases how0 : ow != 0#u8
                    · simp only [how0, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                    · simp only [how0, Bool.false_eq_true, ↓reduceIte]
                      have how_zero : ow.val = 0 := by scalar_tac
                      cases for_producer with
                      | false =>
                        simp only [Bool.false_eq_true, ↓reduceIte]
                        step as ⟨fl, hfl⟩
                        have hfl_eq : fl = rs.slot_filled.val[slot.val]! := by rw [hfl, ← hsi_val, getElem!_pos rs.slot_filled.val _ hsi_fl]
                        cases fl
                        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                        · simp only [↓reduceIte]
                          step as ⟨fw, hfw⟩
                          have hfw_eq : fw = rs.slot_full_waited.val[slot.val]! := by rw [hfw, ← hsi_val, getElem!_pos rs.slot_full_waited.val _ hsi_fw]
                          cases fw
                          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                          · simp only [↓reduceIte]
                            step as ⟨cp, hcp⟩
                            have hcp_eq : cp = rs.cons_phase.val[slot.val]! := by rw [hcp, ← hsi_val, getElem!_pos rs.cons_phase.val _ hsi_cp]
                            by_cases hne_cp : cp != phase
                            · simp only [hne_cp, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                            · simp only [hne_cp, Bool.false_eq_true, ↓reduceIte]
                              have hcp_ph : cp = phase := by scalar_tac
                              step as ⟨cp1, back_cp, hcp1, hback_cp⟩
                              have hcp1_eq : cp1 = cp := by rw [hcp1, hcp]
                              step as ⟨_, back_fw, _, hback_fw⟩
                              step as ⟨_, back_ow, _, hback_ow⟩
                              step as ⟨_, back_ad, _, hback_ad⟩
                              let rs_fin : verify.RingState :=
                                { rs with
                                  slot_owner := back_ow wo,
                                  slot_acquire_depth := back_ad st.loop_depth,
                                  slot_full_waited := back_fw false,
                                  cons_phase := back_cp (cp1 ^^^ 1#u8) }
                              have hrok_fin : RingStateOk rs_fin := by
                                dsimp only [rs_fin]
                                exact { hrok with
                                  owner_len := by simp [alloc.vec.Vec.length, hback_ow, alloc.vec.Vec.set_val_eq, show rs.slot_owner.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.owner_len],
                                  depth_len := by simp [alloc.vec.Vec.length, hback_ad, alloc.vec.Vec.set_val_eq, show rs.slot_acquire_depth.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.depth_len],
                                  full_waited_len := by simp [alloc.vec.Vec.length, hback_fw, alloc.vec.Vec.set_val_eq, show rs.slot_full_waited.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.full_waited_len],
                                  cons_phase_len := by simp [alloc.vec.Vec.length, hback_cp, alloc.vec.Vec.set_val_eq, show rs.cons_phase.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.cons_phase_len] }
                              dsimp only [WalkInv]
                              refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                                by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                              · intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                                split_ifs with h1 h2
                                · subst h2; exact ⟨hrok_fin, hrst⟩
                                · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                                · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                              · dsimp only [BarrierSlotBounds, OpBarrierStep]
                                refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                                  ⟨r_idx.val, hrilt, hrid_eq, hslot_lt_r, hph_le, by rw [← hrs_eq, ← how_eq]; exact how_zero,
                                   (fun h => by cases h), fun _ => ?_⟩⟩
                                · rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                                  split_ifs with h1 h2
                                  · subst h2
                                    have hprev := hbounds.2 r_idx.val hk s hs
                                    rw [← hrs_eq] at hprev
                                    dsimp [rs_fin]
                                    have hlen_cp : rs.cons_phase.val.length = (schedule.rings.val[r_idx.val]!).stages.val := by
                                      rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.cons_phase_len
                                    refine ⟨hprev.1, hprev.2.1, hprev.2.2.1, ?_, hprev.2.2.2.2.1, hprev.2.2.2.2.2.1, hprev.2.2.2.2.2.2.1, hprev.2.2.2.2.2.2.2⟩
                                    rw [hback_cp, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                                    split_ifs with hs1 hs2
                                    · subst hs2; exact u8_xor_one_le_one (by rw [hcp1_eq, hcp_ph]; exact hph_le)
                                    · exact hprev.2.2.2.1
                                    · omega
                                  · exact hbounds.2 k hk s hs
                                  · omega
                                · have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                    rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                                  rw [hrs_fin_at, ← hrs_eq]
                                  have hlen_ow : rs.slot_owner.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.owner_len
                                  refine ⟨by rw [← hrspec_eq, hrole_eq]; exact her.2 rfl, hfl_eq.symm, hfw_eq.symm,
                                    by rw [← hcp_eq]; exact hcp_ph, ?_⟩
                                  dsimp [rs_fin]; rw [hback_ow, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp [hlen_ow, u32_lt_of_not_ge hsg, hwo_eq.2 rfl]
                      | true =>
                        simp only [↓reduceIte]
                        step as ⟨fl, hfl⟩
                        have hfl_eq : fl = rs.slot_filled.val[slot.val]! := by rw [hfl, ← hsi_val, getElem!_pos rs.slot_filled.val _ hsi_fl]
                        cases fl
                        · simp only [Bool.false_eq_true, ↓reduceIte]
                          step as ⟨ew, hew⟩
                          have hew_eq : ew = rs.slot_empty_waited.val[slot.val]! := by rw [hew, ← hsi_val, getElem!_pos rs.slot_empty_waited.val _ hsi_ew]
                          cases ew
                          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                          · simp only [↓reduceIte]
                            step as ⟨ea, hea⟩
                            have hea_eq : ea = rs.slot_empty_arrivals.val[slot.val]! := by rw [hea, ← hsi_val, getElem!_pos rs.slot_empty_arrivals.val _ hsi_ea]
                            by_cases hea0 : ea != 0#u32
                            · simp only [hea0, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                            · simp only [hea0, Bool.false_eq_true, ↓reduceIte]
                              have hea_zero : ea.val = 0 := by scalar_tac
                              step as ⟨pp, hpp⟩
                              have hpp_eq : pp = rs.prod_phase.val[slot.val]! := by rw [hpp, ← hsi_val, getElem!_pos rs.prod_phase.val _ hsi_pp]
                              by_cases hne_pp : pp != phase
                              · simp only [hne_pp, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                              · simp only [hne_pp, Bool.false_eq_true, ↓reduceIte]
                                have hpp_ph : pp = phase := by scalar_tac
                                step as ⟨pp1, back_pp, hpp1, hback_pp⟩
                                have hpp1_eq : pp1 = pp := by rw [hpp1, hpp]
                                step as ⟨_, back_tx, _, hback_tx⟩
                                step as ⟨_, back_fw, _, hback_fw⟩
                                step as ⟨_, back_ew, _, hback_ew⟩
                                step as ⟨_, back_ow, _, hback_ow⟩
                                step as ⟨_, back_ad, _, hback_ad⟩
                                let rs_fin : verify.RingState :=
                                  { rs with
                                    slot_owner := back_ow wo,
                                    slot_acquire_depth := back_ad st.loop_depth,
                                    slot_full_waited := back_fw false,
                                    slot_tx_bytes := back_tx 0#u64,
                                    slot_empty_waited := back_ew false,
                                    prod_phase := back_pp (pp1 ^^^ 1#u8) }
                                have hrok_fin : RingStateOk rs_fin := by
                                  dsimp only [rs_fin]
                                  exact { hrok with
                                    owner_len := by simp [alloc.vec.Vec.length, hback_ow, alloc.vec.Vec.set_val_eq, show rs.slot_owner.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.owner_len],
                                    depth_len := by simp [alloc.vec.Vec.length, hback_ad, alloc.vec.Vec.set_val_eq, show rs.slot_acquire_depth.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.depth_len],
                                    full_waited_len := by simp [alloc.vec.Vec.length, hback_fw, alloc.vec.Vec.set_val_eq, show rs.slot_full_waited.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.full_waited_len],
                                    tx_bytes_len := by simp [alloc.vec.Vec.length, hback_tx, alloc.vec.Vec.set_val_eq, show rs.slot_tx_bytes.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len],
                                    empty_waited_len := by simp [alloc.vec.Vec.length, hback_ew, alloc.vec.Vec.set_val_eq, show rs.slot_empty_waited.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.empty_waited_len],
                                    prod_phase_len := by simp [alloc.vec.Vec.length, hback_pp, alloc.vec.Vec.set_val_eq, show rs.prod_phase.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.prod_phase_len] }
                                dsimp only [WalkInv]
                                refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                                  by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                                · intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                                  split_ifs with h1 h2
                                  · subst h2; exact ⟨hrok_fin, hrst⟩
                                  · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                                  · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                                · dsimp only [BarrierSlotBounds, OpBarrierStep]
                                  refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                                    ⟨r_idx.val, hrilt, hrid_eq, hslot_lt_r, hph_le, by rw [← hrs_eq, ← how_eq]; exact how_zero,
                                     fun _ => ?_, (fun h => by cases h)⟩⟩
                                  · rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                                    split_ifs with h1 h2
                                    · subst h2
                                      have hprev := hbounds.2 r_idx.val hk s hs
                                      rw [← hrs_eq] at hprev
                                      dsimp [rs_fin]
                                      have hlen_pp : rs.prod_phase.val.length = (schedule.rings.val[r_idx.val]!).stages.val := by
                                        rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.prod_phase_len
                                      have hlen_tx : rs.slot_tx_bytes.val.length = (schedule.rings.val[r_idx.val]!).stages.val := by
                                        rw [← hrst]; simpa [alloc.vec.Vec.length] using hrok.tx_bytes_len
                                      by_cases hss : s = slot.val
                                      · subst hss
                                        refine ⟨hprev.1, hprev.2.1, ?_, hprev.2.2.2.1, hprev.2.2.2.2.1, ?_,
                                          fun fbi hfbi hfid => ⟨(hprev.2.2.2.2.2.2.1 fbi hfbi hfid).1, fun _ => ?_⟩, hprev.2.2.2.2.2.2.2⟩
                                        · rw [hback_pp, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hlen_pp, hs, ↓reduceIte]; exact u8_xor_one_le_one (by rw [hpp1_eq, hpp_ph]; exact hph_le)
                                        · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hlen_tx, hs, ↓reduceIte]; exact Nat.zero_le _
                                        · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hlen_tx, hs, ↓reduceIte]; exact Nat.zero_le _
                                      · refine ⟨hprev.1, hprev.2.1, ?_, hprev.2.2.2.1, hprev.2.2.2.2.1, ?_,
                                          fun fbi hfbi hfid => ⟨(hprev.2.2.2.2.2.2.1 fbi hfbi hfid).1, fun htr => ?_⟩, hprev.2.2.2.2.2.2.2⟩
                                        · rw [hback_pp, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hlen_pp, hs, hss, ↓reduceIte]; exact hprev.2.2.1
                                        · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hlen_tx, hs, hss, ↓reduceIte]; exact hprev.2.2.2.2.2.1
                                        · rw [hback_tx, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp only [hlen_tx, hs, hss, ↓reduceIte]; exact (hprev.2.2.2.2.2.2.1 fbi hfbi hfid).2 htr
                                    · exact hbounds.2 k hk s hs
                                    · omega
                                  · have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                      rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                                    rw [hrs_fin_at, ← hrs_eq]
                                    have hlen_ow : rs.slot_owner.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.owner_len
                                    have hlen_ew : rs.slot_empty_waited.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.empty_waited_len
                                    refine ⟨by rw [← hrspec_eq, hrole_eq]; exact her.1 rfl, hfl_eq.symm, hew_eq.symm,
                                      by rw [← hea_eq]; exact hea_zero, by rw [← hpp_eq]; exact hpp_ph, ?_, ?_⟩
                                    · dsimp [rs_fin]; rw [hback_ow, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp [hlen_ow, u32_lt_of_not_ge hsg, hwo_eq.1 rfl]
                                    · dsimp [rs_fin]; rw [hback_ew, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp [hlen_ew, u32_lt_of_not_ge hsg]
                        · simp only [↓reduceIte, WP.spec_ok]; exact hrest_rs _

set_option maxHeartbeats 600000 in
private theorem verify_op_ring_release_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (oi : Usize) (st : verify.VerifyWalkState)
    (ring slot : U32) (for_producer : Bool) (role : U32)
    (hvb : ValidBarriers schedule)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_op_ring_release schedule st ring slot for_producer role ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () →
        BarrierSlotBounds schedule p.2 ∧
        OpBarrierStep schedule st p.2 (ir.ScheduleOp.RingRelease ring slot for_producer role)) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hrs_len' : st.ring_states.val.length = schedule.rings.length := by simpa [alloc.vec.Vec.length] using hrs_len
  have hweaken : WalkInv schedule caps (oi.val + 1) st :=
    ⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩
  have hweaken_err : ∀ e : verify.VerifyFailure,
      WalkInv schedule caps (oi.val + 1) st ∧
      ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
        BarrierSlotBounds schedule st ∧
        OpBarrierStep schedule st st (ir.ScheduleOp.RingRelease ring slot for_producer role)) :=
    fun _ => ⟨hweaken, fun h => by cases h⟩
  unfold verify.verify_op_ring_release
  by_cases hmd : st.masked_depth > 0#u32
  · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
  · simp only [hmd, ↓reduceIte]
    step as ⟨or1, hor1⟩; cases or1 with
    | none => simp only [WP.spec_ok]; exact hweaken_err _
    | some r_idx =>
      obtain ⟨hrilt, hrid_eq⟩ := hor1
      have hri_st : r_idx.val < st.ring_states.length := by omega
      step as ⟨rspec, hrspec⟩
      have hrspec_eq : rspec = schedule.rings.val[r_idx.val]! := by rw [hrspec, getElem!_pos schedule.rings.val r_idx.val hrilt]
      step as ⟨ofb, hofb⟩; cases ofb with
      | none => simp only [WP.spec_ok]; exact hweaken_err _
      | some fbi =>
        obtain ⟨hfbilt, hfbid⟩ := hofb
        step as ⟨fb_in, _⟩; cases fb_in
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
        · simp only [↓reduceIte]
          step as ⟨oeb, _⟩; cases oeb with
          | none => simp only [WP.spec_ok]; exact hweaken_err _
          | some ebi =>
            step as ⟨eb_in, _⟩; cases eb_in
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
            · simp only [↓reduceIte]
              have hexp : (if for_producer = true then ok rspec.producer_role else ok rspec.consumer_role) ⦃ er =>
                  (for_producer = true → er = rspec.producer_role) ∧ (for_producer = false → er = rspec.consumer_role) ⦄ := by
                cases for_producer <;> simp [WP.spec_ok]
              apply WP.spec_bind hexp; intro er her
              by_cases hrole : role != er
              · simp only [hrole, ↓reduceIte, WP.spec_ok]; exact hweaken_err _
              · simp only [hrole, Bool.false_eq_true, ↓reduceIte]
                have hrole_eq : role = er := by scalar_tac
                step as ⟨rs, back_r, hrs, hback_r⟩
                have hrs_eq : rs = st.ring_states.val[r_idx.val]! := by rw [hrs, getElem!_pos st.ring_states.val r_idx.val (by omega)]
                obtain ⟨hrok, hrst⟩ := hrs_ok r_idx.val hri_st
                rw [← hrs_eq] at hrok hrst
                have hrest_rs : ∀ e : verify.VerifyFailure,
                    WalkInv schedule caps (oi.val + 1) { st with ring_states := back_r rs } ∧
                    ((core.result.Result.Err e : core.result.Result Unit verify.VerifyFailure) = core.result.Result.Ok () →
                      BarrierSlotBounds schedule { st with ring_states := back_r rs } ∧
                      OpBarrierStep schedule st { st with ring_states := back_r rs } (ir.ScheduleOp.RingRelease ring slot for_producer role)) := by
                  intro _
                  dsimp only [WalkInv]
                  refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                    by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
                  intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                  split_ifs with h1 h2
                  · subst h2; exact ⟨hrok, hrst⟩
                  · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                  · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                by_cases hsg : slot ≥ rs.stages
                · simp only [hsg, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                · simp only [hsg, ↓reduceIte, lift, bind_ok]
                  have hsi_val : (UScalar.cast .Usize slot).val = slot.val := cast_u32_usize slot
                  have hsi : (UScalar.cast .Usize slot).val < rs.stages.val := by rw [hsi_val]; exact u32_lt_of_not_ge hsg
                  have hslot_lt_r : slot.val < (schedule.rings.val[r_idx.val]!).stages.val := by rw [← hrst]; exact u32_lt_of_not_ge hsg
                  have hsi_ow : (UScalar.cast .Usize slot).val < rs.slot_owner.length := by rw [hrok.owner_len]; exact hsi
                  have hsi_ad : (UScalar.cast .Usize slot).val < rs.slot_acquire_depth.length := by rw [hrok.depth_len]; exact hsi
                  have hsi_fl : (UScalar.cast .Usize slot).val < rs.slot_filled.length := by rw [hrok.filled_len]; exact hsi
                  have hsi_fw : (UScalar.cast .Usize slot).val < rs.slot_full_waited.length := by rw [hrok.full_waited_len]; exact hsi
                  have hsi_fa : (UScalar.cast .Usize slot).val < rs.slot_full_arrivals.length := by rw [hrok.full_arrivals_len]; exact hsi
                  have hsi_tx : (UScalar.cast .Usize slot).val < rs.slot_tx_bytes.length := by rw [hrok.tx_bytes_len]; exact hsi
                  have hsi_fe : (UScalar.cast .Usize slot).val < rs.slot_full_expected_tx.length := by rw [hrok.full_expected_tx_len]; exact hsi
                  have hsi_ew : (UScalar.cast .Usize slot).val < rs.slot_empty_waited.length := by rw [hrok.empty_waited_len]; exact hsi
                  have heo : (if for_producer = true then ok 1#u8 else ok 2#u8) ⦃ eo =>
                      (for_producer = true → eo.val = 1) ∧ (for_producer = false → eo.val = 2) ⦄ := by
                    cases for_producer <;> simp [WP.spec_ok]
                  apply WP.spec_bind heo; intro eo heo_eq
                  step as ⟨ow, how⟩
                  have how_eq : ow = rs.slot_owner.val[slot.val]! := by rw [how, ← hsi_val, getElem!_pos rs.slot_owner.val _ hsi_ow]
                  by_cases how_ne : ow != eo
                  · simp only [how_ne, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                  · simp only [how_ne, Bool.false_eq_true, ↓reduceIte]
                    have how_eo : ow.val = eo.val := by scalar_tac
                    step as ⟨ad, _⟩
                    by_cases had_ne : ad != st.loop_depth
                    · simp only [had_ne, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                    · simp only [had_ne, Bool.false_eq_true, ↓reduceIte]
                      cases for_producer with
                      | false =>
                        simp only [Bool.false_eq_true, ↓reduceIte]
                        step as ⟨_, back_ow, _, hback_ow⟩
                        step as ⟨_, back_fl, _, hback_fl⟩
                        by_cases hsame : rspec.producer_role = rspec.consumer_role
                        · simp only [hsame, ↓reduceIte]
                          step as ⟨_, back_ew, _, hback_ew⟩
                          let rs_fin : verify.RingState :=
                            { rs with slot_owner := back_ow 0#u8, slot_filled := back_fl false, slot_empty_waited := back_ew true }
                          have hrok_fin : RingStateOk rs_fin := by
                            dsimp only [rs_fin]
                            exact { hrok with
                              owner_len := by simp [alloc.vec.Vec.length, hback_ow, alloc.vec.Vec.set_val_eq, show rs.slot_owner.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.owner_len],
                              filled_len := by simp [alloc.vec.Vec.length, hback_fl, alloc.vec.Vec.set_val_eq, show rs.slot_filled.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.filled_len],
                              empty_waited_len := by simp [alloc.vec.Vec.length, hback_ew, alloc.vec.Vec.set_val_eq, show rs.slot_empty_waited.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.empty_waited_len] }
                          dsimp only [WalkInv]
                          refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                            by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                          · intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                            split_ifs with h1 h2
                            · subst h2; exact ⟨hrok_fin, hrst⟩
                            · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                            · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                          · dsimp only [BarrierSlotBounds, OpBarrierStep]
                            have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                              rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                            refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                              ⟨r_idx.val, hrilt, hrid_eq, hslot_lt_r, (fun h => by cases h), fun _ => ?_, ?_, ?_⟩⟩
                            · rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                              split_ifs with h1 h2
                              · subst h2; have hprev := hbounds.2 r_idx.val hk s hs; rw [← hrs_eq] at hprev; exact hprev
                              · exact hbounds.2 k hk s hs
                              · omega
                            · rw [hrs_fin_at, ← hrs_eq]
                              have hlen_ew : rs.slot_empty_waited.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.empty_waited_len
                              refine ⟨by rw [← hrspec_eq, hrole_eq]; exact her.2 rfl,
                                by rw [← how_eq, how_eo]; exact heo_eq.2 rfl,
                                fun _ => by dsimp [rs_fin]; rw [hback_ew, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]; simp [hlen_ew, u32_lt_of_not_ge hsg],
                                fun hne => absurd (by rw [← hrspec_eq]; exact hsame) hne⟩
                            · rw [hrs_fin_at]; dsimp [rs_fin]; rw [hback_ow, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                              have hlen_ow : rs.slot_owner.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.owner_len
                              simp [hlen_ow, u32_lt_of_not_ge hsg]
                            · rw [hrs_fin_at]; dsimp [rs_fin]; rw [hback_fl, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                              have hlen_fl : rs.slot_filled.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.filled_len
                              simp [hlen_fl, u32_lt_of_not_ge hsg]
                        · simp only [hsame, ↓reduceIte, WP.spec_ok]
                          let rs_fin : verify.RingState := { rs with slot_owner := back_ow 0#u8, slot_filled := back_fl false }
                          have hrok_fin : RingStateOk rs_fin := by
                            dsimp only [rs_fin]
                            exact { hrok with
                              owner_len := by simp [alloc.vec.Vec.length, hback_ow, alloc.vec.Vec.set_val_eq, show rs.slot_owner.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.owner_len],
                              filled_len := by simp [alloc.vec.Vec.length, hback_fl, alloc.vec.Vec.set_val_eq, show rs.slot_filled.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.filled_len] }
                          dsimp only [WalkInv]
                          refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                            by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                          · intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                            split_ifs with h1 h2
                            · subst h2; exact ⟨hrok_fin, hrst⟩
                            · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                            · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                          · dsimp only [BarrierSlotBounds, OpBarrierStep]
                            have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                              rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                            refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                              ⟨r_idx.val, hrilt, hrid_eq, hslot_lt_r, (fun h => by cases h), fun _ => ?_, ?_, ?_⟩⟩
                            · rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                              split_ifs with h1 h2
                              · subst h2; have hprev := hbounds.2 r_idx.val hk s hs; rw [← hrs_eq] at hprev; exact hprev
                              · exact hbounds.2 k hk s hs
                              · omega
                            · rw [hrs_fin_at, ← hrs_eq]
                              refine ⟨by rw [← hrspec_eq, hrole_eq]; exact her.2 rfl,
                                by rw [← how_eq, how_eo]; exact heo_eq.2 rfl,
                                fun heq => absurd (by rw [hrspec_eq]; exact heq) hsame,
                                fun _ => rfl⟩
                            · rw [hrs_fin_at]; dsimp [rs_fin]; rw [hback_ow, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                              have hlen_ow : rs.slot_owner.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.owner_len
                              simp [hlen_ow, u32_lt_of_not_ge hsg]
                            · rw [hrs_fin_at]; dsimp [rs_fin]; rw [hback_fl, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                              have hlen_fl : rs.slot_filled.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.filled_len
                              simp [hlen_fl, u32_lt_of_not_ge hsg]
                      | true =>
                        simp only [↓reduceIte]
                        have h_rel_commit :
                            (rs.slot_full_waited.val[slot.val]! = true ∨
                              ∀ fbi' < schedule.barriers.length, (schedule.barriers.val[fbi']!).id = rspec.full_barrier →
                                rs.slot_full_arrivals.val[slot.val]! = (schedule.barriers.val[fbi']!).expected_arrivals ∧
                                ((schedule.barriers.val[fbi']!).track_tx_bytes = true →
                                  rs.slot_tx_bytes.val[slot.val]! = rs.slot_full_expected_tx.val[slot.val]!)) →
                            (do
                              let (_, index_mut_back1) ← rs.slot_owner.index_mut_usize (UScalar.cast .Usize slot)
                              let (_, index_mut_back2) ← rs.slot_filled.index_mut_usize (UScalar.cast .Usize slot)
                              ok ((core.result.Result.Ok () : core.result.Result Unit verify.VerifyFailure),
                                { st with ring_states := back_r { rs with slot_owner := index_mut_back1 0#u8, slot_filled := index_mut_back2 true } })) ⦃ p =>
                              WalkInv schedule caps (oi.val + 1) p.2 ∧
                              (p.1 = core.result.Result.Ok () →
                                BarrierSlotBounds schedule p.2 ∧
                                OpBarrierStep schedule st p.2 (ir.ScheduleOp.RingRelease ring slot true role)) ⦄ := by
                          intro hprod_ok
                          step as ⟨_, back_ow, _, hback_ow⟩
                          step as ⟨_, back_fl, _, hback_fl⟩
                          let rs_fin : verify.RingState := { rs with slot_owner := back_ow 0#u8, slot_filled := back_fl true }
                          have hrok_fin : RingStateOk rs_fin := by
                            dsimp only [rs_fin]
                            exact { hrok with
                              owner_len := by simp [alloc.vec.Vec.length, hback_ow, alloc.vec.Vec.set_val_eq, show rs.slot_owner.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.owner_len],
                              filled_len := by simp [alloc.vec.Vec.length, hback_fl, alloc.vec.Vec.set_val_eq, show rs.slot_filled.val.length = rs.stages.val by simpa [alloc.vec.Vec.length] using hrok.filled_len] }
                          dsimp only [WalkInv]
                          refine ⟨⟨hbi_len, by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'], ?_, hpeak,
                            by omega, by omega, by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => ?_⟩
                          · intro k hk; rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                            split_ifs with h1 h2
                            · subst h2; exact ⟨hrok_fin, hrst⟩
                            · exact hrs_ok k (by simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq, hrs_len'] at hk; omega)
                            · simp [alloc.vec.Vec.length, hback_r, alloc.vec.Vec.set_val_eq] at hk; omega
                          · dsimp only [BarrierSlotBounds, OpBarrierStep]
                            refine ⟨⟨hbounds.1, fun k hk s hs => ?_⟩,
                              ⟨r_idx.val, hrilt, hrid_eq, hslot_lt_r, fun _ => ?_, (fun h => by cases h), ?_, ?_⟩⟩
                            · rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]
                              split_ifs with h1 h2
                              · subst h2; have hprev := hbounds.2 r_idx.val hk s hs; rw [← hrs_eq] at hprev; exact hprev
                              · exact hbounds.2 k hk s hs
                              · omega
                            · rw [← hrs_eq]
                              refine ⟨by rw [← hrspec_eq, hrole_eq]; exact her.1 rfl,
                                by rw [← how_eq, how_eo]; exact heo_eq.1 rfl, ?_⟩
                              simpa [← hrspec_eq] using hprod_ok
                            · have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                              rw [hrs_fin_at]; dsimp [rs_fin]; rw [hback_ow, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                              have hlen_ow : rs.slot_owner.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.owner_len
                              simp [hlen_ow, u32_lt_of_not_ge hsg]
                            · have hrs_fin_at : (back_r rs_fin).val[r_idx.val]! = rs_fin := by
                                rw [hback_r, alloc.vec.Vec.set_val_eq, list_get!_set_v]; simp [hrs_len', hrilt]
                              rw [hrs_fin_at]; dsimp [rs_fin]; rw [hback_fl, alloc.vec.Vec.set_val_eq, list_get!_set_v, hsi_val]
                              have hlen_fl : rs.slot_filled.val.length = rs.stages.val := by simpa [alloc.vec.Vec.length] using hrok.filled_len
                              simp [hlen_fl, u32_lt_of_not_ge hsg]
                        step as ⟨fw, hfw⟩
                        have hfw_eq : fw = rs.slot_full_waited.val[slot.val]! := by rw [hfw, ← hsi_val, getElem!_pos rs.slot_full_waited.val _ hsi_fw]
                        cases fw
                        · simp only [Bool.false_eq_true, ↓reduceIte]
                          step as ⟨fb, hfb⟩
                          have hfb_eq : fb = schedule.barriers.val[fbi.val]! := by rw [hfb, getElem!_pos schedule.barriers.val fbi.val hfbilt]
                          step as ⟨fa, hfa⟩
                          have hfa_eq : fa = rs.slot_full_arrivals.val[slot.val]! := by rw [hfa, ← hsi_val, getElem!_pos rs.slot_full_arrivals.val _ hsi_fa]
                          by_cases hne_fa : fa != fb.expected_arrivals
                          · simp only [hne_fa, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                          · simp only [hne_fa, Bool.false_eq_true, ↓reduceIte]
                            have hfa_exp : fa = fb.expected_arrivals := by scalar_tac
                            cases htr : fb.track_tx_bytes
                            · simp only [Bool.false_eq_true, ↓reduceIte]
                              exact h_rel_commit (Or.inr (fun fbi' hfbi' hfid' => by
                                have heq : fbi' = fbi.val := valid_barriers_unique hvb hfbi' hfbilt (by rw [hfid', hfbid])
                                subst heq
                                refine ⟨by rw [← hfa_eq, ← hfb_eq]; exact hfa_exp, fun htr' => by rw [← hfb_eq] at htr'; rw [htr] at htr'; cases htr'⟩))
                            · simp only [↓reduceIte]
                              step as ⟨tx_c, htx_c⟩
                              step as ⟨tx_e, htx_e⟩
                              have htx_c_eq : tx_c = rs.slot_tx_bytes.val[slot.val]! := by rw [htx_c, ← hsi_val, getElem!_pos rs.slot_tx_bytes.val _ hsi_tx]
                              have htx_e_eq : tx_e = rs.slot_full_expected_tx.val[slot.val]! := by rw [htx_e, ← hsi_val, getElem!_pos rs.slot_full_expected_tx.val _ hsi_fe]
                              by_cases hne_tx : tx_c != tx_e
                              · simp only [hne_tx, ↓reduceIte, WP.spec_ok]; exact hrest_rs _
                              · simp only [hne_tx, Bool.false_eq_true, ↓reduceIte]
                                exact h_rel_commit (Or.inr (fun fbi' hfbi' hfid' => by
                                  have heq : fbi' = fbi.val := valid_barriers_unique hvb hfbi' hfbilt (by rw [hfid', hfbid])
                                  subst heq
                                  refine ⟨by rw [← hfa_eq, ← hfb_eq]; exact hfa_exp, fun _ => by rw [← htx_c_eq, ← htx_e_eq]; scalar_tac⟩))
                        · simp only [↓reduceIte]
                          exact h_rel_commit (Or.inl hfw_eq.symm)

set_option maxHeartbeats 800000 in
/-- Helper: `verify_one_op` is panic-free, preserves `WalkInv`, and on `Ok ()` preserves
`BarrierSlotBounds` and certifies `OpBarrierStep`. -/
private theorem verify_one_op_spec
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities) (cluster_ctas : U32)
    (oi : Usize) (st : verify.VerifyWalkState)
    (hoilt : oi.val < schedule.ops.length)
    (hslots_fit : schedule.ops.length * totalRingSlots schedule ≤ Usize.max)
    (hvb : ValidBarriers schedule) (hvr : ValidRings schedule)
    (hinv : WalkInv schedule caps oi.val st)
    (hbounds : BarrierSlotBounds schedule st) :
    verify.verify_one_op schedule caps cluster_ctas oi st ⦃ p =>
      WalkInv schedule caps (oi.val + 1) p.2 ∧
      (p.1 = core.result.Result.Ok () →
        BarrierSlotBounds schedule p.2 ∧
        OpBarrierStep schedule st p.2 (schedule.ops.val[oi.val]!)) ⦄ := by
  obtain ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ := hinv
  have hops_max : schedule.ops.length ≤ Usize.max := schedule.ops.property
  have hbi_len0 : st.barrier_inited.length = schedule.barriers.length := hbi_len.1
  have hba_len : st.barrier_arrivals.length = schedule.barriers.length := hbi_len.2.1
  have hbe_len : st.barrier_expected_tx.length = schedule.barriers.length := hbi_len.2.2.1
  have hbc_len : st.barrier_credited_tx.length = schedule.barriers.length := hbi_len.2.2.2.1
  have hbe_len' : st.barrier_expected_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbe_len
  have hbc_len' : st.barrier_credited_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbc_len
  have hrings_len' : schedule.rings.val.length = schedule.rings.length := rfl
  have hbp_len : st.barrier_phase.length = schedule.barriers.length := hbi_len.2.2.2.2
  have hbi_len' : st.barrier_inited.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbi_len0
  have hrs_len' : st.ring_states.val.length = schedule.rings.length := by simpa [alloc.vec.Vec.length] using hrs_len
  have htrs_le : totalRingSlots schedule ≤ Usize.max := by
    have h1 : 1 * totalRingSlots schedule ≤ schedule.ops.length * totalRingSlots schedule :=
      Nat.mul_le_mul_right _ (by omega)
    omega
  have htrs_eq : st.total_ring_slots.val = totalRingSlots schedule := by omega
  have hsum_part : ∀ k ≤ schedule.rings.length,
      ((schedule.rings.val.take k).map (fun r => r.stages.val)).sum ≤ totalRingSlots schedule := by
    intro k hk
    unfold totalRingSlots
    have hsp : schedule.rings.val = schedule.rings.val.take k ++ schedule.rings.val.drop k :=
      (List.take_append_drop k _).symm
    conv_rhs => rw [hsp, List.map_append, List.sum_append]
    omega
  have hstep_sum : ∀ k (hk : k < schedule.rings.length),
      ((schedule.rings.val.take (k + 1)).map (fun r => r.stages.val)).sum =
      ((schedule.rings.val.take k).map (fun r => r.stages.val)).sum + (schedule.rings.val[k]!).stages.val := by
    intro k hk
    have hk' : k < schedule.rings.val.length := by simpa [alloc.vec.Vec.length] using hk
    rw [List.take_succ_eq_append_getElem hk', List.map_append, List.sum_append,
        List.map_singleton, List.sum_singleton, getElem!_pos schedule.rings.val k hk']
  have hweaken : WalkInv schedule caps (oi.val + 1) st :=
    ⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
     le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩
  have hweaken_triv : ∀ {P : Prop},
      WalkInv schedule caps (oi.val + 1) st ∧ (P → BarrierSlotBounds schedule st) :=
    ⟨hweaken, fun _ => hbounds⟩
  have hweaken_triv_t : ∀ {P : Prop},
      WalkInv schedule caps (oi.val + 1) st ∧ (P → BarrierSlotBounds schedule st ∧ True) :=
    ⟨hweaken, fun _ => ⟨hbounds, trivial⟩⟩
  unfold verify.verify_one_op
  apply WP.spec_bind (vec_index_v schedule.ops oi hoilt)
  intro so hso
  have hso_eq : so = schedule.ops.val[oi.val]! := by rw [hso, getElem!_pos schedule.ops.val oi.val hoilt]
  rw [← hso_eq]
  apply WP.spec_bind (op_role_spec so)
  intro op_role _
  apply WP.spec_bind (find_role_index_spec schedule op_role)
  intro o_r _
  cases o_r with
  | none =>
    simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte, WP.spec_ok]
    exact ⟨hweaken, fun h => by cases h⟩
  | some _ =>
    simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
    cases so with
    | BarrierInit barrier _ =>
      dsimp only [OpBarrierStep]
      by_cases hmd : st.masked_depth > 0#u32
      · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_triv_t
      · simp only [hmd, ↓reduceIte]
        step as ⟨o1, ho1⟩
        cases o1 with
        | none => simp only [WP.spec_ok]; exact hweaken_triv
        | some bi =>
          by_cases hld : st.loop_depth > 0#u32
          · simp only [hld, ↓reduceIte, WP.spec_ok]; exact hweaken_triv
          · simp only [hld, ↓reduceIte]
            step as ⟨b1, _⟩
            cases b1
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨_, back, _, hback⟩
              simp only [WalkInv]
              exact ⟨⟨⟨by simp [alloc.vec.Vec.length, hback, alloc.vec.Vec.set_val_eq, hbi_len'],
                hba_len, hbe_len, hbc_len, hbp_len⟩, hrs_len, hrs_ok, hpeak, by omega, by omega,
                by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩,
                fun _ => hbounds⟩
            · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_triv
    | BarrierArrive barrier role scope slot tx_bytes masked_drain =>
      dsimp only
      exact verify_op_barrier_arrive_spec schedule caps oi st barrier role slot scope tx_bytes masked_drain hvb hvr
        ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ hbounds
    | BarrierWait barrier role scope slot phase =>
      dsimp only
      exact verify_op_barrier_wait_spec schedule caps oi st barrier role scope slot phase hvb hvr
        ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ hbounds
    | AsyncCopy src dst ring slot bytes role mcast =>
      dsimp only
      exact verify_op_async_copy_spec schedule caps cluster_ctas oi st src dst ring slot bytes role mcast hvb hvr
        ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ hbounds
    | GenericStore dst space _ =>
      dsimp only [OpBarrierStep]
      step as ⟨r1, hr1⟩; cases r1 with
      | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]; exact hweaken
      | Ok idx =>
        simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
        step as ⟨tv, _⟩; step as ⟨ne_s⟩; cases ne_s
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨eq_s⟩; cases eq_s
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_triv
          · simp only [↓reduceIte, WP.spec_ok, WalkInv]
            exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
        · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_triv
    | ProxyFence space _ _ =>
      dsimp only [OpBarrierStep]
      by_cases hmd : st.masked_depth > 0#u32
      · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_triv_t
      · simp only [hmd, ↓reduceIte]
        step as ⟨eq_s⟩; cases eq_s
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_triv
        · simp only [↓reduceIte, WP.spec_ok, WalkInv]
          exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
            le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
    | RingAcquire ring slot phase for_producer role =>
      dsimp only
      exact verify_op_ring_acquire_spec schedule caps oi st ring slot phase for_producer role
        ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ hbounds
    | RingRelease ring slot for_producer role =>
      dsimp only
      exact verify_op_ring_release_spec schedule caps oi st ring slot for_producer role hvb
        ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ hbounds
    | TmemAlloc aid cols cg _ =>
      dsimp only [OpBarrierStep]
      apply WP.spec_mono (verify_op_tmem_alloc_spec schedule caps cluster_ctas oi st aid cols cg hoilt
        ⟨hbi_len, hrs_len, hrs_ok, hpeak, hta_len, hss_len, hlts_len, hrbs_le, hlfs_len, htrs⟩ hbounds)
      intro p hp
      exact ⟨hp.1, fun hok => ⟨hp.2 hok, trivial⟩⟩
    | ClusterPeerRelease aid scope _ =>
      dsimp only [OpBarrierStep]
      step as ⟨ne_cl⟩
      cases ne_cl
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hmd : st.masked_depth > 0#u32
        · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_triv
        · simp only [hmd, ↓reduceIte]
          unfold verify.verify_one_op_loop0
          apply WP.spec_bind
            (loop.spec_decr_nat
              (fun (s : alloc.vec.Vec verify.ActiveTmem × Bool × Usize) => s.1.length - s.2.2.val)
              (fun s => s.1.length = st.tmem_allocs.length ∧ s.2.2.val ≤ s.1.length)
              (fun p => p.1.length = st.tmem_allocs.length) _ _
              (by
                rintro ⟨v, f, i⟩ ⟨hvl, hile⟩; dsimp only at hvl hile ⊢
                unfold verify.verify_one_op_loop0.body
                dsimp only
                split
                · rename_i hlt; have hilt : i.val < v.length := usize_lt_val hlt
                  have hi_fit : i.val + 1 ≤ Usize.max := by
                    have := v.property; simp only [alloc.vec.Vec.length] at hilt; omega
                  step as ⟨a, _⟩
                  by_cases haid : a.alloc_id = aid
                  · simp only [haid, ↓reduceIte]
                    cases a.active
                    · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
                      show (do let i1 ← i + 1#usize; ok (ControlFlow.cont _)) ⦃ _ ⦄
                      step as ⟨i1, hi1⟩; exact ⟨hvl, by omega, by omega⟩
                    · simp only [↓reduceIte]
                      step as ⟨x, _, hback⟩
                      rcases x with ⟨at1, xf⟩
                      dsimp only at hback
                      let at1' : verify.ActiveTmem := { at1 with peer_released := true }
                      have hv1l : (xf at1').length = st.tmem_allocs.length := by
                        simp only [alloc.vec.Vec.length, hback]
                        simpa [alloc.vec.Vec.length] using hvl
                      apply WP.spec_bind
                        (show ok (xf at1', true) ⦃ fun p => p = (xf at1', true) ⦄ by simp [WP.spec_ok])
                      rintro _ rfl
                      show (do let ti1 ← i + 1#usize; ok (ControlFlow.cont (xf at1', true, ti1))) ⦃ _ ⦄
                      step as ⟨i1, hi1⟩
                      exact ⟨hv1l, by omega, by omega⟩
                  · simp only [haid, ↓reduceIte, bind_ok]
                    show (do let i1 ← i + 1#usize; ok (ControlFlow.cont _)) ⦃ _ ⦄
                    step as ⟨i1, hi1⟩; exact ⟨hvl, by omega, by omega⟩
                · simp only [WP.spec_ok]; exact hvl)
              ⟨rfl, Nat.zero_le _⟩)
          rintro ⟨v, found⟩ hvl
          dsimp only at hvl
          cases found with
          | false =>
            show (ok (core.result.Result.Err _, _)) ⦃ _ ⦄
            simp only [WP.spec_ok, WalkInv]
            exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
          | true =>
            show (ok (core.result.Result.Ok (), _)) ⦃ _ ⦄
            simp only [WP.spec_ok, WalkInv]
            exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
      · simp only [↓reduceIte, WP.spec_ok]; exact hweaken_triv
    | TmemDealloc aid cols cg _ =>
      dsimp only [OpBarrierStep]
      unfold verify.verify_op_tmem_dealloc
      by_cases hmd : st.masked_depth > 0#u32
      · simp only [hmd, ↓reduceIte, WP.spec_ok]; exact hweaken_triv_t
      · simp only [hmd, ↓reduceIte]
        unfold verify.verify_op_tmem_dealloc_loop
        apply WP.spec_bind
          (loop.spec_decr_nat
            (fun (s : Option Usize × Usize) => st.tmem_allocs.length - s.2.val)
            (fun s => s.2.val ≤ st.tmem_allocs.length ∧
              match s.1 with | none => True | some idx => idx.val < st.tmem_allocs.length)
            (fun o => match o with | none => True | some idx => idx.val < st.tmem_allocs.length) _ _
            (by
              rintro ⟨m, i⟩ ⟨hile, hm⟩; dsimp only at hile hm ⊢
              unfold verify.verify_op_tmem_dealloc_loop.body
              dsimp only
              split
              · rename_i hlt; have hilt : i.val < st.tmem_allocs.length := usize_lt_val hlt
                step as ⟨a, _⟩
                have hbody : (if a.alloc_id = aid then if a.active = true then ok (some i) else ok m else ok m) ⦃ m1 =>
                    match m1 with | none => True | some idx => idx.val < st.tmem_allocs.length ⦄ := by
                  by_cases haid : a.alloc_id = aid
                  · simp only [haid, ↓reduceIte]
                    cases a.active
                    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hm
                    · simp only [↓reduceIte, WP.spec_ok]; exact hilt
                  · simp only [haid, ↓reduceIte, WP.spec_ok]; exact hm
                apply WP.spec_bind hbody
                intro m1 hm1
                have hi_fit : i.val + 1 ≤ Usize.max := by
                  have := st.tmem_allocs.property; simp only [alloc.vec.Vec.length] at hilt; omega
                step as ⟨i1, hi1⟩
                exact ⟨by omega, hm1, by omega⟩
              · simp only [WP.spec_ok]; exact hm)
            ⟨Nat.zero_le _, trivial⟩)
        intro om hom
        cases om with
        | none => simp only [WP.spec_ok]; exact hweaken_triv_t
        | some idx =>
          step as ⟨a, _⟩
          have hta_len' : st.tmem_allocs.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hta_len
          split
          · simp only [WP.spec_ok]; exact hweaken_triv
          · split
            · simp only [WP.spec_ok]; exact hweaken_triv
            · split
              · simp only [WP.spec_ok]; exact hweaken_triv
              · by_cases hcg2 : cg = 2#u8
                · simp only [hcg2, ↓reduceIte]
                  cases a.peer_released
                  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; exact hweaken_triv
                  · simp only [↓reduceIte]
                    step as ⟨_, back, _, hback⟩; simp only [lift, bind_ok, WP.spec_ok, WalkInv]
                    exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by simp [alloc.vec.Vec.length, hback, alloc.vec.Vec.set_val_eq]; omega, by omega,
                      by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
                · simp only [hcg2, ↓reduceIte]
                  step as ⟨_, back, _, hback⟩; simp only [lift, bind_ok, WP.spec_ok, WalkInv]
                  exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by simp [alloc.vec.Vec.length, hback, alloc.vec.Vec.set_val_eq]; omega, by omega,
                    by omega, by omega, le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
    | Product lhs rhs acc m n k cg _ =>
      dsimp only [OpBarrierStep]
      apply WP.spec_bind (verify_op_product_spec schedule caps cluster_ctas st lhs rhs acc m n k cg)
      intro _ _; simp only [WP.spec_ok]; exact hweaken_triv_t
    | Reduce src dst axis _ =>
      dsimp only [OpBarrierStep]
      step as ⟨r1, hr1⟩; cases r1 with
      | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]; exact hweaken
      | Ok idx =>
        simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
        step as ⟨r2, _⟩; cases r2 with
        | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]; exact hweaken
        | Ok _ =>
          simp only [lift, bind_ok]
          step as ⟨tv, _⟩; step as ⟨_⟩; split <;> simp only [WP.spec_ok] <;> exact hweaken_triv
    | ScanStep s_id in_id out_id _ =>
      dsimp only [OpBarrierStep]
      step as ⟨r1, _⟩; cases r1 with
      | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]; exact hweaken
      | Ok _ =>
        simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
        step as ⟨r2, _⟩; cases r2 with
        | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]; exact hweaken
        | Ok _ =>
          simp only [bind_ok]
          step as ⟨r3, _⟩; cases r3 with
          | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]; exact hweaken
          | Ok _ => simp only [bind_ok, WP.spec_ok]; exact hweaken_triv
    | Elementwise inputs output _ asl ffa =>
      dsimp only [OpBarrierStep]
      have he : verify.verify_op_elementwise schedule st (alloc.vec.Vec.deref inputs) output asl ffa ⦃ _ => True ⦄ := by
        unfold verify.verify_op_elementwise
        step as ⟨r1⟩; cases r1 with
        | Err _ => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok _ =>
          simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
          step as ⟨r2, _⟩; cases r2 with
          | Err _ => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          | Ok _ =>
            simp only [bind_ok]
            step as ⟨eq_p1⟩; cases eq_p1
            · simp only [Bool.false_eq_true, ↓reduceIte]
              step as ⟨e2⟩; cases e2 <;> cases ffa <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte]
              cases asl
              · simp only [Bool.false_eq_true, ↓reduceIte]
                step as ⟨e2⟩; cases e2 <;> cases ffa <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte, WP.spec_ok]
      apply WP.spec_bind he; intro _ _; simp only [WP.spec_ok]; exact hweaken_triv_t
    | RematBarrier _ buf _ =>
      dsimp only [OpBarrierStep]
      apply WP.spec_bind (find_view_index_spec schedule buf)
      intro o1 _
      cases o1 with
      | none =>
        simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]
        exact hweaken_triv_t
      | some _ =>
        simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
        have hfit : st.remat_barriers_seen.val + 1 ≤ Usize.max := by omega
        step as ⟨r1, hr1⟩
        simp only [WalkInv]
        exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by omega, by omega, by omega,
          le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
    | MaskedStart _ =>
      dsimp only [OpBarrierStep]
      simp only [lift, bind_ok]
      have hfit : st.scope_stack.length + 1 ≤ Usize.max := by omega
      step as ⟨v, hv⟩
      simp only [WalkInv]
      have hss_len' : st.scope_stack.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hss_len
      exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by simp [alloc.vec.Vec.length, hv]; omega, by omega, by omega,
        le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
    | MaskedEnd _ =>
      dsimp only [OpBarrierStep]
      by_cases hmd0 : st.masked_depth = 0#u32
      · simp only [hmd0, ↓reduceIte, WP.spec_ok]; exact hweaken_triv_t
      · simp only [hmd0, ↓reduceIte, alloc.vec.Vec.pop, bind_ok]
        step as ⟨ne0⟩
        have hdrop : (alloc.vec.Vec.from st.scope_stack.val.dropLast
            (by simp only [List.length_dropLast]; exact le_trans (Nat.sub_le _ _) st.scope_stack.property)).length ≤ oi.val + 1 := by
          have hss_len' : st.scope_stack.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hss_len
          simp [alloc.vec.Vec.length, alloc.vec.Vec.from_val]; omega
        cases ne0
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨_, _⟩
          simp only [WalkInv]
          exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop, by omega, by omega,
            le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun _ => hbounds⟩
        · simp only [↓reduceIte, WP.spec_ok, WalkInv]
          exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop, by omega, by omega,
            le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
    | LoopStart trip _ =>
      dsimp only [OpBarrierStep]
      simp only [lift, bind_ok]
      have hfit_s : st.scope_stack.length + 1 ≤ Usize.max := by omega
      have hfit_t : st.loop_trip_stack.length + 1 ≤ Usize.max := by omega
      step as ⟨v, hv⟩
      step as ⟨v1, hv1⟩
      unfold verify.verify_one_op_loop1
      apply WP.spec_bind
        (loop.spec_decr_nat
          (fun (s : alloc.vec.Vec Bool × Usize) => st.ring_states.length - s.2.val)
          (fun s => s.2.val ≤ st.ring_states.length ∧
            s.1.length = st.loop_filled_stack.length +
              ((schedule.rings.val.take s.2.val).map (fun r => r.stages.val)).sum)
          (fun v2 => v2.length ≤ (oi.val + 1) * totalRingSlots schedule) _ _
          (by
            rintro ⟨lfs, r_snap⟩ ⟨hrle, hlfsl⟩; dsimp only at hrle hlfsl ⊢
            unfold verify.verify_one_op_loop1.body
            dsimp only
            split
            · rename_i hlt
              have hrlt : r_snap.val < st.ring_states.length := usize_lt_val hlt
              obtain ⟨hrok_r, hrst_r⟩ := hrs_ok r_snap.val hrlt
              have hstep_r :
                  ((schedule.rings.val.take (r_snap.val + 1)).map (fun r => r.stages.val)).sum =
                  ((schedule.rings.val.take r_snap.val).map (fun r => r.stages.val)).sum +
                  (st.ring_states.val[r_snap.val]!).slot_filled.length := by
                rw [hstep_sum r_snap.val (by omega), hrok_r.filled_len, hrst_r]
              have hnext_le : lfs.length + (st.ring_states.val[r_snap.val]!).slot_filled.length ≤
                  (oi.val + 1) * totalRingSlots schedule := by
                have hp := hsum_part (r_snap.val + 1) (by omega)
                rw [hlfsl, Nat.add_assoc, ← hstep_r]
                have : (oi.val + 1) * totalRingSlots schedule = oi.val * totalRingSlots schedule + totalRingSlots schedule := by ring
                omega
              unfold verify.verify_one_op_loop1_loop0
              apply WP.spec_bind
                (loop.spec_decr_nat
                  (fun (s : alloc.vec.Vec Bool × Usize) => (st.ring_states.val[r_snap.val]!).slot_filled.length - s.2.val)
                  (fun s => s.2.val ≤ (st.ring_states.val[r_snap.val]!).slot_filled.length ∧ s.1.length = lfs.length + s.2.val)
                  (fun lfs1 => lfs1.length = lfs.length + (st.ring_states.val[r_snap.val]!).slot_filled.length) _ _
                  (by
                    rintro ⟨v_in, si⟩ ⟨hsle, hvl⟩; dsimp only at hsle hvl ⊢
                    unfold verify.verify_one_op_loop1_loop0.body
                    dsimp only
                    step as ⟨rs, hrs⟩
                    have hrs_eq : rs = st.ring_states.val[r_snap.val]! := by rw [hrs, getElem!_pos st.ring_states.val r_snap.val hrlt]
                    rw [← hrs_eq] at hsle ⊢
                    split
                    · rename_i hlt2
                      have hslt : si.val < rs.slot_filled.length := usize_lt_val hlt2
                      step as ⟨_, _⟩
                      have hfit_b : v_in.length + 1 ≤ Usize.max := by
                        have hmul : (oi.val + 1) * totalRingSlots schedule ≤ schedule.ops.length * totalRingSlots schedule :=
                          Nat.mul_le_mul_right _ (by omega)
                        rw [← hrs_eq] at hnext_le
                        omega
                      step as ⟨v_in1, hv_in1⟩
                      have hsi_fit : si.val + 1 ≤ Usize.max := by
                        have := rs.slot_filled.property; simp only [alloc.vec.Vec.length] at hslt; omega
                      step as ⟨si1, hsi1⟩
                      have hv_in_len : v_in.val.length = lfs.length + si.val := by simpa [alloc.vec.Vec.length] using hvl
                      exact ⟨by omega, by simp [alloc.vec.Vec.length, hv_in1, hv_in_len]; omega, by omega⟩
                    · rename_i hge2
                      have hseq : si.val = rs.slot_filled.length := by
                        have h1 : rs.slot_filled.length ≤ si.val := usize_le_of_not_lt hge2; omega
                      simp only [WP.spec_ok]; rw [hvl, hseq, hrs_eq])
                  ⟨Nat.zero_le _, by simp⟩)
              intro lfs1 hlfs1
              have hr_fit : r_snap.val + 1 ≤ Usize.max := by
                have := st.ring_states.property; simp only [alloc.vec.Vec.length] at hrlt; omega
              step as ⟨r1, hr1⟩
              exact ⟨by omega, by rw [hlfs1, hlfsl, hr1, hstep_r]; omega, by omega⟩
            · rename_i hge
              have hreq : r_snap.val = st.ring_states.length := by
                have h1 : st.ring_states.length ≤ r_snap.val := usize_le_of_not_lt hge; omega
              simp only [WP.spec_ok]
              have hp := hsum_part schedule.rings.length (le_refl _)
              rw [hlfsl, hreq, hrs_len]
              have : (oi.val + 1) * totalRingSlots schedule = oi.val * totalRingSlots schedule + totalRingSlots schedule := by ring
              omega)
          ⟨Nat.zero_le _, by simp⟩)
      intro v2 hv2
      simp only [WP.spec_ok, WalkInv]
      have hss_len' : st.scope_stack.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hss_len
      have hlts_len' : st.loop_trip_stack.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hlts_len
      exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, by simp [alloc.vec.Vec.length, hv]; omega,
        by simp [alloc.vec.Vec.length, hv1]; omega, by omega, hv2, htrs⟩, fun _ => hbounds⟩
    | LoopEnd _ =>
      dsimp only [OpBarrierStep]
      unfold verify.check_loop_end_state
      by_cases hld0 : st.loop_depth = 0#u32
      · simp only [hld0, ↓reduceIte, WP.spec_ok]; exact hweaken_triv_t
      · simp only [hld0, ↓reduceIte, alloc.vec.Vec.pop, bind_ok]
        step as ⟨ne1⟩
        have hdrop_s : (alloc.vec.Vec.from st.scope_stack.val.dropLast
            (by simp only [List.length_dropLast]; exact le_trans (Nat.sub_le _ _) st.scope_stack.property)).length ≤ oi.val + 1 := by
          have hss_len' : st.scope_stack.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hss_len
          simp [alloc.vec.Vec.length, alloc.vec.Vec.from_val]; omega
        have hdrop_t : (alloc.vec.Vec.from st.loop_trip_stack.val.dropLast
            (by simp only [List.length_dropLast]; exact le_trans (Nat.sub_le _ _) st.loop_trip_stack.property)).length ≤ oi.val + 1 := by
          have hlts_len' : st.loop_trip_stack.val.length ≤ oi.val := by simpa [alloc.vec.Vec.length] using hlts_len
          simp [alloc.vec.Vec.length, alloc.vec.Vec.from_val]; omega
        cases ne1
        · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
          cases st.smem_generic_dirty
          · simp only [Bool.false_eq_true, ↓reduceIte]
            let sb : Usize := core.num.Usize.saturating_sub (alloc.vec.Vec.len st.loop_filled_stack) st.total_ring_slots
            have hsb_val : sb.val = st.loop_filled_stack.length - totalRingSlots schedule := by
              show (core.num.Usize.saturating_sub (alloc.vec.Vec.len st.loop_filled_stack) st.total_ring_slots).val = _
              rw [usize_saturating_sub_val_v, htrs_eq]; rfl
            have hring_chk : ∀ (r_chk fi0 : Usize) (trips : U64) (hrlt : r_chk.val < st.ring_states.length),
                fi0.val = ((schedule.rings.val.take r_chk.val).map (fun r => r.stages.val)).sum →
                verify.check_loop_end_ring schedule
                  { st with
                    scope_stack := alloc.vec.Vec.from st.scope_stack.val.dropLast
                      (by simp only [List.length_dropLast]; exact le_trans (Nat.sub_le _ _) st.scope_stack.property),
                    loop_trip_stack := alloc.vec.Vec.from st.loop_trip_stack.val.dropLast
                      (by simp only [List.length_dropLast]; exact le_trans (Nat.sub_le _ _) st.loop_trip_stack.property) }
                  r_chk trips sb fi0 ⦃ p =>
                    p.1 = .Ok () → p.2.val = ((schedule.rings.val.take (r_chk.val + 1)).map (fun r => r.stages.val)).sum ⦄ := by
              intro r_chk fi0 trips hrlt hfi0
              obtain ⟨hrok_r, hrst_r⟩ := hrs_ok r_chk.val hrlt
              have hr_sum_le : ((schedule.rings.val.take (r_chk.val + 1)).map (fun r => r.stages.val)).sum ≤
                  totalRingSlots schedule := hsum_part (r_chk.val + 1) (by omega)
              have hr_step := hstep_sum r_chk.val (by omega)
              unfold verify.check_loop_end_ring verify.check_loop_end_ring_loop
              apply WP.spec_bind
                (loop.spec_decr_nat
                  (fun (s : ir.KernelSchedule × Usize × Option verify.VerifyFailure × Usize) =>
                    (st.ring_states.val[r_chk.val]!).slot_owner.length - s.2.2.2.val)
                  (fun s => s.1 = schedule ∧ s.2.2.2.val ≤ (st.ring_states.val[r_chk.val]!).slot_owner.length ∧
                    (s.2.2.1 = none → s.2.1.val = fi0.val + s.2.2.2.val))
                  (fun p => p.2 = none → p.1.val = ((schedule.rings.val.take (r_chk.val + 1)).map (fun r => r.stages.val)).sum) _ _
                  (by
                    rintro ⟨sched1, fi_in, e_in, sc⟩ ⟨hsched, hle, hfi_eq⟩; dsimp only at hsched hle hfi_eq ⊢
                    subst sched1
                    unfold verify.check_loop_end_ring_loop.body
                    cases e_in with
                    | some _ =>
                      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      intro h; cases h
                    | none =>
                      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                      have hfi_cur := hfi_eq rfl
                      step as ⟨rs, hrs⟩
                      have hrs_eq : rs = st.ring_states.val[r_chk.val]! := by rw [hrs, getElem!_pos st.ring_states.val r_chk.val hrlt]
                      split
                      · rename_i hlt
                        have hsclt : sc.val < rs.slot_owner.length := usize_lt_val hlt
                        have hsclt_own : sc.val < (st.ring_states.val[r_chk.val]!).slot_owner.length := by rwa [← hrs_eq]
                        have hfi_lt_tot : fi_in.val < totalRingSlots schedule := by
                          have : (st.ring_states.val[r_chk.val]!).slot_owner.length = (schedule.rings.val[r_chk.val]!).stages.val := by
                            rw [hrok_r.owner_len, hrst_r]
                          omega
                        have hfi_fit : fi_in.val + 1 ≤ Usize.max := by omega
                        have hsb_fi_fit : sb.val + fi_in.val ≤ Usize.max := by
                          have hlfs_max : st.loop_filled_stack.length ≤ Usize.max := st.loop_filled_stack.property
                          omega
                        have hsc_fit : sc.val + 1 ≤ Usize.max := by
                          have := rs.slot_owner.property; simp only [alloc.vec.Vec.length] at hsclt; omega
                        have hsclt_ad : sc.val < rs.slot_acquire_depth.length := by rw [hrs_eq, hrok_r.depth_len]; rw [hrs_eq, hrok_r.owner_len] at hsclt; exact hsclt
                        have hsclt_fl : sc.val < rs.slot_filled.length := by rw [hrs_eq, hrok_r.filled_len]; rw [hrs_eq, hrok_r.owner_len] at hsclt; exact hsclt
                        have hcheck_trips :
                            (if trips != 1#u64 then do
                               let i2 ← sb + fi_in
                               let i3 := alloc.vec.Vec.len st.loop_filled_stack
                               if i2 < i3 then do
                                 let entry_filled ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) st.loop_filled_stack i2
                                 let exit_filled ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) rs.slot_filled sc
                                 if entry_filled = true then
                                   if entry_filled = true then
                                     if exit_filled = true then ok (schedule, (none : Option verify.VerifyFailure))
                                     else do
                                       let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                       ok (schedule, some (verify.VerifyFailure.RingSlotReadBeforeFill rs1.id))
                                   else ok (schedule, none)
                                 else
                                   if exit_filled = true then do
                                     let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                     ok (schedule, some (verify.VerifyFailure.RingSlotOverwrittenBeforeConsume rs1.id))
                                   else
                                     if entry_filled = true then
                                       if exit_filled = true then ok (schedule, none)
                                       else do
                                         let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                         ok (schedule, some (verify.VerifyFailure.RingSlotReadBeforeFill rs1.id))
                                     else ok (schedule, none)
                               else ok (schedule, none)
                             else ok (schedule, none)) ⦃ p => p.1 = schedule ⦄ := by
                          split
                          · step as ⟨idx_f, hidx_f⟩
                            by_cases hlt_f : idx_f < alloc.vec.Vec.len st.loop_filled_stack
                            · simp only [hlt_f, ↓reduceIte]
                              have hidx_lt : idx_f.val < st.loop_filled_stack.length := usize_lt_val hlt_f
                              step as ⟨ef, _⟩; step as ⟨xf, _⟩
                              cases ef <;> cases xf <;> simp only [Bool.false_eq_true, ↓reduceIte]
                              · simp only [WP.spec_ok]
                              · step as ⟨_, _⟩
                              · step as ⟨_, _⟩
                              · simp only [WP.spec_ok]
                            · simp only [hlt_f, ↓reduceIte, WP.spec_ok]
                          · simp only [WP.spec_ok]
                        step as ⟨ow, _⟩
                        have hinner_branch :
                            (if ow != 0#u8 then do
                               let ad ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice U32) rs.slot_acquire_depth sc
                               if ad = st.loop_depth then do
                                 let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                 ok (schedule, some (verify.VerifyFailure.RingSlotUnreleasedAtExit rs1.id))
                               else
                                 if trips != 1#u64 then do
                                   let i3 ← sb + fi_in
                                   let i4 := alloc.vec.Vec.len st.loop_filled_stack
                                   if i3 < i4 then do
                                     let entry_filled ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) st.loop_filled_stack i3
                                     let exit_filled ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) rs.slot_filled sc
                                     if entry_filled = true then
                                       if entry_filled = true then
                                         if exit_filled = true then ok (schedule, none)
                                         else do
                                           let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                           ok (schedule, some (verify.VerifyFailure.RingSlotReadBeforeFill rs1.id))
                                       else ok (schedule, none)
                                     else
                                       if exit_filled = true then do
                                         let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                         ok (schedule, some (verify.VerifyFailure.RingSlotOverwrittenBeforeConsume rs1.id))
                                       else
                                         if entry_filled = true then
                                           if exit_filled = true then ok (schedule, none)
                                           else do
                                             let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                             ok (schedule, some (verify.VerifyFailure.RingSlotReadBeforeFill rs1.id))
                                         else ok (schedule, none)
                                   else ok (schedule, none)
                                 else ok (schedule, none)
                             else
                               if trips != 1#u64 then do
                                 let i2 ← sb + fi_in
                                 let i3 := alloc.vec.Vec.len st.loop_filled_stack
                                 if i2 < i3 then do
                                   let entry_filled ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) st.loop_filled_stack i2
                                   let exit_filled ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) rs.slot_filled sc
                                   if entry_filled = true then
                                     if entry_filled = true then
                                       if exit_filled = true then ok (schedule, none)
                                       else do
                                         let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                         ok (schedule, some (verify.VerifyFailure.RingSlotReadBeforeFill rs1.id))
                                     else ok (schedule, none)
                                   else
                                     if exit_filled = true then do
                                       let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                       ok (schedule, some (verify.VerifyFailure.RingSlotOverwrittenBeforeConsume rs1.id))
                                     else
                                       if entry_filled = true then
                                         if exit_filled = true then ok (schedule, none)
                                         else do
                                           let rs1 ← alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice ir.RingSpec) schedule.rings r_chk
                                           ok (schedule, some (verify.VerifyFailure.RingSlotReadBeforeFill rs1.id))
                                       else ok (schedule, none)
                                 else ok (schedule, none)
                               else ok (schedule, none)) ⦃ p => p.1 = schedule ⦄ := by
                          split
                          · step as ⟨ad, _⟩
                            by_cases had : ad = st.loop_depth
                            · simp only [had, ↓reduceIte]; step as ⟨_, _⟩
                            · simp only [had, ↓reduceIte]; exact hcheck_trips
                          · exact hcheck_trips
                        apply WP.spec_bind hinner_branch
                        rintro ⟨sched2, err2⟩ hsched2
                        dsimp only at hsched2
                        show (do let _ ← fi_in + 1#usize; _) ⦃ _ ⦄
                        step as ⟨fi1, hfi1⟩
                        step as ⟨sc1, hsc1⟩
                        exact ⟨hsched2, by omega, fun _ => by omega, by omega⟩
                      · rename_i hge
                        have hsceq : sc.val = (st.ring_states.val[r_chk.val]!).slot_owner.length := by
                          have h1 : rs.slot_owner.length ≤ sc.val := usize_le_of_not_lt hge
                          rw [hrs_eq] at h1; omega
                        simp only [WP.spec_ok]; intro _
                        rw [hfi_cur, hsceq, hrok_r.owner_len, hrst_r, hfi0, hr_step])
                  ⟨rfl, Nat.zero_le _, fun _ => by simp⟩)
              rintro ⟨fi_end, err_r⟩ herr_r
              dsimp only at herr_r
              cases err_r with
              | none => show (ok (core.result.Result.Ok (), fi_end)) ⦃ _ ⦄; simp only [WP.spec_ok]; intro _; exact herr_r rfl
              | some e => show (ok (core.result.Result.Err e, fi_end)) ⦃ _ ⦄; simp only [WP.spec_ok]; intro h; cases h
            unfold verify.check_loop_end_state_loop0
            apply WP.spec_bind
              (loop.spec_decr_nat
                (fun (s : Option verify.VerifyFailure × Usize × Usize) => st.ring_states.length - s.2.1.val)
                (fun s => s.2.1.val ≤ st.ring_states.length ∧
                  (s.1 = none → s.2.2.val = ((schedule.rings.val.take s.2.1.val).map (fun r => r.stages.val)).sum))
                (fun _ => True) _ _
                (by
                  rintro ⟨err_c, r_chk, fi⟩ ⟨hle, hfi⟩; dsimp only at hle hfi ⊢
                  unfold verify.check_loop_end_state_loop0.body
                  cases err_c with
                  | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
                  | none =>
                    simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                    split
                    · rename_i hlt
                      have hrlt : r_chk.val < st.ring_states.length := usize_lt_val hlt
                      apply WP.spec_bind (hring_chk r_chk fi _ hrlt (hfi rfl))
                      rintro ⟨r_res, fi1⟩ hfi1
                      dsimp only at hfi1
                      have hr_fit : r_chk.val + 1 ≤ Usize.max := by
                        have := st.ring_states.property; simp only [alloc.vec.Vec.length] at hrlt; omega
                      cases r_res with
                      | Ok _ =>
                        apply WP.spec_bind
                          (show ok (none : Option verify.VerifyFailure) ⦃ fun e => e = none ⦄ by simp [WP.spec_ok])
                        rintro _ rfl
                        show (do let r_chk1 ← r_chk + 1#usize; ok (ControlFlow.cont (none, r_chk1, fi1))) ⦃ _ ⦄
                        step as ⟨r1, hr1⟩
                        exact ⟨by omega, fun _ => by rw [hr1]; exact hfi1 rfl, by omega⟩
                      | Err e =>
                        apply WP.spec_bind
                          (show ok (some e : Option verify.VerifyFailure) ⦃ fun e' => e' = some e ⦄ by simp [WP.spec_ok])
                        rintro _ rfl
                        show (do let r_chk1 ← r_chk + 1#usize; ok (ControlFlow.cont (some e, r_chk1, fi1))) ⦃ _ ⦄
                        step as ⟨r1, hr1⟩
                        exact ⟨by omega, (fun h => by cases h), by omega⟩
                    · simp only [WP.spec_ok])
                ⟨Nat.zero_le _, fun _ => by simp⟩)
            intro err_c _
            cases err_c with
            | some _ =>
              simp only [WP.spec_ok, WalkInv]
              exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop_s, hdrop_t, by omega,
                le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
            | none =>
              simp only [alloc.vec.Vec.truncate, bind_ok]
              have hlfs_tr_le : (alloc.vec.Vec.from (st.loop_filled_stack.val.take sb.val)
                  (by simp only [List.length_take]; exact le_trans (Nat.min_le_right _ _) st.loop_filled_stack.property)).length ≤
                  (oi.val + 1) * totalRingSlots schedule := by
                have : (alloc.vec.Vec.from (st.loop_filled_stack.val.take sb.val)
                    (by simp only [List.length_take]; exact le_trans (Nat.min_le_right _ _) st.loop_filled_stack.property)).length ≤
                    st.loop_filled_stack.length := by
                  simp [alloc.vec.Vec.length, alloc.vec.Vec.from_val, List.length_take]
                exact le_trans this (le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)))
              unfold verify.check_loop_end_state_loop1
              apply WP.spec_bind
                (loop.spec_decr_nat
                  (fun (s : Option verify.VerifyFailure × Usize) => st.tmem_allocs.length - s.2.val)
                  (fun s => s.2.val ≤ st.tmem_allocs.length) (fun _ => True) _ _
                  (by
                    rintro ⟨err_t, tc⟩ hle; dsimp only at hle ⊢
                    unfold verify.check_loop_end_state_loop1.body
                    cases err_t with
                    | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
                    | none =>
                      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                      split
                      · rename_i hlt; have htlt : tc.val < st.tmem_allocs.length := usize_lt_val hlt
                        step as ⟨a, _⟩
                        have htc_fit : tc.val + 1 ≤ Usize.max := by
                          have := st.tmem_allocs.property; simp only [alloc.vec.Vec.length] at htlt; omega
                        cases a.active
                        · simp only [Bool.false_eq_true, ↓reduceIte]; step as ⟨tc1, htc1⟩; exact ⟨by omega, by omega⟩
                        · simp only [↓reduceIte]
                          by_cases hd : a.loop_depth = st.loop_depth
                          · simp only [hd, ↓reduceIte]; step as ⟨tc1, htc1⟩; exact ⟨by omega, by omega⟩
                          · simp only [hd, ↓reduceIte]; step as ⟨tc1, htc1⟩; exact ⟨by omega, by omega⟩
                      · simp only [WP.spec_ok])
                  (Nat.zero_le _))
              intro err_t _
              cases err_t with
              | some _ =>
                simp only [WP.spec_ok, WalkInv]
                exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop_s, hdrop_t, by omega, hlfs_tr_le, htrs⟩,
                  fun h => by cases h⟩
              | none =>
                step as ⟨_, _⟩
                simp only [WalkInv]
                exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop_s, hdrop_t, by omega, hlfs_tr_le, htrs⟩,
                  fun _ => hbounds⟩
          · simp only [↓reduceIte, WP.spec_ok, WalkInv]
            exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop_s, hdrop_t, by omega,
              le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩
        · simp only [↓reduceIte, WP.spec_ok, WalkInv]
          exact ⟨⟨hbi_len, hrs_len, hrs_ok, hpeak, by omega, hdrop_s, by omega, by omega,
            le_trans hlfs_len (Nat.mul_le_mul_right _ (by omega)), htrs⟩, fun h => by cases h⟩

set_option maxHeartbeats 600000 in
@[step] private theorem verify_exit_state_spec
    (schedule : ir.KernelSchedule) (st : verify.VerifyWalkState)
    (hvr : ValidRings schedule)
    (hbi_len : BarrierVecsOk schedule st)
    (hrs_len : st.ring_states.length = schedule.rings.length)
    (hrs_ok : ∀ ri < st.ring_states.length,
      RingStateOk (st.ring_states.val[ri]!) ∧
      (st.ring_states.val[ri]!).stages = (schedule.rings.val[ri]!).stages) :
    verify.verify_exit_state schedule st ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok () =>
        ExitBarrierClean schedule st ∧
        (schedule.requires_gradient_barrier = true → st.remat_barriers_seen.val > 0) ⦄ := by
  have hba_len : st.barrier_arrivals.length = schedule.barriers.length := hbi_len.2.1
  have hbe_len : st.barrier_expected_tx.length = schedule.barriers.length := hbi_len.2.2.1
  have hbc_len : st.barrier_credited_tx.length = schedule.barriers.length := hbi_len.2.2.2.1
  have hbe_len' : st.barrier_expected_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbe_len
  have hbc_len' : st.barrier_credited_tx.val.length = schedule.barriers.length := by simpa [alloc.vec.Vec.length] using hbc_len
  have hrings_len' : schedule.rings.val.length = schedule.rings.length := rfl
  have hbar_exit :
      verify.verify_exit_barriers schedule st ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          ∀ bi < schedule.barriers.length,
            (st.barrier_arrivals.val[bi]!).val = 0 ∧
            (st.barrier_expected_tx.val[bi]!).val = 0 ∧
            (st.barrier_credited_tx.val[bi]!).val = 0 ⦄ := by
    unfold verify.verify_exit_barriers verify.verify_exit_barriers_loop
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (s : ir.KernelSchedule × Option verify.VerifyFailure × Usize) => st.barrier_arrivals.length - s.2.2.val)
        (fun s => s.1 = schedule ∧ s.2.2.val ≤ st.barrier_arrivals.length ∧
          (s.2.1 = none → ∀ k < s.2.2.val,
            (st.barrier_arrivals.val[k]!).val = 0 ∧
            (st.barrier_expected_tx.val[k]!).val = 0 ∧
            (st.barrier_credited_tx.val[k]!).val = 0))
        (fun err => err = none → ∀ k < schedule.barriers.length,
          (st.barrier_arrivals.val[k]!).val = 0 ∧
          (st.barrier_expected_tx.val[k]!).val = 0 ∧
          (st.barrier_credited_tx.val[k]!).val = 0) _ _
        (by
          rintro ⟨s1, err, bi⟩ ⟨hs1, hle, hinv⟩; dsimp only at hs1 hle hinv ⊢
          subst hs1
          unfold verify.verify_exit_barriers_loop.body
          cases err with
          | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
          | none =>
            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
            split
            · rename_i hlt
              have hbilt : bi.val < st.barrier_arrivals.length := usize_lt_val hlt
              have hbi_fit : bi.val + 1 ≤ Usize.max := by
                have := st.barrier_arrivals.property; simp only [alloc.vec.Vec.length] at hbilt; omega
              step as ⟨ba, hba⟩
              have hba_eq : ba = st.barrier_arrivals.val[bi.val]! := by rw [hba, getElem!_pos st.barrier_arrivals.val bi.val hbilt]
              by_cases hba0 : ba != 0#u32
              · simp only [hba0, ↓reduceIte]
                step as ⟨_, _⟩
                step as ⟨bi1, hbi1⟩
                exact ⟨by omega, (fun h => by cases h), by omega⟩
              · simp only [hba0, Bool.false_eq_true, ↓reduceIte]
                step as ⟨be, hbe⟩
                have hbe_eq : be = st.barrier_expected_tx.val[bi.val]! := by rw [hbe, getElem!_pos st.barrier_expected_tx.val bi.val (by omega)]
                by_cases hbe0 : be != 0#u64
                · simp only [hbe0, ↓reduceIte]
                  step as ⟨_, _⟩
                  step as ⟨bi1, hbi1⟩
                  exact ⟨by omega, (fun h => by cases h), by omega⟩
                · simp only [hbe0, Bool.false_eq_true, ↓reduceIte]
                  step as ⟨bc, hbc⟩
                  have hbc_eq : bc = st.barrier_credited_tx.val[bi.val]! := by rw [hbc, getElem!_pos st.barrier_credited_tx.val bi.val (by omega)]
                  by_cases hbc0 : bc != 0#u64
                  · simp only [hbc0, ↓reduceIte]
                    step as ⟨_, _⟩
                    step as ⟨bi1, hbi1⟩
                    exact ⟨by omega, (fun h => by cases h), by omega⟩
                  · simp only [hbc0, Bool.false_eq_true, ↓reduceIte, bind_ok]
                    step as ⟨bi1, hbi1⟩
                    refine ⟨by omega, fun _ k hk => ?_, by omega⟩
                    by_cases hkb : k = bi.val
                    · subst hkb; exact ⟨by rw [← hba_eq]; scalar_tac, by rw [← hbe_eq]; scalar_tac, by rw [← hbc_eq]; scalar_tac⟩
                    · exact hinv rfl k (by omega)
            · rename_i hge
              have hbieq : bi.val = st.barrier_arrivals.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
              simp only [WP.spec_ok]; intro _ k hk; exact hinv rfl k (by omega))
        ⟨rfl, Nat.zero_le _, fun _ _ h => by scalar_tac⟩)
    intro err herr
    cases err with
    | some _ => simp [WP.spec_ok]
    | none => simp only [WP.spec_ok]; exact herr rfl
  have hring_exit : ∀ (rid fb_id eb_id eb_expected : U32) (rs : verify.RingState),
      RingStateOk rs →
      verify.verify_exit_ring rid fb_id eb_id eb_expected rs ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok () =>
          ∀ si < rs.stages.val,
            (rs.slot_owner.val[si]!).val = 0 ∧
            (rs.slot_full_arrivals.val[si]!).val = 0 ∧
            (rs.slot_full_expected_tx.val[si]!).val = 0 ∧
            (rs.slot_tx_bytes.val[si]!).val = 0 ∧
            rs.slot_full_waited.val[si]! = false ∧
            ((rs.slot_empty_arrivals.val[si]!).val = 0 ∨ rs.slot_empty_arrivals.val[si]! = eb_expected) ⦄ := by
    intro rid fb_id eb_id eb_expected rs hrok
    unfold verify.verify_exit_ring verify.verify_exit_ring_loop
    apply WP.spec_bind
      (loop.spec_decr_nat
        (fun (s : Option verify.VerifyFailure × Usize) => rs.slot_owner.length - s.2.val)
        (fun s => s.2.val ≤ rs.slot_owner.length ∧
          (s.1 = none → ∀ k < s.2.val,
            (rs.slot_owner.val[k]!).val = 0 ∧
            (rs.slot_full_arrivals.val[k]!).val = 0 ∧
            (rs.slot_full_expected_tx.val[k]!).val = 0 ∧
            (rs.slot_tx_bytes.val[k]!).val = 0 ∧
            rs.slot_full_waited.val[k]! = false ∧
            ((rs.slot_empty_arrivals.val[k]!).val = 0 ∨ rs.slot_empty_arrivals.val[k]! = eb_expected)))
        (fun err => err = none → ∀ k < rs.stages.val,
          (rs.slot_owner.val[k]!).val = 0 ∧
          (rs.slot_full_arrivals.val[k]!).val = 0 ∧
          (rs.slot_full_expected_tx.val[k]!).val = 0 ∧
          (rs.slot_tx_bytes.val[k]!).val = 0 ∧
          rs.slot_full_waited.val[k]! = false ∧
          ((rs.slot_empty_arrivals.val[k]!).val = 0 ∨ rs.slot_empty_arrivals.val[k]! = eb_expected)) _ _
        (by
          rintro ⟨err, si⟩ ⟨hsle, hinv⟩; dsimp only at hsle hinv ⊢
          unfold verify.verify_exit_ring_loop.body
          cases err with
          | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
          | none =>
            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
            split
            · rename_i hlt
              have hslt : si.val < rs.slot_owner.length := usize_lt_val hlt
              have hsi_st : si.val < rs.stages.val := by rw [← hrok.owner_len]; exact hslt
              have hsi_fa : si.val < rs.slot_full_arrivals.length := by rw [hrok.full_arrivals_len]; exact hsi_st
              have hsi_fe : si.val < rs.slot_full_expected_tx.length := by rw [hrok.full_expected_tx_len]; exact hsi_st
              have hsi_tx : si.val < rs.slot_tx_bytes.length := by rw [hrok.tx_bytes_len]; exact hsi_st
              have hsi_fw : si.val < rs.slot_full_waited.length := by rw [hrok.full_waited_len]; exact hsi_st
              have hsi_ea : si.val < rs.slot_empty_arrivals.length := by rw [hrok.empty_arrivals_len]; exact hsi_st
              have hsi_fit : si.val + 1 ≤ Usize.max := by
                have := rs.slot_owner.property; simp only [alloc.vec.Vec.length] at hslt; omega
              step as ⟨ow, how⟩
              have how_eq : ow = rs.slot_owner.val[si.val]! := by rw [how, getElem!_pos rs.slot_owner.val si.val hslt]
              by_cases how0 : ow != 0#u8
              · simp only [how0, ↓reduceIte, bind_ok]; step as ⟨si1, hsi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
              · simp only [how0, Bool.false_eq_true, ↓reduceIte]
                step as ⟨fa, hfa⟩
                have hfa_eq : fa = rs.slot_full_arrivals.val[si.val]! := by rw [hfa, getElem!_pos rs.slot_full_arrivals.val si.val hsi_fa]
                by_cases hfa0 : fa != 0#u32
                · simp only [hfa0, ↓reduceIte, bind_ok]; step as ⟨si1, hsi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
                · simp only [hfa0, Bool.false_eq_true, ↓reduceIte]
                  step as ⟨fe, hfe⟩
                  have hfe_eq : fe = rs.slot_full_expected_tx.val[si.val]! := by rw [hfe, getElem!_pos rs.slot_full_expected_tx.val si.val hsi_fe]
                  by_cases hfe0 : fe != 0#u64
                  · simp only [hfe0, ↓reduceIte, bind_ok]; step as ⟨si1, hsi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
                  · simp only [hfe0, Bool.false_eq_true, ↓reduceIte]
                    step as ⟨tx, htx⟩
                    have htx_eq : tx = rs.slot_tx_bytes.val[si.val]! := by rw [htx, getElem!_pos rs.slot_tx_bytes.val si.val hsi_tx]
                    by_cases htx0 : tx != 0#u64
                    · simp only [htx0, ↓reduceIte, bind_ok]; step as ⟨si1, hsi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
                    · simp only [htx0, Bool.false_eq_true, ↓reduceIte]
                      step as ⟨fw, hfw⟩
                      have hfw_eq : fw = rs.slot_full_waited.val[si.val]! := by rw [hfw, getElem!_pos rs.slot_full_waited.val si.val hsi_fw]
                      cases fw
                      · simp only [Bool.false_eq_true, ↓reduceIte]
                        step as ⟨ea, hea⟩
                        have hea_eq : ea = rs.slot_empty_arrivals.val[si.val]! := by rw [hea, getElem!_pos rs.slot_empty_arrivals.val si.val hsi_ea]
                        by_cases hea0 : ea != 0#u32
                        · simp only [hea0, ↓reduceIte]
                          by_cases hea_exp : ea != eb_expected
                          · simp only [hea_exp, ↓reduceIte, bind_ok]; step as ⟨si1, hsi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
                          · simp only [hea_exp, Bool.false_eq_true, ↓reduceIte, bind_ok]
                            step as ⟨si1, hsi1⟩
                            refine ⟨by omega, fun _ k hk => ?_, by omega⟩
                            by_cases hks : k = si.val
                            · subst hks
                              exact ⟨by rw [← how_eq]; scalar_tac, by rw [← hfa_eq]; scalar_tac,
                                by rw [← hfe_eq]; scalar_tac, by rw [← htx_eq]; scalar_tac,
                                hfw_eq.symm, Or.inr (by rw [← hea_eq]; scalar_tac)⟩
                            · exact hinv rfl k (by omega)
                        · simp only [hea0, Bool.false_eq_true, ↓reduceIte, bind_ok]
                          step as ⟨si1, hsi1⟩
                          refine ⟨by omega, fun _ k hk => ?_, by omega⟩
                          by_cases hks : k = si.val
                          · subst hks
                            exact ⟨by rw [← how_eq]; scalar_tac, by rw [← hfa_eq]; scalar_tac,
                              by rw [← hfe_eq]; scalar_tac, by rw [← htx_eq]; scalar_tac,
                              hfw_eq.symm, Or.inl (by rw [← hea_eq]; scalar_tac)⟩
                          · exact hinv rfl k (by omega)
                      · simp only [↓reduceIte, bind_ok]; step as ⟨si1, hsi1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
            · rename_i hge
              have hseq : si.val = rs.slot_owner.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
              simp only [WP.spec_ok]; intro _ k hk; exact hinv rfl k (by rw [hseq, hrok.owner_len]; exact hk))
        ⟨Nat.zero_le _, fun _ _ h => by scalar_tac⟩)
    intro err herr
    cases err with
    | some _ => simp [WP.spec_ok]
    | none => simp only [WP.spec_ok]; exact herr rfl
  unfold verify.verify_exit_state
  by_cases hmd : st.masked_depth != 0#u32
  · simp only [hmd, ↓reduceIte, WP.spec_ok]
  · simp only [hmd, Bool.false_eq_true, ↓reduceIte]
    by_cases hld : st.loop_depth != 0#u32
    · simp only [hld, ↓reduceIte, WP.spec_ok]
    · simp only [hld, Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_bind hbar_exit
      intro rb hrb
      cases rb with
      | Err _ =>
        simp [core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | Ok _ =>
        simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
        unfold verify.verify_exit_state_loop0
        apply WP.spec_bind
          (loop.spec_decr_nat
            (fun (s : Option verify.VerifyFailure × Usize) => st.ring_states.length - s.2.val)
            (fun s => s.2.val ≤ st.ring_states.length ∧
              (s.1 = none → ∀ ri < s.2.val, ∀ si < (schedule.rings.val[ri]!).stages.val,
                let rs := st.ring_states.val[ri]!
                (rs.slot_owner.val[si]!).val = 0 ∧
                (rs.slot_full_arrivals.val[si]!).val = 0 ∧
                (rs.slot_full_expected_tx.val[si]!).val = 0 ∧
                (rs.slot_tx_bytes.val[si]!).val = 0 ∧
                rs.slot_full_waited.val[si]! = false ∧
                ((rs.slot_empty_arrivals.val[si]!).val = 0 ∨
                  ∃ ebi < schedule.barriers.length,
                    (schedule.barriers.val[ebi]!).id = (schedule.rings.val[ri]!).empty_barrier ∧
                    rs.slot_empty_arrivals.val[si]! = (schedule.barriers.val[ebi]!).expected_arrivals)))
            (fun p => p.1 = schedule ∧ (p.2 = none →
              ∀ ri < schedule.rings.length, ∀ si < (schedule.rings.val[ri]!).stages.val,
                let rs := st.ring_states.val[ri]!
                (rs.slot_owner.val[si]!).val = 0 ∧
                (rs.slot_full_arrivals.val[si]!).val = 0 ∧
                (rs.slot_full_expected_tx.val[si]!).val = 0 ∧
                (rs.slot_tx_bytes.val[si]!).val = 0 ∧
                rs.slot_full_waited.val[si]! = false ∧
                ((rs.slot_empty_arrivals.val[si]!).val = 0 ∨
                  ∃ ebi < schedule.barriers.length,
                    (schedule.barriers.val[ebi]!).id = (schedule.rings.val[ri]!).empty_barrier ∧
                    rs.slot_empty_arrivals.val[si]! = (schedule.barriers.val[ebi]!).expected_arrivals))) _ _
            (by
              rintro ⟨e, ri⟩ ⟨hrile, hinv⟩; dsimp only at hrile hinv ⊢
              unfold verify.verify_exit_state_loop0.body
              cases e with
              | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
              | none =>
                simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                split
                · rename_i hlt; have hrilt : ri.val < st.ring_states.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
                  step as ⟨rspec, hrspec⟩
                  have hrspec_eq : rspec = schedule.rings.val[ri.val]! := by rw [hrspec, getElem!_pos schedule.rings.val ri.val (by omega)]
                  step as ⟨oeb, hoeb⟩
                  cases oeb with
                  | none =>
                    exfalso
                    obtain ⟨ebi, hebi, heid⟩ := (hvr ri.val (by omega)).2.2.2.2.1
                    exact hoeb ebi hebi (by rw [hrspec_eq]; exact heid)
                  | some ebi =>
                    obtain ⟨hebilt, hebid⟩ := hoeb
                    step as ⟨ebs, hebs⟩
                    have hebs_eq : ebs = schedule.barriers.val[ebi.val]! := by rw [hebs, getElem!_pos schedule.barriers.val ebi.val hebilt]
                    step as ⟨rs, hrs⟩
                    have hrs_eq : rs = st.ring_states.val[ri.val]! := by rw [hrs, getElem!_pos st.ring_states.val ri.val hrilt]
                    obtain ⟨hrok, hrst⟩ := hrs_ok ri.val hrilt
                    rw [← hrs_eq] at hrok hrst
                    apply WP.spec_bind (hring_exit rspec.id rspec.full_barrier rspec.empty_barrier ebs.expected_arrivals rs hrok)
                    intro rr hrr
                    cases rr with
                    | Err err_r => step as ⟨ri1, hri1⟩; exact ⟨by omega, (fun h => by cases h), by omega⟩
                    | Ok _ =>
                      step as ⟨ri1, hri1⟩
                      refine ⟨by omega, fun _ k hk si hsi => ?_, by omega⟩
                      by_cases hkr : k = ri.val
                      · subst hkr
                        have hsi' : si < rs.stages.val := by rw [hrst]; exact hsi
                        obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hrr si hsi'
                        rw [← hrs_eq]
                        refine ⟨h1, h2, h3, h4, h5, ?_⟩
                        rcases h6 with h0 | hexp
                        · exact Or.inl h0
                        · exact Or.inr ⟨ebi.val, hebilt, by rw [← hrspec_eq]; exact hebid, by rw [← hebs_eq]; exact hexp⟩
                      · exact hinv rfl k (by omega) si hsi
                · rename_i hge
                  have hrieq : ri.val = st.ring_states.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
                  simp only [WP.spec_ok]; exact ⟨trivial, fun _ k hk => hinv rfl k (by omega)⟩)
            ⟨Nat.zero_le _, fun _ _ h => by dsimp only at h; scalar_tac⟩)
        rintro ⟨s1, err0⟩ ⟨hs1, herr0⟩
        dsimp only at hs1 herr0
        subst hs1
        cases err0 with
        | some e => show (ok (core.result.Result.Err e)) ⦃ _ ⦄; simp only [WP.spec_ok]
        | none =>
          show (do let err1 ← verify.verify_exit_state_loop1 st.tmem_allocs none 0#usize; _) ⦃ _ ⦄
          unfold verify.verify_exit_state_loop1
          apply WP.spec_bind
            (loop.spec_decr_nat
              (fun (s : Option verify.VerifyFailure × Usize) => st.tmem_allocs.length - s.2.val)
              (fun s => s.2.val ≤ st.tmem_allocs.length ∧
                (s.1 = none → ∀ ti < s.2.val, (st.tmem_allocs.val[ti]!).active = false))
              (fun err_t => err_t = none → ∀ ti < st.tmem_allocs.length, (st.tmem_allocs.val[ti]!).active = false) _ _
              (by
                rintro ⟨e, ti⟩ ⟨htile, hinv⟩; dsimp only at htile hinv ⊢
                unfold verify.verify_exit_state_loop1.body
                cases e with
                | some _ => simp [core.option.Option.is_none, Option.isNone_some, WP.spec_ok]
                | none =>
                  simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                  split
                  · rename_i hlt; have htilt : ti.val < st.tmem_allocs.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
                    step as ⟨a, ha⟩
                    have ha_eq : a = st.tmem_allocs.val[ti.val]! := by rw [ha, getElem!_pos st.tmem_allocs.val ti.val htilt]
                    cases ha_act : a.active
                    · simp only [Bool.false_eq_true, ↓reduceIte]
                      step as ⟨ti1, hti1⟩
                      refine ⟨by omega, fun _ k hk => ?_, by omega⟩
                      by_cases hkt : k = ti.val
                      · subst hkt; rw [← ha_eq]; exact ha_act
                      · exact hinv rfl k (by omega)
                    · simp only [↓reduceIte]; step as ⟨ti1, hti1⟩
                      exact ⟨by omega, (fun h => by cases h), by omega⟩
                  · rename_i hge
                    have htieq : ti.val = st.tmem_allocs.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
                    simp only [WP.spec_ok]; intro _; rw [← htieq]; exact hinv rfl)
              ⟨Nat.zero_le _, fun _ _ h => by dsimp only at h; scalar_tac⟩)
          intro err1 herr1
          cases err1 with
          | some _ => dsimp only; simp only [WP.spec_ok]
          | none =>
            dsimp only
            cases hgrad : s1.requires_gradient_barrier
            · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨⟨by scalar_tac, by scalar_tac, hrb, herr0 rfl, herr1 rfl⟩, fun h => by cases h⟩
            · simp only [↓reduceIte]
              by_cases hrem : st.remat_barriers_seen = 0#usize
              · simp only [hrem, ↓reduceIte, WP.spec_ok]
              · simp only [hrem, ↓reduceIte, WP.spec_ok]
                exact ⟨⟨by scalar_tac, by scalar_tac, hrb, herr0 rfl, herr1 rfl⟩, fun _ => by scalar_tac⟩

set_option maxHeartbeats 600000 in
/-- **Top-level Static Schedule Verifier Soundness (`verify_schedule_sound`)**:
For EVERY `KernelSchedule` (whose nested loop ring snapshots fit in `Usize.max`) and EVERY
`TargetCapabilities`, `verify_schedule` NEVER panics, and every accepted `VerifiedReport`
certifies valid hardware geometry, SMEM ≤ `caps.max_smem_bytes`, `ValidBarriers`, `ValidRings`,
a complete certified per-slot barrier & ring transition trace (`InitWalkBarriersZero` +
`BarrierTraceOk` + `BarrierSlotBounds` + `ExitBarrierClean`), peak TMEM ≤ `caps.max_tmem_columns`,
at least one output view, and gradient-remat-barrier satisfaction. -/
theorem verify_schedule_sound
    (schedule : ir.KernelSchedule) (caps : ir.TargetCapabilities)
    (hslots_fit : schedule.ops.length * totalRingSlots schedule ≤ Usize.max) :
    verify.verify_schedule schedule caps ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok rep =>
        (∃ threads cluster_ctas, ValidGeometry schedule caps threads cluster_ctas rep.smem_bytes) ∧
        ValidBarriers schedule ∧
        ValidRings schedule ∧
        (∃ st0 st_end,
          InitWalkBarriersZero schedule st0 ∧
          BarrierTraceOk schedule st0 schedule.ops.val st_end ∧
          BarrierSlotBounds schedule st_end ∧
          ExitBarrierClean schedule st_end) ∧
        rep.peak_tmem_columns.val ≤ caps.max_tmem_columns.val ∧
        rep.num_outputs.val > 0 ∧
        (schedule.requires_gradient_barrier = true → rep.remat_barriers_seen.val > 0) ⦄ := by
  unfold verify.verify_schedule
  step as ⟨rg, hrg⟩
  cases rg with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok geom =>
    rcases geom with ⟨threads, cluster_ctas, smem_bytes⟩
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step as ⟨rr⟩
    cases rr with
    | Err _ =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok _ =>
      simp only [bind_ok]
      step as ⟨rv, hrv⟩
      cases rv with
      | Err _ =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | Ok vpair =>
        rcases vpair with ⟨num_outputs, num_operands⟩
        simp only [bind_ok]
        step as ⟨rb, hvb⟩
        cases rb with
        | Err _ =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok _ =>
          simp only [bind_ok]
          step as ⟨r_rings, h_rings⟩
          cases r_rings with
          | Err _ =>
            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          | Ok ring_states =>
            obtain ⟨hvr, hrs_len, hrs_all⟩ := h_rings
            have hrs_ok : ∀ ri < ring_states.length,
                RingStateOk (ring_states.val[ri]!) ∧
                (ring_states.val[ri]!).stages = (schedule.rings.val[ri]!).stages :=
              fun ri hri => ⟨(hrs_all ri hri).1, (hrs_all ri hri).2.1⟩
            simp only [bind_ok]
            unfold verify.verify_schedule_loop0
            apply WP.spec_bind
              (loop.spec_decr_nat
                (fun (s : Usize × Usize) => ring_states.length - s.2.val)
                (fun s => s.2.val ≤ ring_states.length ∧
                  s.1.val = min Usize.max ((schedule.rings.val.take s.2.val).map (fun r => r.stages.val)).sum)
                (fun tot => tot.val = min Usize.max (totalRingSlots schedule)) _ _
                (by
                  rintro ⟨tot, i⟩ ⟨hle, htot⟩; dsimp only at hle htot ⊢
                  unfold verify.verify_schedule_loop0.body
                  dsimp only
                  split
                  · rename_i hlt; have hilt : i.val < ring_states.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
                    step as ⟨rs, hrs⟩; simp only [lift, bind_ok]
                    have hrs_eq : rs = ring_states.val[i.val]! := by rw [hrs, getElem!_pos ring_states.val i.val hilt]
                    obtain ⟨hrok, hrst⟩ := hrs_ok i.val hilt
                    rw [← hrs_eq] at hrok hrst
                    have hstep_i :
                        ((schedule.rings.val.take (i.val + 1)).map (fun r => r.stages.val)).sum =
                        ((schedule.rings.val.take i.val).map (fun r => r.stages.val)).sum + rs.slot_filled.length := by
                      have hi' : i.val < schedule.rings.val.length := by simpa [alloc.vec.Vec.length] using (show i.val < schedule.rings.length by omega)
                      rw [List.take_succ_eq_append_getElem hi', List.map_append, List.sum_append,
                          List.map_singleton, List.sum_singleton, hrok.filled_len, hrst, getElem!_pos schedule.rings.val i.val hi']
                    step as ⟨i1, hi1⟩
                    refine ⟨by omega, ?_, by omega⟩
                    rw [usize_saturating_add_val_v, hi1, hstep_i]
                    have hlen_f : (alloc.vec.Vec.len rs.slot_filled).val = rs.slot_filled.length := rfl
                    rw [hlen_f, htot]; omega
                  · rename_i hge
                    have hieq : i.val = ring_states.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
                    simp only [WP.spec_ok]
                    have htake_all : schedule.rings.val.take i.val = schedule.rings.val := by
                      apply List.take_of_length_le
                      simpa [alloc.vec.Vec.length] using (show schedule.rings.length ≤ i.val by omega)
                    rw [htot, htake_all]; rfl)
                ⟨Nat.zero_le _, by simp⟩)
            intro total_ring_slots htrs
            step as ⟨bi_vec, hbi_eq⟩
            step as ⟨ba_vec, hba_eq⟩
            step as ⟨be_vec, hbe_eq⟩
            step as ⟨bc_vec, hbc_eq⟩
            step as ⟨bp_vec, hbp_eq⟩
            have hbi_len : bi_vec.length = schedule.barriers.length := by
              simp [alloc.vec.Vec.length, hbi_eq, alloc.vec.Vec.len]
            have hba_len : ba_vec.length = schedule.barriers.length := by
              simp [alloc.vec.Vec.length, hba_eq, alloc.vec.Vec.len]
            have hbe_len : be_vec.length = schedule.barriers.length := by
              simp [alloc.vec.Vec.length, hbe_eq, alloc.vec.Vec.len]
            have hbc_len : bc_vec.length = schedule.barriers.length := by
              simp [alloc.vec.Vec.length, hbc_eq, alloc.vec.Vec.len]
            have hbp_len : bp_vec.length = schedule.barriers.length := by
              simp [alloc.vec.Vec.length, hbp_eq, alloc.vec.Vec.len]
            let st0 : verify.VerifyWalkState :=
              { barrier_inited := bi_vec,
                barrier_arrivals := ba_vec,
                barrier_expected_tx := be_vec,
                barrier_credited_tx := bc_vec,
                barrier_phase := bp_vec,
                ring_states := ring_states,
                total_ring_slots := total_ring_slots,
                masked_depth := 0#u32,
                loop_depth := 0#u32,
                scope_stack := alloc.vec.Vec.new Std.U8,
                loop_trip_stack := alloc.vec.Vec.new Std.U64,
                loop_filled_stack := alloc.vec.Vec.new Bool,
                smem_generic_dirty := false,
                tmem_allocs := alloc.vec.Vec.new verify.ActiveTmem,
                live_tmem_cols := 0#u32,
                peak_tmem_cols := 0#u32,
                remat_barriers_seen := 0#usize }
            have hinit0 : InitWalkBarriersZero schedule st0 := by
              refine ⟨fun bi hbi => ?_, fun ri hri => (hrs_all ri (by omega)).2.2⟩
              have hbi' : bi < (alloc.vec.Vec.len schedule.barriers).val := hbi
              dsimp [st0]
              simp only [hbi_eq, hba_eq, hbe_eq, hbc_eq, hbp_eq, list_get!_replicate_v _ _ hbi']
              exact ⟨trivial, rfl, rfl, rfl, rfl⟩
            have hbounds0 : BarrierSlotBounds schedule st0 := by
              refine ⟨fun bi hbi => ?_, fun ri hri si hsi => ?_⟩
              · obtain ⟨_, h1, _, _, h2⟩ := hinit0.1 bi hbi
                exact ⟨by omega, by omega⟩
              · have hr0 := hinit0.2 ri hri si (by dsimp only [st0]; rw [(hrs_ok ri (by omega)).2]; exact hsi)
                obtain ⟨_, _, _, hfa, hfe, htx, hfp, hea, hep, _, hpp, hcp⟩ := hr0
                exact ⟨by omega, by omega, by omega, by omega, by omega, by omega,
                  fun _ _ _ => ⟨by omega, fun _ => by omega⟩, fun _ _ _ => by omega⟩
            unfold verify.verify_schedule_loop1
            apply WP.spec_bind
              (loop.spec_decr_nat
                (fun (s : verify.VerifyWalkState × Option verify.VerifyFailure × Usize) =>
                  schedule.ops.length - s.2.2.val)
                (fun s => s.2.2.val ≤ schedule.ops.length ∧
                  WalkInv schedule caps s.2.2.val s.1 ∧
                  (s.2.1 = none →
                    BarrierSlotBounds schedule s.1 ∧
                    BarrierTraceOk schedule st0 (schedule.ops.val.take s.2.2.val) s.1))
                (fun p => WalkInv schedule caps schedule.ops.length p.1 ∧
                  (p.2 = none →
                    BarrierSlotBounds schedule p.1 ∧
                    BarrierTraceOk schedule st0 schedule.ops.val p.1)) _ _
                (by
                  rintro ⟨st, err, oi⟩ ⟨hoile, hwinv, hbar_inv⟩; dsimp only at hoile hwinv hbar_inv ⊢
                  unfold verify.verify_schedule_loop1.body
                  cases err with
                  | some _ =>
                    simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10⟩ := hwinv
                    exact ⟨⟨a1, a2, a3, a4, by omega, by omega, by omega, by omega,
                      le_trans a9 (Nat.mul_le_mul_right _ hoile), a10⟩, fun h => by cases h⟩
                  | none =>
                    simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                    obtain ⟨hbounds, htrace⟩ := hbar_inv rfl
                    split
                    · rename_i hlt
                      have hoilt : oi.val < schedule.ops.length := by simp [alloc.vec.Vec.len] at hlt; scalar_tac
                      apply WP.spec_bind (verify_one_op_spec schedule caps cluster_ctas oi st hoilt hslots_fit hvb hvr hwinv hbounds)
                      rintro ⟨op_res, st1⟩ ⟨hwinv1, hop_ok⟩
                      cases op_res with
                      | Err e =>
                        step as ⟨oi1, hoi1⟩
                        exact ⟨by omega, by simpa [hoi1] using hwinv1, (fun h => by cases h), by omega⟩
                      | Ok _ =>
                        obtain ⟨hbounds1, hstep1⟩ := hop_ok rfl
                        step as ⟨oi1, hoi1⟩
                        have hoi_lt' : oi.val < schedule.ops.val.length := by simpa [alloc.vec.Vec.length] using hoilt
                        refine ⟨by omega, by simpa [hoi1] using hwinv1, fun _ => ⟨hbounds1, ?_⟩, by omega⟩
                        rw [hoi1, List.take_succ_eq_append_getElem hoi_lt', ← getElem!_pos schedule.ops.val oi.val hoi_lt']
                        exact BarrierTraceOk.snoc htrace hstep1
                    · rename_i hge
                      have hoieq : oi.val = schedule.ops.length := by simp [alloc.vec.Vec.len] at hge; scalar_tac
                      simp only [WP.spec_ok]
                      refine ⟨by rwa [← hoieq], fun _ => ⟨hbounds, ?_⟩⟩
                      have htake : schedule.ops.val.take oi.val = schedule.ops.val := by
                        apply List.take_of_length_le
                        simpa [alloc.vec.Vec.length] using (show schedule.ops.length ≤ oi.val by omega)
                      rwa [← htake])
                ⟨Nat.zero_le _, by
                  dsimp only [WalkInv, st0]
                  exact ⟨⟨hbi_len, hba_len, hbe_len, hbc_len, hbp_len⟩, hrs_len, hrs_ok, Nat.zero_le _,
                    by simp [alloc.vec.Vec.length, alloc.vec.Vec.new],
                    by simp [alloc.vec.Vec.length, alloc.vec.Vec.new],
                    by simp [alloc.vec.Vec.length, alloc.vec.Vec.new],
                    by simp,
                    by simp [alloc.vec.Vec.length, alloc.vec.Vec.new],
                    htrs⟩,
                  fun _ => ⟨hbounds0, BarrierTraceOk.nil st0⟩⟩)
            rintro ⟨st, err⟩ ⟨hwinv_end, hbar_end⟩
            dsimp only at hwinv_end hbar_end
            cases err with
            | some e => show (ok (core.result.Result.Err e)) ⦃ _ ⦄; simp only [WP.spec_ok]
            | none =>
              obtain ⟨hbounds_end, htrace_end⟩ := hbar_end rfl
              show (do let re ← verify.verify_exit_state schedule st; _) ⦃ _ ⦄
              apply WP.spec_bind (verify_exit_state_spec schedule st hvr hwinv_end.1 hwinv_end.2.1 hwinv_end.2.2.1)
              intro re hre
              cases re with
              | Err _ =>
                simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
              | Ok _ =>
                simp only [bind_ok, WP.spec_ok]
                exact ⟨⟨threads, cluster_ctas, hrg⟩, hvb, hvr,
                  ⟨st0, st, hinit0, htrace_end, hbounds_end, hre.1⟩,
                  hwinv_end.2.2.2.1, hrv, hre.2⟩

/-- Each logical ordinal belongs to the unique resident worker equal
to its remainder. The wave count is an exclusive bound even at zero. -/
theorem worker_waves_spec (tiles workers worker : Std.U64) :
    work_domain.worker_waves tiles workers worker ⦃ waves =>
      ∀ i : ℕ, i < waves.val ↔
        worker.val < workers.val ∧ worker.val + i * workers.val < tiles.val ⦄ := by
  unfold work_domain.worker_waves
  split
  · simp only [WP.spec_ok]
    intro i
    have : workers.val ≤ worker.val := by scalar_tac
    change i < 0 ↔ _
    omega
  · have hw : worker.val < workers.val := by scalar_tac
    split
    · simp only [WP.spec_ok]
      intro i
      have : tiles.val ≤ worker.val := by scalar_tac
      change i < 0 ↔ _
      omega
    · have ht : worker.val < tiles.val := by scalar_tac
      have hp : 0 < workers.val := by omega
      step as ⟨t, h₀⟩
      step as ⟨d, h₁⟩
      step as ⟨q, h₂⟩
      have hq : q.val ≤ d.val := by rw [h₂]; exact Nat.div_le_self _ _
      step as ⟨r, h₃⟩
      rename_i i
      have hi : i < r.val ↔ i ≤ q.val := by omega
      rw [hi, h₂, Nat.le_div_iff_mul_le hp]
      omega

/-- Physical overlays and work slices have a nonempty half-open
extent whose every selected byte or step belongs to the allocation. -/
theorem contains_interval_spec (capacity first stop : Std.U64) :
    work_domain.contains_interval capacity first stop ⦃ valid =>
      valid = true ↔ first.val < stop.val ∧ stop.val ≤ capacity.val ⦄ := by
  unfold work_domain.contains_interval
  split <;> simp [WP.spec_ok] <;> scalar_tac

/-- The lifetime checker omits a conflict edge only if no address
belongs to both members of the same shared allocation. -/
theorem disjoint_spec (a b c d : Std.U64) :
    work_domain.disjoint a b c d ⦃ separate =>
      separate = true → ∀ i : ℕ, a.val ≤ i → i < b.val → c.val ≤ i → i < d.val → False ⦄ := by
  unfold work_domain.disjoint
  split <;> simp [WP.spec_ok] <;> intros <;> scalar_tac

end Rime.Schedule
