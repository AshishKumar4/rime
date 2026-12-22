module
public import Aeneas
public import Mathlib.Algebra.Order.Archimedean.Basic
public import Mathlib.Data.Rat.Floor
public import Mathlib.Order.Bounds.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
@[expose] public section

/-!
# When a pipeline is as fast as its hardware allows

A kernel's operations start once what they wait for is over: an engine that has taken the operation
before them, or an earlier operation's result (`Wait`). Two questions, answered for all durations:

* **One run.** The least start times any schedule of the waits can give (`asap_least`). Of kernels of
  one order of operations, one whose waits correctness needs, each implied by the needed ones and they
  by it, starts every operation as early as any correct one (`no_extra_waits_optimal`); and only such
  a one does for all durations, any other wait delaying its operation for some (`extra_wait_costs`).
  The order itself, and the waits it needs, are given: a chain correctness needs stays a chain.
* **The steady state.** Operations repeated turn after turn, one waiting `lag` turns back. The least
  period any schedule keeps is the largest ratio of cycles to turns around a loop of waits
  (`period_eq_max_cycle_ratio`). For a ring of `S` slots between a loader and a matrix engine that is
  `max (T_load, T_mma, (L_load + L_mma) / S)` (`step_period`), reached with the fewest slots at
  `⌈(L_load + L_mma) / max (T_load, T_mma)⌉` (`stages_least`). Two slots or more are strictly faster
  than one where a load and its multiply take longer than either engine is held (`overlap_faster`).

A tile of `K` steps whose accumulator one of `U` buffers holds until it is drained takes at least the
largest of its engines', slots' and buffers' ratios (`tile_period_ge`), and exactly that where the
matrix engine is the slowest and has slots enough (`tile_period`). Elsewhere a loop through slots and
buffers both can be slower than any of the three (`tile_bound_not_reached`).
-/

namespace Rime.Schedule.Pipeline

/-! ## One run -/

/-- What an operation waits for of an earlier one: that it has left its engine, or its result. -/
inductive On
  | engine
  | result

/-- Operation `next` waits for operation `first`. -/
structure Wait where
  first : ℕ
  next : ℕ
  on : On

/-- How long each operation holds its engine, and until its result is there. -/
structure Times where
  busy : ℕ → ℕ
  done : ℕ → ℕ
  busy_le_done : ∀ i, busy i ≤ done i

/-- The cycles from the start of what `w` waits for until it is over. -/
def Times.gap (t : Times) (w : Wait) : ℕ :=
  match w.on with
  | .engine => t.busy w.first
  | .result => t.done w.first

/-- Start times that respect every wait. -/
def Starts (t : Times) (ws : List Wait) (s : ℕ → ℕ) : Prop :=
  ∀ w ∈ ws, s w.first + t.gap w ≤ s w.next

/-- The largest of a list, 0 of none. -/
def largest (l : List ℕ) : ℕ := l.foldr max 0

theorem le_largest {a : ℕ} : ∀ {l : List ℕ}, a ∈ l → a ≤ largest l
  | _ :: _, h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact le_max_left _ _
    · exact le_trans (le_largest h) (le_max_right _ _)

theorem largest_le {b : ℕ} : ∀ {l : List ℕ}, (∀ a ∈ l, a ≤ b) → largest l ≤ b
  | [], _ => Nat.zero_le _
  | a :: _, h => max_le (h a List.mem_cons_self)
      (largest_le fun c hc => h c (List.mem_cons_of_mem _ hc))

/-- Each operation as soon as all it waits for is over. -/
def asap (t : Times) (ws : List Wait) (v : ℕ) : ℕ :=
  largest (ws.map fun w =>
    if _h : w.next = v ∧ w.first < v then asap t ws w.first + t.gap w else 0)
termination_by v

theorem le_asap (t : Times) {ws : List Wait} {w : Wait} (hw : w ∈ ws) (hf : w.first < w.next) :
    asap t ws w.first + t.gap w ≤ asap t ws w.next := by
  conv_rhs => rw [asap]
  apply le_largest
  refine List.mem_map.mpr ⟨w, hw, ?_⟩
  simp [hf]

/-- Starting as soon as possible respects every wait on an earlier operation. -/
theorem asap_starts (t : Times) {ws : List Wait} (hf : ∀ w ∈ ws, w.first < w.next) :
    Starts t ws (asap t ws) := fun w hw => le_asap t hw (hf w hw)

/-- No schedule that respects the waits starts an operation earlier. -/
theorem asap_least {t : Times} {ws : List Wait} {s : ℕ → ℕ} (h : Starts t ws s) :
    ∀ v, asap t ws v ≤ s v := by
  intro v
  induction v using Nat.strong_induction_on with
  | _ v ih =>
    rw [asap]
    apply largest_le
    intro a ha
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp ha
    split
    · rename_i hv
      have h1 := h w hw
      rw [hv.1] at h1
      exact le_trans (Nat.add_le_add_right (ih _ hv.2) _) h1
    · exact Nat.zero_le _

/-- Fewer waits delay nothing. -/
theorem asap_mono (t : Times) {ws ws' : List Wait} (h : ∀ w ∈ ws, w ∈ ws') :
    ∀ v, asap t ws v ≤ asap t ws' v := by
  intro v
  induction v using Nat.strong_induction_on with
  | _ v ih =>
    rw [asap]
    apply largest_le
    intro a ha
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp ha
    split
    · rename_i hv
      obtain ⟨rfl, hf⟩ := hv
      exact le_trans (Nat.add_le_add_right (ih _ hf) _) (le_asap t (h w hw) hf)
    · exact Nat.zero_le _

/-- A chain of waits from operation `i` to `j` that starts with one on `want` or, a result being
later than its engine's release, on more. -/
inductive Leads (ws : List Wait) (want : On) : ℕ → ℕ → Prop
  | wait {w : Wait} : w ∈ ws → (want = .result → w.on = .result) → Leads ws want w.first w.next
  | step {i : ℕ} {w : Wait} : Leads ws want i w.first → w ∈ ws → Leads ws want i w.next

/-- What a chain of waits implies, whatever the durations. -/
theorem Leads.holds {ws : List Wait} {want : On} {i j : ℕ} (h : Leads ws want i j) {t : Times}
    {s : ℕ → ℕ} (hs : Starts t ws s) : s i + t.gap ⟨i, j, want⟩ ≤ s j := by
  induction h with
  | @wait w hw hon =>
    refine le_trans (Nat.add_le_add_left ?_ _) (hs w hw)
    cases want with
    | result => simp only [Times.gap, hon rfl, le_refl]
    | engine =>
      simp only [Times.gap]
      split
      · exact le_refl _
      · exact t.busy_le_done _
  | @step i w _ hw ih =>
    have h1 := hs w hw
    have h2 : t.gap ⟨i, w.next, want⟩ = t.gap ⟨i, w.first, want⟩ := rfl
    omega

/-- **A kernel that waits for nothing it need not is optimal.** Where correctness needs the waits
`need`, a kernel with the waits `ws` is correct if they imply each needed one, and if the needed ones
imply each of them it starts every operation as early as any correct schedule does: for all
durations at once, no timing measured. -/
theorem no_extra_waits_optimal {need ws : List Wait} (hf : ∀ w ∈ ws, w.first < w.next)
    (hsafe : ∀ w ∈ need, Leads ws w.on w.first w.next)
    (hexact : ∀ w ∈ ws, Leads need w.on w.first w.next) (t : Times) :
    Starts t need (asap t ws) ∧ ∀ s, Starts t need s → ∀ v, asap t ws v ≤ s v :=
  ⟨fun w hw => (hsafe w hw).holds (asap_starts t hf),
    fun _ hs => asap_least fun w hw => (hexact w hw).holds hs⟩

theorem Leads.lt {ws : List Wait} (hf : ∀ w ∈ ws, w.first < w.next) {want : On} {i j : ℕ}
    (h : Leads ws want i j) : i < j := by
  induction h with
  | @wait w hw _ => exact hf w hw
  | @step i w _ hw ih => exact lt_trans ih (hf w hw)

open Classical in
/-- **Any other wait costs time.** A wait that the needed ones do not imply delays its operation for
some durations: with all else instant, by what it waits for. So a kernel is optimal for all durations
exactly where it has no such wait. -/
theorem extra_wait_costs {need : List Wait} (hn : ∀ w ∈ need, w.first < w.next) {w : Wait}
    (hw : w.first < w.next) (hne : ¬ Leads need w.on w.first w.next) :
    ∃ t : Times, ∀ ws, w ∈ ws → asap t need w.next < asap t ws w.next := by
  let one : ℕ → ℕ := fun i => if i = w.first then 1 else 0
  let t : Times :=
    { busy := fun i => if w.on = .engine then one i else 0
      done := one
      busy_le_done := fun i => by split <;> omega }
  have hgap : ∀ x : Wait, t.gap x = 0 ∨
      t.gap x = 1 ∧ x.first = w.first ∧ (w.on = .result → x.on = .result) := by
    rintro ⟨i, j, on⟩
    by_cases hi : i = w.first
    · cases on with
      | result => exact .inr ⟨by simp [t, one, Times.gap, hi], hi, fun _ => rfl⟩
      | engine =>
        by_cases ho : w.on = .engine
        · exact .inr ⟨by simp [t, one, Times.gap, hi, ho], hi, fun h => by rw [ho] at h; cases h⟩
        · exact .inl (by simp [t, Times.gap, ho])
    · exact .inl (by cases on <;> simp [t, one, Times.gap, hi])
  -- under the needed waits alone, only what a chain from the one operation reaches is delayed
  let s : ℕ → ℕ := fun v => if Leads need w.on w.first v then 1 else 0
  have hin : ∀ {v}, Leads need w.on w.first v → s v = 1 := fun h => by simp [s, h]
  have hout : ∀ {v}, ¬ Leads need w.on w.first v → s v = 0 := fun h => by simp [s, h]
  have hs : Starts t need s := by
    intro x hx
    by_cases h1 : Leads need w.on w.first x.first
    · rw [hin h1, hin (h1.step hx)]
      rcases hgap x with h | ⟨-, h, -⟩
      · rw [h]
      · exact absurd (h1.lt hn) (by rw [h]; exact lt_irrefl _)
    · rw [hout h1]
      rcases hgap x with h | ⟨h, h2, h3⟩
      · rw [h]; exact Nat.zero_le _
      · have h4 : Leads need w.on w.first x.next := h2 ▸ Leads.wait hx h3
        rw [hin h4, h]
  refine ⟨t, fun ws hws => ?_⟩
  have h0 := asap_least hs w.next
  rw [hout hne] at h0
  have h1 : t.gap w = 1 := by
    obtain ⟨i, j, on⟩ := w
    cases on <;> simp [t, one, Times.gap]
  have h2 := le_asap t hws hw
  omega

/-! ## Start times under waits that go round -/

/-- `dst` starts at least `gap` after `src`; a negative `gap` lets it start before. -/
structure Edge (V : Type) where
  src : V
  dst : V
  gap : ℚ

/-- Start times that respect every edge. -/
def Fits {V : Type} (E : List (Edge V)) (x : V → ℚ) : Prop :=
  ∀ e ∈ E, x e.src + e.gap ≤ x e.dst

/-- A walk along edges, and its gaps' sum. -/
inductive Walk {V : Type} (E : List (Edge V)) : V → V → ℚ → Prop
  | edge {e : Edge V} : e ∈ E → Walk E e.src e.dst e.gap
  | append {u v w : V} {a b : ℚ} : Walk E u v a → Walk E v w b → Walk E u w (a + b)

theorem exists_below : ∀ U : List ℚ, ∃ t, ∀ u ∈ U, t ≤ u
  | [] => ⟨0, fun _ h => absurd h List.not_mem_nil⟩
  | u :: U => by
    obtain ⟨t, ht⟩ := exists_below U
    refine ⟨min u t, fun v hv => ?_⟩
    rcases List.mem_cons.mp hv with rfl | hv
    · exact min_le_left _ _
    · exact le_trans (min_le_right _ _) (ht v hv)

theorem exists_between : ∀ L U : List ℚ, (∀ l ∈ L, ∀ u ∈ U, l ≤ u) →
    ∃ t, (∀ l ∈ L, l ≤ t) ∧ ∀ u ∈ U, t ≤ u
  | [], U, _ => by
    obtain ⟨t, ht⟩ := exists_below U
    exact ⟨t, fun _ h => absurd h List.not_mem_nil, ht⟩
  | l :: L, U, h => by
    obtain ⟨t, h1, h2⟩ := exists_between L U fun a ha => h a (List.mem_cons_of_mem _ ha)
    refine ⟨max l t, fun a ha => ?_, fun u hu => max_le (h l List.mem_cons_self u hu) (h2 u hu)⟩
    rcases List.mem_cons.mp ha with rfl | ha
    · exact le_max_left _ _
    · exact le_trans (h1 a ha) (le_max_right _ _)

/-- Edges have start times that respect them where no walk returns later than it left: a vertex is
removed, each path through it an edge of its own, and put back between its neighbours. -/
theorem fits_of_walks {V : Type} [DecidableEq V] : ∀ (vs : List V) (E : List (Edge V)),
    (∀ e ∈ E, e.src ∈ vs ∧ e.dst ∈ vs) → (∀ v c, Walk E v v c → c ≤ 0) → ∃ x, Fits E x
  | [], E, hE, _ => ⟨fun _ => 0, fun e he => absurd (hE e he).1 List.not_mem_nil⟩
  | z :: vs, E, hE, hW => by
    let into := E.filter fun e => decide (e.src ≠ z ∧ e.dst = z)
    let out := E.filter fun e => decide (e.src = z ∧ e.dst ≠ z)
    let apart := E.filter fun e => decide (e.src ≠ z ∧ e.dst ≠ z)
    let past := into.flatMap fun a => out.map fun b => (⟨a.src, b.dst, a.gap + b.gap⟩ : Edge V)
    have hinto : ∀ e, e ∈ into ↔ e ∈ E ∧ e.src ≠ z ∧ e.dst = z := fun e => by
      simp only [into, List.mem_filter, decide_eq_true_eq]
    have hout : ∀ e, e ∈ out ↔ e ∈ E ∧ e.src = z ∧ e.dst ≠ z := fun e => by
      simp only [out, List.mem_filter, decide_eq_true_eq]
    have hapart : ∀ e, e ∈ apart ↔ e ∈ E ∧ e.src ≠ z ∧ e.dst ≠ z := fun e => by
      simp only [apart, List.mem_filter, decide_eq_true_eq]
    have hpast : ∀ e, e ∈ past ↔ ∃ a ∈ into, ∃ b ∈ out,
        (⟨a.src, b.dst, a.gap + b.gap⟩ : Edge V) = e := fun e => by
      simp only [past, List.mem_flatMap, List.mem_map]
    have hin : ∀ v, v ∈ z :: vs → v ≠ z → v ∈ vs := fun v hv hne =>
      (List.mem_cons.mp hv).resolve_left hne
    have hsub : ∀ e ∈ apart ++ past, e.src ∈ vs ∧ e.dst ∈ vs := by
      intro e he
      rcases List.mem_append.mp he with he | he
      · obtain ⟨h1, h2, h3⟩ := (hapart e).mp he
        exact ⟨hin _ (hE e h1).1 h2, hin _ (hE e h1).2 h3⟩
      · obtain ⟨a, ha, b, hb, rfl⟩ := (hpast e).mp he
        obtain ⟨a1, a2, -⟩ := (hinto a).mp ha
        obtain ⟨b1, -, b3⟩ := (hout b).mp hb
        exact ⟨hin _ (hE a a1).1 a2, hin _ (hE b b1).2 b3⟩
    have hwalk : ∀ {u v : V} {c : ℚ}, Walk (apart ++ past) u v c → Walk E u v c := by
      intro u v c h
      induction h with
      | @edge e he =>
        rcases List.mem_append.mp he with he | he
        · exact .edge ((hapart e).mp he).1
        · obtain ⟨a, ha, b, hb, rfl⟩ := (hpast e).mp he
          obtain ⟨a1, -, a3⟩ := (hinto a).mp ha
          obtain ⟨b1, b2, -⟩ := (hout b).mp hb
          have h1 : Walk E a.src z a.gap := a3 ▸ Walk.edge a1
          have h2 : Walk E z b.dst b.gap := b2 ▸ Walk.edge b1
          exact h1.append h2
      | append _ _ h1 h2 => exact h1.append h2
    obtain ⟨x, hx⟩ := fits_of_walks vs (apart ++ past) hsub fun v c h => hW v c (hwalk h)
    obtain ⟨t, hl, hu⟩ := exists_between (into.map fun a => x a.src + a.gap)
      (out.map fun b => x b.dst - b.gap) (by
        intro l hl u hu
        obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hl
        obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hu
        have h := hx _ (List.mem_append_right apart ((hpast _).mpr ⟨a, ha, b, hb, rfl⟩))
        dsimp only at h
        linarith)
    refine ⟨Function.update x z t, fun e he => ?_⟩
    by_cases hs : e.src = z <;> by_cases hd : e.dst = z
    · have h : Walk E z z e.gap := by
        have h1 := Walk.edge he
        rw [hs, hd] at h1
        exact h1
      rw [hs, hd]
      have := hW z _ h
      linarith
    · have h := hu _ (List.mem_map.mpr ⟨e, (hout e).mpr ⟨he, hs, hd⟩, rfl⟩)
      rw [hs, Function.update_self, Function.update_of_ne hd]
      linarith
    · have h := hl _ (List.mem_map.mpr ⟨e, (hinto e).mpr ⟨he, hs, hd⟩, rfl⟩)
      rw [hd, Function.update_self, Function.update_of_ne hs]
      exact h
    · rw [Function.update_of_ne hs, Function.update_of_ne hd]
      exact hx e (List.mem_append_left _ ((hapart e).mpr ⟨he, hs, hd⟩))

/-! ## The steady state -/

/-- Turn after turn, `dst` waits `gap` cycles from the start of the `src` of `lag` turns before. -/
structure Loop (V : Type) where
  src : V
  dst : V
  gap : ℕ
  lag : ℕ

/-- Start times, an operation's a turn, that respect every wait. -/
def Runs {V : Type} (L : List (Loop V)) (s : V → ℕ → ℚ) : Prop :=
  ∀ e ∈ L, ∀ k, s e.src k + e.gap ≤ s e.dst (k + e.lag)

/-- A turn every `P` cycles: no operation falls ever further behind that. -/
def Keeps {V : Type} (s : V → ℕ → ℚ) (P : ℚ) : Prop := ∃ C : V → ℚ, ∀ v k, s v k ≤ C v + P * k

/-- The periods some schedule keeps. -/
def periods {V : Type} (L : List (Loop V)) : Set ℚ := {P | ∃ s, Runs L s ∧ Keeps s P}

/-- A path of waits: its cycles, and the turns it goes back. -/
inductive Path {V : Type} (L : List (Loop V)) : V → V → ℕ → ℕ → Prop
  | edge {e : Loop V} : e ∈ L → Path L e.src e.dst e.gap e.lag
  | append {u v w : V} {a b m n : ℕ} : Path L u v a m → Path L v w b n → Path L u w (a + b) (m + n)

theorem Path.runs {V : Type} {L : List (Loop V)} {u v : V} {g n : ℕ} (h : Path L u v g n)
    {s : V → ℕ → ℚ} (hs : Runs L s) : ∀ k, s u k + g ≤ s v (k + n) := by
  induction h with
  | edge he => exact hs _ he
  | @append u v w a b m n _ _ h1 h2 =>
    intro k
    have e1 := h1 k
    have e2 := h2 (k + m)
    rw [← Nat.add_assoc]
    push_cast
    linarith

/-- A loop taken `m` times. -/
theorem Path.turns {V : Type} {L : List (Loop V)} {v : V} {g n : ℕ} (h : Path L v v g n)
    {s : V → ℕ → ℚ} (hs : Runs L s) : ∀ m : ℕ, s v 0 + m * g ≤ s v (m * n)
  | 0 => by simp
  | m + 1 => by
    have h1 := Path.turns h hs m
    have h2 := h.runs hs (m * n)
    have h3 : (m + 1) * n = m * n + n := by ring
    rw [h3]
    push_cast
    linarith

/-- No schedule beats a loop: it keeps no period below its cycles a turn. -/
theorem ratio_le {V : Type} {L : List (Loop V)} {v : V} {g n : ℕ} (h : Path L v v g n) {P : ℚ}
    (hP : P ∈ periods L) : (g : ℚ) ≤ P * n := by
  obtain ⟨s, hs, C, hC⟩ := hP
  by_contra hlt
  have hd : 0 < (g : ℚ) - P * n := by linarith [not_le.mp hlt]
  obtain ⟨m, hm⟩ := exists_nat_gt ((C v - s v 0) / ((g : ℚ) - P * n))
  have h1 := (div_lt_iff₀ hd).mp hm
  have h2 := h.turns hs m
  have h3 := hC v (m * n)
  push_cast at h3
  nlinarith

/-- A period no loop exceeds is kept. -/
theorem kept_of_ratios {V : Type} [DecidableEq V] {L : List (Loop V)} {P : ℚ}
    (hP : ∀ v g n, Path L v v g n → (g : ℚ) ≤ P * n) : P ∈ periods L := by
  let E : List (Edge V) := L.map fun e => ⟨e.src, e.dst, e.gap - P * e.lag⟩
  have hwalk : ∀ {u v : V} {c : ℚ}, Walk E u v c → ∃ g n : ℕ, Path L u v g n ∧ c = g - P * n := by
    intro u v c h
    induction h with
    | edge he =>
      obtain ⟨e, hm, rfl⟩ := List.mem_map.mp he
      exact ⟨e.gap, e.lag, .edge hm, rfl⟩
    | append _ _ h1 h2 =>
      obtain ⟨g, n, p, rfl⟩ := h1
      obtain ⟨g', n', p', rfl⟩ := h2
      exact ⟨g + g', n + n', p.append p', by push_cast; ring⟩
  obtain ⟨x, hx⟩ := fits_of_walks (E.flatMap fun e => [e.src, e.dst]) E
    (fun e he => ⟨List.mem_flatMap.mpr ⟨e, he, by simp⟩, List.mem_flatMap.mpr ⟨e, he, by simp⟩⟩)
    (fun v c h => by
      obtain ⟨g, n, p, rfl⟩ := hwalk h
      linarith [hP v g n p])
  refine ⟨fun v k => x v + P * k, fun e he k => ?_, x, fun _ _ => le_refl _⟩
  have h := hx _ (List.mem_map.mpr ⟨e, he, rfl⟩)
  dsimp only at h ⊢
  push_cast
  linarith

/-- **The least period is the largest ratio of a loop.** Where no loop of waits takes more than `P`
cycles a turn and one takes just that, `P` is the least period any schedule keeps. -/
theorem period_eq_max_cycle_ratio {V : Type} [DecidableEq V] {L : List (Loop V)} {P : ℚ}
    (hP : ∀ v g n, Path L v v g n → (g : ℚ) ≤ P * n) {v : V} {g n : ℕ} (h : Path L v v g n)
    (hn : 0 < n) (hat : (g : ℚ) = P * n) : IsLeast (periods L) P := by
  refine ⟨kept_of_ratios hP, fun Q hQ => ?_⟩
  have h1 := ratio_le h hQ
  rw [hat] at h1
  exact le_of_mul_le_mul_right h1 (by exact_mod_cast hn)

/-! ## A ring of slots between a loader and a matrix engine -/

/-- The two engines of a step. -/
inductive Engine
  | load
  | mma
  deriving DecidableEq

/-- A step's cycles: how long a load and a multiply hold their engines (`busy`), and until each is
over (`done`). -/
structure Step where
  loadBusy : ℕ
  loadDone : ℕ
  mmaBusy : ℕ
  mmaDone : ℕ

/-- The slower engine's cycles a step. -/
def Step.busy (p : Step) : ℕ := max p.loadBusy p.mmaBusy

/-- The cycles a slot is held at least: from its load until the multiply that reads it is over. -/
def Step.held (p : Step) : ℕ := p.loadDone + p.mmaDone

/-- What a step waits for with `S` slots: each engine for its step before, a multiply for its load,
and a load for the multiply that read its slot `S` steps before. -/
def Step.loops (p : Step) (S : ℕ) : List (Loop Engine) :=
  [⟨.load, .load, p.loadBusy, 1⟩, ⟨.mma, .mma, p.mmaBusy, 1⟩, ⟨.load, .mma, p.loadDone, 0⟩,
    ⟨.mma, .load, p.mmaDone, S⟩]

/-- The initiation interval with `S` slots. -/
def Step.interval (p : Step) (S : ℕ) : ℚ := max (p.busy : ℚ) ((p.held : ℚ) / S)

/-- **The initiation interval is exact**: `max (T_load, T_mma, (L_load + L_mma) / S)` cycles a step
are kept by some schedule, and by none fewer. -/
theorem step_period (p : Step) {S : ℕ} (hS : 0 < S) :
    IsLeast (periods (p.loops S)) (p.interval S) := by
  have hS' : (0 : ℚ) < S := by exact_mod_cast hS
  have hb : (p.busy : ℚ) ≤ p.interval S := le_max_left _ _
  have hl : (p.loadBusy : ℚ) ≤ p.busy := by exact_mod_cast le_max_left p.loadBusy p.mmaBusy
  have hm : (p.mmaBusy : ℚ) ≤ p.busy := by exact_mod_cast le_max_right p.loadBusy p.mmaBusy
  have hh : (p.held : ℚ) ≤ p.interval S * S := (div_le_iff₀ hS').mp (le_max_right _ _)
  have hhe : (p.held : ℚ) = p.loadDone + p.mmaDone := by simp [Step.held]
  constructor
  · refine ⟨fun v k => (match v with | .load => 0 | .mma => (p.loadDone : ℚ)) + p.interval S * k,
      fun e he k => ?_, fun v => match v with | .load => 0 | .mma => (p.loadDone : ℚ),
      fun _ _ => le_refl _⟩
    simp only [Step.loops, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl <;> dsimp only <;> push_cast <;> linarith
  · intro Q hQ
    have h1 := ratio_le (L := p.loops S) (Path.edge (e := (⟨.load, .load, p.loadBusy, 1⟩ : Loop Engine))
      (by simp [Step.loops])) hQ
    have h2 := ratio_le (L := p.loops S) (Path.edge (e := (⟨.mma, .mma, p.mmaBusy, 1⟩ : Loop Engine))
      (by simp [Step.loops])) hQ
    have h3 := ratio_le (L := p.loops S) (Path.append
      (Path.edge (e := (⟨.load, .mma, p.loadDone, 0⟩ : Loop Engine)) (by simp [Step.loops]))
      (Path.edge (e := (⟨.mma, .load, p.mmaDone, S⟩ : Loop Engine)) (by simp [Step.loops]))) hQ
    push_cast at h1 h2 h3
    refine max_le ?_ ((div_le_iff₀ hS').mpr ?_)
    · rw [Step.busy, Nat.cast_max]
      exact max_le (by linarith) (by linarith)
    · rw [hhe]; linarith

/-- The fewest slots with which nothing but an engine holds the pipeline up. -/
def Step.stages (p : Step) : ℕ := ⌈(p.held : ℚ) / p.busy⌉₊

/-- **The fewest stages**: the interval is the slower engine's own exactly from `p.stages` slots on. -/
theorem stages_least (p : Step) (hb : 0 < p.busy) {S : ℕ} (hS : 0 < S) :
    p.interval S = p.busy ↔ p.stages ≤ S := by
  have hS' : (0 : ℚ) < S := by exact_mod_cast hS
  have hb' : (0 : ℚ) < p.busy := by exact_mod_cast hb
  rw [Step.interval, max_eq_left_iff, Step.stages, Nat.ceil_le, div_le_iff₀ hS', div_le_iff₀ hb',
    mul_comm]

/-- **Overlap is strictly faster than one step after the other.** With a single slot a load waits for
the multiply before it, `L_load + L_mma` cycles a step where that is more than either engine takes;
any second slot takes fewer. -/
theorem overlap_faster (p : Step) (hh : p.busy < p.held) {S : ℕ} (hS : 2 ≤ S) :
    p.interval S < p.interval 1 := by
  have hS' : (2 : ℚ) ≤ S := by exact_mod_cast hS
  have hh' : (p.busy : ℚ) < p.held := by exact_mod_cast hh
  have h0 : (0 : ℚ) ≤ p.busy := Nat.cast_nonneg _
  have h1 : (p.held : ℚ) ≤ p.interval 1 := by
    refine le_trans (le_of_eq ?_) (le_max_right _ _)
    simp
  refine lt_of_lt_of_le (max_lt hh' ?_) h1
  rw [div_lt_iff₀ (by linarith)]
  nlinarith

/-! ## A tile whose accumulator is drained -/

/-- A tile's operations: the loads and multiplies of its steps, and draining its accumulator. -/
inductive Op
  | load (k : ℕ)
  | mma (k : ℕ)
  | drain
  deriving DecidableEq

/-- A tile: `steps` steps, `drain` cycles until its accumulator's buffer is free again, and `store`
more until the engine that drains it is. -/
structure Tile extends Step where
  steps : ℕ
  drain : ℕ
  store : ℕ

/-- What a tile waits for with `S` slots and `U` accumulator buffers, its last step the one before
the next tile's first. -/
def Tile.loops (p : Tile) (S U : ℕ) : List (Loop Op) :=
  (List.range p.steps).flatMap (fun k =>
    [⟨.load k, .load ((k + 1) % p.steps), p.loadBusy, (k + 1) / p.steps⟩,
      ⟨.mma k, .mma ((k + 1) % p.steps), p.mmaBusy, (k + 1) / p.steps⟩,
      ⟨.load k, .mma k, p.loadDone, 0⟩,
      ⟨.mma k, .load ((k + S) % p.steps), p.mmaDone, (k + S) / p.steps⟩]) ++
  [⟨.mma (p.steps - 1), .drain, p.mmaDone, 0⟩, ⟨.drain, .drain, p.drain + p.store, 1⟩,
    ⟨.drain, .mma 0, p.drain, U⟩]

/-- The cycles an accumulator buffer is held at least: from a tile's first multiply until it is drained. -/
def Tile.heldBuffer (p : Tile) : ℕ := (p.steps - 1) * p.mmaBusy + p.mmaDone + p.drain

theorem Tile.mem_loops {p : Tile} {S U : ℕ} {e : Loop Op} : e ∈ p.loops S U ↔
    (∃ k < p.steps, e = ⟨.load k, .load ((k + 1) % p.steps), p.loadBusy, (k + 1) / p.steps⟩ ∨
      e = ⟨.mma k, .mma ((k + 1) % p.steps), p.mmaBusy, (k + 1) / p.steps⟩ ∨
      e = ⟨.load k, .mma k, p.loadDone, 0⟩ ∨
      e = ⟨.mma k, .load ((k + S) % p.steps), p.mmaDone, (k + S) / p.steps⟩) ∨
    e = ⟨.mma (p.steps - 1), .drain, p.mmaDone, 0⟩ ∨ e = ⟨.drain, .drain, p.drain + p.store, 1⟩ ∨
    e = ⟨.drain, .mma 0, p.drain, U⟩ := by
  simp only [Tile.loops, List.mem_append, List.mem_flatMap, List.mem_range, List.mem_cons,
    List.not_mem_nil, or_false]

/-- Going `a` steps on and then `n` more. -/
theorem turns_add (a n : ℕ) {K : ℕ} (hK : 0 < K) :
    (a % K + n) % K = (a + n) % K ∧ a / K + (a % K + n) / K = (a + n) / K := by
  refine ⟨by rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod], ?_⟩
  have h : a + n = a % K + n + K * (a / K) := by have := Nat.div_add_mod a K; omega
  conv_rhs => rw [h, Nat.add_mul_div_left _ _ hK]
  omega

/-- `n`-step waits from `at' 0` on, `j` of them. -/
theorem path_stride {p : Tile} {S U : ℕ} {at' : ℕ → Op} {g n : ℕ} (hK : 0 < p.steps)
    (h : ∀ k < p.steps, Path (p.loops S U) (at' k) (at' ((k + n) % p.steps)) g ((k + n) / p.steps)) :
    ∀ j, Path (p.loops S U) (at' 0) (at' (((j + 1) * n) % p.steps)) ((j + 1) * g)
      (((j + 1) * n) / p.steps)
  | 0 => by simpa using h 0 hK
  | j + 1 => by
    have h1 := path_stride hK h j
    have h2 := h (((j + 1) * n) % p.steps) (Nat.mod_lt _ hK)
    obtain ⟨e1, e2⟩ := turns_add ((j + 1) * n) n hK
    have h3 := h1.append h2
    rw [e1, e2] at h3
    have e3 : (j + 1 + 1) * n = (j + 1) * n + n := by ring
    have e4 : (j + 1 + 1) * g = (j + 1) * g + g := by ring
    rw [e3, e4]
    exact h3

/-- All the way round: `K` waits of `n` steps each go `n` tiles back. -/
theorem path_round {p : Tile} {S U : ℕ} {at' : ℕ → Op} {g n : ℕ} (hK : 0 < p.steps)
    (h : ∀ k < p.steps, Path (p.loops S U) (at' k) (at' ((k + n) % p.steps)) g ((k + n) / p.steps)) :
    Path (p.loops S U) (at' 0) (at' 0) (p.steps * g) n := by
  have h1 := path_stride hK h (p.steps - 1)
  have e : p.steps - 1 + 1 = p.steps := by omega
  rw [e, Nat.mul_mod_right, Nat.mul_div_cancel_left _ hK] at h1
  exact h1

/-- A tile's multiplies, first to last. -/
theorem path_multiplies {p : Tile} {S U : ℕ} : ∀ j, j + 1 < p.steps →
    Path (p.loops S U) (.mma 0) (.mma (j + 1)) ((j + 1) * p.mmaBusy) 0
  | 0, hj => by
    have h : Path (p.loops S U) (.mma 0) (.mma ((0 + 1) % p.steps)) p.mmaBusy ((0 + 1) / p.steps) :=
      .edge (Tile.mem_loops.mpr (.inl ⟨0, by omega, .inr (.inl rfl)⟩))
    rw [Nat.mod_eq_of_lt hj, Nat.div_eq_of_lt hj] at h
    simpa using h
  | j + 1, hj => by
    have h1 := path_multiplies (p := p) (S := S) (U := U) j (by omega)
    have h2 : Path (p.loops S U) (.mma (j + 1)) (.mma ((j + 1 + 1) % p.steps)) p.mmaBusy
        ((j + 1 + 1) / p.steps) :=
      .edge (Tile.mem_loops.mpr (.inl ⟨j + 1, by omega, .inr (.inl rfl)⟩))
    rw [Nat.mod_eq_of_lt hj, Nat.div_eq_of_lt hj] at h2
    have h3 := h1.append h2
    have e : (j + 1 + 1) * p.mmaBusy = (j + 1) * p.mmaBusy + p.mmaBusy := by ring
    rw [e]
    exact h3

/-- **No tile is faster than its engines, slots and buffers.** Every period a schedule keeps is at
least `K` initiation intervals, the draining engine's `T_drain + T_store`, and the cycles a buffer is
held over the `U` there are. -/
theorem tile_period_ge (p : Tile) {S U : ℕ} (hK : 0 < p.steps) (hS : 0 < S) (hU : 0 < U) {Q : ℚ}
    (hQ : Q ∈ periods (p.loops S U)) :
    max (p.steps * p.interval S) (max ((p.drain + p.store : ℕ) : ℚ) ((p.heldBuffer : ℚ) / U)) ≤ Q := by
  have hS' : (0 : ℚ) < S := by exact_mod_cast hS
  have hU' : (0 : ℚ) < U := by exact_mod_cast hU
  have hK' : (0 : ℚ) < p.steps := by exact_mod_cast hK
  have hload := ratio_le (path_round (S := S) (U := U) (at' := .load) hK fun k hk =>
    .edge (Tile.mem_loops.mpr (.inl ⟨k, hk, .inl rfl⟩))) hQ
  have hmma := ratio_le (path_round (S := S) (U := U) (at' := .mma) hK fun k hk =>
    .edge (Tile.mem_loops.mpr (.inl ⟨k, hk, .inr (.inl rfl)⟩))) hQ
  have hslot := ratio_le (path_round (S := S) (U := U) (at' := .load) (g := p.loadDone + p.mmaDone)
    hK fun k hk => by
      have h1 : Path (p.loops S U) (.load k) (.mma k) p.loadDone 0 :=
        .edge (Tile.mem_loops.mpr (.inl ⟨k, hk, .inr (.inr (.inl rfl))⟩))
      have h2 : Path (p.loops S U) (.mma k) (.load ((k + S) % p.steps)) p.mmaDone
          ((k + S) / p.steps) :=
        .edge (Tile.mem_loops.mpr (.inl ⟨k, hk, .inr (.inr (.inr rfl))⟩))
      have h3 := h1.append h2
      rw [Nat.zero_add] at h3
      exact h3) hQ
  have hdrain := ratio_le (L := p.loops S U)
    (.edge (e := (⟨.drain, .drain, p.drain + p.store, 1⟩ : Loop Op))
      (Tile.mem_loops.mpr (.inr (.inr (.inl rfl))))) hQ
  have hbuffer : ((p.heldBuffer : ℕ) : ℚ) ≤ Q * U := by
    have h2 : Path (p.loops S U) (.mma (p.steps - 1)) .drain p.mmaDone 0 :=
      .edge (Tile.mem_loops.mpr (.inr (.inl rfl)))
    have h3 : Path (p.loops S U) .drain (.mma 0) p.drain U :=
      .edge (Tile.mem_loops.mpr (.inr (.inr (.inr rfl))))
    rcases Nat.eq_or_lt_of_le hK with h1 | h1
    · have e : p.steps - 1 = 0 := by omega
      rw [e] at h2
      have h := ratio_le (h2.append h3) hQ
      rw [Tile.heldBuffer, e]
      push_cast at h ⊢
      linarith
    · have h0 := path_multiplies (p := p) (S := S) (U := U) (p.steps - 2) (by omega)
      have e : p.steps - 2 + 1 = p.steps - 1 := by omega
      rw [e] at h0
      have h := ratio_le ((h0.append h2).append h3) hQ
      rw [Tile.heldBuffer]
      push_cast at h ⊢
      linarith
  push_cast at hload hmma hslot hdrain
  refine max_le ?_ (max_le ?_ ((div_le_iff₀ hU').mpr hbuffer))
  · rw [mul_comm, ← le_div_iff₀ hK', Step.interval]
    refine max_le ?_ ?_
    · rw [Step.busy, Nat.cast_max]
      refine max_le ?_ ?_ <;> rw [le_div_iff₀ hK'] <;> linarith
    · rw [div_le_div_iff₀ hS' hK', Step.held]
      push_cast
      linarith
  · push_cast
    linarith

/-- **Exactly that, where the matrix engine is the slowest and has slots enough**: the tile's period
is the largest of its multiplies, its draining, and its buffers. -/
theorem tile_period (p : Tile) {S U : ℕ} (hK : 0 < p.steps) (hS : 0 < S) (hU : 0 < U)
    (hl : p.loadBusy ≤ p.mmaBusy) (hs : p.held ≤ S * p.mmaBusy) :
    IsLeast (periods (p.loops S U)) (max ((p.steps * p.mmaBusy : ℕ) : ℚ)
      (max ((p.drain + p.store : ℕ) : ℚ) ((p.heldBuffer : ℚ) / U))) := by
  have hS' : (0 : ℚ) < S := by exact_mod_cast hS
  have hU' : (0 : ℚ) < U := by exact_mod_cast hU
  have hbusy : p.busy = p.mmaBusy := max_eq_right hl
  have hint : p.interval S = p.mmaBusy := by
    rw [Step.interval, hbusy, max_eq_left_iff, div_le_iff₀ hS']
    have : (p.held : ℚ) ≤ (S * p.mmaBusy : ℕ) := by exact_mod_cast hs
    push_cast at this
    linarith
  constructor
  · set P : ℚ := max ((p.steps * p.mmaBusy : ℕ) : ℚ)
      (max ((p.drain + p.store : ℕ) : ℚ) ((p.heldBuffer : ℚ) / U)) with hP
    have h1 : ((p.steps * p.mmaBusy : ℕ) : ℚ) ≤ P := le_max_left _ _
    have h2 : ((p.drain + p.store : ℕ) : ℚ) ≤ P := le_trans (le_max_left _ _) (le_max_right _ _)
    have h3 : (p.heldBuffer : ℚ) ≤ P * U :=
      (div_le_iff₀ hU').mp (le_trans (le_max_right _ _) (le_max_right _ _))
    have hK1 : ((p.steps - 1 : ℕ) : ℚ) = p.steps - 1 := by rw [Nat.cast_sub hK]; simp
    rw [Tile.heldBuffer] at h3
    push_cast at h1 h2 h3
    rw [hK1] at h3
    have hl' : (p.loadBusy : ℚ) ≤ p.mmaBusy := by exact_mod_cast hl
    have hs' : (p.loadDone : ℚ) + p.mmaDone ≤ S * p.mmaBusy := by
      have : ((p.loadDone + p.mmaDone : ℕ) : ℚ) ≤ (S * p.mmaBusy : ℕ) := by exact_mod_cast hs
      push_cast at this
      exact this
    -- each multiply right after the one before, each load just early enough for its own
    let off : Op → ℚ := fun v => match v with
      | .load k => k * p.mmaBusy
      | .mma k => p.loadDone + k * p.mmaBusy
      | .drain => p.loadDone + (p.steps - 1) * p.mmaBusy + p.mmaDone
    -- `n` steps on is as many multiplies later, a tile's worth of them a turn
    have hon : ∀ a : ℕ, (a : ℚ) * p.mmaBusy ≤
        ((a % p.steps : ℕ) : ℚ) * p.mmaBusy + P * ((a / p.steps : ℕ) : ℚ) := by
      intro a
      have h4 : (a : ℚ) = p.steps * ((a / p.steps : ℕ) : ℚ) + ((a % p.steps : ℕ) : ℚ) := by
        exact_mod_cast (Nat.div_add_mod a p.steps).symm
      have h5 : (p.steps : ℚ) * p.mmaBusy * ((a / p.steps : ℕ) : ℚ) ≤ P * ((a / p.steps : ℕ) : ℚ) :=
        mul_le_mul_of_nonneg_right h1 (Nat.cast_nonneg _)
      calc (a : ℚ) * p.mmaBusy
          = p.steps * p.mmaBusy * ((a / p.steps : ℕ) : ℚ) + ((a % p.steps : ℕ) : ℚ) * p.mmaBusy := by
            conv_lhs => rw [h4]
            ring
        _ ≤ _ := by linarith
    refine ⟨fun v k => off v + P * k, fun e he k => ?_, off, fun _ _ => le_refl _⟩
    rcases Tile.mem_loops.mp he with ⟨j, _, rfl | rfl | rfl | rfl⟩ | rfl | rfl | rfl
    · have h := hon (j + 1)
      simp only [off]
      push_cast at h ⊢
      linarith
    · have h := hon (j + 1)
      simp only [off]
      push_cast at h ⊢
      linarith
    · simp only [off]
      push_cast
      linarith
    · have h := hon (j + S)
      simp only [off]
      push_cast at h ⊢
      linarith
    · simp only [off]
      rw [hK1]
      push_cast
      linarith
    · simp only [off]
      push_cast
      linarith
    · simp only [off]
      push_cast
      linarith
  · intro Q hQ
    have h := tile_period_ge p hK hS hU hQ
    rw [hint] at h
    push_cast at h ⊢
    exact h

/-- **The three ratios are not the whole story.** Two steps, one slot and one buffer: the ratios give
22 cycles a tile, but its second multiply waits for the slot of its first and its accumulator for
both, and the least period is 27. -/
theorem tile_bound_not_reached :
    let p : Tile := ⟨⟨1, 10, 1, 1⟩, 2, 15, 0⟩
    max (p.steps * p.interval 1) (max ((p.drain + p.store : ℕ) : ℚ) ((p.heldBuffer : ℚ) / (1 : ℕ)))
      = 22 ∧ IsLeast (periods (p.loops 1 1)) 27 := by
  intro p
  refine ⟨by norm_num [p, Step.interval, Step.busy, Step.held, Tile.heldBuffer], ?_, ?_⟩
  · let off : Op → ℚ := fun v => match v with
      | .load k => 11 * k
      | .mma k => 10 + 11 * k
      | .drain => 22
    refine ⟨fun v k => off v + 27 * k, fun e he k => ?_, off, fun _ _ => le_refl _⟩
    rcases Tile.mem_loops.mp he with ⟨j, hj, h⟩ | rfl | rfl | rfl
    · have hj' : j = 0 ∨ j = 1 := by
        have : j < 2 := hj
        omega
      rcases hj' with rfl | rfl <;> rcases h with rfl | rfl | rfl | rfl <;> norm_num [off, p] <;>
        linarith
    all_goals (norm_num [off, p]; linarith)
  · intro Q hQ
    have h1 : Path (p.loops 1 1) (.mma 0) (.load 1) 1 0 :=
      .edge (e := (⟨.mma 0, .load 1, 1, 0⟩ : Loop Op)) (by simp [p, Tile.loops, List.range_succ])
    have h2 : Path (p.loops 1 1) (.load 1) (.mma 1) 10 0 :=
      .edge (e := (⟨.load 1, .mma 1, 10, 0⟩ : Loop Op)) (by simp [p, Tile.loops, List.range_succ])
    have h3 : Path (p.loops 1 1) (.mma 1) .drain 1 0 :=
      .edge (e := (⟨.mma 1, .drain, 1, 0⟩ : Loop Op)) (by simp [p, Tile.loops])
    have h4 : Path (p.loops 1 1) .drain (.mma 0) 15 1 :=
      .edge (e := (⟨.drain, .mma 0, 15, 1⟩ : Loop Op)) (by simp [p, Tile.loops])
    have h := ratio_le (((h1.append h2).append h3).append h4) hQ
    norm_num at h
    exact h

end Rime.Schedule.Pipeline
