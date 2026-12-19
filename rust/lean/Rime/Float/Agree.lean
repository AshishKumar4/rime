import Aeneas
import Rime.Float.Model

/-!
# A strict run agrees with Rust's until its first zero divisor

The extraction takes float division as an interpretation (`Division`). Under `Division.strict` a run
fails, an outer `Result` failure no extracted code catches, at its first zero divisor; under
`Division.exact`, Rust's, it divides on. `Agree s e` says that wherever the strict run `s` returns, the
exact run `e` returns the same value: the two agree up to the strict run's first failure. Every
combinator the extraction builds programs from preserves it (`agree_ok`, `agree_bind`, `agree_ite`,
`agree_loop`, `agree_refl` for code without a division, `agree_quot` for a division), so a strict run
that completes is the exact run, and the exact run divided by no zero.
-/

open Aeneas Aeneas.Std Aeneas.Data.Coinductive Lean.Order

namespace Rime.Strict

/-- The liberal precondition in which a failure, like divergence, meets every postcondition. -/
@[reducible] def failsFree : EffectWP RustEffect where
  State := Unit
  wp _ _ _ := True

instance : failsFree.Monotonic := ⟨by intros; trivial⟩

instance : failsFree.Conjunctive := ⟨by intros; trivial⟩

unseal Result in
/-- Wherever the strict run `s` returns, the exact run `e` returns the same value. -/
def Agree {α : Type u} (s e : Result α) : Prop :=
  DWLP failsFree (s : ITree RustEffect α) (fun v _ => e = .ok v) ()

unseal Result in
/-- A strict run that returns `v` is an exact run that returns `v`. -/
theorem Agree.ok_of {α : Type u} {s e : Result α} {v : α} (h : Agree s e) (hs : s = .ok v) :
    e = .ok v := by
  subst hs
  exact DWLP.ret_iff.mp h

unseal Result in
theorem agree_ok {α : Type u} (v : α) : Agree (.ok v) (.ok v) := DWLP.ret_iff.mpr rfl

unseal Result in
/-- A run without a division agrees with itself. -/
theorem agree_refl {α : Type u} (m : Result α) : Agree m m := by
  unfold Agree
  cases m using Result.cases with
  | ret v => exact DWLP.ret_iff.mpr rfl
  | vis i k => exact DWLP.vis trivial
  | div => exact DWLP.div

unseal Result in
theorem agree_bind {α : Type u} {β : Type v} {s e : Result α} {ks ke : α → Result β}
    (h : Agree s e) (hk : ∀ a, Agree (ks a) (ke a)) : Agree (bind s ks) (bind e ke) := by
  unfold Agree at *
  refine DWLP.bind h fun a _ ha => ?_
  rw [ha, bind_ok]
  exact hk a

theorem agree_bind_tc {α β : Type u} {s e : Result α} {ks ke : α → Result β}
    (h : Agree s e) (hk : ∀ a, Agree (ks a) (ke a)) : Agree (s >>= ks) (e >>= ke) :=
  agree_bind h hk

theorem agree_ite {α : Type u} (c : Prop) [Decidable c] {s₁ e₁ s₂ e₂ : Result α}
    (h₁ : Agree s₁ e₁) (h₂ : Agree s₂ e₂) :
    Agree (if c then s₁ else s₂) (if c then e₁ else e₂) := by
  split <;> assumption

/-- A tuple binding: bodies that agree on every pair agree on the pair given. -/
theorem agree_uncurry {α β : Type u} {γ : Type v} {fs fe : α → β → Result γ}
    (h : ∀ a b, Agree (fs a b) (fe a b)) (p : α × β) :
    Agree (Aeneas.Std.uncurry fs p) (Aeneas.Std.uncurry fe p) := by
  obtain ⟨a, b⟩ := p
  simpa only [Aeneas.Std.uncurry_apply_pair] using h a b

unseal Result in
/-- A division: the strict one fails where the divisor is zero, and is the exact one elsewhere. -/
theorem agree_quot {f : FloatFormat} (a b : IEEEFloat f) :
    Agree (@Division.quot Division.strict f a b) (@Division.quot Division.exact f a b) := by
  show Agree (if b.isZero then Result.fail .divisionByZero else Result.ok (IEEEFloat.div a b))
    (Result.ok (IEEEFloat.div a b))
  split
  · exact DWLP.vis trivial
  · exact agree_ok _

unseal Result in
/-- Agreement with a run is admissible: it holds of a chain's limit where it holds along the chain. -/
theorem agree_admissible {α : Type u} (e : Result α) : admissible fun s : Result α => Agree s e :=
  DWLP.admissible failsFree _ ()

/-- Two loops whose bodies agree, from every state, agree. -/
theorem agree_loop {α : Type u} {β : Type v} {bs be : α → Result (ControlFlow α β)}
    (h : ∀ x, Agree (bs x) (be x)) (x : α) : Agree (loop bs x) (loop be x) := by
  revert x
  refine loop.fixpoint_induct bs (fun f => ∀ x, Agree (f x) (loop be x)) ?_ ?_
  · exact admissible_pi _ fun x =>
      admissible_apply (fun x (m : Result β) => Agree m (loop be x)) x (agree_admissible _)
  · intro f hf x
    rw [loop]
    refine agree_bind (h x) fun r => ?_
    cases r with
    | cont x' => exact hf x'
    | done v => exact agree_ok v

unseal Result in
/-- A run that meets a specification returns: no failure, no divergence. -/
theorem spec_returns {α : Type u} {m : Result α} {p : WP.Post α} (h : WP.spec m p) :
    ∃ v, m = .ok v ∧ p v := by
  cases m using Result.cases with
  | ret v => exact ⟨v, rfl, (WP.spec_ok v).mp h⟩
  | vis i k => exact absurd h (by simp)
  | div => exact absurd h (by simp)

/-- A strict run that meets a specification divided by no zero, so the exact run, Rust's, is it:
it returns the strict run's value. -/
theorem exact_of_strict {α : Type u} {s e : Result α} {p : WP.Post α} (hs : WP.spec s p)
    (ha : Agree s e) : ∃ v, s = .ok v ∧ e = .ok v ∧ p v := by
  obtain ⟨v, hv, hp⟩ := spec_returns hs
  exact ⟨v, hv, ha.ok_of hv, hp⟩

end Rime.Strict
