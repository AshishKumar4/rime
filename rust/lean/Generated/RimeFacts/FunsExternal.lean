-- The models of the external functions `rime_facts`'s extracted chain calls (FunsExternal.template):
-- each the function core documents, or an uninterpreted one where no theorem reads its result.
module
public import Aeneas
public import RimeFacts.Types
public import Rime.Models.Std
@[expose] public section
open Aeneas Aeneas.Std Result rime_facts

/-- A positive count clamped to `u64`'s range stays positive: `NonZero<u64>`'s saturating
arithmetic. -/
theorem clamped_ne_zero {n : ℕ} (h : n ≠ 0) :
    ((⟨BitVec.ofNat _ (Min.min (UScalar.max .U64) n)⟩ : Std.U64).val ≠ 0) := by
  have hmax : UScalar.max .U64 = 18446744073709551615 := by
    rw [UScalar.max_UScalarTy_U64_eq, U64.max_eq]
  show (BitVec.ofNat 64 (Min.min (UScalar.max .U64) n)).toNat ≠ 0
  rw [BitVec.toNat_ofNat, hmax, Nat.mod_eq_of_lt (by omega)]
  omega

/-- `NonZero<u64>::from(NonZero<u32>)`: the value, widened. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from
    (x : core.num.nonzero.NonZero Std.U32 core.num.niche_types.NonZeroU32Inner) :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok ⟨UScalar.cast .U64 x.val, by have := x.property; scalar_tac⟩

/-- `str`'s `Display`, which only error messages call. -/
opaque Str.Insts.CoreFmtDisplay.fmt :
    Str → core.fmt.Formatter → Result ((core.result.Result Unit core.fmt.Error) × core.fmt.Formatter)

/-- `i64::saturating_mul`: the product, clamped to `i64`'s range. -/
def core.num.I64.saturating_mul (x y : Std.I64) : Result Std.I64 :=
  ok ⟨BitVec.ofInt _ (Max.max (IScalar.min .I64) (Min.min (IScalar.max .I64) (x.val * y.val)))⟩

/-- `i64::unsigned_abs`: the magnitude, as `u64`. -/
def core.num.I64.unsigned_abs (x : Std.I64) : Result Std.U64 :=
  ok ⟨BitVec.ofNat _ x.val.natAbs⟩

def core.num.niche_types.NonZeroU64Inner.Insts.CoreCloneClone.clone
    (x : core.num.niche_types.NonZeroU64Inner) : Result core.num.niche_types.NonZeroU64Inner :=
  ok x

/-- `NonZero::get`: the value its niche holds. -/
def core.num.nonzero.NonZero.get {T : Type} {Inner : Type} [core.num.niche_types.Niche Inner T]
    (_ : core.num.nonzero.ZeroablePrimitive T Inner) (x : core.num.nonzero.NonZero T Inner) :
    Result T :=
  ok (core.num.niche_types.Niche.value x)

/-- `NonZero<u64>::saturating_mul`: the product, clamped to `u64`'s range. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul
    (x y : core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok ⟨⟨BitVec.ofNat _ (Min.min (UScalar.max .U64) (x.val.val * y.val.val))⟩,
    clamped_ne_zero (Nat.mul_ne_zero x.property y.property)⟩

/-- `NonZero<u64>::MIN`: one. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok ⟨1#u64, by decide⟩

/-- `NonZero<u64>::saturating_add`: the sum, clamped to `u64`'s range. -/
def core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add
    (x : core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) (y : Std.U64) :
    Result (core.num.nonzero.NonZero Std.U64 core.num.niche_types.NonZeroU64Inner) :=
  ok ⟨⟨BitVec.ofNat _ (Min.min (UScalar.max .U64) (x.val.val + y.val))⟩,
    clamped_ne_zero (by have := x.property; omega)⟩

/-- `str == str`: equality of their bytes. -/
def Str.Insts.CoreCmpPartialEqStr.eq (a b : Str) : Result Bool :=
  ok (decide ((a : Slice Std.U8) = b))

/-- `ToString::to_string`'s text, which only error messages read; uninterpreted. -/
opaque alloc.string.ToString.Blanket.to_string.read {T : Type} : core.fmt.Display T → T → String

/-- `ToString::to_string`, which only error messages call: it returns its text (a `Display` of a
`str` writes it whole; allocation aside, nothing in it panics). -/
def alloc.string.ToString.Blanket.to_string {T : Type} (d : core.fmt.Display T) (x : T) :
    Result String :=
  ok (alloc.string.ToString.Blanket.to_string.read d x)

/-- `f64::from(u32)`: the integer, exactly. -/
def F64.Insts.CoreConvertFromU32.from (x : Std.U32) : Result F64 :=
  ok (IEEEFloat.ofUScalar binary64 x)

/-- `f64::default()`: `+0.0`. -/
def F64.Insts.CoreDefaultDefault.default : Result F64 := ok (IEEEFloat.zero false)

/-- `f64::INFINITY` and `f64::NEG_INFINITY`. -/
def core.f64.F64.INFINITY : Result F64 := ok (IEEEFloat.inf false)
def core.f64.F64.NEG_INFINITY : Result F64 := ok (IEEEFloat.inf true)

/-- `f64::to_bits`: the datum's pattern, and `qnan`'s for every NaN, whose own pattern Rust leaves to
each evaluation: exact where no NaN reaches it, as in `ExactSum::add`, which reads only a finite
summand's bits. -/
def core.f64.F64.to_bits (x : F64) : Result Std.U64 := ok ⟨x.repr⟩

def core.num.niche_types.NonZeroU32Inner.Insts.CoreCloneClone.clone
    (x : core.num.niche_types.NonZeroU32Inner) : Result core.num.niche_types.NonZeroU32Inner :=
  ok x

/-- `Option::or`: the first that is `Some`. -/
def core.option.Option.or {T : Type} (a b : Option T) : Result (Option T) := ok (a.or b)

/-- `Vec::default()`: empty. -/
def alloc.vec.Vec.Insts.CoreDefaultDefault.default (T : Type) : Result (alloc.vec.Vec T) :=
  ok (alloc.vec.Vec.new T)

-- The facts an accessor's reading returns are data like any other.
deriving instance Inhabited for catalog.Multiprocessor, catalog.Control, catalog.IsaLegality,
  catalog.ArchitectureRates, catalog.Architecture, catalog.Measured, catalog.Clocked

/-! `TargetSpec`'s accessors, which read the target facts' tables (maps and strings no theorem
inspects): each returns a value about which nothing is known (`<accessor>.read`), so what is proved of
the pricing holds for whatever facts a target states. That each returns, never panicking, is read off
its Rust: none indexes, unwraps or does arithmetic that can overflow (catalog.rs, `impl TargetSpec`).
Their arithmetic is trusted, not proved: `tensor_rate` scales a stated rate by
`peak / (rate_16 * multiprocessors * clock)`, an IEEE division whose divisor is zero only where the
table states a zero 16-bit rate (none does); the zero-divisor guarantees cover the pricing these
accessors feed, not the accessors. -/

opaque catalog.TargetSpec.is_tpu.read : catalog.TargetSpec → Bool
def catalog.TargetSpec.is_tpu (a0 : catalog.TargetSpec) : Result Bool := ok (catalog.TargetSpec.is_tpu.read a0)
opaque catalog.TargetSpec.architecture.read : catalog.TargetSpec → catalog.Architecture
def catalog.TargetSpec.architecture (a0 : catalog.TargetSpec) : Result catalog.Architecture := ok (catalog.TargetSpec.architecture.read a0)
opaque catalog.TargetSpec.bf16_peak.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.bf16_peak (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.bf16_peak.read a0)
opaque catalog.TargetSpec.fp8_peak.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.fp8_peak (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.fp8_peak.read a0)
opaque catalog.TargetSpec.clocks.read : catalog.TargetSpec → catalog.Clocked
def catalog.TargetSpec.clocks (a0 : catalog.TargetSpec) : Result catalog.Clocked := ok (catalog.TargetSpec.clocks.read a0)
opaque catalog.TargetSpec.memory_rate.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.memory_rate (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.memory_rate.read a0)
opaque catalog.TargetSpec.loaded_clock_hz.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.loaded_clock_hz (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.loaded_clock_hz.read a0)
opaque catalog.TargetSpec.step_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.step_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.step_seconds.read a0)
opaque catalog.TargetSpec.kernel_step_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.kernel_step_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.kernel_step_seconds.read a0)
opaque catalog.TargetSpec.product_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.product_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.product_latency.read a0)
opaque catalog.TargetSpec.mma_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.mma_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.mma_latency.read a0)
opaque catalog.TargetSpec.store_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.store_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.store_latency.read a0)
opaque catalog.TargetSpec.store_reduce_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.store_reduce_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.store_reduce_latency.read a0)
opaque catalog.TargetSpec.fence_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.fence_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.fence_latency.read a0)
opaque catalog.TargetSpec.barrier_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.barrier_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.barrier_seconds.read a0)
opaque catalog.TargetSpec.l2_rate.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.l2_rate (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.l2_rate.read a0)
opaque catalog.TargetSpec.copy_latency.read : catalog.TargetSpec → (Option (F64 × F64))
def catalog.TargetSpec.copy_latency (a0 : catalog.TargetSpec) : Result (Option (F64 × F64)) := ok (catalog.TargetSpec.copy_latency.read a0)
opaque catalog.TargetSpec.fixed_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.fixed_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.fixed_seconds.read a0)
opaque catalog.TargetSpec.fused_scale.read : catalog.TargetSpec → F64
def catalog.TargetSpec.fused_scale (a0 : catalog.TargetSpec) : Result F64 := ok (catalog.TargetSpec.fused_scale.read a0)
opaque catalog.TargetSpec.launch_seconds.read : catalog.TargetSpec → (Option F64)
def catalog.TargetSpec.launch_seconds (a0 : catalog.TargetSpec) : Result (Option F64) := ok (catalog.TargetSpec.launch_seconds.read a0)
opaque catalog.TargetSpec.tensor_rate.read : catalog.TargetSpec → Str → (Option F64)
def catalog.TargetSpec.tensor_rate (a0 : catalog.TargetSpec) (a1 : Str) : Result (Option F64) := ok (catalog.TargetSpec.tensor_rate.read a0 a1)

/-- `i64::from(u32)`: the value. -/
def I64.Insts.CoreConvertFromU32.from (x : Std.U32) : Result Std.I64 :=
  ok ⟨BitVec.ofNat _ x.val⟩

/-- `NonZero<T> <= NonZero<T>`: the values', ordered as `T` orders them. -/
def core.num.nonzero.NonZero.Insts.CoreCmpPartialOrdNonZero.le {T : Type} {Inner : Type}
    [core.num.niche_types.Niche Inner T]
    (_ : core.num.nonzero.ZeroablePrimitive T Inner) (ord : core.cmp.PartialOrd T T)
    (a b : core.num.nonzero.NonZero T Inner) : Result Bool :=
  ord.le (core.num.niche_types.Niche.value a) (core.num.niche_types.Niche.value b)

/-- `Ord::min` of two `NonZero<T>`: the first unless the second's value is less (`Ord::min`'s
default, `min_by(.., cmp)`). -/
def core.num.nonzero.NonZero.Insts.CoreCmpOrd.min {T : Type} {Inner : Type}
    [core.num.niche_types.Niche Inner T]
    (_ : core.num.nonzero.ZeroablePrimitive T Inner) (ord : core.cmp.Ord T)
    (a b : core.num.nonzero.NonZero T Inner) : Result (core.num.nonzero.NonZero T Inner) := do
  let o ← ord.cmp (core.num.niche_types.Niche.value a) (core.num.niche_types.Niche.value b)
  match o with
  | .gt => ok b
  | _ => ok a

/-- `NonZero<u32>::MIN`: one. -/
def core.num.nonzero.NonZeroU32NonZeroU32Inner.MIN :
    Result (core.num.nonzero.NonZero Std.U32 core.num.niche_types.NonZeroU32Inner) :=
  ok ⟨1#u32, by decide⟩
