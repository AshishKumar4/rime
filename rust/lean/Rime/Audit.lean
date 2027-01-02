import Lean
import Rime.Facts.Wave
import Rime.Facts.Target
import Rime.Facts.Pricing
import Rime.Facts.Agree
import Rime.Facts.Exact
import Rime.Facts.Dtype
import Rime.Facts.Bytes
import Rime.Facts.Gbdt
import Rime.Algebra.Phase
import Rime.Algebra.Replay
import Rime.Algebra.Choice
import Rime.Algebra.OptimalCheck
import Rime.Algebra.Search
import Rime.Canon.Main
import Rime.Canon.Hex
import Rime.Canon.Schema
import Rime.Canon.Reach
import Rime.Canon.Reaches
import Rime.Canon.Same
import Rime.Canon.Keys
import Rime.Graph.Check
import Rime.Graph.Agree
import Rime.Cute.Storage
import Rime.Cute.Subbyte
import Rime.Cute.Layout
import Rime.Cute.Algebra
import Rime.Cute.Compose
import Rime.Cute.Injective
import Rime.Cute.Swizzle
import Rime.Cute.Mma
import Rime.Cute.Copy
import Rime.Cute.Hierarchy
import Rime.Cute.TupleOps
import Rime.Cute.HierarchyOps
import Rime.Ptx.Ir
import Rime.Ptx.Storage
import Rime.Ptx.Descriptors
import Rime.Ptx.Legalize
import Rime.Ptx.Streaming
import Rime.Ptx.Reduction
import Rime.Ptx.Rows
import Rime.Ptx.Gemm
import Rime.Ptx.Attention
import Rime.Ptx.Recurrence
import Rime.Ptx.Tma
import Rime.Ptx.Semantics
import Rime.Ptx.Floats
import Rime.Schedule.Pipeline
import Rime.Schedule.Plan
import Rime.Schedule.Protocol
import Rime.Schedule.Verify
import Rime.Xla.Wire
import Rime.Xla.Plan

/-!
# Rime's guarantees, and the audit every build runs over them

Each public guarantee names the extracted production function it covers, the theorem proving it, and
the external models it trusts: the handwritten definitions (`Generated/<Crate>/FunsExternal.lean`,
`TypesExternal.lean`) standing for the library functions and types Aeneas does not translate. The
build fails where a guarantee's theorem is missing, states nothing of its function, or rests on an
axiom other than Lean's own three; where an extracted crate declares an axiom (a body Aeneas could not
translate, or an external function assumed rather than defined); and where the external models a
guarantee's programs reach through the extraction (its function's, and those of every program its
theorem's statement runs beside it) are not exactly the ones it trusts. Aeneas's own
library (`Aeneas.Std`) and the float model (`Rime.Float.Model`) are the translation's shared base,
trusted by every guarantee alike. A guarantee's `domain` says in words where its theorem holds; the
theorem's statement is what is checked.

A function that divides takes the division as an interpretation (`[Division]`; the extraction
translates every `/` of floats to `Division.quot`). Its guarantee must hold for every lawful division:
the build instantiates it at `Division.exact`, Rust's IEEE division, and at `Division.strict`, which
fails on a zero divisor, and requires the function's agreement (`<f>.agree`, `Rime.Facts.Agree`): a
strict run that completes is the exact run, so the exact run divided by no zero
(`Rime.Strict.exact_of_strict`). The build also fails where a function reaches IEEE division other
than through the interpretation.

What is assumed, not proved:
- the shared base above, and each guarantee's external models, among them the catalog's accessors,
  whose own arithmetic (`tensor_rate`'s scaling by a quotient) is outside the zero-divisor check;
- that the allocator returns the memory a valid layout asks for (Aeneas's `Vec` never fails below
  `usize::MAX` elements; Rust's also panics past `isize::MAX` bytes, which the chain lists' guarantees
  rule out by `ChainsFit` at the target's `size_of::<Chain>()`, the plan checker's by `Rime.Graph.Fits` and the
  rank checker's by `Rime.Graph.Ranks.RanksFit`,
  every other `Vec` the pricing makes holding at most a slice already in memory or a handful);
- that a `Rate`, `Divisor` or `PricedTarget` holds its invariant (`RateOk`, `DivisorOk`, `PricedOk`):
  their fields are private to Rust, so every value is made by a constructor, each of which has its
  guarantee here, while the extraction erases the privacy and the prices' theorems assume it.
-/

open Lean Elab Command

namespace Rime.Audit

structure Guarantee where
  /-- The extracted production function (its Lean name). -/
  entry : Name
  /-- The theorem. -/
  proof : Name
  /-- Where it holds, in words (the theorem states it). -/
  domain : String
  /-- The other extracted functions the theorem's statement runs beside the entry, where it states
  a program of several (summing with `ExactSum`: `new`, then `add` folded, then the entry). -/
  runs : List Name := []
  /-- The external models its functions reach. -/
  trusts : List Name := []

/-- The modules Aeneas extracts, which may declare no axiom. -/
def extracted : List Name :=
  [`RimeFacts, `RimeCute, `RimeCanon, `RimeAlgebra, `RimeSchedule, `RimePtx, `RimeXla, `RimeGraph,
    `Rime.Models.Std]

/-- The extracted crates' handwritten external models. -/
def externalModels : List Name :=
  [`RimeFacts.FunsExternal, `RimeFacts.TypesExternal, `RimeCanon.FunsExternal,
    `RimeCanon.TypesExternal, `RimeSchedule.FunsExternal, `RimePtx.FunsExternal,
    `RimeXla.FunsExternal, `RimeCute.FunsExternal, `Rime.Models.Std]

/-- Lean's own axioms: the only ones a guarantee may rest on. -/
def leanAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- `NonZero<u64>` and the niche behind it. -/
def nonZeroU64 : List Name := [`core.num.nonzero.NonZero, `core.num.niche_types.NonZeroU64Inner]

/-- The niche a `NonZero` holds its value in (`TypesExternal.lean`). -/
def niche : List Name :=
  [`core.num.niche_types.Niche, `core.num.niche_types.Niche.mk, `core.num.niche_types.Niche.value]

/-- Reading a `NonZero<u64>` (`get`, through its niche and `ZeroablePrimitive`'s `Clone` of it). -/
def readsNonZeroU64 : List Name :=
  nonZeroU64 ++ niche ++ [`core.num.nonzero.NonZero.get,
    `core.num.niche_types.NonZeroU64Inner.Insts.CoreCloneClone.clone, `instNicheNonZeroU64InnerU64]

/-- `at_least_one`'s: `NonZero<u64>::MIN`, its `saturating_add` and `i64::unsigned_abs`. -/
def atLeastOne : List Name :=
  nonZeroU64 ++ [`core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
    `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add, `core.num.I64.unsigned_abs,
    `clamped_ne_zero]

/-- `split_parts`': the wave it counts by, and the splits it goes through. -/
def splitParts : List Name := readsNonZeroU64 ++ [`core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
  `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add, `core.num.I64.unsigned_abs, `clamped_ne_zero]

/-- Widening a `NonZero<u32>` into a `NonZero<u64>`. -/
def widensNonZeroU32 : List Name :=
  [`core.num.niche_types.NonZeroU32Inner,
    `core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from]

/-- What every function given a target reaches through its type: the catalog's maps and its
`Option<NonZeroU32>` multiprocessor count. -/
def targetTypes : List Name :=
  [`alloc.collections.btree.map.BTreeMap, `core.num.niche_types.NonZeroU32Inner,
    `core.num.nonzero.NonZero]

/-- What every function given a chain reaches through its type: its `NonZeroU32` stages. -/
def chainStages : List Name := [`core.num.niche_types.NonZeroU32Inner, `core.num.nonzero.NonZero]

/-- The derived `Default`s of an architecture's records, which its accessor's model needs. -/
def inhabitedArchitecture : List Name :=
  [`instInhabitedArchitecture, `instInhabitedArchitecture.default, `instInhabitedArchitectureRates,
    `instInhabitedArchitectureRates.default, `instInhabitedIsaLegality,
    `instInhabitedIsaLegality.default]

/-- Reading a `NonZero<u32>` (`get`, through its niche and `ZeroablePrimitive`'s `Clone` of it). -/
def readsNonZeroU32 : List Name :=
  [`core.num.nonzero.NonZero, `core.num.niche_types.NonZeroU32Inner, `core.num.nonzero.NonZero.get,
    `core.num.niche_types.NonZeroU32Inner.Insts.CoreCloneClone.clone] ++ niche ++
    [`instNicheNonZeroU32InnerU32]

/-- Comparing two chains' stages (`NonZero<u32>`'s `<=`, through its niche). -/
def comparesStages : List Name :=
  niche ++ [`core.num.niche_types.NonZeroU32Inner.Insts.CoreCloneClone.clone,
    `core.num.nonzero.NonZero.Insts.CoreCmpPartialOrdNonZero.le, `instNicheNonZeroU32InnerU32]

/-- The fewer of two chains' stages (`NonZero<u32>`'s `Ord::min`). -/
def fewestStages : List Name :=
  [`core.num.nonzero.NonZero.Insts.CoreCmpOrd.min, `core.num.nonzero.NonZero.Insts.CoreCmpOrd.min.match_1]

/-- Comparing strings, and an error message's text (`to_string` of a `str`). -/
def toStringModel : List Name :=
  [`Str.Insts.CoreCmpPartialEqStr.eq, `Str.Insts.CoreFmtDisplay.fmt,
    `alloc.string.ToString.Blanket.to_string, `alloc.string.ToString.Blanket.to_string.read]

/-- A chain list's room (`chain_room`): `size_of::<Chain>()`, uninterpreted, and `Vec::truncate`. -/
def chainRoom : List Name := [`core.mem.size_of, `core.mem.size_of.read, `alloc.vec.Vec.truncate]

/-- A target's facts, each read through its uninterpreted accessor: `TargetSpec::<fact>` and the
`read` its model returns. -/
def reads (facts : List String) : List Name :=
  facts.flatMap fun f => [.str `catalog.TargetSpec f, .str (.str `catalog.TargetSpec f) "read"]

/-- The blake3 model: a hasher is the bytes it was given; a digest, uninterpreted. -/
def blake3Model : List Name :=
  [`blake3.Hasher, `blake3.Hash, `blake3.Hasher.new, `blake3.Hasher.update, `blake3.Hasher.finalize,
    `blake3.Hash.as_bytes, `blake3.digest]

/-- Reading a `str`'s and a `String`'s UTF-8 bytes. -/
def textBytes : List Name :=
  [`core.str.Str.as_bytes, `alloc.string.String.as_bytes, `alloc.string.String.utf8]

/-- `?` on an `Option`. -/
def optionTry : List Name :=
  [`core.option.Option.Insts.CoreOpsTry_traitTry.branch,
    `core.option.Option.Insts.CoreOpsTry_traitTry.branch.match_1,
    `core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual,
    `core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual.match_1,
    `core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual.match_3]

/-- What canonicalization's validation reads: `size_of` (uninterpreted), and `Vec::truncate`. -/
def canonLayouts : List Name := [`core.mem.size_of, `core.mem.size_of.read, `alloc.vec.Vec.truncate]

def guarantees : List Guarantee := [
  -- Canonicalization (`rime-canon`): no panic on any input; equal digests, equal structures; Tarjan's
  -- components; hex round trips.
  { entry := `rime_canon.cert.canonicalize_graph_many,
    proof := `Rime.Canon.canonicalize_graph_many_spec
    domain := "every graph view and roots: no panic; Ok with one digest a root: the bottom-up hash of \
      a root that reaches no cycle, the cyclic-root schema's of one that does over its place in the \
      document of every reached node that does"
    trusts := blake3Model ++ canonLayouts },
  { entry := `rime_canon.cert.canonicalize_graph_many,
    proof := `Rime.Canon.canonicalize_graph_many_same
    domain := "every two graph views and non-empty roots, both Ok: where no two different streams the \
      two runs hashed (Transcript.Stream) have one digest, roots of equal digests have one structure \
      (kind, payload and children matched, an unordered container's in some order, nodes that reach a \
      cycle one to one); roots of one structure that reach no cycle have equal digests, whatever the \
      hash"
    trusts := blake3Model ++ canonLayouts },
  { entry := `rime_canon.cert.tarjan_of, proof := `Rime.Canon.tarjan_of_spec
    domain := "every valid graph whose counts fit, roots below its nodes: components laid out by \
      offsets, exactly the strongly connected ones among the nodes the roots reach, in reverse \
      topological order (SccNumbering), a node in one exactly where a root reaches it"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_canon.cert.tarjan_reachable, proof := `Rime.Canon.tarjan_reachable_spec
    domain := "every valid graph whose counts fit and root below its nodes: tarjan_of's result for \
      the roots [root]"
    trusts := [`alloc.vec.Vec.truncate] },
  { entry := `rime_canon.cert.TarjanResult.scc_count, proof := `Rime.Canon.scc_count_spec
    domain := "every result with an offset: its component count" },
  { entry := `rime_canon.cert.TarjanResult.scc_slice, proof := `Rime.Canon.scc_slice_members
    domain := "every Tarjan result and component it counts: exactly the nodes in that component, \
      each once" },
  { entry := `rime_canon.cert.shallow_node_tag, proof := `Rime.Canon.shallow_node_tag_spec
    domain := "every valid graph and reached child: a memoized tag returned unchanged, encoding \
      nothing; otherwise the digest of the child-tag schema's fields, memoized"
    trusts := blake3Model },
  { entry := `rime_canon.cert.unordered_child_tag, proof := `Rime.Canon.unordered_child_tag_spec
    domain := "every valid graph and reached child: a map entry of two, the digest of the pair \
      schema over its key's and value's memoized tags; any other child, its memoized tag"
    trusts := blake3Model },
  { entry := `rime_canon.cert.get_cyclic_discriminator,
    proof := `Rime.Canon.get_cyclic_discriminator_spec
    domain := "every valid graph, reached node and memo with room: a memoized discriminator \
      returned with the memo unchanged; otherwise the digest of its node-body schema over its \
      children's tags, memoized"
    trusts := blake3Model },
  { entry := `rime_canon.cert.words4_cmp, proof := `Rime.Canon.words4_cmp_spec
    domain := "every two four-word lists: their three-way lexicographic order" },
  { entry := `rime_canon.cert.edge_key_less, proof := `Rime.Canon.edge_key_less_spec
    domain := "every two sort keys and count below usize::MAX: lexicographic on rank, primary, \
      secondary, extra degree, own digest, then original position; one comparison counted" },
  { entry := `rime_canon.cert.hash_acyclic, proof := `Rime.Canon.hash_acyclic_spec
    domain := "every valid graph, reached node and memo with room: the digest of its node-body \
      schema over its children's hashes (an unordered container's in some order: that of their hashes \
      where neither they nor their map entries' keys and values reach a cycle)"
    trusts := blake3Model },
  { entry := `rime_canon.cert.document_digest, proof := `Rime.Canon.document_digest_spec
    domain := "every valid graph and document order its nodes satisfy: the digest of the cyclic \
      document schema over its nodes"
    trusts := blake3Model },
  { entry := `rime_canon.cert.reaches_cycle_of, proof := `Rime.Canon.reaches_cycle_of_marks
    domain := "every valid graph, roots below its nodes and its Tarjan result: of the reached \
      nodes' components, exactly those whose nodes reach a node on a cycle" },
  { entry := `rime_canon.cert.cyclic_root_digest, proof := `Rime.Canon.cyclic_root_digest_spec
    domain := "every document digest and ordinal: the digest of the cyclic-root schema's bytes"
    trusts := blake3Model },
  -- Recipe keys (`rime-canon`): one stream exactly where two recipes state the same.
  { entry := `rime_canon.recipe.target_artifact, proof := `Rime.Canon.target_artifact_keys
    domain := "every two target artifacts' fields: keys of two streams that are one exactly where the \
      fields are (KeyedBy)"
    trusts := blake3Model },
  { entry := `rime_canon.recipe.config, proof := `Rime.Canon.config_keys
    domain := "every two configurations' domains, versions and digests, their streams countable in a \
      u64: keys of two streams that are one exactly where all three are"
    trusts := blake3Model ++ [`core.str.Str.as_bytes] },
  { entry := `rime_canon.recipe.placed_program, proof := `Rime.Canon.placed_program_keys
    domain := "every two programs and device lists, their streams countable in a u64: keys of two \
      streams that are one exactly where the program and the devices, in their order, are"
    trusts := blake3Model },
  { entry := `rime_canon.recipe.program_binding, proof := `Rime.Canon.program_binding_keys
    domain := "every two recipes Rust can hold (BindingFits): a key exactly where no attribute and no \
      option is named twice, and keys of two streams that are one exactly where the recipes state the \
      same, attributes and options in any order (SameBinding)"
    trusts := blake3Model ++ textBytes },
  { entry := `rime_canon.recipe.rung_program, proof := `Rime.Canon.rung_program_keys
    domain := "every two recipes Rust can hold (RungFits): a key exactly where no axis, version or \
      variable is named twice and every axis has a size, and keys of two streams that are one exactly \
      where the recipes state the same, mesh axes in their order, versions and variables in any \
      (SameRung)"
    trusts := blake3Model ++ textBytes },
  { entry := `rime_canon.recipe.rung_record, proof := `Rime.Canon.rung_record_keys
    domain := "every two recipes Rust can hold (RecordFits): keys of two streams that are one exactly \
      where the recipes state the same, device limits as a set, flags in their order (SameRecord)"
    trusts := blake3Model ++ [`alloc.string.String.as_bytes, `alloc.string.String.utf8] },
  { entry := `rime_canon.recipe.ahead_artifact, proof := `Rime.Canon.ahead_artifact_keys
    domain := "every two recipes Rust can hold (AheadFits): a key exactly where no axis is named twice \
      and every axis has a size, and keys of two streams that are one exactly where the recipes are"
    trusts := blake3Model ++ textBytes },
  { entry := `rime_canon.framing.hex_digits, proof := `Rime.Canon.hex_digits_spec
    domain := "every 32-byte digest" },
  { entry := `rime_canon.framing.from_hex_digits, proof := `Rime.Canon.from_hex_digits_spec
    domain := "every byte slice" },
  { entry := `rime_canon.framing.from_hex_digits, proof := `Rime.Canon.from_hex_digits_hex_digits
    domain := "every 32-byte digest: its hex decodes to it"
    runs := [`rime_canon.framing.hex_digits] },
  { entry := `rime_facts.work.spread, proof := `Rime.Facts.spread_spec
    domain := "every programs: i64 and over: NonZeroU64"
    trusts := readsNonZeroU64 },
  { entry := `rime_facts.work.at_least_one, proof := `Rime.Facts.at_least_one_spec
    domain := "every count: i64"
    trusts := atLeastOne },
  { entry := `rime_facts.work.wave, proof := `Rime.Facts.wave_spec
    domain := "every multiprocessors: Option<NonZeroU32> and resident: i64"
    trusts := atLeastOne ++ widensNonZeroU32 ++
      [`core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_mul] },
  { entry := `rime_facts.work.busiest_programs, proof := `Rime.Facts.busiest_programs_spec
    domain := "every programs: i64, wave_size: NonZeroU64, multiprocessors: NonZeroU32"
    trusts := readsNonZeroU64 ++ widensNonZeroU32 ++ [`core.num.I64.saturating_mul,
      `core.num.I64.unsigned_abs] },
  { entry := `rime_facts.work.spans_price, proof := `Rime.Facts.spans_price_spec
    domain := "every blocks, each, joined, programs: u64 and wave_size, count: NonZeroU64 with blocks + each + \
      count in u64"
    trusts := readsNonZeroU64 },
  { entry := `rime_facts.work.waved_spans_bounded, proof := `Rime.Facts.waved_spans_bounded_spec
    domain := "every blocks, each, joined, programs, fewest, most: u64 with blocks + each + max(max(fewest, 1), most) \
      in u64, and wave_size: NonZeroU64"
    trusts := readsNonZeroU64 ++ [`clamped_ne_zero, `core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
      `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add] },
  { entry := `rime_facts.work.waved_spans, proof := `Rime.Facts.waved_spans_spec
    domain := "every blocks, each, joined, programs, fewest: u64 with blocks + each + max(fewest, 1, blocks) in \
      u64, and wave_size: NonZeroU64"
    trusts := readsNonZeroU64 ++ [`clamped_ne_zero, `core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
      `core.num.nonzero.NonZeroU64NonZeroU64Inner.saturating_add] },
  { entry := `rime_facts.work.split_parts_at_most, proof := `Rime.Facts.split_parts_at_most_spec
    domain := "every outputs: u64 and steps, output_steps, joined, wave, max_parts: u32"
    trusts := splitParts },
  { entry := `rime_facts.work.split_parts, proof := `Rime.Facts.split_parts_spec
    domain := "every outputs: u64 and steps, output_steps, joined, wave: u32"
    trusts := splitParts },
  -- Dtype containment: a cast `lossless_in` admits loses no value.
  { entry := `rime_facts.op_work.DtypeInfo.lossless_in, proof := `Rime.Facts.lossless_in_sound
    domain := "every source and target DtypeInfo: where it holds, every value of the source (a \
      floating dtype's signed grid points between its finfo extrema, and -0, the infinities and NaN \
      where its descriptor holds them; an integer of an integer dtype's range, a boolean's 0 and 1, \
      a complex dtype's pair of component values) is one of the target's, so a cast there and back \
      keeps each value"
    runs := [`rime_facts.op_work.DtypeInfo.finfo_min, `rime_facts.op_work.DtypeInfo.finfo_max,
      `rime_facts.op_work.DtypeInfo.complex_component] },
  { entry := `rime_facts.op_work.DtypeInfo.round_trips_in, proof := `Rime.Facts.round_trips_in_sound
    domain := "every source and target DtypeInfo, every encoding of the source (each code valued \
      in its values, one code for each value but NaN, nan_codes codes for NaN) and every two casts \
      keeping each value their target holds and a NaN a NaN: where it holds, the casts there and \
      back give each code"
    runs := [`rime_facts.op_work.DtypeInfo.finfo_min, `rime_facts.op_work.DtypeInfo.finfo_max] },
  { entry := `rime_facts.catalog.RegisterRaises.below, proof := `Rime.Facts.setmaxnreg_below_spec
    domain := "SETMAXNREG and every registers: i64" },
  { entry := `rime_facts.TargetSm.from_u16, proof := `Rime.Facts.from_u16_as_u16
    domain := "every TargetSm"
    runs := [`rime_facts.TargetSm.as_u16] },
  { entry := `rime_facts.TargetSm.from_u16, proof := `Rime.Facts.as_u16_from_u16
    domain := "every code: u16"
    runs := [`rime_facts.TargetSm.as_u16] },
  { entry := `rime_facts.TargetSm.elf_sm_number, proof := `Rime.Facts.elf_sm_number_spec
    domain := "every TargetSm"
    runs := [`rime_facts.TargetSm.compute_capability] },
  -- Flat regression trees: a tree without a fault is walked from its root to a finite leaf.
  { entry := `rime_facts.gbdt.RegressionTree.fault, proof := `Rime.Facts.tree_fault_spec
    domain := "every tree and feature width: no fault only where the root exists and every node \
      is finite, a leaf names no right child, and an internal node reads a feature below the width \
      and names children after it and before the end" },
  { entry := `rime_facts.gbdt.RegressionTree.has_split, proof := `Rime.Facts.tree_has_split_spec
    domain := "every tree: terminates without panicking and returns true iff the root exists and \
      is an internal split" },
  { entry := `rime_facts.gbdt.RegressionTree.predict, proof := `Rime.Facts.tree_predict_spec
    domain := "every tree without a fault over d features, and at least d features: no node or \
      feature indexed out of range, termination, and a leaf's finite value" },
  { entry := `rime_facts.gbdt.GbdtMember.has_learned_split,
    proof := `Rime.Facts.member_has_learned_split_spec
    domain := "every member: terminates without panicking and returns true iff at least one tree \
      has an internal root split" },
  { entry := `rime_facts.gbdt.GbdtMember.predict, proof := `Rime.Facts.member_predict_spec
    domain := "every member with a finite base score and trees without a fault over d features, \
      and at least d features: nothing indexed out of range, termination, and a sum that is not \
      NaN" },
  { entry := `rime_facts.gbdt.rime_priced, proof := `Rime.Facts.rime_priced_spec
    domain := "every feature slice: the flag's reading exactly where 23 finite features carry a flag \
      of 1 or 0, else a fault; no feature indexed out of range" },
  -- A calibrator's canonical bytes.
  { entry := `rime_facts.calibrator_bytes.encode,
    proof := `Rime.Facts.Bytes.calibrator_bytes_round_trip
    runs := [`rime_facts.calibrator_bytes.decode]
    domain := "every fitted state and ensemble holding no NaN, the ensemble of at most 65535 features, whose \
      bytes fit a usize: no panic, and decode returns both, bit for bit"
    trusts := [`core.f64.F64.to_bits] ++ optionTry },
  { entry := `rime_facts.calibrator_bytes.put_header
    proof := `Rime.Facts.Bytes.ranker_bytes_round_trip
    runs := [`rime_facts.calibrator_bytes.put_weights, `rime_facts.calibrator_bytes.read_header,
      `rime_facts.calibrator_bytes.read_weights]
    domain := "every graph ranker header and parameter stream without NaNs, with the stated parameter count \
      and bytes fitting a usize: the header and weights read back bit for bit"
    trusts := [`core.f64.F64.to_bits] ++ optionTry },
  -- Exact summation: a count of 2^-1074 in 34 two's-complement limbs, rounded once.
  { entry := `rime_facts.exact.ExactSum.new, proof := `Rime.Facts.exact_new_spec
    domain := "the empty sum: limbs holding 0, the non-finite sum +0" },
  { entry := `rime_facts.exact.ExactSum.reset, proof := `Rime.Facts.exact_reset_spec
    domain := "every sum: back to the empty one" },
  { entry := `rime_facts.exact.ExactSum.add, proof := `Rime.Facts.exact_add_spec
    domain := "every sum and x: f64: a finite x's exact count of 2^-1074 added to the limbs modulo \
      2^2176; any other x added in IEEE arithmetic to the non-finite sum"
    trusts := [`core.f64.F64.to_bits, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY] },
  { entry := `rime_facts.exact.ExactSum.finish, proof := `Rime.Facts.exact_finish_spec
    domain := "every sum: the limbs' two's-complement count of 2^-1074 rounded once to nearest, \
      ties to even (overflowing to an infinity), an exact zero to +0; the non-finite sum where it \
      is not finite" },
  { entry := `rime_facts.exact.ExactSum.finish, proof := `Rime.Facts.exact_sum_spec
    runs := [`rime_facts.exact.ExactSum.new, `rime_facts.exact.ExactSum.add]
    domain := "fewer than 2^77 summands added in order from new(): the nearest f64, ties to \
      even, to their exact sum, +0 for an exact zero; the IEEE sum of the summands that are not \
      finite where there are any"
    trusts := [`core.f64.F64.to_bits, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY] },
  { entry := `rime_facts.exact.ExactSum.finish, proof := `Rime.Facts.exact_sum_perm
    runs := [`rime_facts.exact.ExactSum.new, `rime_facts.exact.ExactSum.add]
    domain := "fewer than 2^77 summands from new(): any permutation of them finishes the same"
    trusts := [`core.f64.F64.to_bits, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY] },
  { entry := `rime_facts.exact.ExactSum.finish, proof := `Rime.Facts.exact_sum_le
    runs := [`rime_facts.exact.ExactSum.new, `rime_facts.exact.ExactSum.add]
    domain := "fewer than 2^77 finite non-negative summands from new(): a sub-multiset of them, \
      in any order, finishes no larger"
    trusts := [`core.f64.F64.to_bits, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY] },
  -- The solver boundary's shape rules (`rime-algebra`): JAX's own, `none` exactly where JAX raises.
  { entry := `rime_algebra.validate.kernel.broadcast2, proof := `Rime.Algebra.broadcast2_spec
    domain := "every two shapes: broadcasting_shape_rule" },
  { entry := `rime_algebra.validate.kernel.select_shape, proof := `Rime.Algebra.select_shape_spec
    domain := "every predicate and two case shapes: _select_shape_rule" },
  { entry := `rime_algebra.validate.kernel.clamp_shape, proof := `Rime.Algebra.clamp_shape_spec
    domain := "every bound and operand shapes: _clamp_shape_rule" },
  { entry := `rime_algebra.validate.kernel.reduce_shape, proof := `Rime.Algebra.reduce_shape_spec
    domain := "every shape and axes: _reduce_op_shape_rule" },
  { entry := `rime_algebra.validate.kernel.transpose_shape,
    proof := `Rime.Algebra.transpose_shape_spec
    domain := "every shape and permutation: _transpose_shape_rule" },
  { entry := `rime_algebra.validate.kernel.squeeze_shape, proof := `Rime.Algebra.squeeze_shape_spec
    domain := "every shape and axes: _compute_squeeze_shape" },
  { entry := `rime_algebra.validate.kernel.broadcast_in_dim_shape,
    proof := `Rime.Algebra.broadcast_in_dim_shape_spec
    domain := "every operand and target shapes and axes: _broadcast_in_dim_shape_rule" },
  { entry := `rime_algebra.validate.kernel.reshape_shape, proof := `Rime.Algebra.reshape_shape_spec
    domain := "every two shapes of fewer than 2^128 elements and permutation: reshape's rule; \
      none where either shape has more" },
  { entry := `rime_algebra.validate.kernel.dot_shape, proof := `Rime.Algebra.dot_shape_spec
    domain := "every two operands whose ranks fit in a usize together and dimension numbers: \
      _dot_general_shape_computation with its rule's checks" },
  -- The solver boundary's checker: a DAG is accepted exactly where JAX types it.
  { entry := `rime_algebra.validate.kernel.check_layout, proof := `Rime.Algebra.check_layout_spec
    domain := "every DAG: accepted exactly when its spans are well formed, its root is a node and \
      every child precedes its node" },
  { entry := `rime_algebra.validate.kernel.type_term_dag,
    proof := `Rime.Algebra.type_term_dag_spec
    domain := "every DAG and frozen contract: every node's type, accepted exactly when the DAG is \
      laid out, JAX's rules type every node, its root has the frozen roots' values and each root \
      reads only the sides of state its phase does" },
  { entry := `rime_algebra.validate.kernel.sort_dag, proof := `Rime.Algebra.sort_dag_spec
    domain := "every DAG and language: every node's sort, accepted exactly when the DAG is laid \
      out, every node fits its language's signatures and its root has the language's sort" },
  -- The solver boundary's certificates: a replayed certificate proves its claims.
  { entry := `rime_algebra.validate.replay.check_cert, proof := `Rime.Algebra.check_cert_sound
    domain := "every rule table, every statement the caller supplies (its anchored terms, the \
      seeds it vouches for, its claims) and every certificate whose steps, each appending at most \
      a seed's, step's and head's arguments, fit a usize: in every model of agreement where the \
      table's rows are sound and the statement's seeds hold, each claim's source and extracted \
      terms agree at the level reported (Reorders lifted only through operands read for their \
      real value, given their dtypes by the statement's typing, the never-zero facts concluded \
      of them and integer_pow's frozen exponent; at Bounded the rewriting alone, which only the \
      final candidate's measured error admits)" },
  -- The solver boundary's extraction choices: an accepted choice is feasible and priced exactly.
  { entry := `rime_algebra.validate.choice.check_choice, proof := `Rime.Algebra.check_choice_sound
    domain := "every extraction problem and solver choice: accepted only where every root is \
      taken, every taken class's node is its own, priced at nothing below zero nor NaN and \
      reading only taken classes ranked below its own (so no cycle), every taken class a root or \
      read by a taken node (so exactly the classes reached from the roots), and no no-good cut is \
      taken whole; priced at each sum's exact value over the chosen nodes rounded once and each \
      max the largest of +0 and theirs"
    trusts := [`core.f64.F64.to_bits, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY] },
  -- The solver boundary's optimality certificates: an accepted one proves the choice cheapest.
  { entry := `rime_algebra.validate.optimal.check_optimal,
    proof := `Rime.Algebra.check_optimal_sound
    domain := "every extraction problem, objective, solver choice check_choice accepts (laid out \
      over the problem and feasible) and branch certificate: accepted only where every rooted \
      feasible choice prices at least as much as the choice, lexicographically over the levels \
      in exact arithmetic (each level the largest of its pieces' sums and its peak, plus its added \
      sum, infinite where a value taken is); each level's tree covers by its leaves' fixings every \
      choice no dearer at the earlier levels, each leaf breaking a row every such choice \
      satisfies or bounding the level below by a Lagrangian relaxation recomputed exactly"
    trusts := [`core.f64.F64.to_bits, `core.f64.F64.INFINITY, `core.f64.F64.NEG_INFINITY] },
  -- The solver boundary's search-cover certificates: an accepted tree covers every rooted feasible choice.
  { entry := `rime_algebra.validate.search.check_search_cover,
    proof := `Rime.Algebra.check_search_cover_sound
    domain := "every extraction problem, preorder split tree and allow_pruned flag: accepted only \
      where every rooted feasible acyclic choice matches some returned leaf (taking every node in \
      leaf.chosen_nodes, and taking exact equality whenever leaf.complete = true, with every leaf \
      complete whenever allow_pruned = false)" },
  -- Rates and divisors: each constructor makes a valid one; each division is by one.
  { entry := `rime_facts.work.ratio.Rate.UNLIMITED, proof := `Rime.Facts.rate_unlimited_spec
    domain := "the unlimited rate, +∞, is a rate"
    trusts := [`core.f64.F64.INFINITY] },
  { entry := `rime_facts.work.ratio.Rate.new, proof := `Rime.Facts.rate_new_spec
    domain := "every value: f64; Some only of a positive one" },
  { entry := `rime_facts.work.ratio.Rate.get, proof := `Rime.Facts.rate_get_spec
    domain := "every rate" },
  { entry := `rime_facts.work.ratio.Rate.per, proof := `Rime.Facts.rate_per_spec
    domain := "every rate (RateOk) and amount: f64" },
  { entry := `rime_facts.work.ratio.Rate.times, proof := `Rime.Facts.rate_times_spec
    domain := "every two rates; Some only of a rate" },
  { entry := `rime_facts.work.ratio.Rate.count, proof := `Rime.Facts.rate_count_spec
    domain := "every count: NonZeroU32; a rate"
    trusts := readsNonZeroU32 ++ [`F64.Insts.CoreConvertFromU32.from] },
  { entry := `rime_facts.work.ratio.Rate.shared, proof := `Rime.Facts.rate_shared_spec
    domain := "every rate and count: NonZeroU32; Some only of a rate"
    trusts := readsNonZeroU64 ++ widensNonZeroU32 },
  { entry := `rime_facts.work.ratio.Divisor.new, proof := `Rime.Facts.divisor_new_spec
    domain := "every value: f64; Some only of one not ±0" },
  { entry := `rime_facts.work.ratio.Divisor.count, proof := `Rime.Facts.divisor_count_spec
    domain := "every count: NonZeroU64; not ±0"
    trusts := readsNonZeroU64 },
  { entry := `rime_facts.work.ratio.Divisor.stages, proof := `Rime.Facts.divisor_stages_spec
    domain := "every stages: NonZeroU32; not ±0"
    trusts := readsNonZeroU32 ++ [`F64.Insts.CoreConvertFromU32.from] },
  { entry := `rime_facts.work.ratio.Divisor.Insts.CoreConvertFromRate.from,
    proof := `Rime.Facts.divisor_from_spec, domain := "every rate (RateOk); not ±0" },
  { entry := `rime_facts.work.ratio.Divisor.get, proof := `Rime.Facts.divisor_get_spec
    domain := "every divisor" },
  { entry := `rime_facts.work.ratio.Divisor.quotient, proof := `Rime.Facts.divisor_quotient_spec
    domain := "every divisor (DivisorOk) and numerator: f64" },
  -- Chains and works.
  { entry := `rime_facts.work.kept_chains, proof := `Rime.Facts.kept_chains_spec
    domain := "every chains"
    trusts := chainStages ++ comparesStages ++ [`alloc.vec.Vec.truncate] },
  { entry := `rime_facts.work.chain_room, proof := `Rime.Facts.chain_room_spec
    domain := "every count (None: more than a usize counts): room exactly where that many chains \
      fit one allocation, UnrepresentableChains otherwise"
    trusts := chainStages ++ [`core.mem.size_of, `core.mem.size_of.read] },
  { entry := `rime_facts.work.parallel_chains, proof := `Rime.Facts.parallel_chains_spec
    domain := "every left and right chains; Ok where both fit one allocation, \
      UnrepresentableChains otherwise"
    trusts := chainStages ++ comparesStages ++ chainRoom },
  { entry := `rime_facts.work.followed_chains, proof := `Rime.Facts.followed_chains_spec
    domain := "every first and then chains; Ok where every pair fits one allocation, \
      UnrepresentableChains otherwise"
    trusts := chainStages ++ comparesStages ++ fewestStages ++ chainRoom },
  { entry := `rime_facts.work.by_buffer_add, proof := `Rime.Facts.by_buffer_add_spec
    domain := "every left and right" },
  { entry := `rime_facts.work.Work.add_parallel, proof := `Rime.Facts.add_parallel_spec
    domain := "every two works; Ok where their chains fit one allocation"
    trusts := chainStages ++ comparesStages ++ chainRoom },
  { entry := `rime_facts.work.Work.then, proof := `Rime.Facts.work_then_spec
    domain := "every two works; Ok where every pair of their chains fits one allocation"
    trusts := chainStages ++ comparesStages ++ fewestStages ++ chainRoom },
  { entry := `rime_facts.work.Work.repeated, proof := `Rime.Facts.work_repeated_spec
    domain := "every work and count: f64"
    trusts := chainStages },
  { entry := `rime_facts.work.Work.scaled_per_program, proof := `Rime.Facts.scaled_per_program_spec
    domain := "every work and programs: NonZeroU64"
    trusts := readsNonZeroU64 ++ chainStages },
  { entry := `rime_facts.work.most_works, proof := `Rime.Facts.most_works_spec
    domain := "every works; Ok where all their chains fit one allocation"
    trusts := chainStages ++ comparesStages ++ chainRoom ++ [`F64.Insts.CoreDefaultDefault.default,
      `alloc.vec.Vec.Insts.CoreDefaultDefault.default] },
  -- A target prepared for pricing.
  { entry := `rime_facts.work.PricedTarget.new, proof := `Rime.Facts.priced_target_new_spec
    domain := "every target; Ok of one whose every rate is a rate, or InvalidRate or \
      UnrepresentableRate"
    trusts := readsNonZeroU64 ++ widensNonZeroU32 ++ targetTypes ++ inhabitedArchitecture ++
      readsNonZeroU32 ++ reads ["architecture", "bf16_peak", "fp8_peak", "fused_scale", "is_tpu",
      "l2_rate", "loaded_clock_hz", "memory_rate", "tensor_rate"] ++ [`F64.Insts.CoreConvertFromU32.from,
      `core.f64.F64.INFINITY, `core.option.Option.or] },
  { entry := `rime_facts.work.PricedTarget.rates, proof := `Rime.Facts.priced_rates_spec
    domain := "every prepared target (PricedOk) and device: bool"
    trusts := targetTypes },
  { entry := `rime_facts.work.PricedTarget.impl.spec, proof := `Rime.Facts.priced_spec_spec
    domain := "every prepared target (PricedOk)"
    trusts := targetTypes },
  { entry := `rime_facts.work.PricedTarget.core_rates, proof := `Rime.Facts.priced_core_rates_spec
    domain := "every prepared target (PricedOk)"
    trusts := targetTypes },
  -- Prices.
  { entry := `rime_facts.work.units, proof := `Rime.Facts.units_spec
    domain := "every work and rates whose every rate is a rate (RatesOk)"
    trusts := chainStages },
  -- Schedules.
  -- Operation forms.
  -- CuTe layout algebra, shared-memory storage cursor, and sub-byte block-scale layouts (`rime-cute`):
  { entry := `rime_cute.storage.SmemStorage.new,
    proof := `Rime.Cute.smem_storage_new_spec
    domain := "every u32 alignment: rejects zero, starts an aligned empty cursor at 0 otherwise" },
  { entry := `rime_cute.storage.SmemStorage.bytes,
    proof := `Rime.Cute.smem_storage_bytes_spec
    domain := "every SmemStorage: returns its current aligned byte extent" },
  { entry := `rime_cute.storage.SmemStorage.tile,
    proof := `Rime.Cute.smem_storage_tile_spec
    domain := "every valid SmemStorage (any alignment a > 0) and tile dimensions: returns pre-reservation offset, advances by alignUp(rows*cols*elem, a) without overlap, leaves cursor intact on u32 overflow" },
  { entry := `rime_cute.storage.SmemStorage.overlay,
    proof := `Rime.Cute.smem_storage_overlay_spec
    domain := "every valid SmemStorage (any alignment a > 0) and disjoint-lifetime peer: advances to max(self.end, alignUp(other.end, a)), leaves cursor intact on u32 overflow" },
  { entry := `rime_cute.subbyte.ElementBits.bits,
    proof := `Rime.Cute.element_bits_spec
    domain := "every ElementBits variant: exact width in {2, 4, 8, 16, 32, 64}" },
  { entry := `rime_cute.subbyte.packed_row_bytes_checked,
    proof := `Rime.Cute.packed_row_bytes_checked_spec
    domain := "every ElementBits and element count: exact bit-to-byte conservation (bytes*8 = elements*bits) when accepted, rejecting overflow and partial-byte rows" },
  { entry := `rime_cute.subbyte.block_scale_tiled_offset_128x4,
    proof := `Rime.Cute.block_scale_tiled_offset_128x4_spec
    domain := "every (row, k_block, k_sf_tiles): exact Blackwell 128x4 512B tiled scale offset (some iff fits u64, injective and buffer-bounded by block_scale_tiled_offset_128x4_{injective,lt})" },
  { entry := `rime_cute.subbyte.blackwell_scale_factor_flat_128x4,
    proof := `Rime.Cute.blackwell_scale_factor_flat_128x4_spec
    domain := "every (m_tiles, k_sf_tiles): exact ZeroExtent/Overflow characterization; Ok flat is a valid 5-mode FlatLayout of size and cosize 512*m_tiles*k_sf_tiles mapping [0, 512*m_tiles*k_sf_tiles) bijectively onto itself in exact agreement with block_scale_tiled_offset_128x4" },
  { entry := `rime_cute.copy.TmaDataType.inner_extent_bytes,
    proof := `Rime.Cute.tma_data_type_inner_extent_bytes_spec
    domain := "every TmaDataType (all 16 CUDA TMA dtypes including Blackwell 16-element sub-byte packed formats) and element count: exact inner byte width with mutually exclusive InnerBoxBytesInvalid and ArithmeticOverflow conditions" },
  { entry := `rime_cute.copy.TmaDataType.inner_elems_for_bytes,
    proof := `Rime.Cute.tma_data_type_inner_elems_for_bytes_spec
    domain := "every TmaDataType and byte width: exact inverse element count with mutually exclusive error conditions (round-tripping inner_extent_bytes via tma_inner_extent_elems_roundtrip)" },
  { entry := `rime_cute.swizzle.Swizzle.new,
    proof := `Rime.Cute.swizzle_new_spec
    domain := "every (bits, base, shift): sound and complete SwizzleOk (base < 64, bits <= shift, base + shift + bits <= 64)" },
  { entry := `rime_cute.swizzle.Swizzle.atom_bytes,
    proof := `Rime.Cute.swizzle_atom_bytes_spec
    domain := "every valid SwizzleOk: exact 2^base atom width without shift overflow" },
  { entry := `rime_cute.swizzle.Swizzle.span_bytes,
    proof := `Rime.Cute.swizzle_span_bytes_spec
    domain := "every valid SwizzleOk: exact 0 (bits = 0) or 2^(base + bits) swizzle span width" },
  { entry := `rime_cute.swizzle.Swizzle.apply_u64,
    proof := `Rime.Cute.swizzle_apply_u64_spec
    domain := "every valid SwizzleOk (all Hopper/Blackwell modes including B128_ATOM32B/B128_ATOM64B and arbitrary <B,M,S>) and 64-bit address: exact swizzleNat action, unbounded self-inverse involution (bijection on U64), intra-atom offset preservation (% 2^base), and aligned-block containment (/ 2^k for all k >= base + bits)" },
  { entry := `rime_cute.swizzle.Swizzle.apply,
    proof := `Rime.Cute.swizzle_apply_u32_spec
    domain := "every valid SwizzleOk and 32-bit address: exact swizzleNat mod 2^32, and exact truncation-free U32 involution whenever base + bits <= 32" },
  { entry := `rime_cute.swizzle.SwizzleMode.desc_code,
    proof := `Rime.Cute.swizzle_mode_desc_code_roundtrip
    domain := "every SwizzleMode: from_desc_code (desc_code m) = m"
    runs := [`rime_cute.swizzle.SwizzleMode.from_desc_code] },
  { entry := `rime_cute.mma.MmaAtom.mma_sync,
    proof := `Rime.Cute.mma_atom_mma_sync_spec
    domain := "every MmaOperandType: MmaSync atom with m = 16, n = 8, and k * elemBits = 256" },
  { entry := `rime_cute.mma.MmaAtom.wgmma,
    proof := `Rime.Cute.mma_atom_wgmma_spec
    domain := "every MmaOperandType, n, k: Wgmma atom with m = 64 and exact operand_type, n, k" },
  { entry := `rime_cute.mma.MmaAtom.tcgen05,
    proof := `Rime.Cute.mma_atom_tcgen05_spec
    domain := "every MmaOperandType, cta_group, m, n, k, block_scaled: Tcgen05 atom preserving exact hardware shape and scaling metadata" },
  { entry := `rime_cute.mma.MmaAtom.threads,
    proof := `Rime.Cute.mma_atom_threads_spec
    domain := "every MmaAtom: exact participating thread count (32 for MmaSync, 128 for Wgmma/Tcgen05)" },
  { entry := `rime_cute.mma.MmaAtom.cta_group,
    proof := `Rime.Cute.mma_atom_cta_group_spec
    domain := "every MmaAtom: exact cooperating CTA count (1 for MmaSync/Wgmma, cta_group for Tcgen05)" },
  { entry := `rime_cute.mma.MmaAtom.tmem_accum_columns,
    proof := `Rime.Cute.mma_atom_tmem_accum_columns_spec
    domain := "every MmaAtom: exact per-CTA TMEM accumulator column footprint (0 outside Tcgen05, n/2 for 2-CTA M128, n otherwise)" },
  { entry := `rime_cute.mma.TiledMma.new,
    proof := `Rime.Cute.tiled_mma_new_spec
    domain := "every MmaAtom, atom_grid, and val_reps: sound and complete positivity check (TiledMmaOk)" },
  { entry := `rime_cute.mma.TiledMma.tile_mnk,
    proof := `Rime.Cute.tiled_mma_tile_mnk_spec
    domain := "every TiledMma: exact [m*g0*r0, n*g1*r1, k*g2*r2] or mutually exclusive prefix/total u32 overflow" },
  { entry := `rime_cute.mma.TiledMma.consumer_threads,
    proof := `Rime.Cute.tiled_mma_consumer_threads_spec
    domain := "every TiledMma: exact g0*g1*g2*threads or mutually exclusive prefix/total u32 overflow" },
  { entry := `rime_cute.mma.TiledMma.tmem_columns,
    proof := `Rime.Cute.tiled_mma_tmem_columns_spec
    domain := "every TiledMma and accum_buffers: exact 0 for non-TMEM atoms or exact cols*bands*g1*r1*g2*accum_buffers with M64 two-band lane pairing ceil(g0*r0/2) and mutually exclusive prefix/total u32 overflow" },
  { entry := `rime_cute.layout.Mode.new,
    proof := `Rime.Cute.mode_new_spec
    domain := "every (shape, stride): rejects zero extent, preserves positive ModeOk otherwise" },
  { entry := `rime_cute.layout.Mode.span,
    proof := `Rime.Cute.mode_span_spec
    domain := "every Mode: exact (shape - 1) * stride span or none on zero extent / u64 overflow" },
  { entry := `rime_cute.layout.FlatLayout.new,
    proof := `Rime.Cute.flat_layout_new_spec
    domain := "every mode vector: rejects zero extents and produces a non-empty valid FlatLayoutOk" },
  { entry := `rime_cute.layout.FlatLayout.size,
    proof := `Rime.Cute.flat_layout_size_spec
    domain := "every FlatLayout: exact product of mode shapes or Overflow" },
  { entry := `rime_cute.layout.FlatLayout.cosize,
    proof := `Rime.Cute.flat_layout_cosize_spec
    domain := "every FlatLayout: FlatLayoutOk and exact 1 + sum((shape_i - 1) * stride_i) or Overflow" },
  { entry := `rime_cute.layout.FlatLayout.eval_coords,
    proof := `Rime.Cute.flat_layout_eval_coords_spec
    domain := "every FlatLayout and coordinate slice: exact dot product strictly below cosize on acceptance" },
  { entry := `rime_cute.layout.FlatLayout.crd2idx,
    proof := `Rime.Cute.flat_layout_crd2idx_spec
    domain := "every FlatLayout and flat index: exact colexicographical offset, strictly below cosize for all idx < size" },
  { entry := `rime_cute.layout.FlatLayout.idx2crd,
    proof := `Rime.Cute.flat_layout_idx2crd_spec
    domain := "every FlatLayout and flat index: ZeroExtent iff not FlatLayoutOk; Ok coords gives exact colexicographical natural coordinates with evalCoordsPrefix(coords) = crd2idxPrefix(idx)" },
  { entry := `rime_cute.layout.FlatLayout.row_major_idx2crd,
    proof := `Rime.Cute.flat_layout_row_major_idx2crd_spec
    domain := "every FlatLayout and flat index: ZeroExtent iff not FlatLayoutOk; Ok coords gives exact row-major coordinates (idx / prod_{j>k} shape[j]) % shape[k] and round-trips to idx for every idx < size(self) under compact row-major strides" },
  { entry := `rime_cute.layout.FlatLayout.select,
    proof := `Rime.Cute.flat_layout_select_spec
    domain := "every FlatLayout and axis slice: exact OutOfBounds and ZeroExtent characterization; Ok sub is valid non-empty selected modes (normalized to [1:0] when axes is empty)" },
  { entry := `rime_cute.layout.FlatLayout.row_major_projection,
    proof := `Rime.Cute.flat_layout_row_major_projection_spec
    domain := "every FlatLayout and axis slice: mutually exclusive rightmost-suffix ZeroExtent, OutOfBounds, and Overflow characterization; Ok proj satisfies AxisProjectionOk (discharging AxisProjection.project) with exact row-major src_stride, shape, dst_stride, and codomain_size" },
  { entry := `rime_cute.layout.FlatLayout.compact_col_major,
    proof := `Rime.Cute.flat_layout_compact_col_major_spec
    domain := "every shape slice: mutually exclusive first-error ZeroExtent/Overflow vs full CompactPrefixOk Ok characterization producing non-empty FlatLayoutOk ([1:0] on empty slice, else exact col-major prefix-product strides), cosize = size, and identity crd2idx on [0, size)" },
  { entry := `rime_cute.layout.FlatLayout.compact_row_major,
    proof := `Rime.Cute.flat_layout_compact_row_major_spec
    domain := "every shape slice: mutually exclusive first-error ZeroExtent/Overflow vs full CompactPrefixOk Ok characterization producing non-empty FlatLayoutOk ([1:0] on empty slice, else exact row-major reverse-prefix-product strides) and cosize = size" },
  { entry := `rime_cute.layout.FlatLayout.contiguous_stride,
    proof := `Rime.Cute.flat_layout_contiguous_stride_spec
    domain := "every FlatLayout: sound and complete — Err only on invalid layout or u64 overflow, Ok none iff no stride makes crd2idx a bijection onto multiples of s, Ok (some s) iff FlatLayoutOk, spanSum = s*(size-1), and crd2idx is a bijection [0, size) <-> {0, s, ..., (size-1)*s}" },
  { entry := `rime_cute.layout.FlatLayout.is_contiguous,
    proof := `Rime.Cute.flat_layout_is_contiguous_spec
    domain := "every FlatLayout: sound and complete — Err only on invalid layout or u64 overflow, Ok b proves FlatLayoutOk, b = true iff crd2idx is a bijection [0, size) <-> [0, size), and cosize = size when true"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.is_bijective,
    proof := `Rime.Cute.flat_layout_is_bijective_spec
    domain := "every FlatLayout: sound and complete — Err only on invalid layout or u64 overflow, Ok b proves FlatLayoutOk, b = true iff crd2idx is a bijection [0, size) <-> [0, size), and cosize = size when true"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.coalesce,
    proof := `Rime.Cute.flat_layout_coalesce_spec
    domain := "every FlatLayout: Err only on invalid layout or size > u64::MAX; Ok preserves FlatLayoutOk, exact size, exact cosize, and exact crd2idx on every idx < size"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.complement,
    proof := `Rime.Cute.flat_layout_complement_spec
    domain := "every FlatLayout (len < Usize.max) and cotarget: characterizes every error variant, produces valid non-empty complement c satisfying exact disjoint-tiling bijection (posModes self, c) <-> [0, posModeSize(self)*size(c)) (and concatenated (self, c) bijection when self has positive strides), spanSum(self)+spanSum(c)+1 = posModeSize(self)*size(c) >= cotarget"
    runs := [`rime_cute.layout.FlatLayout.ordered_modes]
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.compose,
    proof := `Rime.Cute.flat_layout_compose_spec
    domain := "every FlatLayout self and rhs (64*rhs.len <= Usize.max): on Ok res, valid non-empty res with size(res) = size(rhs) and exact CuTe composition law over mathematical Nat offsets crd2idxPrefix(res, i) = crd2idxPrefix(self, crd2idxPrefix(rhs, i)) for all i < size(rhs) across both the fast no-carry digit path and carry verification"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.logical_divide,
    proof := `Rime.Cute.flat_layout_logical_divide_spec
    domain := "every FlatLayout self and tiler (128*tiler.len + 128 <= Usize.max): on Ok (tile, rest), valid non-empty halves and valid complement comp of tiler up to size(self) satisfying DisjointTiling (posModes tiler) comp and mathematical Nat-offset identity crd2idxPrefix(tile, i) + crd2idxPrefix(rest, j) = crd2idxPrefix(self, crd2idxPrefix(tiler, i) + crd2idxPrefix(comp, j)) for all i < size(tiler), j < size(comp)"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.logical_product,
    proof := `Rime.Cute.flat_layout_logical_product_spec
    domain := "every FlatLayout self (len < Usize.max) and tiler (64*tiler.len <= Usize.max): on Ok (a, rep), a = self, size(rep) = size(tiler), valid complement comp with DisjointTiling (posModes self) comp, cosize(tiler) <= size(comp), mathematical Nat-offset identity crd2idxPrefix(rep, j) = crd2idxPrefix(comp, crd2idxPrefix(tiler, j)), and disjoint tile offsets across all (i, j) with distinct tiler offsets"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.FlatLayout.is_injective,
    proof := `Rime.Cute.flat_layout_is_injective_spec
    domain := "every FlatLayout: sound and complete — ZeroExtent iff not FlatLayoutOk, Overflow only when spanSum > u64::MAX, Ok b proves FlatLayoutOk and b = true iff mathematical Nat-offset map crd2idxPrefix is injective on [0, size)"
    trusts := [`core.num.U64.abs_diff] },
  { entry := `rime_cute.layout.AxisProjection.project,
    proof := `Rime.Cute.axis_projection_project_spec
    domain := "every valid AxisProjectionOk and rank: panic-free exact projected rank strictly below codomain_size" },
  { entry := `rime_cute.copy.CopyAtom.spaces,
    proof := `Rime.Cute.copy_atom_spaces_spec
    domain := "every CopyAtom variant: exact (source, destination) CopySpace pair" },
  { entry := `rime_cute.copy.CopyAtom.scope,
    proof := `Rime.Cute.copy_atom_scope_spec
    domain := "every CopyAtom variant: exact execution CopyScope (AsyncLeader, Thread, or Warp)" },
  { entry := `rime_cute.copy.CopyAtom.atom_threads,
    proof := `Rime.Cute.copy_atom_atom_threads_spec
    domain := "every CopyAtom variant: exact participating thread count (32 for Warp, 1 for Thread/AsyncLeader)" },
  { entry := `rime_cute.copy.CopyAtom.bytes_per_thread,
    proof := `Rime.Cute.copy_atom_bytes_per_thread_spec
    domain := "every CopyAtom variant: none for descriptor-sized TMA, exact overflow-free per-thread bytes otherwise (bytes, matrices*4, cols_per_warp*4)" },
  { entry := `rime_cute.layout.IntTuple.size,
    proof := `Rime.Cute.int_tuple_size_spec
    domain := "every IntTuple: exact leaf product on Ok, Overflow iff product > u64::MAX whenever all leaves are positive" },
  { entry := `rime_cute.layout.IntTuple.is_congruent,
    proof := `Rime.Cute.int_tuple_is_congruent_spec
    domain := "every pair of IntTuples: exact structural tree congruence decision" },
  { entry := `rime_cute.layout.IntTuple.flatten,
    proof := `Rime.Cute.int_tuple_flatten_spec
    domain := "every IntTuple and buffer with capacity for its leaves: appends leaves in exact left-to-right colexicographical order" },
  { entry := `rime_cute.layout.Layout.new,
    proof := `Rime.Cute.layout_new_spec
    domain := "every (shape, stride) with leaf count <= Usize.max: mutually exclusive CongruenceMismatch, ZeroExtent, and Ok LayoutOk characterization" },
  { entry := `rime_cute.layout.Layout.flatten,
    proof := `Rime.Cute.layout_flatten_spec
    domain := "every hierarchical Layout with shape leaf count <= Usize.max: exact structural CongruenceMismatch/ZeroExtent/Ok (LayoutOk + FlatLayoutOk) lowering preserving layoutFlatModes and exact size" },
  { entry := `rime_cute.layout.Layout.size,
    proof := `Rime.Cute.layout_size_spec
    domain := "every hierarchical Layout: exact product of shape leaves with Overflow iff product > u64::MAX on positive shapes" },
  { entry := `rime_cute.layout.Layout.cosize,
    proof := `Rime.Cute.layout_cosize_spec
    domain := "every hierarchical Layout with shape leaf count <= Usize.max: exact structural CongruenceMismatch/ZeroExtent/Overflow characterization (Ok guaranteed on valid representable LayoutOk layouts) with exact flattened cosize" },
  { entry := `rime_cute.layout.Layout.crd2idx,
    proof := `Rime.Cute.layout_crd2idx_spec
    domain := "every hierarchical Layout with shape leaf count <= Usize.max and flat index: exact structural CongruenceMismatch/ZeroExtent/Overflow characterization (Ok guaranteed on valid representable LayoutOk layouts) and flattened offset strictly below cosize for all idx < size" },
  { entry := `rime_cute.copy.TiledCopy.new,
    proof := `Rime.Cute.tiled_copy_new_spec
    domain := "every CopyAtom, thr_layout, val_layout: accepts iff both sizes fit u64 (exact on positive shapes)" },
  { entry := `rime_cute.copy.TiledCopy.num_threads,
    proof := `Rime.Cute.tiled_copy_num_threads_spec
    domain := "every TiledCopy: exact thread count (product of thr_layout shape leaves)" },
  { entry := `rime_cute.copy.TiledCopy.vals_per_thread,
    proof := `Rime.Cute.tiled_copy_vals_per_thread_spec
    domain := "every TiledCopy: exact values per thread (product of val_layout shape leaves)" },
  { entry := `rime_cute.copy.TiledCopy.tile_elements,
    proof := `Rime.Cute.tiled_copy_tile_elements_spec
    domain := "every TiledCopy: exact num_threads * vals_per_thread product or Overflow" },
  { entry := `rime_cute.copy.TiledCopy.tv_to_tile_offset,
    proof := `Rime.Cute.tiled_copy_tv_to_tile_offset_spec
    domain := "every TiledCopy with leaf counts <= Usize.max and (thr_idx, val_idx): exact OutOfBounds/CongruenceMismatch/ZeroExtent/Overflow characterization (Ok guaranteed on valid representable coordinates) and exact sum crd2idx(thr_layout, thr_idx) + crd2idx(val_layout, val_idx)" },
  { entry := `rime_cute.copy.TiledCopy.is_collision_free,
    proof := `Rime.Cute.tiled_copy_is_collision_free_spec
    domain := "every TiledCopy with leaf and combined mode counts <= Usize.max: exact CongruenceMismatch/ZeroExtent/Overflow characterization (Ok guaranteed on valid representable layouts) and b = true iff distinct (thr_idx, val_idx) pairs map to strictly distinct tile offsets"
    trusts := [`core.num.U64.abs_diff] },
  { entry := `rime_cute.subbyte.PackedLayout.byte_and_bit_offset,
    proof := `Rime.Cute.packed_layout_byte_and_bit_offset_spec
    domain := "every PackedLayout with leaf counts <= Usize.max and flat index: exact CongruenceMismatch/ZeroExtent/Overflow characterization (Ok guaranteed on valid representable layouts), exact (byte, bit) with bit < 8 and byte*8 + bit = crd2idx*elemBits, and for every idx < size when cosize*elemBits <= u64::MAX proves storage_bytes succeeds with byte < storage_bytes"
    runs := [`rime_cute.subbyte.PackedLayout.storage_bytes] },
  { entry := `rime_cute.subbyte.PackedLayout.storage_bytes,
    proof := `Rime.Cute.packed_layout_storage_bytes_spec
    domain := "every PackedLayout with leaf counts <= Usize.max: exact CongruenceMismatch/ZeroExtent/Overflow characterization (Ok guaranteed on valid layouts with cosize*elemBits <= u64::MAX) and exact ceil(cosize * elemBits / 8) byte footprint" },
  { entry := `rime_cute.swizzle.SwizzleMode.bytes,
    proof := `Rime.Cute.swizzle_mode_bytes_spec
    domain := "every SwizzleMode: exact byte span (0, 32, 64, 128)" },
  { entry := `rime_cute.swizzle.SwizzleMode.swizzle,
    proof := `Rime.Cute.swizzle_mode_swizzle_spec
    domain := "every SwizzleMode: exact valid SwizzleOk hardware swizzle descriptor" },
  { entry := `rime_cute.swizzle.SwizzleMode.apply,
    proof := `Rime.Cute.swizzle_mode_apply_spec
    domain := "every SwizzleMode and 32-bit offset: exact 32-bit swizzle involution" },
  { entry := `rime_cute.swizzle.box_address,
    proof := `Rime.Cute.box_address_spec
    domain := "every SwizzleMode and 32-bit box coordinates whose linear offset fits u32: exact swizzled address and involution recovery" },
  { entry := `rime_cute.swizzle.encode_tcgen05_smem_desc_abs,
    proof := `Rime.Ptx.encode_tcgen05_smem_desc_abs_spec
    domain := "every Blackwell K96 absolute-leading tcgen05 descriptor: NV.Async.Wgmma.Desc.decode recovers exact fields with version 0b001, absolute bit 52 = 1, and matching swizzle code" },
  { entry := `rime_cute.subbyte.ElementBits.elems_per_byte,
    proof := `Rime.Cute.element_bits_elems_per_byte_spec
    domain := "every ElementBits: exact packing factor (elems_per_byte * bits = 8 for sub-byte, 1 for >=8-bit)" },
  { entry := `rime_cute.subbyte.ElementBits.whole_bytes,
    proof := `Rime.Cute.element_bits_whole_bytes_spec
    domain := "every ElementBits: none iff bits < 8, exact some (bits / 8) otherwise" },
  { entry := `rime_cute.subbyte.BlockScaleKind.elem_bits,
    proof := `Rime.Cute.block_scale_kind_elem_bits_spec
    domain := "every BlockScaleKind: exact hardware code element width" },
  { entry := `rime_cute.subbyte.BlockScaleKind.scale_group_size,
    proof := `Rime.Cute.block_scale_kind_scale_group_size_spec
    domain := "every BlockScaleKind: exact hardware scale group size (32 for MXFP8/MXFP4, 16 for NVFP4, group_size for Ternary)" },
  { entry := `rime_cute.subbyte.PackedLayout.new,
    proof := `Rime.Cute.packed_layout_new_spec
    domain := "every (ElementBits, Layout): exact PackedLayout constructor" },
  { entry := `rime_cute.subbyte.blackwell_scale_factor_layout_128x4,
    proof := `Rime.Cute.blackwell_scale_factor_layout_128x4_spec
    domain := "every (m_tiles, k_sf_tiles): exact ZeroExtent/Overflow characterization; Ok produces valid hierarchical LayoutOk whose flattened 5 modes match blackwell128x4Modes and agree pointwise with blockScaleOffsetNat" },
  { entry := `rime_cute.layout.Layout.from_flat,
    proof := `Rime.Cute.layout_from_flat_spec
    domain := "every FlatLayout: ZeroExtent iff not FlatLayoutOk; Ok produces valid LayoutOk preserving flat.modes verbatim (or [1:0] when empty)" },
  { entry := `rime_cute.layout.Layout.col_major,
    proof := `Rime.Cute.layout_col_major_spec
    domain := "every extent slice: mutually exclusive first-error ZeroExtent/Overflow vs full CompactPrefixOk Ok characterization producing valid LayoutOk ([1:0] on empty slice, else col-major strides), cosize = size, and identity crd2idx on [0, size)" },
  { entry := `rime_cute.layout.Layout.row_major,
    proof := `Rime.Cute.layout_row_major_spec
    domain := "every extent slice: mutually exclusive first-error ZeroExtent/Overflow vs full CompactPrefixOk Ok characterization producing valid LayoutOk ([1:0] on empty slice, else reverse-prefix-product row-major strides) and cosize = size" },
  { entry := `rime_cute.layout.Layout.rank,
    proof := `Rime.Cute.layout_rank_spec
    domain := "every hierarchical Layout: exact top-level rank (1 for Leaf, child count for Tuple)" },
  { entry := `rime_cute.layout.IntTuple.leaves,
    proof := `Rime.Cute.int_tuple_leaves_spec
    domain := "every u64 slice: exact 1-level IntTuple.Tuple of Leaf values preserving elements verbatim" },
  { entry := `rime_cute.layout.Layout.coalesce,
    proof := `Rime.Cute.layout_coalesce_spec
    domain := "every hierarchical Layout with shape leaf count <= Usize.max: Err CongruenceMismatch on incongruent shape/stride trees, Err ZeroExtent on zero shape leaves, Err Overflow only when total size > u64::MAX; Ok produces valid LayoutOk preserving size, cosize, and pointwise crd2idx on [0, size)"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.Layout.complement,
    proof := `Rime.Cute.layout_complement_spec
    domain := "every hierarchical Layout (shape leaf count <= Usize.max, flat modes < Usize.max) and cotarget: rejects incongruent trees (CongruenceMismatch) and zero shape leaves (ZeroExtent), and on LayoutOk returns InvalidComplement/Overflow or Ok valid LayoutOk satisfying exact DisjointTiling bijection and spanSum+1 = posModeSize*size(comp) >= cotarget"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.Layout.logical_product,
    proof := `Rime.Cute.layout_logical_product_spec
    domain := "every hierarchical Layout self and tiler within room bounds: rejects incongruent self/tiler with CongruenceMismatch, and on Ok returns LayoutOk self/tiler/prod with flat modes self ++ repModes satisfying exact complement, composition, and disjoint tile-offset laws"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.Layout.contiguous_stride,
    proof := `Rime.Cute.layout_contiguous_stride_spec
    domain := "every hierarchical Layout with shape leaf count <= Usize.max: sound and complete strided-bijection characterization (Err only on incongruent trees, zero shape leaves, or u64 overflow)" },
  { entry := `rime_cute.layout.Layout.is_contiguous,
    proof := `Rime.Cute.layout_is_contiguous_spec
    domain := "every hierarchical Layout with shape leaf count <= Usize.max: sound and complete unit-stride bijection characterization onto [0, size) (Err only on incongruent trees, zero shape leaves, or u64 overflow)"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.swizzle.SwizzleMode.span,
    proof := `Rime.Cute.swizzle_mode_span_spec
    domain := "every SwizzleMode: exact byte span alias (0, 32, 64, 128)" },
  { entry := `rime_cute.swizzle.SwizzleMode.tma_xor_mask,
    proof := `Rime.Cute.swizzle_mode_tma_xor_mask_spec
    domain := "every SwizzleMode: exact TMA XOR bitmask (0, 0x10, 0x30, 0x70) algebraically equivalent to swizzleNat under x ^ ((x >> 3) & mask)" },
  { entry := `rime_cute.swizzle.SwizzleMode.to_tma,
    proof := `Rime.Cute.swizzle_mode_to_tma_spec
    domain := "every SwizzleMode: exact embedding into CUDA CUtensorMapSwizzle" },
  { entry := `rime_cute.swizzle.TmaSwizzle.max_inner_box_bytes,
    proof := `Rime.Cute.tma_swizzle_max_inner_box_bytes_spec
    domain := "every TmaSwizzle: none for None, exact 32/64/128-byte ceiling otherwise" },
  { entry := `rime_cute.swizzle.TmaSwizzle.requires_blackwell,
    proof := `Rime.Cute.tma_swizzle_requires_blackwell_spec
    domain := "every TmaSwizzle: true iff custom Blackwell atom-width swizzle" },
  { entry := `rime_cute.swizzle.TmaSwizzle.from_code,
    proof := `Rime.Cute.tma_swizzle_from_code_spec
    domain := "every u32 code: exact bijection on 0..=6 to CUDA CUtensorMapSwizzle, none above 6" },
  { entry := `rime_cute.swizzle.TmaSwizzle.as_swizzle_mode,
    proof := `Rime.Cute.tma_swizzle_as_swizzle_mode_spec
    domain := "every TmaSwizzle: exact left inverse of SwizzleMode.to_tma, none iff Blackwell-only" },
  { entry := `rime_cute.swizzle.TmaSwizzle.swizzle,
    proof := `Rime.Cute.tma_swizzle_swizzle_spec
    domain := "every TmaSwizzle: valid SwizzleOk functor for every non-flip mode, none iff B128Atom32BFlip8B" },
  { entry := `rime_cute.swizzle.ComposedLayout.new,
    proof := `Rime.Cute.composed_layout_new_spec
    domain := "every (Swizzle, offset, Layout): exact ComposedLayout constructor" },
  { entry := `rime_cute.swizzle.ComposedLayout.crd2idx,
    proof := `Rime.Cute.composed_layout_crd2idx_spec
    domain := "every ComposedLayout with SwizzleOk and shape leaf count <= Usize.max: exact structural CongruenceMismatch/ZeroExtent/Overflow characterization; Ok addr guarantees LayoutOk and equals swizzle(offset + crd2idx(layout, idx)) with exact involution recovery" },
  { entry := `rime_cute.copy.TmaDataType.element_bytes,
    proof := `Rime.Cute.tma_data_type_element_bytes_spec
    domain := "every TmaDataType: none iff sub-byte Blackwell packed format, exact scalar byte width otherwise" },
  { entry := `rime_cute.copy.TmaDataType.inner_box_bytes,
    proof := `Rime.Cute.tma_data_type_inner_box_bytes_spec
    domain := "every TmaDataType and u32 box extent: mutually exclusive InnerBoxBytesInvalid/ArithmeticOverflow/Ok characterization matching inner_extent_bytes" },
  { entry := `rime_cute.copy.TmaDataType.requires_blackwell,
    proof := `Rime.Cute.tma_data_type_requires_blackwell_spec
    domain := "every TmaDataType: true iff 16-element sub-byte packed Blackwell format" },
  { entry := `rime_cute.copy.TmaDataType.is_float_for_nan_oob,
    proof := `Rime.Cute.tma_data_type_is_float_for_nan_oob_spec
    domain := "every TmaDataType: true iff one of the 7 CUDA float TMA formats" },
  { entry := `rime_cute.copy.TmaDataType.from_code,
    proof := `Rime.Cute.tma_data_type_from_code_spec
    domain := "every u32 code: exact bijection on 0..=15 to CUDA CUtensorMapDataType, none above 15" },
  { entry := `rime_cute.copy.TmaInterleave.required_addr_alignment,
    proof := `Rime.Cute.tma_interleave_required_addr_alignment_spec
    domain := "every TmaInterleave: 32 bytes for B32, 16 bytes otherwise" },
  { entry := `rime_cute.copy.TmaInterleave.from_code,
    proof := `Rime.Cute.tma_interleave_from_code_spec
    domain := "every u32 code: exact bijection on 0..=2 to CUDA CUtensorMapInterleave, none above 2" },
  { entry := `rime_cute.copy.TmaL2Promotion.from_code,
    proof := `Rime.Cute.tma_l2_promotion_from_code_spec
    domain := "every u32 code: exact bijection on 0..=3 to CUDA CUtensorMapL2promotion, none above 3" },
  { entry := `rime_cute.copy.TmaOobFill.from_code,
    proof := `Rime.Cute.tma_oob_fill_from_code_spec
    domain := "every u32 code: exact bijection on 0..=1 to CUDA CUtensorMapFloatOOBfill, none above 1" },
  { entry := `rime_cute.mma.MmaOperandType.elem_bits,
    proof := `Rime.Cute.mma_operand_type_elem_bits_spec
    domain := "every MmaOperandType: exact ElementBits bit width (4/8/16/32)" },
  { entry := `rime_cute.mma.MmaOperandType.is_block_scaled_fp4,
    proof := `Rime.Cute.mma_operand_type_is_block_scaled_fp4_spec
    domain := "every MmaOperandType: true iff NvFp4 or MxFp4" },
  { entry := `rime_cute.mma.TiledMma.accum_layout,
    proof := `Rime.Cute.tiled_mma_accum_layout_spec
    domain := "every TiledMma: Err Overflow iff tile_mnk overflows u32, Err ZeroExtent iff tile_mnk succeeds and (tile_m = 0 or tile_n = 0), Ok guaranteed on valid representable TiledMma producing 2D row-major [tile_m:tile_n, tile_n:1] LayoutOk with size = cosize = tile_m * tile_n" },
  { entry := `rime_cute.layout.AxisProjection.size,
    proof := `Rime.Cute.axis_projection_size_spec
    domain := "every AxisProjection: exact precomputed codomain_size" },
  { entry := `rime_cute.layout.IntTuple.leaf,
    proof := `Rime.Cute.int_tuple_leaf_spec
    domain := "every u64: exact IntTuple.Leaf constructor" },
  { entry := `rime_cute.layout.IntTuple.tuple,
    proof := `Rime.Cute.int_tuple_tuple_spec
    domain := "every Vec<IntTuple>: exact IntTuple.Tuple constructor" },
  { entry := `rime_cute.layout.IntTuple.pair,
    proof := `Rime.Cute.int_tuple_pair_spec
    domain := "every (a, b): exact 2-element IntTuple.Tuple [a, b] concatenating leaves" },
  { entry := `rime_cute.layout.IntTuple.rank,
    proof := `Rime.Cute.int_tuple_rank_spec
    domain := "every IntTuple: 1 for Leaf, child count for Tuple" },
  { entry := `rime_cute.layout.IntTuple.depth,
    proof := `Rime.Cute.int_tuple_depth_spec
    domain := "every IntTuple with depth <= Usize.max: exact mathematical nesting depth (0 for Leaf, 1 + max child depth for Tuple)" },
  { entry := `rime_cute.layout.Layout.mode,
    proof := `Rime.Cute.layout_mode_spec
    domain := "every Layout with shape leaf count <= Usize.max and mode_idx: exact structural CongruenceMismatch/OutOfBounds/ZeroExtent characterization; Ok guarantees congruent self and valid LayoutOk equal to layoutModeAt" },
  { entry := `rime_cute.layout.Layout.select,
    proof := `Rime.Cute.layout_select_spec
    domain := "every Layout and axes slice within leaf bounds: rejects incongruent self upfront (including empty axes), [1:0] on empty axes, exact mode on singleton, and exact first-error characterization or valid LayoutOk tuple of selected modes on len >= 2" },
  { entry := `rime_cute.layout.Layout.eval_modes,
    proof := `Rime.Cute.layout_eval_modes_spec
    domain := "every Layout with shape leaf count <= Usize.max and coords slice: exact structural CongruenceMismatch (including empty-rank incongruent layouts) and first-error ZeroExtent/OutOfBounds/Overflow characterization; Ok returns exact cumulative mode offset evalModesPrefix" },
  { entry := `rime_cute.layout.Layout.compose,
    proof := `Rime.Cute.layout_compose_spec
    domain := "every Layout self and rhs within room bounds: rejects incongruent self/rhs with CongruenceMismatch; on Ok res, guarantees LayoutOk self/rhs/res, preserves top-level tuple rank whenever rhs.shape is a Tuple, size(res) = size(rhs), and exact CuTe composition law crd2idx(res, idx) = crd2idx(self, crd2idx(rhs, idx)) across both no-carry and carry paths"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.Layout.logical_divide,
    proof := `Rime.Cute.layout_logical_divide_spec
    domain := "every Layout self and tiler within room bounds: rejects incongruent self/tiler with CongruenceMismatch (including scalar tilers); on Ok res, guarantees LayoutOk self/tiler/res, forming mode-wise ((tile_k, rest_k), ...) on matching-rank tuples or flat (tile, rest) otherwise, with every pair satisfying FlatDivideOk"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  { entry := `rime_cute.layout.Layout.zipped_divide,
    proof := `Rime.Cute.layout_zipped_divide_spec
    domain := "every Layout self and tilers slice within room bounds: rejects incongruent self (including empty-rank) or length mismatch with CongruenceMismatch; on Ok res, guarantees LayoutOk self/res/tilers[k] of shape ((tile_0..r-1), (rest_0..r-1)) with FlatDivideOk on every mode k"
    trusts := [`core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] },
  -- Stage 4 direct PTX codegen (`rime-ptx::codegen`): bitfield encoders, legalizer, reduction, TMA & wire codecs.
  { entry := `rime_cute.swizzle.Swizzle.apply_u64,
    proof := `Rime.Ptx.swizzle_addresses
    domain := "every hardware matrix swizzle and 64-bit address agrees with NV TMA and is its own inverse"
    runs := [`rime_cute.swizzle.SwizzleMode.swizzle] },
  { entry := `rime_cute.swizzle.Swizzle.apply_u64,
    proof := `Rime.Ptx.swizzle_banks
    domain := "each eight-row tile of 16-byte atoms in one column reaches distinct four-byte banks"
    runs := [`rime_cute.swizzle.SwizzleMode.swizzle] },
  { entry := `rime_cute.swizzle.encode_smem_matrix_desc,
    proof := `Rime.Ptx.encode_smem_matrix_desc_spec
    domain := "every SMEM start, lbo, sbo, base offset and swizzle: nvgpu-lean's wgmma decoder reads each field as given" },
  { entry := `rime_cute.swizzle.encode_tcgen05_smem_desc,
    proof := `Rime.Ptx.encode_tcgen05_smem_desc_spec
    domain := "every SMEM start, lbo, sbo, base offset and swizzle: nvgpu-lean's tcgen05 decoder reads each field as given" },
  { entry := `rime_ptx.codegen.ir.encode_tcgen05_idesc_major,
    proof := `Rime.Ptx.encode_tcgen05_idesc_major_spec
    domain := "every MmaDType, tile_m, tile_n and major flags: disjoint 32-bit Blackwell instruction descriptor fields" },
  { entry := `rime_cute.swizzle.decode_smem_matrix_desc,
    proof := `Rime.Ptx.decode_smem_matrix_desc_spec
    domain := "every 64-bit descriptor: the start, offsets, base offset and swizzle nvgpu-lean's wgmma decoder reads" },
  { entry := `rime_ptx.codegen.ir.decode_tcgen05_idesc,
    proof := `Rime.Ptx.decode_tcgen05_idesc_reads_as_nv
    domain := "every 32-bit instruction descriptor: M, N and majors as nvgpu-lean's IDesc.decode reads them, and for the block-scaled kinds as every descriptor IDesc.decodeScaled accepts" },
  -- What instructions make of their operands (`codegen::semantics`), as nvgpu-lean's semantics says.
  { entry := `rime_ptx.codegen.semantics.int_add, proof := `Rime.Ptx.Semantics.int_add_refines
    domain := "every scalar integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words: NV.PTX.Sem.Int.add unsaturated"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.int_sub, proof := `Rime.Ptx.Semantics.int_sub_refines
    domain := "every scalar integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words: NV.PTX.Sem.Int.sub unsaturated"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.mul_lo, proof := `Rime.Ptx.Semantics.mul_lo_refines
    domain := "every integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words: NV.PTX.Sem.Int.mul .lo" },
  { entry := `rime_ptx.codegen.semantics.mul_hi, proof := `Rime.Ptx.Semantics.mul_hi_refines
    domain := "every unsigned integer type of 8, 16, 32 or 64 bits and pair of words: NV.PTX.Sem.Int.mul .hi" },
  { entry := `rime_ptx.codegen.semantics.mul_wide, proof := `Rime.Ptx.Semantics.mul_wide_refines
    domain := "every pair of 32-bit unsigned words: NV.PTX.Sem.Int.mul .wide" },
  { entry := `rime_ptx.codegen.semantics.mad_lo, proof := `Rime.Ptx.Semantics.mad_lo_refines
    domain := "every integer type of 8, 16, 32 or 64 bits, signed or not, and three words: NV.PTX.Sem.Int.mad .lo unsaturated"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.int_neg, proof := `Rime.Ptx.Semantics.int_neg_refines
    domain := "every scalar integer type of 8, 16, 32 or 64 bits, signed or not, and word: NV.PTX.Sem.Int.neg"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.shl, proof := `Rime.Ptx.Semantics.shl_refines
    domain := "every integer width of 8, 16, 32 or 64 bits, word and 32-bit amount: NV.PTX.Sem.Int.shl" },
  { entry := `rime_ptx.codegen.semantics.int_compare, proof := `Rime.Ptx.Semantics.int_compare_refines
    domain := "every comparison, integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words: NV.PTX.Sem.Int.cmp" },
  { entry := `rime_ptx.codegen.semantics.int_min_max, proof := `Rime.Ptx.Semantics.int_min_max_refines
    domain := "every scalar integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words: NV.PTX.Sem.Int.min and .max unclamped"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.int_abs, proof := `Rime.Ptx.Semantics.int_abs_refines
    domain := "every signed scalar integer type of 8, 16, 32 or 64 bits and word: NV.PTX.Sem.Int.abs"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.int_div, proof := `Rime.Ptx.Semantics.int_div_refines
    domain := "every integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words whose divisor reads other than zero: NV.PTX.Sem.Int.div"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.int_rem, proof := `Rime.Ptx.Semantics.int_rem_refines
    domain := "every integer type of 8, 16, 32 or 64 bits, signed or not, and pair of words whose divisor reads other than zero: NV.PTX.Sem.Int.rem"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.shr, proof := `Rime.Ptx.Semantics.shr_refines
    domain := "every integer type of 8, 16, 32 or 64 bits, signed or not, word and 32-bit amount: NV.PTX.Sem.Int.shr"
    trusts := [`core.num.I128.div_euclid, `core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.not, proof := `Rime.Ptx.Semantics.not_refines
    domain := "every integer width of 8, 16, 32 or 64 bits and word: not, ~~~a written to the width" },
  { entry := `rime_ptx.codegen.semantics.select, proof := `Rime.Ptx.Semantics.select_refines
    domain := "every predicate word and pair of words: selp" },
  { entry := `rime_ptx.codegen.semantics.extended, proof := `Rime.Ptx.Semantics.extended_refines
    domain := "every integer width of 8, 16, 32 or 64 bits and word: NV.PTX.Sem.sext"
    trusts := [`core.num.I128.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.funnel, proof := `Rime.Ptx.Semantics.funnel_refines
    domain := "every pair of 32-bit words and 32-bit amount: NV.PTX.Sem.Int.shf .r .clamp" },
  { entry := `rime_ptx.codegen.semantics.prmt, proof := `Rime.Ptx.Semantics.prmt_refines
    domain := "every triple of 64-bit words: NV.PTX.Sem.Int.prmt none" },
  { entry := `rime_ptx.codegen.semantics.popc, proof := `Rime.Ptx.Semantics.popc_refines
    domain := "every integer width of 8, 16, 32 or 64 bits and word: NV.PTX.Sem.Int.popc of the width's bits" },
  { entry := `rime_ptx.codegen.semantics.clz, proof := `Rime.Ptx.Semantics.clz_refines
    domain := "every integer width of 8, 16, 32 or 64 bits and word: NV.PTX.Sem.Int.clz of the width's bits" },
  { entry := `rime_ptx.codegen.semantics.low, proof := `Rime.Ptx.Semantics.low_refines
    domain := "every width up to 64 and word: NV.PTX.Sem.mask" },
  { entry := `rime_ptx.codegen.semantics.accumulator_place, proof := `Rime.Ptx.Semantics.accumulator_place_refines
    domain := "every warpgroup warp < 4, lane < 32 and accumulator slot < 128: NV.Async.Wgmma.accPos" },
  { entry := `rime_ptx.codegen.semantics.fragment_place, proof := `Rime.Ptx.Semantics.fragment_place_refines
    domain := "every warpgroup warp < 4, lane < 32 and 32-bit word < 4: NV.Async.Wgmma.aPos .tf32" },
  { entry := `rime_ptx.codegen.semantics.transfer_first, proof := `Rime.Ptx.Semantics.transfer_first_refines
    domain := "every warp and TMEM address row, warp-relative or absolute per NV.Async.Tcgen05.moveReq" },
  { entry := `rime_ptx.codegen.semantics.transfer_offset, proof := `Rime.Ptx.Semantics.transfer_offset_refines
    domain := "every 32x32b and 16x256b transfer, lane < 32 and register < 128 per NV.Async.Tcgen05.Shape.pos" },
  { entry := `rime_ptx.codegen.semantics.product_lane, proof := `Rime.Ptx.Semantics.product_lane_refines
    domain := "every tcgen05 product of 64 or 128 rows: NV.Async.Tcgen05.rowLane" },
  { entry := `rime_ptx.codegen.semantics.tmem_lane, proof := `Rime.Ptx.Semantics.tmem_lane_refines
    domain := "every 32-bit TMEM address: NV.Async.Tcgen05.laneOf" },
  { entry := `rime_ptx.codegen.semantics.tmem_column, proof := `Rime.Ptx.Semantics.tmem_column_refines
    domain := "every 32-bit TMEM address: NV.Async.Tcgen05.colOf" },
  { entry := `rime_ptx.codegen.semantics.row_scale, proof := `Rime.Ptx.Semantics.row_scale_refines
    domain := "every TMEM scale base (lane < 128, col < 512) and row < 128: exact (lane, col) coordinates and NV.Async.Tcgen05.sfaByte" },
  { entry := `rime_ptx.codegen.semantics.column_scale, proof := `Rime.Ptx.Semantics.column_scale_refines
    domain := "every TMEM scale base (lane < 128, col < 512), row < 128 and column < 512: exact (lane, col) coordinates and NV.Async.Tcgen05.sfbByte" },
  { entry := `rime_ptx.codegen.semantics.operand_address, proof := `Rime.Ptx.Semantics.operand_address_refines
    domain := "every standard descriptor (abs_lbo=false, start/leading/stride < 2^20) with atom32b=false in K/MN-major or atom32b=true (B128_ATOM32B) in MN-major, 1/2/4-byte InType, swizzle, and coordinates row, k < 1024: NV.Async.Wgmma.Desc.addrOf" },
  { entry := `rime_ptx.codegen.semantics.has_ended, proof := `Rime.Ptx.Semantics.has_ended_refines
    domain := "every phase count and 1-bit parity: NV.PTX.MBarrier.parityDone" },
  { entry := `rime_ptx.codegen.semantics.arrive, proof := `Rime.Ptx.Semantics.arrive_refines
    domain := "every observed-phase mbarrier (phases < u32::MAX, |of.bytes| <= 2^20 - 1, of.bytes + bytes in i64) arrive-on (bytes = 0), complete-tx (arrivals = 0, bytes <= 0), standalone expect-tx (arrivals = 0, bytes > 0, never settling) and arrive.expect_tx (arrivals = 1, bytes >= 0, including over-arrival and tx-range precedence): NV.PTX.MBarrier" },
  { entry := `rime_ptx.codegen.semantics.shuffle_source, proof := `Rime.Ptx.Semantics.shuffle_source_refines
    domain := "every shuffle mode, lane < 32 and 32-bit offset/limit: NV.Collective.shflSource" },
  { entry := `rime_ptx.codegen.semantics.flushed, proof := `Rime.Ptx.Floats.flushed_refines
    domain := "every valid float format and in-width encoding: NV.Num.Format.flush" },
  { entry := `rime_ptx.codegen.semantics.abs, proof := `Rime.Ptx.Floats.abs_refines
    domain := "every valid float format and 64-bit word: NV.Num.abs (ftz=false)" },
  { entry := `rime_ptx.codegen.semantics.neg, proof := `Rime.Ptx.Floats.neg_refines
    domain := "every valid float format and 64-bit word: NV.Num.neg (ftz=false)" },
  { entry := `rime_ptx.codegen.semantics.min_max, proof := `Rime.Ptx.Floats.min_max_refines
    domain := "every valid float format, direction, NaN-propagation flag and operands: NV.Num.minMax" },
  { entry := `rime_ptx.codegen.semantics.compare, proof := `Rime.Ptx.Floats.compare_refines
    domain := "every valid float format, ordered/unordered comparison and operands: NV.Num.cmp" },
  { entry := `rime_ptx.codegen.semantics.convert, proof := `Rime.Ptx.Floats.convert_refines
    domain := "every pair of valid float formats, rounding, saturation and operand: NV.Num.cvt" },
  { entry := `rime_ptx.codegen.semantics.whole, proof := `Rime.Ptx.Floats.whole_refines
    domain := "every valid float format, rounding and in-width encoding: NV.Num.roundInt" },
  { entry := `rime_ptx.codegen.semantics.float_to_int, proof := `Rime.Ptx.Floats.float_to_int_refines
    domain := "every valid float format, rounding, signedness and 8/16/32/64-bit integer width: NV.Num.toInt" },
  { entry := `rime_ptx.codegen.semantics.int_to_float, proof := `Rime.Ptx.Floats.int_to_float_refines
    domain := "every valid float format, rounding, signedness and 8/16/32/64-bit integer width: NV.Num.ofInt"
    trusts := [`core.num.I128.unsigned_abs] },
  { entry := `rime_ptx.codegen.semantics.mul, proof := `Rime.Ptx.Floats.mul_refines
    domain := "every valid float format, rounding and operands: NV.Num.mul" },
  { entry := `rime_ptx.codegen.semantics.div, proof := `Rime.Ptx.Floats.div_refines
    domain := "every valid float format, rounding and operands: NV.Num.div" },
  { entry := `rime_ptx.codegen.semantics.sqrt, proof := `Rime.Ptx.Floats.sqrt_refines
    domain := "every valid float format, rounding and operand: NV.Num.sqrt"
    trusts := [`core.num.I32.rem_euclid] },
  { entry := `rime_ptx.codegen.semantics.add, proof := `Rime.Ptx.Floats.add_refines
    domain := "every valid float format, rounding and operands: NV.Num.add" },
  { entry := `rime_ptx.codegen.semantics.sub, proof := `Rime.Ptx.Floats.sub_refines
    domain := "every valid float format, rounding and operands: NV.Num.sub" },
  { entry := `rime_ptx.codegen.semantics.fma, proof := `Rime.Ptx.Floats.fma_refines
    domain := "every valid float format, rounding and operands: NV.Num.fma" },
  { entry := `rime_cute.swizzle.swizzle_lbo_sbo,
    proof := `Rime.Ptx.k_major_swizzled_descriptor_reads_tma_rows
    domain := "every swizzle and 16-byte start below 256 KiB: a K-major tcgen05 descriptor reads each element where a TMA copy of rows one span wide stored it"
    runs := [`rime_cute.swizzle.encode_tcgen05_smem_desc] },
  { entry := `rime_cute.swizzle.swizzle_mn_major_lbo_sbo,
    proof := `Rime.Ptx.mn_major_descriptor_reads_tma_atoms
    domain := "every swizzle, 16-byte start below 256 KiB and K extent whose atoms fit: an MN-major tcgen05 descriptor reads each element where the stagers and TMA copies of atoms put it"
    runs := [`rime_cute.swizzle.encode_tcgen05_smem_desc]
    trusts := [`core.num.U32.saturating_mul] },
  { entry := `rime_ptx.codegen.ir.core_matrix_lbo_sbo,
    proof := `Rime.Ptx.core_matrix_descriptor_reads_core_matrices
    domain := "every row width and 16-byte start below 256 KiB, K- or MN-major: an unswizzled tcgen05 descriptor reads each element where the core-matrix stagers put it"
    runs := [`rime_cute.swizzle.encode_tcgen05_smem_desc] },
  { entry := `rime_ptx.codegen.ir.hopper_setmaxnreg_budgets,
    proof := `Rime.Ptx.hopper_setmaxnreg_budgets_spec
    domain := "every total_wgs and prod_wgs: 8-aligned [24,40]x[24,256] budgets fitting Hopper's 65,536-register CTA pool" },
  { entry := `rime_ptx.codegen.ir.checked_align_up,
    proof := `Rime.Ptx.checked_align_up_spec
    domain := "every val and align: exact least aligned power-of-two multiple, none on non-pow2 or u32 overflow" },
  { entry := `rime_ptx.codegen.ir.is_valid_ptx_symbol,
    proof := `Rime.Ptx.is_valid_ptx_symbol_spec
    domain := "every string: exact NVIDIA PTX ISA §4.4 identifier decision procedure"
    trusts := [`core.str.Str.as_bytes, `core.num.U8.is_ascii_alphabetic,
      `core.num.U8.is_ascii_alphanumeric] },
  { entry := `rime_ptx.codegen.loops.stream_waves,
    proof := `Rime.Ptx.stream_waves_spec
    domain := "positive SM count, rate denominator and outstanding bytes per thread, every latency and rate numerator: least whole waves covering the bandwidth-delay product" },
  { entry := `rime_ptx.codegen.legalize.isa_family_for,
    proof := `Rime.Ptx.isa_family_for_spec
    domain := "every TargetSm: exact NVIDIA ISA family without silently promoting non-arch-accelerated SM90+/SM100+/SM120+" },
  { entry := `rime_ptx.codegen.legalize.dtype_supported_on,
    proof := `Rime.Ptx.dtype_supported_on_spec
    domain := "every TargetSm and MmaDType: exact NVIDIA hardware tensor-core dtype legality"
    runs := [`rime_ptx.codegen.legalize.isa_family_for] },
  { entry := `rime_ptx.codegen.legalize.legalize_nvidia_request_with_facts,
    proof := `Rime.Ptx.legalize_nvidia_request_with_facts_sound
    domain := "every IsaRequest and NvidiaTargetFacts: panic-free; every accepted LegalizedIsaPlan is of the facts' family, one the target runs, and satisfies SM, thread, SMEM, TMEM, TMA, PDL, CLC, cluster, 2-CTA, dtype and MMA tile invariants"
    runs := [`rime_ptx.codegen.legalize.isa_family_for,
      `rime_ptx.codegen.legalize.dtype_supported_on] },
  { entry := `rime_ptx.codegen.reduction.validate_reduction_spec,
    proof := `Rime.Ptx.validate_reduction_spec_sound
    domain := "every ReductionSpec: panic-free; accepted layout has warp-aligned threads in [32,1024], 128B-aligned SMEM, legal weight/bias/epilogue and SM89+ FP8 support"
    runs := [`rime_ptx.codegen.legalize.dtype_supported_on] },
  { entry := `rime_ptx.codegen.rows.plan.derive_row_warps,
    proof := `Rime.Ptx.derive_row_warps_spec
    domain := "every width_hint, gated, requested_threads and NvidiaTargetFacts: panic-free warp count in [1,32] respecting hardware limits and ROW_SHARE=40 sizing" },
  { entry := `rime_ptx.codegen.rows.plan.derive_row_launch_plan,
    proof := `Rime.Ptx.derive_row_launch_plan_spec
    domain := "every io_dtype, width_hint, staged_rows_count, gated, requested_threads and NvidiaTargetFacts: panic-free RowPlanOk with 128B-aligned SMEM <= max_smem_bytes and zero static width cap" },
  { entry := `rime_ptx.codegen.rows.plan.derive_persistent_ctas,
    proof := `Rime.Ptx.derive_persistent_ctas_spec
    domain := "every rows, warps, period and NvidiaTargetFacts: panic-free positive period-divisible persistent CTA count bounded by ceil(rows/period)*period" },
  { entry := `rime_ptx.codegen.rows.plan.derive_sinkhorn_plan,
    proof := `Rime.Ptx.derive_sinkhorn_plan_spec
    domain := "every dim, iters, backward, warps and NvidiaTargetFacts: panic-free exact SMEM-backed workspace (5*h^2+2*h+kept*h^2 backward, h^2 forward), 128B-aligned smem_bytes <= max_smem_bytes, scalar register feasibility and complete checkpoint coverage over all iters-1 backward rounds" },
  { entry := `rime_ptx.codegen.rows.plan.validate_row_norm_spec,
    proof := `Rime.Ptx.validate_row_norm_spec_sound
    domain := "every RowNormSpec and NvidiaTargetFacts: panic-free certification of PDL, period, bias, gate, injected-group, FP8 epilogue and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_swiglu_spec,
    proof := `Rime.Ptx.validate_swiglu_spec_sound
    domain := "every SwigluSpec and NvidiaTargetFacts: panic-free certification of PDL and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_mhc_collapsed_spec,
    proof := `Rime.Ptx.validate_mhc_collapsed_spec_sound
    domain := "every MhcCollapsedNormSpec and NvidiaTargetFacts: panic-free certification of PDL, streams in [1,16] and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_mhc_stream_mix_spec,
    proof := `Rime.Ptx.validate_mhc_stream_mix_spec_sound
    domain := "every MhcStreamMixSpec and NvidiaTargetFacts: panic-free certification of PDL, streams in [1,16] and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_sinkhorn_spec,
    proof := `Rime.Ptx.validate_sinkhorn_spec_sound
    domain := "every SinkhornSpec and NvidiaTargetFacts: certification of PDL, dim >= 1, iters > 0, exact SMEM-backed workspace <= max_smem_bytes, warp-aligned threads and complete checkpoint coverage" },
  { entry := `rime_ptx.codegen.rows.plan.validate_mixed_sources_spec,
    proof := `Rime.Ptx.validate_mixed_sources_spec_sound
    domain := "every MixedSourcesSpec and NvidiaTargetFacts: panic-free certification of PDL, sources in [1,16], 128B-aligned extra SMEM and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_block_quant_spec,
    proof := `Rime.Ptx.validate_block_quant_spec_sound
    domain := "every BlockQuantizeSpec and NvidiaTargetFacts: panic-free certification of PDL, FP8/FP4 hardware support, fused SwiGLU/keep-activation legality and warp-aligned threads" },
  { entry := `rime_ptx.codegen.rows.plan.validate_router_spec,
    proof := `Rime.Ptx.validate_router_spec_sound
    domain := "every RouterSpec and NvidiaTargetFacts: panic-free certification of PDL, top_k >= 1, SMEM-derived 128B-aligned extra SMEM holding warps*8 + top_k*4 + 8 bytes and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_gather_row_spec,
    proof := `Rime.Ptx.validate_gather_row_spec_sound
    domain := "every GatherRowSpec and NvidiaTargetFacts: panic-free certification of PDL, routes >= 1, SMEM-derived route/weight table fit <= max_smem_bytes, GatherDot legality and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_row_chain_spec,
    proof := `Rime.Ptx.validate_row_chain_spec_sound
    domain := "every RowChainSpec and NvidiaTargetFacts: panic-free certification of PDL, valid weight-offset config, joint ABI param count <= 255 and RowPlanOk with zero static row-width cap" },
  { entry := `rime_ptx.codegen.rows.plan.validate_top_k_mask_spec,
    proof := `Rime.Ptx.validate_top_k_mask_spec_sound
    domain := "every TopKMaskSpec and NvidiaTargetFacts: panic-free certification of PDL, top_k >= 1, 128B-aligned extra SMEM holding warps*8 + 8 bytes and RowPlanOk" },
  { entry := `rime_ptx.codegen.rows.plan.validate_chunked_prefix_scan_spec,
    proof := `Rime.Ptx.validate_chunked_prefix_scan_spec_sound
    domain := "every ChunkedPrefixScanSpec and NvidiaTargetFacts: panic-free certification of PDL, 128B-aligned per-warp prefix SMEM holding warps*8 bytes and RowPlanOk" },
  { entry := `rime_ptx.codegen.gemm.plan.next_tmem_pow2,
    proof := `Rime.Ptx.next_tmem_pow2_spec
    domain := "every cols: u32: panic-free exact Blackwell TMEM allocation column rounding in {32,64,128,256,512}" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_blackwell_tmem_turns_with_scales,
    proof := `Rime.Ptx.derive_blackwell_tmem_turns_with_scales_spec
    domain := "every tile_n, scale_cols and max_tmem_cols: panic-free double-buffered TMEM turns in {1,2} fitting max_tmem_cols and 512 with tile_n + scale_cols <= cols / turns" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_blackwell_tmem_turns,
    proof := `Rime.Ptx.derive_blackwell_tmem_turns_spec
    domain := "every tile_n, is_block_scaled_fp4 and max_tmem_cols: panic-free double-buffered TMEM turns in {1,2} fitting max_tmem_cols and 512" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_planar_snake_band,
    proof := `Rime.Ptx.derive_planar_snake_band_spec
    domain := "every tile, tiles, programs and GemmGatherMode: panic-free L2 swizzle band of at least 1 and at most the output's tile columns, and 1 on GatheredSteps (and GatheredBoth)"
    trusts := [`core.num.U64.isqrt] },
  { entry := `rime_ptx.codegen.gemm.plan.validate_gemm_epilogue_and_scales,
    proof := `Rime.Ptx.validate_gemm_epilogue_and_scales_sound
    domain := "every GemmPlanRequest and NvidiaTargetFacts: panic-free certification of dims, groups, PDL, CLC, FP8/FP4, SwiGLU/GeGLU, LinearCe, SplitKGemv, accumulate and scale alignments" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_gemm_swizzle,
    proof := `Rime.Ptx.derive_gemm_swizzle_spec
    domain := "every NvidiaIsaFamily, MmaDType and tile_k: panic-free TMA swizzle forcing None on Ampere/Ada and SM120 FP4" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_tcgen05_halves_swizzle,
    proof := `Rime.Ptx.derive_tcgen05_halves_swizzle_spec
    domain := "every MmaDType and extent: panic-free Tcgen05Rings64 half-tile swizzle guaranteeing positive divisibility of half-extent bytes" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_gemm_swizzle_for_tile,
    proof := `Rime.Ptx.derive_gemm_swizzle_for_tile_spec
    domain := "every NvidiaIsaFamily, MmaDType, local_m, tile_n and tile_k: panic-free TMA swizzle enforcing Ampere/SM120 FP4 None and 2D Tcgen05Rings64 halves_swizzle cap on M=64 Blackwell DC tiles" },
  { entry := `rime_ptx.codegen.gemm.plan.gemm_tma_swizzle_legal,
    proof := `Rime.Ptx.gemm_tma_swizzle_legal_spec
    domain := "every NvidiaIsaFamily, MmaDType, tile_k and SwizzleMode: panic-free TMA core-matrix descriptor legality forbidding SwizzleMode.None with k_row_bytes > 16 on Hopper WGMMA and Blackwell DC tcgen05" },
  { entry := `rime_ptx.codegen.gemm.plan.derive_gemm_plan,
    proof := `Rime.Ptx.derive_gemm_plan_sound
    domain := "every GemmPlanRequest and NvidiaTargetFacts: panic-free end-to-end GemmPlanOk across Blackwell DC, Hopper, SM120 and Ampere/Ada for Dense, native Blackwell/Hopper GroupedGmm/GroupedTgmm, SplitKGemv/Merge and LinearCe/Merge, with the splits asked for, at most 65535, and at most 65535 rows of a GEMV"
    trusts := splitParts ++ [`core.num.U32.saturating_mul, `core.num.U64.saturating_mul, `core.num.U64.isqrt] },
  { entry := `rime_ptx.codegen.gemm.plan.derive_gemm_plan_for_b,
    proof := `Rime.Ptx.derive_gemm_plan_for_b_sound
    domain := "the same for a B that lies K-minor or N-minor: every tiled product on Hopper and Blackwell runs on their tensor cores, whether or not TMA can load its rows"
    trusts := splitParts ++ [`core.num.U32.saturating_mul, `core.num.U64.saturating_mul, `core.num.U64.isqrt] },
  { entry := `rime_ptx.codegen.gemm.plan.gemm_n_minor_swizzle,
    proof := `Rime.Ptx.gemm_n_minor_swizzle_spec
    domain := "every family, dtype, box and swizzle: a B lies N-minor only where wgmma or tcgen05 reads its type so" },
  { entry := `rime_ptx.codegen.attention.plan.derive_attention_gqa_ratio,
    proof := `Rime.Ptx.derive_attention_gqa_ratio_spec
    domain := "every num_q_heads and num_kv_heads: panic-free exact positive GQA divisibility" },
  { entry := `rime_ptx.codegen.attention.plan.validate_paged_kv_alignment,
    proof := `Rime.Ptx.validate_paged_kv_alignment_spec
    domain := "every page_size and block_kv: panic-free exact paged-KV divisibility alignment" },
  { entry := `rime_ptx.codegen.attention.plan.derive_decode_kv_splits,
    proof := `Rime.Ptx.derive_decode_kv_splits_spec
    domain := "every batch, num_kv_heads, seq_kv, block_kv, multiprocessors and requested_splits: panic-free, as many splits as asked for, or at least one"
    trusts := splitParts ++ [`core.num.U32.saturating_mul] },
  { entry := `rime_ptx.codegen.attention.plan.derive_decode_gqa_group_tile,
    proof := `Rime.Ptx.derive_decode_gqa_group_tile_spec
    domain := "every gqa_ratio, head_dim, value_dim and max_smem_bytes: panic-free KV-once GQA group tile in [1,min(gqa,16)] with aligned SMEM budget" },
  { entry := `rime_ptx.codegen.attention.plan.derive_attention_plan,
    proof := `Rime.Ptx.derive_attention_plan_sound
    domain := "every AttentionPlanRequest and NvidiaTargetFacts: panic-free end-to-end AttentionPlanOk across DecodeSplitKv and DecodeDirect (on the prefill forward where it takes them, DecodeForwardOk, else the vector kernels), DecodeMerge (of the parts its split takes), QSA (tensor-core and scalar) and Prefill, with the splits asked for and at most 65535"
    trusts := splitParts ++ [`core.num.U32.saturating_mul, `core.num.U64.saturating_mul] },
  { entry := `rime_ptx.codegen.attention.plan.derive_vector_decode_plan,
    proof := `Rime.Ptx.derive_vector_decode_plan_sound
    domain := "every AttentionPlanRequest and NvidiaTargetFacts: panic-free AttentionPlanOk of the vector kernels' DecodeSplitKv, DecodeMerge and DecodeDirect, no other kind planned"
    trusts := splitParts ++ [`core.num.U32.saturating_mul, `core.num.U64.saturating_mul] },
  { entry := `rime_ptx.codegen.recurrence.plan.validate_chunked_recurrence_tiles,
    proof := `Rime.Ptx.validate_chunked_recurrence_tiles_spec
    domain := "every ChunkedRecurrenceConfig: panic-free exact family, dtype, decay, and K-alignment legality (ChunkedFamilyTilesOk)" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_chunked_recurrence_resources,
    proof := `Rime.Ptx.derive_chunked_recurrence_resources_spec
    domain := "every ChunkedRecurrenceConfig: panic-free layout SMEM bytes of at least chunkedSmemBytesMin, Blackwell TMEM sufficiency, a CTA of whole warps, and ChunkedFamilyTilesOk" },
  { entry := `rime_ptx.codegen.recurrence.plan.validate_conv1d_spec,
    proof := `Rime.Ptx.validate_conv1d_spec_sound
    domain := "every kernel_width, channels, uses_pdl and NvidiaTargetFacts: panic-free positive width (no arbitrary cutoff), positive channels, PDL and threads in {128,256}" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_step_smem_layout,
    proof := `Rime.Ptx.derive_step_smem_layout_spec
    domain := "every is_bwd, decay, delta_rule, key_dim and value_dim: panic-free packed step rows after the warp-reduce scratch, total exactly stepSmemBytesMin" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_chunked_smem_layout,
    proof := `Rime.Ptx.derive_chunked_smem_layout_spec
    domain := "every ChunkedRecurrenceConfig: panic-free barrier header and TMEM slot, ring stages, Gram matrix and decays in order, key and value tile bytes, total exactly chunkedSmemBytesMin" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_chunk_bwd_smem_layout,
    proof := `Rime.Ptx.derive_chunk_bwd_smem_layout_spec
    domain := "every is_wy_key, decay, delta_rule, chunk_size, key_dim and value_block: panic-free exact SMEM layout, 1024B-aligned for ChunkBwdDqDh and 128B-aligned for ChunkBwdWyKey, and exact prefix-sum disjoint offsets for chunked GDN/KDA/SSD backward" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_staged_step_smem_layout,
    proof := `Rime.Ptx.derive_staged_step_smem_layout_spec
    domain := "every decay, key_dim, value_dim, conv_width, state_elem_bytes and hist_elem_bytes: panic-free exact disjoint vector/history/state offsets, 16B alignment and 1024B total SMEM alignment for RecurrentStepStaged" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_staged_step_plan,
    proof := `Rime.Ptx.derive_staged_step_plan_spec
    domain := "every RecurrencePlanRequest, state/history element widths and NvidiaTargetFacts: panic-free single-launch RecurrentStepStaged plan certifying SMEM budget, disjoint layout, PDL, grid bounds and threads = 128" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_recurrence_plan,
    proof := `Rime.Ptx.derive_recurrence_plan_sound
    domain := "every RecurrencePlanRequest and NvidiaTargetFacts: panic-free end-to-end RecurrencePlanOk across chunkwise (any T, its last chunk a tail; Dv%Vb=0, K+V TMA swizzle legality, exact SMEM/TMEM, dtype/family tile legality), chunked backward (DqDh & WyKey vq held-sum), single-step, state-pool decode, backward and arbitrary-width conv1d" },
  { entry := `rime_ptx.codegen.recurrence.plan.derive_recurrence_plan_mode,
    proof := `Rime.Ptx.derive_recurrence_plan_mode_sound
    domain := "every RecurrencePlanRequest, NvidiaTargetFacts and striped mode: panic-free end-to-end RecurrencePlanOk in that mode, ChunkBwdDqDh (1024B-aligned) and ChunkBwdWyKey (128B/1024B-aligned) exact SMEM in their striped or whole-key layout (residentBytes) across BF16/F16/TF32, every other kind as derive_recurrence_plan certifies it" },
  { entry := `rime_ptx.codegen.tma.validate_tma_tiled_spec,
    proof := `Rime.Ptx.validate_tma_tiled_spec_sound
    domain := "every TmaTiledSpec, TargetSm and optional global address: panic-free; accepted descriptor satisfies TMA target support, non-zero dtype-aligned global address, interleaved rank, non-interleaved FP6, padded 128-element extent and box rules, canonical unused slots, active dim/box/stride bounds with dtype-aligned strides, and aligned swizzle-bounded inner box bytes"
    runs := [`rime_ptx.codegen.tma.target_supports_tma] },
  { entry := `rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire,
    proof := `Rime.Ptx.tma_encode_wire_spec
    domain := "every TmaTiledSpec: panic-free canonical 136-byte little-endian frame" },
  { entry := `rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire,
    proof := `Rime.Ptx.tma_decode_wire_spec
    domain := "every byte slice: panic-free; rejects wrong length, invalid discriminants and non-canonical unused slots" },
  { entry := `rime_ptx.rime_cute.copy.TmaTiledSpec.decode_wire,
    proof := `Rime.Ptx.tma_wire_roundtrip
    domain := "every canonical TmaTiledSpec: decode_wire (encode_wire spec) = Ok spec"
    runs := [`rime_ptx.rime_cute.copy.TmaTiledSpec.encode_wire] },
  { entry := `rime_ptx.codegen.tma.encode_param_bindings,
    proof := `Rime.Ptx.encode_param_bindings_spec
    domain := "every KernelParamBinding slice fitting in usize: rejects >65535 bindings and emits exact canonical byte length" },
  { entry := `rime_ptx.codegen.tma.decode_param_bindings,
    proof := `Rime.Ptx.decode_param_bindings_spec
    domain := "every byte slice: panic-free; rejects truncation, unknown tags and trailing bytes, with exact frame length on Ok" },
  { entry := `rime_ptx.codegen.tma.decode_param_bindings,
    proof := `Rime.Ptx.param_bindings_wire_roundtrip
    domain := "every canonical KernelParamBinding slice fitting in u16 count and usize bytes: decode_param_bindings (encode_param_bindings bs) = Ok bs with exact count, tags, order and payloads"
    runs := [`rime_ptx.codegen.tma.encode_param_bindings] },
  { entry := `rime_ptx.codegen.tma.decode_param_bindings,
    proof := `Rime.Ptx.decode_param_bindings_rejects_invalid_first_tag
    domain := "every non-empty binding frame whose first binding tag is >= 9: decode_param_bindings returns Err (UnknownBindingTag tag)" },
  -- Stage 3 schedule planning, static verifier, and unbounded Rule 4 GPU async protocol LTS (`rime-schedule`).
  { entry := `rime_schedule.work_domain.worker_waves,
    proof := `Rime.Schedule.worker_waves_spec
    domain := "every logical extent, resident worker count and owner, including empty work and partial final waves" },
  { entry := `rime_schedule.work_domain.contains_interval,
    proof := `Rime.Schedule.contains_interval_spec
    domain := "every bounded nonempty physical slice and work interval lies in its capacity" },
  { entry := `rime_schedule.work_domain.disjoint,
    proof := `Rime.Schedule.disjoint_spec
    domain := "no byte lies in both disjoint overlay intervals" },
  { entry := `rime_schedule.plan.checked_tmem_alloc_ncols,
    proof := `Rime.Schedule.checked_tmem_alloc_ncols_spec
    domain := "every columns: u32: exact smallest power of two >= max(32, columns) or 0, Err iff > 2^31"
    trusts := [`core.num.U32.checked_next_power_of_two] },
  { entry := `rime_schedule.plan.tmem_alloc_ncols,
    proof := `Rime.Schedule.tmem_alloc_ncols_spec
    domain := "every columns: u32: panic-free power of two in [32, 2^31] or 0"
    trusts := [`core.num.U32.checked_next_power_of_two] },
  { entry := `rime_schedule.plan.widest_swizzle_bytes,
    proof := `Rime.Schedule.widest_swizzle_bytes_spec
    domain := "every columns and elem_bits: panic-free maximal TMA swizzle width in {16,32,64,128}"
    trusts := [`core.num.U64.saturating_mul] },
  { entry := `rime_schedule.plan.program_shared,
    proof := `Rime.Schedule.program_shared_spec
    domain := "every block, programs and reserved_shared: panic-free exact per-CTA SMEM allowance" },
  { entry := `rime_schedule.plan.shared_programs,
    proof := `Rime.Schedule.shared_programs_spec
    domain := "every most, shared, block and reserved_shared: panic-free exact resident CTA count <= most" },
  { entry := `rime_schedule.plan.shared_programs,
    proof := `Rime.Schedule.program_shared_galois
    domain := "every 1 <= p <= most and SMEM budgets: exact Galois adjunction between program_shared and shared_programs"
    runs := [`rime_schedule.plan.program_shared] },
  { entry := `rime_schedule.plan.live_registers_tiles,
    proof := `Rime.Schedule.live_registers_tiles_spec
    domain := "every carried tiles, phases and overhead: panic-free register estimate >= overhead"
    trusts := [`core.num.U128.saturating_mul] },
  { entry := `rime_schedule.plan.peak_live_register_words,
    proof := `Rime.Schedule.peak_live_register_words_spec
    domain := "every interval arrays and baseline: panic-free peak register-word count >= baseline" },
  { entry := `rime_schedule.plan.derive_fitting_tile,
    proof := `Rime.Schedule.derive_fitting_tile_spec
    domain := "every tile, stages, elem_bytes, min_tile and capabilities: unbounded termination, panic-free, and exact SMEM fit <= max_smem_bytes" },
  { entry := `rime_schedule.plan.staged_address,
    proof := `Rime.Schedule.staged_address_spec
    domain := "every row, column_bytes, row_bytes and swizzle: panic-free exact TMA Swizzle<B,4,3> XOR address" },
  { entry := `rime_schedule.plan.staged_address,
    proof := `Rime.Schedule.staged_address_injective
    domain := "every two byte coordinates within row_bytes: TMA XOR swizzle is an involution and collision-free (injective)" },
  { entry := `rime_schedule.plan.wavefronts,
    proof := `Rime.Schedule.wavefronts_spec
    domain := "every address slice (len + 32 <= usize::MAX) and width: panic-free bank-conflict pass count" },
  { entry := `rime_schedule.protocol.hardware_phase_bit,
    proof := `Rime.Schedule.hardware_phase_bit_spec
    domain := "every logical epoch: u64: exact 1-bit mbarrier parity epoch % 2" },
  { entry := `rime_schedule.protocol.RingLtsConfig.validate,
    proof := `Rime.Schedule.ring_lts_config_validate_spec
    domain := "every RingLtsConfig: panic-free exact configuration legality" },
  { entry := `rime_schedule.protocol.RingLtsState.initial,
    proof := `Rime.Schedule.ring_lts_state_initial_spec
    domain := "every RingLtsConfig: panic-free; Ok state establishes unbounded ReachableInv" },
  { entry := `rime_schedule.protocol.is_terminal,
    proof := `Rime.Schedule.is_terminal_spec
    domain := "every RingLtsState: panic-free exact clean termination predicate" },
  { entry := `rime_schedule.protocol.step_ring_lts,
    proof := `Rime.Schedule.step_ring_lts_preserves_inv
    domain := "every reachable state and ProtocolAction: panic-free preservation of ReachableInv (empty_epoch <= full_epoch <= empty_epoch + 1, 1-bit parity losslessness, exact multi-consumer arrivals, zero slot races, TMEM lifecycle)" },
  { entry := `rime_schedule.protocol.next_enabled_action,
    proof := `Rime.Schedule.next_enabled_action_progress
    domain := "every reachable non-terminal state and next_masked bit: unbounded constructive deadlock-freedom producing an action accepted by step_ring_lts preserving ReachableInv"
    runs := [`rime_schedule.protocol.is_terminal, `rime_schedule.protocol.step_ring_lts] },
  { entry := `rime_schedule.protocol.verify_protocol_trace,
    proof := `Rime.Schedule.verify_protocol_trace_sound
    domain := "every RingLtsConfig and ProtocolAction trace: panic-free; Ok ends in a reachable terminal state"
    runs := [`rime_schedule.protocol.is_terminal] },
  { entry := `rime_schedule.ir.KernelSchedule.is_ring_only_smem_view,
    proof := `Rime.Schedule.is_ring_only_smem_view_spec
    domain := "every KernelSchedule and view_id: panic-free exact characterization returning true iff view_id is written by at least one ring-backed AsyncCopy and never written directly by any op" },
  { entry := `rime_schedule.verify.verify_schedule,
    proof := `Rime.Schedule.verify_schedule_sound
    domain := "every KernelSchedule and TargetCapabilities: Ok report certifies valid geometry, SMEM & peak TMEM bounds, positive outputs, gradient remat barrier, ValidBarriers, ValidRings, exact per-slot arrival/tx/phase/wait-before-consume BarrierTraceOk & BarrierSlotBounds, and ExitBarrierClean (balanced scopes, zero pending arrivals/tx, zero unreleased slots, zero leaked TMEM)"
    trusts := [`core.num.U64.saturating_mul,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      `core.option.Option.Insts.CoreCmpPartialEqOption.eq.match_1] ++ optionTry ++
      [`alloc.string.String.is_empty,
      `alloc.vec.Vec.pop,
      `alloc.vec.Vec.truncate] },
  -- A step's plan (`rime-graph`): what `check` accepts, and what an accepted plan guarantees:
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.check_spec
    domain := "every Program and Plan, where each table check makes is at most isize::MAX bytes \
      (Rime.Graph.Fits): no panic, and Ok exactly where the plan is Valid: its waits imply the orders the \
      program needs and no others, none of them twice; workspace is written whole before it is read, lies \
      in whole blocks inside the workspace, and shares bytes only where one tensor's uses are all before \
      the other's; and its bound is the size of tensors no two of which can share" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_soonest
    domain := "the same, of an accepted plan: starting each operation once its waits are over respects \
      every needed order and starts each as early as any start times that do, however long the \
      operations take; and leaving out any wait loses an order. How the operations are given their order \
      in the program, and what engines they queue for, is not modelled" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_cycle_bound
    domain := "given per-operation and whole-program demands with NV.Bounds port and issue histories, \
      the larger of the aggregate service floor and the dependency-path floor bounds all legal \
      completion times, and a feasible execution attaining that bound is optimal for the same program" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_overlap
    domain := "if a prefetch witness meets the program's dependencies at the earliest compute starts \
      with free transfers, then the accepted plan preserves each such compute start with real transfer \
      durations. Completion is covered when a compute sink depends on all the transfers" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_undisturbed
    domain := "the same, of an accepted plan and any start times that respect its waits: of two workspace \
      tensors that share a byte, all uses of one are over before any of the other starts; and what is read \
      of a workspace tensor, an operation that writes all of it has written before" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_tokens
    domain := "for all producer-to-consumer chains represented in an accepted plan's accesses, \
      including zero-byte tokens and joins, each producer finishes before the final consumer starts \
      whenever starts respect checked waits" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_donation
    runs := [`rime_graph.check.overlap]
    domain := "given root accesses for a donated slice and each other old reader, the placer's \
      interval check for same-step and later readers and the plan's waits imply every reader \
      of a written byte is finished before the write, assuming the kernel's own alias contract" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_views
    domain := "physical overlaps of in-bounds slices of distinct workspace roots, including nonzero \
      offsets from the actual arena base, imply ordered uses for an accepted plan" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_arenas
    domain := "for accepted ordinary and collective plans on disjoint allocations, no two views across \
      arenas touch a common byte and the sum of the bounds is a lower bound for both plans together" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_assembly
    domain := "given independent row stores covering every byte before the first observer, an accepted \
      plan orders each such store before that observer, the resulting bytes are independent of the \
      initial contents, and the service rate bounds the cycles required even for overlapping stores" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_distribution
    domain := "for an accepted plan and a direct gather or transpose recorded as a write to the view's root, \
      each byte of its in-bounds receive view belongs to just one equal-width sender interval in the arena, \
      every subsequent reader waits for its exit rendezvous, and any packets covering all remote slices \
      require at least NV's capacity floor for their distinct bytes under its receiver service model" },
  { entry := `rime_graph.check.check,
    proof := `Rime.Graph.accepted_bound
    domain := "the same, of two accepted plans of one program: neither's bound is above the other's \
      workspace, so a plan as small as its bound is the smallest" },
  -- The collectives of a step's ranks: what `agree` accepts never gets stuck:
  { entry := `rime_graph.ranks.agree,
    proof := `Rime.Graph.Ranks.accepted_never_stuck
    domain := "the schedules of any number of ranks, where what agree counts fits a usize and each list it \
      makes is at most isize::MAX bytes (Rime.Graph.Ranks.RanksFit): no panic, and where it says Ok, every \
      state the ranks can come to, in whatever order they go and whatever words the collectives leave, has \
      all ranks done or lets one go on. In the model (Rime.Graph.Ranks.Step) a collective happens once all \
      of its group are at it and mean the same by it, of a permutation also who gets from whom; an all-reduce \
      leaves one word on all its ranks, and a rank waits for nothing else. That loops end, that all it refuses \
      would get stuck, that what it takes for a permutation is one, and what NCCL and CUDA do are not claimed" },
  { entry := `rime_graph.ranks.agree,
    proof := `Rime.Graph.Ranks.accepted_hosted
    domain := "for every accepted rank schedule and reachable rank state, allowing each launcher to \
      block on its own submitted event after every step: all ranks are done or a host submission or \
      device step can advance. Assumes independent launchers, returning local callbacks and collectives \
      that complete once their participants arrive" },
  { entry := `rime_graph.ranks.agree,
    proof := `Rime.Graph.Ranks.accepted_window_order
    domain := "accepted schedules and any common selection of collective signatures: registering \
      once per communicator at its first selected occurrence is ordered by a common strictly increasing \
      numbering with matching first occurrences on every participant. Assumes agreed offsets and does \
      not model NCCL's implementation or driver failures" },
  -- Stage 5 in-process XLA:GPU library (`rime-xla`):
  { entry := `rime_xla.wire.ArchSuffix.from_u8_opt,
    proof := `Rime.Xla.arch_suffix_from_u8_opt_spec
    domain := "every u8 tag: exact ArchSuffix discriminant decoding, no panic" },
  { entry := `rime_xla.wire.Dtype.from_u8_opt,
    proof := `Rime.Xla.dtype_from_u8_opt_spec
    domain := "every u8 tag: exact Dtype discriminant bijection for 1..=15, no panic" },
  { entry := `rime_xla.wire.Dtype.byte_width,
    proof := `Rime.Xla.dtype_byte_width_spec
    domain := "every Dtype: exact dtype-specific positive byte width, no panic" },
  { entry := `rime_xla.wire.DeviceTarget.to_target_sm,
    proof := `Rime.Xla.device_target_to_target_sm_spec
    domain := "every DeviceTarget: no panic, never promotes Base to Accelerated, never emits TPU" },
  { entry := `rime_xla.wire.is_valid_minor_to_major,
    proof := `Rime.Xla.is_valid_minor_to_major_spec
    domain := "every rank and slice: no panic; true iff slice is a permutation of 0..rank" },
  { entry := `rime_xla.plan.driver_ptx_supports_target,
    proof := `Rime.Xla.driver_ptx_supports_target_spec
    domain := "every TargetSm and driver (major, minor): accepts (0, 0) AOT or >= RimeFacts.TargetSm::min_ptx_isa"
    runs := [`rime_facts.TargetSm.min_ptx_isa]
    trusts := [`rime_xla.rime_facts.TargetSm.min_ptx_isa,
      `rime_xla.toRimeFactsTargetSm, `rime_xla.toRimeFactsTargetSm.match_1] }
]

/-- The module that declares `n`, where it is an extracted one. -/
def extractedModule? (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let mod ← env.header.moduleNames[idx.toNat]?
  guard (extracted.any (·.isPrefixOf mod))
  pure mod

/-- The constants a declaration names: its type's, its value's, and an inductive's constructors. -/
def named (ci : ConstantInfo) : Array Name :=
  let inner := match ci with
    | .defnInfo v => v.value.getUsedConstants
    | .thmInfo v => v.value.getUsedConstants
    | .opaqueInfo v => v.value.getUsedConstants
    | .inductInfo v => v.ctors.toArray
    | _ => #[]
  ci.type.getUsedConstants ++ inner

/-- Whether `n` is a program the extraction made: a definition in an extracted module, not an
external model, whose value is a computation (`Result`). -/
def isProgram (env : Environment) (n : Name) : Bool :=
  match extractedModule? env n, env.find? n with
  | some mod, some (.defnInfo v) =>
    !externalModels.contains mod && v.type.getForallBody.isAppOf ``Aeneas.Std.Result
  | _, _ => false

/-- Whether `n` is the proof library's own: declared in a `Rime` module the extraction did not
make. -/
def inLibrary (env : Environment) (n : Name) : Bool := Id.run do
  let some idx := env.getModuleIdxFor? n | return false
  let some mod := env.header.moduleNames[idx.toNat]? | return false
  return (`Rime).isPrefixOf mod && !extracted.any (·.isPrefixOf mod)

/-- The programs a theorem's statement runs: the extracted programs it names, and those the proof
library's definitions it names call (a fold of `add`), the library followed, the programs not. -/
def statedPrograms (env : Environment) (stmt : Expr) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut found : NameSet := {}
  let mut todo := stmt.getUsedConstants
  while h : 0 < todo.size do
    let n := todo[todo.size - 1]
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    if isProgram env n then
      found := found.insert n
    else if inLibrary env n then
      if let some ci := env.find? n then todo := todo ++ named ci
  return found

/-- The external models `entry` reaches, following the extraction's own declarations only, and
whether any declaration it reaches divides by IEEE division itself rather than through the
interpretation (`Division.quot`). -/
def reached (env : Environment) (entry : Name) : NameSet × Bool := Id.run do
  let mut seen : NameSet := {}
  let mut models : NameSet := {}
  let mut divides := false
  let mut todo := #[entry]
  while h : 0 < todo.size do
    let n := todo[todo.size - 1]
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    let some mod := extractedModule? env n | continue
    if externalModels.contains mod && !n.isInternal then models := models.insert n
    if let some ci := env.find? n then
      let uses := named ci
      if uses.contains ``Aeneas.Std.IEEEFloat.div then divides := true
      todo := todo ++ uses
  return (models, divides)

/-- Whether `entry` takes the division interpretation. -/
def takesDivision (env : Environment) (entry : Name) : Bool :=
  match env.find? entry with
  | some ci => ci.type.getUsedConstants.contains ``Aeneas.Std.Division
  | none => false

/-- `proof` instantiated at a division and its lawfulness, where it is well typed. -/
def instantiates (proof : Name) (division lawful : Name) : MetaM Bool := do
  let ci ← getConstInfo proof
  let e := mkAppN (mkConst proof (ci.levelParams.map Level.param)) #[mkConst division, mkConst lawful]
  try
    Meta.check e
    return true
  catch _ => return false

run_cmd do
  let env ← getEnv
  let mut failures : Array MessageData := #[]
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if extracted.any (·.isPrefixOf mod) then
      for c in data.constants do
        if c matches .axiomInfo _ then
          failures := failures.push m!"{mod} declares the axiom {c.name}"
  for g in guarantees do
    let some (.thmInfo thm) := env.find? g.proof
      | failures := failures.push m!"{g.entry}: its guarantee's theorem {g.proof} does not exist"
    unless thm.type.getUsedConstants.contains g.entry do
      failures := failures.push m!"{g.entry}: {g.proof} states nothing of it"
    for a in ← collectAxioms g.proof do
      unless leanAxioms.contains a do
        failures := failures.push m!"{g.entry}: {g.proof} rests on the axiom {a}"
    -- The programs the statement runs are exactly the entry and its declared others; the models
    -- and any direct IEEE division are those of all of them.
    let roots := g.entry :: g.runs
    let stated := statedPrograms env thm.type
    for n in stated do
      unless roots.contains n do
        failures := failures.push m!"{g.entry}: {g.proof} runs {n}, which its guarantee does not \
          declare among its programs {roots}"
    for n in g.runs do
      unless stated.contains n do
        failures := failures.push m!"{g.entry}: its guarantee declares {n}, which {g.proof} does \
          not run"
    let mut models : NameSet := {}
    let mut divides := false
    for n in roots do
      let (m, d) := reached env n
      for x in m do
        models := models.insert x
      divides := divides || d
    let unlisted := models.toList.filter (!g.trusts.contains ·)
    let unreached := g.trusts.filter (!models.contains ·)
    unless unlisted.isEmpty && unreached.isEmpty do
      failures := failures.push m!"{g.entry}: reaches the external models {models.toList}, but its \
        guarantee trusts {g.trusts} (unlisted {unlisted}, unreached {unreached})"
    if divides then
      failures := failures.push m!"{g.entry}: reaches IEEE division other than through `Division`"
    if takesDivision env g.entry then
      for (division, lawful) in [(``Aeneas.Std.Division.exact, ``Aeneas.Std.Division.exact_lawful),
          (``Aeneas.Std.Division.strict, ``Aeneas.Std.Division.strict_lawful)] do
        unless ← liftTermElabM (instantiates g.proof division lawful) do
          failures := failures.push m!"{g.entry}: {g.proof} does not hold at {division}"
      match env.find? (g.entry ++ `agree) with
      | some (.thmInfo _) =>
        for a in ← collectAxioms (g.entry ++ `agree) do
          unless leanAxioms.contains a do
            failures := failures.push m!"{g.entry}: its agreement rests on the axiom {a}"
      | _ => failures := failures.push m!"{g.entry}: takes a division but has no agreement"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"{guarantees.length} guarantees audited"

end Rime.Audit
