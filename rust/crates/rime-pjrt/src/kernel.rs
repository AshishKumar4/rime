//! Kernels for the operations Rime has them for.

use std::sync::Arc;

use rime_facts::TargetSm;
use rime_fusion::deterministic_splits;
use rime_ptx::codegen::abi::{FormalKernelAbi, FormalParamRole, ScalarParamRule};
use rime_ptx::codegen::attention::{AttentionDirection, AttentionLayout, AttentionMask, two_passes};
use rime_ptx::codegen::cache::Cache;
use rime_ptx::codegen::inst::PtxStmt;
use rime_ptx::codegen::recurrence::{DecayKind, RECURRENCE_CHUNK, step::StagedReadout};
use rime_ptx::codegen::rows::{GateForm, ResidualMode, RowNormEpilogue, RowNormKind};
use rime_ptx::codegen::tma::BufferContract;
pub use rime_ptx::codegen::tma::KernelParamBinding;
use rime_ptx::codegen::loops::{DynamicWorkGate, LoopsLaunch};
use rime_xla::XlaError;
use rime_xla::compile::{EmittedKernel, compile_kernel_with_abi};
use rime_xla::loops::{LoopTarget, Loops, Phases, Sort};
use rime_xla::plan::{PlanOutcome, plan_region_standalone_with_output_dims};
use rime_xla::schema::{
    COMPOSITE_ATTENTION_DECODE_MERGE, COMPOSITE_GROUPED_GMM, COMPOSITE_GROUPED_TGMM, COMPOSITE_LINEAR_CE_MERGE,
    COMPOSITE_ROW_NORM_FWD, COMPOSITE_SPLITK_GEMV_MERGE, COMPOSITE_TILED_FUSED, COMPOSITE_VERSION, CompositeFamily,
    SUMMED_IN_PARTS, schema_for,
};
use rime_xla::stage4_attention::{Stage4AttentionKind as Attention, Stage4AttentionPlan};
use rime_xla::stage4_families::{MAGIC_STAGE4_FAMILIES_PLAN, Stage4FamilyPlan};
use rime_xla::stage4_gemm::{COMPOSITE_STAGE4_GEMM, GemmWork, Stage4GemmPlan, is_stage4_gemm_composite};
use rime_xla::stage4_gemm_ext::{
    COMPOSITE_BATCHED_GEMM, COMPOSITE_SYRK, Stage4GemmExtKind, Stage4GemmExtPlan, is_stage4_gemm_ext_composite,
};
use rime_xla::stage4_indexer::IndexerPlan;
use rime_xla::stage4_recurrence::{Stage4RecurrenceKind as Recurrence, Stage4RecurrencePlan};
use rime_xla::stage4_rows::{MAGIC_STAGE4_ROWS_PLAN, Stage4RowsPlan};
use rime_xla::stage4_tiled_fused::{Stage4TiledFusedPlan, tiled_fused_flops};
use rime_xla::wire::{
    AttrValue, CompileKernelRequest, DeviceTarget, Dtype, KernelLaunchSpec, RegionPlanRequest, RegionPlanResponse,
    ScratchZeroRegion, TensorDesc,
};

use crate::Error;
use crate::number::Element;
use crate::program::{Composite, Dot, Node, Op, Program, Setting, Shape, Value};

/// Static per-launch FLOP accounting derived from the compiled Stage 4 plan (or folded dot group).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KernelCost {
    /// Hardware FLOPs executed per launch (`2 * MACs`), counting internal recomputations
    /// (such as FlashAttention backward's recomputed score matrix).
    pub hardware_flops: f64,
    /// Model FLOPs per launch excluding kernel-internal recomputations (and, when
    /// `folded_provenance` is set on folded dot loops, excluding rematted dots).
    pub model_flops: f64,
    /// True when `hardware_flops` is a declared upper bound (ragged grouped GEMM over runtime
    /// offsets or packed/paged/cached decode attention) rather than an exact count.
    pub bounded: bool,
    /// For 1-group `rime.grouped_gmm` / `rime.grouped_tgmm`, `(offsets_operand_index, logical_m)`
    /// from the decoded Stage 4 plan so `plan::cost_analysis` can clear `bounded` iff that exact
    /// operand is the constant `[0, logical_m]`.
    pub exact_group: Option<(u32, u32)>,
    /// True when the kernel is an unrecognized composite whose work cannot be sized.
    pub unknown_work: bool,
    /// When `Some(known)`, call-site remat provenance was already resolved per-op during loop
    /// fusion (`false` if any folded dot lacked location provenance). `None` defers remat check
    /// to the step's `definitions` / tensor origins (keeping cached Stage 4 kernels call-site free).
    pub folded_provenance: Option<bool>,
}

impl KernelCost {
    pub(crate) const fn exact(flops: f64) -> Self {
        Self {
            hardware_flops: flops,
            model_flops: flops,
            bounded: false,
            exact_group: None,
            unknown_work: false,
            folded_provenance: None,
        }
    }

    const fn unknown() -> Self {
        Self { unknown_work: true, ..Self::exact(0.0) }
    }

    pub(crate) fn merge_folded(self, other: Self) -> Self {
        if self.hardware_flops == 0.0 && !self.unknown_work {
            return other;
        }
        if other.hardware_flops == 0.0 && !other.unknown_work {
            return self;
        }
        Self {
            hardware_flops: self.hardware_flops + other.hardware_flops,
            model_flops: self.model_flops + other.model_flops,
            bounded: self.bounded || other.bounded,
            exact_group: None,
            unknown_work: self.unknown_work || other.unknown_work,
            folded_provenance: Some(
                self.folded_provenance.unwrap_or(false) && other.folded_provenance.unwrap_or(false),
            ),
        }
    }
}

/// Kernels that compute one operation, or many in one loop, launched one after the other, with all a launch of them needs.
#[derive(Clone, Debug)]
pub struct Kernel {
    /// The composite they compute, or `loops` or `sort`.
    pub name: String,
    /// Each launch, on the operation's operands and results, and on the bytes of `scratch`.
    pub launches: Vec<Launch>,
    /// The bytes of each buffer that only its launches use, which a step writes after its results. A buffer of the device
    /// is aligned to any that a kernel asks for.
    pub scratch: Vec<u64>,
    /// The products it multiplies and adds, where it multiplies matrices; none for any other, which takes as long as its
    /// memory does.
    pub products: f64,
    /// The operations that the device's own cores take, of loops: each turn of a fold one at least, as a product folded
    /// in loops multiplies and adds.
    pub turns: f64,
    /// Per-launch FLOP accounting reported through `PJRT_Executable_GetCostAnalysis`.
    pub cost: KernelCost,
    /// Results that it MUST update in place (required ABI aliases), each with its source operand.
    pub updates: Vec<(usize, usize)>,
    /// Results that MAY share storage with an operand (`AliasRule::required == false`): placement
    /// reuses storage when the operand is dead/donated, and keeps separate buffers with zero copy
    /// otherwise.
    pub optional_updates: Vec<(usize, usize)>,
    /// Aliased inputs that provide storage without contributing data.
    /// A partial row store still needs this alias in the launch ABI.
    pub(crate) fill_inputs: Vec<usize>,
    /// Compile-time predicted runtime in seconds from Rime's hardware cost model (`PlanResult::plan_seconds`,
    /// incorporating CM02 / `nvgpu-lean` facts) for overlap scheduling in `ahead.rs`.
    pub estimated_seconds: Option<f64>,
}

impl Kernel {
    /// Whether this kernel's ABI permits result `write` to share storage with operand `read`.
    pub fn allows_alias(&self, write: usize, read: usize) -> bool {
        self.updates.contains(&(write, read)) || self.optional_updates.contains(&(write, read))
    }

    #[cfg(test)]
    pub(crate) fn empty(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            launches: Vec::new(),
            scratch: Vec::new(),
            products: 0.0,
            turns: 0.0,
            cost: KernelCost::default(),
            updates: Vec::new(),
            optional_updates: Vec::new(),
            fill_inputs: Vec::new(),
            estimated_seconds: None,
        }
    }
}

/// A kernel's code as a device loads it: the PTX of one entry, which the driver compiles for the device it finds, and the
/// ABI it is launched by, which holds the digest of that text.
#[derive(Clone, Debug)]
pub struct Code {
    pub symbol: String,
    pub target: TargetSm,
    pub ptx: String,
    pub abi: FormalKernelAbi,
    /// The most turns a thread takes around loops that walk none of its launch's memory (`GeneratedKernel::turns`).
    pub turns: u64,
    /// Whether rerunning this entry can reproduce one saved activation.
    /// An unordered floating sum can round differently on each launch.
    pub repeatable: bool,
}

/// One launch of a kernel's code, on tensors of the operation that launches it.
#[derive(Clone, Debug)]
pub struct Launch {
    pub code: Arc<Code>,
    /// The tensors it was compiled for, as the ABI sees them.
    pub args: Vec<BufferContract>,
    pub rets: Vec<BufferContract>,
    /// Raw bits of the free scalar parameters that the ABI leaves to the caller, in parameter order.
    pub scalars: Vec<u64>,
    /// The operation's operand that each of its arguments is, and its result that each of its results is.
    pub operands: Vec<u32>,
    pub results: Vec<u32>,
    /// The operation's scratch buffer that each of its scratch parameters is in, and the byte that it starts at.
    pub scratch: Vec<(u32, u64)>,
    /// What of the scratch buffers holds zeros when it starts.
    pub zeroed_scratch: Vec<ScratchZeroRegion>,
}

impl Kernel {
    /// Returns a clone of this plain single-launch kernel sharing the underlying `Arc<Code>`
    /// with per-call runtime scalar arguments bound.
    pub(crate) fn with_scalars(&self, scalars: Vec<u64>) -> Result<Arc<Self>, Error> {
        if self.launches.len() != 1 || !self.launches[0].scalars.is_empty() {
            return Err(Error::internal("with_scalars requires an unbound single-launch kernel"));
        }
        let mut cloned = self.clone();
        cloned.launches[0].scalars = scalars;
        Ok(Arc::new(cloned))
    }

    /// Returns a clone of this kernel sharing its compiled `Arc<Code>` with per-step folded-dot
    /// FLOP accounting attached.
    pub(crate) fn with_cost(&self, cost: KernelCost) -> Arc<Self> {
        let mut cloned = self.clone();
        cloned.cost = cost;
        Arc::new(cloned)
    }
}

impl Launch {
    /// Slots in the enclosing operation, which can have more outputs
    /// than this individual launch.
    pub(crate) fn cleared_results(&self) -> impl Iterator<Item = usize> + '_ {
        self.code.abi.zeroed_ret_indices.iter().map(|&i| self.results[i as usize] as usize)
    }

    /// Maps `self.scalars` to typed [`KernelParamBinding`] values according to the free scalar
    /// roles declared by `self.code.abi`.
    pub fn free_scalar_bindings(&self) -> Result<Vec<KernelParamBinding>, Error> {
        let mut roles = self
            .code
            .abi
            .param_roles
            .iter()
            .zip(&self.code.abi.scalar_rules)
            .filter_map(|(&role, &rule)| {
                matches!(
                    (role, rule),
                    (
                        FormalParamRole::ScalarU32
                            | FormalParamRole::ScalarU64
                            | FormalParamRole::ScalarF32
                            | FormalParamRole::ScalarF64,
                        ScalarParamRule::Any,
                    )
                )
                .then_some(role)
            });
        let mut out = Vec::with_capacity(self.scalars.len());
        for &bits in &self.scalars {
            let role = roles.next().ok_or_else(|| {
                Error::internal(format!("{}: more scalar arguments than ABI free scalar parameters", self.code.symbol))
            })?;
            let binding = match role {
                FormalParamRole::ScalarU32 => KernelParamBinding::ScalarU32(bits as u32),
                FormalParamRole::ScalarU64 => KernelParamBinding::ScalarU64(bits),
                FormalParamRole::ScalarF32 => KernelParamBinding::ScalarF32Bits(bits as u32),
                FormalParamRole::ScalarF64 => KernelParamBinding::ScalarF64Bits(bits),
                _ => unreachable!(),
            };
            out.push(binding);
        }
        if roles.next().is_some() {
            return Err(Error::internal(format!(
                "{}: fewer scalar arguments than ABI free scalar parameters",
                self.code.symbol
            )));
        }
        Ok(out)
    }
}

impl TryFrom<EmittedKernel> for Launch {
    type Error = Error;

    fn try_from(emitted: EmittedKernel) -> Result<Self, Error> {
        let EmittedKernel { kernel, args, rets, scalars, operands, results, scratch, zeroed_scratch } = emitted;
        // Check the actual instructions, including launches into split
        // scratch. A cleared output does not imply a fixed reduction tree.
        let mut repeatable = true;
        for entry in &kernel.module.kernels {
            let body = entry.body.stmts().map_err(Error::internal)?;
            repeatable &= !body
                .iter()
                .any(|stmt| matches!(stmt, PtxStmt::Op { inst, .. } if inst.is_unordered_float_atomic()));
        }
        let code = Arc::new(Code {
            target: kernel.module.target_sm,
            symbol: kernel.symbol,
            ptx: kernel.ptx_text,
            abi: kernel.formal_abi,
            turns: kernel.turns,
            repeatable,
        });
        let scalars: Vec<u64> = scalars
            .into_iter()
            .map(|binding| match binding {
                KernelParamBinding::ScalarU32(v) => Ok(u64::from(v)),
                KernelParamBinding::ScalarU64(v) => Ok(v),
                KernelParamBinding::ScalarF32Bits(bits) => Ok(u64::from(bits)),
                KernelParamBinding::ScalarF64Bits(bits) => Ok(bits),
                other => Err(Error::internal(format!(
                    "{}: unsupported free scalar binding {other:?}",
                    code.symbol
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { code, args, rets, scalars, operands, results, scratch, zeroed_scratch })
    }
}

/// What a kernel computes that nothing but the program names.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Plain {
    Loops(Loops),
    /// [`Loops`] compiled with a trailing `U32[1]` `p_dyn_limit` CTA gate for bounded-dynamic work.
    /// Dynamic-work-gated `Loops` kernel: `Some(gate)` reads `p_dyn_extent` (`aux[slot]`) and
    /// derives active CTAs on device; `None` reads a precomputed `StageTiles` word (`p_dyn_limit`).
    GatedLoops(Loops, Option<rime_ptx::codegen::loops::LinearDim0Gate>),
    Phases(Phases),
    Sort(Sort),
}

type PlainKey = (DeviceTarget, Option<String>, Plain);
type Scoped<K> = (u64, K);

fn scoped<K>(key: K) -> Scoped<K> {
    (rime_facts::quote::PlanningContext::cache_id(), key)
}
type NodeCache = Cache<Scoped<(Vec<u8>, FoldHint)>, Found, Error>;
type PlainCache = Cache<Scoped<PlainKey>, Arc<Kernel>, Error>;
type NarrowCache = Cache<Scoped<(Vec<u8>, Vec<u8>, bool)>, bool, Error>;
type AdmitCache = Cache<Scoped<Vec<u8>>, rime_fusion::AdmitOutcome, Error>;

/// What a backend compiled and cached across programs on one `Target`: both composite kernels
/// ([`Kernel::for_node`], keyed by wire-encoded `RegionPlanRequest`) and plain loop/phase/sort
/// kernels ([`Kernels::plain`], keyed by `(DeviceTarget, sku, Plain)`), compiled once per key
/// across concurrent threads for the lifetime of the backend. Keeping `Plain` IR keys directly
/// avoids digest collisions and stays small in practice because parameterization collapses
/// per-layer variants to a few dozen distinct entries per model/bucket.
/// Hint controlling whether a validated Stage 4 plan may fold into `Found::Loops` instead of
/// emitting a standalone kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FoldHint {
    None,
    SyrkDot,
    StridedRowNorm,
}

#[derive(Clone, Debug, Default)]
pub struct Kernels {
    nodes: Arc<NodeCache>,
    plains: Arc<PlainCache>,
    narrowed: Arc<NarrowCache>,
    admitted: Arc<AdmitCache>,
}

impl Kernels {
    /// Returns the compiled kernel for `plain` on `(device, sku)`, compiling once per distinct key.
    pub(crate) fn plain(
        &self,
        plain: Plain,
        device: DeviceTarget,
        sku: Option<String>,
        target: &LoopTarget,
    ) -> Result<Arc<Kernel>, Error> {
        let key = (device, sku, plain.clone());
        self.plains
            .get_or_build(scoped(key), move || Kernel::for_plain(&plain, &device, target).map(Arc::new))
    }

    /// Returns Stage 4 standalone admission and calibrated `PlanResult::plan_seconds()` for
    /// `request` (requiring row-major outputs), deduplicating identical checks across bodies/rounds.
    pub(crate) fn admit_standalone(
        &self,
        request: &RegionPlanRequest,
    ) -> Result<rime_fusion::AdmitOutcome, Error> {
        let key = request
            .encode()
            .map_err(|why| Error::internal(format!("Rime's recognition: {why}")))?;
        self.admitted.get_or_build(scoped(key), || {
            let res = rime_xla::plan::plan_region_standalone_with_output_dims(request)
                .map_err(|why| Error::internal(format!("Rime's recognition: {why}")))?;
            let timing = res
                .plan_timing()
                .map_err(|why| Error::internal(format!("Rime's recognition: {why}")))?;
            match res.outcome {
                PlanOutcome::Accepted(plan) if stored_by_rows(&plan) => {
                    Ok(rime_fusion::AdmitOutcome::admitted_timing(timing))
                }
                _ => Ok(rime_fusion::AdmitOutcome::Reject),
            }
        })
    }
}

// Where the device puts a buffer, it is aligned for any scratch buffer.
const _: () = assert!(rime_xla::wire::MAX_SCRATCH_ALIGN_BYTES as u64 <= rime_graph::ALIGN);

const fn dtype(element: Element) -> Option<Dtype> {
    Some(match element {
        Element::Bf16 => Dtype::Bf16,
        Element::F16 => Dtype::F16,
        Element::F32 => Dtype::F32,
        Element::F64 => Dtype::F64,
        Element::F8E4M3FN => Dtype::F8E4M3Fn,
        Element::F8E5M2 => Dtype::F8E5M2,
        Element::S32 => Dtype::S32,
        Element::U32 => Dtype::U32,
        Element::S64 => Dtype::S64,
        Element::U64 => Dtype::U64,
        Element::Pred => Dtype::Pred,
        Element::U8 => Dtype::U8,
        Element::S8 => Dtype::S8,
        Element::F8E8M0FNU => Dtype::F8E8M0Fnu,
        Element::F4E2M1FN => Dtype::F4E2M1Fn,
        _ => return None,
    })
}

/// The layout every tensor here has: rows one after the other.
fn row_major(rank: usize) -> Vec<u32> {
    (0..rank as u32).rev().collect()
}

/// `shapes` as the kernel planner takes them; `None` where it has no such type.
fn tensors<'s>(shapes: impl Iterator<Item = &'s Shape>) -> Option<Vec<TensorDesc>> {
    let tensor = |shape: &Shape| {
        let (dims, minor_to_major) = (shape.dims.clone(), row_major(shape.dims.len()));
        dtype(shape.element).map(|dtype| TensorDesc { dtype, dims, minor_to_major })
    };
    shapes.map(tensor).collect()
}

/// A composite by its name, version and attributes, with the shapes of its operands and results.
struct Wanted {
    name: String,
    version: u32,
    attrs: Vec<(String, AttrValue)>,
    operands: Vec<Shape>,
    results: Vec<Shape>,
}

/// Whether tensor cores multiply the operands of product `dot`, of shapes `a` and `b`, into `to`: floats of 16 bits,
/// whose products are exact in what sums them, as any precision asks, or of 32 bits that it lets round to TF32, into
/// floats of 16 or 32 bits; matrices of more than one row and column, as a product of a matrix and a vector reads
/// each element once, and is as fast as it is read, folded in loops.
pub(crate) fn on_tensor_cores(dot: &Dot, a: &Shape, b: &Shape, to: &Shape) -> bool {
    let (rows, columns) = dot.free(a.dims.len(), b.dims.len());
    let size = |shape: &Shape, dims: &[usize]| -> u64 { dims.iter().map(|dim| shape.dims[*dim]).product() };
    let matrices = matrix_product(size(a, &rows), size(b, &columns));
    tensor_arithmetic(dot, [a.element, b.element, to.element])
        && matrices && [a, b].iter().all(|shape| shape.count() > 0)
}

pub(crate) fn tensor_arithmetic(dot: &Dot, [a, b, to]: [Element; 3]) -> bool {
    a == b && (matches!(a, Element::Bf16 | Element::F16) || a == Element::F32 && dot.tf32)
        && matches!(dot.accumulator, None | Some(Element::F32))
        && matches!(to, Element::Bf16 | Element::F16 | Element::F32)
}

pub(crate) fn matrix_product(rows: u64, columns: u64) -> bool {
    rows > 1 && columns > 1
}

/// Whether the dimensions of the operands of `dot`, of ranks `a` and `b`, are in the order the kernels for products read
/// them: each operand its batch, then `(rows, contract)` or `(contract, rows)` (K-major A supported on batched dots),
/// and `(columns, contract)` or `(contract, columns)`. Returns `(a_km, b_kn)`.
pub(crate) fn kernel_order(dot: &Dot, a: usize, b: usize) -> Option<(bool, bool)> {
    let (rows, columns) = dot.free(a, b);
    let (a_batch, b_batch): (Vec<usize>, Vec<usize>) = dot.batch.iter().copied().unzip();
    let (over, by): (Vec<usize>, Vec<usize>) = dot.contract.iter().copied().unzip();
    let order = |parts: &[&[usize]]| parts.concat().into_iter().enumerate().all(|(nth, dim)| nth == dim);
    let a_mk = order(&[&a_batch, &rows, &over]);
    let a_km = !dot.batch.is_empty() && order(&[&a_batch, &over, &rows]);
    let b_nk = order(&[&b_batch, &columns, &by]);
    let b_kn = order(&[&b_batch, &by, &columns]);
    ((a_mk || a_km) && (b_nk || b_kn)).then_some((a_km, b_kn))
}

/// Whether `dot` is an unbatched K-major `[K, M] × [K, N]` contraction that `composed.rs`
/// promotes directly to 1-group `Grouped::Weight` (`rime.grouped_tgmm`) without transposing `A`.
pub(crate) fn unbatched_k_major_dot(dot: &Dot, a: &Shape, b: &Shape) -> bool {
    if !dot.batch.is_empty() {
        return false;
    }
    let (rows, columns) = dot.free(a.dims.len(), b.dims.len());
    let (over, by): (Vec<usize>, Vec<usize>) = dot.contract.iter().copied().unzip();
    let a_order = [&over[..], &rows].concat();
    let b_order = [&by[..], &columns].concat();
    !matches!(Op::transpose(a_order, &a.dims), Op::Transpose { .. })
        && !matches!(Op::transpose(b_order, &b.dims), Op::Transpose { .. })
}

/// Whether `dot` on `(a, b) -> to` maps directly to a tensor-core kernel (`rime.gemm`,
/// `rime.batched_gemm`, `rime.syrk`, or 1-group `rime.grouped_tgmm`) without materializing
/// operand transposes.
pub(crate) fn direct_dot_order(
    dot: &Dot,
    a_val: Value,
    b_val: Value,
    a: &Shape,
    b: &Shape,
    to: &Shape,
) -> bool {
    on_tensor_cores(dot, a, b, to)
        && (kernel_order(dot, a.dims.len(), b.dims.len()).is_some()
            || symmetric_dot_layout(dot, a_val, b_val, a.dims.len()).is_some()
            || unbatched_k_major_dot(dot, a, b))
}

/// The matrices that product `dot` of `a` and `b` into `to` is of, where tensor cores compute it and its operands are in
/// the order their kernels read them, as the operands and the result, each with its batch first where it has one; and
/// `(a_km, b_kn)` indicating whether A is `[..., K, M]` and/or B is `[..., K, N]`.
fn matrices(dot: &Dot, a: &Shape, b: &Shape, to: &Shape) -> Option<([Shape; 3], bool, bool)> {
    let (a_km, b_kn) = kernel_order(dot, a.dims.len(), b.dims.len()).filter(|_| on_tensor_cores(dot, a, b, to))?;
    let (rows, columns) = dot.free(a.dims.len(), b.dims.len());
    let firsts = |pairs: &[(usize, usize)]| -> Vec<usize> { pairs.iter().map(|pair| pair.0).collect() };
    let (a_batch, over) = (firsts(&dot.batch), firsts(&dot.contract));
    let size = |shape: &Shape, dims: &[usize]| -> u64 { dims.iter().map(|dim| shape.dims[*dim]).product() };
    let (batch, m, n, k) = (size(a, &a_batch), size(a, &rows), size(b, &columns), size(a, &over));
    let matrix = |element: Element, [first, second]: [u64; 2]| {
        let dims = if dot.batch.is_empty() { vec![first, second] } else { vec![batch, first, second] };
        Shape { element, dims }
    };
    let first = matrix(a.element, if a_km { [k, m] } else { [m, k] });
    let second = matrix(b.element, if b_kn { [k, n] } else { [n, k] });
    Some(([first, second, matrix(to.element, [m, n])], a_km, b_kn))
}

/// A contraction whose layer can be read directly from an input bank.
pub(crate) fn product(op: &Op) -> bool {
    match op {
        Op::Dot(_) | Op::Grouped(_) => true,
        Op::Composite(c) => is_stage4_gemm_composite(&c.name) || is_stage4_gemm_ext_composite(&c.name),
        _ => false,
    }
}

/// Whether `op` carries matrix, attention, recurrence, or indexer FLOPs whose provenance governs
/// `model_flops` when a fused region absorbs casts or epilogues around it.
/// Exhaustive over [`CompositeFamily`] so new Stage 4 families cannot be silently missed.
pub(crate) fn is_work_op(op: &Op) -> bool {
    match op {
        Op::Dot(_) | Op::Grouped(_) => true,
        Op::Composite(c) => {
            if matches!(
                c.name.as_str(),
                COMPOSITE_SPLITK_GEMV_MERGE | COMPOSITE_LINEAR_CE_MERGE | COMPOSITE_ATTENTION_DECODE_MERGE
            ) {
                return false;
            }
            schema_for(&c.name).is_some_and(|s| match s.family {
                CompositeFamily::Gemm
                | CompositeFamily::GemmExt
                | CompositeFamily::AttentionPrefill
                | CompositeFamily::AttentionDecodeQsa
                | CompositeFamily::RecurrenceStep
                | CompositeFamily::IndexerScores
                | CompositeFamily::TiledFused => true,
                CompositeFamily::Rows
                | CompositeFamily::Reduction
                | CompositeFamily::ChannelWalk
                | CompositeFamily::BitPacking => false,
            })
        }
        _ => false,
    }
}

/// Whether a tensor-core `Op::Dot` is a symmetric self-contraction (`a == b`, same batch and
/// contracting axes in matching order) in canonical `mk` (`A @ A^T`) or `km` (`A^T @ A`) layout.
/// Returns `Some(a_km)`.
pub(crate) fn symmetric_dot_layout(dot: &Dot, a: Value, b: Value, rank: usize) -> Option<bool> {
    if a != b
        || !dot.batch.iter().all(|&(i, j)| i == j)
        || !dot.contract.iter().all(|&(i, j)| i == j)
    {
        return None;
    }
    let (rows, _) = dot.free(rank, rank);
    let batch: Vec<usize> = dot.batch.iter().map(|&(i, _)| i).collect();
    let over: Vec<usize> = dot.contract.iter().map(|&(i, _)| i).collect();
    let order = |parts: &[&[usize]]| parts.concat().into_iter().enumerate().all(|(nth, dim)| nth == dim);
    if order(&[&batch, &rows, &over]) {
        Some(false)
    } else if order(&[&batch, &over, &rows]) {
        Some(true)
    } else {
        None
    }
}

/// Builds a `rime.syrk` [`Wanted`] for a symmetric tensor-core `Op::Dot` (`A @ A^T` or `A^T @ A`,
/// 2D or 3D batched).
fn syrk_wanted(program: &Program, node: &Node) -> Option<Wanted> {
    let (Op::Dot(dot), &[a_val, b_val], &[to_val]) = (&node.op, &node.operands[..], &node.results[..]) else {
        return None;
    };
    let (a, b, to) = (&program.values[a_val], &program.values[b_val], &program.values[to_val]);
    let a_km = symmetric_dot_layout(dot, a_val, b_val, a.dims.len())
        .filter(|_| on_tensor_cores(dot, a, b, to))?;
    let (rows, _) = dot.free(a.dims.len(), b.dims.len());
    let batch_dims: Vec<usize> = dot.batch.iter().map(|&(i, _)| i).collect();
    let over_dims: Vec<usize> = dot.contract.iter().map(|&(i, _)| i).collect();
    let prod = |dims: &[usize]| -> u64 { dims.iter().map(|&d| a.dims[d]).product() };
    let (batch, m, k) = (prod(&batch_dims), prod(&rows), prod(&over_dims));
    let (in_dims, out_dims) = if dot.batch.is_empty() {
        (if a_km { vec![k, m] } else { vec![m, k] }, vec![m, m])
    } else {
        (if a_km { vec![batch, k, m] } else { vec![batch, m, k] }, vec![batch, m, m])
    };
    let attrs = if a_km {
        vec![("a_layout".to_owned(), AttrValue::Str("km".into()))]
    } else {
        Vec::new()
    };
    Some(Wanted {
        name: COMPOSITE_SYRK.into(),
        version: COMPOSITE_VERSION,
        attrs,
        operands: vec![Shape { element: a.element, dims: in_dims }],
        results: vec![Shape { element: to.element, dims: out_dims }],
    })
}

/// Whether an unbatched `Op::Dot` routed to `rime.syrk` is L2-resident and under-occupied so it
/// should stay folded in `rime_loops`, using the admitted launch tile directly from `rime-ptx`.
fn syrk_dot_folded(
    request: &RegionPlanRequest,
    launch: rime_ptx::codegen::gemm::GemmLaunchPlan,
) -> bool {
    let ([a], [out]) = (&request.operands[..], &request.results[..]) else {
        return false;
    };
    if a.dims.len() != 2 || out.dims.len() != 2 {
        return false;
    }
    let Some(target_sm) = request.target.to_target_sm() else {
        return false;
    };
    let m = out.dims[0];
    let k = if a.dims[0] == m { a.dims[1] } else { a.dims[0] };
    let tiles = m.div_ceil(u64::from(launch.tile_m));
    let blocks = tiles.saturating_mul(tiles + 1) / 2;
    let products = u128::from(m) * u128::from(m) * u128::from(k);
    let rereads = u64::try_from(products * (a.dtype.byte_width() as u128) * 2).unwrap_or(u64::MAX);
    let work = GemmWork { blocks, processors: request.target.sm_count, rereads, target_sm };
    folded(&work, request)
}

/// The composite that `node` is, or that computes the same.
fn wanted(program: &Program, node: &Node) -> Option<Wanted> {
    let shapes = |values: &[Value]| values.iter().map(|value| program.values[*value].clone()).collect::<Vec<_>>();
    let (operands, results) = (|| shapes(&node.operands), || shapes(&node.results));
    match &node.op {
        Op::Grouped(kind) => {
            let (name, layout) = kind.composite();
            let attrs = layout.map(|l| ("b_layout".into(), AttrValue::Str(l.into()))).into_iter().collect();
            Some(Wanted { name: name.into(), version: COMPOSITE_VERSION, attrs, operands: operands(), results: results() })
        }
        Op::Composite(Composite { name, version, attrs, .. }) => {
            let attrs = attrs.iter().map(|(name, value)| (name.clone(), crate::fusion::attr(value))).collect();
            Some(Wanted { name: name.clone(), version: *version, attrs, operands: operands(), results: results() })
        }
        Op::Dot(dot) => {
            let (operands, results) = (operands(), results());
            let ([a, b], [to]) = (&operands[..], &results[..]) else {
                return None;
            };
            let ([a, b, to], a_km, b_kn) = matrices(dot, a, b, to)?;
            let b_layout = AttrValue::Str(if b_kn { "kn" } else { "nk" }.into());
            let (name, attrs) = if dot.batch.is_empty() {
                (COMPOSITE_STAGE4_GEMM, vec![("b_layout".to_owned(), b_layout)])
            } else {
                let mut attrs = Vec::new();
                if a_km {
                    attrs.push(("a_layout".to_owned(), AttrValue::Str("km".into())));
                }
                if b_kn {
                    attrs.push(("b_layout".to_owned(), b_layout));
                }
                (COMPOSITE_BATCHED_GEMM, attrs)
            };
            Some(Wanted { name: name.into(), version: 1, attrs, operands: vec![a, b], results: vec![to] })
        }
        _ => None,
    }
}

/// Has a product of `name`, one of the composites that may sum its depth in parts each adding into the output as it ends
/// ([`SUMMED_IN_PARTS`]), sum it in one, as runs that are to agree to the bit need; refuses one that asks for more.
fn in_one_part(name: &str, attrs: &mut Vec<(String, AttrValue)>) -> Result<(), Error> {
    let at = attrs.iter().position(|(attr, _)| attr == "requested_splits");
    let asked = match at.map(|at| &attrs[at].1) {
        None => Some(0),
        Some(AttrValue::I64(asked)) => u32::try_from(*asked).ok(),
        Some(_) => None,
    };
    let asked = asked.ok_or_else(|| Error::invalid(format!("{name}: requested_splits of {:?}", at.map(|at| &attrs[at].1))))?;
    let Some(one) = deterministic_splits(asked) else {
        let why = format!("{name} asks to sum its depth in {asked} parts, which cannot agree from run to run");
        return Err(Error::invalid(format!("{why}, where XLA's debug options ask that runs agree (deterministic ops)")));
    };
    let one = ("requested_splits".to_owned(), AttrValue::I64(i64::from(one)));
    match at {
        Some(at) => attrs[at] = one,
        None => attrs.push(one),
    }
    Ok(())
}

/// Builds the `RegionPlanRequest` for `wanted` on `target`, enforcing single-part accumulation when
/// `deterministic` is requested. Returns `Ok(Err(why))` if any operand or result element type has
/// no kernel wire dtype, and `Err` for invalid deterministic split requests.
fn plan_request(
    Wanted { name, version, mut attrs, operands, results }: Wanted,
    (target, deterministic): (&DeviceTarget, bool),
) -> Result<Result<RegionPlanRequest, String>, Error> {
    if deterministic {
        if matches!(
            name.as_str(),
            COMPOSITE_STAGE4_GEMM | COMPOSITE_BATCHED_GEMM | COMPOSITE_TILED_FUSED
        ) {
            if let Some(at) = attrs.iter().position(|(attr, _)| attr == "deterministic") {
                match &attrs[at].1 {
                    AttrValue::Bool(_) => attrs[at].1 = AttrValue::Bool(true),
                    bad => {
                        return Err(Error::invalid(format!("{name}: deterministic of {bad:?}")));
                    }
                }
            } else {
                attrs.push(("deterministic".to_owned(), AttrValue::Bool(true)));
            }
        } else if SUMMED_IN_PARTS.contains(&name.as_str()) {
            in_one_part(&name, &mut attrs)?;
        }
    }
    let (Some(operands), Some(results)) = (tensors(operands.iter()), tensors(results.iter())) else {
        return Ok(Err(format!("{name}, of types no kernel takes")));
    };
    Ok(Ok(RegionPlanRequest {
        composite_name: name,
        composite_version: version,
        target: *target,
        operands,
        results,
        attrs,
        has_inplace_accumulator: false,
    }))
}

/// Whether an unbatched `[K, M] × [K, N]` contraction (`A^T @ B`) can run directly as a 1-group
/// `rime.grouped_tgmm` kernel on `device` without transposing either operand, excluding tiny
/// L2-resident products that [`folded`] keeps in `rime_loops`. Propagates real planner/emission
/// errors (`Err`), while returning `Ok(false)` for ordinary declines or layout incompatibility.
pub(crate) fn admits_single_group_tgmm(
    device: &DeviceTarget,
    deterministic: bool,
    [k, m, n]: [u64; 3],
    [input, output]: [Element; 2],
) -> Result<bool, Error> {
    if i32::try_from(k).is_err() || u32::try_from(m).is_err() || u32::try_from(n).is_err() {
        return Ok(false);
    }
    let wanted = Wanted {
        name: COMPOSITE_GROUPED_TGMM.to_owned(),
        version: COMPOSITE_VERSION,
        attrs: Vec::new(),
        operands: vec![
            Shape { element: input, dims: vec![k, m] },
            Shape { element: input, dims: vec![k, n] },
            Shape { element: Element::S32, dims: vec![2] },
        ],
        results: vec![Shape { element: output, dims: vec![1, m, n] }],
    };
    let Ok(request) = plan_request(wanted, (device, deterministic))? else {
        return Ok(false);
    };
    let admitted = plan_region_standalone_with_output_dims(&request)
        .map_err(|why| Error::invalid(why.to_string()))?;
    let PlanOutcome::Accepted(plan) = admitted.outcome else {
        return Ok(false);
    };
    if !stored_by_rows(&plan) {
        return Ok(false);
    }
    if let Some(tile) = admitted.gemm_launch {
        let mut product = Stage4GemmPlan::decode(&plan.backend_config)
            .map_err(|why| Error::internal(format!("{COMPOSITE_GROUPED_TGMM}: {why}")))?;
        // TGMM stores `(depth, output_rows, output_cols)` in `(req.m, req.n, req.k)`.
        (product.req.m, product.req.n, product.req.k) = (product.req.n, product.req.k, product.req.m);
        if folded(&product.dense_work(tile), &request) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Builds a transient narrowed GEMM/GMM/TGMM/Dot `Node` replacing its `f32` output with `narrow`
/// (`bf16`/`f16`) when the operation has plain non-accumulating epilogue attributes.
pub(crate) fn narrowed_composite_node(program: &Program, node: &Node, narrow: Value) -> Option<Node> {
    let &[out] = &node.results[..] else { return None };
    if program.values[out].element != Element::F32 {
        return None;
    }
    let dst_name = match program.values[narrow].element {
        Element::Bf16 => "bf16",
        Element::F16 => "f16",
        _ => return None,
    };
    let op = match &node.op {
        Op::Dot(_) | Op::Grouped(_) => node.op.clone(),
        Op::Composite(comp) => {
            if !matches!(
                comp.name.as_str(),
                COMPOSITE_GROUPED_TGMM
                    | COMPOSITE_STAGE4_GEMM
                    | COMPOSITE_GROUPED_GMM
                    | COMPOSITE_BATCHED_GEMM
                    | COMPOSITE_SYRK
            ) {
                return None;
            }
            let mut has_output_dtype = false;
            let mut attrs = Vec::with_capacity(comp.attrs.len() + 1);
            for (k, v) in &comp.attrs {
                match (k.as_str(), v) {
                    ("accumulate" | "inplace", Setting::Bool(true)) => return None,
                    ("hook", _) => return None,
                    ("epilogue", Setting::Text(ep)) if ep == "plain" => {
                        attrs.push((k.clone(), v.clone()));
                    }
                    ("epilogue", _) => return None,
                    ("output_dtype", Setting::Text(dt)) if dt == "f32" || dt == "float32" => {
                        has_output_dtype = true;
                        attrs.push((k.clone(), Setting::Text(dst_name.to_owned())));
                    }
                    ("output_dtype", _) => return None,
                    _ => attrs.push((k.clone(), v.clone())),
                }
            }
            if !has_output_dtype {
                attrs.push(("output_dtype".to_owned(), Setting::Text(dst_name.to_owned())));
            }
            Op::Composite(Composite { attrs, ..comp.clone() })
        }
        _ => return None,
    };
    Some(Node {
        op,
        operands: node.operands.clone(),
        results: vec![narrow],
        captures: node.captures.clone(),
    })
}

/// Whether `plan` keeps every tensor stored by rows, as they are here.
pub(crate) fn stored_by_rows(plan: &RegionPlanResponse) -> bool {
    plan.operand_layouts.iter().chain(&plan.result_layouts).all(|layout| *layout == row_major(layout.len()))
}

/// Whether loops that fold each result of a product over the device compute it faster than its kernel, which does
/// `work`: where the kernel's blocks leave processors of the device idle, and what the loops read again, each operand's
/// element once for each result of its row or column, stays in the device's L2, so that no more of it comes from the
/// device's memory than the kernel reads.
fn folded(work: &GemmWork, request: &RegionPlanRequest) -> bool {
    // For a matrix-vector product the matrix streams exactly once, however much larger than L2.
    // Treat a plain dense composite like the bare dot in its definition. Preserve a requested launch
    // configuration and composite epilogues, which have their own kernels.
    let plain = request.attrs.iter().all(|(name, value)| match name.as_str() {
        "a_layout" | "b_layout" => true,
        // Product recognition spells these two defaults out even on a
        // bare dot. Explicit changes to either stay with its kernel.
        "accurate" | "explicit" => matches!(value, AttrValue::Bool(false)),
        "persistent" => matches!(value, AttrValue::Bool(true)),
        "requested_splits" => matches!(value, AttrValue::I64(0 | 1)),
        _ => false,
    });
    let vector = matches!((&request.operands[..], &request.results[..]), ([_, _], [out])
        if out.dims.split_last().is_some_and(|(&columns, rows)| !matrix_product(rows.iter().product(), columns)));
    plain && (vector || (work.blocks < u64::from(work.processors) && work.rereads <= request.target.l2_bytes))
}

/// What Rime has for an operation.
#[derive(Clone, Debug)]
pub(crate) enum Found {
    Kernel(Arc<Kernel>),
    /// No kernel, and why, where the operation is one Rime has kernels for.
    Nothing(Option<String>),
    /// No kernel, as its definition in loops computes it faster: a product of one block's work, which they fold over
    /// the device.
    Loops,
}

impl Kernel {
    /// Bytes initialized by clears for an operation's write position.
    /// Scratch slots follow all the results, including for a sequence
    /// whose first launch has no results of its own.
    pub(crate) fn cleared_bytes(&self, index: usize, writes: usize, bytes: usize) -> usize {
        let results = writes - self.scratch.len();
        if index < results {
            self.launches.iter().flat_map(Launch::cleared_results).filter(|&i| i == index).count() * bytes
        } else {
            self.launches.iter().flat_map(|l| &l.zeroed_scratch)
                .filter(|z| z.scratch_index as usize == index - results)
                .map(|z| z.size_bytes as usize).sum()
        }
    }

    pub(crate) fn repeatable(&self) -> bool {
        self.launches.iter().all(|launch| launch.code.repeatable)
    }

    /// The kernel for `plain` on `target`.
    pub(crate) fn for_plain(plain: &Plain, device: &DeviceTarget, target: &LoopTarget) -> Result<Self, Error> {
        let (name, code, updates) = match plain {
            Plain::Loops(loops) => ("loops", target.loops(loops), loops.in_place.clone()),
            Plain::GatedLoops(loops, linear) => {
                let facts = rime_xla::loops::facts(device).map_err(|why| Error::internal(why.to_string()))?;
                let launch = LoopsLaunch {
                    dynamic_work: Some(match linear {
                        Some(gate) => DynamicWorkGate::Linear(*gate),
                        None => DynamicWorkGate::Word,
                    }),
                    logical_prefix: true,
                    uses_pdl: rime_ptx::codegen::abi::target_supports_pdl(facts.target_sm),
                };
                let kernel = rime_ptx::codegen::loops::emit_planned_with_launch(
                    loops,
                    facts,
                    target.parallelism(),
                    launch,
                )
                .map_err(|why| match why {
                    rime_ptx::codegen::certify::EmitError::Plan(
                        why @ (rime_xla::loops::LoopsError::TooLarge | rime_xla::loops::LoopsError::Target(_)),
                    ) => Error::unimplemented(format!("{why:?}")),
                    other => Error::internal(format!("{plain:?}: {other:?}")),
                })?;
                let mut args: Vec<BufferContract> =
                    loops.inputs.iter().map(rime_xla::loops::Buffer::contract).collect();
                args.push(BufferContract {
                    dtype: rime_ptx::codegen::tma::BufferDType::U32,
                    rank: 1,
                    dims: [1, 0, 0, 0, 0],
                });
                let rets: Vec<BufferContract> =
                    loops.outputs.iter().map(rime_xla::loops::Buffer::contract).collect();
                let emitted = EmittedKernel {
                    kernel,
                    operands: (0..args.len() as u32).collect(),
                    results: (0..rets.len() as u32).collect(),
                    args,
                    rets,
                    scalars: Vec::new(),
                    scratch: Vec::new(),
                    zeroed_scratch: Vec::new(),
                };
                ("loops", Ok(emitted), loops.in_place.clone())
            }
            Plain::Phases(phases) => ("loops", target.phases(phases), phases.in_place()),
            Plain::Sort(sort) => ("sort", target.sort(sort), Vec::new()),
        };
        let code = code.map_err(|why| match why {
            XlaError::UnsupportedLoops(_) => Error::unimplemented(why.to_string()),
            _ => Error::internal(format!("{plain:?}: {why}")),
        })?;
        let turns = match plain {
            Plain::Loops(loops) | Plain::GatedLoops(loops, _) => loops.turns(),
            Plain::Phases(phases) => phases.phases.iter().map(Loops::turns).sum(),
            Plain::Sort(_) => 0.0,
        };
        let fill_inputs = fill_inputs(plain, &updates);
        Ok(Self {
            name: name.into(),
            launches: vec![code.try_into()?],
            scratch: Vec::new(),
            products: 0.0,
            turns,
            cost: KernelCost::default(),
            updates,
            optional_updates: Vec::new(),
            fill_inputs,
            estimated_seconds: None,
        })
    }

    /// The kernel for `node` on `target`, where Rime has one, as `kernels` found it for the same request before; one that
    /// sums in one order where runs are to agree to the bit (`deterministic`).
    pub(crate) fn for_node(
        program: &Program,
        node: &Node,
        (target, deterministic): (&DeviceTarget, bool),
        kernels: &Kernels,
    ) -> Result<Found, Error> {
        Self::for_node_with(program, node, (target, deterministic), kernels, FoldHint::None)
    }

    /// Variant of [`Self::for_node`] carrying a [`FoldHint`] (such as `StridedRowNorm` for plain
    /// `rime.row_norm_fwd` on a sole-use strided slice) so Stage 4 still validates every attribute
    /// and launch override before allowing `Found::Loops`.
    pub(crate) fn for_node_with(
        program: &Program,
        node: &Node,
        (target, deterministic): (&DeviceTarget, bool),
        kernels: &Kernels,
        hint: FoldHint,
    ) -> Result<Found, Error> {
        if program.is_no_fusion(node) {
            return Ok(if matches!(node.op, Op::Grouped(_)) {
                Found::Nothing(Some("forced portable op (rime_no_fusion) has no portable grouped lowering".into()))
            } else {
                Found::Loops
            });
        }
        if let Some(syrk) = syrk_wanted(program, node)
            && let Ok(request) = plan_request(syrk, (target, deterministic))?
        {
            let key = request
                .encode()
                .map_err(|why| Error::invalid(format!("{}: {why}", request.composite_name)))?;
            match kernels.nodes.get_or_build(scoped((key, FoldHint::SyrkDot)), move || {
                Self::planned(request, FoldHint::SyrkDot)
            })? {
                found @ (Found::Kernel(_) | Found::Loops) => return Ok(found),
                Found::Nothing(_) => {}
            }
        }
        let Some(wanted) = wanted(program, node) else {
            return Ok(Found::Nothing(None));
        };
        let request = match plan_request(wanted, (target, deterministic))? {
            Ok(request) => request,
            Err(why) => return Ok(Found::Nothing(Some(why))),
        };
        let key = request.encode().map_err(|why| Error::invalid(format!("{}: {why}", request.composite_name)))?;
        kernels.nodes.get_or_build(scoped((key, hint)), move || Self::planned(request, hint))
    }

    /// Attempts to absorb a single-use `Convert(f32 -> bf16|f16)` directly into a plain `f32`-output
    /// GEMM/GMM/TGMM composite's epilogue, avoiding the wide `f32` store and standalone cast launch.
    /// Compares actual wide vs narrow plans (including `deterministic`, `folded`, and auto-split
    /// counts) cached per request pair, declining whenever narrowing would bypass `folded()` loops
    /// or alter split-K partitioning.
    pub(crate) fn for_narrowed_output(
        program: &Program,
        node: &Node,
        narrow: Value,
        (target, deterministic): (&DeviceTarget, bool),
        kernels: &Kernels,
    ) -> Result<Option<Arc<Kernel>>, Error> {
        if program.is_no_fusion(node) || program.no_fusion.contains(&narrow) {
            return Ok(None);
        }
        let Some(candidate) = narrowed_composite_node(program, node, narrow) else {
            return Ok(None);
        };
        let hint = if matches!(node.op, Op::Dot(_)) { FoldHint::SyrkDot } else { FoldHint::None };
        let pick_wanted = |n: &Node| syrk_wanted(program, n).or_else(|| wanted(program, n));
        let Some(wide_wanted) = pick_wanted(node) else {
            return Ok(None);
        };
        let Ok(wide_req) = plan_request(wide_wanted, (target, deterministic))? else {
            return Ok(None);
        };
        let Some(narrow_wanted) = pick_wanted(&candidate) else {
            return Ok(None);
        };
        let Ok(narrow_req) = plan_request(narrow_wanted, (target, deterministic))? else {
            return Ok(None);
        };
        let wide_key = wide_req
            .encode()
            .map_err(|why| Error::invalid(format!("{}: {why}", wide_req.composite_name)))?;
        let narrow_key = narrow_req
            .encode()
            .map_err(|why| Error::invalid(format!("{}: {why}", narrow_req.composite_name)))?;
        let target_copy = *target;
        let eligible = kernels.narrowed.get_or_build(scoped((wide_key, narrow_key, deterministic)), move || {
            let wide_admitted = plan_region_standalone_with_output_dims(&wide_req)
                .map_err(|why| Error::invalid(why.to_string()))?;
            let PlanOutcome::Accepted(wide_plan) = &wide_admitted.outcome else {
                return Ok(false);
            };
            if !stored_by_rows(wide_plan)
                || Self::is_folded(&wide_req, wide_admitted.gemm_launch, wide_plan, hint)?
            {
                return Ok(false);
            }
            let narrow_admitted = plan_region_standalone_with_output_dims(&narrow_req)
                .map_err(|why| Error::invalid(why.to_string()))?;
            let PlanOutcome::Accepted(narrow_plan) = &narrow_admitted.outcome else {
                return Ok(false);
            };
            if !stored_by_rows(narrow_plan)
                || Self::is_folded(&narrow_req, narrow_admitted.gemm_launch, narrow_plan, hint)?
            {
                return Ok(false);
            }
            let wide_splits = wide_admitted.splits.unwrap_or(1);
            let narrow_splits = narrow_admitted.splits.unwrap_or(1);
            let same_partition = narrow_splits == wide_splits
                && (wide_splits <= 1
                    || wide_admitted.gemm_launch.map(|l| l.tile_k)
                        == narrow_admitted.gemm_launch.map(|l| l.tile_k));
            if same_partition {
                return Ok(true);
            }
            // Under deterministic runs or explicit `requested_splits > 1`, preserve the exact split
            // partition. Under auto non-deterministic planning (e.g. single-group `rime.grouped_tgmm`
            // where `f32` auto-splits atomically while `bf16` writes directly in 1 split), admit
            // direct narrowing when CM02 proves the narrow launch beats `wide + standalone cast`.
            let explicit_split = wide_req
                .attrs
                .iter()
                .any(|(k, v)| k == "requested_splits" && matches!(v, AttrValue::I64(n) if *n > 1));
            if deterministic || explicit_split {
                return Ok(false);
            }
            let (Some(wide_s), Some(narrow_s)) = (
                wide_admitted
                    .gemm_seconds()
                    .map_err(|why| Error::invalid(why.to_string()))?,
                narrow_admitted
                    .gemm_seconds()
                    .map_err(|why| Error::invalid(why.to_string()))?,
            ) else {
                return Ok(false);
            };
            let Some(sm) = target_copy.to_target_sm() else {
                return Ok(false);
            };
            let Ok(facts) = rime_xla::device_facts(sm, target_copy.smem_per_block_optin, target_copy.sm_count) else {
                return Ok(false);
            };
            let Some(out_elems) = narrow_req
                .results
                .first()
                .and_then(|r| r.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)))
            else {
                return Ok(false);
            };
            let cast_bytes = out_elems.saturating_mul(6); // read f32 (4B) + write bf16/f16 (2B)
            let cast_s = rime_fusion::saved_kernel_dram_seconds(facts, cast_bytes, 1);
            Ok(narrow_s < wide_s + cast_s)
        })?;
        if !eligible {
            return Ok(None);
        }
        match Self::for_node(program, &candidate, (target, deterministic), kernels)? {
            Found::Kernel(kernel) => Ok(Some(kernel)),
            Found::Nothing(_) | Found::Loops => Ok(None),
        }
    }

    fn is_folded(
        request: &RegionPlanRequest,
        gemm_launch: Option<rime_ptx::codegen::gemm::GemmLaunchPlan>,
        plan: &RegionPlanResponse,
        hint: FoldHint,
    ) -> Result<bool, Error> {
        if hint == FoldHint::StridedRowNorm && request.composite_name == COMPOSITE_ROW_NORM_FWD {
            let (decoded, _, _) = Stage4RowsPlan::decode(&plan.backend_config)
                .map_err(|why| Error::internal(format!("{}: {why}", request.composite_name)))?;
            let Stage4RowsPlan::RowNorm { spec, backward: false, opts, .. } = decoded else {
                return Ok(false);
            };
            let explicit_threads = request
                .attrs
                .iter()
                .any(|(k, v)| k == "threads_per_block" && !matches!(v, AttrValue::I64(0)));
            return Ok(spec.kind == RowNormKind::RmsNorm
                && spec.residual == ResidualMode::None
                && spec.gate_form == GateForm::None
                && spec.epilogue == RowNormEpilogue::Plain
                && !spec.has_bias
                && !spec.accurate
                && !spec.uses_pdl
                && !explicit_threads
                && spec.weight_period <= 1
                && !opts.has_total
                && !opts.stat_is_inv
                && opts.epilogue_hook.is_none()
                && opts.cotangent.is_none());
        }
        let Some(tile) = gemm_launch else {
            return Ok(false);
        };
        if request.composite_name == COMPOSITE_STAGE4_GEMM {
            let product = Stage4GemmPlan::decode(&plan.backend_config)
                .map_err(|why| Error::internal(format!("{}: {why}", request.composite_name)))?;
            return Ok(folded(&product.dense_work(tile), request));
        }
        if hint == FoldHint::SyrkDot && request.composite_name == COMPOSITE_SYRK {
            return Ok(syrk_dot_folded(request, tile));
        }
        Ok(false)
    }

    /// The kernel that `request` is planned and compiled into, or why there is none.
    fn planned(request: RegionPlanRequest, hint: FoldHint) -> Result<Found, Error> {
        let name = request.composite_name.clone();
        let because = |why: &str| Ok(Found::Nothing(Some(format!("{name}, {why}"))));
        let admitted = plan_region_standalone_with_output_dims(&request)
            .map_err(|why| Error::invalid(why.to_string()))?;
        let estimated_seconds = admitted
            .plan_seconds()
            .map_err(|why| Error::internal(format!("{name}: {why}")))?
            .filter(|s| s.is_finite() && *s > 0.0);
        let gemm_launch = admitted.gemm_launch;
        let plan = match admitted.outcome {
            PlanOutcome::Accepted(plan) => plan,
            PlanOutcome::Declined(why) | PlanOutcome::Reference(why) => return because(&why),
        };
        if !stored_by_rows(&plan) {
            return because("not stored by rows");
        }
        if Self::is_folded(&request, gemm_launch, &plan, hint)? {
            return Ok(Found::Loops);
        }
        let RegionPlanRequest { operands, results, target, .. } = request;
        let output_aliases = plan.output_aliases;
        let request = CompileKernelRequest {
            backend_config: plan.backend_config,
            target,
            operands,
            results,
            output_aliases,
            // The driver assembles kernels for the device it finds.
            ptxas_path: None,
            scratch_dir: None,
        };
        let compiled = compile_kernel_with_abi(&request).map_err(|why| Error::internal(format!("{name}: {why}")))?;
        let mut updates = Vec::new();
        let mut optional_updates = Vec::new();
        for (result, source, required) in compiled.updates(&request.output_aliases) {
            let list = if required { &mut updates } else { &mut optional_updates };
            list.push((result, source));
        }
        let (products, turns, cost) =
            work_of(&name, &request.backend_config, &request.operands, &compiled.response.launches)
                .map_err(|why| Error::internal(format!("{name}: {why}")))?;
        let scratch = compiled.response.scratch_buffers.iter().map(|buffer| buffer.size_bytes).collect();
        let launches = compiled.emitted.into_iter().map(Launch::try_from).collect::<Result<_, _>>()?;
        Ok(Found::Kernel(Arc::new(Self {
            name,
            launches,
            scratch,
            products,
            turns,
            cost,
            updates,
            optional_updates,
            fill_inputs: Vec::new(),
            estimated_seconds,
        })))
    }
}

/// A write-only destination is neither loaded nor used by a combining
/// store. For a fused sequence, follow the destination through successive
/// phases sharing its storage.
fn fill_inputs(plain: &Plain, updates: &[(usize, usize)]) -> Vec<usize> {
    if updates.is_empty() { return Vec::new(); }
    let loads = |loops: &Loops, index| loops.parts.iter().flat_map(|p| &p.nodes)
        .any(|node| matches!(node, rime_xla::loops::Node::Load { input, .. } if *input == index));
    let combines = |loops: &Loops, index| loops.parts.iter().flat_map(|p| &p.stores)
        .any(|store| store.output == index && store.by.is_some());
    let slots = match plain {
        Plain::Phases(phases) => phases.slots(),
        _ => Vec::new(),
    };
    updates.iter().filter_map(|&(out, input)| {
        let read = match plain {
            Plain::Loops(loops) | Plain::GatedLoops(loops, _) => loads(loops, input) || combines(loops, out),
            Plain::Phases(phases) => {
                let (start, index) = phases.given(input)?;
                loads(&phases.phases[start], index) || phases.phases.iter().enumerate().skip(start).any(|(i, loops)| {
                    let read = phases.bound[i].iter().enumerate().any(|(j, from)| {
                        from.is_some_and(|(p, r)| slots[p][r] == out && loads(loops, j))
                    });
                    read || slots[i].iter().enumerate().any(|(j, &id)| id == out && combines(loops, j))
                })
            }
            Plain::Sort(_) => return None,
        };
        (!read).then_some(input)
    }).collect()
}

/// Logical multiply-adds on tensor cores and on CUDA cores (for overlap scheduling), plus exact
/// per-launch FLOP accounting (`KernelCost`). A tile's padding is not part of a logical product.
/// Exhaustive over [`CompositeFamily`] so every registered Stage 4 family has explicit accounting.
fn work_of(
    name: &str, config: &[u8], operands: &[TensorDesc], launches: &[KernelLaunchSpec],
) -> Result<(f64, f64, KernelCost), XlaError> {
    let (config, _) = rime_xla::compile::plan_config(config)?;
    if config.starts_with(MAGIC_STAGE4_FAMILIES_PLAN) {
        return Ok(family_work(Stage4FamilyPlan::decode(config)?, operands));
    }
    if config.starts_with(MAGIC_STAGE4_ROWS_PLAN) {
        return Ok((0.0, 0.0, KernelCost::default()));
    }
    if matches!(name, COMPOSITE_SPLITK_GEMV_MERGE | COMPOSITE_LINEAR_CE_MERGE) {
        let turns = operands.iter().map(|op| op.dims.iter().product::<u64>() as f64).sum();
        return Ok((0.0, turns, KernelCost::default()));
    }
    let Some(family) = schema_for(name).map(|s| s.family) else {
        return Ok((0.0, 0.0, KernelCost::unknown()));
    };
    let (products, cost) = match family {
        CompositeFamily::Rows | CompositeFamily::Reduction | CompositeFamily::ChannelWalk | CompositeFamily::BitPacking => {
            return Ok((0.0, 0.0, KernelCost::default()));
        }
        CompositeFamily::AttentionPrefill => {
            return Ok((0.0, 0.0, KernelCost::unknown()));
        }
        // The plan restores packed depths and pre-gate widths. In both
        // grouped directions its rows already count every group's tokens.
        CompositeFamily::Gemm => {
            let plan = Stage4GemmPlan::decode(config)?;
            let req = plan.req;
            let products = f64::from(req.m) * f64::from(req.n) * f64::from(req.k);
            let flops = 2.0 * products;
            let offsets_idx = plan.grouped_offsets_arg_index();
            let grouped = offsets_idx.is_some();
            let exact_group = offsets_idx
                .filter(|_| req.groups == 1)
                .map(|idx| (u32::from(idx), req.m));
            (
                products,
                KernelCost {
                    hardware_flops: flops,
                    model_flops: flops,
                    bounded: grouped,
                    exact_group,
                    unknown_work: false,
                    folded_provenance: None,
                },
            )
        }
        CompositeFamily::GemmExt => {
            let products = match Stage4GemmExtPlan::decode(config)?.kind {
                Stage4GemmExtKind::BatchedGemm { batch, m, n, k, .. } =>
                    f64::from(batch) * f64::from(m) * f64::from(n) * f64::from(k),
                Stage4GemmExtKind::Syrk { batch, m, k, .. } =>
                    f64::from(batch.unwrap_or(1)) * f64::from(m) * (f64::from(m) + 1.0) * f64::from(k) / 2.0,
                Stage4GemmExtKind::ChainedGemm { m, k, num_outputs, n_dims, .. } => {
                    let columns: f64 = n_dims[..usize::from(num_outputs)].iter().copied().map(f64::from).sum();
                    f64::from(m) * f64::from(k) * columns
                }
            };
            (products, KernelCost::exact(2.0 * products))
        }
        CompositeFamily::AttentionDecodeQsa => {
            let p = Stage4AttentionPlan::decode(config)?;
            let [b, h, q, n, d, v] = [p.batch, p.num_q_heads, p.seq_q, p.seq_kv, p.head_dim, p.value_dim].map(f64::from);
            let (turns, cost) = match p.kind {
                Attention::DecodeDirect | Attention::DecodeSplitKv => {
                    let macs = b * h * q * n * (d + v);
                    let flops = 2.0 * macs;
                    // Vector decode clamps runtime `kv_lens` and stops early, so static `seq_kv`
                    // is always an upper bound even without paging or spans.
                    (
                        macs,
                        KernelCost {
                            hardware_flops: flops,
                            model_flops: flops,
                            bounded: true,
                            exact_group: None,
                            unknown_work: false,
                            folded_provenance: None,
                        },
                    )
                }
                // The merge receives [B·H, Sq, splits, Dv].
                Attention::DecodeMerge => (b * q * v * f64::from(p.requested_splits), KernelCost::default()),
            };
            return Ok((0.0, turns, cost));
        }
        CompositeFamily::RecurrenceStep => {
            let p = Stage4RecurrencePlan::decode(config)?;
            // Zero is an omitted request. A packed table has a row per
            // chunk, including any padding needed between documents.
            let chunk = match p.requested_chunk_size {
                0 => RECURRENCE_CHUNK,
                size => size,
            };
            let [b, h, t, k, v, c] = [p.batch, p.num_heads, p.seq_len, p.key_dim, p.value_dim, chunk].map(f64::from);
            let state = k * v;
            let rows = b * h * if p.chunks == 0 { t } else { c * f64::from(p.chunks) };
            let delta = f64::from(u8::from(p.delta_rule));
            // A CTA owns a stripe of values. Only QK repeats with each
            // stripe, and a reverse walk reading the saved scores skips it.
            let grams = |axis: usize| {
                let stripes: f64 = launches.iter().map(|launch| f64::from(launch.grid_dims[axis])).sum();
                stripes * c * k
            };
            // Single launch work description: `(hw_macs_per_row, model_macs_per_row, bounded, on_tensor_cores)`.
            let (hw_work, model_work, bounded, tensor_cores) = match p.kind {
                Recurrence::DepthwiseConv1dFwd | Recurrence::DepthwiseConv1dBwd => {
                    let passes = if p.kind == Recurrence::DepthwiseConv1dFwd { 1.0 } else { 2.0 };
                    return Ok((0.0, passes * rows * v * f64::from(p.conv_width), KernelCost::default()));
                }
                Recurrence::RecurrentStep | Recurrence::RecurrentStepPool => {
                    // `step.rs:589` skips delta prediction `vhat = k @ H_{t-1}` when `!has_state_in`.
                    let delta_pred = f64::from(u8::from(p.delta_rule && p.has_state_in));
                    let w = state * (2.0 + delta_pred);
                    (w, w, p.has_active, false)
                }
                Recurrence::RecurrentStepStaged => {
                    let has_output = p.staged.is_none_or(|st| st.has_output);
                    let readout_after =
                        p.staged.is_some_and(|st| st.has_output && st.readout == StagedReadout::After);
                    let model_w = state * (1.0 + delta + f64::from(u8::from(has_output)));
                    // `step.rs:3378,3421` emits both `y0 += (q*dec)*h` and `y1 += q*wr` for `After` readout.
                    let hw_w = model_w + if readout_after { state } else { 0.0 };
                    let masked = p.has_active || p.staged.is_some_and(|st| st.has_active);
                    (hw_w, model_w, masked, false)
                }
                Recurrence::RecurrentBackward => {
                    // `step.rs:1595,1618` reconstructs `H_t` (`+1` state MAC) and `step.rs:1519`
                    // recomputes `vhat` under delta rule (`+delta` state MACs); charge recomputation
                    // only to hardware FLOPs and scheduler turns, keeping `model_flops` logical.
                    let has_decay = f64::from(u8::from(p.decay != DecayKind::None));
                    let model_w = state * (4.0 + 2.0 * delta + has_decay);
                    let recompute = state * (1.0 + delta);
                    (model_w + recompute, model_w, p.has_active, false)
                }
                // Per token, multiply by the state (K×V) or the chunk's
                // rows (C×K, C×V). The WY solve also contracts across C.
                // Recomputed QK across value stripes or without a score tape counts in hardware only.
                Recurrence::ChunkFwdWu => {
                    let w = c * (2.0 * k + v + c);
                    (w, w, false, true)
                }
                Recurrence::ChunkWuBwd => {
                    let w = 2.0 * c * (2.0 * k + v + c);
                    (w, w, false, true)
                }
                Recurrence::ChunkFwdH => {
                    let w = (1.0 + delta) * state;
                    (w, w, false, p.chunk_spec().uses_tensor_cores())
                }
                Recurrence::ChunkFwdO => {
                    if p.tapes_only {
                        (c * k, c * k, false, p.chunk_spec().uses_tensor_cores())
                    } else {
                        (state + c * v + grams(2), state + c * v + c * k, false, p.chunk_spec().uses_tensor_cores())
                    }
                }
                Recurrence::ChunkBwdDqDh => {
                    let spec = p.chunk_spec();
                    let low = f64::from(u8::from(spec.split_head_gate()));
                    let base = (2.0 + delta + low) * state + c * v;
                    let stripe_axis = usize::from(!spec.dq_dh_v_fastest());
                    let scores = if p.score_tape { 0.0 } else { grams(stripe_axis) };
                    (base + scores, base, false, spec.uses_tensor_cores())
                }
                Recurrence::ChunkBwdWyKey => {
                    let w = (2.0 + delta) * state + c * (2.0 * k + v);
                    (w, w, false, p.chunk_spec().uses_tensor_cores())
                }
            };
            let hw_macs = rows * hw_work;
            let cost = KernelCost {
                hardware_flops: 2.0 * hw_macs,
                model_flops: 2.0 * rows * model_work,
                bounded,
                exact_group: None,
                unknown_work: false,
                folded_provenance: None,
            };
            if !tensor_cores {
                return Ok((0.0, hw_macs, cost));
            }
            (hw_macs, cost)
        }
        CompositeFamily::IndexerScores => {
            let p = IndexerPlan::decode(config)?;
            let s = p.spec;
            let scored_keys = s.chunk.min(s.total_keys);
            let products = f64::from(s.rows)
                * f64::from(s.queries)
                * f64::from(s.heads)
                * f64::from(scored_keys)
                * f64::from(s.width);
            let flops = 2.0 * products;
            (
                products,
                KernelCost {
                    hardware_flops: flops,
                    model_flops: flops,
                    bounded: s.live.is_some() || s.offset.is_some() || s.paged.is_some(),
                    exact_group: None,
                    unknown_work: false,
                    folded_provenance: None,
                },
            )
        }
        CompositeFamily::TiledFused => {
            let p = Stage4TiledFusedPlan::decode(config)?;
            let (model_flops, hardware_flops) = tiled_fused_flops(&p)?;
            (
                hardware_flops * 0.5,
                KernelCost {
                    hardware_flops,
                    model_flops,
                    bounded: false,
                    exact_group: None,
                    unknown_work: false,
                    folded_provenance: None,
                },
            )
        }
    };
    Ok((products, 0.0, cost))
}

fn pairs(queries: f64, keys: f64, mask: AttentionMask) -> f64 {
    let causal = |q: f64| {
        let triangle = q.min(keys);
        triangle * (triangle + 1.0) / 2.0 + (q - triangle) * keys
    };
    match mask {
        AttentionMask::Full => queries * keys,
        AttentionMask::Causal => causal(queries),
        AttentionMask::SlidingWindow { window_size } => causal(queries) - causal((queries - f64::from(window_size)).max(0.0)),
    }
}

/// Unified prefill, decode on the forward kernel, and chunked recurrence.
/// The launch plan holds the tile choices. Its sequence lengths are ABI
/// parameters and come from the concrete operands of the planned call.
fn family_work(plan: Stage4FamilyPlan, operands: &[TensorDesc]) -> (f64, f64, KernelCost) {
    match plan {
        Stage4FamilyPlan::Reduction { .. } => (0.0, 0.0, KernelCost::default()),
        Stage4FamilyPlan::Attention { direction, surface, mask, head_dim, value_dim, .. } => {
            let q = &operands[0].dims;
            let tokens = q[1] as f64;
            let heads = q[0] as f64;
            let heads = match surface.layout {
                AttentionLayout::Bhsd => heads,
                AttentionLayout::Bshd => heads * q[2] as f64,
            };
            let (d, v) = (f64::from(head_dim), f64::from(value_dim));
            let keys = if let Some(pages) = surface.cache.and_then(|cache| cache.pages) {
                let spans = surface.spans.map_or(0, |s| 2 + 2 * usize::from(s.ids) + usize::from(s.bits));
                let table = 3 + usize::from(!surface.values_in_key) + spans;
                operands[table].dims[1] as f64 * f64::from(pages.size)
            } else {
                operands[1].dims[1] as f64
            };
            let scores = if surface.fill || surface.cache.is_some() {
                tokens * keys
            } else {
                pairs(tokens, keys, mask)
            };
            let grad = if surface.split_grads { 2.0 * v } else { v };
            let (per_head, hw_per_head, model_per_head) = match direction {
                AttentionDirection::Forward => {
                    let macs = scores * (d + v);
                    (macs, macs, macs)
                }
                _ if surface.delta && !surface.delta_products => (tokens * grad, 0.0, 0.0),
                _ if surface.delta => {
                    let macs = scores * (d + grad);
                    (macs, macs, 0.0)
                }
                AttentionDirection::BackwardDq => (scores * (2.0 * d + grad), scores * (2.0 * d + grad), scores * (d + grad)),
                AttentionDirection::BackwardDkvDq => {
                    let scores_and_dp = d + grad;
                    let dk_dv = if surface.dq_only { 0.0 } else { d + grad };
                    let walks_keys = !surface.dq_only || surface.bias_grads;
                    let again = if two_passes(&surface) && walks_keys { scores_and_dp } else { 0.0 };
                    let hw = scores * (scores_and_dp + d + dk_dv + again);
                    let model = scores * if surface.dq_only { d + grad } else { 2.0 * (d + grad) };
                    (hw, hw, model)
                }
            };
            let products = heads * per_head;
            let bounded = surface.spans.is_some() || surface.cache.is_some();
            let cost = KernelCost {
                hardware_flops: 2.0 * heads * hw_per_head,
                model_flops: 2.0 * heads * model_per_head,
                bounded,
                exact_group: None,
                unknown_work: false,
                folded_provenance: None,
            };
            (products, 0.0, cost)
        }
    }
}

#[test]
#[cfg(not(miri))]
fn admission_times_follow_the_planning_scope() {
    use rime_facts::{online_cal::{NodeSiliconProfile, SiliconProbeReading}, quote::PlanningContext};
    let kernels = Kernels::default();
    let mat = TensorDesc { dtype: Dtype::Bf16, dims: vec![2048, 2048], minor_to_major: vec![1, 0] };
    let req = RegionPlanRequest {
        composite_name: COMPOSITE_STAGE4_GEMM.into(), composite_version: 1,
        target: DeviceTarget {
            sm_major: 9, sm_minor: 0, arch_suffix: rime_xla::wire::ArchSuffix::Accelerated,
            sm_count: 132, clock_mhz: 1980, smem_per_block_optin: 232_448,
            l2_bytes: 64 * 1024 * 1024, driver_ptx_major: 8, driver_ptx_minor: 6,
        },
        operands: vec![mat.clone(), mat.clone()], results: vec![mat],
        attrs: vec![], has_inplace_accumulator: false,
    };
    let price = || kernels.admit_standalone(&req).unwrap().planned_seconds().unwrap();
    let offline = price();
    let gpu = NodeSiliconProfile::catalog("h100").unwrap();
    let measured = NodeSiliconProfile::from_probe(&SiliconProbeReading {
        sku: "h100".into(), sm_clock_mhz: gpu.spec_clock_mhz() * 0.75,
        dram_bytes_per_s: None, l2_bytes_per_s: None, tensor16_flops_per_s: None,
        launch_gap_seconds: Some(gpu.launch_gap_seconds() * 2.0),
    }).unwrap();
    let live = PlanningContext::new(measured, None).run(price);
    assert!(live > offline, "live {live}, offline {offline}");
    assert_eq!(price(), offline);
}

/// Even when the partial sums are in private scratch, a second
/// execution can see them in a different order before the finish.
#[test]
fn replay_keeps_unordered_products_at_their_first_execution() {
    let tensor = |dtype, dims: &[u64]| TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: row_major(dims.len()) };
    for output in [Dtype::F32, Dtype::Bf16] {
        let request = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: COMPOSITE_VERSION,
            target: DeviceTarget { sm_count: 148, sm_minor: 3, ..crate::fuse::tests::B200 },
            operands: vec![tensor(Dtype::Bf16, &[128, 4096]), tensor(Dtype::Bf16, &[128, 4096])],
            results: vec![tensor(output, &[128, 128])],
            attrs: vec![("requested_splits".into(), AttrValue::I64(4))],
            has_inplace_accumulator: false,
        };
        let Found::Kernel(kernel) = Kernel::planned(request, FoldHint::None).unwrap() else { panic!("requested split product was lost") };
        assert!(!kernel.repeatable());
    }
}

#[test]
fn work_counts_logical_products_across_layouts_and_implicit_tiles() {
    use rime_xla::schema::{
        COMPOSITE_ATTENTION, COMPOSITE_ATTENTION_DECODE_DIRECT, COMPOSITE_DEPTHWISE_CONV1D_FWD, COMPOSITE_RECURRENCE_CHUNK_WU,
    };

    let tensor = |dtype, dims: &[u64]| TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: row_major(dims.len()) };
    let tokens = |width| tensor(Dtype::Bf16, &[2, 100, 2, width]);
    let gates = || tensor(Dtype::F32, &[2, 100, 2]);
    let mut request = RegionPlanRequest {
        composite_name: COMPOSITE_RECURRENCE_CHUNK_WU.into(),
        composite_version: COMPOSITE_VERSION,
        target: crate::fuse::tests::B200,
        operands: vec![tokens(128), tokens(128), gates(), gates()],
        results: vec![tokens(128), tokens(128), tokens(RECURRENCE_CHUNK.into())],
        attrs: vec![("decay".into(), AttrValue::Str("per_head".into()))],
        has_inplace_accumulator: false,
    };
    let work_full = |req: &RegionPlanRequest| {
        let PlanOutcome::Accepted(plan) = rime_xla::plan::plan_region(req).unwrap() else { panic!("no plan for {}", req.composite_name) };
        work_of(&req.composite_name, &plan.backend_config, &req.operands, &[]).unwrap()
    };
    let work = |req: &RegionPlanRequest| {
        let (products, turns, _) = work_full(req);
        (products, turns)
    };
    // Two stripes (`grid = [2, 4, 1]`, unequal axes so X=stripes vs Y=B*Hv cannot be conflated)
    // read one tape, or each forms its own QK product. The per-head case also multiplies the low
    // part of the gated factor.
    let mut walk = request.clone();
    walk.composite_name = rime_xla::schema::COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH.into();
    walk.attrs.extend([
        ("delta_rule".into(), AttrValue::Bool(true)),
        ("requested_value_block".into(), AttrValue::I64(64)),
    ]);
    walk.operands = vec![tokens(128), tokens(128), tokens(128), tokens(128), gates()];
    walk.results = vec![
        tensor(Dtype::F32, &[2, 2, 2, 128, 128]), tensor(Dtype::F32, &[2, 2, 128, 128]), tokens(128),
    ];
    let launched_kernel = |req: &RegionPlanRequest| {
        let Found::Kernel(kernel) = Kernel::planned(req.clone(), FoldHint::None).unwrap() else { panic!("missing walk") };
        kernel
    };
    let state_and_values = 400.0 * (4.0 * 128.0 * 128.0 + 64.0 * 128.0);
    let no_tape = launched_kernel(&walk);
    assert_eq!(no_tape.products, state_and_values + 400.0 * 2.0 * 64.0 * 128.0);
    assert_eq!(no_tape.cost.hardware_flops, 2.0 * no_tape.products);
    assert_eq!(no_tape.cost.model_flops, 2.0 * state_and_values);
    walk.attrs.push(("score_tape".into(), AttrValue::Bool(true)));
    walk.operands.push(tokens(64));
    let with_tape = launched_kernel(&walk);
    assert_eq!(with_tape.products, state_and_values);
    assert_eq!(with_tape.cost.hardware_flops, 2.0 * state_and_values);
    assert_eq!(with_tape.cost.model_flops, 2.0 * state_and_values);
    // Accurate FP32 chunked linear-scan launches run IEEE `fma.rn.f32` on CUDA cores (`turns`)
    // rather than TF32 tensor cores (`products`) while preserving exact closed-form FLOP counts
    // (including unequal-axis `grid = [2, 4, 1]` 2-stripe QK accounting on `ChunkBwdDqDh`).
    let f32_tok = |w| tensor(Dtype::F32, &[2, 100, 2, w]);
    let f32_chunks = tensor(Dtype::F32, &[2, 2, 2, 64, 128]);
    let f32_state = tensor(Dtype::F32, &[2, 2, 64, 128]);
    let (r, st, ck, cv) = (400.0, 64.0 * 128.0, 64.0 * 64.0, 64.0 * 128.0);
    for (name, ops, rets, extra, want_hw, want_model) in [
        (
            rime_xla::schema::COMPOSITE_RECURRENCE_CHUNK_H,
            vec![f32_tok(64), f32_tok(128), gates(), gates()],
            vec![f32_chunks.clone()],
            vec![("delta_rule", AttrValue::Bool(false)), ("has_write_gate", AttrValue::Bool(true))],
            r * st,
            r * st,
        ),
        (
            rime_xla::schema::COMPOSITE_RECURRENCE_CHUNK_O,
            vec![f32_tok(64), f32_tok(64), f32_tok(128), f32_chunks.clone(), gates()],
            vec![f32_tok(128)],
            vec![("requested_value_block", AttrValue::I64(64))],
            r * (st + cv + 2.0 * ck),
            r * (st + cv + ck),
        ),
        (
            rime_xla::schema::COMPOSITE_RECURRENCE_CHUNK_O,
            vec![f32_tok(64), f32_tok(64), gates()],
            vec![f32_tok(64)],
            vec![("score_tape", AttrValue::Bool(true)), ("tapes_only", AttrValue::Bool(true))],
            r * ck,
            r * ck,
        ),
        (
            rime_xla::schema::COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            vec![f32_tok(64), f32_tok(64), f32_tok(128), gates()],
            vec![f32_chunks.clone(), f32_state.clone(), f32_tok(128)],
            vec![("delta_rule", AttrValue::Bool(false)), ("requested_value_block", AttrValue::I64(64))],
            r * (2.0 * st + cv + 2.0 * ck),
            r * (2.0 * st + cv),
        ),
        (
            rime_xla::schema::COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
            vec![f32_tok(64), f32_tok(64), f32_tok(128), f32_tok(128), f32_chunks.clone(), f32_chunks, gates()],
            vec![f32_tok(64), f32_tok(64), gates()],
            vec![("delta_rule", AttrValue::Bool(false))],
            r * (2.0 * st + 2.0 * ck + cv),
            r * (2.0 * st + 2.0 * ck + cv),
        ),
    ] {
        let mut fast_req = RegionPlanRequest {
            composite_name: name.into(),
            operands: ops,
            results: rets,
            attrs: vec![("decay".into(), AttrValue::Str("per_head".into()))],
            ..request.clone()
        };
        fast_req.attrs.extend(extra.into_iter().map(|(k, v)| (k.into(), v)));
        let fast = launched_kernel(&fast_req);
        assert_eq!(fast.products, want_hw, "{name} fast tensor-core MACs");
        assert_eq!(fast.turns, 0.0, "{name} fast CUDA-core turns");
        assert_eq!(fast.cost.hardware_flops, 2.0 * want_hw, "{name} fast hardware FLOPs");
        assert_eq!(fast.cost.model_flops, 2.0 * want_model, "{name} fast model FLOPs");
        let mut acc_req = fast_req;
        acc_req.attrs.push(("accurate".into(), AttrValue::Bool(true)));
        let acc = launched_kernel(&acc_req);
        assert_eq!(acc.products, 0.0, "{name} accurate FP32 must not price on tensor cores");
        assert_eq!(acc.turns, want_hw, "{name} accurate FP32 must route MACs to CUDA-core turns");
        assert_eq!(acc.cost.hardware_flops, 2.0 * want_hw, "{name} accurate hardware FLOPs");
        assert_eq!(acc.cost.model_flops, 2.0 * want_model, "{name} accurate model FLOPs");
    }
    let implicit = work(&request);
    request.attrs.push(("requested_chunk_size".into(), AttrValue::I64(RECURRENCE_CHUNK.into())));
    assert_eq!(implicit, work(&request));
    assert!(implicit.0 > 0.0);
    // A packed gate halves the output width and keeps both products.
    let input = tensor(Dtype::Bf16, &[256, 256]);
    request.composite_name = COMPOSITE_STAGE4_GEMM.into();
    request.operands = vec![input.clone(), tensor(Dtype::Bf16, &[512, 256])];
    request.results = vec![input];
    request.attrs = vec![("epilogue".into(), AttrValue::Str("swiglu".into()))];
    assert_eq!(work(&request), (256.0 * 512.0 * 256.0, 0.0));
    // Routed 1-group GMM (64-row source gathered to 128 rows) records decoded logical M=128 and
    // offsets operand index 2 (`exact_group == Some((2, 128))`) so `[0, 64]` stays bounded.
    request.composite_name = COMPOSITE_GROUPED_GMM.into();
    request.operands = vec![
        tensor(Dtype::Bf16, &[64, 128]),
        tensor(Dtype::Bf16, &[1, 128, 128]),
        tensor(Dtype::S32, &[2]),
        tensor(Dtype::S32, &[128]),
    ];
    request.results = vec![tensor(Dtype::Bf16, &[128, 128])];
    request.attrs = vec![("gather_mode".into(), AttrValue::Str("gathered_rows".into()))];
    let (_, _, routed_cost) = work_full(&request);
    assert!(routed_cost.bounded);
    assert_eq!(routed_cost.exact_group, Some((2, 128)));
    assert_eq!(routed_cost.hardware_flops, 2.0 * 128.0 * 128.0 * 128.0);
    // `k_parts=2` 1-group GMM places `(a1, w1)` at operands 2..4 so `offsets` is operand 4
    // (`exact_group == Some((4, 128))`) and total logical K is 256.
    request.composite_name = COMPOSITE_GROUPED_GMM.into();
    request.operands = vec![
        tensor(Dtype::Bf16, &[128, 128]),
        tensor(Dtype::Bf16, &[1, 128, 128]),
        tensor(Dtype::Bf16, &[128, 128]),
        tensor(Dtype::Bf16, &[1, 128, 128]),
        tensor(Dtype::S32, &[2]),
    ];
    request.results = vec![tensor(Dtype::F32, &[128, 128])];
    request.attrs = vec![
        ("k_parts".into(), AttrValue::I64(2)),
        ("output_dtype".into(), AttrValue::Str("f32".into())),
    ];
    let (_, _, kp_cost) = work_full(&request);
    assert!(kp_cost.bounded);
    assert_eq!(kp_cost.exact_group, Some((4, 128)));
    assert_eq!(kp_cost.hardware_flops, 2.0 * 128.0 * 128.0 * 256.0);
    // Each token has one independent four-tap product per channel.
    request.composite_name = COMPOSITE_DEPTHWISE_CONV1D_FWD.into();
    let x = tensor(Dtype::Bf16, &[2, 64, 256]);
    request.operands = vec![x.clone(), tensor(Dtype::F32, &[256, 4])];
    request.results = vec![x];
    request.attrs.clear();
    assert_eq!(work(&request), (0.0, 2.0 * 64.0 * 256.0 * 4.0));

    let q = tensor(Dtype::Bf16, &[4, 256, 64]);
    let stats = tensor(Dtype::F32, &[4, 256]);
    request.composite_name = COMPOSITE_ATTENTION.into();
    request.operands = vec![q; 3];
    request.results = vec![tensor(Dtype::F32, &[4, 256, 64]), stats.clone(), stats];
    request.attrs = vec![
        ("direction".into(), AttrValue::Str("forward".into())),
        ("mask".into(), AttrValue::Str("causal".into())),
        ("scale".into(), AttrValue::F64(0.125)),
    ];
    assert_eq!(work(&request), (4.0 * (256.0 * 257.0 / 2.0) * (64.0 + 64.0), 0.0));

    // The query-stationary backward alone never runs a second walk.
    request.target.sm_count = 148;
    let q = tensor(Dtype::Bf16, &[2, 2048, 8, 128]);
    let kv = tensor(Dtype::Bf16, &[2, 2048, 2, 128]);
    let stats = tensor(Dtype::F32, &[2, 8, 2048]);
    let dq = tensor(Dtype::F32, &[2, 2048, 8, 128]);
    request.operands = vec![q.clone(), kv.clone(), kv, q, stats.clone(), stats.clone(), stats, dq.clone()];
    request.results = vec![dq];
    request.attrs = vec![
        ("direction".into(), AttrValue::Str("backward".into())),
        ("grads".into(), AttrValue::Str("dq".into())),
        ("layout".into(), AttrValue::Str("bshd".into())),
        ("heads".into(), AttrValue::I64(8)),
        ("mask".into(), AttrValue::Str("causal".into())),
        ("scale".into(), AttrValue::F64(1.0 / 128.0f64.sqrt())),
    ];
    let (_, _, bwd_dq_cost) = work_full(&request);
    let bwd_dq_scores = 16.0 * (2048.0 * 2049.0 / 2.0);
    assert_eq!(work(&request), (bwd_dq_scores * 3.0 * 128.0, 0.0));
    assert_eq!(bwd_dq_cost.hardware_flops, 2.0 * bwd_dq_scores * 3.0 * 128.0);
    assert_eq!(bwd_dq_cost.model_flops, 2.0 * bwd_dq_scores * 2.0 * 128.0);
    assert!(!bwd_dq_cost.bounded && !bwd_dq_cost.unknown_work);

    // A decode with spans uses prefill kernels, despite the name of the
    // source composite. Its queries can reach the entire key cache.
    let span = tensor(Dtype::S32, &[2, 4]);
    let q = tensor(Dtype::F32, &[2, 4, 2, 64]);
    let kv = tensor(Dtype::F32, &[2, 64, 2, 64]);
    request.composite_name = COMPOSITE_ATTENTION_DECODE_DIRECT.into();
    request.operands = vec![q.clone(), kv.clone(), kv, span.clone(), span, tensor(Dtype::S32, &[2])];
    request.results = vec![q, tensor(Dtype::F32, &[2, 2, 4])];
    request.attrs = vec![
        ("spans".into(), AttrValue::Bool(true)),
        ("mask".into(), AttrValue::Str("causal".into())),
        ("scale".into(), AttrValue::F64(0.125)),
    ];
    let (dec_prod, dec_turns, dec_cost) = work_full(&request);
    assert_eq!((dec_prod, dec_turns), (2.0 * 4.0 * 2.0 * 64.0 * (64.0 + 64.0), 0.0));
    assert!(dec_cost.bounded && !dec_cost.unknown_work && dec_cost.hardware_flops == 2.0 * dec_prod);
    request.composite_name = rime_xla::schema::COMPOSITE_ATTENTION_DECODE_MERGE.into();
    request.operands = vec![
        tensor(Dtype::F32, &[16, 4, 2, 64]),
        tensor(Dtype::F32, &[16, 4, 2]),
        tensor(Dtype::F32, &[8]),
    ];
    request.results = vec![tensor(Dtype::Bf16, &[16, 4, 64]), tensor(Dtype::F32, &[16, 4])];
    request.attrs = vec![("sinks".into(), AttrValue::Str("head".into()))];
    assert_eq!(work(&request), (0.0, 8192.0));

    // Lightning indexer scores (`rime.indexer_scores`): exact when dense without runtime bounds,
    // clamping padded `chunk > total_keys` to `total_keys`; bounded when `has_live`, `has_offset`,
    // or `paged` (which can mask `-1` / out-of-pool page IDs at runtime) is set.
    request.composite_name = rime_xla::stage4_indexer::COMPOSITE_INDEXER_SCORES.into();
    request.results = vec![tensor(Dtype::F32, &[2, 16, 128])];
    let idx_products = |keys: u64| 2.0 * 16.0 * 4.0 * (keys as f64) * 64.0;
    for keys in [128u64, 96] {
        request.operands = vec![tensor(Dtype::Bf16, &[2, 16, 4, 64]), tensor(Dtype::Bf16, &[2, keys, 64])];
        request.attrs = vec![("scale".into(), AttrValue::F64(0.125))];
        let (prod, turns, cost) = work_full(&request);
        let want = idx_products(keys);
        assert_eq!((prod, turns), (want, 0.0));
        assert_eq!((cost.hardware_flops, cost.model_flops), (2.0 * want, 2.0 * want));
        assert!(!cost.bounded && !cost.unknown_work);
    }

    // Runtime `has_live`: bounded.
    request.operands.push(tensor(Dtype::S32, &[2]));
    request.attrs.push(("has_live".into(), AttrValue::Bool(true)));
    let (_, _, idx_live_cost) = work_full(&request);
    assert!(idx_live_cost.bounded && !idx_live_cost.unknown_work && idx_live_cost.hardware_flops == 2.0 * idx_products(96));

    // Paged-only (no `has_live` or `has_offset`): bounded because page table IDs can be masked.
    request.operands = vec![
        tensor(Dtype::Bf16, &[2, 16, 4, 64]),
        tensor(Dtype::Bf16, &[8, 32, 64]),
        tensor(Dtype::S32, &[2, 4]),
    ];
    request.attrs = vec![
        ("scale".into(), AttrValue::F64(0.125)),
        ("paged".into(), AttrValue::Bool(true)),
        ("per".into(), AttrValue::I64(1)),
        ("size".into(), AttrValue::I64(32)),
    ];
    let want_idx_prod = idx_products(128);
    let (pg_prod, pg_turns, pg_cost) = work_full(&request);
    assert_eq!((pg_prod, pg_turns), (want_idx_prod, 0.0));
    assert!(pg_cost.bounded && !pg_cost.unknown_work && pg_cost.hardware_flops == 2.0 * want_idx_prod);

    // Zero-FLOP merge ops are excluded from `is_work_op`.
    assert!(!is_work_op(&Op::Composite(Composite {
        name: COMPOSITE_ATTENTION_DECODE_MERGE.into(),
        version: COMPOSITE_VERSION,
        attrs: Vec::new(),
        function: 0,
    })));

    // QSA bit packing (`CompositeFamily::BitPacking`) carries 0 matrix FLOPs and is sized (`!unknown_work`).
    request.composite_name = rime_xla::schema::COMPOSITE_PACKED_BITS.into();
    request.operands = vec![tensor(Dtype::U8, &[2, 64, 16]), tensor(Dtype::S32, &[2, 128])];
    request.results = vec![tensor(Dtype::S32, &[2, 4, 64])];
    request.attrs.clear();
    let (bits_prod, bits_turns, bits_cost) = work_full(&request);
    assert_eq!((bits_prod, bits_turns), (0.0, 0.0));
    assert!(!bits_cost.unknown_work && bits_cost.hardware_flops == 0.0 && bits_cost.model_flops == 0.0);
}

#[test]
fn expert_order_replays_the_priced_scratch_pipeline_in_stable_order() {
    use crate::fuse::tests::{B200, launch_kernel};
    let mut target = B200;
    target.sm_count = 8;
    let vector = |size: usize| TensorDesc {
        dtype: Dtype::S32, dims: vec![size as u64], minor_to_major: vec![0],
    };
    let bytes = |indices: &[usize]| indices.iter().flat_map(|&n| (n as i32).to_le_bytes()).collect::<Vec<_>>();
    let mut keys = std::collections::HashSet::new();
    let mut forms = std::collections::BTreeSet::new();
    for (experts, slots) in [(7, 17), (7, 237), (35, 237), (35, 301), (128, 1543), (512, 8), (512, 4097)] {
        let request = RegionPlanRequest {
            composite_name: rime_xla::schema::COMPOSITE_EXPERT_ORDER.into(), composite_version: COMPOSITE_VERSION,
            target, operands: vec![vector(slots)],
            results: vec![vector(slots), vector(slots), vector(experts + 1), vector(slots)],
            attrs: vec![("experts".into(), AttrValue::I64(experts as i64))], has_inplace_accumulator: false,
        };
        let result = plan_region_standalone_with_output_dims(&request).unwrap();
        let PlanOutcome::Accepted(plan) = result.outcome else {
            panic!("stable permutation for {experts} experts and {slots} slots: {:?}", result.outcome)
        };
        assert!(keys.insert(plan.backend_config.clone()));
        let Found::Kernel(kernel) = Kernel::planned(request, FoldHint::None).unwrap() else {
            panic!("missing permutation kernel")
        };
        assert!(kernel.estimated_seconds.is_some_and(|s| s > 0.0));
        let split = kernel.launches.len() == 2;
        forms.insert(kernel.launches.len());
        assert_eq!(kernel.scratch.len(), usize::from(split));
        if split {
            let [a, b] = &kernel.launches[..] else { unreachable!() };
            assert_eq!(a.scratch, b.scratch);
            let producer = &a.code.abi.scratch_specs[0];
            assert!(producer.unique_writes && !producer.needs_initialized && producer.writes_output);
            assert!(b.code.abi.scratch_specs[0].needs_initialized);
        }
        for indices in [
            vec![experts; slots],
            (0..slots).map(|i| (i * 37 + i / 3) % (experts + 1)).collect::<Vec<_>>(),
        ] {
            let mut order: Vec<_> = (0..slots).collect();
            order.sort_by_key(|&i| indices[i]);
            let sorted = order.iter().map(|&i| indices[i]).collect::<Vec<_>>();
            let bounds = (0..=experts).map(|id| sorted.partition_point(|&i| i < id)).collect::<Vec<_>>();
            let mut inverse = vec![0; slots];
            for (i, &slot) in order.iter().enumerate() { inverse[slot] = i; }
            let expected = [order, sorted, bounds, inverse].map(|v| bytes(&v));
            let mut buffers = vec![bytes(&indices)];
            buffers.extend(expected.iter().map(|v| vec![0xa5; v.len()]));
            buffers.extend(kernel.scratch.iter().map(|&n| vec![0xcd; n as usize]));
            let outputs: Vec<_> = (1..buffers.len()).collect();
            launch_kernel(&kernel, &[0], &outputs, &mut buffers);
            assert_eq!(buffers[1..5], expected, "{experts} experts, {slots} slots");
        }
    }
    assert_eq!(forms, std::collections::BTreeSet::from([1, 2]));
}
